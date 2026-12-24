//! Shared model manifest, request, scoring, and CPU inspection contracts.
use crate::artifact::Result;
use crate::execution::CudaGraphMode;
pub use crate::weights::TensorIdentity;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Instant,
};

pub use orinfer_model_sdk::model::{
    KvCache, KvGrowth, Manifest, Operation, PrefillPlan, Request, Requests,
};

pub mod provider;
pub use provider::{
    ModelProvider, ProviderRequest, RequestHandle, RuntimeCapabilities, drive_generation,
};

pub mod request {
    pub use super::RequestCore;
}

pub struct RequestCore {
    pub owner: u64,
    abandoned: Arc<Mutex<Vec<usize>>>,
    pub slot: usize,
    pub input: Vec<u32>,
    pub history: Vec<u32>,
    pub limit: usize,
    pub sampling: crate::sampling::Options,
    pub offset: usize,
    pub prefilling: bool,
    pub released: bool,
    pub mtp: crate::mtp::Statistics,
    pub generated: usize,
    pub last_output: Instant,
    pub last_prefill: Instant,
    pub shared_work: bool,
    pub decoder: crate::sampling::Decoder,
    pub cache_prompt: bool,
    pub cache_generated: bool,
}
impl Drop for RequestCore {
    fn drop(&mut self) {
        if !self.released
            && let Ok(mut abandoned) = self.abandoned.lock()
        {
            abandoned.push(self.slot);
        }
    }
}
impl RequestCore {
    pub fn new(
        owner: u64,
        slot: usize,
        abandoned: Arc<Mutex<Vec<usize>>>,
        input: Vec<u32>,
        limit: usize,
        sampling: crate::sampling::Options,
        offset: usize,
    ) -> Self {
        let now = Instant::now();
        Self {
            owner,
            slot,
            abandoned,
            history: input.clone(),
            input,
            limit,
            sampling,
            offset,
            prefilling: true,
            released: false,
            mtp: Default::default(),
            generated: 0,
            last_output: now,
            last_prefill: now,
            shared_work: false,
            decoder: Default::default(),
            cache_prompt: true,
            cache_generated: true,
        }
    }
    /// Offline lookahead can retain shared branches without copying one-off
    /// prompts and generated continuations into the cache.
    pub fn retain_shared_prefixes_only(&mut self, full_prompt_shared: bool) {
        self.cache_prompt = full_prompt_shared;
        self.cache_generated = false;
    }
    pub fn set_constraint(
        &mut self,
        constraint: Box<dyn crate::sampling::Constraint>,
    ) -> Result<()> {
        if self.generated != 0 {
            return Err("Attach constraint before generation".into());
        }
        self.decoder.set_constraint(constraint);
        Ok(())
    }
    pub fn set_eos_tokens(&mut self, tokens: Vec<u32>) {
        self.decoder.set_eos_tokens(tokens);
    }
    pub fn take_logprobs(&mut self) -> Vec<crate::sampling::TokenLogprob> {
        self.decoder.take_records()
    }
    pub fn generated_tokens(&self) -> usize {
        self.generated
    }
    pub fn decode_slack_s(&self, target_tpot_ms: f64) -> Option<f64> {
        (!self.prefilling && !self.is_finished())
            .then(|| target_tpot_ms / 1000. - self.last_output.elapsed().as_secs_f64())
    }
    pub fn is_prefilling(&self) -> bool {
        self.prefilling
    }
    pub fn remaining_prefill_tokens(&self) -> usize {
        if self.prefilling {
            self.input.len().saturating_sub(self.offset)
        } else {
            0
        }
    }
    pub fn is_finished(&self) -> bool {
        self.generated == self.limit || self.released || self.decoder.stopped()
    }
    pub fn speculation_statistics(&self) -> &crate::mtp::Statistics {
        &self.mtp
    }
    pub fn constraint_finished(&self) -> bool {
        self.decoder.finished()
    }
    pub fn failure(&self) -> Option<&str> {
        self.decoder.failure()
    }
}

#[derive(Deserialize)]
pub struct GenerationInput {
    pub input_tokens: Vec<u32>,
    #[serde(default)]
    pub images: Vec<crate::vision::ImageInput>,
    #[serde(default)]
    pub audios: Vec<crate::audio::AudioInput>,
    pub max_new_tokens: usize,
    pub sampling: crate::sampling::Options,
    #[serde(default)]
    pub prefix_hints: Vec<usize>,
}

#[derive(Debug)]
pub struct StepOutput {
    /// Index in the slice supplied to advance_requests, independent of slot ID.
    pub request: usize,
    pub tokens: Vec<u32>,
}

/// Borrowed admission probe view, avoiding deep clones of prompt tokens and
/// image/audio buffers while probing queued requests under load.
pub struct AdmissionInput<'a> {
    pub input_tokens: &'a [u32],
    pub images: &'a [crate::vision::ImageInput],
    pub audios: &'a [crate::audio::AudioInput],
    pub max_new_tokens: usize,
    pub sampling: &'a crate::sampling::Options,
    pub hint: Option<&'a crate::scheduler::RequestHint>,
}
impl<'a> From<&'a GenerationInput> for AdmissionInput<'a> {
    fn from(input: &'a GenerationInput) -> Self {
        Self {
            input_tokens: &input.input_tokens,
            images: &input.images,
            audios: &input.audios,
            max_new_tokens: input.max_new_tokens,
            sampling: &input.sampling,
            hint: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreRequests {
    pub seed: u64,
    pub cases: Vec<ScoreCase>,
}
impl ScoreRequests {
    pub fn validate(&self, vocab: usize, context: usize) -> Result<()> {
        let mut ids = std::collections::BTreeSet::new();
        if self.cases.is_empty() {
            return Err("Scoring requires at least one case".into());
        }
        for case in &self.cases {
            if case.id.is_empty()
                || !ids.insert(&case.id)
                || case.prompt_ids.is_empty()
                || case.target_ids.is_empty()
                || case
                    .prompt_ids
                    .len()
                    .checked_add(case.target_ids.len())
                    .is_none_or(|n| n > context)
                || (!case.query_ids.is_empty() && case.query_ids.len() != case.target_ids.len())
                || case
                    .prompt_ids
                    .iter()
                    .chain(&case.target_ids)
                    .chain(case.query_ids.iter().flatten())
                    .any(|&id| id as usize >= vocab)
            {
                return Err(format!("{}: invalid scoring case/history/context", case.id));
            }
        }
        Ok(())
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreCase {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    #[serde(default)]
    pub images: Vec<crate::vision::ImageInput>,
    #[serde(default)]
    pub audios: Vec<crate::audio::AudioInput>,
    #[serde(default)]
    pub query_ids: Vec<Vec<u32>>,
}
#[derive(Serialize)]
pub struct TokenProbability {
    pub token_id: u32,
    pub logprob: f64,
}
#[derive(Serialize)]
pub struct Probe {
    pub case_id: String,
    pub execution_mode: &'static str,
    pub position: usize,
    pub seed: u64,
    pub context_sha256: String,
    pub reference_token_id: u32,
    pub reference_logprob: f64,
    pub top3: Vec<TokenProbability>,
    pub queried_logprobs: BTreeMap<u32, f64>,
}
#[derive(Serialize)]
pub struct ScoreReport {
    pub manifest_sha256: String,
    pub seed: u64,
    pub load_to_ready_s: f64,
    pub scoring_s: f64,
    pub probes: Vec<Probe>,
}

#[derive(Debug, Serialize)]
pub struct RequestReport {
    pub id: String,
    pub input_tokens: usize,
    pub prefill_chunk_tokens: usize,
    pub prefill_program: String,
    pub output_tokens: Vec<u32>,
    pub reset_s: f64,
    pub prefill_s: f64,
    pub head_s: f64,
    pub ttft_s: f64,
    pub decode_s: f64,
    pub prefill_tps: f64,
    pub decode_tps: Option<f64>,
    pub final_position: usize,
    pub logits_files: Vec<String>,
    pub diagnostic: bool,
}
#[derive(Debug, Serialize)]
pub struct LoadStages {
    pub cuda_init_s: f64,
    pub buffer_alloc_s: f64,
    pub kernel_assets_s: f64,
    pub weight_read_wait_s: f64,
    pub weight_dma_wait_s: f64,
    pub weight_upload_chunks: usize,
    pub final_sync_s: f64,
    pub cuda_allocations: usize,
    pub weight_arena_padding_bytes: usize,
    pub deferred_workspace_bytes: usize,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub resident_experts: crate::execution::ResidentExperts,
    pub expert_cache: Option<crate::execution::ExpertCacheStatistics>,
    pub manifest_sha256: String,
    pub model: String,
    pub device: crate::backend::DeviceInfo,
    pub load_to_ready_s: f64,
    pub load_stages: LoadStages,
    pub verify_weights: bool,
    pub load_workers: usize,
    pub preloaded_modules: usize,
    pub registered_modules: usize,
    pub weight_io_hash_s: f64,
    pub weight_upload_s: f64,
    pub module_load_bind_s: f64,
    pub graph_capture_s: f64,
    pub cuda_graph: CudaGraphMode,
    pub captured_programs: Vec<String>,
    /// Resident fixed buffers at load, excluding demand-mapped KV.
    pub buffer_bytes: usize,
    pub buffer_capacity_bytes: usize,
    pub peak_kv_bytes: usize,
    pub peak_prefill_workspace_bytes: usize,
    pub weight_bytes: usize,
    pub effective_weight_bits: f64,
    pub weight_scope: String,
    pub requests: Vec<RequestReport>,
    pub seed: u64,
    pub timing_scope: &'static str,
}

/// A prepared HF-style directory contains the private execution cache.
pub fn resolve_manifest(path: &Path) -> Result<PathBuf> {
    let manifest = if path.is_dir() {
        path.join("cache/model.json")
    } else {
        path.to_owned()
    };
    manifest.canonicalize().map_err(|e| format!(
        "{}: {e}; build a native model with python/orinfer_build/models/qwen35/build.py or python/orinfer_build/models/flash_next/build.py",
        manifest.display()))
}

#[derive(Debug, Serialize)]
pub struct ValidationReport {
    pub manifest_sha256: String,
    pub architecture: crate::architecture::Architecture,
    pub compute_policy: crate::architecture::ComputePolicy,
    pub execution_package: String,
    pub tensor_count: usize,
    pub shard_count: usize,
    pub weight_bytes: usize,
    pub validation_s: f64,
}

pub fn validate_cuda_model(path: &Path) -> Result<ValidationReport> {
    let start = Instant::now();
    let prepared = crate::loader::load(path, true)?;
    let manifest = &prepared.plan;
    let mut weights = crate::weights::Weights::open(&prepared.weights_root, true)?;
    let mut tensor_count = 0;
    for buffer in &manifest.buffers {
        if buffer.data.is_some() {
            weights.read(buffer)?;
            tensor_count += 1;
        }
    }
    Ok(ValidationReport {
        manifest_sha256: prepared.fingerprint,
        architecture: prepared.architecture,
        compute_policy: prepared.policy,
        execution_package: prepared.execution_package,
        tensor_count,
        shard_count: weights.shard_count(),
        weight_bytes: manifest.weight_bytes,
        validation_s: start.elapsed().as_secs_f64(),
    })
}

/// CPU-only inspection of the registered plan, without reading tensor payloads.
/// Profiling and package validation use the same loader as real inference.
#[derive(Debug, Serialize)]
pub struct PlanReport {
    pub plan_kernel_contracts: std::collections::BTreeSet<String>,
    pub manifest_sha256: String,
    pub execution_package: String,
    pub architecture: crate::architecture::Architecture,
    pub compute_policy: crate::architecture::ComputePolicy,
    pub allocation_bytes: BTreeMap<String, usize>,
    pub manifest: Manifest,
}
pub fn inspect_plan(path: &Path) -> Result<PlanReport> {
    let prepared = crate::loader::load(path, false)?;
    let mut allocation_bytes = BTreeMap::new();
    for buffer in &prepared.plan.buffers {
        let key = match prepared.scopes[&buffer.name] {
            crate::loader::BufferScope::Weights => "weights",
            crate::loader::BufferScope::Sequence => "sequence",
            crate::loader::BufferScope::Workspace => "workspace",
        };
        *allocation_bytes.entry(key.into()).or_insert(0) += buffer.bytes()?;
    }
    Ok(PlanReport {
        plan_kernel_contracts: prepared.plan_kernel_contracts,
        manifest_sha256: prepared.fingerprint,
        execution_package: prepared.execution_package,
        architecture: prepared.architecture,
        compute_policy: prepared.policy,
        allocation_bytes,
        manifest: prepared.plan,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PacketProbe {
    operation: orinfer_model_sdk::packet::BatchOperation,
    segments: Vec<orinfer_model_sdk::architecture::BatchSegment>,
}

#[derive(Serialize)]
pub struct PacketLayout {
    private_kernels: std::collections::BTreeSet<String>,
    private_copies: Vec<(String, String, Vec<usize>)>,
}

/// Offline inspection for the compiler that wraps request-owned operands.
pub fn inspect_packet_layout(model: &Path, probes: &Path) -> Result<PacketLayout> {
    let probes: Vec<PacketProbe> = read(probes)?;
    let prepared = crate::loader::load_direct_packets(model)?;
    let cache = crate::batch_plan::BatchPlanCache::new(prepared.execution_model, false);
    let mut private_kernels = std::collections::BTreeSet::new();
    let mut copies = BTreeMap::<_, Vec<_>>::new();
    for probe in probes {
        let Ok((commands, _)) = cache.batch_operation(&probe.segments, probe.operation, true)
        else {
            continue;
        };
        for call in commands
            .into_iter()
            .filter(|command| command.sequence.is_some())
        {
            match call.operation {
                Operation::Kernel { name } => {
                    private_kernels.insert(name);
                }
                Operation::Copy {
                    source,
                    destination,
                    bytes,
                } => {
                    use crate::loader::BufferScope;
                    if [&source, &destination]
                        .iter()
                        .any(|name| prepared.scopes.get(*name) == Some(&BufferScope::Sequence))
                    {
                        copies.entry((source, destination)).or_default().push(bytes);
                    }
                }
                Operation::Zero { .. } => {
                    return Err(
                        "Private packet zero needs a declared TileLang implementation".into(),
                    );
                }
            }
        }
    }
    let private_copies = copies
        .into_iter()
        .map(|((source, destination), bytes)| (source, destination, bytes))
        .collect();
    Ok(PacketLayout {
        private_kernels,
        private_copies,
    })
}

pub fn read<T: serde::de::DeserializeOwned>(p: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?)
        .map_err(|e| format!("{}: {e}", p.display()))
}

/// Prepare model-specific positions without initializing CUDA.
pub fn media_layout(
    path: &Path,
    tokens: &[u32],
    images: &[crate::vision::ImageInput],
    capacity: usize,
) -> Result<(Vec<i32>, Vec<u32>)> {
    let prepared = crate::loader::load(path, false)?;
    let vision = prepared
        .plan
        .vision
        .as_ref()
        .ok_or("Model has no vision adapter")?;
    for image in images {
        vision.feature_count(image)?;
    }
    crate::batch_plan::visual_layout(prepared.execution_model.as_ref(), tokens, images, capacity)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Manifest {
        let buffers = [
            ("Weight", "f16", 2, "read"), ("Input", "i32", 2, "read_write"),
            ("Token", "i32", 1, "read_write"), ("Status", "i32", 1, "read_write"),
            ("Step", "i32", 1, "read_write"), ("Logits", "f16", 4, "read_write"),
        ].map(|(name,dtype,rows,access)|serde_json::json!({"name":name,"dtype":dtype,"shape":[rows],"layout":"contiguous","alignment":256,"access":access,"data":if name=="Weight" { serde_json::json!({"tensor":"Weight","sha256":"0".repeat(64)}) } else { serde_json::Value::Null }}));
        let id = serde_json::json!({"file":"a.cubin","sha256":"0".repeat(64)});
        serde_json::from_value(serde_json::json!({"schema_version":2,"target":"sm_87","model":"test","chunk_tokens":2,"max_context":8,"vocab":4,"toolchain":{"test":"test"},
            "buffers":buffers,"kernels":[{"name":"k","module":id,"source":id,"host_abi":id,"symbol":"k","grid":[1,1,1],"block":[32,1,1],"shared_memory_bytes":0,"cooperative":false,"args":[{"kind":"buffer","name":"Input"}]}],
            "programs":{"prefill":[{"kind":"kernel","name":"k"}],"head":[{"kind":"kernel","name":"k"}],"decode":[{"kind":"kernel","name":"k"}]},
            "prefill_plans":[{"min_tokens":0,"chunk_tokens":2,"prefill_program":"prefill","head_program":"head"}],
            "reset_buffers":["Step"],"input":"Input","token":"Token","status":"Status","logits":"Logits","position":"Step","weight_bytes":4,"weight_parameters":2,"weight_scope":"test"})).unwrap()
    }
    #[test]
    fn rejects_state_aliases_out_of_bounds_and_weight_writes() {
        let mut m = fixture();
        assert!(m.validate().is_ok());
        m.programs.get_mut("decode").unwrap().push(Operation::Copy {
            source: "Input".into(),
            destination: "Input".into(),
            bytes: 4,
        });
        assert!(m.validate().is_err());
        m.programs.get_mut("decode").unwrap().pop();
        m.programs.get_mut("decode").unwrap().push(Operation::Zero {
            destination: "Token".into(),
            bytes: 8,
        });
        assert!(m.validate().is_err());
        m.programs.get_mut("decode").unwrap().pop();
        m.programs.get_mut("decode").unwrap().push(Operation::Zero {
            destination: "Weight".into(),
            bytes: 4,
        });
        assert!(m.validate().is_err());
    }
    #[test]
    fn rejects_legacy_schema_and_raw_buffer_identity() {
        let mut m = fixture();
        m.schema_version = 1;
        assert!(m.validate().is_err());
        let raw = serde_json::json!({"file":"weight.bin","sha256":"0".repeat(64)});
        assert!(serde_json::from_value::<TensorIdentity>(raw).is_err());
        m.schema_version = 2;
        m.buffers[0].data = None;
        assert!(m.validate().is_err());
    }
    #[test]
    fn rejects_conflicting_cached_module_identity_and_unreset_position() {
        let mut m = fixture();
        m.kernels[0].source.sha256 = "1".repeat(64);
        assert!(m.validate().is_err());
        assert!(m.validate_runtime().is_ok());
        m.kernels[0].source.sha256 = "0".repeat(64);
        m.reset_buffers.clear();
        assert!(m.validate().is_err());
        assert!(m.validate_runtime().is_err());
    }
    #[test]
    fn rejects_invalid_histories_and_context_capacity() {
        let m = fixture();
        let mut r = Requests {
            requests: vec![Request {
                id: "one".into(),
                input_tokens: vec![0, 1],
                max_new_tokens: 2,
                forced_tokens: vec![2],
                logits_steps: vec![],
            }],
            logits_output: None,
        };
        assert!(m.validate_requests(&r).is_ok());
        r.requests[0].forced_tokens[0] = 4;
        assert!(m.validate_requests(&r).is_err());
        r.requests[0].forced_tokens[0] = 2;
        r.requests[0].max_new_tokens = 8;
        assert!(m.validate_requests(&r).is_err());
        r.requests[0].max_new_tokens = 2;
        r.requests[0].input_tokens.push(0);
        assert!(m.validate_requests(&r).is_err());
        r.requests[0].input_tokens.pop();
        r.requests[0].logits_steps.push(2);
        assert!(m.validate_requests(&r).is_err());
    }

    #[test]
    fn selects_largest_compatible_plan_and_rejects_invalid_metadata() {
        let mut m = fixture();
        assert_eq!(m.select_prefill_plan(4).unwrap(), (2, "prefill", "head"));
        m.prefill_plans.clear();
        assert!(m.select_prefill_plan(4).is_err());
        m.buffers
            .iter_mut()
            .find(|b| b.name == "Input")
            .unwrap()
            .shape = vec![8];
        m.chunk_tokens = 8;
        m.prefill_plans = vec![
            PrefillPlan {
                min_tokens: 0,
                chunk_tokens: 2,
                prefill_program: "prefill".into(),
                head_program: "head".into(),
                stages: vec![],
                live_buffers: vec![],
            },
            PrefillPlan {
                min_tokens: 0,
                chunk_tokens: 8,
                prefill_program: "prefill".into(),
                head_program: "head".into(),
                stages: vec![],
                live_buffers: vec![],
            },
        ];
        assert!(m.validate().is_ok());
        assert_eq!(m.select_prefill_plan(8).unwrap().0, 8);
        m.prefill_plans[0].stages = vec!["prefill".into()];
        assert!(m.validate().is_ok());
        m.prefill_plans[0].stages.push("prefill".into());
        assert!(m.validate().is_err());
        m.prefill_plans[0].stages.clear();
        m.prefill_plans[0].live_buffers.push("Input".into());
        assert!(m.validate().is_err());
        m.prefill_plans[0].live_buffers.clear();
        assert_eq!(m.select_prefill_plan(6).unwrap().0, 2);
        assert!(m.select_prefill_plan(3).is_err());
        assert!(m.select_prefill_plan(0).is_err());
        m.prefill_plans[1].chunk_tokens = 2;
        assert!(m.validate().is_err());
        m.prefill_plans[1].chunk_tokens = 8;
        m.prefill_plans[1].prefill_program = "missing".into();
        assert!(m.validate().is_err());
        m.prefill_plans[1].prefill_program = "decode".into();
        assert!(m.validate().is_err());
    }
}
