//! Generation orchestration, independent of API transport and CUDA graph binding.
#[cfg(test)]
use crate::backend::cuda::{check, sys};
use crate::backend::{Executor, LoadStats};
use crate::execution::{ExecutionPhase, LoadOptions};
use crate::{artifact::Result, backend::floats};
use std::time::Instant;
mod audio;
mod benchmark;
mod generation;
mod prefix;
#[cfg(test)]
mod reference_generation;
pub mod requests;
mod sampling;
pub mod scoring;
mod speculation;
mod startup;
mod vision;

pub struct ModelRuntime {
    pub frontend_assets: std::collections::BTreeMap<String, String>,
    pub manifest: crate::model::Manifest,
    execution: Executor,
    stats: LoadStats,
    pub speculation_statistics: Option<crate::mtp::Statistics>,
    prefix_cache: crate::prefix::Tiered<
        crate::backend::snapshot::Snapshot,
        crate::backend::kv::host::HostSnapshot,
    >,
    host_kv_pool: crate::backend::kv::host::HostPool,
    cache_reclamation: crate::prefix::CacheReclamation,
    pub prefix_statistics: crate::prefix::Statistics,
    pub prefix_hints: Vec<usize>,
    prefill_costs: crate::scheduler::prefill::Profiles,
    owner_id: u64,
    abandoned: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
    reserved_requests: std::collections::BTreeMap<usize, requests::Reservation>,
    pub(crate) prefix_cache_limit: usize,
    pub(crate) scheduler_statistics: crate::scheduler::Statistics,
    scheduler_cursor: usize,
    decode_turn: bool,
    iteration_costs: std::collections::BTreeMap<requests::cost::Key, requests::cost::Sample>,
    prefill_alternative: Option<requests::cost::Alternative>,
    mtp_seconds_per_draft: f64,
    mtp_initial_warm_ema_s: f64,
    mtp_output_limit_ema: f64,
    dynamic_speculation: requests::speculation::control::Controller,
    prompt_lookup: bool,
    sampled_lookup_costs: std::collections::BTreeMap<(usize, usize), crate::scheduler::Timing>,
    startup_costs: std::collections::BTreeMap<(usize, usize, bool), crate::scheduler::Estimate>,
    batch_plans: crate::batch_plan::BatchPlanCache,
    request_hidden_ring: Option<String>,
    buffer_uploads: std::collections::HashMap<String, usize>,
    idle_admission_since: Option<Instant>,
    last_cache_trim: Option<(Instant, requests::CacheTrimSnapshot)>,
    idle_warmup_stage: u8,
    last_free_bytes: std::cell::Cell<Option<(Instant, usize, usize)>>,
    prefix_evictions_total: usize,
    host_prefix_evictions_total: usize,
    memory_reserve_bytes: usize,
}
impl ModelRuntime {
    pub fn expert_cache_statistics(&self) -> Option<crate::execution::ExpertCacheStatistics> {
        self.execution.expert_statistics()
    }
    fn cached_free_bytes(&self) -> Option<(usize, usize)> {
        const REFRESH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);
        let now = Instant::now();
        if let Some((at, gpu, host)) = self.last_free_bytes.get()
            && now.saturating_duration_since(at) < REFRESH_INTERVAL
        {
            return Some((gpu, host));
        }
        let free = self.execution.free_bytes().ok().and_then(|gpu| {
            crate::scheduler::usable_host_bytes()
                .ok()
                .map(|host| (gpu, host))
        });
        if let Some((gpu, host)) = free {
            self.last_free_bytes.set(Some((now, gpu, host)));
            return Some((gpu, host));
        }
        self.last_free_bytes.get().map(|(_, gpu, host)| (gpu, host))
    }
    pub fn scheduling_statistics(&self) -> crate::scheduler::Statistics {
        let mut statistics = self.scheduler_statistics.clone();
        statistics.batch_execution = self.execution.batch_statistics();
        statistics.prefill_suspend_s = self.execution.workspace_save_s();
        statistics.prefill_resume_s = self.execution.workspace_restore_s();
        let free = self.cached_free_bytes();
        let free_bytes = free.map(|(gpu, host)| gpu.min(host));
        let active_kv = self.execution.active_kv_bytes();
        let device_prefix_bytes = self.prefix_cache.device.bytes;
        let host_prefix_bytes = self.prefix_cache.host.bytes;
        let kv_cache_usage_ratio = free.and_then(|(gpu, host)| {
            cuda_kv_cache_usage_ratio(
                active_kv,
                gpu,
                host,
                device_prefix_bytes,
                host_prefix_bytes,
                self.execution.is_integrated(),
                self.memory_reserve_bytes,
            )
        });
        statistics.backend_health = Some(crate::scheduler::BackendHealthStatistics {
            min_rank_free_bytes: free_bytes.unwrap_or(0),
            max_rank_free_bytes: free_bytes.unwrap_or(0),
            device_prefix_entries: self.prefix_cache.device.entries.len(),
            device_prefix_bytes,
            host_prefix_entries: self.prefix_cache.host.entries.len(),
            host_prefix_bytes,
            prefix_evictions: self.prefix_evictions_total,
            host_prefix_evictions: self.host_prefix_evictions_total,
            kv_cache_usage_ratio,
            ..Default::default()
        });
        statistics
    }
    #[cfg(test)]
    pub(crate) fn load(path: &std::path::Path) -> Result<Self> {
        Self::load_with_options(path, LoadOptions::default())
    }
    pub fn load_with_options(path: &std::path::Path, options: LoadOptions) -> Result<Self> {
        let started = Instant::now();
        let mut prepared = crate::loader::load_with_experts(
            path,
            options.verify_weights,
            !matches!(
                options.resident_experts,
                crate::execution::ResidentExperts::Full
            ),
        )?;
        if prepared.plan.independent() {
            return Err("This model provides independent encodings; use its embedding, reranking, or decision entrypoint".into());
        }
        let request_hidden_ring = prepared
            .plan
            .mtp
            .as_ref()
            .and_then(|s| s.hidden_ring.clone());
        options.configure_mtp(&mut prepared.plan)?;
        let preload = startup::kernels(&prepared.plan, prepared.execution_model.as_ref())?;
        let indirect_packets = prepared.plan.packet_table().is_some();
        let (execution, mut stats) =
            Executor::load_split(&prepared, options, &preload.core, &preload.opportunistic)?;
        prepared.execution_model.warm_inputs();
        stats.load_to_ready_s = started.elapsed().as_secs_f64();
        eprintln!(
            "MODEL READY after {:.3}s; verify_weights={}",
            stats.load_to_ready_s, options.verify_weights
        );
        let shapes = if prepared.plan.prefill_plans.is_empty() {
            vec![prepared.plan.chunk_tokens]
        } else {
            prepared
                .plan
                .prefill_plans
                .iter()
                .map(|p| p.chunk_tokens)
                .collect()
        };
        let capacity = shapes.iter().max().copied();
        let mut prefill_costs = crate::scheduler::prefill::Profiles::new(shapes);
        if let Some(capacity) = capacity
            && prepared
                .plan
                .prefill_plans
                .iter()
                .any(|p| p.chunk_tokens == capacity && p.min_tokens == 1)
        {
            prefill_costs = prefill_costs.with_dynamic_capacity(capacity);
        }
        let mut buffer_uploads = std::collections::HashMap::new();
        for buffer in &prepared.plan.buffers {
            if buffer.access != crate::artifact::Access::Read
                && buffer.data.is_none()
                && let Ok(bytes) = buffer.bytes()
            {
                buffer_uploads.insert(buffer.name.clone(), bytes);
            }
        }
        let mtp_seconds_per_draft = if prepared
            .plan
            .mtp
            .as_ref()
            .is_some_and(|s| !s.batch_draft_profiles.is_empty())
        {
            0.010
        } else {
            0.055
        };
        Ok(Self {
            frontend_assets: prepared.frontend_assets,
            manifest: prepared.plan,
            execution,
            stats,
            speculation_statistics: None,
            prefix_cache: crate::prefix::Tiered::new(
                options.prefix_cache_bytes,
                options.kv_offload_bytes,
            ),
            host_kv_pool: Default::default(),
            cache_reclamation: Default::default(),
            prefix_statistics: crate::prefix::Statistics::default(),
            prefix_hints: vec![],
            prefill_costs,
            owner_id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            abandoned: Default::default(),
            reserved_requests: Default::default(),
            prefix_cache_limit: options.prefix_cache_bytes,
            scheduler_statistics: Default::default(),
            scheduler_cursor: 0,
            decode_turn: false,
            iteration_costs: Default::default(),
            prefill_alternative: None,
            mtp_seconds_per_draft,
            mtp_initial_warm_ema_s: 0.0,
            mtp_output_limit_ema: 0.0,
            dynamic_speculation: Default::default(),
            prompt_lookup: options.prompt_lookup,
            sampled_lookup_costs: Default::default(),
            startup_costs: Default::default(),
            batch_plans: crate::batch_plan::BatchPlanCache::new(
                prepared.execution_model,
                indirect_packets,
            ),
            request_hidden_ring,
            buffer_uploads,
            idle_admission_since: None,
            last_cache_trim: None,
            idle_warmup_stage: 0,
            last_free_bytes: std::cell::Cell::new(None),
            prefix_evictions_total: 0,
            host_prefix_evictions_total: 0,
            memory_reserve_bytes: crate::scheduler::Options::default().memory_reserve_bytes,
        })
    }
    fn prepare_inputs(&self, tokens: &[u32], history: &[u32]) -> Result<()> {
        self.prepare_program_inputs("target", tokens, history)
    }
    fn prepare_prefill_inputs(&self, program: &str, tokens: &[u32], history: &[u32]) -> Result<()> {
        let program = if self
            .manifest
            .row_execution
            .as_ref()
            .is_some_and(|rows| rows.programs.contains(program))
        {
            program
        } else {
            "target"
        };
        self.prepare_program_inputs(program, tokens, history)
    }
    fn prepare_verification_inputs(
        &self,
        program: &str,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<()> {
        // Dynamic prefill and exact verification can have the same logical
        // row count with different physical input arenas. Let the registered
        // model choose the verification arena from its execution program.
        let program = if self.manifest.row_execution.is_some() {
            program
        } else {
            "target"
        };
        self.prepare_program_inputs(program, tokens, history)
    }
    fn prepare_sequence_program_inputs_batch(
        &mut self,
        slots: &[usize],
        items: &[(&str, &[u32], &[u32])],
    ) -> Result<()> {
        let uploads = &self.buffer_uploads;
        let execution = &mut self.execution;
        self.batch_plans
            .prepare_batch_inputs(items, |idx, name, bytes| {
                let Some(&limit) = uploads.get(name) else {
                    return Err("Unknown or read-only model input upload".into());
                };
                if bytes.len() > limit {
                    return Err("Invalid model input upload extent/access".into());
                }
                execution.upload_sequence_bytes(slots[idx], name, bytes)
            })
    }
    fn prepare_sequence_program_inputs(
        &mut self,
        slot: usize,
        program: &str,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<()> {
        let uploads = &self.buffer_uploads;
        let execution = &mut self.execution;
        self.batch_plans
            .prepare_inputs(program, tokens, history, |name, bytes| {
                let Some(&limit) = uploads.get(name) else {
                    return Err("Unknown or read-only model input upload".into());
                };
                if bytes.len() > limit {
                    return Err("Invalid model input upload extent/access".into());
                }
                execution.upload_sequence_bytes(slot, name, bytes)
            })
    }
    fn prepare_program_inputs(&self, program: &str, tokens: &[u32], history: &[u32]) -> Result<()> {
        let uploads = &self.buffer_uploads;
        self.batch_plans
            .prepare_inputs(program, tokens, history, |name, bytes| {
                let Some(&limit) = uploads.get(name) else {
                    return Err("Unknown or read-only model input upload".into());
                };
                if bytes.len() > limit {
                    return Err("Invalid model input upload extent/access".into());
                }
                self.upload_bytes(name, bytes)
            })
    }
    fn launch_program(&self, name: &str, phase: ExecutionPhase) -> Result<()> {
        self.execution.launch_program(name, phase)
    }
    fn launch_rows(&self, name: &str, rows: usize, phase: ExecutionPhase) -> Result<()> {
        self.execution.submit_program_rows(name, rows, phase)?;
        self.execution.sync()
    }
    fn upload_ids(&self, name: &str, ids: &[u32]) -> Result<()> {
        self.execution.upload_ids(name, ids)
    }
    fn upload_bytes(&self, name: &str, data: &[u8]) -> Result<()> {
        self.execution.upload_bytes(name, data)
    }
    fn read_control(&self, name: &str) -> Result<i32> {
        self.execution.read_control(name)
    }
    fn read_controls(&self, name: &str, count: usize) -> Result<Vec<u32>> {
        self.execution.read_controls(name, count)
    }
}

impl crate::model::RequestHandle for requests::RequestState {
    fn core(&self) -> &crate::model::RequestCore {
        &self.core
    }
    fn core_mut(&mut self) -> &mut crate::model::RequestCore {
        &mut self.core
    }
    fn prefix_statistics(&self) -> &crate::prefix::Statistics {
        requests::RequestState::prefix_statistics(self)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl crate::model::ModelProvider for ModelRuntime {
    fn capabilities(&self) -> crate::model::RuntimeCapabilities {
        let prefill_packet_capacity = self
            .manifest
            .batch_layout
            .as_ref()
            .map_or(1, |layout| layout.segment_tokens.max(1));
        let latency_prefill_capacity = self
            .manifest
            .prefill_plans
            .iter()
            .filter(|plan| !plan.stages.is_empty() && plan.min_tokens > 0)
            .map(|plan| plan.chunk_tokens)
            .max()
            .unwrap_or(prefill_packet_capacity);
        crate::model::RuntimeCapabilities {
            backend: crate::backend::Backend::Cuda,
            max_context: self.manifest.max_context,
            vocab: self.manifest.vocab,
            mtp_drafts: self
                .manifest
                .mtp
                .as_ref()
                .map_or(0, |s| s.default_verification_tokens - 1),
            batching_supported: !self.manifest.batch_profiles.is_empty(),
            prefill_packet_capacity,
            latency_prefill_capacity,
            deferred_image_parallelism: 0,
            prefix_cache_enabled: self.prefix_enabled(),
        }
    }
    fn expert_cache_statistics(&self) -> Option<crate::execution::ExpertCacheStatistics> {
        ModelRuntime::expert_cache_statistics(self)
    }
    fn frontend_assets(&self) -> &std::collections::BTreeMap<String, String> {
        &self.frontend_assets
    }
    fn scheduler_statistics(&self) -> crate::scheduler::Statistics {
        self.scheduling_statistics()
    }
    fn vision(&self) -> Option<&crate::vision::VisionSpec> {
        self.manifest.vision.as_ref()
    }
    fn speculation_statistics(&self) -> Option<&crate::mtp::Statistics> {
        self.speculation_statistics.as_ref()
    }
    fn prefix_statistics(&self) -> &crate::prefix::Statistics {
        &self.prefix_statistics
    }
    fn estimated_request_cost(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
    ) -> Result<crate::scheduler::Waiting> {
        self.waiting_cost(input, images)
    }
    fn request_hint(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
        audios: &[crate::audio::AudioInput],
    ) -> Result<crate::scheduler::RequestHint> {
        ModelRuntime::request_hint(self, input, images, audios)
    }
    fn estimated_hint_cost(
        &self,
        hint: &crate::scheduler::RequestHint,
    ) -> Result<crate::scheduler::Waiting> {
        self.hint_cost(hint)
    }
    fn share_prefill_checkpoint(
        &mut self,
        request: &mut crate::model::ProviderRequest,
        hint: &crate::scheduler::RequestHint,
    ) -> Result<bool> {
        ModelRuntime::share_prefill_checkpoint(self, request.downcast_mut()?, hint)
    }
    fn decode_admission_allowed(
        &self,
        active: &[&crate::model::ProviderRequest],
        prompt_tokens: usize,
        options: &crate::scheduler::Options,
    ) -> bool {
        let active: Vec<_> = active
            .iter()
            .filter_map(|r| r.downcast_ref::<requests::RequestState>())
            .collect();
        ModelRuntime::decode_admission_allowed(self, &active, prompt_tokens, options)
    }
    fn can_admit_borrowed(
        &mut self,
        input: &crate::model::AdmissionInput<'_>,
        options: &crate::scheduler::Options,
    ) -> Result<bool> {
        ModelRuntime::can_admit_borrowed(self, input, options)
    }
    fn start_request(
        &mut self,
        input: crate::model::GenerationInput,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<crate::model::ProviderRequest> {
        ModelRuntime::start_request(self, input, &cancelled).map(crate::model::ProviderRequest::new)
    }
    fn advance_requests(
        &mut self,
        requests: &mut [&mut crate::model::ProviderRequest],
        options: &crate::scheduler::Options,
    ) -> Result<Vec<crate::model::StepOutput>> {
        let mut reqs = requests
            .iter_mut()
            .map(|r| r.downcast_mut::<requests::RequestState>())
            .collect::<Result<Vec<_>>>()?;
        ModelRuntime::advance_requests(self, &mut reqs, options)
    }
    fn advance_requests_with(
        &mut self,
        requests: &mut [&mut crate::model::ProviderRequest],
        options: &crate::scheduler::Options,
        maintenance: &mut dyn FnMut(),
    ) -> Result<Vec<crate::model::StepOutput>> {
        let mut reqs = requests
            .iter_mut()
            .map(|r| r.downcast_mut::<requests::RequestState>())
            .collect::<Result<Vec<_>>>()?;
        ModelRuntime::advance_requests_with(self, &mut reqs, options, maintenance)
    }
    fn finish_request(
        &mut self,
        request: &mut crate::model::ProviderRequest,
        cache: bool,
    ) -> Result<()> {
        ModelRuntime::finish_request(self, request.downcast_mut()?, cache)
    }
    fn cached_prefix_tokens(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
    ) -> Result<usize> {
        self.prefix_match_tokens(input, images)
    }
    fn set_prefix_cache_hints(&mut self, positions: Vec<usize>) {
        self.prefix_hints = positions;
    }
    fn warmup_serving(&mut self, max_active: usize) -> Result<()> {
        ModelRuntime::warmup_serving(self, max_active)
    }
    fn warmup_idle_step(&mut self, max_active: usize) -> Result<bool> {
        ModelRuntime::warmup_idle_step(self, max_active)
    }
    fn generate(
        &mut self,
        input: &[u32],
        limit: usize,
        options: &crate::sampling::Options,
        cancelled: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        ModelRuntime::generate(self, input, None, limit, options, cancelled, emit)
    }
    fn generate_visual(
        &mut self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
        limit: usize,
        options: &crate::sampling::Options,
        cancelled: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        ModelRuntime::generate(self, input, Some(images), limit, options, cancelled, emit)
    }
}
pub fn run_model(
    manifest_path: &std::path::Path,
    requests_path: &std::path::Path,
    options: LoadOptions,
) -> Result<crate::model::Report> {
    let requests = crate::model::read(requests_path)?;
    ModelRuntime::load_with_options(manifest_path, options)?.benchmark(requests)
}

fn cuda_kv_cache_usage_ratio(
    active_kv: usize,
    gpu_free: usize,
    host_free: usize,
    device_prefix_bytes: usize,
    host_prefix_bytes: usize,
    integrated: bool,
    reserve_bytes: usize,
) -> Option<f64> {
    let reclaimable_free = requests::max_reclaimable_free(
        gpu_free,
        host_free,
        device_prefix_bytes,
        host_prefix_bytes,
        integrated,
    );
    crate::scheduler::compute_kv_cache_usage_ratio(active_kv, reclaimable_free, 0, reserve_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Requires a real model, fixture and exclusive GPU experiment lock"]
    fn multimodal_token_probe() {
        #[derive(serde::Deserialize)]
        struct Probe {
            model: std::path::PathBuf,
            input_tokens: Vec<u32>,
            images: Vec<crate::vision::ImageInput>,
            prefixes: Vec<Vec<u32>>,
            target_tokens: Vec<u32>,
            output: std::path::PathBuf,
        }
        let path = std::env::var("ORINFER_VISION_PROBE").expect("ORINFER_VISION_PROBE");
        let probe: Probe = crate::model::read(std::path::Path::new(&path)).unwrap();
        let mut model = crate::runtime::ModelRuntime::load(&probe.model).unwrap();
        let options = crate::sampling::Options {
            temperature: 0.,
            ..Default::default()
        };
        let mut generated = vec![];
        model
            .generate(
                &probe.input_tokens,
                Some(&probe.images),
                128,
                &options,
                || false,
                |id| {
                    generated.push(id);
                    ![248046, 248044].contains(&id)
                },
            )
            .unwrap();
        let mut checks = vec![];
        for prefix in &probe.prefixes {
            let mut input = probe.input_tokens.clone();
            input.extend(prefix);
            let mut selected = 0;
            model
                .generate(
                    &input,
                    Some(&probe.images),
                    1,
                    &options,
                    || false,
                    |id| {
                        selected = id;
                        true
                    },
                )
                .unwrap();
            let spec = model
                .manifest
                .buffers
                .iter()
                .find(|b| b.name == model.manifest.logits)
                .unwrap();
            let mut raw = vec![0u8; spec.bytes().unwrap()];
            // SAFETY: generate synchronized the producing stream; the host
            // allocation covers the complete validated logits buffer.
            unsafe {
                check(
                    sys::cuMemcpyDtoH_v2(
                        raw.as_mut_ptr().cast(),
                        model.execution.pointers[&model.manifest.logits],
                        raw.len(),
                    ),
                    "probe logits",
                )
                .unwrap();
            }
            let logits = floats(&raw, spec.dtype);
            assert!(logits.iter().all(|v| v.is_finite()));
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_z = f64::from(max)
                + logits
                    .iter()
                    .map(|&v| f64::from(v - max).exp())
                    .sum::<f64>()
                    .ln();
            let entry = |id: usize| {
                serde_json::json!({
                    "token_id":id,"logit":logits[id],"logprob":f64::from(logits[id])-log_z
                })
            };
            let mut ids: Vec<usize> = (0..logits.len()).collect();
            ids.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            checks.push(serde_json::json!({"prefix":prefix,"selected":selected,
                "top3":ids[..3].iter().map(|&id|entry(id)).collect::<Vec<_>>(),
                "targets":probe.target_tokens.iter().map(|&id|entry(id as usize)).collect::<Vec<_>>()
            }));
        }
        let result = serde_json::json!({"generated":generated,"checks":checks,
            "seed":crate::sampling::EVALUATION_SEED});
        use std::io::Write;
        let mut output = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&probe.output)
            .unwrap();
        output
            .write_all(serde_json::to_string_pretty(&result).unwrap().as_bytes())
            .unwrap();
        println!("{result}");
    }

    #[test]
    fn cuda_kv_cache_usage_ratio_accounts_for_integrated_host_cache_and_reserve() {
        // Unified memory (Orin): host prefix cache is reclaimable from the same pool as free RAM.
        let orin =
            cuda_kv_cache_usage_ratio(2 << 30, 3 << 30, 3 << 30, 1 << 30, 4 << 30, true, 1 << 30)
                .unwrap();
        // reclaimable_free = 3 + 1 + 4 = 8 GiB, available above 1 GiB reserve = 7 GiB -> 2 / (2 + 7).
        assert!((orin - (2.0 / 9.0)).abs() < 1e-9);

        // At reserve floor with no reclaimable prefix cache, an active node reports full occupancy.
        assert_eq!(
            cuda_kv_cache_usage_ratio(2 << 30, 1 << 30, 1 << 30, 0, 0, true, 1 << 30),
            Some(1.0)
        );

        // Discrete GPU: GPU free + device cache is bounded independently from host free + host cache.
        let discrete =
            cuda_kv_cache_usage_ratio(3 << 30, 4 << 30, 32 << 30, 2 << 30, 8 << 30, false, 1 << 30)
                .unwrap();
        // min(4+2, 32+8) = 6 GiB, available above 1 GiB reserve = 5 GiB -> 3 / (3 + 5).
        assert!((discrete - (3.0 / 8.0)).abs() < 1e-9);
    }
}
