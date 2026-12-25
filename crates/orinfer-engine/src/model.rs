//! AOT model programs: architecture-specific plans, parameterized Rust runtime facade.
pub use orinfer_engine_core::model::{
    AdmissionInput, GenerationInput, KvCache, KvGrowth, LoadStages, Manifest, ModelProvider,
    Operation, PacketLayout, PlanReport, PrefillPlan, Probe, Report, Request, RequestHandle,
    RequestReport, Requests, RuntimeCapabilities, ScoreCase, ScoreReport, ScoreRequests,
    StepOutput, TensorIdentity, TokenProbability, ValidationReport, inspect_packet_layout,
    inspect_plan, media_layout, resolve_manifest,
};

use crate::artifact::Result;
use crate::execution::LoadOptions;
use orinfer_engine_core::model::{read, validate_cuda_model};
use std::path::Path;

pub(crate) mod request;
pub use request::RequestState;

pub fn run(manifest: &Path, requests: &Path) -> Result<Report> {
    run_with_options(manifest, requests, LoadOptions::default())
}

pub fn run_with_options(manifest: &Path, requests: &Path, options: LoadOptions) -> Result<Report> {
    #[cfg(feature = "cuda")]
    {
        orinfer_cuda::runtime::run_model(manifest, requests, options)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (manifest, requests, options);
        Err("CUDA model runner requires the cuda backend feature".into())
    }
}

/// Verify all container layouts and payloads without CUDA or resident weight copies.
pub fn validate_model(path: &Path) -> Result<ValidationReport> {
    let descriptor = resolve_manifest(path)?;
    let raw: serde_json::Value = read(&descriptor)?;
    #[cfg(feature = "ascend")]
    if orinfer_ascend::models::deepseek_v41::provider::Runtime::recognizes(&raw) {
        return orinfer_ascend::models::deepseek_v41::validation::validate(&descriptor);
    }
    #[cfg(not(feature = "ascend"))]
    if raw.get("backend").and_then(|v| v.as_str()) == Some("ascend")
        || raw.get("architecture").and_then(|v| v.as_str()) == Some("deepseek_v41")
    {
        return Err("Ascend model validation requires the ascend backend feature".into());
    }
    validate_cuda_model(path)
}

pub fn score_with_options(
    path: &Path,
    requests: &Path,
    options: LoadOptions,
) -> Result<ScoreReport> {
    #[cfg(feature = "cuda")]
    {
        let input = read(requests)?;
        orinfer_cuda::runtime::ModelRuntime::load_with_options(path, options)?.score(input)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (path, requests, options);
        Err("Model scoring requires the cuda backend feature".into())
    }
}

/// Thread-affine resident model. All accelerator resources remain on the creating thread.
pub struct Model(Box<dyn ModelProvider>);

impl Model {
    pub fn from_provider(provider: Box<dyn ModelProvider>) -> Self {
        Self(provider)
    }

    pub fn capabilities(&self) -> RuntimeCapabilities {
        self.0.capabilities()
    }

    pub fn expert_cache_statistics(&self) -> Option<crate::execution::ExpertCacheStatistics> {
        self.0.expert_cache_statistics()
    }

    pub fn frontend_assets(&self) -> &std::collections::BTreeMap<String, String> {
        self.0.frontend_assets()
    }

    pub fn batching_supported(&self) -> bool {
        self.capabilities().batching_supported
    }

    pub fn prefill_packet_capacity(&self) -> usize {
        self.capabilities().prefill_packet_capacity
    }

    pub fn latency_prefill_capacity(&self) -> usize {
        self.capabilities().latency_prefill_capacity
    }

    pub fn scheduler_statistics(&self) -> crate::scheduler::Statistics {
        self.0.scheduler_statistics()
    }

    pub fn estimated_request_cost(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
    ) -> Result<crate::scheduler::Waiting> {
        self.0.estimated_request_cost(input, images)
    }

    pub fn request_hint(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
        audios: &[crate::audio::AudioInput],
    ) -> Result<crate::scheduler::RequestHint> {
        self.0.request_hint(input, images, audios)
    }

    pub fn estimated_hint_cost(
        &self,
        hint: &crate::scheduler::RequestHint,
    ) -> Result<crate::scheduler::Waiting> {
        self.0.estimated_hint_cost(hint)
    }

    pub fn share_prefill_checkpoint(
        &mut self,
        request: &mut RequestState,
        hint: &crate::scheduler::RequestHint,
    ) -> Result<bool> {
        self.0.share_prefill_checkpoint(request, hint)
    }

    pub fn prefix_cache_enabled(&self) -> bool {
        self.capabilities().prefix_cache_enabled
    }

    pub fn decode_admission_allowed(
        &self,
        active: &[&RequestState],
        prompt_tokens: usize,
        options: &crate::scheduler::Options,
    ) -> bool {
        self.0
            .decode_admission_allowed(active, prompt_tokens, options)
    }

    pub fn can_admit_borrowed(
        &mut self,
        input: &AdmissionInput<'_>,
        options: &crate::scheduler::Options,
    ) -> Result<bool> {
        self.0.can_admit_borrowed(input, options)
    }

    /// Image work that the provider defers to its shared execution cohort.
    /// Cache hits carry no encoder work and keep ordinary admission pacing.
    pub fn deferred_image_capacity(&self, cost: &crate::scheduler::Waiting) -> usize {
        self.capabilities().deferred_image_capacity(cost)
    }

    pub fn start_request(
        &mut self,
        input: GenerationInput,
        cancelled: impl Fn() -> bool,
    ) -> Result<RequestState> {
        self.0.start_request(input, &cancelled)
    }

    pub fn advance_requests(
        &mut self,
        requests: &mut [&mut RequestState],
        options: &crate::scheduler::Options,
    ) -> Result<Vec<StepOutput>> {
        self.0.advance_requests(requests, options)
    }

    pub fn advance_requests_with(
        &mut self,
        requests: &mut [&mut RequestState],
        options: &crate::scheduler::Options,
        maintenance: impl FnOnce(),
    ) -> Result<Vec<StepOutput>> {
        let mut maintenance = Some(maintenance);
        self.0.advance_requests_with(requests, options, &mut || {
            if let Some(run) = maintenance.take() {
                run();
            }
        })
    }

    pub fn finish_request(&mut self, request: &mut RequestState, cache: bool) -> Result<()> {
        self.0.finish_request(request, cache)
    }

    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_options(path, LoadOptions::default())
    }

    pub fn load_with_options(path: &Path, options: LoadOptions) -> Result<Self> {
        let descriptor = resolve_manifest(path)?;
        let raw: serde_json::Value = read(&descriptor)?;
        #[cfg(feature = "ascend")]
        if orinfer_ascend::models::deepseek_v41::provider::Runtime::recognizes(&raw) {
            return orinfer_ascend::models::deepseek_v41::provider::Runtime::load(path, options)
                .map(|inner| Self(Box::new(inner)));
        }
        #[cfg(not(feature = "ascend"))]
        if raw.get("backend").and_then(|v| v.as_str()) == Some("ascend")
            || raw.get("architecture").and_then(|v| v.as_str()) == Some("deepseek_v41")
        {
            return Err("Ascend model loading requires the ascend backend feature".into());
        }
        #[cfg(feature = "cuda")]
        {
            orinfer_cuda::runtime::ModelRuntime::load_with_options(path, options)
                .map(|inner| Self(Box::new(inner)))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = options;
            Err("CUDA model loading requires the cuda backend feature".into())
        }
    }

    pub fn max_context(&self) -> usize {
        self.capabilities().max_context
    }

    pub fn mtp_drafts(&self) -> usize {
        self.capabilities().mtp_drafts
    }

    pub fn vocab(&self) -> usize {
        self.capabilities().vocab
    }

    pub fn vision(&self) -> Option<&crate::vision::VisionSpec> {
        self.0.vision()
    }

    pub fn speculation_statistics(&self) -> Option<&crate::mtp::Statistics> {
        self.0.speculation_statistics()
    }

    pub fn prefix_statistics(&self) -> &crate::prefix::Statistics {
        self.0.prefix_statistics()
    }

    pub fn cached_prefix_tokens(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
    ) -> Result<usize> {
        self.0.cached_prefix_tokens(input, images)
    }

    pub fn set_prefix_cache_hints(&mut self, positions: Vec<usize>) {
        self.0.set_prefix_cache_hints(positions);
    }

    pub fn warmup_serving(&mut self, max_active: usize) -> Result<()> {
        self.0.warmup_serving(max_active)
    }

    pub fn warmup_idle_step(&mut self, max_active: usize) -> Result<bool> {
        self.0.warmup_idle_step(max_active)
    }

    pub fn generate(
        &mut self,
        input: &[u32],
        limit: usize,
        options: &crate::sampling::Options,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(u32) -> bool,
    ) -> Result<usize> {
        self.0
            .generate(input, limit, options, &cancelled, &mut emit)
    }

    pub fn generate_visual(
        &mut self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
        limit: usize,
        options: &crate::sampling::Options,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(u32) -> bool,
    ) -> Result<usize> {
        self.0
            .generate_visual(input, images, limit, options, &cancelled, &mut emit)
    }
}
