//! AOT model programs: architecture-specific plans, parameterized Rust runtime facade.
pub use orinfer_engine_core::model::{
    AdmissionInput, GenerationInput, KvCache, KvGrowth, LoadStages, Manifest, Operation,
    PacketLayout, PlanReport, PrefillPlan, Probe, Report, Request, RequestReport, Requests,
    ScoreCase, ScoreReport, ScoreRequests, StepOutput, TensorIdentity, TokenProbability,
    ValidationReport, inspect_packet_layout, inspect_plan, media_layout, resolve_manifest,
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
enum Implementation {
    #[cfg(feature = "cuda")]
    Cuda(Box<orinfer_cuda::runtime::ModelRuntime>),
    #[cfg(feature = "ascend")]
    Ascend(Box<orinfer_ascend::models::deepseek_v41::provider::Runtime>),
    #[cfg(not(any(feature = "cuda", feature = "ascend")))]
    #[allow(dead_code)]
    None(std::convert::Infallible),
}

pub struct Model(Implementation);

macro_rules! dispatch {
    ($self:expr, |$inner:ident| $cuda:expr, $ascend:expr) => {
        match &$self.0 {
            #[cfg(feature = "cuda")]
            Implementation::Cuda($inner) => $cuda,
            #[cfg(feature = "ascend")]
            Implementation::Ascend($inner) => $ascend,
            #[cfg(not(any(feature = "cuda", feature = "ascend")))]
            Implementation::None(never) => match *never {},
        }
    };
    (mut $self:expr, |$inner:ident| $cuda:expr, $ascend:expr) => {
        match &mut $self.0 {
            #[cfg(feature = "cuda")]
            Implementation::Cuda($inner) => $cuda,
            #[cfg(feature = "ascend")]
            Implementation::Ascend($inner) => $ascend,
            #[cfg(not(any(feature = "cuda", feature = "ascend")))]
            Implementation::None(never) => match *never {},
        }
    };
}

#[cfg_attr(
    not(any(feature = "cuda", feature = "ascend")),
    allow(unused_variables)
)]
impl Model {
    pub fn expert_cache_statistics(&self) -> Option<crate::execution::ExpertCacheStatistics> {
        dispatch!(
            self,
            |inner| inner.expert_cache_statistics(),
            inner.expert_cache_statistics()
        )
    }
    pub fn frontend_assets(&self) -> &std::collections::BTreeMap<String, String> {
        dispatch!(
            self,
            |inner| &inner.frontend_assets,
            inner.frontend_assets()
        )
    }
    pub fn batching_supported(&self) -> bool {
        dispatch!(
            self,
            |inner| !inner.manifest.batch_profiles.is_empty(),
            inner.batching_supported()
        )
    }
    pub fn prefill_packet_capacity(&self) -> usize {
        dispatch!(
            self,
            |inner| inner
                .manifest
                .batch_layout
                .as_ref()
                .map_or(1, |layout| layout.segment_tokens.max(1)),
            inner.prefill_packet_capacity()
        )
    }
    pub fn latency_prefill_capacity(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Implementation::Cuda(inner) = &self.0
            && let Some(rows) = inner
                .manifest
                .prefill_plans
                .iter()
                .filter(|plan| !plan.stages.is_empty() && plan.min_tokens > 0)
                .map(|plan| plan.chunk_tokens)
                .max()
        {
            return rows;
        }
        self.prefill_packet_capacity()
    }
    pub fn scheduler_statistics(&self) -> crate::scheduler::Statistics {
        dispatch!(
            self,
            |inner| inner.scheduling_statistics(),
            inner.scheduler_statistics()
        )
    }
    pub fn estimated_request_cost(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
    ) -> Result<crate::scheduler::Waiting> {
        dispatch!(
            self,
            |inner| inner.waiting_cost(input, images),
            inner.estimated_request_cost(input, images)
        )
    }
    pub fn request_hint(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
        audios: &[crate::audio::AudioInput],
    ) -> Result<crate::scheduler::RequestHint> {
        dispatch!(
            self,
            |inner| inner.request_hint(input, images, audios),
            inner.request_hint(input, images, audios)
        )
    }
    pub fn estimated_hint_cost(
        &self,
        hint: &crate::scheduler::RequestHint,
    ) -> Result<crate::scheduler::Waiting> {
        dispatch!(
            self,
            |inner| inner.hint_cost(hint),
            inner.estimated_hint_cost(hint)
        )
    }
    pub fn share_prefill_checkpoint(
        &mut self,
        request: &mut RequestState,
        hint: &crate::scheduler::RequestHint,
    ) -> Result<bool> {
        dispatch!(
            mut self,
            |inner| inner.share_prefill_checkpoint(request.cuda_mut()?, hint),
            inner.share_prefill_checkpoint(request.ascend_mut()?, hint)
        )
    }
    pub fn prefix_cache_enabled(&self) -> bool {
        dispatch!(
            self,
            |inner| inner.prefix_enabled(),
            inner.prefix_cache_enabled()
        )
    }
    pub fn decode_admission_allowed(
        &self,
        active: &[&RequestState],
        prompt_tokens: usize,
        options: &crate::scheduler::Options,
    ) -> bool {
        dispatch!(
            self,
            |inner| {
                let active: Vec<_> = active.iter().filter_map(|r| r.cuda_ref()).collect();
                inner.decode_admission_allowed(&active, prompt_tokens, options)
            },
            {
                let active: Vec<_> = active.iter().filter_map(|r| r.ascend_ref()).collect();
                inner.decode_admission_allowed(&active, prompt_tokens, options)
            }
        )
    }
    pub fn can_admit(
        &mut self,
        input: &GenerationInput,
        options: &crate::scheduler::Options,
    ) -> Result<bool> {
        self.can_admit_borrowed(&AdmissionInput::from(input), options)
    }
    pub fn can_admit_borrowed(
        &mut self,
        input: &AdmissionInput<'_>,
        options: &crate::scheduler::Options,
    ) -> Result<bool> {
        dispatch!(
            mut self,
            |inner| inner.can_admit_borrowed(input, options),
            inner.can_admit_borrowed(input, options)
        )
    }
    /// Image work that the provider defers to its shared execution cohort.
    /// Cache hits carry no encoder work and keep ordinary admission pacing.
    pub fn deferred_image_capacity(&self, cost: &crate::scheduler::Waiting) -> usize {
        #[cfg(feature = "ascend")]
        if let Implementation::Ascend(inner) = &self.0
            && cost.startup_s > 0.
        {
            return inner.vision_parallelism();
        }
        let _ = cost;
        0
    }
    pub fn start_request(
        &mut self,
        input: GenerationInput,
        cancelled: impl Fn() -> bool,
    ) -> Result<RequestState> {
        dispatch!(
            mut self,
            |inner| inner.start_request(input, &cancelled).map(RequestState::cuda),
            inner
                .start_request(input, cancelled)
                .map(RequestState::ascend)
        )
    }
    pub fn advance_requests(
        &mut self,
        requests: &mut [&mut RequestState],
        options: &crate::scheduler::Options,
    ) -> Result<Vec<StepOutput>> {
        dispatch!(
            mut self,
            |inner| {
                let mut reqs = requests
                    .iter_mut()
                    .map(|r| r.cuda_mut())
                    .collect::<Result<Vec<_>>>()?;
                inner.advance_requests(&mut reqs, options)
            },
            {
                let mut reqs = requests
                    .iter_mut()
                    .map(|r| r.ascend_mut())
                    .collect::<Result<Vec<_>>>()?;
                inner.advance_requests(&mut reqs, options)
            }
        )
    }
    pub fn advance_requests_with(
        &mut self,
        requests: &mut [&mut RequestState],
        options: &crate::scheduler::Options,
        maintenance: impl FnOnce(),
    ) -> Result<Vec<StepOutput>> {
        dispatch!(
            mut self,
            |inner| {
                let mut reqs = requests
                    .iter_mut()
                    .map(|r| r.cuda_mut())
                    .collect::<Result<Vec<_>>>()?;
                inner.advance_requests_with(&mut reqs, options, maintenance)
            },
            {
                let mut reqs = requests
                    .iter_mut()
                    .map(|r| r.ascend_mut())
                    .collect::<Result<Vec<_>>>()?;
                inner.advance_requests_with(&mut reqs, options, maintenance)
            }
        )
    }
    pub fn finish_request(&mut self, request: &mut RequestState, cache: bool) -> Result<()> {
        dispatch!(
            mut self,
            |inner| inner.finish_request(request.cuda_mut()?, cache),
            inner.finish_request(request.ascend_mut()?, cache)
        )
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
                .map(|inner| Self(Implementation::Ascend(Box::new(inner))));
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
                .map(|inner| Self(Implementation::Cuda(Box::new(inner))))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = options;
            Err("CUDA model loading requires the cuda backend feature".into())
        }
    }
    pub fn max_context(&self) -> usize {
        dispatch!(
            self,
            |inner| inner.manifest.max_context,
            inner.max_context()
        )
    }
    pub fn mtp_drafts(&self) -> usize {
        dispatch!(
            self,
            |inner| inner
                .manifest
                .mtp
                .as_ref()
                .map_or(0, |s| s.default_verification_tokens - 1),
            inner.mtp_drafts()
        )
    }
    pub fn vocab(&self) -> usize {
        dispatch!(self, |inner| inner.manifest.vocab, inner.vocab())
    }
    pub fn vision(&self) -> Option<&crate::vision::VisionSpec> {
        dispatch!(self, |inner| inner.manifest.vision.as_ref(), inner.vision())
    }
    pub fn speculation_statistics(&self) -> Option<&crate::mtp::Statistics> {
        dispatch!(
            self,
            |inner| inner.speculation_statistics.as_ref(),
            inner.speculation_statistics()
        )
    }
    pub fn prefix_statistics(&self) -> &crate::prefix::Statistics {
        dispatch!(
            self,
            |inner| &inner.prefix_statistics,
            inner.prefix_statistics()
        )
    }
    pub fn cached_prefix_tokens(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
    ) -> Result<usize> {
        dispatch!(
            self,
            |inner| inner.prefix_match_tokens(input, images),
            inner.cached_prefix_tokens(input, images)
        )
    }
    pub fn set_prefix_cache_hints(&mut self, positions: Vec<usize>) {
        dispatch!(
            mut self,
            |inner| {
                inner.prefix_hints = positions;
            },
            inner.set_prefix_cache_hints(positions)
        )
    }
    pub fn warmup_serving(&mut self, max_active: usize) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        let _ = max_active;
        #[cfg(feature = "ascend")]
        let greedy = crate::sampling::Options {
            temperature: 0.0,
            ..Default::default()
        };
        dispatch!(
            mut self,
            |inner| inner.warmup_serving(max_active),
            inner
                .generate(&[0], 1, &greedy, || false, |_| true)
                .map(|_| ())
        )
    }
    pub fn generate(
        &mut self,
        input: &[u32],
        limit: usize,
        options: &crate::sampling::Options,
        cancelled: impl Fn() -> bool,
        emit: impl FnMut(u32) -> bool,
    ) -> Result<usize> {
        dispatch!(
            mut self,
            |inner| inner.generate(input, None, limit, options, cancelled, emit),
            inner.generate(input, limit, options, cancelled, emit)
        )
    }
    pub fn generate_visual(
        &mut self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
        limit: usize,
        options: &crate::sampling::Options,
        cancelled: impl Fn() -> bool,
        emit: impl FnMut(u32) -> bool,
    ) -> Result<usize> {
        dispatch!(
            mut self,
            |inner| inner.generate(input, Some(images), limit, options, cancelled, emit),
            inner.generate_visual(input, images, limit, options, cancelled, emit)
        )
    }
}
