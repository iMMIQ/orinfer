//! Backend-neutral model runtime provider and request handle contracts.
use crate::{
    artifact::Result,
    backend::Backend,
    execution::ExpertCacheStatistics,
    model::{AdmissionInput, GenerationInput, RequestCore, StepOutput},
    mtp, prefix, sampling, scheduler, vision,
};
use std::{any::Any, collections::BTreeMap};

/// Static and session-scoped runtime capabilities advertised by a loaded model provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeCapabilities {
    pub backend: Backend,
    pub max_context: usize,
    pub vocab: usize,
    pub mtp_drafts: usize,
    pub batching_supported: bool,
    pub prefill_packet_capacity: usize,
    pub latency_prefill_capacity: usize,
    pub deferred_image_parallelism: usize,
    pub prefix_cache_enabled: bool,
}

impl RuntimeCapabilities {
    /// Image work that the provider defers to its shared execution cohort.
    /// Cache hits carry no encoder work and keep ordinary admission pacing.
    pub fn deferred_image_capacity(&self, cost: &scheduler::Waiting) -> usize {
        if cost.startup_s > 0. {
            self.deferred_image_parallelism
        } else {
            0
        }
    }
}

/// Backend-owned per-request state exposed behind a backend-agnostic handle.
pub trait RequestHandle {
    fn core(&self) -> &RequestCore;
    fn core_mut(&mut self) -> &mut RequestCore;
    fn prefix_statistics(&self) -> &prefix::Statistics;
    /// Native asynchronous encoders retain charged host media until consumed.
    fn has_pending_host_images(&self) -> bool {
        false
    }
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Type-erased request state consumed by the shared continuous serving loop.
pub struct ProviderRequest(Box<dyn RequestHandle>);

impl ProviderRequest {
    pub fn new<R: RequestHandle + 'static>(inner: R) -> Self {
        Self(Box::new(inner))
    }

    pub fn downcast_ref<R: 'static>(&self) -> Option<&R> {
        self.0.as_any().downcast_ref::<R>()
    }

    pub fn downcast_mut<R: 'static>(&mut self) -> Result<&mut R> {
        self.0
            .as_any_mut()
            .downcast_mut::<R>()
            .ok_or_else(|| "Request belongs to another backend".into())
    }

    pub fn retain_shared_prefixes_only(&mut self, full_prompt_shared: bool) {
        self.0
            .core_mut()
            .retain_shared_prefixes_only(full_prompt_shared);
    }

    pub fn set_constraint(&mut self, constraint: Box<dyn sampling::Constraint>) -> Result<()> {
        self.0.core_mut().set_constraint(constraint)
    }

    pub fn set_eos_tokens(&mut self, tokens: Vec<u32>) {
        self.0.core_mut().set_eos_tokens(tokens);
    }

    pub fn take_logprobs(&mut self) -> Vec<sampling::TokenLogprob> {
        self.0.core_mut().take_logprobs()
    }

    pub fn generated_tokens(&self) -> usize {
        self.0.core().generated_tokens()
    }

    pub fn decode_slack_s(&self, target_tpot_ms: f64) -> Option<f64> {
        self.0.core().decode_slack_s(target_tpot_ms)
    }

    pub fn is_prefilling(&self) -> bool {
        self.0.core().is_prefilling()
    }

    pub fn has_pending_host_images(&self) -> bool {
        self.0.has_pending_host_images()
    }

    pub fn remaining_prefill_tokens(&self) -> usize {
        self.0.core().remaining_prefill_tokens()
    }

    pub fn is_finished(&self) -> bool {
        self.0.core().is_finished()
    }

    pub fn constraint_finished(&self) -> bool {
        self.0.core().constraint_finished()
    }

    pub fn failure(&self) -> Option<&str> {
        self.0.core().failure()
    }

    pub fn prefix_statistics(&self) -> &prefix::Statistics {
        self.0.prefix_statistics()
    }

    pub fn speculation_statistics(&self) -> &mtp::Statistics {
        self.0.core().speculation_statistics()
    }
}

/// Thread-affine generation runtime implemented by each accelerator backend.
pub trait ModelProvider {
    fn capabilities(&self) -> RuntimeCapabilities;
    fn expert_cache_statistics(&self) -> Option<ExpertCacheStatistics>;
    fn frontend_assets(&self) -> &BTreeMap<String, String>;
    fn scheduler_statistics(&self) -> scheduler::Statistics;
    fn vision(&self) -> Option<&vision::VisionSpec>;
    fn speculation_statistics(&self) -> Option<&mtp::Statistics>;
    fn prefix_statistics(&self) -> &prefix::Statistics;

    fn estimated_request_cost(
        &self,
        input: &[u32],
        images: &[vision::ImageInput],
    ) -> Result<scheduler::Waiting>;

    fn request_hint(
        &self,
        input: &[u32],
        images: &[vision::ImageInput],
        audios: &[crate::audio::AudioInput],
    ) -> Result<scheduler::RequestHint>;

    fn estimated_hint_cost(&self, hint: &scheduler::RequestHint) -> Result<scheduler::Waiting>;

    fn share_prefill_checkpoint(
        &mut self,
        request: &mut ProviderRequest,
        hint: &scheduler::RequestHint,
    ) -> Result<bool>;

    fn decode_admission_allowed(
        &self,
        active: &[&ProviderRequest],
        prompt_tokens: usize,
        options: &scheduler::Options,
    ) -> bool;

    fn can_admit_borrowed(
        &mut self,
        input: &AdmissionInput<'_>,
        options: &scheduler::Options,
    ) -> Result<bool>;

    fn start_request(
        &mut self,
        input: GenerationInput,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<ProviderRequest>;

    fn advance_requests(
        &mut self,
        requests: &mut [&mut ProviderRequest],
        options: &scheduler::Options,
    ) -> Result<Vec<StepOutput>>;

    fn advance_requests_with(
        &mut self,
        requests: &mut [&mut ProviderRequest],
        options: &scheduler::Options,
        maintenance: &mut dyn FnMut(),
    ) -> Result<Vec<StepOutput>>;

    fn finish_request(&mut self, request: &mut ProviderRequest, cache: bool) -> Result<()>;

    fn cached_prefix_tokens(&self, input: &[u32], images: &[vision::ImageInput]) -> Result<usize>;

    fn set_prefix_cache_hints(&mut self, positions: Vec<usize>);

    fn warmup_serving(&mut self, max_active: usize) -> Result<()>;

    /// Advance one incremental post-ready warmup stage while the serving worker
    /// is idle. Returns `Ok(true)` if additional warmup stages remain.
    fn warmup_idle_step(&mut self, _max_active: usize) -> Result<bool> {
        Ok(false)
    }

    fn generate(
        &mut self,
        input: &[u32],
        limit: usize,
        options: &sampling::Options,
        cancelled: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize>;

    fn generate_visual(
        &mut self,
        input: &[u32],
        images: &[vision::ImageInput],
        limit: usize,
        options: &sampling::Options,
        cancelled: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize>;
}

/// Shared whole-request generation loop over persistent continuous-batching requests.
/// Returns `(delivered_tokens, eligible_for_prefix_cache)`.
pub fn drive_generation<R: std::ops::Deref<Target = RequestCore>>(
    request: &mut R,
    cancelled: &dyn Fn() -> bool,
    mut advance: impl FnMut(&mut R) -> Result<Vec<StepOutput>>,
    mut emit: impl FnMut(u32) -> bool,
) -> Result<(usize, bool)> {
    let mut delivered = 0;
    let mut stopped = false;
    while !request.is_finished() && !stopped {
        if cancelled() {
            return Err("Request cancelled during generation".into());
        }
        for step in advance(request)? {
            for token in step.tokens {
                delivered += 1;
                if !emit(token) {
                    stopped = true;
                    break;
                }
            }
        }
        if let Some(error) = request.failure() {
            return Err(error.to_owned());
        }
    }
    if let Some(error) = request.failure() {
        return Err(error.to_owned());
    }
    let cache =
        request.failure().is_none() && delivered == request.generated_tokens() && !cancelled();
    Ok((delivered, cache))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    struct DummyRequest {
        core: RequestCore,
        prefix: prefix::Statistics,
        pending_images: bool,
    }

    impl RequestHandle for DummyRequest {
        fn core(&self) -> &RequestCore {
            &self.core
        }
        fn core_mut(&mut self) -> &mut RequestCore {
            &mut self.core
        }
        fn prefix_statistics(&self) -> &prefix::Statistics {
            &self.prefix
        }
        fn has_pending_host_images(&self) -> bool {
            self.pending_images
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    struct OtherRequest {
        core: RequestCore,
        prefix: prefix::Statistics,
    }

    impl RequestHandle for OtherRequest {
        fn core(&self) -> &RequestCore {
            &self.core
        }
        fn core_mut(&mut self) -> &mut RequestCore {
            &mut self.core
        }
        fn prefix_statistics(&self) -> &prefix::Statistics {
            &self.prefix
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    #[test]
    fn provider_request_downcasts_safely_and_forwards_core_state() {
        let abandoned = Arc::new(Mutex::new(Vec::new()));
        let mut req = ProviderRequest::new(DummyRequest {
            core: RequestCore::new(
                1,
                3,
                Arc::clone(&abandoned),
                vec![10, 20, 30],
                8,
                sampling::Options::default(),
                1,
            ),
            prefix: prefix::Statistics {
                cached_tokens: 1,
                ..Default::default()
            },
            pending_images: true,
        });
        assert!(req.has_pending_host_images());
        assert_eq!(req.remaining_prefill_tokens(), 2);
        assert_eq!(req.prefix_statistics().cached_tokens, 1);
        assert!(req.downcast_ref::<DummyRequest>().is_some());
        assert!(req.downcast_ref::<OtherRequest>().is_none());
        assert!(req.downcast_mut::<OtherRequest>().is_err());
        req.downcast_mut::<DummyRequest>().unwrap().core.released = true;
        drop(req);
        assert!(abandoned.lock().unwrap().is_empty());
    }

    #[test]
    fn capabilities_gate_deferred_image_capacity_on_startup_work() {
        let caps = RuntimeCapabilities {
            backend: Backend::Ascend,
            max_context: 262_144,
            vocab: 129_280,
            mtp_drafts: 4,
            batching_supported: true,
            prefill_packet_capacity: 4096,
            latency_prefill_capacity: 4096,
            deferred_image_parallelism: 4,
            prefix_cache_enabled: true,
        };
        let cached = scheduler::Waiting {
            age_s: 0.0,
            remaining_s: 0.1,
            restore_s: 0.0,
            startup_s: 0.0,
            remaining_tokens: 16,
        };
        let cold = scheduler::Waiting {
            startup_s: 0.25,
            ..cached
        };
        assert_eq!(caps.deferred_image_capacity(&cached), 0);
        assert_eq!(caps.deferred_image_capacity(&cold), 4);
    }
}
