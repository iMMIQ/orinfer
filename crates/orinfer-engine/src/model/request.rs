//! Backend-neutral request handle consumed by the shared continuous worker.
use crate::artifact::Result;
use orinfer_engine_core::model::RequestCore;

#[cfg(feature = "ascend")]
use orinfer_ascend::models::deepseek_v41::provider::Request as Ascend;
#[cfg(feature = "cuda")]
use orinfer_cuda::runtime::requests::RequestState as Cuda;

enum Implementation {
    #[cfg(feature = "cuda")]
    Cuda(Box<Cuda>),
    #[cfg(feature = "ascend")]
    Ascend(Box<Ascend>),
    #[cfg(not(any(feature = "cuda", feature = "ascend")))]
    #[allow(dead_code)]
    None(std::convert::Infallible),
}

pub struct RequestState(Implementation);

impl RequestState {
    #[cfg(feature = "cuda")]
    pub(super) fn cuda(inner: Cuda) -> Self {
        Self(Implementation::Cuda(Box::new(inner)))
    }
    #[cfg(feature = "ascend")]
    pub(super) fn ascend(inner: Ascend) -> Self {
        Self(Implementation::Ascend(Box::new(inner)))
    }
    #[cfg(feature = "cuda")]
    pub(super) fn cuda_mut(&mut self) -> Result<&mut Cuda> {
        match &mut self.0 {
            Implementation::Cuda(inner) => Ok(inner),
            #[cfg(feature = "ascend")]
            Implementation::Ascend(_) => Err("Request belongs to another backend".into()),
        }
    }
    #[cfg(feature = "ascend")]
    pub(super) fn ascend_mut(&mut self) -> Result<&mut Ascend> {
        match &mut self.0 {
            Implementation::Ascend(inner) => Ok(inner),
            #[cfg(feature = "cuda")]
            Implementation::Cuda(_) => Err("Request belongs to another backend".into()),
        }
    }
    #[cfg(feature = "cuda")]
    pub(super) fn cuda_ref(&self) -> Option<&Cuda> {
        match &self.0 {
            Implementation::Cuda(inner) => Some(inner),
            #[cfg(feature = "ascend")]
            Implementation::Ascend(_) => None,
        }
    }
    #[cfg(feature = "ascend")]
    pub(super) fn ascend_ref(&self) -> Option<&Ascend> {
        match &self.0 {
            Implementation::Ascend(inner) => Some(inner),
            #[cfg(feature = "cuda")]
            Implementation::Cuda(_) => None,
        }
    }
    fn core(&self) -> &RequestCore {
        match &self.0 {
            #[cfg(feature = "cuda")]
            Implementation::Cuda(inner) => &inner.core,
            #[cfg(feature = "ascend")]
            Implementation::Ascend(inner) => &inner.core,
            #[cfg(not(any(feature = "cuda", feature = "ascend")))]
            Implementation::None(never) => match *never {},
        }
    }
    fn core_mut(&mut self) -> &mut RequestCore {
        match &mut self.0 {
            #[cfg(feature = "cuda")]
            Implementation::Cuda(inner) => &mut inner.core,
            #[cfg(feature = "ascend")]
            Implementation::Ascend(inner) => &mut inner.core,
            #[cfg(not(any(feature = "cuda", feature = "ascend")))]
            Implementation::None(never) => match *never {},
        }
    }
    pub fn retain_shared_prefixes_only(&mut self, full_prompt_shared: bool) {
        self.core_mut()
            .retain_shared_prefixes_only(full_prompt_shared)
    }
    pub fn set_constraint(
        &mut self,
        constraint: Box<dyn crate::sampling::Constraint>,
    ) -> Result<()> {
        self.core_mut().set_constraint(constraint)
    }
    pub fn take_logprobs(&mut self) -> Vec<crate::sampling::TokenLogprob> {
        self.core_mut().take_logprobs()
    }
    pub fn generated_tokens(&self) -> usize {
        self.core().generated_tokens()
    }
    pub fn computed_prompt_tokens(&self) -> usize {
        self.core()
            .offset
            .saturating_sub(self.prefix_statistics().cached_tokens)
    }
    pub fn decode_slack_s(&self, target_tpot_ms: f64) -> Option<f64> {
        self.core().decode_slack_s(target_tpot_ms)
    }
    pub fn is_prefilling(&self) -> bool {
        self.core().is_prefilling()
    }
    /// Native asynchronous encoders retain charged host media until consumed.
    pub fn has_pending_host_images(&self) -> bool {
        match &self.0 {
            #[cfg(feature = "cuda")]
            Implementation::Cuda(_) => false,
            #[cfg(feature = "ascend")]
            Implementation::Ascend(inner) => inner.has_pending_host_images(),
            #[cfg(not(any(feature = "cuda", feature = "ascend")))]
            Implementation::None(never) => match *never {},
        }
    }
    pub fn remaining_prefill_tokens(&self) -> usize {
        self.core().remaining_prefill_tokens()
    }
    pub fn is_finished(&self) -> bool {
        self.core().is_finished()
    }
    pub fn constraint_finished(&self) -> bool {
        self.core().constraint_finished()
    }
    pub fn failure(&self) -> Option<&str> {
        self.core().failure()
    }
    pub fn prefix_statistics(&self) -> &crate::prefix::Statistics {
        match &self.0 {
            #[cfg(feature = "cuda")]
            Implementation::Cuda(inner) => inner.prefix_statistics(),
            #[cfg(feature = "ascend")]
            Implementation::Ascend(inner) => inner.prefix_statistics(),
            #[cfg(not(any(feature = "cuda", feature = "ascend")))]
            Implementation::None(never) => match *never {},
        }
    }
    pub fn speculation_statistics(&self) -> &crate::mtp::Statistics {
        self.core().speculation_statistics()
    }
}
