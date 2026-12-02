//! Device implementation boundary for model execution and diagnostics.
pub use orinfer_engine_core::backend::{Backend, DeviceInfo, GraphMode, Inventory, Target, floats};

#[cfg(feature = "ascend")]
pub use orinfer_ascend::backend::ascend;

pub fn inspect(backend: Backend) -> crate::artifact::Result<Inventory> {
    match backend {
        Backend::Ascend => {
            #[cfg(feature = "ascend")]
            {
                ascend::inspect()
            }
            #[cfg(not(feature = "ascend"))]
            {
                Err("Ascend discovery requires the ascend backend feature".into())
            }
        }
        Backend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                orinfer_cuda::backend::cuda::inspect()
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("CUDA discovery requires the cuda backend feature".into())
            }
        }
    }
}

pub fn has_quarantined_ascend_resources() -> bool {
    #[cfg(feature = "ascend")]
    {
        ascend::runtime::has_quarantined_resources()
    }
    #[cfg(not(feature = "ascend"))]
    {
        false
    }
}
