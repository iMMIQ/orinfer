//! Complete bidirectional embedding requests through the shared CUDA executor.
#[cfg(feature = "cuda")]
pub use orinfer_cuda::embedding::*;

#[cfg(not(feature = "cuda"))]
mod disabled {
    use crate::{artifact::Result, execution::LoadOptions};
    pub use orinfer_model_sdk::embedding::Spec;
    use serde::Serialize;
    use std::{collections::BTreeMap, path::Path};

    #[derive(Debug, Serialize)]
    pub struct Statistics {
        pub load_to_ready_s: f64,
        pub weight_bytes: usize,
        pub weight_arena_padding_bytes: usize,
        pub resident_weight_bytes: usize,
        pub effective_weight_bits: f64,
        pub allocated_bytes: usize,
    }

    pub struct Model(());

    impl Model {
        pub fn load(_path: &Path, _options: LoadOptions) -> Result<Self> {
            Err("Embedding execution requires the cuda backend feature".into())
        }
        pub fn spec(&self) -> &Spec {
            unreachable!()
        }
        pub fn vision(&self) -> Option<&crate::vision::VisionSpec> {
            None
        }
        pub fn max_context(&self) -> usize {
            0
        }
        pub fn frontend_assets(&self) -> &BTreeMap<String, String> {
            unreachable!()
        }
        pub fn statistics(&self) -> &Statistics {
            unreachable!()
        }
        pub fn embed(
            &mut self,
            _tokens: &[u32],
            _images: &[crate::vision::ImageInput],
            _feature_index: &[i32],
            _dimensions: Option<usize>,
        ) -> Result<Vec<f32>> {
            Err("Embedding execution requires the cuda backend feature".into())
        }
        pub fn embed_many(
            &mut self,
            _inputs: &[(&[u32], &[crate::vision::ImageInput], &[i32])],
            _dimensions: Option<usize>,
        ) -> Result<Vec<Vec<f32>>> {
            Err("Embedding execution requires the cuda backend feature".into())
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub use disabled::*;
