//! Independent complete-sequence multimodal decision readout through the native CUDA executor.
#[cfg(feature = "cuda")]
pub use orinfer_cuda::decision::*;

#[cfg(not(feature = "cuda"))]
mod disabled {
    use crate::{
        architecture::ImageGrid,
        artifact::Result,
        execution::LoadOptions,
        vision::{ImageInput, VisionSpec},
    };
    pub use orinfer_model_sdk::decision::{PrefixSplitSpec, Spec};
    use std::{collections::BTreeMap, path::Path, sync::Arc};

    pub use crate::embedding::Statistics;

    #[derive(Clone)]
    pub struct PreparedImage {
        pub grid: ImageGrid,
        pub feature_count: usize,
        pub cache_key: Option<[u8; 32]>,
        pub encoded_pixels: Option<Vec<u8>>,
        pub cached_features: Option<Arc<Vec<u8>>>,
    }

    pub struct BatchItem<'a> {
        pub images: &'a [PreparedImage],
        pub questions: &'a [&'a [u32]],
    }

    pub struct Model(());

    impl Model {
        pub fn load(_path: &Path, _options: LoadOptions) -> Result<Self> {
            Err("Decision execution requires the cuda backend feature".into())
        }
        pub fn max_context(&self) -> usize {
            0
        }
        pub fn spec(&self) -> &Spec {
            unreachable!()
        }
        pub fn vision(&self) -> Option<&VisionSpec> {
            None
        }
        pub fn frontend_assets(&self) -> &BTreeMap<String, String> {
            unreachable!()
        }
        pub fn statistics(&self) -> &Statistics {
            unreachable!()
        }
        pub fn encode_images(&mut self, _images: &[ImageInput]) -> Result<Vec<ImageGrid>> {
            Err("Decision execution requires the cuda backend feature".into())
        }
        pub fn score_prepared(
            &mut self,
            _tokens: &[u32],
            _grids: &[ImageGrid],
        ) -> Result<Vec<f32>> {
            Err("Decision execution requires the cuda backend feature".into())
        }
        pub fn score_batch<F>(
            &mut self,
            _items: &[BatchItem<'_>],
            _on_encoded_image: F,
        ) -> Result<Vec<Vec<Vec<f32>>>>
        where
            F: FnMut([u8; 32], ImageGrid, usize, Vec<u8>),
        {
            Err("Decision execution requires the cuda backend feature".into())
        }
        pub fn score_request(
            &mut self,
            _images: &[ImageInput],
            _questions: &[&[u32]],
        ) -> Result<Vec<Vec<f32>>> {
            Err("Decision execution requires the cuda backend feature".into())
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub use disabled::*;
