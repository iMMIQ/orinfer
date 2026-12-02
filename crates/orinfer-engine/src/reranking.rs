//! Independent causal reranking through the shared native CUDA executor.
#[cfg(feature = "cuda")]
pub use orinfer_cuda::reranking::*;

#[cfg(not(feature = "cuda"))]
mod disabled {
    use crate::{artifact::Result, execution::LoadOptions};
    pub use orinfer_model_sdk::reranking::Spec;
    use serde::Serialize;
    use std::{collections::BTreeMap, path::Path};

    pub use crate::embedding::Statistics;

    #[derive(Debug, Serialize)]
    pub struct Score {
        pub no_logit: f32,
        pub yes_logit: f32,
        pub logit_difference: f64,
        pub relevance_score: f64,
    }

    pub struct Model(());

    impl Model {
        pub fn load(_path: &Path, _options: LoadOptions) -> Result<Self> {
            Err("Reranking execution requires the cuda backend feature".into())
        }
        pub fn max_context(&self) -> usize {
            0
        }
        pub fn spec(&self) -> &Spec {
            unreachable!()
        }
        pub fn frontend_assets(&self) -> &BTreeMap<String, String> {
            unreachable!()
        }
        pub fn statistics(&self) -> &Statistics {
            unreachable!()
        }
        pub fn score_many(&mut self, _inputs: &[&[u32]]) -> Result<Vec<Score>> {
            Err("Reranking execution requires the cuda backend feature".into())
        }
        pub fn score(&mut self, _tokens: &[u32]) -> Result<Score> {
            Err("Reranking execution requires the cuda backend feature".into())
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub use disabled::*;
