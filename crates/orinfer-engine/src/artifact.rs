//! Versioned, fixed-shape AOT fixtures and optional CUDA execution.
pub use orinfer_engine_core::artifact::*;

#[cfg(feature = "cuda")]
pub use orinfer_cuda::backend::cuda::RunReport;

#[cfg(not(feature = "cuda"))]
#[derive(Debug, serde::Serialize)]
pub struct RunReport {
    pub manifest_sha256: String,
}

#[cfg(feature = "cuda")]
pub fn run_artifact(path: &std::path::Path) -> Result<RunReport> {
    orinfer_cuda::backend::cuda::run(load(path)?)
}

#[cfg(not(feature = "cuda"))]
pub fn run_artifact(_path: &std::path::Path) -> Result<RunReport> {
    Err("Artifact execution requires the cuda backend feature".into())
}
