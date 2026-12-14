//! Ascend 910B / CANN 9.2 native backend and DeepSeek-V4.1 provider.

pub use orinfer_engine_core::{
    architecture, artifact, audio, batch_plan, error, execution, host_rows, loader, logging, model,
    mtp, operators, prefix, sampling, scheduler, vision, weights,
};

pub mod backend {
    pub use orinfer_engine_core::backend::*;
    pub mod ascend;
}

pub(crate) mod executor;
pub mod models;
pub(crate) mod team;

/// Validate and materialize an Ascend schema-1 execution package during `package install`.
pub fn validate_installed_package(
    root: &std::path::Path,
    value: serde_json::Value,
) -> artifact::Result<()> {
    let package: models::deepseek_v41::provider::Package =
        serde_json::from_value(value).map_err(|e| e.to_string())?;
    operators::generated::materialize(root, &package.generated_assets)?;
    models::deepseek_v41::validation::validate_package(root, &package)
}
