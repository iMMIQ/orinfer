use orinfer_model_sdk::{architecture::ExpertBank, model::Manifest};

#[cfg_attr(test, derive(serde::Deserialize, serde::Serialize))]
pub struct CreateRequest {
    /// Offline inspection retains all package bindings; runtime keeps only used kernels.
    #[cfg_attr(test, serde(default))]
    pub build_bindings: bool,
    #[cfg_attr(test, serde(default))]
    pub model_root: std::path::PathBuf,
    #[cfg_attr(test, serde(skip))]
    pub operands: crate::packet::Operands,
    /// Full CPU weight-table verification; structural checks are always required.
    #[cfg_attr(test, serde(default))]
    pub verify_weights: bool,
    pub config: serde_json::Value,
    pub architecture: String,
    pub compute_policy: String,
    pub expected_signature: serde_json::Value,
    pub metadata: Manifest,
    #[cfg_attr(test, serde(default))]
    pub expert_banks: Vec<ExpertBank>,
}

pub struct CreatedPlan {
    pub expert_banks: Vec<ExpertBank>,
    pub metadata: Manifest,
}
