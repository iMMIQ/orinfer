//! Shared backend-neutral device accounting, KV cache, and inventory contracts.
pub mod arena;
pub mod execution_group;
pub mod growth;
pub mod kv;
pub mod pressure;
pub mod program_cache;
pub mod report;
pub mod snapshot;
pub mod transfers;
pub mod values;

pub use orinfer_model_sdk::device::{Backend, DeviceInfo, GraphMode, Target};
pub use report::LoadStats;
pub use values::floats;

/// Symbol presence is diagnostic information, not a hardware capability promise.
#[derive(Debug, serde::Serialize)]
pub struct Inventory {
    pub backend: Backend,
    pub host_arch: String,
    pub device_count: u32,
    pub soc: Option<String>,
    pub runtime_library: String,
    pub api_symbols: Vec<String>,
    pub model_execution_available: bool,
}
