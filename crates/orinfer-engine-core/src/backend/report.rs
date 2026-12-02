//! Backend-neutral load and residency statistics. Legacy report field names stay stable.
use super::DeviceInfo;
use crate::execution::GraphMode as CudaGraphMode;
use serde::Serialize;
pub struct LoadStats {
    pub resident_experts: crate::execution::ResidentExperts,
    pub manifest_sha256: String,
    pub device: DeviceInfo,
    pub load_to_ready_s: f64,
    pub load_stages: crate::model::LoadStages,
    pub verify_weights: bool,
    pub load_workers: usize,
    pub preloaded_modules: usize,
    pub registered_modules: usize,
    pub weight_io_hash_s: f64,
    pub weight_upload_s: f64,
    pub module_load_bind_s: f64,
    pub graph_capture_s: f64,
    pub cuda_graph: CudaGraphMode,
    pub captured_programs: Vec<String>,
    pub buffer_bytes: usize,
    pub buffer_capacity_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ExpertCacheStatistics {
    pub capacity_experts: usize,
    pub resident_experts: usize,
    pub transient_experts: usize,
    pub peak_transient_experts: usize,
    pub lookups: u64,
    pub hits: u64,
    pub evictions: u64,
    pub loaded_bytes: u64,
    /// Physical VMM pages include allocation-granule overhead and shared neighbors.
    pub mapped_bytes: usize,
    pub peak_mapped_bytes: usize,
}
