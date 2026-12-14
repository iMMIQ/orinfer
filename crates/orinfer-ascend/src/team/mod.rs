//! Re-exports of backend-agnostic multi-rank execution group primitives from `orinfer-engine-core`.
pub use orinfer_engine_core::backend::execution_group::{
    CacheState, affinity, channel, host_release, preparation,
};
