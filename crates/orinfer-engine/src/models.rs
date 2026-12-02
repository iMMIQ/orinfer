//! Model-specific providers; device resources remain in backend implementations.
#[cfg(feature = "ascend")]
pub use orinfer_ascend::models::deepseek_v41;
