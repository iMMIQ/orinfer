//! Backend-agnostic engine primitives shared by CUDA and Ascend runtimes.

pub use orinfer_model_sdk::{architecture, state, unified};
pub mod artifact;
pub mod audio;
pub mod backend;
pub mod batch_plan;
pub mod error;
pub mod execution;
pub mod host_rows;
pub mod loader;
pub mod logging;
pub mod model;
pub mod mtp;
pub mod operators;
pub mod prefix;
pub mod sampling;
pub mod scheduler;
pub mod vision;
pub mod weights;
