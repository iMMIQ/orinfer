//! Shared model runtime facade dispatching to enabled CUDA and Ascend backends.

pub use orinfer_engine_core::{
    architecture, audio, error, execution, host_rows, logging, mtp, prefix, sampling, scheduler,
    state, unified, vision,
};

pub mod artifact;
pub mod backend;
pub mod decision;
pub mod embedding;
pub mod model;
pub mod models;
pub mod operators;
pub mod reranking;

/// Legacy CUDA inference target. Package targets select execution backends.
pub const TARGET_DEVICE: &str = "Jetson AGX Orin 64GB";
pub const TARGET_ARCH: &str = "aarch64";
pub const CUDA_ARCH: &str = "sm_87";
pub const FIRST_MODEL: &str = "Qwen3.8-27B";
pub const STATUS: &str = "Rust/TileLang resident image/text inference with OpenAI Chat API";

/// Authoritative benchmark plan, embedded without duplicating its thresholds.
pub const BENCHMARK_PLAN: &str = include_str!("../../../configs/benchmark.json");

/// Authoritative JSON Schema for unified Schema-3 execution plans.
pub const UNIFIED_PLAN_SCHEMA: &str = include_str!("../../../configs/unified-plan-schema.json");
