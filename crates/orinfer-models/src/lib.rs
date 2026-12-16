//! Native runtime model adapters hydrated from self-contained Schema-3 execution packages.
pub use orinfer_model_sdk::{artifact, execution, model, operators};
mod adapter;
mod cpu_lookup;
mod flash_next;
mod packet;
mod ple;
mod qwen_rows;
mod registry;
mod request;
mod sampling;
pub mod vision;

pub use adapter::Adapter;
use orinfer_model_sdk::catalog::Bindings;
pub use request::{CreateRequest, CreatedPlan};

/// Hydrate a registered runtime model adapter from an already-compiled Schema-3 plan.
pub fn create(
    mut request: CreateRequest,
    bindings: Bindings,
) -> artifact::Result<(Box<dyn Adapter>, CreatedPlan)> {
    request.operands = packet::Operands::from_kernels(&bindings.kernels);
    request.metadata.dynamic_batch_kernels = bindings.dynamic;
    let build_bindings = request.build_bindings;
    let sampling_bindings = bindings.kernels.iter().map(|k| k.name.clone()).collect();
    packet::register_indirect(&mut request.metadata);
    sampling::register(&mut request.metadata, &sampling_bindings)?;
    let (adapter, mut plan) = registry::create(request)?;
    let metadata = &mut plan.metadata;
    let mut used = model::execution_kernels(&metadata.programs, metadata.row_execution.as_ref());
    for bank in &plan.expert_banks {
        used.extend(bank.consumers.keys().cloned());
    }
    metadata.kernels = bindings
        .kernels
        .into_iter()
        .filter(|kernel| build_bindings || used.contains(&kernel.name))
        .collect();
    metadata
        .dynamic_batch_kernels
        .retain(|name, _| build_bindings || used.contains(name));
    Ok((adapter, plan))
}
