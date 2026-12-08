//! Shared dense/MoE decode packets with request-private recurrence and sparse attention.
use crate::{
    artifact::Result,
    execution::Invocation,
    model::{Manifest, Operation},
};
use orinfer_model_sdk::architecture::BatchSegment;
use std::collections::BTreeMap;

const CAPACITY: usize = 128;
const PREFIX: &str = "flash_decode";

fn private_role(column: &str, layer: usize) -> String {
    column.strip_prefix("State_").map_or_else(
        || column.to_owned(),
        |suffix| format!("State_{layer}_{suffix}"),
    )
}

pub(super) fn state_bindings(
    m: &Manifest,
    segments: &[BatchSegment],
) -> Result<orinfer_model_sdk::packet::StateBindings> {
    let Some(layout) = &m.batch_layout else {
        return Ok(vec![]);
    };
    if layout.state_columns.is_empty() {
        return Ok(vec![]);
    }
    if segments.iter().any(|s| s.tokens != 1) {
        super::mixed::validate_segments(m, segments)?;
        let decoders: Vec<_> = segments.iter().filter(|s| s.tokens == 1).cloned().collect();
        return state_bindings(m, &decoders);
    }
    // A prefill-only packet clears every decoder pointer in the shared table.
    if !segments.is_empty() {
        crate::packet::Rows::packet(segments, CAPACITY, CAPACITY)?;
    }
    let roles = crate::packet::layer_roles(m, 48, &layout.state_columns, |role, layer| {
        [private_role(role, layer)]
    });
    let mut result = crate::packet::private_bindings(segments, CAPACITY, &roles);
    let io = [
        Some("M1_Embedding".to_owned()),
        Some("M1_Ple".to_owned()),
        Some(m.position.clone()),
        Some(m.token.clone()),
        Some(m.status.clone()),
        Some(m.logits.clone()),
        m.vision.as_ref().map(|_| "Features".into()),
        m.vision.as_ref().map(|_| "FeatureIndex".into()),
        m.mtp.as_ref().map(|_| "MtpHiddenRing".into()),
        Some("State_ple".into()),
    ];
    result.extend(crate::packet::private_bindings(segments, CAPACITY, &io));
    Ok(result)
}

pub(super) fn plan(m: &Manifest, segments: &[BatchSegment]) -> Result<Vec<Invocation>> {
    if segments.iter().any(|s| s.tokens != 1) {
        return super::mixed::plan(m, segments);
    }
    crate::packet::Rows::packet(segments, CAPACITY, CAPACITY)?;
    unified_plan(m, segments)
}

fn unified_plan(m: &Manifest, segments: &[BatchSegment]) -> Result<Vec<Invocation>> {
    let rows = m
        .row_execution
        .as_ref()
        .ok_or("Missing decode specialization")?;
    let mut out = Vec::new();
    let append_rows = |out: &mut Vec<Invocation>, program: &str| -> Result<()> {
        out.extend(rows.specialize(
            program,
            &m.programs[program],
            &m.dynamic_batch_kernels,
            segments.len(),
        )?);
        Ok(())
    };
    let append_private = |out: &mut Vec<Invocation>, program: &str| -> Result<()> {
        for op in &m.programs[program] {
            let mut call = crate::packet::invocation(op.clone(), None, &BTreeMap::new());
            if let Operation::Kernel { name } = &call.operation {
                call.launch = Some(
                    m.dynamic_batch_kernels
                        .get(name)
                        .ok_or("Missing decode state launch")?
                        .launch(segments.len())?,
                );
            }
            out.push(call);
        }
        Ok(())
    };
    append_rows(&mut out, "flash_decode/packet/inputs")?;
    append_rows(&mut out, &format!("{PREFIX}/begin"))?;
    for layer in 0..48 {
        if layer == 1 {
            append_rows(&mut out, &format!("{PREFIX}/layer1/ple"))?;
            append_private(&mut out, "flash_decode_ple")?;
        }
        append_rows(&mut out, &format!("{PREFIX}/layer{layer}/pre"))?;
        append_private(&mut out, &format!("flash_decode_state/layer{layer}"))?;
        append_rows(&mut out, &format!("{PREFIX}/layer{layer}/post"))?;
    }
    append_rows(&mut out, "flash_decode/packet/end")?;
    append_rows(&mut out, &format!("{PREFIX}/head"))?;
    append_rows(&mut out, "flash_decode/packet/outputs")?;
    Ok(out)
}

#[cfg(test)]
#[path = "batching_tests.rs"]
mod tests;
