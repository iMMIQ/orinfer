//! Flash Next runtime adapter and immutable CPU lookup owned by the model package.
use crate::{CreateRequest, CreatedPlan, adapter::Adapter, artifact::Result, model::Manifest};
use orinfer_model_sdk::{architecture::BatchSegment, packet};

mod batching;
mod draft_batch;
mod inputs;
mod mixed;

/// Large prefill profiles use compact views of one stable 4096-row arena.
pub(super) fn arena_width(tokens: usize) -> usize {
    if tokens >= 256 { 4096 } else { tokens }
}

struct Flash {
    manifest: Manifest,
    inputs: inputs::Inputs,
    operands: crate::packet::Operands,
}

impl Adapter for Flash {
    fn prefetch_inputs(&self, tokens: &[u32], history: &[u32]) {
        self.inputs.prefetch(tokens, history, 4096);
    }

    fn batch_operation(
        &self,
        segments: &[BatchSegment],
        operation: packet::BatchOperation,
        include_plan: bool,
    ) -> Result<packet::BatchPlan> {
        let result = match operation {
            packet::BatchOperation::Ordinary => self.batch(segments, include_plan),
            packet::BatchOperation::Verification => {
                let plan = mixed::verification_plan(&self.manifest, segments, include_plan)?;
                Ok((plan, vec![]))
            }
            packet::BatchOperation::MixedVerification => {
                let plan = mixed::mixed_verification_plan(&self.manifest, segments, include_plan)?;
                Ok((plan, vec![]))
            }
            packet::BatchOperation::MixedRows { prefills } => {
                let plan = mixed::mixed_rows_plan(
                    &self.manifest,
                    segments,
                    usize::from(prefills),
                    include_plan,
                )?;
                Ok((plan, vec![]))
            }
            packet::BatchOperation::Draft
            | packet::BatchOperation::Warm
            | packet::BatchOperation::DraftHead
            | packet::BatchOperation::WarmHead => {
                let plan = draft_batch::plan(&self.manifest, segments, operation, include_plan)?;
                Ok((plan, vec![]))
            }
            packet::BatchOperation::Commit => {
                let spec = self.manifest.mtp.as_ref().ok_or("Missing MTP adapter")?;
                let mut owners = std::collections::BTreeSet::new();
                if segments.is_empty() || segments.len() > 128 {
                    return Err("Invalid MTP commit packet size".into());
                }
                let mut plan = vec![];
                for segment in segments {
                    if !owners.insert(segment.slot)
                        || !spec.batch_verification_tokens.contains(&segment.tokens)
                    {
                        return Err("Invalid or repeated MTP commit segment".into());
                    }
                    let restore = spec
                        .verification_plan(segment.tokens)
                        .ok_or("Missing MTP commit profile")?;
                    if include_plan {
                        crate::packet::append(
                            &self.manifest,
                            &mut plan,
                            &restore.restore_program,
                            segment.tokens,
                            Some(segment.slot),
                            &Default::default(),
                        )?;
                    }
                }
                Ok((plan, vec![]))
            }
        }?;
        crate::packet::indirect(&self.manifest, segments, &self.operands, result)
    }

    fn visual(
        &self,
        tokens: &[u32],
        images: &[orinfer_model_sdk::architecture::ImageGrid],
        capacity: usize,
    ) -> Result<(Vec<i32>, Vec<u32>)> {
        crate::vision::layout(
            self.manifest
                .vision
                .as_ref()
                .ok_or("Model has no vision adapter")?,
            tokens,
            images,
            capacity,
        )
    }

    fn prepare(
        &self,
        program: &str,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<Vec<(String, Vec<u8>)>> {
        if program == "batch_target"
            && tokens.len() > 1
            && self
                .manifest
                .batch_layout
                .as_ref()
                .is_some_and(|l| l.segment_tokens > 0)
        {
            return self.inputs.prepare_for("target", tokens, history, 4096);
        }
        if let Some(warm) = self.manifest.mtp.as_ref().and_then(|s| {
            s.warm_plans
                .iter()
                .find(|p| p.program == program && p.min_tokens > 0)
        }) {
            if !warm.accepts(tokens.len()) {
                return Err("Invalid dynamic warm extent".into());
            }
            return self
                .inputs
                .prepare_for("mtp_warm", tokens, history, warm.tokens);
        }
        let verification = self
            .manifest
            .mtp
            .as_ref()
            .map_or(&[][..], |s| s.verification_plans.as_slice());
        let (program, capacity) = inputs::layout(
            &self.manifest.prefill_plans,
            verification,
            program,
            tokens.len(),
        )?;
        self.inputs.prepare_for(program, tokens, history, capacity)
    }

    fn prepare_batch(
        &self,
        items: &[(&str, &[u32], &[u32])],
    ) -> Result<Vec<Vec<(String, Vec<u8>)>>> {
        if items.len() <= 1 {
            return items
                .iter()
                .map(|&(program, tokens, history)| self.prepare(program, tokens, history))
                .collect();
        }
        let has_segments = self
            .manifest
            .batch_layout
            .as_ref()
            .is_some_and(|l| l.segment_tokens > 0);
        let verification = self
            .manifest
            .mtp
            .as_ref()
            .map_or(&[][..], |s| s.verification_plans.as_slice());
        let mut resolved = Vec::with_capacity(items.len());
        let mut all_target = true;
        for &(program, tokens, history) in items {
            if program == "batch_target" && tokens.len() > 1 && has_segments {
                resolved.push((tokens, history, 4096));
            } else {
                let (kind, cap) = inputs::layout(
                    &self.manifest.prefill_plans,
                    verification,
                    program,
                    tokens.len(),
                )?;
                if kind == "target" {
                    resolved.push((tokens, history, cap));
                } else {
                    all_target = false;
                    break;
                }
            }
        }
        if all_target {
            self.inputs.prepare_batch_target(&resolved)
        } else {
            items
                .iter()
                .map(|&(program, tokens, history)| self.prepare(program, tokens, history))
                .collect()
        }
    }

    fn batch(&self, segments: &[BatchSegment], include_plan: bool) -> Result<packet::BatchPlan> {
        Ok((
            if include_plan {
                batching::plan(&self.manifest, segments)?
            } else {
                vec![]
            },
            batching::state_bindings(&self.manifest, segments)?,
        ))
    }
}

pub(crate) fn create(request: CreateRequest) -> Result<crate::registry::Built> {
    let inputs = inputs::Inputs::open(
        &request.model_root,
        request
            .metadata
            .input_assets
            .as_ref()
            .ok_or("Missing CPU input assets")?,
        request.verify_weights,
    )?;
    let mut metadata = request.metadata;
    if metadata.programs.contains_key("flash_decode/packet/inputs")
        && !metadata.batch_profiles.is_empty()
        && !metadata.batch_profiles.contains(&1)
    {
        metadata.batch_profiles.insert(0, 1);
    }
    let created = CreatedPlan {
        expert_banks: request.expert_banks,
        metadata: metadata.clone(),
    };
    Ok((
        Box::new(Flash {
            manifest: metadata,
            inputs,
            operands: request.operands,
        }),
        created,
    ))
}
