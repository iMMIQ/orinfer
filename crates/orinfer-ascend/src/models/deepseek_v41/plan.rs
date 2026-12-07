//! Native A2 plan identities, physical views and execution contract validation.
use super::*;

pub(super) fn load_spec(path: &Path, model_dir: &Path) -> Result<(Model, PathBuf, HashLayout)> {
    let path = path.canonicalize().map_err(|e| e.to_string())?;
    let base = path.parent().ok_or("Model plan has no parent")?.to_owned();
    let mut model: Model =
        crate::operators::shared_json::decode(&std::fs::read(&path).map_err(|e| e.to_string())?)?;
    if model.schema_version != 1
        || model.layers != 40
        || model.ranks.len() != 8
        || !(128..=524288).contains(&model.capacity)
        || !model.capacity.is_multiple_of(32)
        || !(4..=4096).contains(&model.packet_cache_capacity)
    {
        return Err("Expected complete 40-layer TP8 A2 plan with capacity <=524288".into());
    }
    let layout: HashLayout =
        serde_json::from_slice(&read_asset(&base, &model.engram)?).map_err(|e| e.to_string())?;
    if layout.config_sha256 != model.config.sha256 {
        return Err("Engram/config identity differs".into());
    }
    preflight(&model, &base)?;
    let mut checkpoint = Checkpoint::open(model_dir, &model.index.file)?;
    let mut checked = std::collections::BTreeSet::new();
    for definition in model
        .ranks
        .iter()
        .flat_map(|r| &r.buffers)
        .chain(model.vision.iter().flat_map(|v| v.definitions()))
    {
        if let Some(tensor) = &definition.prepared_tensor
            && checked.insert((&tensor.name, &tensor.dtype, &tensor.shape, definition.bytes))
        {
            let source = checkpoint.source(&tensor.name, &tensor.dtype, &tensor.shape)?;
            if source.bytes != definition.bytes {
                return Err("Prepared tensor byte extent differs".into());
            }
        }
    }
    model.graph_launches = batch::graph_launches(&model);
    Ok((model, base, layout))
}

/// Reject incomplete or mismatched packages before allocating resident weights.
pub(super) fn preflight(model: &Model, base: &Path) -> Result<()> {
    batch::validate(model)?;
    if let Some(copy_spans) = model.batch.as_ref().and_then(|b| b.copy_spans.as_deref()) {
        state::SpanCopier::preflight(base, copy_spans)?;
    }
    if let Some(c) = &model.device_inputs {
        c.preflight(model, base)?;
    }
    if let Some(sampling) = &model.sampling {
        sampling.preflight(base)?;
        if sampling.vocab * model.ranks.len() != 129280
            || model
                .batch
                .as_ref()
                .is_none_or(|b| sampling.capacity < b.output_capacity())
        {
            return Err("Sampling capacity/vocabulary differs from the target contract".into());
        }
        for rank in &model.ranks {
            for packet in rank
                .packets
                .iter()
                .filter(|p| p.role == super::PacketRole::Draft)
            {
                if sampling.coupled_draft != packet.sampling_controls.is_some() {
                    return Err("Draft sampling capability differs from the packet".into());
                }
                if let Some(name) = &packet.sampling_controls {
                    let stride = packet.draft_stride.ok_or("Sampling draft has no stride")?;
                    let bytes = model.batch.as_ref().unwrap().owners * stride * 16;
                    if !rank
                        .buffers
                        .iter()
                        .any(|b| b.name == *name && b.bytes == bytes)
                    {
                        return Err(
                            "Draft sampling controls differ from the physical layout".into()
                        );
                    }
                }
            }
        }
    }
    if let Some(vision) = &model.vision {
        vision.preflight(base)?;
    }
    let mut kernels = BTreeMap::<String, crate::backend::ascend::kernels::Spec>::new();
    let used: std::collections::BTreeSet<_> = model
        .ranks
        .iter()
        .flat_map(|r| &r.packets)
        .flat_map(|p| p.body.iter().chain(&p.head))
        .filter_map(|i| match i {
            Instruction::Kernel {
                manifest,
                uncompacted_manifest,
                ..
            } => Some(
                [Some(manifest.clone()), uncompacted_manifest.clone()]
                    .into_iter()
                    .flatten(),
            ),
            _ => None,
        })
        .flatten()
        .collect();
    let mut names = used.clone();
    for (slot, variants) in &model.row_selections {
        if !used.contains(slot) || variants.is_empty() {
            return Err("A2 row selection requires a used canonical slot".into());
        }
        let mut previous = 0;
        for variant in variants {
            if variant.min_rows <= previous
                || variant.min_rows > variant.max_rows
                || variant.max_rows > 8192
                || variant.multiple_of != 1
                || variant.kernels.len() != 1
            {
                return Err("Invalid or overlapping A2 row selections".into());
            }
            previous = variant.max_rows;
            names.extend(variant.kernels.iter().cloned());
        }
    }
    for name in names {
        let path = resolve_file(base, &name)?;
        let spec: crate::backend::ascend::kernels::Spec = crate::model::read(&path)?;
        spec.validate()?;
        spec.target.require_host(std::env::consts::ARCH)?;
        kernels.insert(name, spec);
    }
    for (slot, variants) in &model.row_selections {
        let source = &kernels[slot];
        let capacity = source
            .row_capacity()?
            .ok_or("A2 row selections require dynamic kernels")?;
        for variant in variants {
            let replacement = &kernels[&variant.kernels[0]];
            row_contract::validate_replacement(source, replacement)?;
            if variant.max_rows > capacity {
                return Err("A2 row selection exceeds its operator capacity".into());
            }
        }
    }
    for (rank_index, rank) in model.ranks.iter().enumerate() {
        if rank.rank as usize != rank_index {
            return Err("Rank order differs from TP topology".into());
        }
        let mut buffers = BTreeMap::new();
        for definition in &rank.buffers {
            if definition.bytes == 0 || buffers.contains_key(&definition.name) {
                return Err("Invalid/duplicate model buffer".into());
            }
            if let Some(view) = &definition.view {
                row_contract::view_offset(view, view.row_capacity.unwrap_or(1))?;
                let bytes = *buffers
                    .get(&view.parent)
                    .ok_or("Model view precedes its allocation")?;
                if view
                    .offset
                    .checked_add(definition.bytes)
                    .is_none_or(|end| end > bytes)
                    || definition.weight.is_some()
                    || definition.data.is_some()
                    || definition.prepared_weight.is_some()
                    || definition.prepared_tensor.is_some()
                {
                    return Err("Invalid model tensor view".into());
                }
            }
            let sources = usize::from(definition.weight.is_some())
                + usize::from(definition.data.is_some())
                + usize::from(definition.prepared_weight.is_some())
                + usize::from(definition.prepared_tensor.is_some());
            if sources > 1 {
                return Err("Model buffer has multiple weight sources".into());
            }
            buffers.insert(definition.name.clone(), definition.bytes);
            if let Some(file) = &definition.prepared_weight {
                let path = resolve_file(base, file)?;
                let metadata = std::fs::metadata(path).map_err(|e| e.to_string())?;
                if !metadata.is_file()
                    || metadata.len() != definition.bytes as u64
                    || definition.weight.is_some()
                    || definition.data.is_some()
                {
                    return Err("Prepared weight metadata differs".into());
                }
            }
        }
        if model.batch.is_none() {
            validate_dispatch(&rank.packets)?;
        }
        if rank
            .packets
            .iter()
            .map(|p| {
                (
                    p.role,
                    p.rows,
                    p.min_rows,
                    p.max_rows,
                    p.coordinates.draft_block,
                    p.coordinates.draft_swa_storage_rows,
                    p.draft_stride,
                )
            })
            .collect::<Vec<_>>()
            != model.ranks[0]
                .packets
                .iter()
                .map(|p| {
                    (
                        p.role,
                        p.rows,
                        p.min_rows,
                        p.max_rows,
                        p.coordinates.draft_block,
                        p.coordinates.draft_swa_storage_rows,
                        p.draft_stride,
                    )
                })
                .collect::<Vec<_>>()
        {
            return Err("TP ranks have different row contracts".into());
        }
        for packet in &rank.packets {
            if packet.rows == 0
                || packet.rows > 8192
                || packet.rows > model.capacity
                || packet.dispatch_max() > packet.rows
            {
                return Err("Invalid packet row capacity".into());
            }
            if packet.role == PacketRole::Target {
                replay::validate_packet(packet, model.batch.as_ref())?;
            }
            for coordinates in
                std::iter::once(&packet.coordinates).chain(packet.decoder_coordinates.as_ref())
            {
                coordinates.draft_storage_rows()?;
                if coordinates.image_rows.as_ref().is_some_and(|name| {
                    buffers.get(name.as_str()).copied() != Some(packet.rows * 4)
                }) {
                    return Err("Image row masks require full packet capacity".into());
                }
                if coordinates
                    .names()
                    .iter()
                    .any(|name| !buffers.contains_key(*name))
                {
                    return Err("Packet coordinate buffer is not defined".into());
                }
            }
            if packet.decoder_coordinates.as_ref().is_some_and(|c| {
                c.image_rows.is_some() && c.image_rows == packet.coordinates.image_rows
            }) {
                return Err("Image source and decoder masks must have distinct row domains".into());
            }
            branches::validate_instructions(&packet.body)?;
            branches::validate_instructions(&packet.head)?;
            let layers = packet
                .body
                .iter()
                .filter_map(|step| {
                    if let Instruction::Snapshot {
                        name,
                        diagnostic: false,
                        ..
                    } = step
                        && !model
                            .batch
                            .as_ref()
                            .and_then(|c| c.decoder_replay.as_ref())
                            .and_then(|c| c.source_ready.as_ref())
                            .is_some_and(|s| s == name)
                    {
                        Some(name.clone())
                    } else {
                        None
                    }
                })
                .collect::<std::collections::BTreeSet<_>>();
            let expected = match packet.role {
                PacketRole::Target => 0..40,
                PacketRole::Draft => 40..43,
            };
            if layers != expected.map(|i| format!("layer{i:02}")).collect() {
                return Err("A2 execution packet does not cover its declared layers".into());
            }
            let mut current_capacity = packet.rows;
            for instruction in packet.body.iter().chain(&packet.head) {
                if let Instruction::Embed {
                    destination,
                    first_column,
                    columns,
                    ..
                } = instruction
                {
                    let span = packet::embedding_span(*first_column, *columns)?;
                    if buffers.get(destination).copied() != Some(current_capacity * span.len()) {
                        return Err("Embedding input geometry differs".into());
                    }
                }
                if let Instruction::LimitRows { rows } = instruction {
                    if packet.min_rows == 0 {
                        return Err("Decode packets cannot truncate their rows".into());
                    }
                    bounded_rows(current_capacity, current_capacity, *rows)?;
                    current_capacity = *rows;
                }
                if let Instruction::Kernel {
                    manifest,
                    uncompacted_manifest,
                    buffers: bindings,
                    fixed_rows,
                    row_expression,
                    owner_work,
                    owners,
                } = instruction
                {
                    let spec = &kernels[manifest];
                    if let Some(fallback) = uncompacted_manifest {
                        replay::validate_fallback(spec, &kernels[fallback])?;
                    }
                    let expected = if owner_work.is_some() {
                        4096
                    } else if *owners {
                        let contract = model
                            .batch
                            .as_ref()
                            .ok_or("Owner head requires batch contract")?;
                        if packet.batch_decode || packet.draft_stride.is_some() {
                            contract.owners
                        } else {
                            contract.output_capacity()
                        }
                    } else {
                        row_contract::kernel_rows(
                            current_capacity,
                            current_capacity,
                            *fixed_rows,
                            row_expression.as_ref(),
                        )?
                    };
                    if owner_work.is_some() != spec.op.starts_with("private_rows.") {
                        return Err("Owner dispatch and AOT identity differ".into());
                    }
                    if let Some(grid) = owner_work {
                        let c = model.batch.as_ref().ok_or("Missing owner contract")?;
                        let owner_capacity = bindings
                            .first()
                            .map(|table| c.token_capacity(table, packet.rows))
                            .transpose()?
                            .unwrap_or(packet.rows);
                        if *owners
                            || fixed_rows.is_some()
                            || row_expression.is_some()
                            || bindings.len() < 3
                            || c.work.get(&bindings[0]) != Some(grid)
                            || !c.pointers.contains_key(&bindings[1])
                            || bindings[2] != c.active
                            || spec.parameters["_owner_token_capacity"].as_u64()
                                != Some(owner_capacity as u64)
                        {
                            return Err("Owner kernel/table/row contract differs".into());
                        }
                        let accesses: Vec<batch::Access> =
                            serde_json::from_value(spec.parameters["_owner_access"].clone())
                                .map_err(|e| e.to_string())?;
                        let mapping = &c.pointers[&bindings[1]];
                        if accesses.is_empty()
                            || !accesses.iter().any(|a| a.write)
                            || accesses.iter().any(|a| {
                                a.column >= mapping.len()
                                    || c.columns[mapping[a.column]]
                                        .decode
                                        .is_some_and(|d| d != packet.batch_decode)
                                    || c.columns[mapping[a.column]]
                                        .max_rows
                                        .is_some_and(|cap| packet.dispatch_max() > cap)
                            })
                        {
                            return Err("Invalid owner pointee access contract".into());
                        }
                    }

                    if spec
                        .row_capacity()?
                        .is_some_and(|cap| packet.min_rows == 0 || cap != expected)
                        || ((fixed_rows.is_some() || row_expression.is_some())
                            && spec.row_capacity()?.is_none())
                    {
                        return Err("Packet/AOT dynamic row capacities differ".into());
                    }
                    if bindings.len() != spec.operands.len() {
                        return Err("Packet/AOT operand count differs".into());
                    }
                    for (binding, operand) in bindings.iter().zip(&spec.operands) {
                        let bytes = buffers.get(binding).copied();
                        let required = operand.bytes()?;
                        let compatible =
                            if operand.access == crate::backend::ascend::kernels::Access::Scratch {
                                bytes.is_some_and(|size| size >= required)
                            } else {
                                bytes == Some(required)
                            };
                        if !compatible {
                            return Err(format!("{binding}: packet/AOT byte extent differs"));
                        }
                    }
                    for variant in model.row_selections.get(manifest).into_iter().flatten() {
                        for (binding, operand) in
                            bindings.iter().zip(&kernels[&variant.kernels[0]].operands)
                        {
                            if operand.access == crate::backend::ascend::kernels::Access::Scratch
                                && buffers[binding] < operand.bytes()?
                            {
                                return Err(format!(
                                    "{binding}: selected scratch exceeds allocation"
                                ));
                            }
                        }
                    }
                }
                if let Instruction::Gather { fp32, int32, .. }
                | Instruction::Exchange { fp32, int32, .. } = instruction
                {
                    gather_element(*fp32, *int32)?;
                }
                if let Instruction::Gather {
                    elements,
                    fixed_rows,
                    elements_expression,
                    ..
                }
                | Instruction::Reduce {
                    elements,
                    fixed_rows,
                    elements_expression,
                    ..
                }
                | Instruction::Exchange {
                    elements,
                    fixed_rows,
                    elements_expression,
                    ..
                } = instruction
                {
                    let capacity =
                        if matches!(instruction, Instruction::Gather { owners: true, .. }) {
                            model
                                .batch
                                .as_ref()
                                .ok_or("Owner gather requires batch contract")?
                                .owners
                        } else {
                            current_capacity
                        };
                    row_contract::elements(
                        usize::try_from(*elements).map_err(|_| "Collective count overflow")?,
                        capacity,
                        capacity,
                        *fixed_rows,
                        elements_expression.as_ref(),
                    )?;
                }
                if let Instruction::Exchange {
                    source,
                    destination,
                    elements,
                    fp32,
                    int32,
                    ..
                } = instruction
                {
                    let bytes = elements
                        .checked_mul(gather_element(*fp32, *int32)?.bytes())
                        .and_then(|v| v.checked_mul(model.ranks.len() as u64))
                        .ok_or("Model exchange extent overflow")?;
                    if *elements == 0
                        || buffers
                            .get(source.as_str())
                            .is_none_or(|&v| bytes > v as u64)
                        || buffers
                            .get(destination.as_str())
                            .is_none_or(|&v| bytes > v as u64)
                    {
                        return Err("Model exchange exceeds its buffers".into());
                    }
                }
                if let Instruction::W4 {
                    rows,
                    input,
                    output,
                    experts,
                    name,
                    buffers: bindings,
                    workspace,
                    groups,
                    expected_expert_rows,
                    weight_layout,
                    ..
                }
                | Instruction::W4A4 {
                    rows,
                    input,
                    output,
                    experts,
                    name,
                    buffers: bindings,
                    workspace,
                    groups,
                    expected_expert_rows,
                    weight_layout,
                    ..
                }
                | Instruction::W8 {
                    rows,
                    input,
                    output,
                    experts,
                    name,
                    buffers: bindings,
                    workspace,
                    groups,
                    expected_expert_rows,
                    weight_layout,
                    ..
                } = instruction
                {
                    let split_int4 = matches!(instruction, Instruction::W4A4 { .. });
                    let weight_int8 = matches!(instruction, Instruction::W8 { .. });
                    if !weight_int8 && *weight_layout == W4Layout::Nz {
                        return Err("W4 grouped weights require ND or transposed NZ storage".into());
                    }
                    if split_int4 && (*weight_layout != W4Layout::TransposedNz || groups.is_none())
                    {
                        return Err(
                            "Split INT4 requires a transposed NZ bank and device groups".into()
                        );
                    }
                    let (routed_experts, selected) = match packet.role {
                        PacketRole::Target => (384, 6),
                        PacketRole::Draft => (128, 3),
                    };
                    if *experts != routed_experts / model.ranks.len()
                        || *rows != current_capacity * selected * if split_int4 { 2 } else { 1 }
                        || !input.is_multiple_of(256)
                        || !output.is_multiple_of(32)
                    {
                        return Err("W4 model geometry differs from the routed packet".into());
                    }
                    w4_plan_rows(
                        *rows,
                        *rows,
                        *expected_expert_rows,
                        groups.is_some(),
                        packet.body.iter().chain(&packet.head).any(|step| {
                            matches!(step, Instruction::Route { groups, .. } if groups.contains(name))
                        }),
                    )?;
                    if expected_expert_rows.is_some() {
                        // Capacity-keyed W4/W4A4/W8 operands bind fixed pointers once at capacity:
                        // reject dynamic row-dependent views and any pairwise overlap within the op,
                        // while allowing static disjoint workspace aliases (e.g. up.partial -> down.partial).
                        let mut ranges: Vec<(&str, usize, usize)> = Vec::new();
                        for name in bindings.iter().chain(groups.iter()).chain([workspace]) {
                            let mut cur = name.as_str();
                            let mut off = 0usize;
                            let bytes = buffers
                                .get(cur)
                                .copied()
                                .ok_or("Missing capacity W4 operand buffer")?;
                            let mut depth = 0usize;
                            while let Some(view) = rank
                                .buffers
                                .iter()
                                .find(|b| b.name == cur)
                                .and_then(|b| b.view.as_ref())
                            {
                                if view.offset_expression.is_some() || view.row_capacity.is_some() {
                                    return Err(
                                        "Capacity W4 operands require static allocations".into()
                                    );
                                }
                                off = off
                                    .checked_add(view.offset)
                                    .ok_or("Capacity W4 view offset overflow")?;
                                cur = view.parent.as_str();
                                depth += 1;
                                if depth > rank.buffers.len() {
                                    return Err("Cyclic capacity W4 view".into());
                                }
                            }
                            let end = off
                                .checked_add(bytes)
                                .ok_or("Capacity W4 operand range overflow")?;
                            if ranges
                                .iter()
                                .any(|&(root, s, e)| root == cur && off < e && s < end)
                            {
                                return Err(
                                    "Capacity W4 operands must not overlap within an instruction"
                                        .into(),
                                );
                            }
                            ranges.push((cur, off, end));
                        }
                    }
                    let packed_shape = match (weight_int8, weight_layout) {
                        (true, W4Layout::Nd) => vec![*experts, *input, *output],
                        (true, W4Layout::Nz) => vec![*experts, output / 32, input / 16, 16, 32],
                        (true, W4Layout::TransposedNz) => {
                            vec![*experts, input / 32, output / 16, 16, 32]
                        }
                        (false, W4Layout::Nd) => vec![*experts, *input, output / 2],
                        (false, W4Layout::TransposedNz) => {
                            vec![*experts, input / 64, output / 16, 16, 32]
                        }
                        (false, W4Layout::Nz) => {
                            return Err(
                                "W4 grouped weights require ND or transposed NZ storage".into()
                            );
                        }
                    };
                    let packed = rank.buffers.iter().find(|b| b.name == bindings[1]);
                    if packed.is_none_or(|b| {
                        b.prepared_tensor
                            .as_ref()
                            .map_or(*weight_layout != W4Layout::Nd, |t| {
                                t.dtype != "I8" || t.shape != packed_shape
                            })
                    }) {
                        return Err("W4 prepared tensor differs from its physical layout".into());
                    }
                    let extents = [
                        rows * input / if split_int4 { 2 } else { 1 },
                        experts * input * output / if weight_int8 { 1 } else { 2 },
                        experts * output * if weight_int8 { 2 } else { 8 },
                        experts * output * 4,
                        rows * 4,
                        rows * output * 2,
                    ];
                    if bindings
                        .iter()
                        .zip(extents)
                        .any(|(name, bytes)| buffers.get(name).copied() != Some(bytes))
                        || buffers.get(workspace).is_none_or(|&bytes| {
                            bytes
                                < if *weight_layout == W4Layout::Nd && !weight_int8 {
                                    100663808
                                } else {
                                    1
                                }
                        })
                        || groups
                            .as_ref()
                            .is_some_and(|name| buffers.get(name).copied() != Some(experts * 8))
                    {
                        return Err("W4 packet operand/workspace extent differs".into());
                    }
                }
            }
        }
    }
    Ok(())
}

pub(super) fn gather_element(fp32: bool, int32: bool) -> Result<Element> {
    match (fp32, int32) {
        (true, false) => Ok(Element::Float32),
        (false, true) => Ok(Element::Int32),
        (false, false) => Ok(Element::Bfloat16),
        (true, true) => Err("AllGather has conflicting element types".into()),
    }
}

pub(super) fn w4_plan_rows(
    capacity: usize,
    actual: usize,
    hint: Option<usize>,
    device_groups: bool,
    host_routed: bool,
) -> Result<usize> {
    if hint.is_some_and(|n| n == 0 || i64::try_from(n).is_err()) {
        return Err("Invalid W4 expert row estimate".into());
    }
    if hint.is_some() {
        if !device_groups || host_routed {
            return Err("Capacity W4 execution requires device-owned routing counts".into());
        }
        Ok(capacity)
    } else {
        Ok(actual)
    }
}

pub(super) fn bounded_rows(actual: usize, capacity: usize, limit: usize) -> Result<usize> {
    if actual == 0 || actual > capacity || limit == 0 || limit > capacity {
        return Err("Compacted row extent exceeds its packet capacity".into());
    }
    Ok(actual.min(limit))
}

pub(super) fn validate_dispatch(packets: &[Packet]) -> Result<()> {
    let Some(decode) = packets.first() else {
        return Err("Missing A2 decode packet".into());
    };
    if decode.rows != 1 || decode.min_rows != 0 || decode.dispatch_max() != 1 || packets.len() < 2 {
        return Err("Expected single-row decode followed by prefill ranges".into());
    }
    validate_row_ranges(&packets[1..].iter().collect::<Vec<_>>(), 2, None)
}

pub(super) fn validate_row_ranges(
    packets: &[&Packet],
    first: usize,
    capacity: Option<usize>,
) -> Result<()> {
    let mut next = first;
    for packet in packets {
        if packet.min_rows != next
            || packet.dispatch_max() < next
            || packet.dispatch_max() > packet.rows
            || capacity.is_some_and(|c| packet.rows != c)
        {
            return Err("A2 prefill ranges must be ordered, contiguous and disjoint".into());
        }
        next = packet.dispatch_max() + 1;
    }
    if packets.is_empty() || capacity.is_some_and(|c| next != c + 1) {
        return Err("A2 row ranges do not cover their declared capacity".into());
    }
    Ok(())
}

/// Drop DSpark draft packets, unreachable draft buffers, and rejection sampling
/// when `--mtp-drafts 0` disables speculative decoding. Must run after `preflight`
/// so package structural validation still checks the published execution package.
pub(super) fn prune_disabled_draft(model: &mut Model) {
    for rank in &mut model.ranks {
        rank.packets.retain(|p| p.role != PacketRole::Draft);
    }
    if let Some(sampling) = &mut model.sampling {
        sampling.rejection = None;
    }
    let contract = model.batch.as_ref();
    let mut live_all = std::collections::BTreeSet::<String>::new();
    for rank in &mut model.ranks {
        let mut live = std::collections::BTreeSet::<String>::new();
        if let Some(c) = contract {
            live.insert(c.active.clone());
            live.insert(c.endpoints.clone());
            for state in &c.state {
                live.insert(state.buffer.clone());
            }
            if let Some(replay) = &c.decoder_replay {
                for state in &replay.decoder_state {
                    live.insert(state.buffer.clone());
                }
            }
        }
        for packet in &rank.packets {
            for name in packet.coordinates.names() {
                live.insert(name.to_owned());
            }
            if let Some(coords) = &packet.decoder_coordinates {
                for name in coords.names() {
                    live.insert(name.to_owned());
                }
            }
            live.extend(packet.reset.iter().cloned());
            live.insert(packet.best_value.clone());
            live.insert(packet.best_index.clone());
            if let Some(name) = &packet.logits {
                live.insert(name.clone());
            }
            if let Some(name) = &packet.confidence {
                live.insert(name.clone());
            }
            if let Some(name) = &packet.sampling_controls {
                live.insert(name.clone());
            }
            for step in packet.body.iter().chain(&packet.head) {
                match step {
                    Instruction::Gather {
                        source,
                        destination,
                        ..
                    }
                    | Instruction::Exchange {
                        source,
                        destination,
                        ..
                    }
                    | Instruction::Reduce {
                        source,
                        destination,
                        ..
                    } => {
                        live.insert(source.clone());
                        live.insert(destination.clone());
                    }
                    Instruction::Kernel {
                        buffers,
                        owner_work,
                        ..
                    } => {
                        live.extend(buffers.iter().cloned());
                        if owner_work.is_some()
                            && buffers.len() >= 2
                            && let Some(c) = contract
                            && let Some(mapping) = c.pointers.get(&buffers[1])
                        {
                            for &col in mapping {
                                if let Some(column) = c.columns.get(col) {
                                    live.insert(column.buffer.clone());
                                }
                            }
                        }
                    }
                    Instruction::W4 {
                        buffers,
                        workspace,
                        groups,
                        ..
                    }
                    | Instruction::W8 {
                        buffers,
                        workspace,
                        groups,
                        ..
                    }
                    | Instruction::W4A4 {
                        buffers,
                        workspace,
                        groups,
                        ..
                    } => {
                        live.extend(buffers.iter().cloned());
                        live.insert(workspace.clone());
                        if let Some(name) = groups {
                            live.insert(name.clone());
                        }
                    }
                    Instruction::Route {
                        indices,
                        gather,
                        restore,
                        groups,
                        ..
                    } => {
                        live.insert(indices.clone());
                        live.insert(gather.clone());
                        live.insert(restore.clone());
                        live.extend(groups.iter().cloned());
                    }
                    Instruction::Embed { destination, .. } => {
                        live.insert(destination.clone());
                    }
                    Instruction::Lookup {
                        values,
                        scales,
                        mask,
                        ..
                    } => {
                        live.insert(values.clone());
                        live.insert(scales.clone());
                        live.insert(mask.clone());
                    }
                    Instruction::Snapshot { buffer, .. } => {
                        live.insert(buffer.clone());
                    }
                    Instruction::Fork
                    | Instruction::Switch
                    | Instruction::Join
                    | Instruction::LimitRows { .. }
                    | Instruction::DecoderRows { .. } => {}
                }
            }
        }
        // Preserve parent buffers for every live view transitively.
        let parents: BTreeMap<String, String> = rank
            .buffers
            .iter()
            .filter_map(|b| b.view.as_ref().map(|v| (b.name.clone(), v.parent.clone())))
            .collect();
        let mut stack: Vec<String> = live.iter().cloned().collect();
        while let Some(name) = stack.pop() {
            if let Some(parent) = parents.get(&name)
                && live.insert(parent.clone())
            {
                stack.push(parent.clone());
            }
        }
        rank.buffers.retain(|b| live.contains(&b.name));
        live_all.extend(live);
    }
    if let Some(contract) = &mut model.batch {
        contract.private.retain(|name| live_all.contains(name));
    }
    model.graph_launches = batch::graph_launches(model);
}

#[cfg(test)]
mod prune_tests {
    use super::*;
    use std::collections::BTreeSet;

    fn coords(prefix: &str, draft_block: Option<usize>) -> packet::Coordinates {
        let n = |s: &str| format!("{prefix}{s}");
        packet::Coordinates {
            draft_block,
            draft_swa_storage_rows: None,
            input_ids: None,
            image_rows: None,
            device_indices: false,
            base_cos: n("base_cos"),
            base_sin: n("base_sin"),
            long_cos: n("long_cos"),
            long_sin: n("long_sin"),
            source_cos: n("source_cos"),
            source_sin: n("source_sin"),
            slots: n("slots"),
            c2_slots: n("c2_slots"),
            swa_indices: n("swa_indices"),
            source_swa_indices: None,
            c1_indices: n("c1_indices"),
            c2_indices: n("c2_indices"),
            c1_lengths: n("c1_lengths"),
            c2_lengths: n("c2_lengths"),
            ring: n("ring"),
            premix: n("premix"),
        }
    }

    fn def(name: &str, view: Option<&str>) -> Definition {
        Definition {
            name: name.into(),
            bytes: 64,
            view: view.map(|parent| View {
                parent: parent.into(),
                offset: 0,
                row_capacity: None,
                offset_expression: None,
            }),
            weight: None,
            data: None,
            prepared_weight: None,
            prepared_tensor: None,
        }
    }

    #[test]
    fn prune_disabled_draft_drops_draft_packets_and_weights_while_keeping_target_state() {
        let mut buffers = vec![
            def("active", None),
            def("endpoints", None),
            def("target.work", None),
            def("target.ptrs", None),
            def("target.weight", None),
            def("target.view_parent", None),
            def("target.view", Some("target.view_parent")),
            def("target.best_val", None),
            def("target.best_idx", None),
            def("cache.dspark.swa.0", None),
            def("dspark.draft.w.mtp.0.weight", None),
            def("dspark.draft.priv", None),
            def("dspark.draft.best_val", None),
            def("dspark.draft.best_idx", None),
        ];
        for name in coords("t.", None).names() {
            buffers.push(def(name, None));
        }
        for name in coords("dspark.draft.", Some(4)).names() {
            buffers.push(def(name, None));
        }
        let mut model = Model {
            schema_version: 1,
            layers: 40,
            capacity: 4096,
            packet_cache_capacity: 16,
            config: FileIdentity {
                file: "config.json".into(),
                tensor: None,
                sha256: "0".repeat(64),
            },
            index: FileIdentity {
                file: "index.json".into(),
                tensor: None,
                sha256: "0".repeat(64),
            },
            engram: FileIdentity {
                file: "engram.json".into(),
                tensor: None,
                sha256: "0".repeat(64),
            },
            rope: BTreeMap::new(),
            row_selections: BTreeMap::new(),
            batch: Some(batch::Contract {
                owners: 8,
                output_capacity: 64,
                verification_capacity: None,
                columns: vec![
                    batch::Column {
                        role: PacketRole::Target,
                        buffer: "cache.dspark.swa.0".into(),
                        row_bytes: None,
                        row_alignment: 1,
                        decode: None,
                        row_partition: None,
                        max_rows: None,
                        decoder: false,
                    },
                    batch::Column {
                        role: PacketRole::Draft,
                        buffer: "dspark.draft.priv".into(),
                        row_bytes: None,
                        row_alignment: 1,
                        decode: None,
                        row_partition: None,
                        max_rows: None,
                        decoder: false,
                    },
                ],
                private: vec!["cache.dspark.swa.0".into(), "dspark.draft.priv".into()],
                pointers: BTreeMap::from([("target.ptrs".into(), vec![0])]),
                active: "active".into(),
                endpoints: "endpoints".into(),
                work: BTreeMap::new(),
                work_ranges: BTreeMap::new(),
                partitioned_tables: BTreeMap::new(),
                prefill_quantum: None,
                state: vec![],
                verification_windows: BTreeMap::new(),
                decoder_replay: None,
                copy_spans: None,
            }),
            sampling: Some(crate::backend::ascend::sampling::Contract {
                capacity: 64,
                vocab: 16160,
                rng: "philox2x32-10-v1".into(),
                local: "local.json".into(),
                merge: "merge.json".into(),
                coupled_draft: true,
                processed_local: None,
                processed_merge: None,
                rejection: Some(crate::backend::ascend::sampling::RejectionContract {
                    pool_rows: 128,
                    stride: 16,
                    ranks: 8,
                    statistics: "s".into(),
                    merge_statistics: "m".into(),
                    normalize: "n".into(),
                    select: "sel".into(),
                }),
            }),
            device_inputs: None,
            vision: None,
            expert_placement: None,
            resolved_placement: None,
            graph_launches: BTreeSet::new(),
            ranks: vec![Rank {
                rank: 0,
                buffers,
                packets: vec![
                    Packet {
                        role: PacketRole::Target,
                        rows: 512,
                        min_rows: 1,
                        max_rows: Some(512),
                        coordinates: coords("t.", None),
                        decoder_coordinates: None,
                        body: vec![Instruction::Kernel {
                            manifest: "k.json".into(),
                            uncompacted_manifest: None,
                            buffers: vec![
                                "target.work".into(),
                                "target.ptrs".into(),
                                "target.weight".into(),
                                "target.view".into(),
                            ],
                            fixed_rows: None,
                            row_expression: None,
                            owner_work: Some(RowExpression::Rows),
                            owners: false,
                        }],
                        head: vec![],
                        reset: vec![],
                        best_value: "target.best_val".into(),
                        best_index: "target.best_idx".into(),
                        logits: None,
                        vocab_first: 0,
                        batch_decode: false,
                        replicated_output: false,
                        confidence: None,
                        draft_stride: None,
                        sampling_controls: None,
                    },
                    Packet {
                        role: PacketRole::Draft,
                        rows: 32,
                        min_rows: 4,
                        max_rows: Some(32),
                        coordinates: coords("dspark.draft.", Some(4)),
                        decoder_coordinates: None,
                        body: vec![Instruction::Kernel {
                            manifest: "d.json".into(),
                            uncompacted_manifest: None,
                            buffers: vec!["dspark.draft.w.mtp.0.weight".into()],
                            fixed_rows: None,
                            row_expression: None,
                            owner_work: None,
                            owners: false,
                        }],
                        head: vec![],
                        reset: vec![],
                        best_value: "dspark.draft.best_val".into(),
                        best_index: "dspark.draft.best_idx".into(),
                        logits: None,
                        vocab_first: 0,
                        batch_decode: false,
                        replicated_output: true,
                        confidence: None,
                        draft_stride: Some(16),
                        sampling_controls: None,
                    },
                ],
            }],
        };

        prune_disabled_draft(&mut model);
        assert_eq!(model.ranks[0].packets.len(), 1);
        assert_eq!(model.ranks[0].packets[0].role, PacketRole::Target);
        assert!(model.sampling.as_ref().unwrap().rejection.is_none());
        let kept: BTreeSet<&str> = model.ranks[0]
            .buffers
            .iter()
            .map(|b| b.name.as_str())
            .collect();
        assert!(kept.contains("target.weight"));
        assert!(kept.contains("target.view"));
        assert!(kept.contains("target.view_parent"));
        assert!(kept.contains("cache.dspark.swa.0"));
        assert!(!kept.iter().any(|n| n.starts_with("dspark.draft.")));
        assert_eq!(
            model.batch.as_ref().unwrap().private,
            vec!["cache.dspark.swa.0".to_string()]
        );
    }
}
