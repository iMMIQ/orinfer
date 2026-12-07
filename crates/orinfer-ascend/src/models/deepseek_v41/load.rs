//! Prepared physical weight loading and bounded stream-ordered transfers.
use super::*;
use std::collections::VecDeque;
pub(super) mod pipeline;

/// Validated load-time EP8 expert placement mapping (`perm[new_slot] = orig_expert_id`).
///
/// Permutes router rows (`gate.weight.{f32,bf16}`, `gate.bias`, `vision.gate.bias_vl`)
/// and loads each rank's 48 local MoE expert slices (`w1/w3` and `w2` packed/scale/assist)
/// directly from their original rank safetensors via zero-copy `pipeline::Upload` slices.
pub(in crate::models::deepseek_v41) struct ExpertPlacement {
    num_ranks: usize,
    total_experts: usize,
    experts_per_rank: usize,
    perms: BTreeMap<usize, Vec<u16>>,
    moe_tensors: BTreeMap<String, Vec<PreparedTensor>>,
}

pub(in crate::models::deepseek_v41) fn parse_moe_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("w.L")?;
    let (digits, tail) = rest.split_once('.')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let is_moe = (tail.starts_with("['w1', 'w3'].") || tail.starts_with("['w2']."))
        && (tail.ends_with(".packed") || tail.ends_with(".scale") || tail.ends_with(".assist"));
    is_moe.then(|| digits.parse().ok()).flatten()
}

pub(in crate::models::deepseek_v41) fn parse_gate_layer(name: &str) -> Option<usize> {
    if let Some(rest) = name.strip_prefix("w.layers.") {
        let (digits, tail) = rest.split_once('.')?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if tail.starts_with("ffn.gate.weight.") || tail.starts_with("ffn.gate.bias.") {
            return digits.parse().ok();
        }
    } else if let Some(rest) = name.strip_prefix("vision.layers.") {
        let (digits, tail) = rest.split_once('.')?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if tail == "ffn.gate.bias_vl" {
            return digits.parse().ok();
        }
    }
    None
}

fn validate_permutation(perm: &[u16], total_experts: usize) -> Result<()> {
    if perm.len() != total_experts {
        return Err(format!(
            "Expert placement length {} differs from {total_experts}",
            perm.len()
        ));
    }
    let mut seen = vec![false; total_experts];
    for &orig in perm {
        let idx = orig as usize;
        if idx >= total_experts || seen[idx] {
            return Err(format!(
                "Invalid or duplicate expert id {orig} in expert placement"
            ));
        }
        seen[idx] = true;
    }
    Ok(())
}

fn permute_rows(src: &[u8], perm: &[u16], row_bytes: usize) -> Result<Vec<u8>> {
    let expected = perm
        .len()
        .checked_mul(row_bytes)
        .ok_or("Router permutation byte overflow")?;
    if src.len() != expected {
        return Err("Router tensor byte extent differs from permutation".into());
    }
    let mut dst = vec![0u8; src.len()];
    for (new_slot, &orig_slot) in perm.iter().enumerate() {
        let s = orig_slot as usize * row_bytes;
        let d = new_slot * row_bytes;
        dst[d..d + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
    }
    Ok(dst)
}

fn read_exact_source(source: &crate::weights::TensorSource) -> Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let file =
        std::fs::File::open(&source.path).map_err(|e| format!("{}: {e}", source.path.display()))?;
    let mut buf = vec![0u8; source.bytes];
    file.read_exact_at(&mut buf, source.offset as u64)
        .map_err(|e| format!("{}: {e}", source.path.display()))?;
    Ok(buf)
}

impl ExpertPlacement {
    pub(in crate::models::deepseek_v41) fn resolve(
        ranks: &[Rank],
        plan_placement: Option<&BTreeMap<usize, Vec<u16>>>,
        env_path: Option<&Path>,
    ) -> Result<Option<Self>> {
        let perms: BTreeMap<usize, Vec<u16>> = if let Some(path) = env_path {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let raw: BTreeMap<String, Vec<u16>> =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            raw.into_iter()
                .map(|(k, v)| {
                    let layer = k
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid layer key {k:?} in expert placement"))?;
                    Ok((layer, v))
                })
                .collect::<Result<_>>()?
        } else if let Some(map) = plan_placement {
            map.clone()
        } else {
            return Ok(None);
        };
        if perms.is_empty() {
            return Ok(None);
        }
        let num_ranks = ranks.len();
        if num_ranks < 2 || ranks.iter().enumerate().any(|(i, r)| r.rank != i as u32) {
            return Err("Expert placement requires contiguous ranks 0..N".into());
        }
        let total_experts = perms
            .values()
            .next()
            .map(Vec::len)
            .ok_or("Empty expert placement")?;
        if total_experts == 0 || !total_experts.is_multiple_of(num_ranks) {
            return Err(format!(
                "Expert count {total_experts} is not divisible by {num_ranks} ranks"
            ));
        }
        let experts_per_rank = total_experts / num_ranks;
        for perm in perms.values() {
            validate_permutation(perm, total_experts)?;
        }
        let mut moe_tensors: BTreeMap<String, Vec<PreparedTensor>> = BTreeMap::new();
        for def in &ranks[0].buffers {
            let Some(layer) = parse_moe_layer(&def.name) else {
                continue;
            };
            if !perms.contains_key(&layer) {
                continue;
            }
            let Some(t0) = def.prepared_tensor.as_ref() else {
                return Err(format!(
                    "Expert placement requires prepared_tensor for {}",
                    def.name
                ));
            };
            if t0.shape.first().copied() != Some(experts_per_rank)
                || !def.bytes.is_multiple_of(experts_per_rank)
            {
                return Err(format!(
                    "MoE tensor {} shape {:?} does not match {experts_per_rank} experts/rank",
                    def.name, t0.shape
                ));
            }
            let mut per_rank = Vec::with_capacity(num_ranks);
            for rank in ranks {
                let rdef = rank
                    .buffers
                    .iter()
                    .find(|b| b.name == def.name)
                    .ok_or_else(|| format!("Missing {} on rank {}", def.name, rank.rank))?;
                let rt = rdef.prepared_tensor.as_ref().ok_or_else(|| {
                    format!(
                        "Missing prepared_tensor for {} on rank {}",
                        def.name, rank.rank
                    )
                })?;
                if rdef.bytes != def.bytes || rt.dtype != t0.dtype || rt.shape != t0.shape {
                    return Err(format!(
                        "Mismatched MoE tensor {} metadata on rank {}",
                        def.name, rank.rank
                    ));
                }
                per_rank.push(rt.clone());
            }
            moe_tensors.insert(def.name.clone(), per_rank);
        }
        Ok(Some(Self {
            num_ranks,
            total_experts,
            experts_per_rank,
            perms,
            moe_tensors,
        }))
    }
}

/// In-flight pinned storage stays within the session budget as DMA overlaps host copies.
const UPLOAD_CHUNK: usize = 8 << 20;
const UPLOAD_DEPTH: usize = 6;

pub(super) fn host_memory_budget(name: &str, default_mib: usize) -> Result<usize> {
    let mib = match std::env::var(name) {
        Ok(value) => value
            .parse::<usize>()
            .map_err(|_| format!("Invalid {name} MiB"))?,
        Err(std::env::VarError::NotPresent) => default_mib,
        Err(_) => return Err(format!("Invalid {name} environment")),
    };
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("{name} budget overflow"))
}
fn wait_in_flight(tickets: &mut VecDeque<Ticket>) -> Result<()> {
    while let Some(ticket) = tickets.pop_front() {
        ticket.wait()?;
    }
    Ok(())
}

/// Pipelined upload: submitted chunks overlap host copies with in-flight DMA.
pub(super) fn upload(session: &Session, buffer: &Buffer, data: &[u8]) -> Result<()> {
    if data.len() != buffer.bytes() {
        return Err("Model upload byte extent differs".into());
    }
    let mut tickets = VecDeque::new();
    for (chunk, bytes) in data.chunks(UPLOAD_CHUNK).enumerate() {
        tickets.push_back(session.upload(buffer, chunk * UPLOAD_CHUNK, bytes)?);
        if tickets.len() > UPLOAD_DEPTH {
            tickets.pop_front().unwrap().wait()?;
        }
    }
    wait_in_flight(&mut tickets)
}

pub(super) fn weight_layouts(
    definitions: &[Definition],
) -> Result<Vec<crate::backend::arena::ArenaLayout>> {
    let mut layouts = Vec::new();
    let mut group = Vec::new();
    let mut bytes = 0usize;
    for definition in definitions.iter().filter(|d| {
        d.view.is_none() && (d.prepared_tensor.is_some() || d.prepared_weight.is_some())
    }) {
        if !group.is_empty() && bytes.saturating_add(definition.bytes) > 1 << 30 {
            layouts.push(crate::backend::arena::ArenaLayout::from_sizes(
                group.drain(..),
            )?);
            bytes = 0;
        }
        bytes = bytes
            .checked_add(definition.bytes)
            .ok_or("Weight arena extent overflow")?;
        // HUGE_FIRST places large standalone weights on large-page boundaries.
        // Preserve that property inside the shared allocation as well.
        let alignment = if definition.bytes >= 2 << 20 {
            2 << 20
        } else {
            512
        };
        group.push((definition.name.as_str(), definition.bytes, alignment));
    }
    if !group.is_empty() {
        layouts.push(crate::backend::arena::ArenaLayout::from_sizes(
            group.into_iter(),
        )?);
    }
    Ok(layouts)
}

pub(super) fn weight_buffers(
    session: &Session,
    definitions: &[Definition],
    layouts: &[crate::backend::arena::ArenaLayout],
) -> Result<BTreeMap<String, Buffer>> {
    let sizes: BTreeMap<_, _> = definitions
        .iter()
        .map(|d| (d.name.as_str(), d.bytes))
        .collect();
    let mut buffers = BTreeMap::new();
    for layout in layouts {
        let owner = session.allocate(layout.allocation_bytes)?;
        let base = (layout.base(owner.pointer() as u64)? - owner.pointer() as u64) as usize;
        for (name, offset) in &layout.offsets {
            buffers.insert(
                name.clone(),
                owner.slice(base + offset, sizes[name.as_str()])?,
            );
        }
    }
    Ok(buffers)
}

impl Worker {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        session: Session,
        root: &RootInfo,
        rank: Rank,
        model: &Model,
        model_dir: &Path,
        package: &Path,
        layout: HashLayout,
        snapshots: bool,
        shared_tables: &SharedTables,
    ) -> Result<Self> {
        let start = Instant::now();
        let mut phases = LoadPhases::default();
        let t = Instant::now();
        let comm = Communicator::join(&session, root, rank.rank)?;
        phases.hccl_s = t.elapsed().as_secs_f64();
        let mut checkpoint = Checkpoint::open(model_dir, &model.index.file)?;
        let views = rank
            .buffers
            .iter()
            .filter_map(|definition| {
                definition
                    .view
                    .clone()
                    .map(|view| (definition.name.clone(), (view, definition.bytes)))
            })
            .collect();
        let mut buffers = BTreeMap::new();
        let needed = rank
            .buffers
            .iter()
            .filter(|b| b.view.is_none())
            .try_fold(0usize, |n, b| {
                n.checked_add(b.bytes).ok_or("Model byte estimate overflow")
            })?;
        let layouts = weight_layouts(&rank.buffers)?;
        let padding = layouts.iter().try_fold(0usize, |n, l| {
            n.checked_add(l.padding_bytes)
                .ok_or("Weight arena padding overflow")
        })?;
        let needed = needed
            .checked_add(padding)
            .ok_or("Weight arena budget overflow")?;
        let needed = needed
            .checked_add(
                model
                    .sampling
                    .as_ref()
                    .map(|s| s.bytes())
                    .transpose()?
                    .unwrap_or(0),
            )
            .ok_or("Sampling workspace budget overflow")?;
        let drafts_enabled = rank.packets.iter().any(|p| p.role == PacketRole::Draft);
        let needed = needed
            .checked_add(
                model
                    .device_inputs
                    .as_ref()
                    .map(|c| {
                        let batch = model
                            .batch
                            .as_ref()
                            .ok_or("Device input batch contract missing")?;
                        c.bytes(
                            &rank,
                            model.capacity,
                            batch.owners,
                            batch.output_capacity(),
                            drafts_enabled,
                        )
                    })
                    .transpose()?
                    .unwrap_or(0),
            )
            .ok_or("Device input memory budget overflow")?;
        let needed = needed
            .checked_add(
                model
                    .vision
                    .as_ref()
                    .map(vision::Program::device_bytes)
                    .transpose()?
                    .unwrap_or(0),
            )
            .ok_or("Model and vision memory size overflow")?;
        if needed > session.memory_info()?.0.saturating_sub(1 << 30) {
            return Err(format!(
                "Rank {} needs {needed} bytes plus 1 GiB headroom",
                rank.rank
            ));
        }
        let t = Instant::now();
        let mut weight_buffers = weight_buffers(&session, &rank.buffers, &layouts)?;
        phases.alloc_s += t.elapsed().as_secs_f64();
        let mut fills: Vec<Ticket> = Vec::new();
        let mut prepared = Vec::new();
        let growth = model
            .batch
            .as_ref()
            .map(|contract| super::memory::growth_layouts(contract, &rank.buffers))
            .transpose()?
            .unwrap_or_default();
        for definition in rank.buffers {
            if buffers.contains_key(&definition.name) || definition.bytes == 0 {
                return Err("Duplicate/empty model buffer".into());
            }
            let buffer = if let Some(view) = definition.view {
                if definition.weight.is_some()
                    || definition.data.is_some()
                    || definition.prepared_weight.is_some()
                    || definition.prepared_tensor.is_some()
                {
                    return Err("Model view cannot own weight data".into());
                }
                get(&buffers, &view.parent)?.slice(view.offset, definition.bytes)?
            } else {
                let t = Instant::now();
                let demand = growth.contains_key(&definition.name);
                let buffer = if let Some(buffer) = weight_buffers.remove(&definition.name) {
                    if demand {
                        return Err("Resident weight cannot be a growing state buffer".into());
                    }
                    buffer
                } else if demand {
                    session.reserve(definition.bytes)?
                } else {
                    session.allocate(definition.bytes)?
                };
                phases.alloc_s += t.elapsed().as_secs_f64();
                if let Some(file) = definition.prepared_weight {
                    let path = resolve_file(package, &file)?;
                    let metadata = std::fs::metadata(&path).map_err(|e| e.to_string())?;
                    if !metadata.is_file() || metadata.len() != definition.bytes as u64 {
                        return Err("Prepared weight metadata differs".into());
                    }
                    prepared.push(pipeline::Upload {
                        source: crate::weights::TensorSource {
                            path,
                            offset: 0,
                            bytes: definition.bytes,
                        },
                        buffer: buffer.clone(),
                    });
                } else if let Some(tensor) = definition.prepared_tensor {
                    if let Some(placement) = model.resolved_placement.as_deref()
                        && let Some(layer) = parse_moe_layer(&definition.name)
                        && let Some(perm) = placement.perms.get(&layer)
                    {
                        let rank_tensors =
                            placement.moe_tensors.get(&definition.name).ok_or_else(|| {
                                format!("Missing placement sources for {}", definition.name)
                            })?;
                        let mut src_sources = Vec::with_capacity(placement.num_ranks);
                        for pt in rank_tensors {
                            let s = checkpoint.source(&pt.name, &pt.dtype, &pt.shape)?;
                            if s.bytes != definition.bytes {
                                return Err("Prepared MoE tensor byte extent differs".into());
                            }
                            src_sources.push(s);
                        }
                        let expert_bytes = definition.bytes / placement.experts_per_rank;
                        let dst_base = rank.rank as usize * placement.experts_per_rank;
                        for local_slot in 0..placement.experts_per_rank {
                            let orig_id = perm[dst_base + local_slot] as usize;
                            let src_rank = orig_id / placement.experts_per_rank;
                            let src_local = orig_id % placement.experts_per_rank;
                            let src = &src_sources[src_rank];
                            prepared.push(pipeline::Upload {
                                source: crate::weights::TensorSource {
                                    path: src.path.clone(),
                                    offset: src.offset + src_local * expert_bytes,
                                    bytes: expert_bytes,
                                },
                                buffer: buffer.slice(local_slot * expert_bytes, expert_bytes)?,
                            });
                        }
                    } else if let Some(placement) = model.resolved_placement.as_deref()
                        && let Some(layer) = parse_gate_layer(&definition.name)
                        && let Some(perm) = placement.perms.get(&layer)
                    {
                        let source =
                            checkpoint.source(&tensor.name, &tensor.dtype, &tensor.shape)?;
                        if source.bytes != definition.bytes
                            || tensor.shape.first().copied() != Some(placement.total_experts)
                            || !definition.bytes.is_multiple_of(placement.total_experts)
                        {
                            return Err(
                                "Router tensor shape/size differs from expert placement".into()
                            );
                        }
                        let t = Instant::now();
                        let raw = read_exact_source(&source)?;
                        let row_bytes = definition.bytes / placement.total_experts;
                        let permuted = permute_rows(&raw, perm, row_bytes)?;
                        upload(&session, &buffer, &permuted)?;
                        phases
                            .matrix
                            .add(definition.bytes, t.elapsed().as_secs_f64());
                    } else {
                        let source =
                            checkpoint.source(&tensor.name, &tensor.dtype, &tensor.shape)?;
                        if source.bytes != definition.bytes {
                            return Err("Prepared tensor byte extent differs".into());
                        }
                        prepared.push(pipeline::Upload {
                            source,
                            buffer: buffer.clone(),
                        });
                    }
                } else if let Some(weight) = definition.weight {
                    let t = Instant::now();
                    let data = weights::load(&mut checkpoint, &weight)?;
                    upload(&session, &buffer, &data)?;
                    phases
                        .matrix
                        .add(definition.bytes, t.elapsed().as_secs_f64());
                } else if let Some(identity) = definition.data {
                    let t = Instant::now();
                    let data = read_asset(package, &identity)?;
                    upload(&session, &buffer, &data)?;
                    phases.data.add(definition.bytes, t.elapsed().as_secs_f64());
                } else if !demand {
                    // Fills are compute-stream ordered before every later use;
                    // deferring their waits keeps the transfer stream busy.
                    let t = Instant::now();
                    fills.push(session.fill(&buffer, 0)?);
                    phases.zero.add(definition.bytes, t.elapsed().as_secs_f64());
                }
                buffer
            };
            buffers.insert(definition.name, buffer);
        }
        let t = Instant::now();
        let loaded = pipeline::run(&session, prepared)?;
        phases.prepared.add(loaded.bytes, t.elapsed().as_secs_f64());
        if rank.rank == 0
            && let Some(placement) = model.resolved_placement.as_deref()
        {
            eprintln!(
                "A2 EP8 expert_placement active on {} layers ({} experts, {} ranks)",
                placement.perms.len(),
                placement.total_experts,
                placement.num_ranks
            );
        }
        eprintln!(
            "A2 rank {} weights ready after {:.3}s; arenas={}; padding_bytes={padding}; read_chunks={}; read_wait={:.3}s; upload={:.3}s",
            rank.rank,
            start.elapsed().as_secs_f64(),
            layouts.len(),
            loaded.chunks,
            loaded.read_wait_s,
            loaded.upload_s
        );
        let t = Instant::now();
        for ticket in &fills {
            ticket.wait()?;
        }
        phases.zero.seconds += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let tables = shared_tables
            .get_or_init(|| tables(model_dir, &model.index.file, &layout))
            .as_ref()
            .map_err(Clone::clone)?;
        let tables = Arc::clone(tables);
        let rope = model
            .rope
            .iter()
            .map(|(name, id)| Ok((name.clone(), read_asset(package, id)?)))
            .collect::<Result<_>>()?;
        phases.tables_s = t.elapsed().as_secs_f64();
        let batch = model.batch.as_ref().map(|contract| {
            batch::Runtime::new(
                contract.clone(),
                model.packet_cache_capacity,
                &rank.packets,
                &model.graph_launches,
            )
        });
        let vision = model
            .vision
            .as_ref()
            .map(|program| {
                vision::Encoder::from_program(&session, program, package, &mut checkpoint)
            })
            .transpose()?;
        let device_contract = model.device_inputs.clone();
        let input_rank = device_contract.as_ref().map(|_| Rank {
            rank: rank.rank,
            buffers: vec![],
            packets: rank.packets.clone(),
        });
        let span_copier = model
            .batch
            .as_ref()
            .and_then(|b| b.copy_spans.as_deref())
            .map(|path| state::SpanCopier::load(&session, package, path))
            .transpose()?;
        let mut worker = Self {
            device_inputs: None,
            span_copier,
            sampling: model
                .sampling
                .as_ref()
                .map(|s| crate::backend::ascend::sampling::Categorical::load(&session, package, s))
                .transpose()?,
            vision,
            growth,
            session,
            comm,
            buffers,
            views,
            row_selections: model.row_selections.clone(),
            w4: BTreeMap::new(),
            routed_w4: BTreeMap::new(),
            packets: BTreeMap::new(),
            packet_order: row_contract::PacketLru::new(model.packet_cache_capacity),
            packet_templates: rank.packets.into_iter().map(Rc::new).collect(),
            package: package.to_owned(),
            snapshots,
            checkpoint,
            hasher: Hasher::new(layout)?,
            tables,
            rope,
            capacity: model.capacity,
            rank: rank.rank,
            templates: BTreeMap::new(),
            template_aliases: BTreeMap::new(),
            phases,
            steps: BTreeMap::new(),
            batch,
            shared: super::shared::Cache::new(),
        };
        if let (Some(c), Some(rank), Some(batch)) = (device_contract, input_rank, &model.batch) {
            worker.device_inputs = Some(device_inputs::Runtime::load(
                &mut worker,
                &c,
                &rank,
                batch.owners,
                batch.output_capacity(),
                drafts_enabled,
            )?);
        }
        if model.batch.is_some() {
            return Ok(worker);
        }
        for packet in worker.packet_templates.clone() {
            let actual = packet.dispatch_max();
            let body = worker.compile(&packet.body, package, snapshots, (packet.rows, actual))?;
            let head = worker.compile(&packet.head, package, snapshots, (packet.rows, actual))?;
            if worker
                .packets
                .insert(
                    actual,
                    Rc::new(Execution::monolithic(packet, body, head, true)),
                )
                .is_some()
            {
                return Err("Duplicate packet row count".into());
            }
            worker.touch_packet(actual);
        }
        let phases = &worker.phases;
        eprintln!(
            "A2 rank {} load {:.1}s: hccl={:.1}s alloc={:.1}s prepared={} matrix={} data={} zero={} tables={:.1}s templates={}/{:.1}s binds={}/{:.1}s aclnn={}/{:.1}s warmup={}/{:.1}s captures={}/{:.1}s",
            rank.rank,
            start.elapsed().as_secs_f64(),
            phases.hccl_s,
            phases.alloc_s,
            phases.prepared.report(),
            phases.matrix.report(),
            phases.data.report(),
            phases.zero.report(),
            phases.tables_s,
            phases.templates.0,
            phases.templates.1,
            phases.binds.0,
            phases.binds.1,
            phases.aclnn.0,
            phases.aclnn.1,
            phases.warmups.0,
            phases.warmups.1,
            phases.captures.0,
            phases.captures.1,
        );
        Ok(worker)
    }
}

pub(super) fn tables(
    model_dir: &Path,
    index: &str,
    layout: &HashLayout,
) -> Result<Arc<BTreeMap<usize, SharedInt8Rows>>> {
    let started = Instant::now();
    let checkpoint = Checkpoint::open(model_dir, index)?;
    let mut stores = BTreeMap::new();
    for layer in &layout.layers {
        let prefix = format!("layers.{}.engram.embed", layer.layer);
        let shard = Shard {
            first: 0,
            rows: layer.rows,
        };
        let store = if let Some(records) = checkpoint.row_records(&prefix)? {
            Int8Rows::open_records(&records, shard)?
        } else {
            Int8Rows::open_sharded(
                &checkpoint.row_sources(&format!("{prefix}.weight"))?,
                &checkpoint.row_sources(&format!("{prefix}.scale"))?,
                shard,
            )?
        };
        stores.insert(layer.layer, store);
    }
    let mut resident_budget = host_memory_budget("ORINFER_A2_HOST_TABLE_MIB", 0)?;
    let resident = resident_budget != 0;
    let required = stores
        .values()
        .try_fold(0usize, |total, store| -> Result<usize> {
            total
                .checked_add(store.required_resident_bytes()?)
                .ok_or("Host table total extent overflow".into())
        })?;
    if resident && required > resident_budget {
        return Err("A2 resident host tables exceed configured budget".into());
    }
    let table_budget = if resident {
        0
    } else {
        host_memory_budget("ORINFER_A2_HOST_ROW_CACHE_MIB", 2048)? / layout.layers.len().max(1)
    };
    let mut tables = BTreeMap::new();
    for (layer, mut store) in stores {
        if resident {
            store = store.into_resident(resident_budget)?;
            resident_budget -= store.resident_bytes();
        }
        tables.insert(layer, SharedInt8Rows::with_cache(store, table_budget)?);
    }
    eprintln!(
        "A2 HOST TABLES READY after {:.3}s; resident_bytes={}",
        started.elapsed().as_secs_f64(),
        tables
            .values()
            .map(|t| t.statistics().map(|s| s.resident_bytes).unwrap_or(0))
            .sum::<usize>()
    );
    Ok(Arc::new(tables))
}

#[cfg(test)]
mod placement_tests {
    use super::*;

    #[test]
    fn parses_moe_and_gate_tensor_names() {
        assert_eq!(parse_moe_layer("w.L0.['w1', 'w3'].packed"), Some(0));
        assert_eq!(parse_moe_layer("w.L15.['w1', 'w3'].scale"), Some(15));
        assert_eq!(parse_moe_layer("w.L39.['w2'].assist"), Some(39));
        assert_eq!(parse_moe_layer("w.L0.['w2'].other"), None);
        assert_eq!(
            parse_moe_layer("w.layers.0.ffn.gate.weight.0-384.0-5120.f32"),
            None
        );

        assert_eq!(
            parse_gate_layer("w.layers.0.ffn.gate.weight.0-384.0-5120.f32"),
            Some(0)
        );
        assert_eq!(
            parse_gate_layer("w.layers.39.ffn.gate.weight.0-384.0-5120.bf16"),
            Some(39)
        );
        assert_eq!(
            parse_gate_layer("w.layers.12.ffn.gate.bias.0-384.0-1.f32"),
            Some(12)
        );
        assert_eq!(
            parse_gate_layer("vision.layers.7.ffn.gate.bias_vl"),
            Some(7)
        );
        assert_eq!(
            parse_gate_layer("dspark.draft.w.mtp.0.ffn.gate.bias.0-128.0-1.f32"),
            None
        );
        assert_eq!(
            parse_gate_layer("w.layers.0.ffn.shared_experts.w2.weight"),
            None
        );
    }

    #[test]
    fn validates_and_permutes_rows() {
        assert!(validate_permutation(&[2, 0, 3, 1], 4).is_ok());
        assert!(validate_permutation(&[0, 1, 1, 2], 4).is_err());
        assert!(validate_permutation(&[0, 1, 2, 4], 4).is_err());
        assert!(validate_permutation(&[0, 1, 2], 4).is_err());

        let src: Vec<u8> = vec![10, 11, 20, 21, 30, 31, 40, 41];
        let out = permute_rows(&src, &[2, 0, 3, 1], 2).unwrap();
        assert_eq!(out, vec![30, 31, 10, 11, 40, 41, 20, 21]);
    }

    #[test]
    fn resolves_placement_across_ranks() {
        let make_rank = |r: u32| Rank {
            rank: r,
            buffers: vec![Definition {
                name: "w.L2.['w2'].assist".into(),
                bytes: 16,
                view: None,
                weight: None,
                data: None,
                prepared_weight: None,
                prepared_tensor: Some(PreparedTensor {
                    name: format!("native.r{r}.w2.assist"),
                    dtype: "F32".into(),
                    shape: vec![2, 2],
                }),
            }],
            packets: vec![],
        };
        let ranks = vec![make_rank(0), make_rank(1)];
        let mut plan_map = BTreeMap::new();
        plan_map.insert(2usize, vec![3, 1, 0, 2]);
        let resolved = ExpertPlacement::resolve(&ranks, Some(&plan_map), None)
            .unwrap()
            .unwrap();
        assert_eq!(resolved.num_ranks, 2);
        assert_eq!(resolved.total_experts, 4);
        assert_eq!(resolved.experts_per_rank, 2);
        assert_eq!(resolved.moe_tensors["w.L2.['w2'].assist"].len(), 2);
        assert_eq!(
            resolved.moe_tensors["w.L2.['w2'].assist"][1].name,
            "native.r1.w2.assist"
        );
    }
}
