//! Exact persistent-state snapshots; compute workspaces remain request-local.
use super::{Buffer, Kernel, Template, Worker, batch::Owner, get};
use crate::artifact::{Dtype, Result, resolve_file};
use crate::backend::ascend::{
    kernels::{Access, Spec},
    runtime::{PagedPhysical, Session, Ticket},
};
use crate::backend::{
    kv,
    snapshot::{Allocation as SharedAllocation, Piece as SharedPiece},
};
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, collections::BTreeMap, ops::Range, path::Path, rc::Rc};

/// Batched 20-AIC pointer-table D2D copy engine replacing per-span aclrtMemcpyAsync.
/// Uses an 8-slot pointer-table ring so consecutive async copies do not stall on
/// host-side stream synchronization before reusing the device pointer buffer.
const COPIER_RING_SLOTS: usize = 8;

pub(super) struct SpanCopier {
    template: Rc<Template>,
    capacity: usize,
    chunk_bytes: usize,
    work: Buffer,
    pointers: [Buffer; COPIER_RING_SLOTS],
    active: Buffer,
    ring_cursor: std::cell::Cell<usize>,
    ring_tickets: RefCell<[Option<Ticket>; COPIER_RING_SLOTS]>,
    bindings: RefCell<BTreeMap<(usize, usize), Kernel>>,
}

impl SpanCopier {
    pub(super) fn preflight(base: &Path, manifest: &str) -> Result<(usize, usize)> {
        let spec: Spec = crate::model::read(&resolve_file(base, manifest)?)?;
        spec.validate()?;
        let capacity = spec
            .row_capacity()?
            .ok_or("copy_spans kernel requires a dynamic row capacity")?;
        let chunk = spec
            .parameters
            .get("chunk")
            .and_then(|v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&c| c >= 32 && c % 16 == 0)
            .ok_or("copy_spans kernel requires an aligned word chunk size")?;
        let expected = [
            (Dtype::I32, vec![capacity * 2, 2]),
            (Dtype::U64, vec![capacity, 3]),
            (Dtype::I32, vec![1]),
        ];
        if spec.op != "private_rows.copy_words"
            || spec.operands.len() != expected.len()
            || spec
                .operands
                .iter()
                .zip(expected)
                .any(|(o, (dt, sh))| o.dtype != dt || o.shape != sh || o.access == Access::Scratch)
        {
            return Err("copy_spans kernel ABI differs from contract".into());
        }
        Ok((capacity, chunk * 4))
    }

    pub(super) fn load(session: &Session, base: &Path, manifest: &str) -> Result<Self> {
        let (capacity, chunk_bytes) = Self::preflight(base, manifest)?;
        let template = Template::load(session, &resolve_file(base, manifest)?)?;
        let work = session.allocate(capacity * 2 * 8)?;
        let pointers: [Buffer; COPIER_RING_SLOTS] = (0..COPIER_RING_SLOTS)
            .map(|_| session.allocate(capacity * 3 * 8))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| "SpanCopier ring allocation mismatch")?;
        let active = session.allocate(4)?;
        let mut work_bytes = Vec::with_capacity(capacity * 2 * 8);
        for i in 0..capacity {
            work_bytes.extend_from_slice(&(i as i32).to_le_bytes());
            work_bytes.extend_from_slice(&0i32.to_le_bytes());
        }
        for _ in capacity..capacity * 2 {
            work_bytes.extend_from_slice(&(-1i32).to_le_bytes());
            work_bytes.extend_from_slice(&0i32.to_le_bytes());
        }
        session
            .upload_inputs(&[
                (work.clone(), work_bytes),
                (active.clone(), 1i32.to_le_bytes().to_vec()),
            ])?
            .wait()?;
        Ok(Self {
            template,
            capacity,
            chunk_bytes,
            work,
            pointers,
            active,
            ring_cursor: std::cell::Cell::new(0),
            ring_tickets: RefCell::new(std::array::from_fn(|_| None)),
            bindings: RefCell::new(BTreeMap::new()),
        })
    }

    pub(super) fn copy_many(
        &self,
        session: &Session,
        copies: &[(Buffer, usize, Buffer, usize, usize)],
    ) -> Result<Ticket> {
        if copies.len() < 16 {
            return session.copy_many(copies);
        }
        let (spans, buffers) = session.prepare_copy_many(copies)?;
        // Partition into 16-byte-aligned spans handled by the batched SpanCopier
        // kernel and any small unaligned tail spans (e.g. odd-length key_scale)
        // so a handful of unaligned spans never demotes 100+ spans to serial copies.
        let mut aligned_chunks = Vec::with_capacity(spans.len());
        let mut unaligned = Vec::new();
        for (copy, &(src, dst, bytes)) in copies.iter().zip(&spans) {
            if bytes.is_multiple_of(16)
                && (src as usize).is_multiple_of(16)
                && (dst as usize).is_multiple_of(16)
            {
                let mut offset = 0usize;
                while offset < bytes {
                    let n = self.chunk_bytes.min(bytes - offset);
                    aligned_chunks.push((
                        (n / 4) as u64,
                        (src as usize + offset) as u64,
                        (dst as usize + offset) as u64,
                    ));
                    offset += n;
                }
            } else {
                unaligned.push(copy.clone());
            }
        }
        if aligned_chunks.len() < 16 {
            return session.copy_many(copies);
        }
        let mut last = None;
        for batch in aligned_chunks.chunks(self.capacity) {
            let m = batch.len().div_ceil(2);
            let mut table = Vec::with_capacity(m * 2 * 24);
            for &(words, src, dst) in batch {
                table.extend_from_slice(&words.to_le_bytes());
                table.extend_from_slice(&src.to_le_bytes());
                table.extend_from_slice(&dst.to_le_bytes());
            }
            if batch.len() % 2 != 0 {
                let (_, src0, dst0) = batch[0];
                table.extend_from_slice(&0u64.to_le_bytes());
                table.extend_from_slice(&src0.to_le_bytes());
                table.extend_from_slice(&dst0.to_le_bytes());
            }
            let slot = self.ring_cursor.get() % COPIER_RING_SLOTS;
            self.ring_cursor.set(slot + 1);
            if let Some(prev) = self.ring_tickets.borrow_mut()[slot].take() {
                prev.wait()?;
            }
            session.upload_inputs(&[(self.pointers[slot].slice(0, table.len())?, table)])?;
            let kernel = {
                let mut cache = self.bindings.borrow_mut();
                if let Some(existing) = cache.get(&(slot, m)) {
                    existing.clone()
                } else {
                    let bound = Kernel::bind_rows(
                        session,
                        &self.template,
                        &[
                            self.work.clone(),
                            self.pointers[slot].clone(),
                            self.active.clone(),
                        ],
                        m,
                    )?;
                    if cache.len() < 256 * COPIER_RING_SLOTS {
                        cache.insert((slot, m), bound.clone());
                    }
                    bound
                }
            };
            let ticket = kernel.enqueue_retaining(session, buffers.clone())?;
            self.ring_tickets.borrow_mut()[slot] = Some(ticket.clone());
            last = Some(ticket);
        }
        if !unaligned.is_empty() {
            last = Some(session.copy_many(&unaligned)?);
        }
        last.ok_or_else(|| "ACL device copy batch is empty".into())
    }
}
mod host;
pub(super) use crate::backend::kv::host::{HostBuffer, HostPool};
pub(super) type HostSnapshot = Snapshot<HostBuffer>;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StateLayout {
    pub buffer: String,
    pub row_bytes: usize,
    /// Zero denotes a fixed-size recurrent state, copied in full.
    pub tokens_per_row: usize,
    pub window: Option<usize>,
    #[serde(default)]
    pub circular: bool,
    /// Closed linear rows are immutable; windows and recurrent state remain private copies.
    #[serde(default)]
    pub append_only: bool,
}

/// Logical read history inside an append-only physical ring or ring page.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AppendWindow {
    pub offset: usize,
    pub row_bytes: usize,
    pub rows: usize,
    pub history: usize,
}
impl AppendWindow {
    pub(super) fn overwritten_spans(
        &self,
        tokens: usize,
        steps: usize,
        bytes: usize,
    ) -> Result<Vec<Range<usize>>> {
        if self.row_bytes == 0
            || self.rows == 0
            || self.history > self.rows
            || steps == 0
            || steps > self.rows
            || self
                .rows
                .checked_mul(self.row_bytes)
                .and_then(|n| n.checked_add(self.offset))
                .is_none_or(|n| n > bytes)
        {
            return Err("Invalid verification append window".into());
        }
        if self.rows - steps >= self.history {
            return Ok(vec![]);
        }
        let first = tokens % self.rows;
        let left = steps.min(self.rows - first);
        let mut spans = Vec::with_capacity(2);
        spans.push(
            self.offset + first * self.row_bytes..self.offset + (first + left) * self.row_bytes,
        );
        if steps > left {
            spans.push(self.offset..self.offset + (steps - left) * self.row_bytes);
        }
        Ok(spans)
    }
}
impl StateLayout {
    fn overwritten_spans(
        &self,
        tokens: usize,
        steps: usize,
        bytes: usize,
    ) -> Result<Vec<Range<usize>>> {
        self.spans(tokens, bytes)?;
        if self.append_only || self.tokens_per_row > 0 && !self.circular {
            return Ok(vec![]);
        }
        if self.tokens_per_row == 0 {
            return Ok(std::iter::once(0..bytes).collect());
        }
        let rows = bytes / self.row_bytes;
        if self.tokens_per_row != 1 || steps == 0 || steps > rows {
            return Err("Invalid verification journal window".into());
        }
        AppendWindow {
            offset: 0,
            row_bytes: self.row_bytes,
            rows,
            history: self.window.unwrap_or(rows),
        }
        .overwritten_spans(tokens, steps, bytes)
    }
    pub(super) fn spans(&self, tokens: usize, bytes: usize) -> Result<Vec<Range<usize>>> {
        if self.row_bytes == 0
            || !bytes.is_multiple_of(self.row_bytes)
            || self.window == Some(0)
            || self.append_only
                && (self.tokens_per_row == 0 || self.window.is_some() || self.circular)
        {
            return Err("Invalid A2 state layout".into());
        }
        if self.tokens_per_row == 0 {
            return Ok(std::iter::once(0..bytes).collect());
        }
        let end = tokens / self.tokens_per_row;
        let start = self.window.map_or(0, |window| end.saturating_sub(window));
        let rows = bytes / self.row_bytes;
        if self.circular {
            if rows == 0 || end - start > rows {
                return Err("A2 state window exceeds ring capacity".into());
            }
            let first = start % rows;
            let count = end - start;
            let left = count.min(rows - first);
            let mut spans = vec![];
            if left > 0 {
                spans.push(first * self.row_bytes..(first + left) * self.row_bytes);
            }
            if count > left {
                spans.push(0..(count - left) * self.row_bytes);
            }
            Ok(spans)
        } else {
            if end > rows {
                return Err("A2 state endpoint exceeds capacity".into());
            }
            Ok((end > start)
                .then_some(start * self.row_bytes..end * self.row_bytes)
                .into_iter()
                .collect())
        }
    }
}
#[derive(Clone)]
struct Piece<B = Buffer> {
    name: String,
    offset: usize,
    buffer: B,
    bank_id: u64,
    bank_bytes: usize,
}
pub(super) struct Snapshot<B = DeviceBuffer> {
    history: Vec<u32>,
    pieces: Vec<Piece<B>>,
}
pub(super) enum PlanAndSaveOutcome {
    Saved(Snapshot),
    PlanOnly {
        allocations: BTreeMap<u64, usize>,
        device_free: usize,
        session_free: usize,
    },
    Skipped(String),
}
pub(super) struct Journal {
    history: usize,
    rows: usize,
    pieces: Vec<Piece>,
    pub(super) bank: Buffer,
    circular: BTreeMap<String, usize>,
}
type PendingCopy = (String, Buffer, Range<usize>, usize);
struct CapturePlan<B> {
    pieces: Vec<Piece<B>>,
    pending: Vec<PendingCopy>,
    bytes: usize,
}
impl<B> CapturePlan<B> {
    fn append(&mut self, name: &str, source: Buffer, span: Range<usize>) -> Result<()> {
        if span.is_empty() {
            return Ok(());
        }
        let offset = self
            .bytes
            .checked_add(255)
            .ok_or("Snapshot alignment overflow")?
            / 256
            * 256;
        self.bytes = offset
            .checked_add(span.len())
            .ok_or("Snapshot size overflow")?;
        self.pending.push((name.to_owned(), source, span, offset));
        Ok(())
    }
    fn allocations(&self, bank_id: u64) -> Result<BTreeMap<u64, usize>> {
        let mut banks: BTreeMap<_, _> = self
            .pieces
            .iter()
            .map(|p| (p.bank_id, p.bank_bytes))
            .collect();
        if !self.pending.is_empty() {
            let bytes = self
                .bytes
                .checked_add(255)
                .ok_or("Snapshot size overflow")?;
            banks.insert(
                kv::checkpoint_id(bank_id)?,
                super::memory::round_pages(bytes)?,
            );
        }
        Ok(banks)
    }
}
pub(super) trait StateBytes: Clone {
    fn bytes(&self) -> usize;
    fn view(&self, range: orinfer_model_sdk::device::MemoryRange) -> Result<Self>;
    fn paged(&self) -> bool {
        false
    }
    fn host_capacity(&self) -> usize {
        self.bytes()
    }
}
impl StateBytes for Buffer {
    fn bytes(&self) -> usize {
        self.bytes()
    }
    fn view(&self, range: orinfer_model_sdk::device::MemoryRange) -> Result<Self> {
        self.slice(range.offset, range.bytes)
    }
}
impl<B: StateBytes> Snapshot<B> {
    pub fn allocations(&self) -> BTreeMap<u64, usize> {
        self.pieces
            .iter()
            .map(|p| (p.bank_id, p.bank_bytes))
            .collect()
    }
    fn plan<'a>(
        layouts: impl Iterator<Item = &'a StateLayout>,
        buffers: &BTreeMap<String, Buffer>,
        history: &[u32],
        parent: Option<&Self>,
    ) -> Result<CapturePlan<B>> {
        if parent.is_some_and(|p| !history.starts_with(&p.history)) {
            return Err("A2 snapshot parent history diverges".into());
        }
        let mut plan = CapturePlan {
            pieces: vec![],
            pending: vec![],
            bytes: 0,
        };
        for layout in layouts {
            let source = get(buffers, &layout.buffer)?;
            for mut span in layout.spans(history.len(), source.bytes())? {
                if layout.append_only
                    && let Some(parent) = parent
                {
                    let end = parent.history.len() / layout.tokens_per_row * layout.row_bytes;
                    let mut inherited = 0;
                    for piece in parent.pieces.iter().filter(|p| p.name == layout.buffer) {
                        if piece.offset != inherited
                            || inherited > end
                            || piece.buffer.bytes() > end - inherited
                        {
                            return Err("A2 snapshot parent has noncontiguous closed rows".into());
                        }
                        inherited += piece.buffer.bytes();
                        plan.pieces.push(piece.clone());
                    }
                    if inherited != 0 && inherited != end {
                        return Err("A2 snapshot parent does not cover its closed rows".into());
                    }
                    span.start = inherited;
                }
                plan.append(&layout.buffer, source.clone(), span)?;
            }
        }
        Ok(plan)
    }
}
impl<B: StateBytes> Snapshot<B> {
    fn plan_checkpoint<'a>(
        layouts: impl Iterator<Item = &'a StateLayout>,
        buffers: &BTreeMap<String, Buffer>,
        history: &[u32],
        parent: Option<&Self>,
    ) -> Result<(CapturePlan<B>, Vec<SharedPiece>)> {
        let layouts = layouts.collect::<Vec<_>>();
        let mut plan = Self::plan(
            layouts
                .iter()
                .copied()
                .filter(|l| !l.append_only || !buffers[&l.buffer].demand_mapped()),
            buffers,
            history,
            parent,
        )?;
        let mut shared = vec![];
        for layout in layouts
            .into_iter()
            .filter(|l| l.append_only && buffers[&l.buffer].demand_mapped())
        {
            let source = get(buffers, &layout.buffer)?;
            for span in layout.spans(history.len(), source.bytes())? {
                let regions = kv::checkpoint_regions(source.kv_preview(span.end)?)?;
                if let Some(tail) = regions.tail {
                    let candidates = parent
                        .into_iter()
                        .flat_map(|p| &p.pieces)
                        .filter(|p| p.name == layout.buffer && !p.buffer.paged())
                        .collect::<Vec<_>>();
                    let reuse = kv::reuse_tail(
                        tail,
                        candidates
                            .iter()
                            .map(|p| orinfer_model_sdk::device::MemoryRange {
                                offset: p.offset,
                                bytes: p.buffer.bytes(),
                            }),
                    )?;
                    for part in reuse.parts {
                        let p = candidates[part.index];
                        plan.pieces.push(Piece {
                            name: p.name.clone(),
                            offset: part.range.offset,
                            buffer: p.buffer.view(orinfer_model_sdk::device::MemoryRange {
                                offset: part.source_offset,
                                bytes: part.range.bytes,
                            })?,
                            bank_id: p.bank_id,
                            bank_bytes: p.bank_bytes,
                        });
                    }
                    plan.append(
                        &layout.buffer,
                        source.clone(),
                        reuse.missing.offset..reuse.missing.offset + reuse.missing.bytes,
                    )?;
                }
                shared.extend(
                    regions
                        .shared
                        .into_iter()
                        .map(|(allocation, range, source)| SharedPiece {
                            allocation,
                            name: layout.buffer.clone(),
                            range,
                            source,
                        }),
                );
            }
        }
        Ok((plan, shared))
    }
}
/// Publish exactly the full allocations selected by the common checkpoint plan.
fn publish_shared(
    session: &Session,
    buffers: &BTreeMap<String, Buffer>,
    preview: &[SharedPiece],
) -> Result<Vec<Piece<DeviceBuffer>>> {
    if preview.is_empty() {
        return Ok(vec![]);
    }
    if preview.iter().all(|p| p.allocation.native.is_some()) {
        return Ok(preview
            .iter()
            .map(|p| Piece {
                name: p.name.clone(),
                offset: p.range.offset,
                bank_id: p.allocation.id,
                bank_bytes: p.allocation.bytes,
                buffer: DeviceBuffer {
                    allocation: Rc::clone(&p.allocation),
                    source: p.source,
                    bytes: p.range.bytes,
                },
            })
            .collect());
    }
    let mut extents = BTreeMap::<&str, usize>::new();
    for p in preview {
        extents
            .entry(&p.name)
            .and_modify(|end| *end = (*end).max(p.range.offset + p.range.bytes))
            .or_insert(p.range.offset + p.range.bytes);
    }
    let mut pieces = vec![];
    for (name, end) in extents {
        for (allocation, range, source) in session.publish_kv(&get(buffers, name)?, end)? {
            pieces.push(Piece {
                name: name.to_owned(),
                offset: range.offset,
                bank_id: allocation.id,
                bank_bytes: allocation.bytes,
                buffer: DeviceBuffer {
                    allocation,
                    source,
                    bytes: range.bytes,
                },
            });
        }
    }
    Ok(pieces)
}

#[derive(Clone)]
pub(super) struct DeviceBuffer {
    allocation: Rc<SharedAllocation>,
    source: usize,
    bytes: usize,
}
impl DeviceBuffer {
    fn native(&self, session: &Session) -> Result<Buffer> {
        let native = self
            .allocation
            .native
            .as_ref()
            .ok_or("Foreign A2 snapshot backing")?;
        if let Some(buf) = native.downcast_ref::<Buffer>() {
            buf.slice(self.source, self.bytes)
        } else if let Some(paged) = native.downcast_ref::<PagedPhysical>() {
            paged.ensure_buffer(session)?.slice(self.source, self.bytes)
        } else {
            Err("Foreign A2 snapshot backing".into())
        }
    }
    fn shared_piece(&self, name: &str, offset: usize) -> SharedPiece {
        SharedPiece {
            allocation: self.allocation.clone(),
            name: name.to_owned(),
            range: crate::backend::snapshot::Range {
                offset,
                bytes: self.bytes,
            },
            source: self.source,
        }
    }
}
impl StateBytes for DeviceBuffer {
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn view(&self, range: orinfer_model_sdk::device::MemoryRange) -> Result<Self> {
        range.within(self.bytes)?;
        Ok(Self {
            allocation: self.allocation.clone(),
            source: self
                .source
                .checked_add(range.offset)
                .ok_or("Device KV view overflow")?,
            bytes: range.bytes,
        })
    }
    fn paged(&self) -> bool {
        self.allocation.handle.is_some()
    }
    fn host_capacity(&self) -> usize {
        self.allocation.used
    }
}
impl Snapshot {
    fn plan_device<'a>(
        layouts: impl Iterator<Item = &'a StateLayout>,
        buffers: &BTreeMap<String, Buffer>,
        history: &[u32],
        parent: Option<&Self>,
    ) -> Result<CapturePlan<DeviceBuffer>> {
        let (mut plan, shared) = Self::plan_checkpoint(layouts, buffers, history, parent)?;
        plan.pieces.extend(shared.into_iter().map(|p| Piece {
            name: p.name,
            offset: p.range.offset,
            bank_id: p.allocation.id,
            bank_bytes: p.allocation.bytes,
            buffer: DeviceBuffer {
                allocation: p.allocation,
                source: p.source,
                bytes: p.range.bytes,
            },
        }));
        Ok(plan)
    }
    #[cfg(test)]
    fn capture<'a>(
        session: &Session,
        layouts: impl Iterator<Item = &'a StateLayout>,
        buffers: &BTreeMap<String, Buffer>,
        history: &[u32],
        bank_id: u64,
        parent: Option<&Snapshot>,
    ) -> Result<Self> {
        Self::capture_with(session, None, layouts, buffers, history, bank_id, parent)
    }
    fn capture_with<'a>(
        session: &Session,
        copier: Option<&SpanCopier>,
        layouts: impl Iterator<Item = &'a StateLayout>,
        buffers: &BTreeMap<String, Buffer>,
        history: &[u32],
        bank_id: u64,
        parent: Option<&Snapshot>,
    ) -> Result<Self> {
        let plan = Self::plan_device(layouts, buffers, history, parent)?;
        Self::capture_planned(session, copier, plan, buffers, history, bank_id)
    }
    fn capture_planned(
        session: &Session,
        copier: Option<&SpanCopier>,
        plan: CapturePlan<DeviceBuffer>,
        buffers: &BTreeMap<String, Buffer>,
        history: &[u32],
        bank_id: u64,
    ) -> Result<Self> {
        let CapturePlan {
            pending,
            bytes,
            pieces: planned,
        } = plan;
        let shared = planned
            .iter()
            .filter(|p| p.buffer.allocation.handle.is_some())
            .map(|p| p.buffer.shared_piece(&p.name, p.offset))
            .collect::<Vec<_>>();
        let mut pieces = planned
            .into_iter()
            .filter(|p| p.buffer.allocation.handle.is_none())
            .collect::<Vec<_>>();
        // Allocate the mutable-state snapshot bank first so OOM fails cleanly
        // before publishing KV, then publish shared paged KV while compute is
        // already idle, and finally enqueue SpanCopier asynchronously on the
        // 4-slot ring so publish_shared's synchronize() never blocks on copies.
        let prepared_bank = if !pending.is_empty() {
            let bank = session
                .allocate_snapshot_bank(bytes.checked_add(255).ok_or("Snapshot size overflow")?)?;
            let base = (bank.pointer() as usize).div_ceil(256) * 256 - bank.pointer() as usize;
            let allocation = session.snapshot_allocation(&bank, kv::checkpoint_id(bank_id)?)?;
            let mut copies = Vec::with_capacity(pending.len());
            for (name, source, span, offset) in pending {
                copies.push((source, span.start, bank.clone(), base + offset, span.len()));
                pieces.push(Piece {
                    name,
                    offset: span.start,
                    bank_id: allocation.id,
                    bank_bytes: allocation.bytes,
                    buffer: DeviceBuffer {
                        allocation: allocation.clone(),
                        source: base + offset,
                        bytes: span.len(),
                    },
                });
            }
            Some(copies)
        } else {
            None
        };
        pieces.extend(publish_shared(session, buffers, &shared)?);
        if let Some(copies) = prepared_bank {
            if let Some(copier) = copier {
                copier.copy_many(session, &copies)?;
            } else {
                session.copy_many(&copies)?.wait()?;
            }
        }
        Ok(Self {
            history: history.to_vec(),
            pieces,
        })
    }
    pub fn host_allocations(&self) -> BTreeMap<u64, usize> {
        self.pieces
            .iter()
            .map(|p| (p.bank_id, p.buffer.host_capacity()))
            .collect()
    }
    /// Exact `(unmaps, maps)` VMM page transition count if `self` is restored onto `buffers`.
    pub(super) fn kv_restore_cost<'a>(
        &self,
        buffers: &BTreeMap<String, Buffer>,
        growth_names: impl Iterator<Item = &'a str>,
    ) -> (usize, usize) {
        let mut groups = BTreeMap::<&str, Vec<SharedPiece>>::new();
        for piece in &self.pieces {
            if piece.buffer.allocation.handle.is_some() {
                groups
                    .entry(&piece.name)
                    .or_default()
                    .push(piece.buffer.shared_piece(&piece.name, piece.offset));
            }
        }
        let mut unmaps = 0usize;
        let mut maps = 0usize;
        for name in growth_names {
            if let Some(pieces) = groups.get(name) {
                if let Some(buffer) = buffers.get(name) {
                    let (u, m) = buffer.kv_restore_cost(pieces);
                    unmaps += u;
                    maps += m;
                } else {
                    maps += pieces.len();
                }
            } else if let Some(buffer) = buffers.get(name) {
                let (u, m) = buffer.kv_restore_cost(&[]);
                unmaps += u;
                maps += m;
            }
        }
        (unmaps, maps)
    }
    fn restore_kv<'a>(
        &'a self,
        session: &Session,
        buffers: &BTreeMap<String, Buffer>,
        growth_names: impl Iterator<Item = &'a str>,
    ) -> Result<()> {
        let mut groups = BTreeMap::<&str, Vec<SharedPiece>>::new();
        for piece in &self.pieces {
            if piece.buffer.allocation.handle.is_some() {
                groups
                    .entry(&piece.name)
                    .or_default()
                    .push(piece.buffer.shared_piece(&piece.name, piece.offset));
            }
        }
        let mut uncovered = Vec::new();
        for name in growth_names {
            if !groups.contains_key(name)
                && let Some(buffer) = buffers.get(name)
                && buffer.has_mapped_pages()
            {
                uncovered.push(buffer.clone());
            }
        }
        if uncovered.is_empty() && groups.is_empty() {
            return Ok(());
        }
        let needs_sync = !uncovered.is_empty()
            || groups.iter().any(|(name, pieces)| {
                buffers
                    .get(*name)
                    .is_some_and(|buffer| buffer.kv_restore_needs_unmap(pieces))
            });
        if needs_sync {
            session.synchronize()?;
        }
        if !uncovered.is_empty() {
            session.release_pages_many(&uncovered)?;
        }
        for (name, pieces) in groups {
            session.restore_kv(&get(buffers, name)?, &pieces)?;
        }
        Ok(())
    }
    #[cfg(test)]
    fn restore_into(&self, session: &Session, buffers: &BTreeMap<String, Buffer>) -> Result<()> {
        self.restore_kv(session, buffers, std::iter::empty())?;
        self.grow_restored(session, buffers)?;
        self.restore_mutable_into(session, None, buffers)
    }
    #[cfg(test)]
    fn grow_restored(&self, session: &Session, buffers: &BTreeMap<String, Buffer>) -> Result<()> {
        grow_restored(
            session,
            buffers,
            self.pieces
                .iter()
                .map(|p| (p.name.as_str(), p.offset + p.buffer.bytes())),
        )
    }
    fn restore_mutable_into(
        &self,
        session: &Session,
        copier: Option<&SpanCopier>,
        buffers: &BTreeMap<String, Buffer>,
    ) -> Result<()> {
        let copies = self
            .pieces
            .iter()
            .filter(|p| p.buffer.allocation.handle.is_none())
            .map(|p| {
                Ok((
                    p.buffer.native(session)?,
                    0,
                    get(buffers, &p.name)?,
                    p.offset,
                    p.buffer.bytes(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        if !copies.is_empty() {
            // Compute-stream ordered; completion retains source and target buffers.
            if let Some(copier) = copier {
                copier.copy_many(session, &copies)?;
            } else {
                session.copy_many(&copies)?;
            }
        }
        Ok(())
    }
}
#[cfg(test)]
fn grow_restored<'a>(
    session: &Session,
    buffers: &BTreeMap<String, Buffer>,
    pieces: impl Iterator<Item = (&'a str, usize)>,
) -> Result<()> {
    let mut extents = BTreeMap::<&str, usize>::new();
    for (name, end) in pieces {
        if buffers[name].demand_mapped() {
            extents
                .entry(name)
                .and_modify(|n| *n = (*n).max(end))
                .or_insert(end);
        }
    }
    session.grow_many(
        &extents
            .into_iter()
            .map(|(name, end)| Ok((get(buffers, name)?, end)))
            .collect::<Result<Vec<_>>>()?,
    )
}

impl Worker {
    pub(super) fn release_owner(&mut self, id: usize, snapshot_id: Option<u64>) -> Result<()> {
        if let Some(inputs) = &mut self.device_inputs {
            inputs.invalidate(id)?;
        }
        let runtime = self.batch.as_mut().ok_or("Missing A2 batch runtime")?;
        runtime.bound_tables = None;
        let owner = runtime.owners.remove(&id).ok_or("Unknown A2 owner")?;
        if id == 0 {
            self.session.synchronize()?;
            self.clear_base_growth()?;
        } else {
            let kv_buffers = self
                .growth
                .keys()
                .map(|name| get(&owner.buffers, name))
                .collect::<Result<Vec<_>>>()?;
            const MAX_IDLE_OWNERS: usize = 16;
            let pool_accepts = owner.bank.is_some() && {
                let runtime = self.batch.as_ref().unwrap();
                runtime.idle_owners.len() < MAX_IDLE_OWNERS.min(runtime.contract.owners)
            };
            if pool_accepts && snapshot_id.is_some() {
                // Keep zero-copy shared prefix aliases mapped on idle owners so
                // returning turns skip VMM unmap/remap syscalls for shared pages.
                self.session.release_private_pages_many(&kv_buffers)?;
                let has_shared = kv_buffers.iter().any(Buffer::has_mapped_pages);
                self.batch
                    .as_mut()
                    .unwrap()
                    .idle_owners
                    .push(super::batch::IdleOwner {
                        bank: owner.bank.unwrap(),
                        buffers: owner.buffers,
                        snapshot_id: has_shared.then_some(snapshot_id).flatten(),
                    });
            } else if pool_accepts {
                self.session.release_pages_many(&kv_buffers)?;
                self.batch
                    .as_mut()
                    .unwrap()
                    .idle_owners
                    .push(super::batch::IdleOwner {
                        bank: owner.bank.unwrap(),
                        buffers: owner.buffers,
                        snapshot_id: None,
                    });
            } else {
                // Physical bank is freed immediately; recycle the 0-byte VMM VA
                // reservations so future owner admissions avoid ~60ms reserves.
                self.recycle_vmm_set(owner.buffers)?;
            }
        }
        Ok(())
    }
    /// Release any shared VMM aliases on idle owners whose snapshot was evicted
    /// or whose backing physical allocations have no other remaining holders.
    pub(super) fn prune_orphaned_idle_pages(
        &mut self,
        evicted: &std::collections::BTreeSet<u64>,
    ) -> Result<()> {
        let Some(runtime) = self.batch.as_mut() else {
            return Ok(());
        };
        let mut to_release = Vec::new();
        for idle in &mut runtime.idle_owners {
            let targeted = idle
                .snapshot_id
                .is_some_and(|snapshot| evicted.contains(&snapshot));
            let orphaned = targeted
                || self.growth.keys().any(|name| {
                    idle.buffers
                        .get(name)
                        .is_some_and(Buffer::has_orphaned_shared_pages)
                });
            if orphaned {
                for name in self.growth.keys() {
                    if let Some(buffer) = idle.buffers.get(name)
                        && buffer.has_mapped_pages()
                    {
                        to_release.push(buffer.clone());
                    }
                }
                idle.snapshot_id = None;
            }
        }
        if !to_release.is_empty() {
            self.session.release_pages_many(&to_release)?;
        }
        Ok(())
    }
    fn snapshot_state(&self, id: usize, complete: bool) -> Result<(&Owner, Vec<&StateLayout>)> {
        let runtime = self.batch.as_ref().ok_or("Missing A2 batch runtime")?;
        if runtime.contract.state.is_empty() {
            return Err("A2 package does not declare persistent state".into());
        }
        let owner = runtime.owners.get(&id).ok_or("Unknown A2 owner")?;
        let decoder = runtime
            .contract
            .decoder_replay
            .as_ref()
            .filter(|r| complete && r.final_prompt_only && !r.decoder_state.is_empty());
        if complete && decoder.is_none() {
            return Err("A2 package does not declare complete-prompt decoder state".into());
        }
        Ok((
            owner,
            runtime
                .contract
                .state
                .iter()
                .chain(decoder.into_iter().flat_map(|r| &r.decoder_state))
                .collect(),
        ))
    }
    pub(super) fn plan_owner_snapshot(
        &self,
        id: usize,
        complete: bool,
        bank_id: u64,
        parent: Option<&Snapshot>,
    ) -> Result<BTreeMap<u64, usize>> {
        let (owner, layouts) = self.snapshot_state(id, complete)?;
        Snapshot::plan_device(layouts.into_iter(), &owner.buffers, &owner.history, parent)?
            .allocations(bank_id)
    }
    pub(super) fn copy_many(
        &self,
        copies: &[(Buffer, usize, Buffer, usize, usize)],
    ) -> Result<Ticket> {
        if let Some(copier) = &self.span_copier {
            copier.copy_many(&self.session, copies)
        } else {
            self.session.copy_many(copies)
        }
    }
    pub(super) fn save_owner(
        &self,
        id: usize,
        complete: bool,
        bank_id: u64,
        parent: Option<&Snapshot>,
    ) -> Result<Snapshot> {
        let (
            Owner {
                buffers, history, ..
            },
            layouts,
        ) = self.snapshot_state(id, complete)?;
        Snapshot::capture_with(
            &self.session,
            self.span_copier.as_ref(),
            layouts.into_iter(),
            buffers,
            history,
            bank_id,
            parent,
        )
    }
    pub(super) fn plan_and_save_owner(
        &self,
        id: usize,
        complete: bool,
        bank_id: u64,
        parent: Option<&Snapshot>,
        max_incoming_bytes: usize,
    ) -> Result<PlanAndSaveOutcome> {
        let (
            Owner {
                buffers, history, ..
            },
            layouts,
        ) = self.snapshot_state(id, complete)?;
        let plan = Snapshot::plan_device(layouts.into_iter(), buffers, history, parent)?;
        let allocations = plan.allocations(bank_id)?;
        let incoming = allocations
            .get(&kv::checkpoint_id(bank_id)?)
            .copied()
            .unwrap_or(0);
        let (device_free, session_free) = if incoming != 0 {
            let alloc_bytes = plan
                .bytes
                .checked_add(255)
                .ok_or("Snapshot size overflow")?;
            let req = super::memory::Requirement::snapshot(incoming)?;
            let fast = if incoming <= max_incoming_bytes
                && let Some(cached_hbm) = self
                    .session
                    .cached_hbm_free_conservative(std::time::Duration::from_millis(500))
            {
                let held = self.held_future_bytes()?;
                let pooled = self.session.pooled_device_bytes();
                let est_dev = cached_hbm.saturating_add(pooled).saturating_sub(held);
                let sess_free = self
                    .session
                    .remaining_device_bytes()
                    .saturating_add(pooled)
                    .saturating_sub(held);
                let margin = if self.session.has_pooled_buffer(alloc_bytes) {
                    256 << 20
                } else {
                    512 << 20
                };
                (est_dev >= req.device.saturating_add(margin) && sess_free >= req.session)
                    .then_some((est_dev, sess_free))
            } else {
                None
            };
            match fast {
                Some(pair) => pair,
                None => self.available_memory()?,
            }
        } else {
            (usize::MAX, usize::MAX)
        };
        let fits = incoming <= max_incoming_bytes
            && (incoming == 0
                || super::memory::Requirement::snapshot(incoming)?.fits(device_free, session_free));
        if !fits {
            return Ok(PlanAndSaveOutcome::PlanOnly {
                allocations,
                device_free,
                session_free,
            });
        }
        match Snapshot::capture_planned(
            &self.session,
            self.span_copier.as_ref(),
            plan,
            buffers,
            history,
            bank_id,
        ) {
            Ok(saved) => Ok(PlanAndSaveOutcome::Saved(saved)),
            Err(error) if !self.session.is_poisoned() => Ok(PlanAndSaveOutcome::Skipped(error)),
            Err(error) => Err(error),
        }
    }

    pub(super) fn restore_owner(&mut self, id: usize, snapshot: &Snapshot) -> Result<()> {
        let clean = self
            .batch
            .as_ref()
            .ok_or("Missing A2 runtime")?
            .owners
            .get(&id)
            .ok_or("Unknown A2 owner")?
            .clean;
        {
            let runtime = self.batch.as_ref().ok_or("Missing A2 runtime")?;
            snapshot.restore_kv(
                &self.session,
                &runtime.owners.get(&id).ok_or("Unknown owner")?.buffers,
                self.growth.keys().map(String::as_str),
            )?;
        }
        self.grow_owner_readonly(id, snapshot.history.len())?;
        // Run async reset_owner AFTER VMM restore/growth so restore_kv's fence
        // never stalls on reset_owner's memset before mutable snapshot copies.
        if !clean {
            self.reset_owner(id)?;
        }
        let runtime = self.batch.as_mut().ok_or("Missing A2 batch runtime")?;
        let owner = runtime.owners.get_mut(&id).ok_or("Unknown A2 owner")?;
        snapshot.restore_mutable_into(&self.session, self.span_copier.as_ref(), &owner.buffers)?;
        owner.history.clone_from(&snapshot.history);
        owner.clean = false;
        runtime.bound_tables = None;
        Ok(())
    }

    /// Verification only overwrites windows and recurrent rings. Closed linear
    /// KV rows keep their bytes and become invisible when history is restored.
    /// Append copies; the command submits all owner journals before verification.
    pub(super) fn save_mutable(
        &mut self,
        id: usize,
        rows: usize,
        previous: Option<Journal>,
        idle_journals: &mut Vec<Buffer>,
        copies: &mut Vec<(Buffer, usize, Buffer, usize, usize)>,
    ) -> Result<Journal> {
        self.save_mutable_protected(
            id,
            rows,
            previous,
            idle_journals,
            copies,
            &super::batch::ProtectedKeys::default(),
        )
    }
    pub(super) fn save_mutable_protected(
        &mut self,
        id: usize,
        rows: usize,
        previous: Option<Journal>,
        idle_journals: &mut Vec<Buffer>,
        copies: &mut Vec<(Buffer, usize, Buffer, usize, usize)>,
        protected: &super::batch::ProtectedKeys<'_>,
    ) -> Result<Journal> {
        if !(1..=crate::execution::MAX_MTP_DRAFTS + 1).contains(&rows) {
            return Err("Verification rows exceed the C2 ring capacity".into());
        }
        let (owner, layouts) = self.snapshot_state(id, true)?;
        let history = owner.history.len();
        let mut pending = vec![];
        let mut bytes = 0usize;
        let mut circular = BTreeMap::new();
        for layout in layouts {
            let source = get(&owner.buffers, &layout.buffer)?;
            let window = self
                .batch
                .as_ref()
                .unwrap()
                .contract
                .verification_windows
                .get(&layout.buffer);
            let spans = if let Some(window) = window {
                window.overwritten_spans(history, rows, source.bytes())?
            } else {
                layout.overwritten_spans(history, rows, source.bytes())?
            };
            if !spans.is_empty() && (layout.circular || window.is_some()) {
                circular.insert(
                    layout.buffer.clone(),
                    window.map_or(layout.row_bytes, |w| w.row_bytes),
                );
            }
            for span in spans {
                bytes = bytes.checked_add(255).ok_or("Journal alignment overflow")? / 256 * 256;
                pending.push((layout.buffer.clone(), source.clone(), span.clone(), bytes));
                bytes = bytes
                    .checked_add(span.len())
                    .ok_or("Journal size overflow")?;
            }
        }
        let bytes = bytes.checked_add(255).ok_or("Journal size overflow")?;
        // Include worst-case 256-byte wrap alignment per circular buffer so a
        // pooled slab allocated for `rows` always fits any wrapped offset with
        // <= `rows`, guaranteeing zero-allocation reuse in FastVerifyForward.
        let worst_case = bytes
            .checked_add(circular.len().saturating_mul(256))
            .ok_or("Journal size overflow")?;
        // Round journal buffers to power-of-two slabs (min 64 KiB) and recycle
        // across released owners so varying draft widths avoid HBM fragmentation.
        let slab = worst_case
            .checked_next_power_of_two()
            .unwrap_or(worst_case)
            .max(64 << 10);
        let bank = if let Some(saved) = previous.filter(|saved| saved.bank.bytes() >= bytes) {
            saved.bank
        } else if let Some(pos) = idle_journals.iter().position(|b| b.bytes() >= bytes) {
            idle_journals.swap_remove(pos)
        } else {
            self.reserve_batch_memory_protected(
                super::memory::Requirement::snapshot(slab)?,
                "DSpark state journal",
                protected,
            )?;
            self.session.allocate(slab)?
        };
        let address = bank.pointer() as usize;
        let base = address.div_ceil(256) * 256 - address;
        let mut pieces = vec![];
        for (name, source, span, offset) in pending {
            let buffer = bank.slice(base + offset, span.len())?;
            copies.push((source, span.start, buffer.clone(), 0, span.len()));
            pieces.push(Piece {
                name,
                offset: span.start,
                buffer,
                bank_id: 0,
                bank_bytes: bank.bytes(),
            });
        }
        Ok(Journal {
            history,
            rows,
            pieces,
            bank,
            circular,
        })
    }

    /// Append rejected-suffix copies; the command waits once for all owners.
    pub(super) fn restore_mutable(
        &mut self,
        id: usize,
        snapshot: &Journal,
        keep: usize,
        copies: &mut Vec<(Buffer, usize, Buffer, usize, usize)>,
    ) -> Result<()> {
        if !(1..=snapshot.rows).contains(&keep) {
            return Err("Invalid DSpark accepted input count".into());
        }
        let runtime = self.batch.as_mut().ok_or("Missing A2 batch runtime")?;
        let owner = runtime.owners.get_mut(&id).ok_or("Unknown A2 owner")?;
        let mut remaining = snapshot
            .circular
            .iter()
            .map(|(name, stride)| (name.clone(), keep * stride))
            .collect::<BTreeMap<_, _>>();
        for piece in &snapshot.pieces {
            let skip = remaining.get_mut(&piece.name).map_or(0, |left| {
                let count = (*left).min(piece.buffer.bytes());
                *left -= count;
                count
            });
            if skip < piece.buffer.bytes() {
                copies.push((
                    piece.buffer.clone(),
                    skip,
                    get(&owner.buffers, &piece.name)?,
                    piece.offset + skip,
                    piece.buffer.bytes() - skip,
                ));
            }
        }
        let confirmed = snapshot
            .history
            .checked_add(keep)
            .ok_or("Verification history overflow")?;
        if owner.history.len() < confirmed {
            return Err("Verification history precedes journal".into());
        }
        owner.history.truncate(confirmed);
        runtime.bound_tables = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod journal_tests;
