//! Thread-affine TP workers shared by benchmarks and continuous generation.
use super::{
    Model, SharedTables, Worker, affinity,
    batch::{CacheState, Layout, PartAction, ProtectedKeys, SplitPlan, SplitStates},
    load_spec,
};
use crate::backend::ascend::{
    hccl::RootInfo,
    runtime::{Limits, Session},
};
use crate::{
    artifact::Result,
    error::EngineError,
    team::{channel, host_release, preparation},
};
use channel::reply_channel;
type Peer = channel::Peer<Command, Reply>;
type Transport = channel::Transport<Command, Reply>;
pub(super) use preparation::{CaptureBudget, capture_credit, capture_interval};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::{Arc, mpsc},
    thread::JoinHandle,
    time::{Duration, Instant},
};

const MAX_IDLE_JOURNALS: usize = 16;

#[derive(Clone, Default)]
pub(super) struct Piggyback {
    pub rollback: Option<Vec<(usize, usize)>>,
    pub evictions: Vec<u64>,
    pub releases: Vec<usize>,
}

#[derive(Clone)]
pub(super) enum Command {
    Admit(Vec<usize>),
    StartOwner {
        slot: usize,
        limit: usize,
        snapshot: Option<u64>,
        piggyback: Piggyback,
    },
    BeginImages(Arc<Vec<crate::vision::ImageInput>>),
    AdvanceImages(usize, super::vision::CapturePolicy),
    CancelImages,
    InstallImages(usize, Arc<Vec<super::vision::Span>>),
    GrowCached(Layout, Option<Vec<(usize, usize)>>),
    CheckOwnerBudget {
        tokens: usize,
        shared_tokens: usize,
        reserve: usize,
        piggyback: Piggyback,
    },
    Reset(Vec<usize>),
    /// `None` releases all owners; `Some(ids)` releases the listed owners.
    Release(Option<Vec<usize>>),
    PrewarmVmmSets(usize),
    InvalidateParts(Layout, bool, bool, bool),
    PrepareParts(Layout, SplitPlan),
    Shared(Layout),
    CaptureShared(Layout, String),
    Forward(Layout, Vec<Vec<u32>>, Readout, Vec<String>),
    FastForward {
        layout: Layout,
        journal: Option<Vec<(usize, usize)>>,
        tokens: Vec<Vec<u32>>,
        readout: Readout,
        piggyback: Piggyback,
    },
    BeginVerification(Vec<(usize, usize)>),
    FinishVerification(Vec<(usize, usize)>),
    Save {
        owner: usize,
        snapshot: u64,
        complete: bool,
    },
    #[cfg(test)]
    Restore {
        owner: usize,
        snapshot: u64,
    },
    Evict(Vec<u64>),
    RollbackSave {
        owner: usize,
        snapshot: u64,
    },
    Offload(u64),
    PlanOffload(u64),
    HostSnapshot {
        owner: usize,
        snapshot: u64,
        complete: bool,
        save: bool,
    },
    Budget(super::memory::Requirement),
    Reclaim {
        for_admission: bool,
    },
    PlanSnapshot {
        owner: usize,
        snapshot: u64,
        complete: bool,
    },
    PlanAndSave {
        owner: usize,
        snapshot: u64,
        complete: bool,
        max_incoming_bytes: usize,
        piggyback: Piggyback,
    },
    RoutingGroups(bool),
    Stop,
}

pub(super) enum Reply {
    Ready,
    Image(Option<super::vision::Encoded>),
    SplitCached(SplitStates, bool, bool),
    Outputs(Vec<Output>, bool, Option<(usize, usize, usize)>),
    Shared(Vec<super::shared::State>),
    Allocations(BTreeMap<u64, usize>),
    SavedAllocations {
        allocations: BTreeMap<u64, usize>,
        device_free: usize,
        session_free: usize,
    },
    BudgetFree {
        device_free: usize,
        session_free: usize,
        idle_owners: usize,
    },
    SaveSkipped(String),
    SnapshotPlan {
        allocations: BTreeMap<u64, usize>,
        device_free: usize,
        session_free: usize,
    },
    RoutingGroups(Vec<RoutingGroup>),
    Capacity(bool),
    BudgetStatus {
        fits: bool,
        device_free: usize,
        session_free: usize,
    },
    OwnerBudgetStatus {
        requirement: super::memory::Requirement,
        fits: bool,
        device_free: usize,
        session_free: usize,
        idle_owners: usize,
    },
}

#[derive(serde::Serialize)]
pub(super) struct RoutingGroup {
    pub buffer: String,
    pub counts: Vec<i64>,
}

#[derive(Clone, Default)]
pub(super) struct Output {
    pub owner: usize,
    pub token: u32,
    pub value: f32,
    pub logits: Vec<f32>,
    pub summary: Option<crate::backend::ascend::sampling::Summary>,
    pub report: Option<crate::sampling::TokenLogprob>,
    pub error: Option<String>,
}

#[derive(Clone, Default)]
pub(super) struct Readout {
    pub full: bool,
    /// Only generated continuations may consume a retained device input.
    /// Explicit/teacher-forced callers keep authoritative host tokens.
    pub continuations: BTreeSet<usize>,
    pub draws: BTreeMap<usize, crate::backend::ascend::sampling::Draw>,
    pub store_draft_distributions: bool,
    pub rejection: BTreeMap<usize, Vec<crate::backend::ascend::sampling::RejectionProposal>>,
    /// None retains the benchmark/legacy full-packet diagnostic contract.
    pub full_owners: Option<BTreeSet<usize>>,
    pub parameters: Arc<
        crate::sampling::Prepared<
            BTreeMap<usize, Vec<crate::backend::ascend::sampling::Parameters>>,
        >,
    >,
    pub first_input: Option<Arc<super::host_inputs::First>>,
    pub next_inputs: Vec<Arc<super::host_inputs::Window>>,
}

impl From<bool> for Readout {
    fn from(full: bool) -> Self {
        Self {
            full,
            ..Self::default()
        }
    }
}

type RejectionRows = (
    Vec<[i32; 3]>,
    Vec<Option<crate::backend::ascend::sampling::RejectionProposal>>,
);

impl Readout {
    fn validate_draw_roles(&self) -> Result<()> {
        if self.draws.keys().any(|owner| self.wants_logits(*owner)) {
            return Err("An owner cannot request sampled and raw outputs together".into());
        }
        Ok(())
    }
    pub fn sampling_steps(&mut self, steps: &BTreeMap<usize, usize>) {
        for (owner, draw) in &mut self.draws {
            if let Some(&step) = steps.get(owner) {
                draw.step = step;
            }
        }
    }
    pub fn rejection_rows(&self, layout: &Layout) -> Result<RejectionRows> {
        self.validate_draw_roles()?;
        let mut positions = BTreeMap::<usize, usize>::new();
        let mut controls = Vec::with_capacity(layout.outputs.len());
        let mut proposals = Vec::with_capacity(layout.outputs.len());
        for &lane in &layout.outputs {
            let owner = layout.segments[lane].slot;
            let pos = positions.entry(owner).or_default();
            let proposal = self
                .rejection
                .get(&owner)
                .and_then(|p| p.get(*pos))
                .copied();
            let draw = self.draws.get(&owner).cloned().map(|mut d| {
                if proposal.is_some() {
                    d.seed ^= crate::mtp::CORRECTION_STREAM;
                }
                d
            });
            controls.push(draw.map(|d| d.control(*pos)).transpose()?.unwrap_or([0; 3]));
            proposals.push(proposal);
            *pos += 1;
        }
        Ok((controls, proposals))
    }
    pub fn row_parameters(
        &self,
        layout: &Layout,
    ) -> Result<Vec<crate::backend::ascend::sampling::Parameters>> {
        let parameters = self.parameters.get()?;
        if parameters.is_empty() {
            return Ok(vec![]);
        }
        let mut positions = BTreeMap::<usize, usize>::new();
        layout
            .outputs
            .iter()
            .map(|&lane| {
                let owner = layout.segments[lane].slot;
                let pos = positions.entry(owner).or_default();
                let value = parameters
                    .get(&owner)
                    .map(|rows| {
                        rows.get(*pos)
                            .cloned()
                            .ok_or_else(|| "Missing owner sampling parameters".to_string())
                    })
                    .transpose()?
                    .unwrap_or_default();
                *pos += 1;
                Ok(value)
            })
            .collect()
    }
    pub fn wants_logits(&self, owner: usize) -> bool {
        self.full
            && self
                .full_owners
                .as_ref()
                .is_none_or(|owners| owners.contains(&owner))
    }
    pub fn logit_ranges(
        &self,
        outputs: impl Iterator<Item = (usize, usize)>,
    ) -> Vec<std::ops::Range<usize>> {
        let mut ranges: Vec<std::ops::Range<usize>> = vec![];
        for (row, owner) in outputs {
            if self.wants_logits(owner) {
                if let Some(last) = ranges.last_mut()
                    && last.end == row
                {
                    last.end += 1;
                } else {
                    ranges.push(row..row + 1);
                }
            }
        }
        ranges
    }
    pub fn controls(&self, layout: &Layout) -> Result<Vec<[i32; 3]>> {
        self.validate_draw_roles()?;
        let mut positions = BTreeMap::<usize, usize>::new();
        layout
            .outputs
            .iter()
            .map(|&lane| {
                let slot = layout.segments[lane].slot;
                let pos = positions.entry(slot).or_default();
                let value = self
                    .draws
                    .get(&slot)
                    .map(|d| d.control(*pos))
                    .transpose()?
                    .unwrap_or([0; 3]);
                *pos += 1;
                Ok(value)
            })
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ResidentKey {
    role: super::PacketRole,
    decode: bool,
    bucketed: bool,
    total_rows: usize,
    outputs: usize,
    decoder_rows: usize,
    clipped: bool,
    work_rows: Vec<usize>,
    segments: Vec<(usize, super::replay::Role)>,
}

pub(super) struct Team {
    peers: Transport,
    graph_mode: crate::execution::CudaGraphMode,
    handles: Vec<(JoinHandle<()>, Arc<std::sync::atomic::AtomicBool>)>,
    pub model: Arc<Model>,
    pub load_s: f64,
    pub rows: usize,
    pub target_domains: Vec<(bool, usize, usize)>,
    pub verification_rows: usize,
    pub draft_blocks: Vec<usize>,
    pub strided_draft: bool,
    pub work_launches: BTreeSet<super::batch::WorkLaunch>,
    // Drop worker contexts and communication groups before the bootstrap context.
    _bootstrap: Option<Session>,
    pub(super) host_tables: Option<Arc<SharedTables>>,
    pub(super) host_hasher: Option<Arc<orinfer_model_sdk::conditional_memory::Hasher>>,
    pub(super) host_prepare: Arc<std::sync::atomic::AtomicBool>,
    rank_free_range: std::cell::Cell<(usize, usize)>,
    cached_budget: std::cell::Cell<Option<(usize, usize, bool)>>,
    min_idle_owners: std::cell::Cell<usize>,
    owner_budget_spec: Option<(
        super::memory::Allocation,
        Vec<crate::backend::growth::TokenLayout>,
    )>,
    cached_owner_req:
        std::cell::RefCell<BTreeMap<(usize, usize, usize), super::memory::Requirement>>,
    resident_graphs: std::cell::RefCell<BTreeSet<ResidentKey>>,
    verified_journal_rows: std::cell::RefCell<BTreeMap<usize, usize>>,
    idle_journal_rows: std::cell::RefCell<Vec<usize>>,
    pending_finish_verification: std::cell::RefCell<Option<Vec<(usize, usize)>>>,
    pending_evictions: std::cell::RefCell<Vec<u64>>,
    pending_releases: std::cell::RefCell<Vec<usize>>,
}

/// Execution mode and preparation are measured separately; direct is a valid steady path.
#[derive(Default)]
pub(super) struct Timing {
    pub seconds: f64,
    pub preparation: f64,
    pub replay: bool,
    pub setup: f64,
    pub shared: bool,
    pub shared_setup: f64,
    pub mask_rows: usize,
    pub report_rows: usize,
    pub mask_prepare_s: f64,
    pub captured: bool,
    pub invalidated: bool,
}

impl Timing {
    /// One completed TP packet, independent of its number of ranks or owners.
    pub fn record(&self, statistics: &mut crate::scheduler::BatchExecutionStatistics) {
        statistics.direct_iterations += usize::from(!self.replay);
        statistics.graph_hits += usize::from(self.replay && !self.captured);
        statistics.graph_misses += usize::from(!self.replay || self.captured);
        statistics.graph_invalidations += usize::from(self.invalidated);
        statistics.dynamic_graph_captures += usize::from(self.captured);
        statistics.shared_graph_hits += usize::from(self.shared);
        statistics.shared_graph_captures += usize::from(self.shared_setup > 0.);
        statistics.capture_s += if self.captured {
            self.preparation
        } else {
            self.shared_setup
        };
        if self.replay {
            statistics.replay_s += self.seconds;
        } else {
            statistics.direct_s += self.seconds;
        }
    }
}

#[derive(Default)]
struct WorkerState {
    snapshots: BTreeMap<u64, super::state::Snapshot>,
    lineage: BTreeMap<usize, u64>,
    host_snapshots: BTreeMap<u64, super::state::HostSnapshot>,
    host_pool: super::state::HostPool,
    journal: BTreeMap<usize, super::state::Journal>,
    journal_pool: BTreeMap<usize, super::state::Journal>,
    idle_journals: Vec<super::Buffer>,
}

impl WorkerState {
    fn recycle_journal(&mut self, j: super::state::Journal) {
        if self.idle_journals.len() < MAX_IDLE_JOURNALS {
            self.idle_journals.push(j.bank);
        }
    }
    fn recycle_owner_journals(&mut self, owner: usize) {
        if let Some(j) = self.journal_pool.remove(&owner) {
            self.recycle_journal(j);
        }
        if let Some(j) = self.journal.remove(&owner) {
            self.recycle_journal(j);
        }
    }
    fn evict_ids(&mut self, worker: &mut Worker, ids: Vec<u64>) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let removed: BTreeSet<u64> = ids.into_iter().collect();
        for id in &removed {
            self.snapshots.remove(id);
            self.host_snapshots.remove(id);
        }
        self.lineage.retain(|_, id| !removed.contains(id));
        worker.prune_orphaned_idle_pages(&removed)
    }
    fn release_owners(&mut self, worker: &mut Worker, owners: &[usize]) -> Result<()> {
        for &owner in owners {
            self.recycle_owner_journals(owner);
            let snap = self
                .lineage
                .remove(&owner)
                .filter(|id| self.snapshots.contains_key(id));
            worker.release_owner(owner, snap)?;
        }
        Ok(())
    }
    fn apply_reclaims(
        &mut self,
        worker: &mut Worker,
        evictions: Vec<u64>,
        releases: &[usize],
    ) -> Result<()> {
        self.evict_ids(worker, evictions)?;
        self.release_owners(worker, releases)
    }
    fn apply_rollback(
        &mut self,
        worker: &mut Worker,
        rollback: Option<Vec<(usize, usize)>>,
        released: &[usize],
    ) -> Result<()> {
        let Some(rb) = rollback else {
            return Ok(());
        };
        let mut copies = vec![];
        let res = rb
            .into_iter()
            .filter(|(id, _)| !released.contains(id))
            .try_for_each(|(id, keep)| {
                worker.restore_mutable(
                    id,
                    self.journal
                        .get(&id)
                        .ok_or("Missing DSpark state journal")?,
                    keep,
                    &mut copies,
                )
            })
            .and_then(|_| {
                if !copies.is_empty() {
                    worker.copy_many(&copies)?;
                }
                Ok(())
            });
        self.journal_pool.append(&mut self.journal);
        res
    }
    fn apply_piggyback(&mut self, worker: &mut Worker, piggyback: Piggyback) -> Result<()> {
        // Run VMM reclaims/releases BEFORE rollback so compute stream stays clean.
        self.apply_reclaims(worker, piggyback.evictions, &piggyback.releases)?;
        self.apply_rollback(worker, piggyback.rollback, &piggyback.releases)
    }
    fn save_verification(
        &mut self,
        worker: &mut Worker,
        owners: Vec<(usize, usize)>,
        protected: Option<&ProtectedKeys<'_>>,
        allow_oom: bool,
    ) -> Result<bool> {
        self.journal.clear();
        let mut copies = vec![];
        for (id, rows) in owners {
            let pooled = self.journal_pool.remove(&id);
            let saved = match protected {
                Some(p) => worker.save_mutable_protected(
                    id,
                    rows,
                    pooled,
                    &mut self.idle_journals,
                    &mut copies,
                    p,
                ),
                None => worker.save_mutable(id, rows, pooled, &mut self.idle_journals, &mut copies),
            };
            match saved {
                Ok(entry) => {
                    self.journal.insert(id, entry);
                }
                Err(error)
                    if allow_oom
                        && !worker.session.is_poisoned()
                        && error.contains("Insufficient A2 memory") =>
                {
                    self.journal_pool.append(&mut self.journal);
                    return Ok(false);
                }
                Err(error) => {
                    self.journal_pool.append(&mut self.journal);
                    return Err(error);
                }
            }
        }
        if !copies.is_empty() {
            worker.copy_many(&copies)?;
        }
        Ok(true)
    }
    fn forward_reply(worker: &Worker, values: Vec<Output>, shared: bool) -> Reply {
        let budget = worker
            .available_memory_cached(Duration::from_millis(500))
            .ok()
            .flatten()
            .map(|(d, s)| (d, s, worker.idle_owner_count()));
        Reply::Outputs(values, shared, budget)
    }
    fn workspace_fits(worker: &Worker, states: &SplitStates) -> Result<bool> {
        if states.all_graphs() {
            return Ok(true);
        }
        let (device, session) = worker.available_memory()?;
        Ok(super::memory::Requirement::workspace().fits(device, session))
    }
    fn dispatch(&mut self, worker: &mut Worker, command: Command) -> Result<Reply> {
        match command {
            Command::Stop => unreachable!("Stop handled before dispatch"),
            Command::BeginVerification(owners) => {
                let ok = self.save_verification(worker, owners, None, true)?;
                Ok(if ok {
                    Reply::Ready
                } else {
                    Reply::Capacity(false)
                })
            }
            Command::FinishVerification(owners) => {
                self.apply_rollback(worker, Some(owners), &[])?;
                Ok(Reply::Ready)
            }
            Command::Budget(requirement) => {
                let (fits, device_free, session_free) = worker.check_budget(requirement)?;
                Ok(Reply::BudgetStatus {
                    fits,
                    device_free,
                    session_free,
                })
            }
            Command::Reclaim { for_admission } => {
                if let Some(bank) = self.idle_journals.pop() {
                    drop(bank);
                    Ok(Reply::Capacity(true))
                } else if for_admission {
                    worker
                        .evict_batch_program_for_admission()
                        .map(Reply::Capacity)
                } else {
                    worker.evict_batch_program().map(Reply::Capacity)
                }
            }
            Command::PlanSnapshot {
                owner,
                snapshot,
                complete,
            } => {
                let parent = self
                    .lineage
                    .get(&owner)
                    .and_then(|id| self.snapshots.get(id));
                let allocations = worker.plan_owner_snapshot(owner, complete, snapshot, parent)?;
                let incoming = allocations
                    .get(&crate::backend::kv::checkpoint_id(snapshot)?)
                    .copied()
                    .unwrap_or(0);
                let (device_free, session_free) = if incoming != 0 {
                    worker.available_memory()?
                } else {
                    (usize::MAX, usize::MAX)
                };
                Ok(Reply::SnapshotPlan {
                    allocations,
                    device_free,
                    session_free,
                })
            }
            Command::PlanAndSave {
                owner,
                snapshot,
                complete,
                max_incoming_bytes,
                piggyback,
            } => {
                self.apply_piggyback(worker, piggyback)?;
                let parent = self
                    .lineage
                    .get(&owner)
                    .and_then(|id| self.snapshots.get(id));
                match worker.plan_and_save_owner(
                    owner,
                    complete,
                    snapshot,
                    parent,
                    max_incoming_bytes,
                )? {
                    super::state::PlanAndSaveOutcome::PlanOnly {
                        allocations,
                        device_free,
                        session_free,
                    } => Ok(Reply::SnapshotPlan {
                        allocations,
                        device_free,
                        session_free,
                    }),
                    super::state::PlanAndSaveOutcome::Saved(saved) => {
                        let allocations = saved.allocations();
                        self.snapshots.insert(snapshot, saved);
                        self.lineage.insert(owner, snapshot);
                        let (device_free, session_free) = worker
                            .available_memory_cached(Duration::from_millis(500))?
                            .unwrap_or((usize::MAX, usize::MAX));
                        Ok(Reply::SavedAllocations {
                            allocations,
                            device_free,
                            session_free,
                        })
                    }
                    super::state::PlanAndSaveOutcome::Skipped(error) => {
                        Ok(Reply::SaveSkipped(error))
                    }
                }
            }
            Command::HostSnapshot {
                owner,
                snapshot,
                complete,
                save,
            } => {
                let parent = self
                    .lineage
                    .get(&owner)
                    .and_then(|id| self.host_snapshots.get(id));
                if !save {
                    return worker
                        .plan_host_snapshot(owner, complete, snapshot, parent)
                        .map(Reply::Allocations);
                }
                match worker.save_host_snapshot(
                    owner,
                    complete,
                    snapshot,
                    parent,
                    &mut self.host_pool,
                ) {
                    Ok(saved) => {
                        let allocations = saved.allocations();
                        self.host_snapshots.insert(snapshot, saved);
                        self.lineage.insert(owner, snapshot);
                        Ok(Reply::Allocations(allocations))
                    }
                    Err(error) if !worker.session.is_poisoned() => Ok(Reply::SaveSkipped(error)),
                    Err(error) => Err(error),
                }
            }
            Command::PlanOffload(id) => self
                .snapshots
                .get(&id)
                .ok_or_else(|| "Missing A2 offload plan".into())
                .map(|s| Reply::Allocations(s.host_allocations())),
            Command::Offload(id) => {
                let saved = self
                    .snapshots
                    .get(&id)
                    .ok_or_else(|| "Missing A2 offload snapshot".to_string())?;
                match super::state::HostSnapshot::offload(
                    &worker.session,
                    saved,
                    &mut self.host_pool,
                ) {
                    Ok(saved) => {
                        self.host_snapshots.insert(id, saved);
                        self.snapshots.remove(&id);
                        worker
                            .prune_orphaned_idle_pages(&BTreeSet::from([id]))
                            .map(|()| Reply::Ready)
                    }
                    Err(error) if !worker.session.is_poisoned() => Ok(Reply::SaveSkipped(error)),
                    Err(error) => Err(error),
                }
            }
            Command::InstallImages(owner, spans) => {
                worker
                    .batch
                    .as_mut()
                    .ok_or_else(|| "Missing batch runtime".to_owned())?
                    .owners
                    .get_mut(&owner)
                    .ok_or_else(|| "Missing image owner".to_owned())?
                    .vision = spans;
                Ok(Reply::Ready)
            }
            Command::BeginImages(images) => {
                if let Some(image) = images.get(worker.rank as usize) {
                    worker
                        .vision
                        .as_mut()
                        .ok_or_else(|| "Missing native vision encoder".to_owned())?
                        .begin(&worker.session, image)?;
                }
                Ok(Reply::Ready)
            }
            Command::AdvanceImages(segments, capture) => {
                let effective = if capture != super::vision::CapturePolicy::Never
                    && worker
                        .available_memory()
                        .is_ok_and(|(d, s)| super::memory::Requirement::workspace().fits(d, s))
                {
                    capture
                } else {
                    super::vision::CapturePolicy::Never
                };
                worker
                    .vision
                    .as_mut()
                    .ok_or_else(|| "Missing native vision encoder".to_owned())?
                    .advance(&worker.session, segments, effective)
                    .map(Reply::Image)
            }
            Command::CancelImages => {
                if let Some(encoder) = &mut worker.vision {
                    encoder.cancel();
                }
                Ok(Reply::Ready)
            }
            Command::Admit(ids) => worker.admit(&ids).map(|_| Reply::Ready),
            Command::StartOwner {
                slot,
                limit,
                snapshot,
                piggyback,
            } => {
                let Piggyback {
                    rollback,
                    evictions,
                    releases,
                } = piggyback;
                let reclaim = self.apply_reclaims(worker, evictions, &releases);
                let start_res = reclaim.and_then(|()| {
                    let target_snap = snapshot.and_then(|id| self.snapshots.get(&id));
                    worker.admit_with_snapshot(&[slot], target_snap)?;
                    let step = if let Some(snapshot) = snapshot {
                        let restored = if let Some(saved) = self.snapshots.get(&snapshot) {
                            worker.restore_owner(slot, saved)
                        } else if let Some(saved) = self.host_snapshots.get(&snapshot) {
                            worker.restore_host_snapshot(slot, saved)
                        } else {
                            Err("Missing A2 prefix snapshot".into())
                        };
                        restored.map(|()| {
                            self.lineage.insert(slot, snapshot);
                        })
                    } else {
                        Ok(())
                    }
                    .and_then(|()| worker.limit_owner(slot, limit));
                    if step.is_err() {
                        self.lineage.remove(&slot);
                        let _ = worker.release_owner(slot, None);
                    }
                    step
                });
                let rb_res = self.apply_rollback(worker, rollback, &releases);
                start_res.and(rb_res)?;
                let (device_free, session_free) = worker
                    .available_memory_cached(Duration::from_millis(500))?
                    .unwrap_or((usize::MAX, usize::MAX));
                Ok(Reply::BudgetFree {
                    device_free,
                    session_free,
                    idle_owners: worker.idle_owner_count(),
                })
            }
            Command::GrowCached(layout, verification) => {
                if let Some(owners) = verification {
                    let (mono, split) = worker.layout_protection(&layout)?;
                    let protected = ProtectedKeys::for_layout(mono.as_ref(), split.as_ref());
                    worker.grow_batch_protected(&layout, &protected)?;
                    let states = worker.batch_split_cached(&layout)?;
                    let fits = Self::workspace_fits(worker, &states)?;
                    let ready = self.save_verification(worker, owners, Some(&protected), true)?;
                    Ok(Reply::SplitCached(states, fits, ready))
                } else {
                    worker.grow_batch(&layout)?;
                    let states = worker.batch_split_cached(&layout)?;
                    let fits = Self::workspace_fits(worker, &states)?;
                    Ok(Reply::SplitCached(states, fits, true))
                }
            }
            Command::CheckOwnerBudget {
                tokens,
                shared_tokens,
                reserve,
                piggyback,
            } => {
                let Piggyback {
                    rollback,
                    evictions,
                    releases,
                } = piggyback;
                let reclaim = self.apply_reclaims(worker, evictions, &releases);
                let budget_res = reclaim.and_then(|()| {
                    let requirement = worker.owner_requirement(tokens, shared_tokens, reserve)?;
                    let (fits, device_free, session_free) = worker.check_budget(requirement)?;
                    Ok(Reply::OwnerBudgetStatus {
                        requirement,
                        fits,
                        device_free,
                        session_free,
                        idle_owners: worker.idle_owner_count(),
                    })
                });
                let rb_res = self.apply_rollback(worker, rollback, &releases);
                match (budget_res, rb_res) {
                    (Ok(reply), Ok(())) => Ok(reply),
                    (Err(err), _) | (_, Err(err)) => Err(err),
                }
            }
            Command::Reset(ids) => {
                for id in ids {
                    self.recycle_owner_journals(id);
                    self.lineage.remove(&id);
                    worker.reset_owner(id)?;
                }
                Ok(Reply::Ready)
            }
            Command::Release(None) => {
                self.journal_pool.clear();
                self.journal.clear();
                self.idle_journals.clear();
                self.lineage.clear();
                worker.release_owners().map(|_| Reply::Ready)
            }
            Command::Release(Some(owners)) => {
                self.release_owners(worker, &owners)?;
                Ok(Reply::Ready)
            }
            Command::PrewarmVmmSets(count) => worker.prewarm_vmm_sets(count).map(|_| Reply::Ready),
            Command::InvalidateParts(layout, trunk, tail, head) => worker
                .invalidate_parts(&layout, trunk, tail, head)
                .map(|_| Reply::Ready),
            Command::PrepareParts(layout, plan) => {
                worker.prepare_parts(&layout, plan).map(|_| Reply::Ready)
            }
            Command::Shared(layout) => worker.shared_state(&layout).map(Reply::Shared),
            Command::CaptureShared(layout, id) => {
                worker.capture_shared(&layout, &id).map(Reply::Shared)
            }
            Command::Forward(layout, tokens, readout, shared) => {
                worker.select_shared(&layout, &shared)?;
                let values = worker.forward_batch(&layout, &tokens, &readout)?;
                Ok(Self::forward_reply(worker, values, !shared.is_empty()))
            }
            Command::FastForward {
                layout,
                journal,
                tokens,
                readout,
                piggyback,
            } => {
                self.apply_piggyback(worker, piggyback)?;
                let (mono, split) = worker.layout_protection(&layout)?;
                let protected = ProtectedKeys::for_layout(mono.as_ref(), split.as_ref());
                worker.grow_batch_protected(&layout, &protected)?;
                if let Some(owners) = journal {
                    self.save_verification(worker, owners, Some(&protected), false)?;
                }
                let values = worker.forward_batch(&layout, &tokens, &readout)?;
                Ok(Self::forward_reply(worker, values, false))
            }
            Command::Save {
                owner,
                snapshot,
                complete,
            } => {
                let parent = self
                    .lineage
                    .get(&owner)
                    .and_then(|id| self.snapshots.get(id));
                match worker.save_owner(owner, complete, snapshot, parent) {
                    Ok(saved) => {
                        let allocations = saved.allocations();
                        self.snapshots.insert(snapshot, saved);
                        self.lineage.insert(owner, snapshot);
                        Ok(Reply::Allocations(allocations))
                    }
                    Err(error) if !worker.session.is_poisoned() => Ok(Reply::SaveSkipped(error)),
                    Err(error) => Err(error),
                }
            }
            #[cfg(test)]
            Command::Restore { owner, snapshot } => {
                let restored = if let Some(saved) = self.snapshots.get(&snapshot) {
                    worker.restore_owner(owner, saved)
                } else if let Some(saved) = self.host_snapshots.get(&snapshot) {
                    worker.restore_host_snapshot(owner, saved)
                } else {
                    Err("Missing A2 prefix snapshot".into())
                };
                if restored.is_ok() {
                    self.lineage.insert(owner, snapshot);
                }
                restored.map(|()| Reply::Ready)
            }
            Command::Evict(ids) => {
                self.evict_ids(worker, ids)?;
                Ok(Reply::Ready)
            }
            Command::RollbackSave { owner, snapshot } => {
                self.lineage.remove(&owner);
                self.evict_ids(worker, vec![snapshot])?;
                Ok(Reply::Ready)
            }
            Command::RoutingGroups(decode) => {
                worker.routing_groups(decode).map(Reply::RoutingGroups)
            }
        }
    }
}

struct BudgetAccumulator {
    min_free: usize,
    max_free: usize,
    min_sess: usize,
    min_idle: usize,
    all_valid: bool,
}

impl BudgetAccumulator {
    fn new(non_empty: bool) -> Self {
        Self {
            min_free: usize::MAX,
            max_free: 0,
            min_sess: usize::MAX,
            min_idle: usize::MAX,
            all_valid: non_empty,
        }
    }
    fn record_mem(&mut self, device_free: usize, session_free: usize) {
        if device_free != usize::MAX && session_free != usize::MAX {
            self.min_free = self.min_free.min(device_free);
            self.max_free = self.max_free.max(device_free);
            self.min_sess = self.min_sess.min(session_free);
        } else {
            self.all_valid = false;
        }
    }
    fn record(&mut self, device_free: usize, session_free: usize, idle_owners: usize) {
        self.min_idle = self.min_idle.min(idle_owners);
        self.record_mem(device_free, session_free);
    }
    fn valid(&self) -> bool {
        self.all_valid && self.min_free != usize::MAX
    }
    fn idle(&self) -> usize {
        if self.min_idle == usize::MAX {
            0
        } else {
            self.min_idle
        }
    }
}

fn merge_allocations(
    result: &mut Option<BTreeMap<u64, usize>>,
    rank: usize,
    allocations: BTreeMap<u64, usize>,
) -> Result<()> {
    if let Some(combined) = result {
        if !combined.keys().eq(allocations.keys()) {
            let missing: Vec<_> = combined
                .keys()
                .filter(|k| !allocations.contains_key(k))
                .take(8)
                .collect();
            let extra: Vec<_> = allocations
                .keys()
                .filter(|k| !combined.contains_key(k))
                .take(8)
                .collect();
            return Err(format!(
                "TP snapshot allocation lineage differs on rank {rank}: missing {missing:?}, extra {extra:?}"
            ));
        }
        for (id, bytes) in allocations {
            *combined.get_mut(&id).unwrap() = combined[&id].max(bytes);
        }
    } else {
        *result = Some(allocations);
    }
    Ok(())
}

impl Team {
    pub fn load(plan: &Path, model_dir: &Path) -> Result<Self> {
        Self::load_with_drafts(plan, model_dir, None, crate::execution::CudaGraphMode::Full)
    }
    pub fn load_with_drafts(
        plan: &Path,
        model_dir: &Path,
        requested: Option<usize>,
        graph_mode: crate::execution::CudaGraphMode,
    ) -> Result<Self> {
        let model_dir = model_dir
            .canonicalize()
            .map_err(|error| error.to_string())?;
        let (mut model, package, layout) = load_spec(plan, &model_dir)?;
        if model.batch.is_none() {
            return Err("A2 service requires a native rows plan".into());
        }
        let draft_capacity = model.ranks[0]
            .packets
            .iter()
            .filter(|p| p.role == super::PacketRole::Draft)
            .filter_map(|p| p.coordinates.draft_block)
            .max()
            .unwrap_or(0);
        if requested.is_some_and(|limit| limit > draft_capacity) {
            return Err("Requested A2 drafts exceed the execution package capacity".into());
        }
        if requested == Some(0) {
            super::plan::prune_disabled_draft(&mut model);
        }
        let rank0_packets = &model.ranks[0].packets;
        let mut draft_blocks: Vec<usize> = rank0_packets
            .iter()
            .filter(|p| p.role == super::PacketRole::Draft)
            .filter_map(|p| p.coordinates.draft_block)
            .collect();
        draft_blocks.sort_unstable();
        draft_blocks.dedup();
        let strided_draft = rank0_packets.iter().any(|p| p.draft_stride.is_some());
        let rows = rank0_packets
            .iter()
            .filter(|p| p.role == super::PacketRole::Target && !p.batch_decode)
            .map(|p| p.rows)
            .max()
            .ok_or("Missing A2 prefill rows")?;
        let verification_rows = rank0_packets
            .iter()
            .filter(|p| {
                p.role == super::PacketRole::Target
                    && !p.batch_decode
                    && p.body
                        .iter()
                        .any(|step| matches!(step, super::Instruction::Exchange { .. }))
            })
            .map(|p| p.min_rows.saturating_sub(1))
            .min()
            .unwrap_or(rows);
        let verification_rows = model
            .batch
            .as_ref()
            .ok_or("Missing batch contract")?
            .verification_rows(verification_rows, rows)?;
        let timeout = channel::command_timeout(
            std::env::var("ORINFER_A2_COMMAND_TIMEOUT_MS")
                .ok()
                .as_deref(),
        )?;
        let heavy_timeout = channel::heavy_command_timeout(
            std::env::var("ORINFER_A2_HEAVY_COMMAND_TIMEOUT_MS")
                .ok()
                .as_deref(),
            timeout,
        )?;
        let work_launches = super::batch::graph_launches(&model);
        let target_domains = rank0_packets
            .iter()
            .filter(|p| p.role == super::PacketRole::Target)
            .map(|p| (p.batch_decode, p.min_rows, p.max_rows.unwrap_or(p.rows)))
            .collect();
        model.resolved_placement = super::load::ExpertPlacement::resolve(
            &model.ranks,
            model.expert_placement.as_ref(),
            super::diag().expert_placement_path.as_deref(),
        )?
        .map(Arc::new);
        let owner_budget_spec =
            if let (Some(contract), Some(rank0)) = (model.batch.as_ref(), model.ranks.first()) {
                let growth = super::memory::growth_layouts(contract, &rank0.buffers)?;
                let mut max_alloc = super::memory::Allocation {
                    bytes: 0,
                    resident: 0,
                };
                for rank in &model.ranks {
                    let r_growth = super::memory::growth_layouts(contract, &rank.buffers)?;
                    let r_views: BTreeSet<&str> = rank
                        .buffers
                        .iter()
                        .filter(|b| b.view.is_some())
                        .map(|b| b.name.as_str())
                        .collect();
                    let r_bytes: BTreeMap<&str, usize> = rank
                        .buffers
                        .iter()
                        .map(|b| (b.name.as_str(), b.bytes))
                        .collect();
                    let entries = contract
                        .private
                        .iter()
                        .filter(|n| !r_views.contains(n.as_str()) && !r_growth.contains_key(*n))
                        .filter_map(|n| r_bytes.get(n.as_str()).map(|&b| (n.as_str(), b, 256)));
                    let (_, alloc) = super::memory::owner_layout(entries)?;
                    max_alloc.bytes = max_alloc.bytes.max(alloc.bytes);
                    max_alloc.resident = max_alloc.resident.max(alloc.resident);
                }
                Some((max_alloc, growth.into_values().collect()))
            } else {
                None
            };
        let ranks = std::mem::take(&mut model.ranks);
        let snapshots = super::diag().batch_trace.is_some();
        let cpus = affinity::from_env(ranks.len())?;
        let host_cpus = affinity::host_cpus(cpus.as_deref())?;
        affinity::configure_host_pool(host_cpus.as_deref());
        let started = Instant::now();
        let bootstrap = Session::new(0, Limits::default())?;
        let root = RootInfo::new(&bootstrap, ranks.len() as u32)?;
        let shared = Arc::new(SharedTables::new());
        let model = Arc::new(model);
        let mut team = Self {
            peers: Transport::with_heavy_timeout(timeout, heavy_timeout),
            graph_mode,
            handles: vec![],
            model: Arc::clone(&model),
            load_s: 0.,
            rows,
            target_domains,
            verification_rows,
            draft_blocks,
            strided_draft,
            work_launches,
            _bootstrap: Some(bootstrap),
            host_tables: Some(shared),
            host_hasher: Some(Arc::new(
                orinfer_model_sdk::conditional_memory::Hasher::new(layout.clone())?,
            )),
            host_prepare: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rank_free_range: std::cell::Cell::new((0, 0)),
            cached_budget: std::cell::Cell::new(None),
            min_idle_owners: std::cell::Cell::new(0),
            owner_budget_spec,
            cached_owner_req: std::cell::RefCell::new(BTreeMap::new()),
            resident_graphs: std::cell::RefCell::new(BTreeSet::new()),
            verified_journal_rows: std::cell::RefCell::new(BTreeMap::new()),
            idle_journal_rows: std::cell::RefCell::new(Vec::new()),
            pending_finish_verification: std::cell::RefCell::new(None),
            pending_evictions: std::cell::RefCell::new(Vec::new()),
            pending_releases: std::cell::RefCell::new(Vec::new()),
        };
        let table_shared = Arc::clone(team.host_tables.as_ref().unwrap());
        let table_dir = model_dir.to_owned();
        let table_index = model.index.file.clone();
        let table_layout = layout.clone();
        let table_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let table_done_flag = Arc::clone(&table_done);
        team.handles.push((
            std::thread::Builder::new()
                .name("orinfer-a2-tables".into())
                .spawn(move || {
                    table_shared.get_or_init(|| {
                        super::load::tables(&table_dir, &table_index, &table_layout)
                    });
                    table_done_flag.store(true, std::sync::atomic::Ordering::Release);
                })
                .map_err(|e| e.to_string())?,
            table_done,
        ));
        for rank in ranks {
            let cpus = cpus.as_ref().map(|v| v[rank.rank as usize].clone());
            let root = root.clone();
            let shared = Arc::clone(team.host_tables.as_ref().unwrap());
            let model = Arc::clone(&model);
            let package = package.clone();
            let layout = layout.clone();
            let model_dir = model_dir.to_owned();
            let (send, commands) = mpsc::channel();
            let (reply, receive) = reply_channel();
            let index = rank.rank;
            let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let done_flag = Arc::clone(&done);
            let handle = std::thread::Builder::new()
                .name(format!("orinfer-a2-{index}"))
                .spawn(move || {
                    struct MarkDone(Arc<std::sync::atomic::AtomicBool>);
                    impl Drop for MarkDone {
                        fn drop(&mut self) {
                            self.0.store(true, std::sync::atomic::Ordering::Release);
                        }
                    }
                    let _mark_done = MarkDone(done_flag);
                    let result = (|| {
                        if let Some(cpus) = cpus.as_deref() {
                            affinity::apply(cpus)?;
                        }
                        let session = Session::new(
                            index,
                            Limits {
                                device_bytes: 60 << 30,
                                pinned_bytes: 128 << 20,
                                timeout_ms: heavy_timeout.as_millis() as i32,
                            },
                        )?;
                        session.set_graph_mode(graph_mode);
                        session.enable_device_pools();
                        Worker::load(
                            session, &root, rank, &model, &model_dir, &package, layout, snapshots,
                            &shared,
                        )
                    })();
                    drop(shared);
                    let mut worker = match result {
                        Ok(worker) => worker,
                        Err(error) => {
                            let _ = reply.send(Err(EngineError::take(error, true)));
                            return;
                        }
                    };
                    if reply.send(Ok(Reply::Ready)).is_err() {
                        return;
                    }
                    let mut state = WorkerState::default();
                    while let Ok(command) = commands.recv() {
                        if matches!(command, Command::Stop) {
                            break;
                        }
                        let result = state.dispatch(&mut worker, command).map_err(|mut error| {
                            if let Err(hccl_err) = worker.comm.check_async_error() {
                                eprintln!("A2 rank {index} HCCL async error: {hccl_err}");
                                error = format!("{error}; HCCL async: {hccl_err}");
                            }
                            EngineError::take(error, true)
                        });
                        let failed = result.is_err();
                        if let Err(error) = &result {
                            eprintln!("A2 rank {index}: {error}");
                        }
                        let evicted = worker.take_programs_evicted();
                        if reply.send_evicted(result, evicted).is_err() || failed {
                            break;
                        }
                    }
                    let _ = worker.session.synchronize();
                })
                .map_err(|error| error.to_string())?;
            team.handles.push((handle, done));
            team.peers.push(Peer { send, receive });
        }
        let ready = team.peers.receive(Duration::from_secs(1800))?;
        if ready.iter().any(|reply| !matches!(reply, Reply::Ready)) {
            return Err("Invalid A2 startup reply".into());
        }
        team.load_s = started.elapsed().as_secs_f64();
        Ok(team)
    }

    fn sync_resident_graphs(&self) {
        if self.peers.take_programs_evicted() {
            self.resident_graphs.borrow_mut().clear();
        }
    }
    fn clear_exhausted_idle(&self) {
        if let Some((min_dev, min_sess, _)) = self.cached_budget.get() {
            self.cached_budget.set(Some((min_dev, min_sess, false)));
        }
    }
    fn take_piggyback(&self) -> Piggyback {
        let piggyback = Piggyback {
            rollback: self.pending_finish_verification.borrow_mut().take(),
            evictions: std::mem::take(&mut *self.pending_evictions.borrow_mut()),
            releases: std::mem::take(&mut *self.pending_releases.borrow_mut()),
        };
        self.track_released_journals(&piggyback.releases);
        piggyback
    }
    pub fn defer_evict_many(&self, ids: Vec<u64>) {
        if !ids.is_empty() {
            self.clear_exhausted_idle();
            self.pending_evictions.borrow_mut().extend(ids);
        }
    }
    pub fn defer_release(&self, slot: usize) {
        self.clear_exhausted_idle();
        self.cached_owner_req.borrow_mut().clear();
        self.track_released_journals(&[slot]);
        let mut pending = self.pending_releases.borrow_mut();
        if !pending.contains(&slot) {
            pending.push(slot);
        }
    }
    fn flush_pending_releases(&self) -> Result<()> {
        let slots = std::mem::take(&mut *self.pending_releases.borrow_mut());
        if !slots.is_empty() {
            exchange(&self.peers, Command::Release(Some(slots)))?;
            self.sync_resident_graphs();
        }
        Ok(())
    }
    fn flush_pending_evictions(&self) -> Result<()> {
        let ids = std::mem::take(&mut *self.pending_evictions.borrow_mut());
        if !ids.is_empty() {
            exchange(&self.peers, Command::Evict(ids))?;
            self.sync_resident_graphs();
        }
        Ok(())
    }
    fn flush_pending_verification(&self) -> Result<()> {
        if let Some(rollback) = self.pending_finish_verification.borrow_mut().take() {
            exchange(&self.peers, Command::FinishVerification(rollback))?;
            self.sync_resident_graphs();
        }
        Ok(())
    }
    fn flush_all_pending(&self) -> Result<()> {
        self.flush_pending_verification()?;
        self.flush_pending_evictions()?;
        self.flush_pending_releases()
    }
    pub fn exchange(&self, mut command: Command) -> Result<Vec<Reply>> {
        if self.has_fused_small_target() {
            match &mut command {
                Command::RoutingGroups(decode) => *decode = false,
                Command::GrowCached(layout, _)
                | Command::InvalidateParts(layout, _, _, _)
                | Command::PrepareParts(layout, _)
                | Command::Shared(layout)
                | Command::CaptureShared(layout, _)
                | Command::Forward(layout, _, _, _)
                | Command::FastForward { layout, .. } => {
                    normalize_target_layout_in_place(layout, true, self.rows);
                }
                _ => {}
            }
        }
        if !matches!(command, Command::Budget(_) | Command::RoutingGroups(_)) {
            self.flush_pending_verification()?;
        }
        if let Command::Evict(ids) = &mut command {
            let pending = std::mem::take(&mut *self.pending_evictions.borrow_mut());
            ids.extend(pending);
        } else if !matches!(command, Command::RoutingGroups(_)) {
            self.flush_pending_evictions()?;
        }
        match &mut command {
            Command::Release(None) => self.pending_releases.borrow_mut().clear(),
            Command::Release(Some(slots)) => {
                for slot in std::mem::take(&mut *self.pending_releases.borrow_mut()) {
                    if !slots.contains(&slot) {
                        slots.push(slot);
                    }
                }
            }
            Command::RoutingGroups(_) => {}
            _ => self.flush_pending_releases()?,
        }
        if !matches!(
            command,
            Command::Budget(_)
                | Command::PlanSnapshot { .. }
                | Command::HostSnapshot { save: false, .. }
                | Command::RoutingGroups(_)
        ) {
            self.cached_budget.set(None);
        }
        if matches!(
            command,
            Command::StartOwner { .. } | Command::Release(_) | Command::Reclaim { .. }
        ) {
            self.cached_owner_req.borrow_mut().clear();
        }
        self.track_journal_command(&command);
        let replies = exchange(&self.peers, command)?;
        self.sync_resident_graphs();
        Ok(replies)
    }
    fn track_journal_command(&self, command: &Command) {
        match command {
            Command::Release(None) => {
                self.verified_journal_rows.borrow_mut().clear();
                self.idle_journal_rows.borrow_mut().clear();
            }
            Command::Release(Some(slots)) | Command::Reset(slots) => {
                self.track_released_journals(slots);
            }
            Command::Reclaim { .. } => {
                self.idle_journal_rows.borrow_mut().pop();
            }
            _ => {}
        }
    }
    fn track_released_journals(&self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let mut rows = self.verified_journal_rows.borrow_mut();
        let mut idle = self.idle_journal_rows.borrow_mut();
        for slot in slots {
            if let Some(cap) = rows.remove(slot)
                && idle.len() < MAX_IDLE_JOURNALS
            {
                idle.push(cap);
            }
        }
    }
    pub fn has_fused_small_target(&self) -> bool {
        has_fused_small_target_domain(&self.target_domains)
    }
    fn normalize_target_layout(&self, layout: Layout) -> Layout {
        normalize_target_layout(layout, self.has_fused_small_target(), self.rows)
    }
    pub fn can_fast_verify(&self, layout: &Layout, journal: &[(usize, usize)]) -> bool {
        if !self.is_resident(layout) {
            return false;
        }
        if !journal.is_empty()
            && self
                .cached_budget
                .get()
                .is_some_and(|(min_dev, _, _)| min_dev < (512 << 20))
        {
            return false;
        }
        let pooled = self.verified_journal_rows.borrow();
        let mut idle = self.idle_journal_rows.borrow().clone();
        journal.iter().all(|&(slot, rows)| {
            if pooled.get(&slot).is_some_and(|&cap| cap >= rows) {
                true
            } else if let Some(pos) = idle.iter().position(|&cap| cap >= rows) {
                idle.swap_remove(pos);
                true
            } else {
                false
            }
        })
    }
    pub fn finish_verification(
        &self,
        rollback: Vec<(usize, usize)>,
        verified: &[(usize, usize)],
    ) -> Result<()> {
        self.flush_pending_verification()?;
        *self.pending_finish_verification.borrow_mut() = Some(rollback);
        let mut pooled = self.verified_journal_rows.borrow_mut();
        let mut idle = self.idle_journal_rows.borrow_mut();
        for &(slot, rows) in verified {
            if pooled.get(&slot).is_some_and(|&cap| cap >= rows) {
                continue;
            }
            let cap = idle
                .iter()
                .position(|&c| c >= rows)
                .map_or(rows, |pos| idle.swap_remove(pos).max(rows));
            pooled.insert(slot, cap);
        }
        Ok(())
    }
    pub fn exchange_heavy(&self, command: Command) -> Result<Vec<Reply>> {
        self.flush_all_pending()?;
        self.cached_budget.set(None);
        if matches!(
            command,
            Command::StartOwner { .. } | Command::Release(_) | Command::Reclaim { .. }
        ) {
            self.cached_owner_req.borrow_mut().clear();
        }
        self.track_journal_command(&command);
        let replies = self.peers.exchange_heavy(command)?;
        self.sync_resident_graphs();
        Ok(replies)
    }
    fn local_owner_requirement(
        &self,
        tokens: usize,
        shared_tokens: usize,
        reserve: usize,
        new_banks: usize,
    ) -> Option<super::memory::Requirement> {
        let (allocation, growth) = self.owner_budget_spec.as_ref()?;
        if tokens == 0 || tokens > self.model.capacity {
            return None;
        }
        let mut needed =
            super::memory::Requirement::owners(*allocation, new_banks, reserve).ok()?;
        let shared = shared_tokens.min(tokens);
        const VMM_PAGE: usize = 2 << 20;
        for layout in growth {
            let total = super::memory::round_pages(layout.extent(tokens).ok()?).ok()?;
            let closed_shared = (shared / layout.tokens_per_row).checked_mul(layout.row_bytes)?
                / VMM_PAGE
                * VMM_PAGE;
            let bytes = total.saturating_sub(closed_shared);
            needed.device = needed.device.checked_add(bytes)?;
            needed.session = needed.session.checked_add(bytes)?;
        }
        Some(needed)
    }
    fn local_owner_delta(&self, tokens: usize) -> Option<(usize, usize)> {
        let (allocation, growth) = self.owner_budget_spec.as_ref()?;
        if tokens == 0 || tokens > self.model.capacity {
            return None;
        }
        let mut dev = allocation.resident;
        let mut sess = allocation.bytes;
        for layout in growth {
            let total = super::memory::round_pages(layout.extent(tokens).ok()?).ok()?;
            dev = dev.checked_add(total)?;
            sess = sess.checked_add(total)?;
        }
        Some((dev, sess))
    }
    fn apply_budget_hint(&self, hint: ForwardBudgetHint) {
        if let Some((min_free, max_free, min_sess, min_idle)) = hint {
            self.rank_free_range.set((min_free, max_free));
            self.cached_budget.set(Some((min_free, min_sess, false)));
            self.min_idle_owners.set(min_idle);
        } else {
            self.cached_budget.set(None);
            self.min_idle_owners.set(0);
        }
    }
    pub fn start_owner(
        &self,
        slot: usize,
        limit: usize,
        snapshot: Option<u64>,
        heavy: bool,
    ) -> Result<()> {
        let piggyback = self.take_piggyback();
        let prev_budget = self.cached_budget.get();
        self.cached_budget.set(None);
        self.cached_owner_req.borrow_mut().clear();
        let cmd = Command::StartOwner {
            slot,
            limit,
            snapshot,
            piggyback,
        };
        let replies = if heavy {
            self.peers.exchange_heavy(cmd)?
        } else {
            exchange(&self.peers, cmd)?
        };
        let mut acc = BudgetAccumulator::new(!replies.is_empty());
        for reply in replies {
            if let Reply::BudgetFree {
                device_free,
                session_free,
                idle_owners,
            } = reply
            {
                acc.record(device_free, session_free, idle_owners);
            } else {
                acc.all_valid = false;
                acc.min_idle = 0;
            }
        }
        self.min_idle_owners.set(acc.idle());
        if acc.valid() {
            self.rank_free_range.set((acc.min_free, acc.max_free));
            self.cached_budget
                .set(Some((acc.min_free, acc.min_sess, false)));
        } else if !heavy
            && snapshot.is_none()
            && let (Some((min_dev, min_sess, _)), Some((delta_dev, delta_sess))) =
                (prev_budget, self.local_owner_delta(limit))
        {
            self.cached_budget.set(Some((
                min_dev.saturating_sub(delta_dev),
                min_sess.saturating_sub(delta_sess),
                false,
            )));
        }
        self.sync_resident_graphs();
        Ok(())
    }
    pub fn rank_free_range(&self) -> (usize, usize) {
        self.rank_free_range.get()
    }
    pub fn try_offload(&self, id: u64) -> Result<bool> {
        let mut skipped = None;
        for reply in self.exchange_heavy(Command::Offload(id))? {
            match reply {
                Reply::Ready => {}
                Reply::SaveSkipped(reason) => {
                    skipped.get_or_insert(reason);
                }
                _ => return Err("Invalid A2 offload reply".into()),
            }
        }
        if let Some(reason) = skipped {
            if super::diag().batch_profile {
                eprintln!("A2 offload skipped for snapshot {id}: {reason}");
            }
            return Ok(false);
        }
        Ok(true)
    }
    pub fn try_host_allocations(
        &self,
        owner: usize,
        snapshot: u64,
        complete: bool,
        plan: bool,
    ) -> Result<Option<BTreeMap<u64, usize>>> {
        let command = Command::HostSnapshot {
            owner,
            snapshot,
            complete,
            save: !plan,
        };
        let replies = if plan {
            self.exchange(command)?
        } else {
            self.exchange_heavy(command)?
        };
        try_combine_allocations_with(&self.peers, replies, owner, snapshot)
    }
    pub fn try_snapshot_allocations(
        &self,
        owner: usize,
        snapshot: u64,
        complete: bool,
    ) -> Result<Option<BTreeMap<u64, usize>>> {
        let replies = self.exchange(Command::Save {
            owner,
            snapshot,
            complete,
        })?;
        try_combine_allocations_with(&self.peers, replies, owner, snapshot)
    }
    pub fn graph_mode(&self) -> crate::execution::CudaGraphMode {
        self.graph_mode
    }
    pub fn forward(
        &self,
        layout: Layout,
        tokens: Vec<Vec<u32>>,
        full: bool,
    ) -> Result<(Vec<Output>, f64, f64)> {
        self.cached_budget.set(None);
        let layout = self.normalize_target_layout(layout);
        forward(&self.peers, layout, tokens, full, self.graph_mode)
    }
    pub fn profile_forward(
        &self,
        layout: Layout,
        tokens: Vec<Vec<u32>>,
        readout: Readout,
        graph: bool,
    ) -> Result<(Vec<Output>, Timing)> {
        self.cached_budget.set(None);
        let layout = self.normalize_target_layout(layout);
        let mode = if graph {
            crate::execution::CudaGraphMode::Full
        } else {
            crate::execution::CudaGraphMode::Off
        };
        forward_with(&self.peers, layout, tokens, readout, None, || {}, mode)
    }
    pub fn offload_allocations(&self, id: u64) -> Result<BTreeMap<u64, usize>> {
        self.allocations(Command::PlanOffload(id))
    }
    pub fn ranks(&self) -> usize {
        self.peers.iter().count()
    }
    pub fn host_allocations(
        &self,
        owner: usize,
        snapshot: u64,
        complete: bool,
        plan: bool,
    ) -> Result<BTreeMap<u64, usize>> {
        self.allocations(Command::HostSnapshot {
            owner,
            snapshot,
            complete,
            save: !plan,
        })
    }
    fn resident_key(&self, layout: &Layout) -> Option<ResidentKey> {
        let normalized = self.normalize_target_layout(layout.clone());
        let layout = &normalized;
        if !self.graph_mode.uses_graph(layout.execution_phase()) || layout.has_work_shape() {
            return None;
        }
        let contract = self.model.batch.as_ref()?;
        let (clipped, work_rows) =
            super::batch::resident_work_rows(contract, layout, &self.work_launches).ok()?;
        let replay = contract.decoder_replay.as_ref();
        let final_only = replay.is_some_and(|r| r.final_prompt_only);
        let keep = replay.filter(|r| r.final_prompt_only).map_or(0, |r| r.keep);
        let decoder_rows = if keep > 0 && layout.role == super::PacketRole::Target && !layout.decode
        {
            layout
                .segments
                .iter()
                .zip(&layout.decoder_roles)
                .map(|(s, role)| {
                    if *role == super::replay::Role::Producer {
                        0
                    } else {
                        s.tokens.min(keep)
                    }
                })
                .sum()
        } else {
            0
        };
        let use_bucket_key = layout.bucketed && (final_only || replay.is_none());
        let segments = if use_bucket_key {
            vec![]
        } else {
            layout
                .segments
                .iter()
                .zip(&layout.decoder_roles)
                .map(|(s, &r)| (s.tokens, r))
                .collect()
        };
        Some(ResidentKey {
            role: layout.role,
            decode: layout.decode,
            bucketed: use_bucket_key,
            total_rows: layout.rows.total,
            outputs: layout.outputs.len(),
            decoder_rows,
            clipped,
            work_rows,
            segments,
        })
    }
    pub fn is_resident(&self, layout: &Layout) -> bool {
        self.sync_resident_graphs();
        self.resident_key(layout)
            .is_some_and(|key| self.resident_graphs.borrow().contains(&key))
    }
    /// Pre-capture canonical serving ACL Graphs before `/health` reports ready.
    pub fn prewarm_graphs(&self) -> Result<()> {
        use orinfer_model_sdk::architecture::BatchSegment;
        if self.graph_mode == crate::execution::CudaGraphMode::Off || super::diag().no_prewarm {
            return Ok(());
        }
        let prewarm_prefill = self
            .graph_mode
            .uses_graph(crate::execution::ExecutionPhase::Prefill);
        let prewarm_decode = self
            .graph_mode
            .uses_graph(crate::execution::ExecutionPhase::Decode);
        let Some(contract) = self.model.batch.as_ref() else {
            return Ok(());
        };
        let (owners, capacity, output_cap) =
            (contract.owners, self.rows, contract.output_capacity());
        if owners < 2 || capacity < 512 {
            return Ok(());
        }
        let started = Instant::now();
        let prewarm_owners = owners.min(16);
        for slot in 0..prewarm_owners {
            let limit = if prewarm_prefill && slot < 3 {
                capacity
            } else {
                128
            };
            self.start_owner(slot, limit, None, false)?;
        }
        let captured = std::cell::Cell::new(0usize);
        let capture_one = |layout: Layout| -> Result<()> {
            let layout = self.normalize_target_layout(layout);
            self.flush_all_pending()?;
            self.cached_budget.set(None);
            let ok = capture_prewarm_layout(&self.peers, &layout)?;
            self.sync_resident_graphs();
            if ok {
                if let Some(key) = self.resident_key(&layout) {
                    self.resident_graphs.borrow_mut().insert(key);
                }
                captured.set(captured.get() + 1);
            }
            Ok(())
        };
        // Helper to assemble [prefix segments..., N continue lanes, optional pad lane].
        let capture_mixed = |prefix: Vec<BatchSegment>,
                             final_lanes: Vec<usize>,
                             cont_lanes: usize,
                             cont_tokens: usize,
                             pad: Option<(usize, usize)>|
         -> Result<()> {
            let base = prefix.len();
            let mut segs = prefix;
            for i in 0..cont_lanes {
                segs.push(BatchSegment {
                    slot: base + i,
                    tokens: cont_tokens,
                });
            }
            let Ok(mut layout) = Layout::new(segs, final_lanes, false, capacity, owners) else {
                return Ok(());
            };
            for lane in base..base + cont_lanes {
                layout.decoder_roles[lane] = super::replay::Role::Continue;
                for pos in 0..cont_tokens {
                    layout.outputs.push(lane);
                    layout.output_positions.push(pos);
                }
            }
            let ok = match pad {
                Some((pad_len, pad_out)) if pad_len > 0 => layout
                    .append_pad(base + cont_lanes, pad_len, pad_out, None, capacity, owners)
                    .is_ok(),
                _ => {
                    layout.enable_bucketing();
                    true
                }
            };
            if ok {
                capture_one(layout)?;
            }
            Ok(())
        };
        let descending_buckets = |mut list: Vec<usize>| {
            list.retain(|&r| r <= capacity);
            list.sort_unstable_by(|a, b| b.cmp(a));
            list.dedup();
            list
        };
        // 1. Pure prefill canonical Trunk buckets (also pays one-time ACLNN/TileLang load).
        if prewarm_prefill {
            let pure_list = descending_buckets(vec![
                capacity, 7680, 7168, 6656, 6144, 5632, 5120, 4608, 4096, 3584, 3072, 2560, 2048,
                1536, 1024, 768, 512, 256, 128,
            ]);
            for pure_rows in pure_list {
                let seg = || {
                    vec![BatchSegment {
                        slot: 0,
                        tokens: pure_rows,
                    }]
                };
                if let Ok(mut pure) = Layout::new(seg(), vec![], false, capacity, owners) {
                    pure.enable_bucketing();
                    capture_one(pure)?;
                }
                if contract
                    .decoder_replay
                    .as_ref()
                    .is_some_and(|r| r.final_prompt_only && pure_rows >= r.keep)
                    && let Ok(mut pure_final) = Layout::new(seg(), vec![0], false, capacity, owners)
                {
                    pure_final.enable_bucketing();
                    capture_one(pure_final)?;
                }
            }
        }
        // 2. Decode-only canonical verification buckets (1-owner and 9-owner).
        if prewarm_decode {
            for rows in [1, 6, 8, 9, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 127] {
                if rows > capacity || rows > output_cap {
                    continue;
                }
                if let Ok(mut dec) = Layout::verification(
                    vec![BatchSegment {
                        slot: 0,
                        tokens: rows,
                    }],
                    capacity,
                    owners,
                ) {
                    dec.enable_bucketing();
                    capture_one(dec)?;
                }
                if prewarm_owners >= 9 && rows >= 16 {
                    let per = (rows / 9).max(1);
                    let rem = rows.saturating_sub(per * 8);
                    let segs = (0..8)
                        .map(|slot| BatchSegment { slot, tokens: per })
                        .collect();
                    if rem > 0
                        && let Ok(mut dec9) = Layout::verification(segs, capacity, owners)
                        && dec9.append_pad(8, rem, rem, None, capacity, owners).is_ok()
                    {
                        capture_one(dec9)?;
                    }
                }
            }
        }
        // 3. Mixed canonical Trunks + Tail/Head buckets (<=8 and >8 owners).
        if prewarm_prefill && let Some(replay) = contract.decoder_replay.as_ref() {
            let mixed_totals = descending_buckets(if capacity >= 6144 {
                vec![capacity, 4096, 2048, 1536, 1024, 768, 512, 256]
            } else {
                vec![
                    capacity, 4096, 3584, 3072, 2560, 2048, 1536, 1024, 768, 512, 256,
                ]
            });
            let capture_large_mixed =
                |total_rows: usize, dec_rows: usize, n_owners: usize| -> Result<()> {
                    if total_rows > capacity
                        || dec_rows >= total_rows
                        || dec_rows > output_cap
                        || n_owners > prewarm_owners
                    {
                        return Ok(());
                    }
                    let dec_owners = n_owners - 1;
                    let real_dec = dec_owners - 1;
                    let per = (dec_rows / dec_owners).max(1);
                    let rem = dec_rows.saturating_sub(per * real_dec);
                    if rem > 0 {
                        capture_mixed(
                            vec![BatchSegment {
                                slot: 0,
                                tokens: total_rows - dec_rows,
                            }],
                            vec![],
                            real_dec,
                            per,
                            Some((rem, rem)),
                        )?;
                    }
                    Ok(())
                };
            for &total_rows in &mixed_totals {
                let decs: &[usize] = if total_rows >= 512 {
                    &[12, 20, 24, 32, 64, 96, 127]
                } else {
                    &[12, 20, 24, 32, 64, 96]
                };
                for &dec_rows in decs {
                    if total_rows <= capacity && dec_rows < total_rows && dec_rows <= output_cap {
                        capture_mixed(
                            vec![BatchSegment {
                                slot: 0,
                                tokens: total_rows - dec_rows,
                            }],
                            vec![],
                            0,
                            0,
                            Some((dec_rows, dec_rows)),
                        )?;
                    }
                }
                if prewarm_owners >= 9 {
                    let large_decs: &[usize] = if total_rows == capacity {
                        &[12, 20, 24, 32, 64, 96, 127]
                    } else if total_rows >= 512 {
                        &[20, 24, 32, 64, 96, 127]
                    } else {
                        &[24, 32, 64, 96]
                    };
                    for &dec_rows in large_decs {
                        capture_large_mixed(total_rows, dec_rows, 9)?;
                        capture_large_mixed(total_rows, dec_rows, 10)?;
                    }
                }
            }
            if prewarm_owners >= 9 {
                for total_rows in [7680, 7168, 6656, 5632, 5120, 4608, 3584, 3072, 2560] {
                    if total_rows < capacity && !mixed_totals.contains(&total_rows) {
                        capture_large_mixed(total_rows, 64, 9)?;
                    }
                }
            }
            let keep = replay.keep;
            if replay.final_prompt_only && keep > 0 && keep < capacity {
                const FINAL_SHAPES: &[(usize, usize)] = &[
                    (192, 12),
                    (192, 20),
                    (192, 24),
                    (192, 32),
                    (192, 64),
                    (256, 32),
                    (256, 64),
                    (256, 96),
                    (256, 127),
                ];
                for &total_rows in &mixed_totals {
                    for &(target_dec, target_out) in FINAL_SHAPES {
                        if total_rows > capacity || target_out > output_cap || target_dec <= keep {
                            continue;
                        }
                        let extra = target_dec - keep;
                        let dec_toks = target_out.saturating_sub(1).min(extra);
                        if !(target_dec == 256 && target_out == 32) {
                            let pad_len = extra - dec_toks;
                            let pad_out = target_out.saturating_sub(1 + dec_toks);
                            let pre = total_rows.saturating_sub(dec_toks + pad_len);
                            if pre >= keep && pad_out <= pad_len {
                                capture_mixed(
                                    vec![BatchSegment {
                                        slot: 0,
                                        tokens: pre,
                                    }],
                                    vec![0],
                                    usize::from(dec_toks > 0),
                                    dec_toks,
                                    (pad_len > 0).then_some((pad_len, pad_out)),
                                )?;
                            }
                        }
                        if prewarm_owners >= 9 {
                            let per = (dec_toks / 8).max(1);
                            let rem = extra.saturating_sub(per * 7);
                            let pad_out = target_out.saturating_sub(1 + per * 7);
                            let pre = total_rows.saturating_sub(per * 7 + rem);
                            if rem > 0 && pre >= keep && pad_out <= rem {
                                capture_mixed(
                                    vec![BatchSegment {
                                        slot: 0,
                                        tokens: pre,
                                    }],
                                    vec![0],
                                    7,
                                    per,
                                    Some((rem, pad_out)),
                                )?;
                            }
                            if total_rows >= 1024 {
                                let per6 = (dec_toks / 7).max(1);
                                let rem6 = extra.saturating_sub(per6 * 6);
                                let pad_out6 = target_out.saturating_sub(1 + per6 * 6);
                                let prod = total_rows.saturating_sub(keep + per6 * 6 + rem6);
                                if rem6 > 0 && prod > 0 && pad_out6 <= rem6 {
                                    capture_mixed(
                                        vec![
                                            BatchSegment {
                                                slot: 0,
                                                tokens: prod,
                                            },
                                            BatchSegment {
                                                slot: 1,
                                                tokens: keep,
                                            },
                                        ],
                                        vec![1],
                                        6,
                                        per6,
                                        Some((rem6, pad_out6)),
                                    )?;
                                }
                            }
                        }
                    }
                }
                if capacity >= 2048 && keep * 3 <= capacity {
                    let mut two_final = vec![
                        (capacity, 32),
                        (capacity, 64),
                        (capacity, 96),
                        (capacity, 127),
                        (2048, 64),
                        (2048, 96),
                        (2048, 127),
                        (1536, 64),
                        (1536, 96),
                        (1024, 64),
                        (1024, 96),
                    ];
                    let extra_rows: &[usize] = if capacity < 6144 {
                        &[3584, 3072, 2560]
                    } else {
                        &[4096]
                    };
                    for &r in extra_rows {
                        for out in [64, 96, 127] {
                            two_final.push((r, out));
                        }
                    }
                    two_final.retain(|&(r, _)| r <= capacity);
                    two_final.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                    two_final.dedup();
                    for (total_rows, target_out) in two_final {
                        if total_rows > capacity || target_out > output_cap {
                            continue;
                        }
                        let dec_toks = target_out.saturating_sub(2).min(keep);
                        let two_prefix = |prod: usize| {
                            let base = usize::from(prod > 0);
                            let mut segs = Vec::with_capacity(base + 2);
                            if prod > 0 {
                                segs.push(BatchSegment {
                                    slot: 0,
                                    tokens: prod,
                                });
                            }
                            segs.push(BatchSegment {
                                slot: base,
                                tokens: keep,
                            });
                            segs.push(BatchSegment {
                                slot: base + 1,
                                tokens: keep,
                            });
                            (segs, vec![base, base + 1])
                        };
                        let pad_len = keep.saturating_sub(dec_toks);
                        let pad_out = target_out.saturating_sub(2 + dec_toks);
                        let prod = total_rows.saturating_sub(keep * 2 + dec_toks + pad_len);
                        if pad_out <= pad_len {
                            let (segs, finals) = two_prefix(prod);
                            capture_mixed(
                                segs,
                                finals,
                                1,
                                dec_toks,
                                (pad_len > 0).then_some((pad_len, pad_out)),
                            )?;
                        }
                        if prewarm_owners >= 10 {
                            let per = (dec_toks / 7).max(1);
                            let rem = keep.saturating_sub(per * 6);
                            let pad_out9 = target_out.saturating_sub(2 + per * 6);
                            let prod9 = total_rows.saturating_sub(keep * 2 + per * 6 + rem);
                            if rem > 0 && pad_out9 <= rem {
                                let (segs, finals) = two_prefix(prod9);
                                capture_mixed(segs, finals, 6, per, Some((rem, pad_out9)))?;
                            }
                        }
                    }
                }
            }
        }
        // 4. DSpark Draft block buckets (1..=16 owners) for the active auto draft block.
        if prewarm_decode && let Some(&block) = self.draft_blocks.first() {
            for n in 1..=prewarm_owners {
                let segs: Vec<_> = (0..n)
                    .map(|slot| BatchSegment {
                        slot,
                        tokens: block,
                    })
                    .collect();
                let built = if self.strided_draft {
                    Layout::new(segs, (0..n).collect(), false, owners * block, owners)
                } else {
                    Layout::verification(segs, owners * block, owners)
                };
                if let Ok(mut draft) = built {
                    draft.role = super::PacketRole::Draft;
                    capture_one(draft)?;
                }
            }
        }
        if prewarm_owners > 0 {
            self.exchange(Command::Release(None))?;
        }
        // Pre-reserve zero-HBM VMM virtual address sets for up to `prewarm_owners`
        // so admissions avoid cold `aclrtReserveMemAddress` syscalls without
        // pinning physical owner HBM away from the prefix cache.
        self.exchange(Command::PrewarmVmmSets(prewarm_owners))?;
        eprintln!(
            "A2 PREWARM READY after {:.3}s; graphs={}; resident={}",
            started.elapsed().as_secs_f64(),
            captured.get(),
            self.resident_graphs.borrow().len(),
        );
        Ok(())
    }

    fn run_fast_forward(
        &self,
        layout: Layout,
        journal: Option<Vec<(usize, usize)>>,
        tokens: Vec<Vec<u32>>,
        readout: Readout,
        maintenance: impl FnOnce(),
    ) -> Result<(Vec<Output>, Timing)> {
        let started = Instant::now();
        let layout = self.normalize_target_layout(layout);
        let replicated = journal.is_none() && layout.role == super::PacketRole::Draft;
        let sampled = !readout.draws.is_empty();
        let has_rejection = !readout.rejection.is_empty();
        let parameters = Arc::clone(&readout.parameters);
        let first_input = readout.first_input.clone();
        let piggyback = self.take_piggyback();
        if !piggyback.evictions.is_empty() || !piggyback.releases.is_empty() {
            self.clear_exhausted_idle();
        }
        self.peers.send(Command::FastForward {
            layout,
            journal,
            tokens,
            readout,
            piggyback,
        })?;
        maintenance();
        let results = self.peers.collect()?;
        self.sync_resident_graphs();
        let (outputs, timing, budget_hint) = collect_forward_outputs(
            results,
            ForwardOutcome {
                replicated,
                shared_mode: false,
                sampled,
                has_rejection,
                parameters,
                first_input,
                started,
                prepare_s: 0.,
                capture: true,
                any_captured: false,
                invalidate: false,
                partial_trunk_graph: false,
                shared_setup: 0.,
                setup: 0.,
            },
        )?;
        self.apply_budget_hint(budget_hint);
        Ok((outputs, timing))
    }
    pub fn fast_forward(
        &self,
        layout: Layout,
        tokens: Vec<Vec<u32>>,
        readout: impl Into<Readout>,
        maintenance: impl FnOnce(),
    ) -> Result<(Vec<Output>, Timing)> {
        self.run_fast_forward(layout, None, tokens, readout.into(), maintenance)
    }
    pub fn fast_verify_forward(
        &self,
        layout: Layout,
        journal: Vec<(usize, usize)>,
        tokens: Vec<Vec<u32>>,
        readout: impl Into<Readout>,
    ) -> Result<(Vec<Output>, Timing)> {
        self.run_fast_forward(layout, Some(journal), tokens, readout.into(), || {})
    }
    pub fn begin_forward(&self, layout: &Layout) -> Result<PreparedForward> {
        self.flush_all_pending()?;
        self.cached_budget.set(None);
        let layout = self.normalize_target_layout(layout.clone());
        let prepared = begin_forward(&self.peers, &layout)?;
        self.sync_resident_graphs();
        if prepared.all_graphs()
            && let Some(key) = self.resident_key(&layout)
        {
            self.resident_graphs.borrow_mut().insert(key);
        }
        Ok(prepared)
    }
    pub fn send_verification_forward(
        &self,
        layout: &Layout,
        journal: Vec<(usize, usize)>,
    ) -> Result<Instant> {
        self.flush_all_pending()?;
        self.cached_budget.set(None);
        let started = Instant::now();
        self.peers.send(Command::GrowCached(
            self.normalize_target_layout(layout.clone()),
            Some(journal),
        ))?;
        Ok(started)
    }
    pub fn collect_verification_forward(
        &self,
        layout: &Layout,
        started: Instant,
    ) -> Result<(PreparedForward, bool)> {
        let replies = self.peers.collect()?;
        let mut states = Vec::with_capacity(replies.len());
        let (mut workspace_fits, mut journal_ready) = (true, true);
        for reply in replies {
            let Reply::SplitCached(state, fits, ready) = reply else {
                return Err("Invalid A2 verification cache state reply".to_string());
            };
            states.push(state);
            workspace_fits &= fits;
            journal_ready &= ready;
        }
        let prepared = PreparedForward {
            started,
            states,
            workspace_fits,
        };
        self.sync_resident_graphs();
        if prepared.all_graphs()
            && let Some(key) = self.resident_key(layout)
        {
            self.resident_graphs.borrow_mut().insert(key);
        }
        Ok((prepared, journal_ready))
    }
    pub fn begin_verification_forward(
        &self,
        layout: &Layout,
        journal: Vec<(usize, usize)>,
    ) -> Result<(PreparedForward, bool)> {
        let started = self.send_verification_forward(layout, journal)?;
        self.collect_verification_forward(layout, started)
    }
    pub fn try_plan_and_save(
        &self,
        owner: usize,
        snapshot: u64,
        complete: bool,
        max_incoming_bytes: usize,
    ) -> Result<Option<BTreeMap<u64, usize>>> {
        let piggyback = self.take_piggyback();
        self.cached_budget.set(None);
        if !piggyback.releases.is_empty() {
            self.cached_owner_req.borrow_mut().clear();
        }
        let replies = exchange(
            &self.peers,
            Command::PlanAndSave {
                owner,
                snapshot,
                complete,
                max_incoming_bytes,
                piggyback,
            },
        )?;
        self.sync_resident_graphs();
        let (mut any_not_saved, mut any_saved) = (false, false);
        let mut acc = BudgetAccumulator::new(!replies.is_empty());
        for reply in &replies {
            match reply {
                Reply::Allocations(_) => {
                    any_saved = true;
                    acc.all_valid = false;
                }
                Reply::SavedAllocations {
                    device_free,
                    session_free,
                    ..
                } => {
                    any_saved = true;
                    acc.record_mem(*device_free, *session_free);
                }
                Reply::SnapshotPlan {
                    device_free,
                    session_free,
                    ..
                } => {
                    any_not_saved = true;
                    acc.record_mem(*device_free, *session_free);
                }
                Reply::SaveSkipped(_) => {
                    any_not_saved = true;
                    acc.all_valid = false;
                }
                _ => return Err("Invalid A2 plan-and-save reply".into()),
            }
        }
        if acc.min_free != usize::MAX {
            self.rank_free_range.set((acc.min_free, acc.max_free));
            if !any_not_saved && acc.all_valid {
                self.cached_budget
                    .set(Some((acc.min_free, acc.min_sess, false)));
            }
        }
        if any_not_saved {
            if any_saved {
                self.exchange(Command::RollbackSave { owner, snapshot })?;
            }
            return Ok(None);
        }
        try_combine_allocations_with(&self.peers, replies, owner, snapshot)
    }
    pub fn finish_forward(
        &self,
        prepared: PreparedForward,
        layout: Layout,
        tokens: Vec<Vec<u32>>,
        readout: impl Into<Readout>,
        budget: Option<CaptureBudget>,
        maintenance: impl FnOnce(),
    ) -> Result<(Vec<Output>, Timing)> {
        self.cached_budget.set(None);
        self.min_idle_owners.set(0);
        let layout = self.normalize_target_layout(layout);
        let key = self.resident_key(&layout);
        let (outputs, timing, budget_hint) = finish_forward(
            &self.peers,
            ForwardDispatch {
                prepared,
                layout,
                tokens,
                readout: readout.into(),
                budget,
            },
            maintenance,
            self.graph_mode,
        )?;
        if budget_hint.is_some() {
            self.apply_budget_hint(budget_hint);
        }
        let evicted = self.peers.take_programs_evicted();
        if evicted || timing.invalidated {
            let mut resident = self.resident_graphs.borrow_mut();
            resident.clear();
            if timing.replay
                && let Some(key) = key
            {
                resident.insert(key);
            }
        } else if timing.replay
            && let Some(key) = key
        {
            self.resident_graphs.borrow_mut().insert(key);
        }
        Ok((outputs, timing))
    }
    pub fn plan_snapshot_with_budget(
        &self,
        owner: usize,
        snapshot: u64,
        complete: bool,
    ) -> Result<(BTreeMap<u64, usize>, usize, usize)> {
        let mut result: Option<BTreeMap<u64, usize>> = None;
        let mut acc = BudgetAccumulator::new(true);
        for (rank, reply) in self
            .exchange(Command::PlanSnapshot {
                owner,
                snapshot,
                complete,
            })?
            .into_iter()
            .enumerate()
        {
            let Reply::SnapshotPlan {
                allocations,
                device_free,
                session_free,
            } = reply
            else {
                return Err("Invalid A2 snapshot plan reply".into());
            };
            acc.min_free = acc.min_free.min(device_free);
            if device_free != usize::MAX {
                acc.max_free = acc.max_free.max(device_free);
            }
            acc.min_sess = acc.min_sess.min(session_free);
            merge_allocations(&mut result, rank, allocations)?;
        }
        if acc.min_free != usize::MAX {
            self.rank_free_range.set((acc.min_free, acc.max_free));
        }
        Ok((
            result.ok_or_else(|| "Empty A2 snapshot team".to_string())?,
            acc.min_free,
            acc.min_sess,
        ))
    }
    pub fn has_budget(&self, requirement: super::memory::Requirement) -> Result<bool> {
        if let Some((min_dev, min_sess, exhausted_idle)) = self.cached_budget.get() {
            if requirement.fits(min_dev, min_sess) {
                return Ok(true);
            }
            if exhausted_idle {
                return Ok(false);
            }
        }
        let mut all_fit = true;
        let mut acc = BudgetAccumulator::new(true);
        for reply in self.exchange(Command::Budget(requirement))? {
            let Reply::BudgetStatus {
                fits,
                device_free,
                session_free,
            } = reply
            else {
                return Err("Invalid A2 budget reply".into());
            };
            all_fit &= fits;
            acc.record_mem(device_free, session_free);
        }
        if acc.min_free != usize::MAX {
            self.rank_free_range.set((acc.min_free, acc.max_free));
            self.cached_budget
                .set(Some((acc.min_free, acc.min_sess, !all_fit)));
            if !all_fit {
                self.cached_owner_req.borrow_mut().clear();
            }
        }
        Ok(all_fit)
    }
    pub fn cached_deficit(&self, needed: super::memory::Requirement) -> usize {
        self.cached_budget
            .get()
            .map_or(64 << 20, |(min_dev, min_sess, _)| {
                needed
                    .device
                    .saturating_sub(min_dev)
                    .max(needed.session.saturating_sub(min_sess))
            })
    }
    pub fn check_owner_budget(
        &self,
        tokens: usize,
        shared_tokens: usize,
        reserve: usize,
    ) -> Result<(super::memory::Requirement, bool)> {
        let key = (tokens, shared_tokens, reserve);
        let no_pending =
            self.pending_evictions.borrow().is_empty() && self.pending_releases.borrow().is_empty();
        if let Some((min_dev, min_sess, exhausted_idle)) = self.cached_budget.get() {
            let pending_idle = self
                .pending_releases
                .borrow()
                .iter()
                .filter(|&&slot| slot != 0)
                .count();
            let new_banks = usize::from(self.min_idle_owners.get() + pending_idle == 0);
            if let Some(req) =
                self.local_owner_requirement(tokens, shared_tokens, reserve, new_banks)
                && req.fits(min_dev, min_sess)
            {
                return Ok((req, true));
            }
            if no_pending && let Some(&req) = self.cached_owner_req.borrow().get(&key) {
                if req.fits(min_dev, min_sess) {
                    return Ok((req, true));
                }
                if exhausted_idle {
                    return Ok((req, false));
                }
            }
        }
        let piggyback = self.take_piggyback();
        if !piggyback.releases.is_empty() {
            self.cached_owner_req.borrow_mut().clear();
        }
        let replies = exchange(
            &self.peers,
            Command::CheckOwnerBudget {
                tokens,
                shared_tokens,
                reserve,
                piggyback,
            },
        )?;
        self.sync_resident_graphs();
        let mut maximum = super::memory::Requirement {
            device: 0,
            session: 0,
        };
        let mut all_fit = true;
        let mut acc = BudgetAccumulator::new(!replies.is_empty());
        for reply in replies {
            let Reply::OwnerBudgetStatus {
                requirement,
                fits,
                device_free,
                session_free,
                idle_owners,
            } = reply
            else {
                return Err("Invalid A2 owner budget reply".into());
            };
            maximum.device = maximum.device.max(requirement.device);
            maximum.session = maximum.session.max(requirement.session);
            all_fit &= fits;
            acc.record(device_free, session_free, idle_owners);
        }
        self.min_idle_owners
            .set(if all_fit { acc.idle() } else { 0 });
        if acc.min_free != usize::MAX {
            self.rank_free_range.set((acc.min_free, acc.max_free));
            self.cached_budget
                .set(Some((acc.min_free, acc.min_sess, !all_fit)));
            if !all_fit {
                self.cached_owner_req.borrow_mut().clear();
            } else {
                let mut cache = self.cached_owner_req.borrow_mut();
                if cache.len() >= 256 {
                    cache.clear();
                }
                cache.insert(key, maximum);
            }
        }
        Ok((maximum, all_fit))
    }
    pub fn reclaim_programs(&self) -> Result<bool> {
        self.reclaim(false)
    }
    pub fn reclaim_programs_for_admission(&self) -> Result<bool> {
        self.reclaim(true)
    }
    fn reclaim(&self, for_admission: bool) -> Result<bool> {
        self.resident_graphs.borrow_mut().clear();
        Ok(self
            .capacities(Command::Reclaim { for_admission })?
            .into_iter()
            .any(|v| v))
    }
    fn capacities(&self, command: Command) -> Result<Vec<bool>> {
        self.exchange(command)?
            .into_iter()
            .map(|reply| match reply {
                Reply::Capacity(value) => Ok(value),
                _ => Err("Invalid A2 capacity reply".into()),
            })
            .collect()
    }
    fn allocations(&self, command: Command) -> Result<BTreeMap<u64, usize>> {
        let mut result: Option<BTreeMap<u64, usize>> = None;
        for (rank, reply) in self.exchange(command)?.into_iter().enumerate() {
            let Reply::Allocations(allocations) = reply else {
                return Err("Invalid A2 snapshot allocation reply".into());
            };
            merge_allocations(&mut result, rank, allocations)?;
        }
        result.ok_or_else(|| "Empty A2 snapshot team".into())
    }
}

impl Worker {
    /// Benchmark diagnostics read completed groups on their owning worker.
    fn routing_groups(&self, decode: bool) -> Result<Vec<RoutingGroup>> {
        let mut groups = BTreeMap::new();
        for packet in self
            .packet_templates
            .iter()
            .filter(|p| p.role == super::PacketRole::Target && p.batch_decode == decode)
        {
            for step in &packet.body {
                if let super::Instruction::W4 {
                    experts,
                    groups: Some(name),
                    ..
                }
                | super::Instruction::W8 {
                    experts,
                    groups: Some(name),
                    ..
                } = step
                    && groups.insert(name, *experts).is_some_and(|n| n != *experts)
                {
                    return Err("Routing group expert counts differ across consumers".into());
                }
            }
        }
        groups
            .into_iter()
            .map(|(name, experts)| {
                let buffer = super::get(&self.buffers, name)?;
                if experts.checked_mul(8) != Some(buffer.bytes()) {
                    return Err("Routing group buffer extent differs from its W4 contract".into());
                }
                let bytes = self.session.download(&buffer, 0, buffer.bytes())?;
                let counts: Vec<i64> = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| i64::from_le_bytes(*b))
                    .collect();
                if counts.iter().any(|&n| n < 0) {
                    return Err("Routing group contains a negative count".into());
                }
                Ok(RoutingGroup {
                    buffer: name.clone(),
                    counts,
                })
            })
            .collect()
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        for peer in self.peers.iter() {
            let _ = peer.send.send(Command::Stop);
        }
        let host_release = self.host_tables.take().and_then(host_release::start);
        let failed = self.peers.has_failed();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut detached = 0usize;
        for (handle, done) in self.handles.drain(..) {
            if failed {
                while !done.load(std::sync::atomic::Ordering::Acquire) {
                    if Instant::now() >= deadline {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                if !done.load(std::sync::atomic::Ordering::Acquire) {
                    detached += 1;
                    continue;
                }
            }
            if handle.join().is_err() {
                eprintln!("A2 worker panicked during teardown");
            }
        }
        if detached > 0 {
            eprintln!(
                "A2 teardown detached {detached} wedged rank thread(s) after failure deadline"
            );
            crate::backend::ascend::runtime::mark_quarantined();
            std::mem::forget(self._bootstrap.take());
        } else {
            drop(self._bootstrap.take());
        }
        if let Some(handle) = host_release
            && handle.join().is_err()
        {
            eprintln!("CPU table release thread panicked during teardown");
        }
    }
}

fn exchange(peers: &Transport, command: Command) -> Result<Vec<Reply>> {
    peers.exchange(command)
}

fn try_combine_allocations_with(
    peers: &Transport,
    replies: Vec<Reply>,
    owner: usize,
    snapshot: u64,
) -> Result<Option<BTreeMap<u64, usize>>> {
    if let Some(reason) = replies.iter().find_map(|reply| match reply {
        Reply::SaveSkipped(reason) => Some(reason.as_str()),
        _ => None,
    }) {
        if super::diag().batch_profile {
            eprintln!("A2 prefix save skipped for snapshot {snapshot}: {reason}");
        }
        peers.exchange(Command::RollbackSave { owner, snapshot })?;
        return Ok(None);
    }
    let mut result: Option<BTreeMap<u64, usize>> = None;
    for (rank, reply) in replies.into_iter().enumerate() {
        let allocations = match reply {
            Reply::Allocations(allocations) | Reply::SavedAllocations { allocations, .. } => {
                allocations
            }
            _ => return Err("Invalid A2 snapshot allocation reply".into()),
        };
        merge_allocations(&mut result, rank, allocations)?;
    }
    Ok(Some(
        result.ok_or_else(|| "Empty A2 snapshot team".to_string())?,
    ))
}

fn has_fused_small_target_domain(target_domains: &[(bool, usize, usize)]) -> bool {
    target_domains
        .iter()
        .any(|&(decode, min_rows, max_rows)| !decode && min_rows <= 1 && max_rows != 31)
}

/// Packages with a fused small-target family execute online decode, prewarm,
/// and verification on the unified non-`batch_decode` target packets. Route
/// direct `decode=true` target layouts onto the same family so single-token
/// decode stays bit-exact with verification and shares prewarmed ACL Graphs.
fn normalize_target_layout(
    mut layout: Layout,
    fused_small_target: bool,
    capacity: usize,
) -> Layout {
    normalize_target_layout_in_place(&mut layout, fused_small_target, capacity);
    layout
}

fn normalize_target_layout_in_place(
    layout: &mut Layout,
    fused_small_target: bool,
    capacity: usize,
) {
    if layout.role == super::PacketRole::Target
        && layout.decode
        && fused_small_target
        && layout.rows.total <= capacity
    {
        layout.decode = false;
    }
}

fn forward(
    peers: &Transport,
    layout: Layout,
    tokens: Vec<Vec<u32>>,
    full: bool,
    graph_mode: crate::execution::CudaGraphMode,
) -> Result<(Vec<Output>, f64, f64)> {
    let (outputs, timing) =
        forward_with(peers, layout, tokens, full.into(), None, || {}, graph_mode)?;
    Ok((outputs, timing.seconds, timing.preparation))
}
#[cfg(test)]
fn preparation(states: &[CacheState], repeated: bool) -> Result<(bool, bool)> {
    let plan = preparation::plan(states, repeated, None)?;
    Ok((plan.invalidate, plan.capture()))
}

pub(super) struct PreparedForward {
    started: Instant,
    states: Vec<SplitStates>,
    pub workspace_fits: bool,
}
impl PreparedForward {
    pub fn all_graphs(&self) -> bool {
        self.states.iter().all(SplitStates::all_graphs)
    }
}

fn begin_forward(peers: &Transport, layout: &Layout) -> Result<PreparedForward> {
    let started = Instant::now();
    let cached = exchange(peers, Command::GrowCached(layout.clone(), None))?;
    let mut states = Vec::with_capacity(cached.len());
    let mut workspace_fits = true;
    for reply in cached {
        let Reply::SplitCached(state, fits, _) = reply else {
            return Err("Invalid A2 cache state reply".to_string());
        };
        states.push(state);
        workspace_fits &= fits;
    }
    Ok(PreparedForward {
        started,
        states,
        workspace_fits,
    })
}

fn plan_prewarm_part(states: &[CacheState]) -> Result<PartAction> {
    if states.is_empty() {
        return Err("Missing A2 TP cache states".into());
    }
    if states.iter().all(|s| *s == CacheState::Graph) {
        return Ok(PartAction {
            invalidate: false,
            prepare: None,
        });
    }
    let missing = states.contains(&CacheState::Missing);
    let all_missing = states.iter().all(|s| *s == CacheState::Missing);
    let graphs = states.contains(&CacheState::Graph);
    Ok(PartAction {
        invalidate: (!all_missing && missing) || graphs,
        prepare: Some(true),
    })
}

fn plan_prewarm_parts(states: &[SplitStates]) -> Result<SplitPlan> {
    if states.is_empty() {
        return Err("Missing A2 TP cache states".into());
    }
    let has_tail = states[0].tail.is_some();
    let has_head = states[0].head.is_some();
    if states
        .iter()
        .any(|s| s.tail.is_some() != has_tail || s.head.is_some() != has_head)
    {
        return Err("TP split packet shapes disagree across ranks".into());
    }
    let trunk = plan_prewarm_part(&states.iter().map(|s| s.trunk).collect::<Vec<_>>())?;
    let tail = has_tail
        .then(|| {
            let part = states.iter().map(|s| s.tail.unwrap()).collect::<Vec<_>>();
            plan_prewarm_part(&part)
        })
        .transpose()?;
    let head = has_head
        .then(|| {
            let part = states.iter().map(|s| s.head.unwrap()).collect::<Vec<_>>();
            plan_prewarm_part(&part)
        })
        .transpose()?;
    Ok(SplitPlan { trunk, tail, head })
}

fn capture_prewarm_layout(peers: &Transport, layout: &Layout) -> Result<bool> {
    let prepared = begin_forward(peers, layout)?;
    if !prepared.workspace_fits {
        return Ok(false);
    }
    if prepared.all_graphs() {
        return Ok(true);
    }
    let plan = plan_prewarm_parts(&prepared.states)?;
    if plan.any_invalidate() {
        exchange(
            peers,
            Command::InvalidateParts(
                layout.clone(),
                plan.trunk.invalidate,
                plan.tail.is_some_and(|a| a.invalidate),
                plan.head.is_some_and(|a| a.invalidate),
            ),
        )?;
    }
    if plan.any_prepare() {
        peers.exchange_heavy(Command::PrepareParts(layout.clone(), plan))?;
    }
    Ok(true)
}

fn part_action(plan: &preparation::Plan) -> PartAction {
    PartAction {
        invalidate: plan.invalidate,
        prepare: match plan.mode {
            preparation::Mode::BuildDirect => Some(false),
            preparation::Mode::CaptureReplay => Some(true),
            preparation::Mode::Direct | preparation::Mode::Replay => None,
        },
    }
}

struct ForwardDispatch {
    prepared: PreparedForward,
    layout: Layout,
    tokens: Vec<Vec<u32>>,
    readout: Readout,
    budget: Option<CaptureBudget>,
}

struct PlannedSplit {
    split_packet: bool,
    trunk_plan: preparation::Plan,
    tail_plan: Option<preparation::Plan>,
    head_plan: Option<preparation::Plan>,
    split_plan: SplitPlan,
    invalidate: bool,
    capture: bool,
    any_captured: bool,
    cached_prepare: bool,
}

struct ForwardOutcome {
    replicated: bool,
    shared_mode: bool,
    sampled: bool,
    has_rejection: bool,
    parameters: Arc<
        crate::sampling::Prepared<
            BTreeMap<usize, Vec<crate::backend::ascend::sampling::Parameters>>,
        >,
    >,
    first_input: Option<Arc<super::host_inputs::First>>,
    started: Instant,
    prepare_s: f64,
    capture: bool,
    any_captured: bool,
    invalidate: bool,
    partial_trunk_graph: bool,
    shared_setup: f64,
    setup: f64,
}

fn forward_with(
    peers: &Transport,
    layout: Layout,
    tokens: Vec<Vec<u32>>,
    readout: Readout,
    budget: Option<CaptureBudget>,
    maintenance: impl FnOnce(),
    graph_mode: crate::execution::CudaGraphMode,
) -> Result<(Vec<Output>, Timing)> {
    let prepared = begin_forward(peers, &layout)?;
    finish_forward(
        peers,
        ForwardDispatch {
            prepared,
            layout,
            tokens,
            readout,
            budget,
        },
        maintenance,
        graph_mode,
    )
    .map(|(outputs, timing, _)| (outputs, timing))
}

fn plan_split_execution(
    layout: &Layout,
    states: &[SplitStates],
    budget: Option<CaptureBudget>,
    graph_mode: crate::execution::CudaGraphMode,
) -> Result<PlannedSplit> {
    let graphs_enabled = graph_mode.uses_graph(layout.execution_phase());
    let repeated = layout.decode
        || layout.bucketed
        || layout.role == super::PacketRole::Draft
        || layout.outputs.len() > layout.segments.len()
            && layout
                .decoder_roles
                .iter()
                .all(|r| *r == super::replay::Role::Continue);
    let trunk_states: Vec<CacheState> = states.iter().map(|s| s.trunk).collect();
    let has_tail = states.first().is_some_and(|s| s.tail.is_some());
    let has_head = states.first().is_some_and(|s| s.head.is_some());
    if states
        .iter()
        .any(|s| s.tail.is_some() != has_tail || s.head.is_some() != has_head)
    {
        return Err("TP split packet shapes disagree across ranks".into());
    }
    let split_packet = has_tail || has_head;
    let min_warmup = if layout.bucketed || layout.role == super::PacketRole::Draft {
        1
    } else if repeated {
        2
    } else {
        8
    };
    let plan_part = |part_states: &[CacheState],
                     part_budget: Option<CaptureBudget>,
                     allow_new_capture: bool| {
        let mut plan = if graphs_enabled {
            preparation::plan_with_warmup(part_states, repeated, part_budget, min_warmup)?
        } else {
            preparation::direct_plan(part_states)?
        };
        if !allow_new_capture && plan.mode == preparation::Mode::CaptureReplay {
            plan.mode = if plan.invalidate {
                preparation::Mode::BuildDirect
            } else {
                preparation::Mode::Direct
            };
            plan.reason = "trunk_direct";
        }
        Ok::<_, String>(plan)
    };
    let bucket_budget = |capture_scale: f64| {
        budget.map(|mut b| {
            if layout.bucketed || layout.role == super::PacketRole::Draft {
                if b.max_uses.is_none() {
                    b.uses = b.uses.max(24.);
                    if b.direct_s
                        .zip(b.replay_s)
                        .is_some_and(|(direct, replay)| direct <= replay * 1.02)
                    {
                        b.replay_s = None;
                    }
                }
                if let Some(c) = &mut b.capture_s {
                    *c *= capture_scale;
                }
            }
            b
        })
    };
    let allow_tail_head_capture =
        layout.bucketed || !(has_tail && !layout.decode && layout.rows.total >= 512);
    let trunk_plan = plan_part(
        &trunk_states,
        bucket_budget(if has_tail { 0.55 } else { 1.0 }),
        true,
    )?;
    let stagger_tail = layout.bucketed
        && trunk_plan.mode == preparation::Mode::CaptureReplay
        && budget.is_some_and(|b| {
            b.slack_s.is_finite()
                && b.capture_s.unwrap_or(0.) * 1.5 + b.replay_s.or(b.direct_s).unwrap_or(0.)
                    > b.slack_s
        });
    let tail_plan = if has_tail {
        let tail_states: Vec<_> = states
            .iter()
            .map(|s| s.tail.ok_or("Missing tail cache state"))
            .collect::<std::result::Result<_, _>>()?;
        let scale = if trunk_plan.mode == preparation::Mode::Replay {
            0.45
        } else {
            1.0
        };
        Some(plan_part(
            &tail_states,
            bucket_budget(scale),
            allow_tail_head_capture && trunk_plan.capture() && !stagger_tail,
        )?)
    } else {
        None
    };
    let head_plan = if has_head {
        let head_states: Vec<_> = states
            .iter()
            .map(|s| s.head.ok_or("Missing head cache state"))
            .collect::<std::result::Result<_, _>>()?;
        let scale = if trunk_plan.mode == preparation::Mode::Replay
            && tail_plan
                .as_ref()
                .is_none_or(|p| p.mode == preparation::Mode::Replay)
        {
            0.10
        } else {
            1.0
        };
        let allow_head = allow_tail_head_capture
            && !stagger_tail
            && trunk_plan.capture()
            && tail_plan.as_ref().is_none_or(preparation::Plan::capture);
        Some(plan_part(&head_states, bucket_budget(scale), allow_head)?)
    } else {
        None
    };
    let split_plan = SplitPlan {
        trunk: part_action(&trunk_plan),
        tail: tail_plan.as_ref().map(part_action),
        head: head_plan.as_ref().map(part_action),
    };
    let invalidate = split_plan.any_invalidate();
    let capture = trunk_plan.capture()
        && tail_plan.as_ref().is_none_or(preparation::Plan::capture)
        && head_plan.as_ref().is_none_or(preparation::Plan::capture);
    let any_captured = [Some(&trunk_plan), tail_plan.as_ref(), head_plan.as_ref()]
        .into_iter()
        .flatten()
        .any(|p| p.mode == preparation::Mode::CaptureReplay);
    let cached_prepare = !invalidate && !split_plan.any_prepare();
    Ok(PlannedSplit {
        split_packet,
        trunk_plan,
        tail_plan,
        head_plan,
        split_plan,
        invalidate,
        capture,
        any_captured,
        cached_prepare,
    })
}

type ForwardBudgetHint = Option<(usize, usize, usize, usize)>;

fn finish_forward(
    peers: &Transport,
    dispatch: ForwardDispatch,
    maintenance: impl FnOnce(),
    graph_mode: crate::execution::CudaGraphMode,
) -> Result<(Vec<Output>, Timing, ForwardBudgetHint)> {
    let ForwardDispatch {
        prepared,
        layout,
        tokens,
        readout,
        mut budget,
    } = dispatch;
    let mut maintenance = Some(maintenance);
    let PreparedForward {
        started, states, ..
    } = prepared;
    if let Some(budget) = &mut budget {
        budget.slack_s -= started.elapsed().as_secs_f64();
    }
    let graphs_enabled = graph_mode.uses_graph(layout.execution_phase());
    let PlannedSplit {
        split_packet,
        trunk_plan,
        tail_plan,
        head_plan,
        split_plan,
        invalidate,
        capture,
        any_captured,
        cached_prepare,
    } = plan_split_execution(&layout, &states, budget, graph_mode)?;
    if budget.is_some_and(|b| b.trace) {
        super::log_async(format!(
            "A2_EXECUTION_PLAN {}",
            serde_json::json!({
                "role": format!("{:?}", layout.role), "rows": layout.rows.total,
                "mode": trunk_plan.mode, "reason": trunk_plan.reason, "invalidate": invalidate,
                "tail_mode": tail_plan.as_ref().map(|p| p.mode),
                "head_mode": head_plan.as_ref().map(|p| p.mode),
                "budget": budget,
            })
        ));
    }
    if !cached_prepare && let Some(maintenance) = maintenance.take() {
        maintenance();
    }
    if invalidate {
        exchange(
            peers,
            Command::InvalidateParts(
                layout.clone(),
                split_plan.trunk.invalidate,
                split_plan.tail.is_some_and(|a| a.invalidate),
                split_plan.head.is_some_and(|a| a.invalidate),
            ),
        )?;
    }
    if !cached_prepare {
        peers.exchange_heavy(Command::PrepareParts(layout.clone(), split_plan))?;
    }
    let mut shared = vec![];
    let mut shared_setup = 0.;
    if graphs_enabled && !capture && super::shared::eligible(&layout) && super::shared::enabled() {
        let read = |replies: Vec<Reply>| -> Result<Vec<Vec<super::shared::State>>> {
            replies
                .into_iter()
                .map(|r| match r {
                    Reply::Shared(s) => Ok(s),
                    _ => Err("Invalid shared Graph state reply".into()),
                })
                .collect()
        };
        let states = read(exchange(peers, Command::Shared(layout.clone()))?)?;
        let slack = budget.map_or(f64::INFINITY, |b| b.slack_s - b.direct_s.unwrap_or(0.))
            - started.elapsed().as_secs_f64();
        let (ready, candidate) = super::shared::plan(&states, slack)?;
        shared = ready;
        if let Some(id) = candidate {
            if let Some(maintenance) = maintenance.take() {
                maintenance();
            }
            let capture_started = Instant::now();
            let states = read(peers.exchange_heavy(Command::CaptureShared(layout.clone(), id))?)?;
            shared_setup = capture_started.elapsed().as_secs_f64();
            shared = super::shared::plan(&states, -1.)?.0;
        }
    }
    let prepare_s = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let replicated = layout.role == super::PacketRole::Draft;
    let shared_mode = !shared.is_empty();
    let partial_trunk_graph = split_packet && trunk_plan.capture() && !capture;
    if shared_mode && (budget.is_some_and(|b| b.trace) || super::diag().batch_profile) {
        super::log_async(format!(
            "A2_SHARED_PLAN {}",
            serde_json::json!({"rows": layout.rows.total, "pieces": shared.len(), "setup_s": shared_setup})
        ));
    }
    let sampled = !readout.draws.is_empty();
    let has_rejection = !readout.rejection.is_empty();
    let parameters = Arc::clone(&readout.parameters);
    let first_input = readout.first_input.clone();
    peers.send(Command::Forward(layout, tokens, readout, shared))?;
    if let Some(maintenance) = maintenance {
        maintenance();
    }
    let results = peers.collect()?;
    collect_forward_outputs(
        results,
        ForwardOutcome {
            replicated,
            shared_mode,
            sampled,
            has_rejection,
            parameters,
            first_input,
            started,
            prepare_s,
            capture,
            any_captured,
            invalidate,
            partial_trunk_graph,
            shared_setup,
            setup: if cached_prepare {
                shared_setup
            } else {
                prepare_s
            },
        },
    )
}

fn collect_forward_outputs(
    results: Vec<Reply>,
    outcome: ForwardOutcome,
) -> Result<(Vec<Output>, Timing, ForwardBudgetHint)> {
    let ForwardOutcome {
        replicated,
        shared_mode,
        sampled,
        has_rejection,
        parameters,
        first_input,
        started,
        prepare_s,
        capture,
        any_captured,
        invalidate,
        partial_trunk_graph,
        shared_setup,
        setup,
    } = outcome;
    if super::diag().batch_profile
        && let Some(first) = first_input
        && first.prepared.seconds() > 0.
        && let Ok(data) = first.prepared.get()
    {
        super::log_async(format!(
            "A2_HOST_INPUT {}",
            serde_json::json!({
                "rows": data.rows, "reused_rows": data.reused_rows,
                "forecast_wait_s": data.wait_s,
                "prepare_s": first.prepared.seconds(),
            })
        ));
    }
    let mut acc = BudgetAccumulator::new(!results.is_empty());
    let ranks = results
        .into_iter()
        .map(|reply| match reply {
            Reply::Outputs(outputs, actual_shared, budget) if actual_shared == shared_mode => {
                if let Some((dev, sess, idle)) = budget {
                    acc.record(dev, sess, idle);
                } else {
                    acc.all_valid = false;
                }
                Ok(outputs)
            }
            _ => Err("Invalid A2 output reply".into()),
        })
        .collect::<Result<Vec<_>>>()?;
    let budget_hint = acc
        .valid()
        .then_some((acc.min_free, acc.max_free, acc.min_sess, acc.idle()));
    let mut outputs = ranks.first().cloned().ok_or("Missing A2 TP output")?;
    if ranks.iter().any(|rank| rank.len() != outputs.len()) {
        return Err("A2 TP output count differs".into());
    }
    let mut owner_positions = BTreeMap::<usize, usize>::new();
    let prepared_parameters = parameters.get()?;
    for (i, output) in outputs.iter_mut().enumerate() {
        output.logits.clear();
        output.error = None;
        let position = owner_positions.entry(output.owner).or_default();
        let row_error = prepared_parameters
            .get(&output.owner)
            .and_then(|rows| rows.get(*position))
            .and_then(|p| p.error.clone());
        *position += 1;
        for rank in &ranks {
            let value = rank.get(i).ok_or("A2 TP output count differs")?;
            if value.owner != output.owner {
                return Err("A2 TP output owner differs".into());
            }
            if replicated && value.token != output.token {
                return Err("DSpark TP proposal pools disagree".into());
            }
            if value.value > output.value
                || value.value == output.value && value.token < output.token
            {
                output.token = value.token;
                output.value = value.value;
                output.summary.clone_from(&value.summary);
            }
            output.logits.extend_from_slice(&value.logits);
        }
        if let Some(error) = row_error {
            output.error = Some(error);
            output.summary = None;
            continue;
        }
        let summaries: Vec<_> = ranks.iter().filter_map(|r| r[i].summary.as_ref()).collect();
        if !summaries.is_empty() {
            if summaries.len() != ranks.len() {
                return Err("TP probability summaries differ".into());
            }
            match crate::backend::ascend::sampling::report(
                &summaries,
                output
                    .summary
                    .as_ref()
                    .ok_or("Missing chosen sampling summary")?,
                output.token,
            ) {
                Ok(report) => output.report = Some(report),
                Err(error) if error == "Grammar permits no tokens" => {
                    output.error = Some(error);
                    output.summary = None;
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        if sampled && !output.value.is_finite() {
            output.error = Some("Grammar permits no tokens".into());
        } else if has_rejection && output.value == f32::MIN {
            output.error = Some("Rejected proposal has no residual mass".into());
        }
        output.summary = None;
    }
    Ok((
        outputs,
        Timing {
            mask_rows: prepared_parameters
                .values()
                .flatten()
                .filter(|p| p.mask.is_some())
                .count(),
            report_rows: prepared_parameters
                .values()
                .flatten()
                .filter(|p| p.top_logprobs.is_some())
                .count(),
            mask_prepare_s: parameters.seconds(),
            captured: any_captured,
            invalidated: invalidate,
            seconds: started.elapsed().as_secs_f64(),
            preparation: prepare_s,
            replay: capture,
            shared: shared_mode || partial_trunk_graph,
            shared_setup: if partial_trunk_graph && any_captured {
                prepare_s
            } else {
                shared_setup
            },
            setup,
        },
        budget_hint,
    ))
}

#[cfg(test)]
mod tests;
