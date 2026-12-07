//! Owned CANN resources. Every asynchronous submission retains its storage.
mod host_transfer;
mod input_transfer;
mod virtual_memory;
use super::{
    DriverLease, acquire,
    api::{Api, Handle},
    check,
};
use crate::artifact::Result;
use orinfer_model_sdk::device::{Backend, DeviceOwner, MemoryRange};
use std::{
    any::Any,
    cell::{Cell, RefCell},
    ptr,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
pub(crate) use virtual_memory::PagedPhysical;

static QUARANTINED: AtomicBool = AtomicBool::new(false);

/// Standalone runners must bypass native exit hooks after an unfenced failure,
/// even when the owning Rust worker has finished retiring its resources.
pub fn has_quarantined_resources() -> bool {
    QUARANTINED.load(Ordering::Acquire)
}

/// Mark native Ascend resources as quarantined (e.g. when a wedged TP rank
/// thread is detached on failure teardown) so standalone runners bypass CANN
/// process-exit destructors via `_exit`.
pub(crate) fn mark_quarantined() {
    QUARANTINED.store(true, Ordering::Release);
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub device_bytes: usize,
    pub pinned_bytes: usize,
    pub timeout_ms: i32,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            device_bytes: 256 << 20,
            pinned_bytes: 32 << 20,
            timeout_ms: 10_000,
        }
    }
}

/// One thread owns a context and two ordered streams. Buffers and completions
/// retain the context, and Rc intentionally prevents moving it to another thread.
pub struct Session {
    pub(crate) context: Rc<Context>,
    pending: RefCell<Vec<Rc<Completion>>>,
    // Session ownership avoids a Context -> Pinned -> Context Rc cycle.
    // Physical idle capacity remains charged to the pinned-memory budget.
    pinned_cache: RefCell<Vec<Rc<Pinned>>>,
}
pub(crate) struct Context {
    pub(super) driver: Arc<DriverLease>,
    pub(super) api: Api,
    pub handle: Handle,
    compute: Handle,
    transfer: Handle,
    owner: DeviceOwner,
    device: u32,
    vmm: Cell<Option<virtual_memory::Api>>,
    limits: Limits,
    device_bytes: Cell<usize>,
    pinned_bytes: Cell<usize>,
    pub(crate) poisoned: Cell<bool>,
    graph_mode: Cell<crate::execution::CudaGraphMode>,
    pool_enabled: Cell<bool>,
    // Only retired completion generations enter this context-local cache.
    // Raw handles avoid an Rc cycle back into their owning context.
    completion_events: RefCell<Vec<Handle>>,
    // Fenced auxiliary branch streams/events returned by dropped Branches.
    pub(crate) branch_streams: RefCell<Vec<Handle>>,
    pub(crate) branch_events: RefCell<Vec<Handle>>,
    // Optional context-local recycling pools for snapshot/device buffers (<=24 MiB)
    // and VMM physical pages (2 MiB), avoiding hot-path aclrtMalloc/Free ioctls.
    pub(crate) device_pool: RefCell<Vec<(Handle, usize)>>,
    pub(crate) physical_page_pool: RefCell<Vec<(u64, usize)>>,
    last_hbm_free: Cell<Option<(std::time::Instant, usize, usize)>>,
    compute_seq: Cell<u64>,
    compute_synced_seq: Cell<u64>,
    transfer_seq: Cell<u64>,
    transfer_synced_seq: Cell<u64>,
}

pub(crate) struct Current<'a> {
    context: &'a Context,
    previous: Handle,
}
impl Context {
    pub(crate) fn retire(&self) {
        self.poisoned.set(true);
        QUARANTINED.store(true, Ordering::Release);
    }
    pub(crate) fn mark_dirty(&self, stream: Handle) -> u64 {
        if stream == self.transfer {
            let next = self.transfer_seq.get().wrapping_add(1);
            self.transfer_seq.set(next);
            next
        } else {
            let next = self.compute_seq.get().wrapping_add(1);
            self.compute_seq.set(next);
            next
        }
    }
    pub(crate) fn mark_synced(&self, stream: Handle, seq: u64) {
        if stream == self.transfer {
            if seq > self.transfer_synced_seq.get() {
                self.transfer_synced_seq.set(seq);
            }
        } else if seq > self.compute_synced_seq.get() {
            self.compute_synced_seq.set(seq);
        }
    }
    pub(crate) fn compute_stream(&self) -> Handle {
        self.mark_dirty(self.compute);
        self.compute
    }
    pub(crate) fn timeout_ms(&self) -> i32 {
        self.limits.timeout_ms
    }
    pub fn enter(&self) -> Result<Current<'_>> {
        // A failed fence retires every outstanding operation. Re-entering for
        // each completion/graph destructor would repeat the same device timeout
        // and could release backing whose execution has not stopped.
        self.ready()?;
        let previous = self.api.current()?;
        if previous != self.handle {
            // SAFETY: Retained ACL library and owned context.
            unsafe {
                check(
                    (self.api.set_context)(self.handle),
                    "set current ACL context",
                )?;
            }
        }
        Ok(Current {
            context: self,
            previous,
        })
    }
    fn sync(&self, stream: Handle) -> Result<()> {
        self.ready()?;
        let target_seq = if stream == self.transfer {
            let seq = self.transfer_seq.get();
            if seq == self.transfer_synced_seq.get() {
                return Ok(());
            }
            seq
        } else {
            let seq = self.compute_seq.get();
            if stream == self.compute && seq == self.compute_synced_seq.get() {
                return Ok(());
            }
            seq
        };
        let _current = self.enter()?;
        // SAFETY: This live stream belongs to this retained context.
        let result = check(
            unsafe { (self.api.sync_stream)(stream, self.limits.timeout_ms) },
            "synchronize ACL stream",
        );
        if result.is_err() {
            self.retire();
        } else {
            self.mark_synced(stream, target_seq);
        }
        result
    }
    fn ready(&self) -> Result<()> {
        if self.poisoned.get() {
            return Err("Ascend session retired after an execution failure".into());
        }
        Ok(())
    }
    pub(crate) fn pooled_device_bytes(&self) -> usize {
        let buf_bytes: usize = self.device_pool.borrow().iter().map(|&(_, b)| b).sum();
        let page_bytes: usize = self
            .physical_page_pool
            .borrow()
            .iter()
            .map(|&(_, b)| b)
            .sum();
        buf_bytes + page_bytes
    }
    pub(crate) fn trim_device_caches(&self) {
        if self.poisoned.get() {
            return;
        }
        let bufs: Vec<(Handle, usize)> = self.device_pool.borrow_mut().drain(..).collect();
        let pages: Vec<(u64, usize)> = self.physical_page_pool.borrow_mut().drain(..).collect();
        if bufs.is_empty() && pages.is_empty() {
            return;
        }
        if let Ok(_current) = self.enter() {
            for (pointer, bytes) in bufs {
                // SAFETY: Cached allocations have zero remaining live Rc<Allocation> owners.
                if unsafe { (self.api.free)(pointer) } == 0 {
                    self.device_bytes.set(self.device_bytes.get() - bytes);
                }
            }
            if let Some(vmm) = self.vmm.get() {
                for (handle, bytes) in pages {
                    if vmm.free_physical(handle) == 0 {
                        self.device_bytes.set(self.device_bytes.get() - bytes);
                    }
                }
            }
        }
    }
}
impl Drop for Current<'_> {
    fn drop(&mut self) {
        if !self.previous.is_null() && self.previous != self.context.handle {
            // SAFETY: This guard restores the previous live thread-local context.
            unsafe {
                (self.context.api.set_context)(self.previous);
            }
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if self.poisoned.get() {
            // Native streams remain quarantined until process exit, together
            // with the library whose callbacks may still reference them.
            std::mem::forget(Arc::clone(&self.driver));
            return;
        }
        // No allocation or completion can outlive the last Rc<Context>. Never
        // reset a device: other processes and independently owned contexts exist.
        let mut previous = ptr::null_mut();
        // SAFETY: This sole owner retains the library through all destruction.
        unsafe {
            (self.api.get_context)(&mut previous);
            if !self.handle.is_null() {
                (self.api.set_context)(self.handle);
            }
            for event in self.completion_events.get_mut().drain(..) {
                // Every cached event was fenced and lost its last Ticket/waiter.
                (self.api.destroy_event)(event);
            }
            for event in self.branch_events.get_mut().drain(..) {
                (self.api.destroy_event)(event);
            }
            for stream in self.branch_streams.get_mut().drain(..) {
                if !stream.is_null() {
                    (self.api.sync_stream)(stream, self.limits.timeout_ms);
                    (self.api.destroy_stream)(stream);
                }
            }
            for stream in [self.transfer, self.compute] {
                if !stream.is_null() {
                    (self.api.sync_stream)(stream, self.limits.timeout_ms);
                    (self.api.destroy_stream)(stream);
                }
            }
            for (pointer, _) in self.device_pool.get_mut().drain(..) {
                (self.api.free)(pointer);
            }
            if let Some(vmm) = self.vmm.get() {
                for (handle, _) in self.physical_page_pool.get_mut().drain(..) {
                    vmm.free_physical(handle);
                }
            }
            if !self.handle.is_null() {
                (self.api.destroy_context)(self.handle);
            }
            if !previous.is_null() && previous != self.handle {
                (self.api.set_context)(previous);
            }
        }
    }
}

#[derive(Clone)]
pub struct Buffer {
    allocation: Rc<Allocation>,
    offset: usize,
    bytes: usize,
}
struct Allocation {
    context: Rc<Context>,
    pointer: Handle,
    bytes: usize,
    virtual_memory: Option<RefCell<virtual_memory::Reservation>>,
}
impl Buffer {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub(crate) fn pointer(&self) -> Handle {
        // SAFETY: Every view is checked against its retained allocation.
        unsafe { self.allocation.pointer.cast::<u8>().add(self.offset).cast() }
    }
    /// A bounded tensor view retains the original allocation and its context.
    pub fn slice(&self, offset: usize, bytes: usize) -> Result<Self> {
        MemoryRange { offset, bytes }.within(self.bytes())?;
        if bytes == 0 {
            return Err("Ascend tensor view must be nonempty".into());
        }
        Ok(Self {
            allocation: Rc::clone(&self.allocation),
            offset: self.offset + offset,
            bytes,
        })
    }
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.allocation, &other.allocation)
            && self.offset < other.offset + other.bytes
            && other.offset < self.offset + self.bytes
    }
    fn range(&self, offset: usize, bytes: usize) -> Result<Handle> {
        MemoryRange { offset, bytes }.within(self.bytes())?;
        // SAFETY: Checked byte offset within this owned device allocation.
        Ok(unsafe { self.pointer().cast::<u8>().add(offset).cast() })
    }
}
impl Drop for Allocation {
    fn drop(&mut self) {
        if self.virtual_memory.is_some() {
            return;
        }
        const MAX_POOLED_BUF_BYTES: usize = 24 << 20;
        const MAX_POOLED_BUF_TOTAL: usize = 128 << 20;
        const MAX_POOLED_BUFS: usize = 64;
        if !self.context.poisoned.get()
            && self.context.pool_enabled.get()
            && self.bytes <= MAX_POOLED_BUF_BYTES
        {
            let mut pool = self.context.device_pool.borrow_mut();
            let used: usize = pool.iter().map(|&(_, b)| b).sum();
            if pool.len() < MAX_POOLED_BUFS
                && used.saturating_add(self.bytes) <= MAX_POOLED_BUF_TOTAL
            {
                pool.push((self.pointer, self.bytes));
                return;
            }
        }
        if let Ok(_current) = self.context.enter() {
            // SAFETY: Async users retain Buffer until their completion. This is
            // the last allocation reference; the context remains live.
            if unsafe { (self.context.api.free)(self.pointer) } == 0 {
                self.context
                    .device_bytes
                    .set(self.context.device_bytes.get() - self.bytes);
            }
        }
    }
}

struct Pinned {
    context: Rc<Context>,
    pointer: Handle,
    bytes: usize,
}
impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: Completion retains this pinned storage through the DMA fence.
        if unsafe { (self.context.api.free_host)(self.pointer) } == 0 {
            self.context
                .pinned_bytes
                .set(self.context.pinned_bytes.get() - self.bytes);
        }
    }
}
struct Retained {
    _buffers: Vec<Buffer>,
    _extra: Option<Box<dyn Any>>,
    _host: Option<Rc<Pinned>>,
}
struct Completion {
    context: Rc<Context>,
    stream: Handle,
    event: Handle,
    seq: u64,
    complete: Cell<bool>,
    retained: RefCell<Option<Retained>>,
}
impl Completion {
    fn done(&self) -> Result<bool> {
        if self.complete.get() {
            return Ok(true);
        }
        let _current = self.context.enter()?;
        // aclrtEventRecordedStatus: NOT_READY=0, COMPLETE=1. Wait-status is
        // different: no pending stream waiters does not complete the record.
        let mut state = 0;
        check(
            // SAFETY: Recorded event belongs to the retained context; state is live.
            unsafe { (self.context.api.query_event)(self.event, &mut state) },
            "query ACL completion",
        )?;
        match state {
            1 => {
                // Keep retirement through wait()/Drop even after a completed
                // record query, so retained DMA storage has one hard-fence
                // release path shared with explicit waits and teardown.
                Ok(true)
            }
            0 => Ok(false),
            _ => Err("Unknown ACL recorded-event status".into()),
        }
    }
    fn wait(&self) -> Result<()> {
        if !self.complete.get() {
            let _current = self.context.enter()?;
            // SAFETY: Recorded event remains live; timeout is validated at creation.
            let result = check(
                unsafe {
                    (self.context.api.sync_event)(self.event, self.context.limits.timeout_ms)
                },
                "wait for ACL completion",
            );
            if result.is_err() {
                self.context.retire();
            }
            result.map_err(|error| {
                format!(
                    "{error} (device={}, timeout_ms={})",
                    self.context.device, self.context.limits.timeout_ms
                )
            })?;
            self.complete.set(true);
            self.context.mark_synced(self.stream, self.seq);
        }
        // Release retained resources only after the event really completed;
        // a failed fence leaves them quarantined through Drop instead.
        self.retained.borrow_mut().take();
        Ok(())
    }
}
impl Drop for Completion {
    fn drop(&mut self) {
        if self.wait().is_err() {
            // A failed fence cannot prove DMA stopped. Quarantine its context,
            // event and backing until process exit instead of freeing live data.
            std::mem::forget(self.retained.get_mut().take());
            std::mem::forget(Rc::clone(&self.context));
            return;
        }
        // Drop runs only after all Ticket clones, pending references and queued
        // compute waiters release this generation. Keep its hard-fenced event
        // for a later record; capture events have separate ownership and flags.
        const MAX_IDLE_COMPLETIONS: usize = 256;
        if !self.context.poisoned.get() {
            let mut idle = self.context.completion_events.borrow_mut();
            if idle.len() < MAX_IDLE_COMPLETIONS {
                idle.push(self.event);
                return;
            }
        }
        if let Ok(_current) = self.context.enter() {
            // SAFETY: Completed event has no outstanding storage dependencies.
            unsafe {
                (self.context.api.destroy_event)(self.event);
            }
        }
    }
}

#[derive(Clone)]
pub struct Ticket {
    completion: Rc<Completion>,
}

/// Ordered D2H storage retained independently of later compute submissions.
pub(crate) struct Readback {
    ticket: Ticket,
    host: Rc<Pinned>,
    spans: Vec<(usize, usize)>,
}
impl Ticket {
    pub fn wait(&self) -> Result<()> {
        self.completion.wait()
    }
    pub fn is_ready(&self) -> Result<bool> {
        self.completion.done()
    }
}

impl Session {
    pub(crate) fn set_graph_mode(&self, mode: crate::execution::CudaGraphMode) {
        self.context.graph_mode.set(mode);
    }
    pub(crate) fn graph_mode(&self) -> crate::execution::CudaGraphMode {
        self.context.graph_mode.get()
    }
    pub(crate) fn graphs_enabled_for(&self, phase: crate::execution::ExecutionPhase) -> bool {
        self.graph_mode().uses_graph(phase)
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn set_graphs_enabled(&self, enabled: bool) {
        self.set_graph_mode(if enabled {
            crate::execution::CudaGraphMode::Full
        } else {
            crate::execution::CudaGraphMode::Off
        });
    }
    pub(crate) fn graphs_enabled(&self) -> bool {
        self.graph_mode() != crate::execution::CudaGraphMode::Off
    }
    pub fn new(device: u32, limits: Limits) -> Result<Self> {
        Self::with_driver(acquire()?, device, limits)
    }
    pub(super) fn with_driver(
        driver: Arc<DriverLease>,
        device: u32,
        limits: Limits,
    ) -> Result<Self> {
        if limits.device_bytes == 0 || limits.pinned_bytes == 0 || limits.timeout_ms <= 0 {
            return Err("Ascend memory budgets and timeout must be positive".into());
        }
        let mut count = 0;
        // SAFETY: ACL initialized and count is a live writable scalar.
        check(unsafe { (driver.count)(&mut count) }, "ACL device count")?;
        if device >= count {
            return Err(format!(
                "Ascend device {device} outside device count {count}"
            ));
        }
        let ordinal = i32::try_from(device).map_err(|_| "Ascend device ordinal overflow")?;
        let api = Api::load(&driver)?;
        let mut context = Context {
            driver,
            api,
            handle: ptr::null_mut(),
            compute: ptr::null_mut(),
            transfer: ptr::null_mut(),
            owner: DeviceOwner::new(Backend::Ascend, device),
            device,
            vmm: Cell::new(None),
            limits,
            device_bytes: Cell::new(0),
            pinned_bytes: Cell::new(0),
            poisoned: Cell::new(false),
            graph_mode: Cell::new(crate::execution::CudaGraphMode::Full),
            pool_enabled: Cell::new(false),
            completion_events: RefCell::new(vec![]),
            branch_streams: RefCell::new(vec![]),
            branch_events: RefCell::new(vec![]),
            device_pool: RefCell::new(vec![]),
            physical_page_pool: RefCell::new(vec![]),
            last_hbm_free: Cell::new(None),
            compute_seq: Cell::new(1),
            compute_synced_seq: Cell::new(0),
            transfer_seq: Cell::new(1),
            transfer_synced_seq: Cell::new(0),
        };
        let previous = api.current()?;
        // SAFETY: Valid device index and live output slots. Only successful
        // creation transfers ownership; failed outputs may already be rolled back.
        // Context rolls back earlier successful resources on every later error.
        unsafe {
            let result = (|| -> Result<()> {
                let mut handle = ptr::null_mut();
                check(
                    (api.create_context)(&mut handle, ordinal),
                    "create ACL context",
                )?;
                context.handle = handle;
                let mut stream = ptr::null_mut();
                check(
                    (api.create_stream)(&mut stream),
                    "create ACL compute stream",
                )?;
                context.compute = stream;
                let mut stream = ptr::null_mut();
                check(
                    (api.create_stream)(&mut stream),
                    "create ACL transfer stream",
                )?;
                context.transfer = stream;
                Ok(())
            })();
            if !previous.is_null() {
                (api.set_context)(previous);
            }
            result?;
        }
        Ok(Self {
            context: Rc::new(context),
            pending: RefCell::new(vec![]),
            pinned_cache: RefCell::new(vec![]),
        })
    }
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        let _current = self.context.enter()?;
        let (mut free, mut total) = (0, 0);
        check(
            // SAFETY: Owned current context, live scalar outputs; ACL_HBM_MEM=1.
            unsafe { (self.context.api.memory_info)(1, &mut free, &mut total) },
            "ACL HBM memory info",
        )?;
        self.context.last_hbm_free.set(Some((
            std::time::Instant::now(),
            free,
            self.allocated_bytes(),
        )));
        Ok((free, total))
    }
    pub(crate) fn cached_hbm_free_conservative(
        &self,
        max_age: std::time::Duration,
    ) -> Option<usize> {
        let (at, free, alloc_at) = self.context.last_hbm_free.get()?;
        if at.elapsed() > max_age {
            return None;
        }
        let extra = self.allocated_bytes().saturating_sub(alloc_at);
        Some(free.saturating_sub(extra))
    }
    pub(crate) fn compute_stream(&self) -> Handle {
        self.context.compute_stream()
    }
    pub(crate) fn same_context(&self, context: &Rc<Context>) -> Result<()> {
        self.context.ready()?;
        if !Rc::ptr_eq(&self.context, context) {
            return Err("Ascend operation belongs to another session".into());
        }
        Ok(())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.context.device_bytes.get()
    }
    pub(crate) fn enable_device_pools(&self) {
        self.context.pool_enabled.set(true);
    }
    pub(crate) fn pooled_device_bytes(&self) -> usize {
        self.context.pooled_device_bytes()
    }
    pub(crate) fn trim_device_caches(&self) {
        self.context.trim_device_caches();
    }
    /// Allocate a mutable prefix snapshot bank as an individual pooled buffer so
    /// evicting any snapshot immediately releases or recycles 100% of its HBM.
    pub(crate) fn allocate_snapshot_bank(&self, bytes: usize) -> Result<Buffer> {
        self.allocate(bytes)
    }
    fn pool_matches(requested: usize, cached: usize) -> bool {
        if requested < 64 << 10 {
            cached == requested
        } else if requested <= 1 << 20 {
            cached >= requested && cached <= requested.saturating_add(256 << 10)
        } else if requested <= 4 << 20 {
            cached >= requested && cached <= requested.saturating_add(512 << 10)
        } else {
            cached >= requested && cached <= requested.saturating_add(2 << 20)
        }
    }
    pub(crate) fn has_pooled_buffer(&self, bytes: usize) -> bool {
        self.context.pool_enabled.get()
            && self
                .context
                .device_pool
                .borrow()
                .iter()
                .any(|&(_, b)| Self::pool_matches(bytes, b))
    }
    pub fn remaining_device_bytes(&self) -> usize {
        self.context
            .limits
            .device_bytes
            .saturating_sub(self.allocated_bytes())
    }
    /// Physical pinned storage, including idle reusable buffers.
    pub fn pinned_bytes(&self) -> usize {
        self.context.pinned_bytes.get()
    }
    pub(crate) fn pinned_limit(&self) -> usize {
        self.context.limits.pinned_bytes
    }
    /// Release cached idle capacity. In-flight backing stays completion-owned.
    pub fn trim_pinned_cache(&self) {
        self.pinned_cache
            .borrow_mut()
            .retain(|host| Rc::strong_count(host) != 1);
    }
    pub(crate) fn require(&self, buffer: &Buffer) -> Result<()> {
        self.context.ready()?;
        self.context.owner.require(buffer.allocation.context.owner)
    }
    pub fn allocate(&self, bytes: usize) -> Result<Buffer> {
        self.context.ready()?;
        self.reap()?;
        if bytes == 0 {
            return Err("Ascend allocation must be nonempty".into());
        }
        if self.context.pool_enabled.get() {
            let mut pool = self.context.device_pool.borrow_mut();
            if let Some((pos, _)) = pool
                .iter()
                .enumerate()
                .filter(|&(_, &(_, b))| Self::pool_matches(bytes, b))
                .min_by_key(|&(_, &(_, b))| b)
            {
                let (pointer, alloc_bytes) = pool.swap_remove(pos);
                return Ok(Buffer {
                    offset: 0,
                    bytes,
                    allocation: Rc::new(Allocation {
                        context: Rc::clone(&self.context),
                        pointer,
                        bytes: alloc_bytes,
                        virtual_memory: None,
                    }),
                });
            }
        }
        // Quantize pooled allocations (64 KiB..=24 MiB) into clean bucket sizes so
        // varying mutable snapshot lengths reuse pooled buffers without fragmentation.
        let alloc_bytes =
            if self.context.pool_enabled.get() && (64 << 10..=24 << 20).contains(&bytes) {
                let step = if bytes <= 1 << 20 {
                    128 << 10
                } else if bytes <= 4 << 20 {
                    512 << 10
                } else {
                    2 << 20
                };
                let aligned = bytes.next_multiple_of(step);
                if aligned <= self.remaining_device_bytes() {
                    aligned
                } else {
                    bytes
                }
            } else {
                bytes
            };
        if alloc_bytes > self.remaining_device_bytes() && self.pooled_device_bytes() > 0 {
            self.trim_device_caches();
        }
        let alloc_bytes = if alloc_bytes > self.remaining_device_bytes() {
            bytes
        } else {
            alloc_bytes
        };
        if alloc_bytes
            > self
                .context
                .limits
                .device_bytes
                .saturating_sub(self.allocated_bytes())
        {
            return Err(format!(
                "Ascend allocation {alloc_bytes} bytes exceeds remaining session budget {} bytes or is empty",
                self.context
                    .limits
                    .device_bytes
                    .saturating_sub(self.allocated_bytes())
            ));
        }
        let _current = self.context.enter()?;
        let mut pointer = ptr::null_mut();
        // SAFETY: Valid byte size and output slot. HUGE_FIRST=0 uses the
        // device's large-page pool with normal-page fallback; NORMAL_ONLY
        // exhausts the smaller normal-page pool before HBM is full.
        let mut status = unsafe { (self.context.api.malloc)(&mut pointer, alloc_bytes, 0) };
        if status != 0 && self.pooled_device_bytes() > 0 {
            self.trim_device_caches();
            // SAFETY: Same valid byte size and output slot after reclaiming pooled caches.
            status = unsafe { (self.context.api.malloc)(&mut pointer, alloc_bytes, 0) };
        }
        check(
            status,
            &format!(
                "allocate ACL device memory ({alloc_bytes} bytes, {} already allocated)",
                self.allocated_bytes()
            ),
        )?;
        if pointer.is_null() {
            return Err("ACL device allocation returned null".into());
        }
        self.context
            .device_bytes
            .set(self.allocated_bytes() + alloc_bytes);
        Ok(Buffer {
            offset: 0,
            bytes,
            allocation: Rc::new(Allocation {
                context: Rc::clone(&self.context),
                pointer,
                bytes: alloc_bytes,
                virtual_memory: None,
            }),
        })
    }
    fn pinned(&self, bytes: usize) -> Result<Rc<Pinned>> {
        if bytes == 0 || bytes > self.context.limits.pinned_bytes {
            return Err("Ascend pinned allocation exceeds session budget or is empty".into());
        }
        let mut cache = self.pinned_cache.borrow_mut();
        // Completion::wait releases the retained host reference only after a
        // hard DMA fence. A cache-only reference therefore has no DMA reader
        // or writer, even if its completed public Ticket still exists.
        if let Some(host) = cache
            .iter()
            .filter(|host| Rc::strong_count(host) == 1 && host.bytes >= bytes)
            .min_by_key(|host| host.bytes)
        {
            return Ok(Rc::clone(host));
        }
        while bytes
            > self
                .context
                .limits
                .pinned_bytes
                .saturating_sub(self.pinned_bytes())
        {
            let index = cache
                .iter()
                .enumerate()
                .filter(|(_, host)| Rc::strong_count(host) == 1)
                .max_by_key(|(_, host)| host.bytes)
                .map(|(index, _)| index)
                .ok_or("Ascend pinned allocation exceeds session budget or is empty")?;
            cache.swap_remove(index);
        }
        // Bound host bookkeeping as well as physical bytes. In-flight entries
        // are never evicted; excess transient allocations retain the original
        // completion-owned lifetime rather than growing the cache.
        const MAX_CACHED: usize = 64;
        if cache.len() == MAX_CACHED
            && let Some(index) = cache.iter().position(|host| Rc::strong_count(host) == 1)
        {
            cache.swap_remove(index);
        }
        let mut pointer = ptr::null_mut();
        check(
            // SAFETY: Live ACL runtime, positive bounded byte size and writable output.
            unsafe { (self.context.api.malloc_host)(&mut pointer, bytes) },
            "allocate ACL pinned memory",
        )?;
        if pointer.is_null() {
            return Err("ACL pinned allocation returned null".into());
        }
        self.context.pinned_bytes.set(self.pinned_bytes() + bytes);
        let host = Rc::new(Pinned {
            context: Rc::clone(&self.context),
            pointer,
            bytes,
        });
        if cache.len() < MAX_CACHED {
            cache.push(Rc::clone(&host));
        }
        Ok(host)
    }
    pub fn is_poisoned(&self) -> bool {
        self.context.poisoned.get()
    }
    pub fn reap(&self) -> Result<()> {
        let mut pending = self.pending.borrow_mut();
        if pending.is_empty() {
            return Ok(());
        }
        let mut fences = [None, None];
        // Submission order is retained in this vector. Probe the newest
        // completion on each stream first (O(1) fast path when idle); only
        // walk forward from oldest to newest when tail work is still in flight,
        // stopping immediately at the first incomplete event per stream.
        let mut latest = [None, None];
        for (index, completion) in pending.iter().enumerate().rev() {
            let slot = usize::from(completion.stream == self.context.transfer);
            if latest[slot].is_none() {
                latest[slot] = Some(index);
                if latest[0].is_some() && latest[1].is_some() {
                    break;
                }
            }
        }
        let mut scan_forward = [false, false];
        for slot in 0..2 {
            if let Some(index) = latest[slot] {
                if pending[index].done()? {
                    fences[slot] = Some(index);
                } else {
                    scan_forward[slot] = true;
                }
            }
        }
        if scan_forward[0] || scan_forward[1] {
            for (index, completion) in pending.iter().enumerate() {
                let slot = usize::from(completion.stream == self.context.transfer);
                if !scan_forward[slot] || Some(index) == latest[slot] {
                    continue;
                }
                if completion.done()? {
                    fences[slot] = Some(index);
                } else {
                    scan_forward[slot] = false;
                    if !scan_forward[0] && !scan_forward[1] {
                        break;
                    }
                }
            }
        }
        for index in fences.into_iter().flatten() {
            let stream = pending[index].stream;
            pending[index].wait()?;
            for completion in &pending[..=index] {
                if completion.stream == stream {
                    completion.complete.set(true);
                }
            }
        }
        // Mark covered generations before releasing nested ticket owners. A
        // ready query alone never permits releasing an unfenced DMA backing.
        for completion in pending.iter().filter(|c| c.complete.get()) {
            completion.wait()?;
        }
        pending.retain(|c| !c.complete.get());
        Ok(())
    }
    pub fn synchronize(&self) -> Result<()> {
        self.context.sync(self.context.transfer)?;
        self.context.sync(self.context.compute)?;
        // Both owned streams completed. Every pending fence was recorded on
        // one of them; mark all fences before releasing nested ticket owners.
        // Surviving public Tickets observe the same completed state.
        for pending in self.pending.borrow().iter() {
            pending.complete.set(true);
        }
        for pending in self.pending.borrow().iter() {
            pending.wait()?;
        }
        self.pending.borrow_mut().clear();
        Ok(())
    }
    pub fn wait_on_compute(&self, ticket: &Ticket) -> Result<Ticket> {
        self.context.ready()?;
        self.context
            .owner
            .require(ticket.completion.context.owner)?;
        // SAFETY: Both handles belong to this context. The compute completion
        // retains the source Ticket until the queued wait has itself completed.
        unsafe {
            self.submit_compute(vec![], Box::new(ticket.clone()), |stream| {
                check(
                    (self.context.api.wait_event)(
                        stream,
                        ticket.completion.event,
                        self.context.limits.timeout_ms,
                    ),
                    "ACL compute dependency",
                )
            })
        }
    }
    pub(crate) fn record_compute_event(&self) -> Result<Ticket> {
        self.submit(
            self.context.compute,
            Retained {
                _buffers: vec![],
                _host: None,
                _extra: None,
            },
            |_| Ok(()),
        )
    }
    pub(crate) fn wait_on_transfer(&self, ticket: &Ticket) -> Result<Ticket> {
        self.context.ready()?;
        self.context
            .owner
            .require(ticket.completion.context.owner)?;
        self.submit(
            self.context.transfer,
            Retained {
                _buffers: vec![],
                _host: None,
                _extra: Some(Box::new(ticket.clone())),
            },
            |stream| {
                check(
                    // SAFETY: Both handles belong to this context; transfer retains source Ticket.
                    unsafe {
                        (self.context.api.wait_event)(
                            stream,
                            ticket.completion.event,
                            self.context.limits.timeout_ms,
                        )
                    },
                    "ACL transfer dependency",
                )
            },
        )
    }
    fn submit(
        &self,
        stream: Handle,
        retained: Retained,
        enqueue: impl FnOnce(Handle) -> Result<()>,
    ) -> Result<Ticket> {
        self.context.ready()?;
        let _current = self.context.enter()?;
        let cached = self.context.completion_events.borrow_mut().pop();
        let mut event = cached.unwrap_or(ptr::null_mut());
        if event.is_null() {
            check(
                // SAFETY: Ex events support re-recording retired generations
                // without ResetEvent. ACL_EVENT_SYNC=1 also permits stream waits.
                unsafe { (self.context.api.create_event)(&mut event, 1) },
                "create ACL completion",
            )?;
        }
        let seq = self.context.mark_dirty(stream);
        let result = enqueue(stream).and_then(|()| {
            check(
                // SAFETY: Event and stream belong to this context, and retained
                // owns all backing through the recorded fence's completion.
                unsafe { (self.context.api.record_event)(event, stream) },
                "record ACL completion",
            )
        });
        if let Err(error) = result {
            if self.context.sync(stream).is_err() || self.context.poisoned.get() {
                std::mem::forget(retained);
                std::mem::forget(Rc::clone(&self.context));
            }
            // SAFETY: Event was created here. Its backing was fenced/quarantined.
            unsafe {
                (self.context.api.destroy_event)(event);
            }
            return Err(error);
        }
        let completion = Rc::new(Completion {
            context: Rc::clone(&self.context),
            stream,
            event,
            seq,
            complete: Cell::new(false),
            retained: RefCell::new(Some(retained)),
        });
        self.pending.borrow_mut().push(Rc::clone(&completion));
        Ok(Ticket { completion })
    }
    pub fn upload(&self, buffer: &Buffer, offset: usize, data: &[u8]) -> Result<Ticket> {
        self.require(buffer)?;
        let destination = buffer.range(offset, data.len())?;
        self.make_kv_writable(&[(
            buffer.clone(),
            MemoryRange {
                offset,
                bytes: data.len(),
            },
        )])?;
        self.reap()?;
        let host = self.pinned(data.len())?;
        // SAFETY: The pinned lease is exclusive and spans data.len().
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), host.pointer.cast(), data.len());
        }
        self.submit(
            self.context.transfer,
            Retained {
                _buffers: vec![buffer.clone()],
                _host: Some(Rc::clone(&host)),
                _extra: None,
            },
            |stream| {
                // SAFETY: Validated device extent and retained pinned source; H2D=1.
                check(
                    unsafe {
                        (self.context.api.memcpy)(
                            destination,
                            data.len(),
                            host.pointer,
                            data.len(),
                            1,
                            stream,
                        )
                    },
                    "ACL upload",
                )
            },
        )
    }
    fn input_pinned(&self, bytes: usize) -> Result<Rc<Pinned>> {
        loop {
            self.reap()?;
            match self.pinned(bytes) {
                Ok(host) => return Ok(host),
                Err(error)
                    if error == "Ascend pinned allocation exceeds session budget or is empty" =>
                {
                    // Only wait for already-recorded DMA backing. The enclosing
                    // packet completion is not recorded until submission ends.
                    let oldest = self
                        .pending
                        .borrow()
                        .iter()
                        .find(|c| {
                            c.retained
                                .borrow()
                                .as_ref()
                                .is_some_and(|r| r._host.is_some())
                        })
                        .cloned();
                    oldest.ok_or(error)?.wait()?;
                }
                Err(error) => return Err(error),
            }
        }
    }
    /// Copy complete inputs into bounded pinned slabs. Each slab's completion
    /// owns its DMA backing; pressure waits for the oldest submitted upload.
    /// Compute-stream order protects earlier readers of reused device inputs.
    pub(crate) fn upload_inputs(&self, inputs: &[(Buffer, Vec<u8>)]) -> Result<Ticket> {
        for (buffer, data) in inputs {
            if data.len() != buffer.bytes() {
                return Err("Model input upload byte extent differs".into());
            }
        }
        self.upload_regions(
            &inputs
                .iter()
                .map(|(b, d)| (b.clone(), 0, d.as_slice()))
                .collect::<Vec<_>>(),
        )
    }
    /// Upload borrowed regions in compute order, retaining only bounded pinned slabs.
    pub(crate) fn upload_regions(&self, inputs: &[(Buffer, usize, &[u8])]) -> Result<Ticket> {
        self.upload_regions_on(self.context.compute, inputs)
    }
    /// Upload borrowed regions asynchronously on the transfer stream to overlap H2D with compute.
    pub(crate) fn upload_regions_on_transfer(
        &self,
        inputs: &[(Buffer, usize, &[u8])],
    ) -> Result<Ticket> {
        self.upload_regions_on(self.context.transfer, inputs)
    }
    fn upload_regions_on(
        &self,
        stream: Handle,
        inputs: &[(Buffer, usize, &[u8])],
    ) -> Result<Ticket> {
        let mut bytes = 0usize;
        for (buffer, offset, data) in inputs {
            self.require(buffer)?;
            buffer.range(*offset, data.len())?;
            bytes = bytes
                .checked_add(data.len())
                .ok_or("Input upload overflow")?;
        }
        if bytes == 0 {
            return Err("Model input upload is empty".into());
        }
        let writes = inputs
            .iter()
            .map(|(buffer, offset, data)| {
                (
                    buffer.clone(),
                    MemoryRange {
                        offset: *offset,
                        bytes: data.len(),
                    },
                )
            })
            .collect::<Vec<_>>();
        self.make_kv_writable(&writes)?;
        let ordered = input_transfer::ordered(inputs);
        let inputs = &ordered;
        let capacity = (4 << 20).min(self.context.limits.pinned_bytes);
        // Weight loading can leave idle 8 MiB leases. Do not retain that
        // physical capacity for each small input slab queued behind compute.
        self.pinned_cache
            .borrow_mut()
            .retain(|host| host.bytes <= capacity || Rc::strong_count(host) != 1);
        let (mut index, mut offset) = (0, 0);
        let mut last = None;
        while bytes > 0 {
            let size = bytes.min(capacity);
            let host = self.input_pinned(size)?;
            let mut pieces = vec![];
            let mut written = 0;
            while written < size {
                let (buffer, destination_offset, data) = &inputs[index];
                let count = (data.len() - offset).min(size - written);
                // SAFETY: The exclusive slab and source span were checked;
                // every caller-owned byte is copied before returning.
                unsafe {
                    ptr::copy_nonoverlapping(
                        data.as_ptr().add(offset),
                        host.pointer.cast::<u8>().add(written),
                        count,
                    );
                }
                input_transfer::append(
                    &mut pieces,
                    buffer,
                    destination_offset + offset,
                    written,
                    count,
                );
                written += count;
                offset += count;
                if offset == data.len() {
                    index += 1;
                    offset = 0;
                }
            }
            last = Some(self.submit(
                stream,
                Retained {
                    _buffers: pieces.iter().map(|(b, ..)| b.clone()).collect(),
                    _host: Some(Rc::clone(&host)),
                    _extra: None,
                },
                |stream| {
                    for (buffer, offset, start, count) in &pieces {
                        let destination = buffer.range(*offset, *count)?;
                        check(
                            // SAFETY: Checked destination and slab extents,
                            // retained source and destination; H2D=1.
                            unsafe {
                                (self.context.api.memcpy)(
                                    destination,
                                    *count,
                                    host.pointer.cast::<u8>().add(*start).cast(),
                                    *count,
                                    1,
                                    stream,
                                )
                            },
                            "ACL input upload",
                        )?;
                    }
                    Ok(())
                },
            )?);
            bytes -= size;
        }
        last.ok_or_else(|| "Model input upload is empty".into())
    }
    pub fn download(&self, buffer: &Buffer, offset: usize, bytes: usize) -> Result<Vec<u8>> {
        self.require(buffer)?;
        let source = buffer.range(offset, bytes)?;
        // Download observes all producers on both owned streams before copying.
        self.synchronize()?;
        let host = self.pinned(bytes)?;
        let ticket = self.submit(
            self.context.transfer,
            Retained {
                _buffers: vec![buffer.clone()],
                _host: Some(Rc::clone(&host)),
                _extra: None,
            },
            |stream| {
                // SAFETY: Retained device source and pinned destination span bytes; D2H=2.
                check(
                    unsafe {
                        (self.context.api.memcpy)(host.pointer, bytes, source, bytes, 2, stream)
                    },
                    "ACL download",
                )
            },
        )?;
        ticket.wait()?;
        let mut out = vec![0; bytes];
        // SAFETY: DMA completed, pinned source and host destination span bytes.
        unsafe {
            ptr::copy_nonoverlapping(host.pointer.cast(), out.as_mut_ptr(), bytes);
        }
        self.reap()?;
        Ok(out)
    }
    /// Read outputs produced on the compute stream through one ordered DMA fence.
    /// Transfer-stream producers require an explicit dependency before this call.
    pub(crate) fn download_compute_many(
        &self,
        inputs: &[(&Buffer, usize, usize)],
    ) -> Result<Vec<Vec<u8>>> {
        self.wait_readback(self.enqueue_readback(inputs)?)
    }
    pub(crate) fn enqueue_readback(&self, inputs: &[(&Buffer, usize, usize)]) -> Result<Readback> {
        let mut total = 0usize;
        let mut spans = Vec::with_capacity(inputs.len());
        for &(buffer, offset, bytes) in inputs {
            self.require(buffer)?;
            let source = buffer.range(offset, bytes)?;
            if bytes == 0 {
                return Err("Compute readback requires nonempty spans".into());
            }
            let start = total;
            total = total
                .checked_add(bytes)
                .ok_or("Compute readback overflow")?;
            spans.push((source, start, bytes));
        }
        if total == 0 || total > self.context.limits.pinned_bytes {
            return Err("Compute readback exceeds pinned staging budget".into());
        }
        let host = self.input_pinned(total)?;
        let ticket = self.submit(
            self.context.compute,
            Retained {
                _buffers: inputs.iter().map(|(b, _, _)| (*b).clone()).collect(),
                _host: Some(Rc::clone(&host)),
                _extra: None,
            },
            |stream| {
                for &(source, start, bytes) in &spans {
                    check(
                        // SAFETY: Validated source spans and disjoint pinned destinations
                        // remain retained until the ordered compute completion; D2H=2.
                        unsafe {
                            (self.context.api.memcpy)(
                                host.pointer.cast::<u8>().add(start).cast(),
                                bytes,
                                source,
                                bytes,
                                2,
                                stream,
                            )
                        },
                        "ACL compute readback",
                    )?;
                }
                Ok(())
            },
        )?;
        Ok(Readback {
            ticket,
            host,
            spans: spans
                .into_iter()
                .map(|(_, start, bytes)| (start, bytes))
                .collect(),
        })
    }
    pub(crate) fn wait_readback(&self, readback: Readback) -> Result<Vec<Vec<u8>>> {
        let Readback {
            ticket,
            host,
            spans,
        } = readback;
        ticket.wait()?;
        // The hard readback fence covers every preceding compute submission.
        // Mark all covered generations before releasing nested ticket owners;
        // unrelated transfer-stream work retains its own completion lifetime.
        let pending = self.pending.borrow();
        if let Some(end) = pending
            .iter()
            .position(|c| Rc::ptr_eq(c, &ticket.completion))
        {
            for completion in pending.iter().take(end + 1) {
                if completion.stream == self.context.compute {
                    completion.complete.set(true);
                }
            }
        }
        drop(pending);
        let mut outputs = Vec::with_capacity(spans.len());
        for &(start, bytes) in &spans {
            let mut data = vec![0; bytes];
            // SAFETY: The DMA fence completed before reading its pinned destination.
            unsafe {
                ptr::copy_nonoverlapping(
                    host.pointer.cast::<u8>().add(start),
                    data.as_mut_ptr(),
                    bytes,
                );
            }
            outputs.push(data);
        }
        self.reap()?;
        Ok(outputs)
    }
    pub(crate) fn download_compute(
        &self,
        buffer: &Buffer,
        offset: usize,
        bytes: usize,
    ) -> Result<Vec<u8>> {
        Ok(self
            .download_compute_many(&[(buffer, offset, bytes)])?
            .remove(0))
    }
    pub fn fill(&self, buffer: &Buffer, value: u8) -> Result<Ticket> {
        self.fill_many(std::slice::from_ref(buffer), value)
    }
    /// Enqueue a set of fills in stream order with one retained completion.
    pub fn fill_many(&self, buffers: &[Buffer], value: u8) -> Result<Ticket> {
        for buffer in buffers {
            self.require(buffer)?;
        }
        self.make_kv_writable(
            &buffers
                .iter()
                .map(|buffer| {
                    (
                        buffer.clone(),
                        MemoryRange {
                            offset: 0,
                            bytes: buffer.bytes(),
                        },
                    )
                })
                .collect::<Vec<_>>(),
        )?;
        self.submit(
            self.context.compute,
            Retained {
                _buffers: buffers.to_vec(),
                _host: None,
                _extra: None,
            },
            |stream| {
                // Large ACL memset submissions have a higher per-byte cost.
                // Keep the same stream order and one completion for all chunks.
                const CHUNK: usize = 4 << 20;
                for buffer in buffers {
                    for offset in (0..buffer.bytes()).step_by(CHUNK) {
                        let bytes = CHUNK.min(buffer.bytes() - offset);
                        let pointer = buffer.range(offset, bytes)?;
                        check(
                            // SAFETY: Each checked slice belongs to a retained
                            // destination; the final event follows every fill.
                            unsafe {
                                (self.context.api.memset)(
                                    pointer,
                                    bytes,
                                    value.into(),
                                    bytes,
                                    stream,
                                )
                            },
                            "ACL fill",
                        )?;
                    }
                }
                Ok(())
            },
        )
    }
    /// Copy on the compute stream; cross-stream producers require a dependency.
    pub fn copy(
        &self,
        source: &Buffer,
        source_offset: usize,
        destination: &Buffer,
        destination_offset: usize,
        bytes: usize,
    ) -> Result<Ticket> {
        self.copy_many(&[(
            source.clone(),
            source_offset,
            destination.clone(),
            destination_offset,
            bytes,
        )])
    }
    /// Validate every span, enforce non-overlap, and mark KV pages writable.
    #[allow(clippy::type_complexity)]
    pub(crate) fn prepare_copy_many(
        &self,
        copies: &[(Buffer, usize, Buffer, usize, usize)],
    ) -> Result<(Vec<(Handle, Handle, usize)>, Vec<Buffer>)> {
        if copies.is_empty() {
            return Err("ACL device copy batch is empty".into());
        }
        let mut spans = Vec::with_capacity(copies.len());
        let mut buffers = Vec::with_capacity(copies.len() * 2);
        for (source, source_offset, destination, destination_offset, bytes) in copies {
            self.require(source)?;
            self.require(destination)?;
            let src = source.range(*source_offset, *bytes)?;
            let dst = destination.range(*destination_offset, *bytes)?;
            if *bytes == 0
                || (Rc::ptr_eq(&source.allocation, &destination.allocation)
                    && source.offset + source_offset
                        < destination.offset + destination_offset + bytes
                    && destination.offset + destination_offset
                        < source.offset + source_offset + bytes)
            {
                return Err("ACL device copy requires nonempty, nonoverlapping extents".into());
            }
            spans.push((src, dst, *bytes));
            buffers.extend([source.clone(), destination.clone()]);
        }
        let writes = copies
            .iter()
            .map(|(_, _, b, offset, bytes)| {
                (
                    b.clone(),
                    MemoryRange {
                        offset: *offset,
                        bytes: *bytes,
                    },
                )
            })
            .collect::<Vec<_>>();
        self.make_kv_writable(&writes)?;
        Ok((spans, buffers))
    }
    /// Validate every span before submission and retain the whole ordered copy
    /// batch through one completion. Cross-stream producers need a dependency.
    pub(crate) fn copy_many(
        &self,
        copies: &[(Buffer, usize, Buffer, usize, usize)],
    ) -> Result<Ticket> {
        let (spans, buffers) = self.prepare_copy_many(copies)?;
        self.submit(
            self.context.compute,
            Retained {
                _buffers: buffers,
                _host: None,
                _extra: None,
            },
            |stream| {
                for &(src, dst, bytes) in &spans {
                    check(
                        // SAFETY: All checked spans are retained through the batch fence; D2D=3.
                        unsafe { (self.context.api.memcpy)(dst, bytes, src, bytes, 3, stream) },
                        "ACL device copy",
                    )?;
                }
                Ok(())
            },
        )
    }
    /// Submit a backend-owned operation. The caller proves all pointers passed
    /// to enqueue are covered by buffers and extra, which are retained to a fence.
    pub(crate) unsafe fn submit_compute(
        &self,
        buffers: Vec<Buffer>,
        extra: Box<dyn Any>,
        enqueue: impl FnOnce(Handle) -> Result<()>,
    ) -> Result<Ticket> {
        for buffer in &buffers {
            self.require(buffer)?;
        }
        self.submit(
            self.context.compute,
            Retained {
                _buffers: buffers,
                _host: None,
                _extra: Some(extra),
            },
            enqueue,
        )
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        // A failed completion quarantines its resources through Completion::drop.
        let _ = self.synchronize();
    }
}
