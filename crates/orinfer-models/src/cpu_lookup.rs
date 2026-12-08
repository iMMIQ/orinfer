//! Shared CPU row-lookup primitives: E8P grid expansion, panic-safe persistent worker pool,
//! file digest helpers, and history/byte packing utilities.
use crate::artifact::Result;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::Read,
    ops::Range,
    path::Path,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicUsize, Ordering},
    },
    thread::JoinHandle,
};

const SIGN_BITS: [u32; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

pub(crate) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn wait_unpoisoned<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(|e| e.into_inner())
}

/// Expand a 256x8 E8P basis table into the full 65,536-entry signed 8D lattice table.
pub(crate) fn build_e8p_grid(basis: &[i8]) -> Result<Vec<[i8; 8]>> {
    if basis.len() != 256 * 8 {
        return Err("Invalid E8P basis table length".into());
    }
    Ok((0u32..65536)
        .map(|code| {
            let low = (code & 255) as u8;
            let parity = (low.count_ones() & 1) as u8;
            let adjusted = low ^ parity;
            let shift = 1i16 - 2 * i16::from(parity);
            let base = ((code >> 8) as usize) * 8;
            std::array::from_fn(|d| {
                let neg = i16::from((adjusted >> SIGN_BITS[d]) & 1);
                (i16::from(basis[base + d]) * (1 - 2 * neg) + shift) as i8
            })
        })
        .collect())
}

pub(crate) fn sha256_reader(file: &mut File) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    sha256_reader(&mut file).map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) fn history_tail(history: &[u32]) -> &[u32] {
    &history[history.len().saturating_sub(2)..]
}

#[inline]
pub(crate) fn extend_u16_le(dst: &mut Vec<u8>, src: &[u16]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u16` has no padding bytes and target byte order is little-endian.
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src))
        };
        dst.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &value in src {
            dst.extend_from_slice(&value.to_le_bytes());
        }
    }
}

type RangeWork<'a> = dyn Fn(Range<usize>) -> Result<()> + Sync + 'a;

/// Erased work-closure pointer valid strictly while `WorkerPool::run_ranges` waits on all workers.
#[derive(Clone, Copy)]
struct WorkPtr(*const RangeWork<'static>);

// SAFETY: The target closure is `Sync` and remains live on the caller stack until
// `WaitGuard::drop` confirms every worker thread has finished this job.
unsafe impl Send for WorkPtr {}
// SAFETY: Shared references to `WorkPtr` only expose the `Sync` closure pointer while
// `WorkerPool::run_ranges` holds all workers inside the synchronized scope.
unsafe impl Sync for WorkPtr {}

struct ActiveJob {
    work: WorkPtr,
    total: usize,
    chunk: usize,
    next: AtomicUsize,
    done_mu: Mutex<JobCollector>,
    done_cv: Condvar,
}

struct JobCollector {
    error: Option<String>,
    workers_done: usize,
}

#[derive(Default)]
struct PoolState {
    job_id: u64,
    job: Option<Arc<ActiveJob>>,
    shutdown: bool,
}

/// Persistent chunk-stealing thread pool with panic recovery for CPU row decoding.
pub(crate) struct WorkerPool {
    name_prefix: &'static str,
    reserve_cores: usize,
    max_workers: usize,
    run_lock: Mutex<()>,
    state: Arc<(Mutex<PoolState>, Condvar)>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkerPool {
    pub(crate) fn new(name_prefix: &'static str, reserve_cores: usize, max_workers: usize) -> Self {
        Self {
            name_prefix,
            reserve_cores,
            max_workers,
            run_lock: Mutex::new(()),
            state: Arc::new((Mutex::new(PoolState::default()), Condvar::new())),
            handles: Mutex::new(Vec::new()),
        }
    }

    fn drain_job(job: &ActiveJob) -> Option<String> {
        let total = job.total;
        let chunk = job.chunk.max(1);
        loop {
            let start = job.next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            // SAFETY: `WorkerPool::run_ranges` keeps the `Sync` closure alive until every
            // worker finishes this job and increments `workers_done`.
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                (&*job.work.0)(start..end)
            }));
            match outcome {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    job.next.store(total, Ordering::Relaxed);
                    return Some(err);
                }
                Err(_) => {
                    job.next.store(total, Ordering::Relaxed);
                    return Some("Row decode worker panicked".into());
                }
            }
        }
        None
    }

    pub(crate) fn ensure_workers(&self) -> usize {
        let mut handles = lock_unpoisoned(&self.handles);
        if handles.is_empty() {
            let count = std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .saturating_sub(self.reserve_cores)
                .clamp(1, self.max_workers);
            for index in 0..count {
                let state = Arc::clone(&self.state);
                if let Ok(handle) = std::thread::Builder::new()
                    .name(format!("{}-{index}", self.name_prefix))
                    .spawn(move || {
                        let mut seen = 0u64;
                        loop {
                            let job = {
                                let (lock, cv) = &*state;
                                let mut guard = lock_unpoisoned(lock);
                                while !guard.shutdown && guard.job_id == seen {
                                    guard = wait_unpoisoned(cv, guard);
                                }
                                if guard.shutdown {
                                    return;
                                }
                                seen = guard.job_id;
                                guard.job.clone()
                            };
                            let Some(job) = job else {
                                continue;
                            };
                            let err = Self::drain_job(&job);
                            let mut collector = lock_unpoisoned(&job.done_mu);
                            if collector.error.is_none()
                                && let Some(err) = err
                            {
                                collector.error = Some(err);
                            }
                            collector.workers_done += 1;
                            job.done_cv.notify_one();
                        }
                    })
                {
                    handles.push(handle);
                }
            }
        }
        handles.len()
    }

    pub(crate) fn run_ranges<F>(
        &self,
        total: usize,
        chunk_for: impl FnOnce(usize) -> usize,
        work: F,
    ) -> Result<()>
    where
        F: Fn(Range<usize>) -> Result<()> + Sync,
    {
        let _run = lock_unpoisoned(&self.run_lock);
        let workers = self.ensure_workers();
        if workers == 0 {
            return work(0..total);
        }
        let work_ref: &RangeWork<'_> = &work;
        // SAFETY: `WaitGuard` guarantees all workers complete before `work` drops.
        let static_ptr: *const RangeWork<'static> = unsafe {
            std::mem::transmute::<*const RangeWork<'_>, *const RangeWork<'static>>(work_ref)
        };
        let job = Arc::new(ActiveJob {
            work: WorkPtr(static_ptr),
            total,
            chunk: chunk_for(workers).max(1),
            next: AtomicUsize::new(0),
            done_mu: Mutex::new(JobCollector {
                error: None,
                workers_done: 0,
            }),
            done_cv: Condvar::new(),
        });
        struct WaitGuard<'a> {
            state: &'a (Mutex<PoolState>, Condvar),
            job: &'a Arc<ActiveJob>,
            workers: usize,
        }
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let mut collector = lock_unpoisoned(&self.job.done_mu);
                while collector.workers_done < self.workers {
                    collector = wait_unpoisoned(&self.job.done_cv, collector);
                }
                drop(collector);
                lock_unpoisoned(&self.state.0).job = None;
            }
        }
        {
            let (lock, cv) = &*self.state;
            let mut guard = lock_unpoisoned(lock);
            guard.job = Some(Arc::clone(&job));
            guard.job_id = guard.job_id.wrapping_add(1);
            cv.notify_all();
        }
        let guard = WaitGuard {
            state: &self.state,
            job: &job,
            workers,
        };
        let caller_err = Self::drain_job(&job);
        drop(guard);
        let mut collector = lock_unpoisoned(&job.done_mu);
        if let Some(err) = caller_err.or_else(|| collector.error.take()) {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        let _run = lock_unpoisoned(&self.run_lock);
        {
            let (lock, cv) = &*self.state;
            let mut guard = lock_unpoisoned(lock);
            guard.shutdown = true;
            guard.job = None;
            cv.notify_all();
        }
        for handle in lock_unpoisoned(&self.handles).drain(..) {
            let _ = handle.join();
        }
    }
}
