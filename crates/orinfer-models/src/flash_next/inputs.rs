//! Bounded CPU E8P embedding/PLE lookup. History comes from the request owner;
//! immutable decoded rows are shared, never mutable n-gram state.
use crate::artifact::Result;
use half::f16;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::HashMap,
    fs::File,
    io::Read,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread::JoinHandle,
};

/// Execution purpose selects the arena, independently of the logical row count.
/// Shared batch packets and exact MTP verification retain their own input views.
pub(super) fn layout<'a>(
    prefill: &[crate::model::PrefillPlan],
    verification: &[orinfer_model_sdk::mtp::VerificationPlan],
    program: &'a str,
    tokens: usize,
) -> Result<(&'a str, usize)> {
    if let Some(plan) = verification.iter().find(|p| p.program == program) {
        if !plan.accepts(tokens) {
            return Err("Verification input extent does not match its program".into());
        }
        return Ok(("target", plan.tokens));
    }
    if program == "batch_target" {
        return Ok(("target", tokens));
    }
    if let Some(plan) = prefill
        .iter()
        .find(|p| p.prefill_program == program || p.stages.iter().any(|stage| stage == program))
    {
        if !plan.accepts(tokens) {
            return Err("Prefill input extent does not match its program".into());
        }
        return Ok(("target", plan.chunk_tokens));
    }
    Ok((program, tokens))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Book {
    table: Vec<i8>,
    signs: Vec<i8>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    file: String,
    sha256: String,
    offset: u64,
    first: usize,
    rows: usize,
    #[serde(default)]
    book: Option<usize>,
    #[serde(default)]
    scale_offset: Option<u64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Assets {
    version: u32,
    vocab: usize,
    eos: u32,
    multipliers: Vec<u64>,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    books: Vec<Book>,
    embedding: Vec<Part>,
    ple: Vec<Part>,
}
struct Table {
    values: Vec<[i8; 8]>,
    signs: Vec<i8>,
}
struct Source {
    file: File,
    offset: u64,
    first: usize,
    rows: usize,
    book: Option<usize>,
    scale_offset: Option<u64>,
    width: usize,
}
type Row = Arc<Vec<u16>>;
const NONE_IDX: usize = usize::MAX;
struct CacheNode {
    key: (usize, usize),
    value: Option<Row>,
    size: usize,
    prev: usize,
    next: usize,
}
struct Cache {
    bytes: usize,
    values: HashMap<(usize, usize), usize>,
    nodes: Vec<CacheNode>,
    free: Vec<usize>,
    head: usize, // least recently used
    tail: usize, // most recently used
}
impl Default for Cache {
    fn default() -> Self {
        Self {
            bytes: 0,
            values: HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: NONE_IDX,
            tail: NONE_IDX,
        }
    }
}
impl Cache {
    #[inline]
    fn move_to_tail(&mut self, idx: usize) {
        if self.tail == idx {
            return;
        }
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if prev != NONE_IDX {
            self.nodes[prev].next = next;
        } else {
            self.head = next;
        }
        if next != NONE_IDX {
            self.nodes[next].prev = prev;
        }
        self.nodes[idx].prev = self.tail;
        self.nodes[idx].next = NONE_IDX;
        if self.tail != NONE_IDX {
            self.nodes[self.tail].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }
    #[inline]
    fn get(&mut self, key: (usize, usize)) -> Option<Row> {
        let &idx = self.values.get(&key)?;
        self.move_to_tail(idx);
        self.nodes[idx].value.as_ref().map(Arc::clone)
    }
    fn put(&mut self, key: (usize, usize), value: Row, budget: usize) {
        let size = value.len() * 2 + 512;
        if size > budget || self.get(key).is_some() {
            return;
        }
        while self.bytes + size > budget {
            let victim = self.head;
            debug_assert!(victim != NONE_IDX, "nonempty bounded row cache");
            let next = self.nodes[victim].next;
            self.head = next;
            if next != NONE_IDX {
                self.nodes[next].prev = NONE_IDX;
            } else {
                self.tail = NONE_IDX;
            }
            let old_key = self.nodes[victim].key;
            self.bytes -= self.nodes[victim].size;
            self.nodes[victim].value = None;
            self.nodes[victim].prev = NONE_IDX;
            self.nodes[victim].next = NONE_IDX;
            self.values.remove(&old_key);
            self.free.push(victim);
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = CacheNode {
                key,
                value: Some(value),
                size,
                prev: self.tail,
                next: NONE_IDX,
            };
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(CacheNode {
                key,
                value: Some(value),
                size,
                prev: self.tail,
                next: NONE_IDX,
            });
            slot
        };
        if self.tail != NONE_IDX {
            self.nodes[self.tail].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
        self.bytes += size;
        self.values.insert(key, idx);
    }
}
type Uploads = Vec<(String, Vec<u8>)>;
type DecodeTask = (bool, usize, usize);

/// Dispatch across the persistent worker pool when enough cold rows need
/// decoding to amortize waking the worker threads over sequential NEON decode.
const PARALLEL_DECODE_THRESHOLD: usize = 2;

struct LookupData {
    assets: Assets,
    tables: Vec<Table>,
    embedding: Vec<Source>,
    ple: Vec<Source>,
}

struct ActiveJob {
    keys: Vec<DecodeTask>,
    chunk: usize,
    next: AtomicUsize,
    done_mu: Mutex<JobCollector>,
    done_cv: Condvar,
}

struct JobCollector {
    decoded: Vec<Option<Vec<u16>>>,
    error: Option<String>,
    workers_done: usize,
}

#[derive(Default)]
struct PoolState {
    job_id: u64,
    job: Option<Arc<ActiveJob>>,
    shutdown: bool,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn wait_unpoisoned<'a, T>(
    cv: &Condvar,
    guard: std::sync::MutexGuard<'a, T>,
) -> std::sync::MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(|e| e.into_inner())
}

/// Persistent worker pool for decoding large cold prefill batches without
/// spawning fresh OS threads on every packet.
struct RowPool {
    data: Arc<LookupData>,
    run_lock: Mutex<()>,
    state: Arc<(Mutex<PoolState>, Condvar)>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl RowPool {
    fn new(data: Arc<LookupData>) -> Self {
        Self {
            data,
            run_lock: Mutex::new(()),
            state: Arc::new((Mutex::new(PoolState::default()), Condvar::new())),
            handles: Mutex::new(Vec::new()),
        }
    }

    fn decode_sequential(&self, keys: &[DecodeTask]) -> Result<Vec<Vec<u16>>> {
        let mut decoded = Vec::with_capacity(keys.len());
        for &(is_ple, shard, row) in keys {
            decoded.push(if is_ple {
                decode_row(&self.data.ple, &self.data.tables, shard, row)?
            } else {
                decode_row(&self.data.embedding, &self.data.tables, shard, row)?
            });
        }
        Ok(decoded)
    }

    fn ensure_workers(&self) -> usize {
        let mut handles = lock_unpoisoned(&self.handles);
        if handles.is_empty() {
            let count = std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .saturating_sub(1)
                .min(11);
            for index in 0..count {
                let data = Arc::clone(&self.data);
                let state = Arc::clone(&self.state);
                if let Ok(handle) = std::thread::Builder::new()
                    .name(format!("flash-row-{index}"))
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
                            let outcome =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    Self::drain_job(&data, &job)
                                }));
                            let mut collector = lock_unpoisoned(&job.done_mu);
                            match outcome {
                                Ok((local, error)) => {
                                    if collector.error.is_none() {
                                        if let Some(err) = error {
                                            collector.error = Some(err);
                                        } else {
                                            for (idx, row) in local {
                                                collector.decoded[idx] = Some(row);
                                            }
                                        }
                                    }
                                }
                                Err(_) => {
                                    job.next.store(job.keys.len(), Ordering::Relaxed);
                                    if collector.error.is_none() {
                                        collector.error = Some("Row decode worker panicked".into());
                                    }
                                }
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

    fn drain_job(data: &LookupData, job: &ActiveJob) -> (Vec<(usize, Vec<u16>)>, Option<String>) {
        let mut local = Vec::new();
        let total = job.keys.len();
        loop {
            let start = job.next.fetch_add(job.chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + job.chunk).min(total);
            for idx in start..end {
                let (is_ple, shard, row) = job.keys[idx];
                let res = if is_ple {
                    decode_row(&data.ple, &data.tables, shard, row)
                } else {
                    decode_row(&data.embedding, &data.tables, shard, row)
                };
                match res {
                    Ok(values) => local.push((idx, values)),
                    Err(err) => {
                        job.next.store(total, Ordering::Relaxed);
                        return (local, Some(err));
                    }
                }
            }
        }
        (local, None)
    }

    fn decode(&self, keys: Vec<DecodeTask>) -> Result<Vec<Vec<u16>>> {
        let total = keys.len();
        if total < PARALLEL_DECODE_THRESHOLD {
            return self.decode_sequential(&keys);
        }
        let _run = lock_unpoisoned(&self.run_lock);
        let workers = self.ensure_workers();
        if workers == 0 {
            return self.decode_sequential(&keys);
        }
        let chunk = (total / ((workers + 1) * 4)).clamp(1, 16);
        let job = Arc::new(ActiveJob {
            keys,
            chunk,
            next: AtomicUsize::new(0),
            done_mu: Mutex::new(JobCollector {
                decoded: vec![None; total],
                error: None,
                workers_done: 0,
            }),
            done_cv: Condvar::new(),
        });
        struct ClearJob<'a>(&'a Mutex<PoolState>);
        impl Drop for ClearJob<'_> {
            fn drop(&mut self) {
                lock_unpoisoned(self.0).job = None;
            }
        }
        {
            let (lock, cv) = &*self.state;
            let mut guard = lock_unpoisoned(lock);
            guard.job = Some(Arc::clone(&job));
            guard.job_id += 1;
            cv.notify_all();
        }
        let _clear = ClearJob(&self.state.0);
        let caller_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::drain_job(&self.data, &job)
        }));
        let (local, local_err) = match caller_outcome {
            Ok(res) => res,
            Err(_) => {
                job.next.store(total, Ordering::Relaxed);
                (Vec::new(), Some("Row decode worker panicked".into()))
            }
        };
        let mut collector = lock_unpoisoned(&job.done_mu);
        while collector.workers_done < workers {
            collector = wait_unpoisoned(&job.done_cv, collector);
        }
        if let Some(err) = local_err.or_else(|| collector.error.take()) {
            return Err(err);
        }
        for (idx, row) in local {
            collector.decoded[idx] = Some(row);
        }
        Ok(collector
            .decoded
            .drain(..)
            .map(|row| row.expect("every missing row was decoded"))
            .collect())
    }
}

impl Drop for RowPool {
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

struct Lookup {
    data: Arc<LookupData>,
    embedding_cache: Mutex<Cache>,
    ple_cache: Mutex<Cache>,
    pool: RowPool,
}
// The GPU worker owns the pending job. Only immutable token spans and CPU
// lookup assets cross into the preparation thread.
pub(super) struct Inputs {
    lookup: Arc<Lookup>,
    pending: RefCell<Option<Pending>>,
}

struct Pending {
    tokens: Vec<u32>,
    history: Vec<u32>,
    capacity: usize,
    task: JoinHandle<Result<Uploads>>,
}

fn history_tail(history: &[u32]) -> &[u32] {
    &history[history.len().saturating_sub(2)..]
}

impl Inputs {
    pub(super) fn open(
        root: &Path,
        identity: &crate::artifact::FileIdentity,
        verify_weights: bool,
    ) -> Result<Self> {
        Ok(Self {
            lookup: Arc::new(Lookup::open(root, identity, verify_weights)?),
            pending: RefCell::default(),
        })
    }

    pub(super) fn prefetch(&self, tokens: &[u32], history: &[u32], capacity: usize) {
        let mut pending = self.pending.borrow_mut();
        if pending.as_ref().is_some_and(|job| !job.task.is_finished()) {
            return;
        }
        if let Some(job) = pending.take() {
            let _ = job.task.join();
        }
        let lookup = Arc::clone(&self.lookup);
        let tokens = tokens.to_vec();
        let history = history_tail(history).to_vec();
        let work_tokens = tokens.clone();
        let work_history = history.clone();
        if let Ok(task) = std::thread::Builder::new()
            .name("flash-inputs".into())
            .spawn(move || lookup.prepare_for("target", &work_tokens, &work_history, capacity))
        {
            *pending = Some(Pending {
                tokens,
                history,
                capacity,
                task,
            });
        }
    }

    pub(super) fn prepare_for(
        &self,
        program: &str,
        tokens: &[u32],
        history: &[u32],
        capacity: usize,
    ) -> Result<Uploads> {
        if program == "target"
            && history
                .iter()
                .all(|&token| (token as usize) < self.lookup.data.assets.vocab)
        {
            let mut pending = self.pending.borrow_mut();
            if pending.as_ref().is_some_and(|job| {
                job.capacity == capacity
                    && job.tokens == tokens
                    && job.history == history_tail(history)
            }) {
                return pending
                    .take()
                    .unwrap()
                    .task
                    .join()
                    .map_err(|_| "Flash input preparation panicked")?;
            }
        }
        self.lookup.prepare_for(program, tokens, history, capacity)
    }
    pub(super) fn prepare_batch_target(
        &self,
        items: &[(&[u32], &[u32], usize)],
    ) -> Result<Vec<Uploads>> {
        self.lookup.prepare_batch_target(items)
    }
    #[cfg(test)]
    pub(super) fn prepare(
        &self,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<Vec<(String, Vec<u8>)>> {
        self.prepare_for("target", tokens, history, tokens.len())
    }
}

impl Drop for Inputs {
    fn drop(&mut self) {
        // The native library must keep the thread's code mapped until it exits.
        if let Some(job) = self.pending.get_mut().take() {
            let _ = job.task.join();
        }
    }
}

fn path(root: &Path, name: &str) -> Result<PathBuf> {
    let relative = Path::new(name);
    if relative.is_absolute()
        || relative
            .components()
            .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        return Err("Unsafe model input asset path".into());
    }
    let file = root
        .join(relative)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !file.starts_with(root) {
        return Err("Model input asset leaves model directory".into());
    }
    Ok(file)
}
fn digest(file: &mut File) -> Result<String> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hex::encode(hash.finalize()))
}

fn validate_rows(file: &mut File, part: &Part, width: usize, verify_weights: bool) -> Result<()> {
    if !crate::artifact::is_sha256_hex(&part.sha256.to_ascii_lowercase()) {
        return Err("Invalid CPU row shard hash".into());
    }
    // SAFETY: Prepared assets remain immutable while open. Only the container
    // header is accessed here; the mapping is dropped before row lookup begins
    // so multi-GiB PLE shards never trigger mmap readahead or page-table thrash.
    let mapping = unsafe { MmapOptions::new().map(&*file) }.map_err(|e| e.to_string())?;
    let (header, metadata) = SafeTensors::read_metadata(&mapping).map_err(|e| e.to_string())?;
    let start = 8 + header;
    let tensors = metadata.tensors();
    let contains = |offset: u64, dtype: Dtype, shape: &[usize]| {
        tensors.values().any(|info| {
            (start + info.data_offsets.0) as u64 == offset
                && info.dtype == dtype
                && info.shape == shape
        })
    };
    let rows_match = if part.book.is_some() {
        contains(part.offset, Dtype::U8, &[part.rows, 2 + width / 4])
    } else {
        contains(part.offset, Dtype::I8, &[part.rows, width])
            && part
                .scale_offset
                .is_some_and(|offset| contains(offset, Dtype::F16, &[part.rows]))
    };
    if !rows_match {
        return Err("CPU row safetensors dtype, shape or offset mismatch".into());
    }
    drop(mapping);
    if verify_weights && digest(file)? != part.sha256 {
        return Err("CPU row shard hash mismatch".into());
    }
    Ok(())
}
impl Lookup {
    pub(super) fn open(
        root: &Path,
        identity: &crate::artifact::FileIdentity,
        verify_weights: bool,
    ) -> Result<Self> {
        if identity.tensor.is_some() {
            return Err("CPU input metadata must be a standalone file".into());
        }
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        let raw = std::fs::read(path(&root, &identity.file)?).map_err(|e| e.to_string())?;
        if verify_weights && hex::encode(Sha256::digest(&raw)) != identity.sha256 {
            return Err("CPU input metadata hash mismatch".into());
        }
        let assets: Assets = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if assets.version != 1
            || assets.vocab != 248320
            || assets.eos as usize >= assets.vocab
            || assets.multipliers.len() != 3
            || assets.sizes.len() != 16
            || assets.offsets.len() != 16
            || assets.multipliers.iter().any(|&m| {
                m.checked_mul((assets.vocab - 1) as u64)
                    .is_none_or(|x| x > i64::MAX as u64)
            })
        {
            return Err("Unsupported CPU embedding/PLE metadata".into());
        }
        let mut tables = vec![];
        for book in &assets.books {
            let width = book.signs.len();
            if book.table.len() != 2048
                || !matches!(width, 160 | 2560)
                || book.signs.iter().any(|s| !matches!(s, -1 | 1))
                || book
                    .table
                    .iter()
                    .any(|&t| t % 2 != 0 || t.unsigned_abs() > 126)
            {
                return Err("Invalid E8P book or rotation".into());
            }
            let bit = [0, 4, 1, 5, 2, 6, 3, 7];
            let values = (0..65536u32)
                .map(|code| {
                    let parity = (code & 255).count_ones() & 1;
                    let signs = (code & 255) ^ parity;
                    std::array::from_fn(|j| {
                        let base = book.table[((code >> 8) * 8) as usize + j] as i16;
                        (base * if (signs >> bit[j]) & 1 == 0 { 1 } else { -1 }
                            + if parity == 0 { 1 } else { -1 }) as i8
                    })
                })
                .collect();
            tables.push(Table {
                values,
                signs: book.signs.clone(),
            });
        }
        let load = |parts: &[Part], width: usize| -> Result<Vec<Source>> {
            let mut out = vec![];
            let mut first = 0usize;
            for part in parts {
                if part.first != first
                    || part.rows == 0
                    || match (part.book, part.scale_offset) {
                        (Some(book), None) => {
                            tables.get(book).is_none_or(|b| b.signs.len() != width)
                        }
                        (None, Some(_)) => width != 2560,
                        _ => true,
                    }
                {
                    return Err("Invalid or discontinuous CPU row slices".into());
                }
                let mut file = File::open(path(&root, &part.file)?).map_err(|e| e.to_string())?;
                validate_rows(&mut file, part, width, verify_weights)?;
                let len = file.metadata().map_err(|e| e.to_string())?.len();
                let bytes = (part.rows as u64)
                    .checked_mul(if part.book.is_some() {
                        (2 + width / 4) as u64
                    } else {
                        width as u64
                    })
                    .and_then(|n| n.checked_add(part.offset))
                    .ok_or("CPU row extent overflow")?;
                if bytes > len {
                    return Err("CPU rows exceed file".into());
                }
                if part.scale_offset.is_some_and(|offset| {
                    offset
                        .checked_add(part.rows as u64 * 2)
                        .is_none_or(|end| end > len)
                }) {
                    return Err("CPU row scales exceed file".into());
                }
                out.push(Source {
                    file,
                    offset: part.offset,
                    first,
                    rows: part.rows,
                    book: part.book,
                    scale_offset: part.scale_offset,
                    width,
                });
                first = first
                    .checked_add(part.rows)
                    .ok_or("CPU row count overflow")?;
            }
            if out.is_empty() {
                return Err("Missing CPU row shards".into());
            }
            Ok(out)
        };
        let embedding = load(&assets.embedding, 2560)?;
        let ple = load(&assets.ple, 160)?;
        if embedding.last().map(|p| p.first + p.rows) != Some(assets.vocab) {
            return Err("Embedding vocabulary mismatch".into());
        }
        let total = ple
            .last()
            .map(|p| p.first + p.rows)
            .ok_or("Empty PLE table")? as u64;
        if assets
            .sizes
            .iter()
            .zip(&assets.offsets)
            .any(|(&s, &o)| s == 0 || o.checked_add(s).is_none_or(|end| end > total))
        {
            return Err("PLE head outside CPU row table".into());
        }
        let data = Arc::new(LookupData {
            assets,
            tables,
            embedding,
            ple,
        });
        Ok(Self {
            pool: RowPool::new(Arc::clone(&data)),
            data,
            embedding_cache: Default::default(),
            ple_cache: Default::default(),
        })
    }
    /// Resolve every row needed by one packet with batched cache locking and
    /// pread-backed decoding. Single-row misses run inline; multi-row misses
    /// reuse the persistent worker pool to overlap SSD reads and E8P decoding.
    fn fetch_rows(
        &self,
        embedding_rows: &[usize],
        ple_rows: &[usize],
    ) -> Result<(Vec<Row>, Vec<Row>)> {
        type RowKey = (usize, usize);
        type TableLookup = (Vec<Option<Row>>, Vec<RowKey>, Vec<RowKey>);
        let lookup_table =
            |sources: &[Source], rows: &[usize], cache: &Mutex<Cache>| -> Result<TableLookup> {
                let mut keys = Vec::with_capacity(rows.len());
                for &row in rows {
                    keys.push(shard_of(sources, row)?);
                }
                let mut resolved = Vec::with_capacity(rows.len());
                let mut need = Vec::new();
                {
                    let mut cache = lock_unpoisoned(cache);
                    for &key in &keys {
                        if let Some(hit) = cache.get(key) {
                            resolved.push(Some(hit));
                        } else {
                            resolved.push(None);
                            need.push(key);
                        }
                    }
                }
                need.sort_unstable();
                need.dedup();
                Ok((resolved, keys, need))
            };
        let (mut emb_resolved, emb_keys, emb_need) =
            lookup_table(&self.data.embedding, embedding_rows, &self.embedding_cache)?;
        let (mut ple_resolved, ple_keys, ple_need) = if ple_rows.is_empty() {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            lookup_table(&self.data.ple, ple_rows, &self.ple_cache)?
        };
        let total = emb_need.len() + ple_need.len();
        if total != 0 {
            let tasks: Vec<DecodeTask> = emb_need
                .iter()
                .map(|&(shard, local)| (false, shard, local))
                .chain(ple_need.iter().map(|&(shard, local)| (true, shard, local)))
                .collect();
            let decoded = self.pool.decode(tasks)?;
            let mut iter = decoded.into_iter();
            if !emb_need.is_empty() {
                let mut freshly = HashMap::with_capacity(emb_need.len());
                {
                    let mut cache = lock_unpoisoned(&self.embedding_cache);
                    for &key in &emb_need {
                        let row = Arc::new(iter.next().expect("decoded embedding row"));
                        cache.put(key, Arc::clone(&row), EMBEDDING_CACHE_BUDGET);
                        freshly.insert(key, row);
                    }
                }
                for (slot, &key) in emb_resolved.iter_mut().zip(&emb_keys) {
                    if slot.is_none() {
                        *slot = Some(Arc::clone(&freshly[&key]));
                    }
                }
            }
            if !ple_need.is_empty() {
                let mut freshly = HashMap::with_capacity(ple_need.len());
                {
                    let mut cache = lock_unpoisoned(&self.ple_cache);
                    for &key in &ple_need {
                        let row = Arc::new(iter.next().expect("decoded PLE row"));
                        cache.put(key, Arc::clone(&row), PLE_CACHE_BUDGET);
                        freshly.insert(key, row);
                    }
                }
                for (slot, &key) in ple_resolved.iter_mut().zip(&ple_keys) {
                    if slot.is_none() {
                        *slot = Some(Arc::clone(&freshly[&key]));
                    }
                }
            }
        }
        Ok((
            emb_resolved
                .into_iter()
                .map(|row| row.expect("embedding row resolved"))
                .collect(),
            ple_resolved
                .into_iter()
                .map(|row| row.expect("PLE row resolved"))
                .collect(),
        ))
    }
    pub(super) fn prepare_for(
        &self,
        program: &str,
        tokens: &[u32],
        history: &[u32],
        capacity: usize,
    ) -> Result<Vec<(String, Vec<u8>)>> {
        let draft = program.starts_with("mtp_warm") || program == "mtp_draft";
        if !draft && program != "target" {
            return Err("Unknown Flash input program".into());
        }
        let assets = &self.data.assets;
        if tokens.is_empty()
            || tokens.len() > capacity
            || !(1..=4096).contains(&capacity)
            || (draft && program != "mtp_warm" && capacity != tokens.len())
            || tokens
                .iter()
                .chain(history)
                .any(|&t| t as usize >= assets.vocab)
        {
            return Err("Unsupported Flash input shape/token".into());
        }
        let mut previous: Vec<u32> = history
            .iter()
            .rev()
            .take_while(|&&t| t != assets.eos)
            .take(2)
            .copied()
            .collect();
        previous.reverse();
        let mut embedding_rows: Vec<usize> = Vec::with_capacity(tokens.len());
        let mut ple_rows: Vec<usize> =
            Vec::with_capacity(if draft { 0 } else { tokens.len() * 16 });
        for &token in tokens {
            embedding_rows.push(token as usize);
            if draft {
                continue;
            }
            let mut mixed = token as u64 * assets.multipliers[0];
            for shift in 1..=2 {
                let prior = previous
                    .len()
                    .checked_sub(shift)
                    .map(|i| previous[i])
                    .unwrap_or(assets.eos);
                mixed ^= prior as u64 * assets.multipliers[shift];
                for head in (shift - 1) * 8..shift * 8 {
                    ple_rows.push((mixed % assets.sizes[head] + assets.offsets[head]) as usize);
                }
            }
            if token == assets.eos {
                previous.clear();
            } else {
                previous.push(token);
                if previous.len() > 2 {
                    previous.remove(0);
                }
            }
        }
        let (emb_values, ple_values) = self.fetch_rows(&embedding_rows, &ple_rows)?;
        let mut embedding = Vec::with_capacity(tokens.len() * 5120);
        for row in &emb_values {
            extend_u16_le(&mut embedding, row);
        }
        let mut ple = Vec::with_capacity(if draft { 0 } else { tokens.len() * 5120 });
        for row in &ple_values {
            extend_u16_le(&mut ple, row);
        }
        if draft {
            let mut prepared = vec![(
                format!(
                    "DraftM{}_Embedding",
                    if program == "mtp_warm" {
                        capacity
                    } else {
                        tokens.len()
                    }
                ),
                embedding,
            )];
            if program == "mtp_warm" {
                prepared.push((
                    "MtpLength".into(),
                    (tokens.len() as u32).to_le_bytes().to_vec(),
                ));
            }
            return Ok(prepared);
        }
        Ok(vec![
            (
                format!("M{}_Embedding", super::plan::arena_width(capacity)),
                embedding,
            ),
            (format!("M{}_Ple", super::plan::arena_width(capacity)), ple),
        ])
    }
    pub(super) fn prepare_batch_target(
        &self,
        items: &[(&[u32], &[u32], usize)],
    ) -> Result<Vec<Uploads>> {
        let assets = &self.data.assets;
        let total_tokens: usize = items.iter().map(|(t, _, _)| t.len()).sum();
        let mut embedding_rows: Vec<usize> = Vec::with_capacity(total_tokens);
        let mut ple_rows: Vec<usize> = Vec::with_capacity(total_tokens * 16);
        for &(tokens, history, capacity) in items {
            if tokens.is_empty()
                || tokens.len() > capacity
                || !(1..=4096).contains(&capacity)
                || tokens
                    .iter()
                    .chain(history)
                    .any(|&t| t as usize >= assets.vocab)
            {
                return Err("Unsupported Flash input shape/token".into());
            }
            let mut previous: Vec<u32> = history
                .iter()
                .rev()
                .take_while(|&&t| t != assets.eos)
                .take(2)
                .copied()
                .collect();
            previous.reverse();
            for &token in tokens {
                embedding_rows.push(token as usize);
                let mut mixed = token as u64 * assets.multipliers[0];
                for shift in 1..=2 {
                    let prior = previous
                        .len()
                        .checked_sub(shift)
                        .map(|i| previous[i])
                        .unwrap_or(assets.eos);
                    mixed ^= prior as u64 * assets.multipliers[shift];
                    for head in (shift - 1) * 8..shift * 8 {
                        ple_rows.push((mixed % assets.sizes[head] + assets.offsets[head]) as usize);
                    }
                }
                if token == assets.eos {
                    previous.clear();
                } else {
                    previous.push(token);
                    if previous.len() > 2 {
                        previous.remove(0);
                    }
                }
            }
        }
        let (emb_values, ple_values) = self.fetch_rows(&embedding_rows, &ple_rows)?;
        let mut out = Vec::with_capacity(items.len());
        let mut emb_cursor = 0usize;
        let mut ple_cursor = 0usize;
        for &(tokens, _, capacity) in items {
            let n = tokens.len();
            let mut embedding = Vec::with_capacity(n * 5120);
            for row in &emb_values[emb_cursor..emb_cursor + n] {
                extend_u16_le(&mut embedding, row);
            }
            let mut ple = Vec::with_capacity(n * 5120);
            for row in &ple_values[ple_cursor..ple_cursor + n * 16] {
                extend_u16_le(&mut ple, row);
            }
            emb_cursor += n;
            ple_cursor += n * 16;
            let width = super::plan::arena_width(capacity);
            out.push(vec![
                (format!("M{width}_Embedding"), embedding),
                (format!("M{width}_Ple"), ple),
            ]);
        }
        Ok(out)
    }
}

#[inline]
fn extend_u16_le(dst: &mut Vec<u8>, src: &[u16]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: u16 has no padding bytes and target byte order is little-endian.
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
/// Decoded-row LRU budgets in bytes. Repetitive prompts stay cached across
/// requests; cold rows are read and decoded in parallel instead.
const EMBEDDING_CACHE_BUDGET: usize = 128 * 1024 * 1024;
const PLE_CACHE_BUDGET: usize = 512 * 1024 * 1024;

fn shard_of(sources: &[Source], row: usize) -> Result<(usize, usize)> {
    let shard = sources
        .partition_point(|s| s.first <= row)
        .checked_sub(1)
        .ok_or("CPU row outside table")?;
    let local = row - sources[shard].first;
    if local >= sources[shard].rows {
        return Err("CPU row outside table".into());
    }
    Ok((shard, local))
}
const fn paley_sign(i: usize, j: usize) -> f32 {
    if j == 0 {
        1.
    } else if i == 0 {
        -1.
    } else {
        let delta = (j + 19 - i) % 19;
        if delta == 0 {
            return 1.;
        }
        let mut k = 1;
        while k < 19 {
            if k * k % 19 == delta {
                return 1.;
            }
            k += 1;
        }
        -1.
    }
}

const PALEY_20: [[f32; 20]; 20] = {
    let mut table = [[0.; 20]; 20];
    let mut i = 0;
    while i < 20 {
        let mut j = 0;
        while j < 20 {
            table[i][j] = paley_sign(i, j);
            j += 1;
        }
        i += 1;
    }
    table
};

fn decode_row(
    sources: &[Source],
    tables: &[Table],
    shard: usize,
    local: usize,
) -> Result<Vec<u16>> {
    let source = &sources[shard];
    let width = source.width;
    let stride = if source.book.is_some() {
        2 + width / 4
    } else {
        width
    };
    let mut stack = [0u8; 2560];
    let packet = &mut stack[..stride];
    source
        .file
        .read_exact_at(packet, source.offset + (local * stride) as u64)
        .map_err(|e| e.to_string())?;
    if let Some(book) = source.book {
        return decode(packet, &tables[book]);
    }
    let mut scale = [0u8; 2];
    source
        .file
        .read_exact_at(
            &mut scale,
            source.scale_offset.ok_or("Missing INT8 row scale")? + local as u64 * 2,
        )
        .map_err(|e| e.to_string())?;
    let scale = f16::from_bits(u16::from_le_bytes(scale)).to_f32();
    if !scale.is_finite() || scale <= 0.0 {
        return Err("Invalid INT8 row scale".into());
    }
    #[cfg(target_arch = "aarch64")]
    {
        Ok(int8_row_to_f16_neon(packet, scale))
    }
    #[cfg(not(target_arch = "aarch64"))]
    Ok(packet
        .iter()
        .map(|&v| f16::from_f32((v as i8) as f32 * scale).to_bits())
        .collect())
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f32x4_to_f16x4(v: std::arch::aarch64::float32x4_t) -> [u16; 4] {
    let mut out = [0u16; 4];
    let bits: u64;
    // SAFETY: Baseline ARMv8.0-A NEON FCVTN converts four f32 lanes to IEEE-754 RN f16
    // using only architectural vector/general registers without touching memory or stack.
    unsafe {
        std::arch::asm!(
            "fcvtn {dst:v}.4h, {src:v}.4s",
            "fmov {bits:x}, {dst:d}",
            src = in(vreg) v,
            dst = lateout(vreg) _,
            bits = out(reg) bits,
            options(pure, nomem, nostack),
        );
    }
    out[0] = bits as u16;
    out[1] = (bits >> 16) as u16;
    out[2] = (bits >> 32) as u16;
    out[3] = (bits >> 48) as u16;
    out
}

#[cfg(target_arch = "aarch64")]
fn int8_row_to_f16_neon(packet: &[u8], scale: f32) -> Vec<u16> {
    use std::arch::aarch64::*;
    let len = packet.len();
    let mut out = vec![0u16; len];
    let mut i = 0usize;
    // SAFETY: Loop guard `i + 16 <= len` ensures 16-byte loads from `packet` are in bounds;
    // NEON intrinsics are baseline on aarch64.
    unsafe {
        let vscale = vdupq_n_f32(scale);
        while i + 16 <= len {
            let b = vld1q_s8(packet.as_ptr().add(i) as *const i8);
            let lo16 = vmovl_s8(vget_low_s8(b));
            let hi16 = vmovl_s8(vget_high_s8(b));
            let f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vscale);
            let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vscale);
            let f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vscale);
            let f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vscale);
            out[i..i + 4].copy_from_slice(&f32x4_to_f16x4(f0));
            out[i + 4..i + 8].copy_from_slice(&f32x4_to_f16x4(f1));
            out[i + 8..i + 12].copy_from_slice(&f32x4_to_f16x4(f2));
            out[i + 12..i + 16].copy_from_slice(&f32x4_to_f16x4(f3));
            i += 16;
        }
    }
    while i < len {
        out[i] = f16::from_f32((packet[i] as i8) as f32 * scale).to_bits();
        i += 1;
    }
    out
}

fn decode(packet: &[u8], table: &Table) -> Result<Vec<u16>> {
    match table.signs.len() {
        160 => decode_fixed::<160, 8>(packet, table),
        2560 => decode_fixed::<2560, 128>(packet, table),
        _ => Err("Invalid E8P row width".into()),
    }
}
fn decode_fixed<const WIDTH: usize, const COLS: usize>(
    packet: &[u8],
    table: &Table,
) -> Result<Vec<u16>> {
    let scale = f16::from_bits(u16::from_le_bytes([packet[0], packet[1]])).to_f32();
    if !scale.is_finite() || scale <= 0. {
        return Err("Invalid E8P row scale".into());
    }
    let paley_norm = (20f32).sqrt().recip();
    let col_norm = (COLS as f32).sqrt().recip();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut scaled = [0f32; WIDTH];
        // SAFETY: `WIDTH` is 160 (`COLS = 8`) or 2560 (`COLS = 128`), `table.signs.len() == WIDTH`,
        // `table.values` entries are 8 bytes, and all NEON loads/stores stay within `scaled`, `acc`,
        // and `table.signs`.
        unsafe {
            let vscale = vdupq_n_f32(scale);
            let vpaley = vdupq_n_f32(paley_norm);
            for (i, code) in packet[2..].as_chunks::<2>().0.iter().enumerate() {
                let values = &table.values[u16::from_le_bytes([code[0], code[1]]) as usize];
                let v8 = vld1_s8(values.as_ptr());
                let v16 = vmovl_s8(v8);
                let f0 = vmulq_f32(
                    vpaley,
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16))), vscale),
                );
                let f1 = vmulq_f32(
                    vpaley,
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16))), vscale),
                );
                let base = i * 8;
                vst1q_f32(scaled.as_mut_ptr().add(base), f0);
                vst1q_f32(scaled.as_mut_ptr().add(base + 4), f1);
            }
            let mut result = vec![0u16; WIDTH];
            let vcol_norm = vdupq_n_f32(col_norm);
            if COLS == 8 {
                let mut rows_lo = [vdupq_n_f32(0.0); 20];
                let mut rows_hi = [vdupq_n_f32(0.0); 20];
                for j in 0..20 {
                    rows_lo[j] = vld1q_f32(scaled.as_ptr().add(j * 8));
                    rows_hi[j] = vld1q_f32(scaled.as_ptr().add(j * 8 + 4));
                }
                for (i, signs_row) in PALEY_20.iter().enumerate() {
                    let mut a0 = vaddq_f32(vdupq_n_f32(0.0), rows_lo[0]);
                    let mut a1 = vaddq_f32(vdupq_n_f32(0.0), rows_hi[0]);
                    for j in 1..20 {
                        if signs_row[j] > 0.0 {
                            a0 = vaddq_f32(a0, rows_lo[j]);
                            a1 = vaddq_f32(a1, rows_hi[j]);
                        } else {
                            a0 = vaddq_f32(a0, vnegq_f32(rows_lo[j]));
                            a1 = vaddq_f32(a1, vnegq_f32(rows_hi[j]));
                        }
                    }
                    // 8-point WHT (half = 1, 2, 4) in exact IEEE-754 order.
                    // half = 1: pairs (0,1), (2,3) in a0 and (4,5), (6,7) in a1
                    let ev0 = vuzp1q_f32(a0, a1); // [0, 2, 4, 6]
                    let od0 = vuzp2q_f32(a0, a1); // [1, 3, 5, 7]
                    let s0 = vaddq_f32(ev0, od0); // [0+1, 2+3, 4+5, 6+7]
                    let d0 = vsubq_f32(ev0, od0); // [0-1, 2-3, 4-5, 6-7]
                    let b0 = vzip1q_f32(s0, d0); // [0+1, 0-1, 2+3, 2-3]
                    let b1 = vzip2q_f32(s0, d0); // [4+5, 4-5, 6+7, 6-7]
                    // half = 2: pairs (0,2),(1,3) in b0 and (4,6),(5,7) in b1
                    let lo_pair = vcombine_f32(vget_low_f32(b0), vget_low_f32(b1)); // [0,1, 4,5]
                    let hi_pair = vcombine_f32(vget_high_f32(b0), vget_high_f32(b1)); // [2,3, 6,7]
                    let s1 = vaddq_f32(lo_pair, hi_pair); // [0+2, 1+3, 4+6, 5+7]
                    let d1 = vsubq_f32(lo_pair, hi_pair); // [0-2, 1-3, 4-6, 5-7]
                    let c0 = vcombine_f32(vget_low_f32(s1), vget_low_f32(d1)); // [0..3]
                    let c1 = vcombine_f32(vget_high_f32(s1), vget_high_f32(d1)); // [4..7]
                    // half = 4: (c0, c1)
                    let out0 = vaddq_f32(c0, c1);
                    let out1 = vsubq_f32(c0, c1);

                    let base = i * 8;
                    let sg = vld1_s8(table.signs.as_ptr().add(base));
                    let sg16 = vmovl_s8(sg);
                    let sg0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sg16)));
                    let sg1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(sg16)));
                    let r0 = vmulq_f32(vmulq_f32(out0, vcol_norm), sg0);
                    let r1 = vmulq_f32(vmulq_f32(out1, vcol_norm), sg1);
                    result[base..base + 4].copy_from_slice(&f32x4_to_f16x4(r0));
                    result[base + 4..base + 8].copy_from_slice(&f32x4_to_f16x4(r1));
                }
                return Ok(result);
            }
            // COLS == 128 path (embedding rows)
            for (i, signs_row) in PALEY_20.iter().enumerate() {
                let mut acc = [0f32; COLS];
                let mut col = 0usize;
                while col < COLS {
                    let mut v = vaddq_f32(vdupq_n_f32(0.0), vld1q_f32(scaled.as_ptr().add(col)));
                    for (j, &sign) in signs_row.iter().enumerate().skip(1) {
                        let s = vld1q_f32(scaled.as_ptr().add(j * COLS + col));
                        if sign > 0.0 {
                            v = vaddq_f32(v, s);
                        } else {
                            v = vaddq_f32(v, vnegq_f32(s));
                        }
                    }
                    vst1q_f32(acc.as_mut_ptr().add(col), v);
                    col += 4;
                }
                // WHT half = 1, 2
                let mut b = 0usize;
                while b < COLS {
                    let v0 = vld1q_f32(acc.as_ptr().add(b));
                    let v1 = vld1q_f32(acc.as_ptr().add(b + 4));
                    let ev0 = vuzp1q_f32(v0, v1);
                    let od0 = vuzp2q_f32(v0, v1);
                    let s0 = vaddq_f32(ev0, od0);
                    let d0 = vsubq_f32(ev0, od0);
                    let b0 = vzip1q_f32(s0, d0);
                    let b1 = vzip2q_f32(s0, d0);
                    let lo_pair = vcombine_f32(vget_low_f32(b0), vget_low_f32(b1));
                    let hi_pair = vcombine_f32(vget_high_f32(b0), vget_high_f32(b1));
                    let s1 = vaddq_f32(lo_pair, hi_pair);
                    let d1 = vsubq_f32(lo_pair, hi_pair);
                    let c0 = vcombine_f32(vget_low_f32(s1), vget_low_f32(d1));
                    let c1 = vcombine_f32(vget_high_f32(s1), vget_high_f32(d1));
                    vst1q_f32(acc.as_mut_ptr().add(b), c0);
                    vst1q_f32(acc.as_mut_ptr().add(b + 4), c1);
                    b += 8;
                }
                let mut half = 4usize;
                while half < COLS {
                    let mut start = 0usize;
                    while start < COLS {
                        let mut j = 0usize;
                        while j < half {
                            let va = vld1q_f32(acc.as_ptr().add(start + j));
                            let vb = vld1q_f32(acc.as_ptr().add(start + j + half));
                            vst1q_f32(acc.as_mut_ptr().add(start + j), vaddq_f32(va, vb));
                            vst1q_f32(acc.as_mut_ptr().add(start + j + half), vsubq_f32(va, vb));
                            j += 4;
                        }
                        start += half * 2;
                    }
                    half *= 2;
                }
                let base = i * COLS;
                let mut c = 0usize;
                while c < COLS {
                    let sg = vld1_s8(table.signs.as_ptr().add(base + c));
                    let sg16 = vmovl_s8(sg);
                    let sg0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sg16)));
                    let sg1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(sg16)));
                    let r0 = vmulq_f32(vmulq_f32(vld1q_f32(acc.as_ptr().add(c)), vcol_norm), sg0);
                    let r1 = vmulq_f32(
                        vmulq_f32(vld1q_f32(acc.as_ptr().add(c + 4)), vcol_norm),
                        sg1,
                    );
                    result[base + c..base + c + 4].copy_from_slice(&f32x4_to_f16x4(r0));
                    result[base + c + 4..base + c + 8].copy_from_slice(&f32x4_to_f16x4(r1));
                    c += 8;
                }
            }
            Ok(result)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut rotated = [0f32; WIDTH];
        for (i, code) in packet[2..].as_chunks::<2>().0.iter().enumerate() {
            let values = &table.values[u16::from_le_bytes([code[0], code[1]]) as usize];
            let base = i * 8;
            for j in 0..8 {
                rotated[base + j] = values[j] as f32 * scale;
            }
        }
        let mut result = vec![0u16; WIDTH];
        for (i, signs_row) in PALEY_20.iter().enumerate() {
            let mut acc = [0f32; COLS];
            for (j, &sign) in signs_row.iter().enumerate() {
                let coefficient = sign * paley_norm;
                let src = &rotated[j * COLS..(j + 1) * COLS];
                for col in 0..COLS {
                    acc[col] += coefficient * src[col];
                }
            }
            let mut half = 1;
            while half < COLS {
                for block in acc.chunks_exact_mut(half * 2) {
                    for j in 0..half {
                        let a = block[j];
                        let b = block[j + half];
                        block[j] = a + b;
                        block[j + half] = a - b;
                    }
                }
                half *= 2;
            }
            let base = i * COLS;
            let dst = &mut result[base..base + COLS];
            let sign_slice = &table.signs[base..base + COLS];
            for col in 0..COLS {
                dst[col] = f16::from_f32((acc[col] * col_norm) * sign_slice[col] as f32).to_bits();
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
#[path = "inputs_tests.rs"]
mod tests;
