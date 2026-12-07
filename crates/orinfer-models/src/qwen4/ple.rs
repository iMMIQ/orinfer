//! Zero-syscall mmap + ARM64 NEON Walsh-128 E8P-Q4 CPU PLE lookup for Qwen4.
//!
//! Each PLE row is 66 bytes: 2-byte LE FP16 scale followed by 16 LE uint32 words
//! (low u16 = coarse E8P code c0, high u16 = residual E8P code c1, combined as 4*c0 + c1).
//! Decoding applies the 128-point orthogonal Walsh-Hadamard transform and per-dim signs
//! directly into the destination FP16 buffer with zero heap-per-row allocations or cache locks.
use crate::artifact::{FileIdentity, Result};
use half::f16;
use memmap2::{Advice, Mmap, MmapOptions};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread::JoinHandle,
};

const ROW_BYTES: usize = 66;
const HEAD_DIM: usize = 128;
const ROW_OUT_BYTES: usize = HEAD_DIM * 2;
const NUM_HEADS: usize = 16;
const PLE_DIM: usize = NUM_HEADS * HEAD_DIM;
const PARALLEL_DECODE_THRESHOLD: usize = 256;

pub(super) type PreparedInputs = Vec<(String, Vec<u8>)>;
const SIGN_BITS: [u32; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShardSpec {
    file: String,
    sha256: String,
    offset: u64,
    first: usize,
    rows: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Assets {
    version: u32,
    vocab: usize,
    eos: u32,
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    basis: Vec<i8>,
    signs: Vec<i8>,
    shards: Vec<ShardSpec>,
}

struct MappedShard {
    mmap: Arc<Mmap>,
    offset: usize,
    first: usize,
    rows: usize,
}

struct LookupData {
    vocab: usize,
    eos: i64,
    multipliers: [i64; 3],
    sizes: [i64; NUM_HEADS],
    offsets: [i64; NUM_HEADS],
    grid: Vec<[i8; 8]>,
    signed_inv_sqrt128: [f32; HEAD_DIM],
    shards: Vec<MappedShard>,
    starts: Vec<usize>,
    total_rows: usize,
}

fn build_e8p_grid(basis: &[i8]) -> Result<Vec<[i8; 8]>> {
    if basis.len() != 256 * 8 {
        return Err("Invalid Qwen4 E8P basis table length".into());
    }
    let mut table = vec![[0i8; 8]; 65536];
    for code in 0u32..65536 {
        let low = (code & 255) as u8;
        let parity = (low.count_ones() & 1) as u8;
        let adjusted = low ^ parity;
        let shift = 1i16 - 2 * i16::from(parity);
        let b = ((code >> 8) as usize) * 8;
        let row = &mut table[code as usize];
        for d in 0..8 {
            let neg = i16::from((adjusted >> SIGN_BITS[d]) & 1);
            row[d] = (i16::from(basis[b + d]) * (1 - 2 * neg) + shift) as i8;
        }
    }
    Ok(table)
}

#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline]
fn decode_row_scalar(
    raw: &[u8],
    grid: &[[i8; 8]],
    signed_inv: &[f32; HEAD_DIM],
) -> [u16; HEAD_DIM] {
    let scale = f16::from_bits(u16::from_le_bytes([raw[0], raw[1]])).to_f32();
    let mut x = [0.0f32; HEAD_DIM];
    for g in 0..16 {
        let off = 2 + g * 4;
        let word = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        let c0 = (word & 0xFFFF) as usize;
        let c1 = (word >> 16) as usize;
        let q0 = grid[c0];
        let q1 = grid[c1];
        let base = g * 8;
        for d in 0..8 {
            x[base + d] = (4 * i32::from(q0[d]) + i32::from(q1[d])) as f32;
        }
    }
    // 7-stage in-place Walsh-Hadamard transform (128-point).
    let mut step = 1usize;
    while step < HEAD_DIM {
        let span = step * 2;
        let mut base = 0usize;
        while base < HEAD_DIM {
            for j in 0..step {
                let a = x[base + j];
                let b = x[base + j + step];
                x[base + j] = a + b;
                x[base + j + step] = a - b;
            }
            base += span;
        }
        step = span;
    }
    let mut out = [0u16; HEAD_DIM];
    for i in 0..HEAD_DIM {
        out[i] = f16::from_f32(x[i] * scale * signed_inv[i]).to_bits();
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn decode_row_fast_into(
    raw: &[u8],
    grid: &[[i8; 8]],
    signed_inv: &[f32; HEAD_DIM],
    dst_bytes: &mut [std::mem::MaybeUninit<u8>],
) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst_bytes.len(), ROW_OUT_BYTES);
    // SAFETY: NEON is mandatory on aarch64; `grid` has 65536 8-byte entries so
    // any u16 index is in bounds, `signed_inv` has 128 f32 elements, and
    // `dst_bytes` has `ROW_OUT_BYTES` (256) writable bytes.
    unsafe {
        let scale = f16::from_bits(u16::from_le_bytes([raw[0], raw[1]])).to_f32();
        // Exact integer 128-point Walsh-Hadamard Transform in int16x8_t:
        // |q0|, |q1| <= 11 => |4*q0 + q1| <= 55 => max after 7 stages is 55*128 = 7040 << i16::MAX,
        // and all integers in [-7040, 7040] are exact in IEEE-754 f32.
        let mut v = [vdupq_n_s16(0); 16];
        for (g, slot) in v.iter_mut().enumerate() {
            let off = 2 + g * 4;
            let word = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            let q0 = vld1_s8(grid[(word & 0xFFFF) as usize].as_ptr());
            let q1 = vld1_s8(grid[(word >> 16) as usize].as_ptr());
            let sum_16 = vaddq_s16(vshlq_n_s16::<2>(vmovl_s8(q0)), vmovl_s8(q1));
            // Stage 0 (stride 1): [a0,a1,a2,a3,a4,a5,a6,a7] -> [a0+a1,a0-a1,...]
            let even0 = vuzp1q_s16(sum_16, sum_16);
            let odd0 = vuzp2q_s16(sum_16, sum_16);
            let s0 = vzip1q_s16(vaddq_s16(even0, odd0), vsubq_s16(even0, odd0));
            // Stage 1 (stride 2): butterfly pairs of i16 treated as i32 lanes
            let s0_32 = vreinterpretq_s32_s16(s0);
            let even1 = vreinterpretq_s16_s32(vuzp1q_s32(s0_32, s0_32));
            let odd1 = vreinterpretq_s16_s32(vuzp2q_s32(s0_32, s0_32));
            let s1 = vreinterpretq_s16_s32(vzip1q_s32(
                vreinterpretq_s32_s16(vaddq_s16(even1, odd1)),
                vreinterpretq_s32_s16(vsubq_s16(even1, odd1)),
            ));
            // Stage 2 (stride 4): low 4 vs high 4
            let lo2 = vget_low_s16(s1);
            let hi2 = vget_high_s16(s1);
            *slot = vcombine_s16(vadd_s16(lo2, hi2), vsub_s16(lo2, hi2));
        }
        // Stages 3..6 (vector strides 1, 2, 4, 8 across 16 int16x8_t registers)
        for shift in 0..4 {
            let stride = 1usize << shift;
            let span = stride << 1;
            let mut base = 0usize;
            while base < 16 {
                for j in 0..stride {
                    let a = v[base + j];
                    let b = v[base + j + stride];
                    v[base + j] = vaddq_s16(a, b);
                    v[base + j + stride] = vsubq_s16(a, b);
                }
                base += span;
            }
        }
        let v_scale = vdupq_n_f32(scale);
        let out_ptr = dst_bytes.as_mut_ptr().cast::<u8>();
        for (i, &vec) in v.iter().enumerate() {
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vec)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vec)));
            let s0 = vld1q_f32(signed_inv.as_ptr().add(i * 8));
            let s1 = vld1q_f32(signed_inv.as_ptr().add(i * 8 + 4));
            let r0 = vmulq_f32(vmulq_f32(f0, v_scale), s0);
            let r1 = vmulq_f32(vmulq_f32(f1, v_scale), s1);
            // ARMv8.0-A mandatory AdvSIMD fcvtn/fcvtn2: round-to-nearest-even f32x8 -> f16x8.
            let dst = out_ptr.add(i * 16);
            core::arch::asm!(
                "fcvtn {h:v}.4h, {a:v}.4s",
                "fcvtn2 {h:v}.8h, {b:v}.4s",
                "st1 {{{h:v}.8h}}, [{dst}]",
                h = out(vreg) _,
                a = in(vreg) r0,
                b = in(vreg) r1,
                dst = in(reg) dst,
                options(nostack),
            );
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn decode_row_fast_into(
    raw: &[u8],
    grid: &[[i8; 8]],
    signed_inv: &[f32; HEAD_DIM],
    dst_bytes: &mut [std::mem::MaybeUninit<u8>],
) {
    let row = decode_row_scalar(raw, grid, signed_inv);
    for (i, &bits) in row.iter().enumerate() {
        let le = bits.to_le_bytes();
        dst_bytes[i * 2].write(le[0]);
        dst_bytes[i * 2 + 1].write(le[1]);
    }
}

impl LookupData {
    #[inline]
    fn decode_global_into(
        &self,
        global_row: usize,
        dst: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<()> {
        if global_row >= self.total_rows {
            return Err("PLE row index out of bounds".into());
        }
        let shard_idx = self.starts.partition_point(|&s| s <= global_row) - 1;
        let shard = &self.shards[shard_idx];
        let local = global_row - shard.first;
        if local >= shard.rows {
            return Err("PLE local row index out of bounds".into());
        }
        let pos = shard.offset + local * ROW_BYTES;
        let raw = &shard.mmap[pos..pos + ROW_BYTES];
        decode_row_fast_into(raw, &self.grid, &self.signed_inv_sqrt128, dst);
        Ok(())
    }

    fn compute_row_ids(&self, tokens: &[u32], history: &[u32]) -> Result<Vec<usize>> {
        for &tok in tokens {
            if (tok as usize) >= self.vocab {
                return Err(format!("Token ID {tok} exceeds Qwen4 vocab {}", self.vocab));
            }
        }
        let hist_tail = &history[history.len().saturating_sub(2)..];
        let mut seq = Vec::with_capacity(2 + tokens.len());
        for _ in hist_tail.len()..2 {
            seq.push(self.eos);
        }
        for &tok in hist_tail {
            let v = i64::from(tok);
            if (tok as usize) >= self.vocab {
                return Err(format!("History token ID {tok} exceeds Qwen4 vocab"));
            }
            seq.push(v);
        }
        for &tok in tokens {
            seq.push(i64::from(tok));
        }

        let mut prev_eos: i64 = -1;
        let mut out = Vec::with_capacity(tokens.len() * NUM_HEADS);
        let m0 = self.multipliers[0];
        let m1 = self.multipliers[1];
        let m2 = self.multipliers[2];

        for (pos, &tok) in seq.iter().enumerate() {
            let seg_start = prev_eos + 1;
            if pos >= 2 {
                let pos_in_seg = (pos as i64) - seg_start;
                let s0 = tok;
                let s1 = if pos_in_seg >= 1 {
                    seq[pos - 1]
                } else {
                    self.eos
                };
                let s2 = if pos_in_seg >= 2 {
                    seq[pos - 2]
                } else {
                    self.eos
                };
                let mix2 = s0.wrapping_mul(m0) ^ s1.wrapping_mul(m1);
                let mix3 = mix2 ^ s2.wrapping_mul(m2);
                for h in 0..8 {
                    let rid = mix2.rem_euclid(self.sizes[h]) + self.offsets[h];
                    out.push(usize::try_from(rid).map_err(|_| "Negative PLE row ID")?);
                }
                for h in 8..16 {
                    let rid = mix3.rem_euclid(self.sizes[h]) + self.offsets[h];
                    out.push(usize::try_from(rid).map_err(|_| "Negative PLE row ID")?);
                }
            }
            if tok == self.eos {
                prev_eos = pos as i64;
            }
        }
        Ok(out)
    }
}

/// Raw slice pointers valid strictly for the synchronous lifetime of `RowPool::decode_into`.
struct ActiveJob {
    keys_ptr: usize,
    out_ptr: usize,
    len: usize,
    total_workers: usize,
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

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn wait_unpoisoned<'a, T>(
    cv: &Condvar,
    guard: std::sync::MutexGuard<'a, T>,
) -> std::sync::MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(|e| e.into_inner())
}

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

    fn drain_job(data: &LookupData, job: &ActiveJob) -> Option<String> {
        let len = job.len;
        let chunk = (len / 32).clamp(16, 64);
        let keys_base = job.keys_ptr as *const usize;
        let out_base = job.out_ptr as *mut std::mem::MaybeUninit<u8>;
        loop {
            let start = job.next.fetch_add(chunk, Ordering::Relaxed);
            if start >= len {
                break;
            }
            let end = (start + chunk).min(len);
            for idx in start..end {
                // SAFETY: `decode_into` keeps `keys` and `out` alive until all workers complete,
                // and `fetch_add` hands out strictly disjoint `[start..end)` row ranges.
                let (key, dst) = unsafe {
                    (
                        *keys_base.add(idx),
                        std::slice::from_raw_parts_mut(
                            out_base.add(idx * ROW_OUT_BYTES),
                            ROW_OUT_BYTES,
                        ),
                    )
                };
                if let Err(e) = data.decode_global_into(key, dst) {
                    job.next.store(len, Ordering::Relaxed);
                    return Some(e);
                }
            }
        }
        None
    }

    fn ensure_workers(&self) -> usize {
        let mut handles = lock_unpoisoned(&self.handles);
        if handles.is_empty() {
            let count = std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .saturating_sub(2)
                .clamp(1, 10);
            for index in 0..count {
                let data = Arc::clone(&self.data);
                let state = Arc::clone(&self.state);
                if let Ok(handle) = std::thread::Builder::new()
                    .name(format!("qwen4-ple-{index}"))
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
                            let error = Self::drain_job(&data, &job);
                            let mut collector = lock_unpoisoned(&job.done_mu);
                            if collector.error.is_none()
                                && let Some(err) = error
                            {
                                collector.error = Some(err);
                            }
                            collector.workers_done += 1;
                            if collector.workers_done == job.total_workers {
                                job.done_cv.notify_one();
                            }
                        }
                    })
                {
                    handles.push(handle);
                }
            }
        }
        handles.len()
    }

    fn decode_into(&self, keys: &[usize], out: &mut [std::mem::MaybeUninit<u8>]) -> Result<()> {
        debug_assert_eq!(out.len(), keys.len() * ROW_OUT_BYTES);
        if keys.len() < PARALLEL_DECODE_THRESHOLD {
            for (slot, &key) in keys.iter().enumerate() {
                let dst = &mut out[slot * ROW_OUT_BYTES..(slot + 1) * ROW_OUT_BYTES];
                self.data.decode_global_into(key, dst)?;
            }
            return Ok(());
        }
        let _guard = lock_unpoisoned(&self.run_lock);
        let workers = self.ensure_workers();
        if workers == 0 {
            for (slot, &key) in keys.iter().enumerate() {
                let dst = &mut out[slot * ROW_OUT_BYTES..(slot + 1) * ROW_OUT_BYTES];
                self.data.decode_global_into(key, dst)?;
            }
            return Ok(());
        }
        let job = Arc::new(ActiveJob {
            keys_ptr: keys.as_ptr() as usize,
            out_ptr: out.as_mut_ptr() as usize,
            len: keys.len(),
            total_workers: workers,
            next: AtomicUsize::new(0),
            done_mu: Mutex::new(JobCollector {
                error: None,
                workers_done: 0,
            }),
            done_cv: Condvar::new(),
        });
        {
            let (lock, cv) = &*self.state;
            let mut st = lock_unpoisoned(lock);
            st.job_id = st.job_id.wrapping_add(1);
            st.job = Some(Arc::clone(&job));
            cv.notify_all();
        }
        let main_err = Self::drain_job(&self.data, &job);
        let mut collector = lock_unpoisoned(&job.done_mu);
        if collector.error.is_none()
            && let Some(err) = main_err
        {
            collector.error = Some(err);
        }
        while collector.workers_done < workers {
            collector = wait_unpoisoned(&job.done_cv, collector);
        }
        // Clear the job pointer while still holding `run_lock` so no dangling pointers persist.
        {
            let (lock, _) = &*self.state;
            lock_unpoisoned(lock).job = None;
        }
        if let Some(err) = collector.error.take() {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for RowPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.state;
            let mut st = lock_unpoisoned(lock);
            st.shutdown = true;
            st.job = None;
            cv.notify_all();
        }
        for handle in lock_unpoisoned(&self.handles).drain(..) {
            let _ = handle.join();
        }
    }
}

struct Lookup {
    data: Arc<LookupData>,
    mmaps: Vec<Arc<Mmap>>,
    pool: RowPool,
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_digest(hasher.finalize().as_slice()))
}

fn mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

fn prewarm_mmaps(mmaps: &[Arc<Mmap>]) {
    let total_bytes: u64 = mmaps.iter().map(|m| m.len() as u64).sum();
    // Called after GPU weight load: reserve ample headroom for prefix cache and KV
    // growth so smaller-RAM hosts remain demand-paged.
    const RESERVE_BYTES: u64 = 8 * 1024 * 1024 * 1024;
    let Some(avail) = mem_available_bytes() else {
        return;
    };
    if avail < total_bytes.saturating_add(RESERVE_BYTES) {
        return;
    }
    let workers = mmaps.len().min(4);
    if workers == 0 {
        return;
    }
    let chunk = mmaps.len().div_ceil(workers);
    std::thread::scope(|s| {
        for group in mmaps.chunks(chunk) {
            s.spawn(move || {
                for mmap in group {
                    let _ = mmap.advise(Advice::Sequential);
                    let _ = mmap.advise(Advice::WillNeed);
                    let slice: &[u8] = mmap;
                    let mut sum = 0u8;
                    let mut off = 0usize;
                    while off < slice.len() {
                        // SAFETY: `off < slice.len()` is in-bounds of the immutable read-only mmap.
                        let byte = unsafe { std::ptr::read_volatile(slice.as_ptr().add(off)) };
                        sum = sum.wrapping_add(byte);
                        off += 4096;
                    }
                    std::hint::black_box(sum);
                    let _ = mmap.advise(Advice::Random);
                }
            });
        }
    });
}

impl Lookup {
    fn open(root: &Path, identity: &FileIdentity, verify_weights: bool) -> Result<Self> {
        let json_path = root.join(&identity.file);
        let bytes = std::fs::read(&json_path)
            .map_err(|e| format!("Failed to read {}: {e}", json_path.display()))?;
        if verify_weights {
            let digest = hex_digest(Sha256::digest(&bytes).as_slice());
            if digest != identity.sha256 {
                return Err("Qwen4 CPU PLE manifest checksum mismatch".into());
            }
        }
        let assets: Assets = serde_json::from_slice(&bytes)
            .map_err(|e| format!("Invalid Qwen4 PLE manifest: {e}"))?;
        if assets.version != 1
            || assets.multipliers.len() != 3
            || assets.sizes.len() != NUM_HEADS
            || assets.offsets.len() != NUM_HEADS
            || assets.signs.len() != HEAD_DIM
            || assets.shards.is_empty()
        {
            return Err("Unsupported Qwen4 PLE manifest contract".into());
        }
        let grid = build_e8p_grid(&assets.basis)?;
        let inv_sqrt128 = (HEAD_DIM as f32).sqrt().recip();
        let mut signed_inv_sqrt128 = [0.0f32; HEAD_DIM];
        for (dst, &sign) in signed_inv_sqrt128.iter_mut().zip(&assets.signs) {
            *dst = f32::from(sign) * inv_sqrt128;
        }
        let mut files: HashMap<PathBuf, Arc<Mmap>> = HashMap::new();
        let mut shards = Vec::with_capacity(assets.shards.len());
        let mut starts = Vec::with_capacity(assets.shards.len());
        let mut expected_first = 0usize;
        for spec in &assets.shards {
            if spec.first != expected_first || spec.rows == 0 {
                return Err("Non-contiguous Qwen4 PLE shard rows".into());
            }
            let path = root.join(&spec.file);
            let mmap = if let Some(existing) = files.get(&path) {
                Arc::clone(existing)
            } else {
                if verify_weights && sha256_file(&path)? != spec.sha256 {
                    return Err(format!("Qwen4 PLE shard checksum mismatch: {}", spec.file));
                }
                let file =
                    File::open(&path).map_err(|e| format!("Open {}: {e}", path.display()))?;
                // SAFETY: PLE shards are immutable package weight files read-only for the runtime lifetime.
                let mmap = unsafe { MmapOptions::new().map(&file) }
                    .map_err(|e| format!("Mmap {}: {e}", path.display()))?;
                // Disable kernel sequential readahead on random 66B PLE lookups.
                let _ = mmap.advise(Advice::Random);
                let arc = Arc::new(mmap);
                files.insert(path, Arc::clone(&arc));
                arc
            };
            let end = spec
                .offset
                .checked_add(
                    (spec.rows as u64)
                        .checked_mul(ROW_BYTES as u64)
                        .ok_or("PLE size overflow")?,
                )
                .ok_or("PLE end overflow")?;
            let end_usize = usize::try_from(end).map_err(|_| "PLE offset overflow")?;
            if end_usize > mmap.len() {
                return Err(format!("PLE shard truncated: {}", spec.file));
            }
            let offset_usize = usize::try_from(spec.offset).map_err(|_| "PLE offset overflow")?;
            starts.push(spec.first);
            shards.push(MappedShard {
                mmap,
                offset: offset_usize,
                first: spec.first,
                rows: spec.rows,
            });
            expected_first += spec.rows;
        }
        let mmaps: Vec<Arc<Mmap>> = files.into_values().collect();
        let data = Arc::new(LookupData {
            vocab: assets.vocab,
            eos: i64::from(assets.eos),
            multipliers: assets.multipliers.try_into().unwrap(),
            sizes: assets.sizes.try_into().unwrap(),
            offsets: assets.offsets.try_into().unwrap(),
            grid,
            signed_inv_sqrt128,
            shards,
            starts,
            total_rows: expected_first,
        });
        Ok(Self {
            pool: RowPool::new(Arc::clone(&data)),
            mmaps,
            data,
        })
    }

    fn warm(&self) {
        prewarm_mmaps(&self.mmaps);
        let _ = self.pool.ensure_workers();
    }

    fn assemble(&self, tokens: &[u32], history: &[u32]) -> Result<Vec<u8>> {
        let ids = self.data.compute_row_ids(tokens, history)?;
        let byte_len = ids.len() * ROW_OUT_BYTES;
        let mut bytes: Vec<u8> = Vec::with_capacity(byte_len);
        self.pool
            .decode_into(&ids, &mut bytes.spare_capacity_mut()[..byte_len])?;
        // SAFETY: `decode_into` unconditionally wrote every byte in `0..byte_len`.
        // SAFETY: Every byte in `0..byte_len` was written by `decode_global_into`
        // across all rows before reaching here without error.
        unsafe { bytes.set_len(byte_len) };
        Ok(bytes)
    }

    /// Background prefetch path: never acquires `RowPool::run_lock`, leaving foreground
    /// decode and prefill completely contention-free.
    fn assemble_background(&self, tokens: &[u32], history: &[u32]) -> Result<Vec<u8>> {
        let ids = self.data.compute_row_ids(tokens, history)?;
        let byte_len = ids.len() * ROW_OUT_BYTES;
        let mut bytes: Vec<u8> = Vec::with_capacity(byte_len);
        let dst_all = &mut bytes.spare_capacity_mut()[..byte_len];
        if ids.len() <= 16384 {
            for (slot, &id) in ids.iter().enumerate() {
                let dst = &mut dst_all[slot * ROW_OUT_BYTES..(slot + 1) * ROW_OUT_BYTES];
                self.data.decode_global_into(id, dst)?;
            }
        } else {
            let workers = 3usize;
            let chunk = ids.len().div_ceil(workers);
            let data = &self.data;
            let err: Mutex<Option<String>> = Mutex::new(None);
            std::thread::scope(|s| {
                for (t, out_slice) in dst_all.chunks_mut(chunk * ROW_OUT_BYTES).enumerate() {
                    let start = t * chunk;
                    let end = (start + chunk).min(ids.len());
                    let id_slice = &ids[start..end];
                    let err_ref = &err;
                    s.spawn(move || {
                        for (i, &id) in id_slice.iter().enumerate() {
                            let dst = &mut out_slice[i * ROW_OUT_BYTES..(i + 1) * ROW_OUT_BYTES];
                            if let Err(e) = data.decode_global_into(id, dst) {
                                let mut g = lock_unpoisoned(err_ref);
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                        }
                    });
                }
            });
            if let Some(e) = err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(e);
            }
        }
        // SAFETY: Every byte in `0..byte_len` was written by `decode_global_into`
        // across all rows before reaching here without error.
        unsafe { bytes.set_len(byte_len) };
        Ok(bytes)
    }

    fn assemble_batch(&self, items: &[(&[u32], &[u32])]) -> Result<Vec<Vec<u8>>> {
        // Decode each item directly into its owned buffer (zero intermediate copy or zero-fill).
        let mut out = Vec::with_capacity(items.len());
        for &(tokens, history) in items {
            out.push(self.assemble(tokens, history)?);
        }
        Ok(out)
    }
}

enum PendingState {
    Running(JoinHandle<Result<Vec<u8>>>),
    Ready(Vec<u8>),
}

struct Pending {
    tokens: Vec<u32>,
    history: Vec<u32>,
    state: PendingState,
}

const MAX_PENDING_PREFETCH: usize = 4;

fn history_tail(history: &[u32]) -> &[u32] {
    &history[history.len().saturating_sub(2)..]
}

fn next_history_tail(history: &[u32], consumed: &[u32]) -> Vec<u32> {
    if consumed.len() >= 2 {
        consumed[consumed.len() - 2..].to_vec()
    } else if consumed.len() == 1 {
        let mut out = Vec::with_capacity(2);
        if let Some(&last) = history.last() {
            out.push(last);
        }
        out.push(consumed[0]);
        out
    } else {
        history.to_vec()
    }
}

pub(super) struct PleInputs {
    lookup: Option<Arc<Lookup>>,
    pending: RefCell<VecDeque<Pending>>,
}

impl PleInputs {
    pub(super) fn open(
        root: &Path,
        identity: Option<&FileIdentity>,
        verify_weights: bool,
    ) -> Result<Self> {
        let lookup = match identity {
            Some(id) if !root.as_os_str().is_empty() && root.join(&id.file).exists() => {
                Some(Arc::new(Lookup::open(root, id, verify_weights)?))
            }
            Some(id) if verify_weights => {
                return Err(format!("Missing Qwen4 CPU PLE manifest: {}", id.file));
            }
            _ => None,
        };
        Ok(Self {
            lookup,
            pending: RefCell::new(VecDeque::with_capacity(MAX_PENDING_PREFETCH)),
        })
    }

    fn take_prefetched(
        pending: &mut VecDeque<Pending>,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<Option<Vec<u8>>> {
        let tail = history_tail(history);
        let pos = pending.iter().position(|job| {
            job.history == tail
                && job.tokens.len() >= tokens.len()
                && job.tokens[..tokens.len()] == *tokens
        });
        let Some(idx) = pos else {
            return Ok(None);
        };
        let job = pending.remove(idx).unwrap();
        let mut bytes = match job.state {
            PendingState::Running(task) => {
                task.join().map_err(|_| "Qwen4 PLE prefetch panicked")??
            }
            PendingState::Ready(bytes) => bytes,
        };
        let needed_bytes = tokens.len() * PLE_DIM * 2;
        if job.tokens.len() > tokens.len() && bytes.len() >= needed_bytes {
            let rest_bytes = bytes.split_off(needed_bytes);
            let rest_history = next_history_tail(&job.history, &job.tokens[..tokens.len()]);
            let rest_tokens = job.tokens[tokens.len()..].to_vec();
            if pending.len() < MAX_PENDING_PREFETCH {
                pending.push_front(Pending {
                    tokens: rest_tokens,
                    history: rest_history,
                    state: PendingState::Ready(rest_bytes),
                });
            }
        }
        Ok(Some(bytes))
    }

    pub(super) fn warm(&self) {
        if let Some(lookup) = self.lookup.as_ref() {
            lookup.warm();
        }
    }

    pub(super) fn prefetch(&self, tokens: &[u32], history: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let Some(lookup) = self.lookup.as_ref() else {
            return;
        };
        let tail = history_tail(history);
        let mut pending = self.pending.borrow_mut();
        if pending.iter().any(|job| {
            job.history == tail
                && job.tokens.len() >= tokens.len()
                && job.tokens[..tokens.len()] == *tokens
        }) {
            return;
        }
        while pending.len() >= MAX_PENDING_PREFETCH {
            if let Some(evicted) = pending.pop_front()
                && let PendingState::Running(task) = evicted.state
            {
                drop(task);
            }
        }
        let lookup = Arc::clone(lookup);
        let tokens_v = tokens.to_vec();
        let history_v = tail.to_vec();
        let work_t = tokens_v.clone();
        let work_h = history_v.clone();
        if let Ok(task) = std::thread::Builder::new()
            .name("qwen4-ple-prefetch".into())
            .spawn(move || lookup.assemble_background(&work_t, &work_h))
        {
            pending.push_back(Pending {
                tokens: tokens_v,
                history: history_v,
                state: PendingState::Running(task),
            });
        }
    }

    pub(super) fn prepare(
        &self,
        program: &str,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<Vec<(String, Vec<u8>)>> {
        if tokens.is_empty() {
            return Err("Empty Qwen4 causal segment".into());
        }
        let length =
            u32::try_from(tokens.len()).map_err(|_| "Qwen4 causal segment length overflow")?;
        if program == "mtp_warm" || program == "mtp_draft" {
            return Ok(vec![(
                "MtpSegmentLength".into(),
                length.to_le_bytes().to_vec(),
            )]);
        }
        let Some(lookup) = self.lookup.as_ref() else {
            return Err("Qwen4 CPU PLE lookup assets were not loaded".into());
        };
        let ple_bytes = {
            let mut pending = self.pending.borrow_mut();
            if let Some(bytes) = Self::take_prefetched(&mut pending, tokens, history)? {
                bytes
            } else {
                lookup.assemble(tokens, history)?
            }
        };
        Ok(vec![
            ("SegmentLength".into(), length.to_le_bytes().to_vec()),
            ("PleInput".into(), ple_bytes),
        ])
    }

    pub(super) fn prepare_batch(
        &self,
        items: &[(&str, &[u32], &[u32])],
    ) -> Result<Vec<PreparedInputs>> {
        if items.len() <= 1 {
            return items
                .iter()
                .map(|&(p, t, h)| self.prepare(p, t, h))
                .collect();
        }
        let all_target = items
            .iter()
            .all(|&(p, _, _)| p != "mtp_warm" && p != "mtp_draft");
        if !all_target {
            return items
                .iter()
                .map(|&(p, t, h)| self.prepare(p, t, h))
                .collect();
        }
        let Some(lookup) = self.lookup.as_ref() else {
            return Err("Qwen4 CPU PLE lookup assets were not loaded".into());
        };
        let mut results: Vec<Option<Vec<u8>>> = vec![None; items.len()];
        let mut remaining_indices = Vec::with_capacity(items.len());
        let mut pairs: Vec<(&[u32], &[u32])> = Vec::with_capacity(items.len());
        {
            let mut pending = self.pending.borrow_mut();
            for (idx, &(_, tokens, history)) in items.iter().enumerate() {
                if let Some(bytes) = Self::take_prefetched(&mut pending, tokens, history)? {
                    results[idx] = Some(bytes);
                } else {
                    remaining_indices.push(idx);
                    pairs.push((tokens, history));
                }
            }
        }
        if !pairs.is_empty() {
            let ple_list = lookup.assemble_batch(&pairs)?;
            for (idx, bytes) in remaining_indices.into_iter().zip(ple_list) {
                results[idx] = Some(bytes);
            }
        }
        items
            .iter()
            .zip(results)
            .map(|(&(_, tokens, _), ple_bytes)| {
                let length = u32::try_from(tokens.len())
                    .map_err(|_| "Qwen4 causal segment length overflow")?;
                Ok(vec![
                    ("SegmentLength".into(), length.to_le_bytes().to_vec()),
                    ("PleInput".into(), ple_bytes.unwrap()),
                ])
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical_basis() -> Vec<i8> {
        let vals = [2i16, 6, 10];
        let mut rows: Vec<[i16; 8]> = Vec::new();
        for idx in 0..3usize.pow(8) {
            let mut n = idx;
            let mut row = [0i16; 8];
            let mut sq = 0i16;
            for d in (0..8).rev() {
                row[d] = vals[n % 3];
                sq += row[d] * row[d];
                n /= 3;
            }
            if sq <= 160 {
                rows.push(row);
            }
        }
        let mut combs = Vec::new();
        for a in 0..8 {
            for b in (a + 1)..8 {
                for c in (b + 1)..8 {
                    for d in (c + 1)..8 {
                        for e in (d + 1)..8 {
                            combs.push([a, b, c, d, e]);
                        }
                    }
                }
            }
        }
        for i in 0..29 {
            let mut row = [2i16; 8];
            for &pos in &combs[i * combs.len() / 29] {
                row[pos] = 6;
            }
            rows.push(row);
        }
        assert_eq!(rows.len(), 256);
        let mut out = Vec::with_capacity(256 * 8);
        for mut row in rows {
            let sum: i16 = row.iter().sum();
            if (sum / 4) % 2 != 0 {
                row[7] = -row[7];
            }
            for x in row {
                out.push(x as i8);
            }
        }
        out
    }

    #[test]
    fn neon_and_scalar_walsh128_e8p_q4_decode_match_exactly() {
        let basis = canonical_basis();
        let grid = build_e8p_grid(&basis).unwrap();
        let inv = (HEAD_DIM as f32).sqrt().recip();
        let mut signed_inv = [0.0f32; HEAD_DIM];
        for (i, dst) in signed_inv.iter_mut().enumerate() {
            *dst = if (i * 7 + 3) % 2 == 0 { inv } else { -inv };
        }
        for seed in 0u32..32 {
            let mut raw = [0u8; ROW_BYTES];
            let sc = f16::from_f32(0.001 + (seed as f32) * 0.003)
                .to_bits()
                .to_le_bytes();
            raw[0] = sc[0];
            raw[1] = sc[1];
            for g in 0..16 {
                let w = seed.wrapping_mul(2654435761) ^ ((g as u32).wrapping_mul(40503));
                raw[2 + g * 4..6 + g * 4].copy_from_slice(&w.to_le_bytes());
            }
            let scalar = decode_row_scalar(&raw, &grid, &signed_inv);
            let mut fast_uninit = [std::mem::MaybeUninit::<u8>::uninit(); ROW_OUT_BYTES];
            decode_row_fast_into(&raw, &grid, &signed_inv, &mut fast_uninit);
            let mut fast_bytes = [0u8; ROW_OUT_BYTES];
            for (dst, src) in fast_bytes.iter_mut().zip(&fast_uninit) {
                // SAFETY: `decode_row_fast_into` initializes all `ROW_OUT_BYTES` elements.
                *dst = unsafe { src.assume_init() };
            }
            let mut scalar_bytes = [0u8; ROW_OUT_BYTES];
            for (i, &bits) in scalar.iter().enumerate() {
                scalar_bytes[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
            assert_eq!(scalar_bytes, fast_bytes, "seed={seed} bit-exact mismatch");
        }
    }
}
