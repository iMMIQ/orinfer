"""Single-GPU CUDA streaming quantizer & HF release publisher for DeepSeek-V4.1 on Ascend 910B.

Runs the complete Ascend 910B (TP8, CANN 9.2, 512K) full-refresh quantization pipeline directly on
a single high-VRAM CUDA GPU (e.g. Colab H100 / A100) with bounded disk footprint (< 130 GiB in
fast local mode, < 35 GiB in HTTP-Range Engram mode) and zero local-host weight storage:

  - Phase 0 (Bootstrap): Downloads v0.5.1 compact 512K execution package, 1017 Ascend config +
    11 immutable mathematical constant tensors via HTTP Range, 1214 metadata & small non-layer
    shards (`model-00001/02/43/44/45/46`, ~10 GiB), and precomputes Engram n-gram hashes for the
    256 x 1024 calibration corpus.
  - Phase 1 (Host Engram Streaming): Streams `model-00047` (L1) and `model-00048` (L14), extracts
    the exact unique calibration lookup rows + `engram.{q_weight,k_weight,wkv}` (~715 MB/layer),
    converts all 96 Host Engram shards (`i8-f32-g32-v1`, 288 B/row) via C11 OpenMP `engram_quant.c`,
    uploads in batches of 6 shards to HuggingFace, and deletes raw Engram shards immediately.
  - Phase 2 (40-Layer W4A8 Sensitivity Audit): Streams 1 official layer shard (`6.91 GiB`) at a
    time with 1-shard background prefetch across 32 x 1024 tokens, evaluates GPU SSZ W4 residual
    impact on all 40 layers, and selects optimal W8 (budget=2) and CD (budget=8) layers.
  - Phase 3 (262K Calibration + GPU Hessian-GPTQ + EP8 Balancing + Streaming Upload): Streams all
    40 layers over 256 x 1024 = 262,144 tokens on the exact official MXFP4+FP8 reference
    trajectory (TF32 disabled), fits all 4 SmoothQuant scopes (`q_norm`, `attn_norm`, TP8
    `shared_experts`, W4A8-gated `ffn_norm`) + per-expert SwiGLU SmoothQuant, runs GPU-accelerated
    Act-Order Blocked Hessian-GPTQ + exact H-optimal scale (+ C11 OpenMP Gauss-Seidel CD on top-8
    sensitive layers) or exact-grid lossless INT8 `FRACTAL_NZ` on the 2 W8 layers, solves
    deterministic per-layer EP8 load-balanced expert placement (`solve_layer_placement`), extracts
    `vision.blocks.{0..31}.*`, uploads W8 layer shards immediately and every 4-layer group
    (`layers-XX-YY.safetensors`) to HuggingFace, deleting local shards after every commit.
  - Phase 4 (DSpark, Vision, Model-Common, 512K Compact Package & Final Commit): Quantizes DSpark
    `mtp.{0,1,2}` experts in exact-grid W8 `transposed_nz`, refreshes package-embedded
    `data/draft_*.bin` weights, exports & certifies `vision.safetensors` (309 tensors), exports
    embeddings & `model-common.safetensors`, verifies 100% full-coverage against `model.json`
    (zero leaked legacy weights), repacks the compact 512K `.tar.xz` execution package (preserving
    `generated/*.xor.xz` RoPE recipes without CANN), uploads final metadata + `SHA256SUMS` +
    `README.md`, and cleans up `_work/` resume state in the final atomic HuggingFace commit.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tarfile
import time
import urllib.request

import numpy as np

from orinfer_build.common.files import atomic_json, file_hash
from orinfer_build.common.paths import ROOT
from orinfer_build.common.shared_json import decode as decode_shared_json
from orinfer_build.models.deepseek_v41.calibrate_norot import (
    _quant_a8_per_token,
    fit_expert_swiglu_sq,
    fit_ffn_w4a8_sq,
    fit_shared_swiglu_sq,
    fit_smoothquant_scale,
    linear_official,
    load_official_module,
    quantize_activation_npu,
    quantize_exact_w8_device,
    rms_norm,
    select_sensitive_layers,
    sparse_attn_npu,
)
from orinfer_build.models.deepseek_v41.ep8_balance import (
    rank_imbalance,
    solve_layer_placement,
)
from orinfer_build.models.deepseek_v41.floating import bf16_exact, bf16_parts
from orinfer_build.models.deepseek_v41.official import Checkpoint, Decoder, FP8_VALUES, decode_scale
from orinfer_build.models.deepseek_v41.quantize_norot import (
    GPTQQuantizer,
    KV_SOURCE_LAYERS,
    pack_w4_nz_bank,
    quantize_per_channel_i8_f32,
    to_bf16_u16,
)
from orinfer_build.models.deepseek_v41.refresh_release import (
    EngramQuantizer,
    _pad_1d,
    _pad_hc_fn,
    build_draft_package_data,
    is_allowed_constant_tensor,
    repack_compact_execution_package,
    rewrite_target_w8_layers,
)
from orinfer_build.models.deepseek_v41.vision import certify_values, tensor_shapes
from orinfer_build.models.deepseek_v41.weight_layout import (
    int8_nz_from_kn,
    int8_transposed_nz_from_kn,
)
from orinfer_build.weights.safetensors_source import SIZES, local_header

DEFAULT_SOURCE_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
DEFAULT_BASE_REPO = "immiq/DeepSeek-V4.1-Flash-1017-Orinfer-A2-W4A8"
DEFAULT_EXEC_URL = (
    "https://github.com/iMMIQ/orinfer/releases/download/v0.5.1/"
    "orinfer-exec-deepseek-v41-flash-1017-w4a8-ascend910b-v0.5.1.tar.xz"
)
DEFAULT_EXEC_ARCHIVE_NAME = "execution/orinfer-exec-deepseek-v41-flash-1214-w4a8-ascend910b.tar.xz"
ENGRAM_LOCAL_DISK_THRESHOLD_BYTES = 135 * (1 << 30)


# ---------------------------------------------------------------------------
# 1. PyTorch GPU/CPU Quantization Kernels (bit-compatible with C11 gptq_w4.c / ssz_w4.c)
# ---------------------------------------------------------------------------


def factor_hessian_torch(h_t, damp_frac: float = 0.05):
    """Compute act-order permutation and upper Cholesky of damped H^{-1} in FP64 on device."""
    import torch

    k = h_t.shape[0]
    if h_t.shape != (k, k):
        raise ValueError(f"Hessian must be square, got {tuple(h_t.shape)}")
    h64 = h_t.to(dtype=torch.float64).clone()
    diag = torch.diagonal(h64)
    dead = diag <= 0.0
    if bool(dead.any().item()):
        diag_idx = torch.arange(k, device=h64.device)
        h64[diag_idx[dead], diag_idx[dead]] = 1.0

    perm = torch.argsort(-torch.diagonal(h64), stable=True)
    invperm = torch.argsort(perm)
    hp = h64.index_select(0, perm).index_select(1, perm)
    damp = max(damp_frac * float(torch.diagonal(hp).mean().item()), 1e-6)

    hinv_ch = None
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
        hd = hp.clone()
        hd.diagonal().add_(damp * mult)
        try:
            chol = torch.linalg.cholesky(hd)
            hinv = torch.cholesky_inverse(chol)
            cand = torch.linalg.cholesky(hinv, upper=True).to(dtype=torch.float32)
            if bool(torch.isfinite(cand).all().item()):
                hinv_ch = cand
                break
        except RuntimeError:
            continue
    if hinv_ch is None:
        hinv_ch = torch.diag(1.0 / torch.sqrt(torch.diagonal(hp).clamp_min(1e-6))).to(
            dtype=torch.float32
        )

    h_damped = h64.to(dtype=torch.float32)
    h_damped.diagonal().add_(damp)
    return perm, invperm, hinv_ch.contiguous(), h_damped.contiguous(), float(damp)


def hdiag_ssz_scale_torch(wp, hd_p):
    """Vectorized Hessian-diagonal SSZ initial scale search matching orinfer_hdiag_ssz_scale."""
    import torch

    n, _ = wp.shape
    dev = wp.device
    amax = wp.abs().amax(dim=1)
    safe_amax = amax.clamp_min(1e-30)
    wp_hd = (wp * hd_p[None, :]).to(dtype=torch.float32)
    hd_row = hd_p[None, :]

    best_score = torch.full((n,), -1.0, dtype=torch.float64, device=dev)
    best_alpha = torch.full((n,), 0.80, dtype=torch.float32, device=dev)
    best_s = safe_amax.to(dtype=torch.float64) / 7.5

    # Coarse grid: 11 clipping ratios from 0.50 to 1.00.
    for ai in range(11):
        alpha = 0.50 + 0.05 * ai
        inv_s = 7.5 / (safe_amax * alpha)
        q = torch.round(wp * inv_s[:, None]).clamp(-8.0, 7.0)
        num = (wp_hd * q).sum(dim=1, dtype=torch.float64)
        den = ((q * q) * hd_row).sum(dim=1, dtype=torch.float64)
        valid = den >= 1e-30
        safe_den = torch.where(valid, den, torch.ones_like(den))
        sc = torch.where(valid, (num * num) / safe_den, torch.full_like(den, -2.0))
        better = sc > best_score
        best_score = torch.where(better, sc, best_score)
        best_alpha = torch.where(better, torch.full_like(best_alpha, alpha), best_alpha)
        best_s = torch.where(better, num / safe_den, best_s)

    # Fine grid (+/- 0.03, step 0.01) + 1-step LS refinement.
    for di in range(-3, 4):
        alpha_v = best_alpha + 0.01 * di
        in_range = (alpha_v >= 0.45) & (alpha_v <= 1.02)
        safe_alpha = alpha_v.clamp(0.45, 1.02)
        inv_s = 7.5 / (safe_amax * safe_alpha)
        q1 = torch.round(wp * inv_s[:, None]).clamp(-8.0, 7.0)
        num1 = (wp_hd * q1).sum(dim=1, dtype=torch.float64)
        den1 = ((q1 * q1) * hd_row).sum(dim=1, dtype=torch.float64)
        v1 = in_range & (den1 >= 1e-30)
        safe_den1 = torch.where(v1, den1, torch.ones_like(den1))
        s1 = (num1 / safe_den1).clamp_min(1e-30)

        inv_s1 = (1.0 / s1).to(dtype=torch.float32)
        q2 = torch.round(wp * inv_s1[:, None]).clamp(-8.0, 7.0)
        num2 = (wp_hd * q2).sum(dim=1, dtype=torch.float64)
        den2 = ((q2 * q2) * hd_row).sum(dim=1, dtype=torch.float64)
        v2 = v1 & (den2 >= 1e-30)
        safe_den2 = torch.where(v2, den2, torch.ones_like(den2))
        sc2 = torch.where(v2, (num2 * num2) / safe_den2, torch.full_like(den2, -2.0))
        better = sc2 > best_score
        best_score = torch.where(better, sc2, best_score)
        best_s = torch.where(better, num2 / safe_den2, best_s)

    zero_row = amax <= 1e-30
    s_out = torch.where(zero_row, torch.full_like(best_s, 1e-30), best_s.clamp_min(1e-30))
    return s_out.to(dtype=torch.float32)


def ssz_w4_torch(w_t):
    """Vectorized device SSZ signed INT4 [-8, 7] quantizer matching ssz_w4.c."""
    import torch

    w = w_t.to(dtype=torch.float32).contiguous()
    ones = torch.ones(w.shape[1], dtype=torch.float32, device=w.device)
    s = hdiag_ssz_scale_torch(w, ones)
    # Final LS refinement pass matching ssz_w4.c lines 97-119.
    for _ in range(2):
        inv_s = 1.0 / s.clamp_min(1e-30)
        q = torch.round(w * inv_s[:, None]).clamp(-8.0, 7.0)
        num = (w * q).sum(dim=1, dtype=torch.float64)
        den = (q * q).sum(dim=1, dtype=torch.float64)
        valid = den >= 1e-30
        s_new = torch.where(
            valid, (num / torch.where(valid, den, torch.ones_like(den))), s.double()
        )
        s = s_new.clamp_min(1e-30).to(dtype=torch.float32)

    inv_sf = 1.0 / s.clamp_min(1e-30)
    qf = torch.round(w * inv_sf[:, None]).clamp(-8.0, 7.0)
    num = (w * qf).sum(dim=1, dtype=torch.float64)
    den = (qf * qf).sum(dim=1, dtype=torch.float64)
    valid = den >= 1e-30
    s = (
        torch.where(valid, num / torch.where(valid, den, torch.ones_like(den)), s.double())
        .clamp_min(1e-30)
        .to(dtype=torch.float32)
    )
    err = float((w - qf * s[:, None]).square().sum(dtype=torch.float64).item())
    en = max(float(w.square().sum(dtype=torch.float64).item()), 1e-30)
    return qf.to(dtype=torch.int8), s, max(err, 0.0) / en


def blocked_gptq_torch(w_t, hinv_ch, perm, invperm, hd_p, *, block_size: int = 128):
    """Zero-sync blocked Act-Order GPTQ elimination on CUDA/CPU matching gptq_w4.c."""
    import torch

    n, k = w_t.shape
    dev = w_t.device
    wp = w_t.index_select(1, perm).contiguous().clone()
    s = hdiag_ssz_scale_torch(wp, hd_p)
    inv_s = 1.0 / s.clamp_min(1e-30)

    diag_all = torch.diagonal(hinv_ch)
    inv_diag = torch.where(diag_all.abs() > 1e-30, 1.0 / diag_all, torch.zeros_like(diag_all))

    qp = torch.empty((n, k), dtype=torch.int8, device=dev)
    for i1 in range(0, k, block_size):
        i2 = min(i1 + block_size, k)
        cnt = i2 - i1
        wb = wp[:, i1:i2]
        hb = hinv_ch[i1:i2, i1:i2]
        inv_d_blk = inv_diag[i1:i2]
        eb = torch.empty((n, cnt), dtype=torch.float32, device=dev)
        qb = torch.empty((n, cnt), dtype=torch.int8, device=dev)
        for j in range(cnt):
            wv = wb[:, j]
            qf = torch.round(wv * inv_s).clamp(-8.0, 7.0)
            qb[:, j] = qf.to(dtype=torch.int8)
            e = (wv - qf * s) * inv_d_blk[j]
            eb[:, j] = e
            if j + 1 < cnt:
                wb[:, j + 1 :].sub_(e.unsqueeze(1) * hb[j, j + 1 :].unsqueeze(0))
        qp[:, i1:i2] = qb
        if i2 < k:
            wp[:, i2:].addmm_(eb, hinv_ch[i1:i2, i2:], alpha=-1.0)

    return qp.index_select(1, invperm).contiguous(), s


def _cd_pass_torch(q_t, r_t, h_damped, perm, s_t):
    """Vectorized PyTorch fallback for Gauss-Seidel Coordinate Descent pass in H-order."""
    import torch

    hd = torch.diagonal(h_damped)
    inv_hd = torch.where(hd > 1e-30, 1.0 / hd, torch.zeros_like(hd))
    inv_s = torch.where(s_t > 1e-30, 1.0 / s_t, torch.zeros_like(s_t))
    q_f = q_t.to(dtype=torch.float32)
    r = r_t.clone()
    perm_list = perm.cpu().tolist()
    for j in perm_list:
        ihd = inv_hd[j]
        q_old = q_f[:, j]
        q_new = torch.round(q_old + (r[:, j] * inv_s) * ihd).clamp(-8.0, 7.0)
        dq = q_new - q_old
        if bool((dq != 0.0).any().item()):
            q_f[:, j] = q_new
            r.sub_((s_t * dq).unsqueeze(1) * h_damped[j].unsqueeze(0))
    return q_f.to(dtype=torch.int8)


_TILELANG_MOD = None
_TILELANG_CHECKED = False


def _get_tilelang_quant(device: str):
    """Lazily load TileLang CUDA quantization kernels when running on a CUDA device."""
    global _TILELANG_MOD, _TILELANG_CHECKED
    if not str(device).startswith("cuda"):
        return None
    if not _TILELANG_CHECKED:
        _TILELANG_CHECKED = True
        try:
            from kernels.cuda.operators import quant_gptq as tl_q

            _TILELANG_MOD = tl_q
        except Exception as exc:
            print(
                f"Note: TileLang CUDA kernels unavailable ({exc}); using PyTorch fallback",
                flush=True,
            )
            _TILELANG_MOD = None
    return _TILELANG_MOD


def _read_expert_matrix_dev(ckpt: Checkpoint, name: str, dev: str, tl_mod=None):
    """Read an official expert weight matrix onto device, using TileLang MXFP4 decode on CUDA."""
    import torch

    if tl_mod is not None and str(dev).startswith("cuda"):
        meta = ckpt.metadata(name)
        if meta["dtype"] == "I8":
            scale_name = name.removesuffix("weight") + "scale"
            s_meta = ckpt.metadata(scale_name)
            if s_meta["dtype"] == "F8_E8M0":
                n, k_packed = int(meta["shape"][0]), int(meta["shape"][1])
                p_raw = np.frombuffer(ckpt.read_rows(name, 0, n), dtype=np.uint8).reshape(
                    n, k_packed
                )
                s_raw = np.frombuffer(ckpt.read_rows(scale_name, 0, n), dtype=np.uint8).reshape(
                    n, k_packed // 16
                )
                p_t = torch.from_numpy(p_raw.copy()).to(dev, non_blocking=True)
                s_t = torch.from_numpy(s_raw.copy()).to(dev, non_blocking=True)
                return tl_mod.decode_mxfp4_tilelang(p_t, s_t)
    return torch.from_numpy(ckpt.matrix(name)).to(dev)


def gptq_quantize_torch(
    w_t,
    h_t,
    *,
    damp_frac: float = 0.05,
    block_size: int = 128,
    cd_pass_fn=None,
    cd_iters: int = 0,
    cd_threads: int = 8,
    use_tilelang: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Act-Order Blocked Hessian-GPTQ + exact closed-form H-optimal scale (+ optional CD)."""
    import torch

    w = w_t.to(dtype=torch.float32).contiguous()
    n, k = w.shape
    tl_mod = _get_tilelang_quant(str(w.device)) if use_tilelang else None
    perm, invperm, hinv_ch, h_damped, _ = factor_hessian_torch(h_t, damp_frac=damp_frac)
    hd_p = torch.diagonal(h_damped).index_select(0, perm).contiguous()
    if tl_mod is not None:
        q_t, _ = tl_mod.blocked_gptq_tilelang(
            w, hinv_ch, perm, invperm, hd_p, block_size=block_size
        )
    else:
        q_t, _ = blocked_gptq_torch(w, hinv_ch, perm, invperm, hd_p, block_size=block_size)

    wh = w @ h_damped
    qf = q_t.to(dtype=torch.float32)
    qh = qf @ h_damped
    num = (wh * qf).sum(dim=1)
    den = (qh * qf).sum(dim=1).clamp_min(1e-30)
    s_t = (num / den).clamp_min(1e-30)

    if cd_iters > 0:
        if tl_mod is not None:
            for _ in range(cd_iters):
                r_t = wh - s_t[:, None] * qh
                tl_mod.gptq_cd_pass_tilelang(h_damped, perm, s_t, q_t, r_t)
                qf = q_t.to(dtype=torch.float32)
                qh = qf @ h_damped
                num = (wh * qf).sum(dim=1)
                den = (qh * qf).sum(dim=1).clamp_min(1e-30)
                s_t = (num / den).clamp_min(1e-30)
        elif cd_pass_fn is not None:
            h_np = np.ascontiguousarray(h_damped.cpu().numpy(), dtype=np.float32)
            hd_full = np.ascontiguousarray(np.diag(h_np), dtype=np.float32)
            perm_np = np.ascontiguousarray(perm.cpu().numpy(), dtype=np.int32)
            q_np = np.ascontiguousarray(q_t.cpu().numpy(), dtype=np.int8)
            for _ in range(cd_iters):
                s_np = np.ascontiguousarray(s_t.cpu().numpy(), dtype=np.float32)
                r_np = np.ascontiguousarray(
                    (wh - s_t[:, None] * qh).cpu().numpy(), dtype=np.float32
                )
                cd_pass_fn(
                    h_np.ctypes.data,
                    hd_full.ctypes.data,
                    perm_np.ctypes.data,
                    s_np.ctypes.data,
                    n,
                    k,
                    int(cd_threads),
                    q_np.ctypes.data,
                    r_np.ctypes.data,
                )
                q_t = torch.from_numpy(q_np).to(device=w.device)
                qf = q_t.to(dtype=torch.float32)
                qh = qf @ h_damped
                num = (wh * qf).sum(dim=1)
                den = (qh * qf).sum(dim=1).clamp_min(1e-30)
                s_t = (num / den).clamp_min(1e-30)
        else:
            for _ in range(cd_iters):
                r_t = wh - s_t[:, None] * qh
                q_t = _cd_pass_torch(q_t, r_t, h_damped, perm, s_t)
                qf = q_t.to(dtype=torch.float32)
                qh = qf @ h_damped
                num = (wh * qf).sum(dim=1)
                den = (qh * qf).sum(dim=1).clamp_min(1e-30)
                s_t = (num / den).clamp_min(1e-30)

    err_h = float(
        ((w - s_t[:, None] * qf) * (wh - s_t[:, None] * qh)).sum(dtype=torch.float64).item()
    )
    en_h = max(float((w * wh).sum(dtype=torch.float64).item()), 1e-30)
    return (
        np.ascontiguousarray(q_t.cpu().numpy(), dtype=np.int8),
        np.ascontiguousarray(s_t.cpu().numpy(), dtype=np.float32),
        max(err_h, 0.0) / en_h,
    )


# ---------------------------------------------------------------------------
# 2. Safetensors Writer, Shard IO, HTTP Range & Resumable HF Uploader
# ---------------------------------------------------------------------------


def write_safetensors_shard(
    path: Path, tensors: list[tuple[str, str, list[int], np.ndarray | bytes]]
) -> dict:
    """Write an Orinfer physical safetensors container and return exact manifest record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict = {"__metadata__": {"format": "orinfer-a2-physical-v1"}}
    offset = 0
    prepared: list[tuple[str, memoryview]] = []
    for name, dtype, shape, data in tensors:
        if isinstance(data, (bytes, bytearray, memoryview)):
            mv = memoryview(data).cast("B")
        else:
            arr = np.ascontiguousarray(data)
            mv = memoryview(arr).cast("B")
        expected_bytes = math.prod(shape) * SIZES[dtype] if shape else SIZES[dtype]
        if len(mv) != expected_bytes:
            raise ValueError(
                f"Tensor {name} byte extent {len(mv)} != {expected_bytes} ({dtype} {shape})"
            )
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[offset, offset + len(mv)])
        offset += len(mv)
        prepared.append((name, mv))

    if offset >= 4 << 30:
        raise ValueError(f"Shard {path.name} exceeds 4 GiB limit: {offset / (1 << 30):.2f} GiB")

    raw_hdr = json.dumps(header, separators=(",", ":")).encode()
    raw_hdr += b" " * ((-len(raw_hdr)) % 8)
    prefix = struct.pack("<Q", len(raw_hdr)) + raw_hdr

    digest = hashlib.sha256()
    tensor_hashes: dict[str, str] = {}
    partial = path.with_suffix(".partial")
    with partial.open("wb") as out:
        out.write(prefix)
        digest.update(prefix)
        for name, mv in prepared:
            th = hashlib.sha256()
            chunk_sz = 8 << 20
            for i in range(0, len(mv), chunk_sz):
                blk = mv[i : i + chunk_sz]
                out.write(blk)
                digest.update(blk)
                th.update(blk)
            tensor_hashes[name] = th.hexdigest()
        out.flush()
        os.fsync(out.fileno())
    partial.replace(path)
    local_header(path)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest(), tensors=tensor_hashes)


def write_streaming_engram_shard(
    path: Path, tensor_name: str, rows: int, row_bytes: int, chunk_iter
) -> dict:
    """Stream-write a single U8 [rows, row_bytes] Host Engram safetensors shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nbytes = rows * row_bytes
    header = {
        "__metadata__": {"format": "orinfer-a2-physical-v1"},
        tensor_name: dict(dtype="U8", shape=[rows, row_bytes], data_offsets=[0, nbytes]),
    }
    raw_hdr = json.dumps(header, separators=(",", ":")).encode()
    raw_hdr += b" " * ((-len(raw_hdr)) % 8)
    prefix = struct.pack("<Q", len(raw_hdr)) + raw_hdr

    digest = hashlib.sha256()
    th = hashlib.sha256()
    written = 0
    partial = path.with_suffix(".partial")
    with partial.open("wb") as out:
        out.write(prefix)
        digest.update(prefix)
        for blk in chunk_iter:
            out.write(blk)
            digest.update(blk)
            th.update(blk)
            written += len(blk)
        if written != nbytes:
            raise ValueError(f"Engram shard {tensor_name} wrote {written} != {nbytes} bytes")
        out.flush()
        os.fsync(out.fileno())
    partial.replace(path)
    local_header(path)
    return dict(
        bytes=path.stat().st_size,
        sha256=digest.hexdigest(),
        tensors={tensor_name: th.hexdigest()},
    )


def close_checkpoint_shard(ckpt: Checkpoint, filename: str) -> None:
    """Close an open safetensors file descriptor in Checkpoint so unlink reclaims disk immediately."""
    fd = ckpt.files.pop(filename, None)
    if fd is not None:
        os.close(fd)
    ckpt.headers.pop(filename, None)
    ckpt.signatures.pop(filename, None)


def _hf_resolve_url(repo_id: str, filename: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"


def _hf_auth_headers(token: str | None) -> dict[str, str]:
    headers = {"User-Agent": "orinfer-colab-quantizer/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_http_range(
    url: str, start: int, end_inclusive: int, headers: dict[str, str], retries: int = 8
) -> bytes:
    """Fetch an exact inclusive byte range via HTTP with exponential backoff retry."""
    expected = end_inclusive - start + 1
    req_headers = dict(headers)
    req_headers["Range"] = f"bytes={start}-{end_inclusive}"
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != expected:
                raise EOFError(f"Range {start}-{end_inclusive}: got {len(data)} != {expected}")
            return data
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0 * (2**attempt), 30.0))
    raise RuntimeError(
        f"HTTP Range failed after {retries} retries ({url} {start}-{end_inclusive}): {last_err}"
    )


def fetch_remote_safetensors_header(
    repo_id: str, filename: str, token: str | None
) -> tuple[int, dict]:
    """Read a remote HuggingFace safetensors header via two tiny HTTP Range requests."""
    url = _hf_resolve_url(repo_id, filename)
    headers = _hf_auth_headers(token)
    hlen = struct.unpack("<Q", fetch_http_range(url, 0, 7, headers))[0]
    raw = fetch_http_range(url, 8, 8 + hlen - 1, headers)
    return 8 + hlen, json.loads(raw.decode("utf-8"))


def fetch_base_constants(
    base_repo: str, model: dict, base_index: dict, token: str | None, out_path: Path
) -> dict[str, tuple[str, list[int], bytes]]:
    """Fetch only the immutable mathematical constant tensors referenced by model.json via Range."""
    if out_path.exists():
        meta = json.loads(out_path.with_suffix(".json").read_text())
        raw_blob = out_path.read_bytes()
        out = {}
        for name, info in meta.items():
            s, e = info["slice"]
            out[name] = (info["dtype"], info["shape"], raw_blob[s:e])
        return out

    needed: dict[str, tuple[str, list[int]]] = {}
    for rank in model["ranks"]:
        for buf in rank["buffers"]:
            pt = buf.get("prepared_tensor")
            if pt and is_allowed_constant_tensor(pt["name"]):
                needed[pt["name"]] = (pt["dtype"], list(pt["shape"]))

    by_shard: dict[str, list[str]] = {}
    for name in sorted(needed):
        shard = base_index["weight_map"][name]
        by_shard.setdefault(shard, []).append(name)

    headers = _hf_auth_headers(token)
    out: dict[str, tuple[str, list[int], bytes]] = {}
    meta: dict[str, dict] = {}
    blobs = bytearray()
    for shard, names in sorted(by_shard.items()):
        base_off, hdr = fetch_remote_safetensors_header(base_repo, shard, token)
        url = _hf_resolve_url(base_repo, shard)
        for name in names:
            info = hdr[name]
            b0, b1 = info["data_offsets"]
            raw = fetch_http_range(url, base_off + b0, base_off + b1 - 1, headers)
            dt, sh = needed[name]
            if info["dtype"] != dt or info["shape"] != sh:
                raise ValueError(f"Constant {name} mismatch: {info} vs {(dt, sh)}")
            pos0 = len(blobs)
            blobs.extend(raw)
            meta[name] = dict(dtype=dt, shape=sh, shard=shard, slice=[pos0, len(blobs)])
            out[name] = (dt, sh, raw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(blobs))
    atomic_json(out_path.with_suffix(".json"), meta)
    print(f"Fetched {len(out)} immutable constants ({len(blobs):,} B) from {base_repo}", flush=True)
    return out


class HFReleaseUploader:
    """Resumable batch committer to HuggingFace Hub with automatic retry."""

    def __init__(
        self, repo_id: str, work_dir: Path, token: str | None = None, dry_run: bool = False
    ):
        self.repo_id = repo_id
        self.work_dir = Path(work_dir)
        self.token = token
        self.dry_run = dry_run
        self.state_path = self.work_dir / "state.json"
        if not dry_run:
            from huggingface_hub import HfApi

            self.api = HfApi(token=token)
        else:
            self.api = None

    def load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        if not self.dry_run:
            from huggingface_hub import hf_hub_download

            try:
                files = set(self.api.list_repo_files(self.repo_id, repo_type="model"))
                if "_work/state.json" in files:
                    dl = hf_hub_download(
                        self.repo_id,
                        "_work/state.json",
                        token=self.token,
                        local_dir=str(self.work_dir / "resume_dl"),
                    )
                    state = json.loads(Path(dl).read_text())
                    atomic_json(self.state_path, state)
                    print(
                        f"Resumed HF state: {len(state.get('manifest_files', {}))} shards already uploaded",
                        flush=True,
                    )
                    return state
            except Exception as exc:
                print(f"Note: starting fresh HF state ({exc})", flush=True)
        return dict(
            schema_version=1,
            manifest_files={},
            weight_map={},
            tensor_meta={},
            engram_stats=dict(err=0.0, energy=0.0),
            engram_layers_done=[],
            audit=None,
            completed_layer_groups=[],
            completed_w8_layers=[],
            ep8_perms={},
            routing_counts={},
            sq_active=dict(q=0, attn=0, shw=0, ffn=0),
            layer_stats={},
        )

    def download_work_file(self, rel_work_path: str, local_dest: Path) -> bool:
        if local_dest.exists():
            return True
        if self.dry_run:
            return False
        from huggingface_hub import hf_hub_download

        try:
            files = set(self.api.list_repo_files(self.repo_id, repo_type="model"))
            if rel_work_path not in files:
                return False
            dl = hf_hub_download(
                self.repo_id,
                rel_work_path,
                token=self.token,
                local_dir=str(self.work_dir / "resume_dl"),
            )
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(dl, local_dest)
            shutil.rmtree(self.work_dir / "resume_dl", ignore_errors=True)
            return True
        except Exception:
            return False

    def commit_batch(
        self,
        add_files: dict[str, Path],
        state: dict | None,
        message: str,
        *,
        delete_paths: list[str] | None = None,
        include_state: bool = True,
    ) -> None:
        if state is not None:
            atomic_json(self.state_path, state)
        if self.dry_run:
            print(f"[DRY-RUN] commit '{message}': +{len(add_files)} files", flush=True)
            return

        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        ops = [
            CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path))
            for repo_path, local_path in sorted(add_files.items())
        ]
        if include_state and state is not None:
            ops.append(
                CommitOperationAdd(
                    path_in_repo="_work/state.json", path_or_fileobj=str(self.state_path)
                )
            )
        if delete_paths:
            existing = set(self.api.list_repo_files(self.repo_id, repo_type="model"))
            for dp in delete_paths:
                if dp.endswith("/"):
                    for ef in sorted(existing):
                        if ef.startswith(dp):
                            ops.append(CommitOperationDelete(path_in_repo=ef))
                elif dp in existing:
                    ops.append(CommitOperationDelete(path_in_repo=dp))

        t0 = time.monotonic()
        total_bytes = sum(p.stat().st_size for p in add_files.values())
        last_err = None
        for attempt in range(6):
            try:
                self.api.create_commit(
                    repo_id=self.repo_id,
                    repo_type="model",
                    operations=ops,
                    commit_message=message,
                )
                dt = max(time.monotonic() - t0, 1e-3)
                print(
                    f"[HF] Committed '{message}' ({len(add_files)} files, "
                    f"{total_bytes / (1 << 30):.2f} GiB in {dt:.1f}s = "
                    f"{(total_bytes / (1 << 20)) / dt:.0f} MiB/s)",
                    flush=True,
                )
                return
            except Exception as exc:
                last_err = exc
                wait_s = min(10.0 * (2**attempt), 180.0)
                print(
                    f"[HF] Commit retry {attempt + 1}/6 after error: {exc} (wait {wait_s:.0f}s)",
                    flush=True,
                )
                time.sleep(wait_s)
        raise RuntimeError(f"HF commit failed for '{message}': {last_err}")


def _record_shard(
    state: dict,
    rel_path: str,
    record: dict,
    tensors_meta: list[tuple[str, str, list[int], int]],
) -> None:
    state["manifest_files"][rel_path] = record
    for name, dtype, shape, nbytes in tensors_meta:
        state["weight_map"][name] = rel_path
        state["tensor_meta"][name] = dict(dtype=dtype, shape=list(shape), bytes=int(nbytes))


def _download_source_file(
    source_repo: str, filename: str, official_dir: Path, token: str | None
) -> Path:
    dest = official_dir / filename
    if dest.exists():
        return dest
    from huggingface_hub import hf_hub_download

    last_err = None
    for attempt in range(6):
        try:
            hf_hub_download(
                repo_id=source_repo,
                filename=filename,
                local_dir=str(official_dir),
                token=token,
            )
            return dest
        except Exception as exc:
            last_err = exc
            wait_s = min(5.0 * (2**attempt), 120.0)
            print(
                f"[DL] Retry {attempt + 1}/6 for {filename}: {exc} (wait {wait_s:.0f}s)", flush=True
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {source_repo}/{filename}: {last_err}")


def _cleanup_hf_local_cache(official_dir: Path) -> None:
    cache_dir = official_dir / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)


def _ram_avail_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return -1.0


def _purge_xet_caches(work_dir: Path, official_dir: Path) -> None:
    """Safely prune HF/Xet caches when no background prefetch is active."""
    _cleanup_hf_local_cache(official_dir)
    for d in (
        work_dir / "hf_cache",
        Path.home() / ".cache" / "huggingface" / "xet",
    ):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. Phase 0: Bootstrap & Engram Hash Precomputation
# ---------------------------------------------------------------------------


def bootstrap_environment(
    *,
    source_repo: str,
    base_repo: str,
    exec_url: str,
    work_dir: Path,
    token: str | None,
) -> tuple[Path, Path, Path, dict, dict]:
    """Download v0.5.1 execution package, 1017 metadata, and 1214 metadata + small shards."""
    official_dir = work_dir / "official_1214"
    base_meta_dir = work_dir / "base_1017"
    exec_root = work_dir / "base_exec"
    for d in (official_dir, base_meta_dir, exec_root):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Download & unpack v0.5.1 compact 512K execution package (~25 MB).
    pkg_dirs = [p for p in exec_root.iterdir() if p.is_dir() and (p / "package.json").is_file()]
    if pkg_dirs:
        base_exec_dir = pkg_dirs[0]
    else:
        tar_path = work_dir / "v051_exec.tar.xz"
        if not tar_path.exists():
            print(f"[Phase 0] Downloading v0.5.1 execution archive from {exec_url}...", flush=True)
            req = urllib.request.Request(exec_url, headers={"User-Agent": "orinfer-colab/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, tar_path.open("wb") as out:
                shutil.copyfileobj(resp, out)
        with tarfile.open(tar_path, "r:xz") as tar:
            tar.extractall(exec_root)
        tar_path.unlink(missing_ok=True)
        pkg_dirs = [p for p in exec_root.iterdir() if p.is_dir() and (p / "package.json").is_file()]
        if not pkg_dirs:
            raise FileNotFoundError(
                "No valid execution package directory found inside v0.5.1 archive"
            )
        base_exec_dir = pkg_dirs[0]

    # 2. Download tiny 1017 Ascend release metadata (< 2 MB total).
    for fname in (
        "config.json",
        "generation_config.json",
        "cache/model.json",
        "release-manifest.json",
        "model.safetensors.index.json",
    ):
        _download_source_file(base_repo, fname, base_meta_dir, token)
    _cleanup_hf_local_cache(base_meta_dir)

    # 3. Download 1214 metadata & inference code + small non-layer shards (~10 GiB).
    meta_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "LICENSE",
        "README.md",
        "model.safetensors.index.json",
        "inference/config.json",
        "inference/model.py",
        "inference/engram.py",
        "inference/image_processor.py",
        "inference/vision.py",
        "inference/kernel.py",
    ]
    for fname in meta_files:
        _download_source_file(source_repo, fname, official_dir, token)

    small_shards = [
        "model-00001-of-00048.safetensors",
        "model-00002-of-00048.safetensors",
        "model-00043-of-00048.safetensors",
        "model-00044-of-00048.safetensors",
        "model-00045-of-00048.safetensors",
        "model-00046-of-00048.safetensors",
    ]
    print(
        f"[Phase 0] Downloading {len(small_shards)} small 1214 non-layer shards (~10 GiB)...",
        flush=True,
    )
    for sh in small_shards:
        _download_source_file(source_repo, sh, official_dir, token)
    _cleanup_hf_local_cache(official_dir)

    base_model_plan = decode_shared_json(json.loads((base_exec_dir / "model.json").read_text()))
    base_index = json.loads((base_meta_dir / "model.safetensors.index.json").read_text())
    return official_dir, base_meta_dir, base_exec_dir, base_model_plan, base_index


def precompute_engram_hashes(
    official_dir: Path, corpus_seqs: list[dict], seq_len: int, dev: str
) -> tuple[object, object, object, list]:
    """Load official 1214 model module and precompute exact Engram n-gram hash indices."""
    import torch
    from transformers import AutoTokenizer

    official = load_official_module(official_dir)
    cfg = official.ModelArgs(**json.loads((official_dir / "inference/config.json").read_text()))
    cfg.max_batch_size, cfg.max_seq_len = 1, seq_len + 1
    cfg.dspark_block_size, cfg.n_mtp_layers, cfg.vision_n_layers, cfg.temperature = 0, 0, 0, 0

    tokenizer = AutoTokenizer.from_pretrained(official_dir, local_files_only=True)
    engram_layout = official.EngramLayout.from_args(cfg)
    eh = official.NgramHashState(cfg, engram_layout, tokenizer).to(dev)
    hashes = []
    with torch.inference_mode():
        for s in corpus_seqs:
            toks = s["tokens"][:seq_len]
            ids = torch.tensor([toks], dtype=torch.long, device=dev)
            hashes.append(eh(ids, 0, None).cpu())
    del eh
    return official, cfg, engram_layout, hashes


# ---------------------------------------------------------------------------
# 4. Phase 1: Host Engram Streaming (96 Shards + Calibration Row Extraction)
# ---------------------------------------------------------------------------


def _decode_fp8_block32(w_raw: np.ndarray, s_raw: np.ndarray) -> np.ndarray:
    """Decode F8_E4M3 [M, K] + F8_E8M0 [M/32, K/32] into FP32 [M, K]."""
    w = FP8_VALUES[w_raw]
    s = decode_scale(s_raw)
    s_rep = np.repeat(np.repeat(s, 32, axis=0), 32, axis=1)
    return w * s_rep[: w.shape[0], : w.shape[1]]


def _extract_engram_calib_local(
    shard_path: Path,
    layer_id: int,
    unique_ids: np.ndarray,
    out_npz: Path,
    n_threads: int = 8,
) -> None:
    """Extract unique calibration lookup rows + q/k/wkv sequentially from a local Engram shard."""
    del n_threads  # Sequential chunk scan saturates disk without random IOPS thrashing.
    base, hdr = local_header(shard_path)
    prefix = f"layers.{layer_id}.engram"
    w_meta = hdr[f"{prefix}.embed.weight"]
    s_meta = hdr[f"{prefix}.embed.scale"]
    total_rows, w_cols = int(w_meta["shape"][0]), int(w_meta["shape"][1])
    s_cols = int(s_meta["shape"][1])
    w_base = base + int(w_meta["data_offsets"][0])
    s_base = base + int(s_meta["data_offsets"][0])

    n_u = len(unique_ids)
    w_buf = np.empty((n_u, w_cols), dtype=np.uint8)
    s_buf = np.empty((n_u, s_cols), dtype=np.uint8)
    fd = os.open(shard_path, os.O_RDONLY)
    try:
        blk_rows = 131072  # 32 MiB sequential weight read + 1 MiB scale read
        for r0 in range(0, total_rows, blk_rows):
            n_r = min(blk_rows, total_rows - r0)
            r1 = r0 + n_r
            lo = int(np.searchsorted(unique_ids, r0, side="left"))
            hi = int(np.searchsorted(unique_ids, r1, side="left"))
            if hi <= lo:
                continue
            w_raw = os.pread(fd, n_r * w_cols, w_base + r0 * w_cols)
            s_raw = os.pread(fd, n_r * s_cols, s_base + r0 * s_cols)
            w_arr = np.frombuffer(w_raw, dtype=np.uint8).reshape(n_r, w_cols)
            s_arr = np.frombuffer(s_raw, dtype=np.uint8).reshape(n_r, s_cols)
            rel_idx = unique_ids[lo:hi] - r0
            w_buf[lo:hi] = w_arr[rel_idx]
            s_buf[lo:hi] = s_arr[rel_idx]

        def _read_tensor(name: str, np_dt):
            info = hdr[name]
            b0, b1 = info["data_offsets"]
            raw = os.pread(fd, b1 - b0, base + b0)
            return np.frombuffer(raw, dtype=np_dt).reshape(info["shape"]).copy()

        q_u16 = _read_tensor(f"{prefix}.q_weight", "<u2")
        k_u16 = _read_tensor(f"{prefix}.k_weight", "<u2")
        q_f32 = (q_u16.astype(np.uint32) << 16).view(np.float32)
        k_f32 = (k_u16.astype(np.uint32) << 16).view(np.float32)
        wkv_fp8 = _read_tensor(f"{prefix}.wkv.weight", np.uint8)
        wkv_sc = _read_tensor(f"{prefix}.wkv.scale", np.uint8)
        wkv_bf16 = to_bf16_u16(_decode_fp8_block32(wkv_fp8, wkv_sc))
    finally:
        os.close(fd)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        unique_ids=unique_ids.astype(np.int64),
        w_fp8=w_buf,
        s_e8m0=s_buf,
        q_weight=q_f32.astype("<f4"),
        k_weight=k_f32.astype("<f4"),
        wkv_bf16=wkv_bf16.astype("<u2"),
    )


def run_phase1_engram(
    *,
    source_repo: str,
    official_dir: Path,
    base_exec_dir: Path,
    base_model_plan: dict,
    engram_hashes: list,
    work_dir: Path,
    uploader: HFReleaseUploader,
    state: dict,
    token: str | None,
    engram_batch_size: int = 6,
    dev: str = "cpu",
) -> None:
    """Stream-quantize all 96 Host Engram shards and extract calibration Engram caches."""
    layout = json.loads((base_exec_dir / base_model_plan["engram"]["file"]).read_text())
    cache_dir = work_dir / "native-cache"
    n_cpus = max(1, int(os.cpu_count() or 4))
    tl_mod = _get_tilelang_quant(dev)
    engram_q = EngramQuantizer(cache_dir, n_threads=n_cpus) if tl_mod is None else None

    def convert_engram_chunk(w_arr: np.ndarray, s_arr: np.ndarray):
        if tl_mod is not None:
            return tl_mod.engram_fp8_to_i8_tilelang(w_arr, s_arr, FP8_VALUES, device=dev)
        assert engram_q is not None
        return engram_q.convert_chunk(w_arr, s_arr, n_threads=n_cpus)

    staging = work_dir / "engram_staging"
    staging.mkdir(parents=True, exist_ok=True)
    calib_dir = work_dir / "engram_calib"
    calib_dir.mkdir(parents=True, exist_ok=True)

    engram_shard_map = {
        1: "model-00047-of-00048.safetensors",
        14: "model-00048-of-00048.safetensors",
    }

    for l_idx, layer_info in enumerate(layout["layers"]):
        el = int(layer_info["layer"])
        prefix = f"layers.{el}.engram.embed"
        src_shard_name = engram_shard_map[el]
        calib_npz = calib_dir / f"L{el:02d}.npz"
        work_calib_rel = f"_work/engram_calib_L{el:02d}.npz"

        # Compute full list of 48 shard jobs for this Engram layer.
        shard_jobs = []
        first = 0
        part_idx = 0
        for head, head_rows in enumerate(layer_info["primes"]):
            half = (head_rows + 1) // 2
            for part, begin in enumerate(range(0, head_rows, half)):
                count = min(half, head_rows - begin)
                rel_path = f"weights/host/layer-{el:02}/head-{head:02}-part-{part:02}.safetensors"
                tname = f"{prefix}.records.part{part_idx:04}"
                shard_jobs.append((part_idx, first + begin, count, rel_path, tname))
                part_idx += 1
            first += head_rows
        if first != int(layer_info["rows"]):
            raise ValueError(f"Engram primes sum {first} != {layer_info['rows']} on L{el}")

        pending = [j for j in shard_jobs if j[3] not in state["manifest_files"]]
        has_calib = uploader.download_work_file(work_calib_rel, calib_npz)
        if not pending and has_calib:
            print(
                f"[Phase 1] Engram L{el:02d}: all 48 shards + calib cache already done; skipping.",
                flush=True,
            )
            continue

        # Collect sorted unique calibration row IDs needed by all 256 sequences for layer el.
        all_ids = np.concatenate(
            [
                engram_hashes[b][0, :, l_idx, :].numpy().reshape(-1)
                for b in range(len(engram_hashes))
            ]
        )
        unique_ids = np.unique(all_ids.astype(np.int64))
        engram_backend = "TileLang CUDA" if tl_mod is not None else f"C11 OpenMP ({n_cpus}t)"
        print(
            f"[Phase 1] Engram L{el:02d}: {len(pending)}/48 shards pending, "
            f"{len(unique_ids):,} unique calib rows ({engram_backend})",
            flush=True,
        )

        existing_src = official_dir / src_shard_name
        free_bytes = shutil.disk_usage(work_dir).free
        use_local = existing_src.is_file() or (free_bytes >= ENGRAM_LOCAL_DISK_THRESHOLD_BYTES)
        print(
            f"[Phase 1] Free disk={free_bytes / (1 << 30):.1f} GiB "
            f"(cached={existing_src.is_file()}) -> "
            f"{'fast local single-pass' if use_local else 'HTTP-Range streaming'} for {src_shard_name}",
            flush=True,
        )

        if use_local:
            t_dl = time.monotonic()
            src_path = _download_source_file(source_repo, src_shard_name, official_dir, token)
            _cleanup_hf_local_cache(official_dir)
            print(
                f"[Phase 1] Ready {src_shard_name} in {time.monotonic() - t_dl:.1f}s",
                flush=True,
            )

            try:
                base_off, hdr = local_header(src_path)
                w_meta, s_meta = hdr[f"{prefix}.weight"], hdr[f"{prefix}.scale"]
                width = int(w_meta["shape"][1])
                groups = width // 32
                row_bytes = width + groups * 4
                w_base = base_off + int(w_meta["data_offsets"][0])
                s_base = base_off + int(s_meta["data_offsets"][0])

                need_calib = not calib_npz.exists()
                calib_w = np.empty((len(unique_ids), width), dtype=np.uint8) if need_calib else None
                calib_s = (
                    np.empty((len(unique_ids), groups), dtype=np.uint8) if need_calib else None
                )
                iter_jobs = shard_jobs if need_calib else pending
                pending_set = {j[3] for j in pending}

                fd = os.open(src_path, os.O_RDONLY)
                try:
                    batch_add: dict[str, Path] = {}
                    batch_parts: list[int] = []
                    done_written = 0
                    t_b = time.monotonic()
                    for part_idx, row_start, count, rel_path, tname in iter_jobs:
                        do_write = rel_path in pending_set
                        out_file = staging / rel_path
                        shard_err = 0.0
                        shard_en = 0.0

                        def _gen(rs=row_start, cnt=count, emit=do_write):
                            nonlocal shard_err, shard_en
                            blk_rows = 131072  # 32 MiB sequential read + optimal GPU batch
                            for off in range(0, cnt, blk_rows):
                                n_r = min(blk_rows, cnt - off)
                                r0 = rs + off
                                r1 = r0 + n_r
                                w_raw = os.pread(fd, n_r * width, w_base + r0 * width)
                                s_raw = os.pread(fd, n_r * groups, s_base + r0 * groups)
                                w_arr = np.frombuffer(w_raw, dtype=np.uint8).reshape(n_r, width)
                                s_arr = np.frombuffer(s_raw, dtype=np.uint8).reshape(n_r, groups)
                                if need_calib:
                                    lo = int(np.searchsorted(unique_ids, r0, side="left"))
                                    hi = int(np.searchsorted(unique_ids, r1, side="left"))
                                    if hi > lo:
                                        rel_idx = unique_ids[lo:hi] - r0
                                        calib_w[lo:hi] = w_arr[rel_idx]
                                        calib_s[lo:hi] = s_arr[rel_idx]
                                if emit:
                                    recs, err, en = convert_engram_chunk(w_arr, s_arr)
                                    shard_err += err
                                    shard_en += en
                                    yield memoryview(recs).cast("B")

                        if do_write:
                            rec = write_streaming_engram_shard(
                                out_file, tname, count, row_bytes, _gen()
                            )
                            state["engram_stats"]["err"] += shard_err
                            state["engram_stats"]["energy"] += shard_en
                            _record_shard(
                                state,
                                rel_path,
                                rec,
                                [(tname, "U8", [count, row_bytes], count * row_bytes)],
                            )
                            batch_add[rel_path] = out_file
                            batch_parts.append(part_idx)
                            done_written += 1
                            if len(batch_add) >= engram_batch_size:
                                print(
                                    f"[Phase 1] Converted L{el:02d} batch {done_written}/{len(pending)} "
                                    f"({len(batch_add)} shards in {time.monotonic() - t_b:.1f}s), uploading...",
                                    flush=True,
                                )
                                uploader.commit_batch(
                                    batch_add,
                                    state,
                                    f"feat(engram): add L{el:02d} host shards {batch_parts[0]:02d}-{batch_parts[-1]:02d}",
                                )
                                for p in batch_add.values():
                                    p.unlink(missing_ok=True)
                                batch_add.clear()
                                batch_parts.clear()
                                t_b = time.monotonic()
                        else:
                            for _ in _gen():
                                pass

                    if batch_add:
                        print(
                            f"[Phase 1] Converted L{el:02d} batch {done_written}/{len(pending)} "
                            f"({len(batch_add)} shards in {time.monotonic() - t_b:.1f}s), uploading...",
                            flush=True,
                        )
                        uploader.commit_batch(
                            batch_add,
                            state,
                            f"feat(engram): add L{el:02d} host shards {batch_parts[0]:02d}-{batch_parts[-1]:02d}",
                        )
                        for p in batch_add.values():
                            p.unlink(missing_ok=True)

                    if need_calib:
                        t_c = time.monotonic()

                        def _read_small(name: str, np_dt):
                            info = hdr[name]
                            b0, b1 = info["data_offsets"]
                            raw = os.pread(fd, b1 - b0, base_off + b0)
                            return np.frombuffer(raw, dtype=np_dt).reshape(info["shape"]).copy()

                        epfx = f"layers.{el}.engram"
                        q_f32 = (
                            _read_small(f"{epfx}.q_weight", "<u2").astype(np.uint32) << 16
                        ).view(np.float32)
                        k_f32 = (
                            _read_small(f"{epfx}.k_weight", "<u2").astype(np.uint32) << 16
                        ).view(np.float32)
                        wkv_bf16 = to_bf16_u16(
                            _decode_fp8_block32(
                                _read_small(f"{epfx}.wkv.weight", np.uint8),
                                _read_small(f"{epfx}.wkv.scale", np.uint8),
                            )
                        )
                        calib_npz.parent.mkdir(parents=True, exist_ok=True)
                        np.savez(
                            calib_npz,
                            unique_ids=unique_ids.astype(np.int64),
                            w_fp8=calib_w,
                            s_e8m0=calib_s,
                            q_weight=q_f32.astype("<f4"),
                            k_weight=k_f32.astype("<f4"),
                            wkv_bf16=wkv_bf16.astype("<u2"),
                        )
                        print(
                            f"[Phase 1] Saved L{el:02d} calib cache "
                            f"({calib_npz.stat().st_size / (1 << 20):.1f} MiB) in {time.monotonic() - t_c:.1f}s",
                            flush=True,
                        )
                        uploader.commit_batch(
                            {work_calib_rel: calib_npz},
                            state,
                            f"chore(work): cache L{el:02d} engram calibration rows",
                        )
                finally:
                    os.close(fd)
            finally:
                src_path.unlink(missing_ok=True)
                _cleanup_hf_local_cache(official_dir)
        else:
            # Low-disk HTTP-Range streaming fallback (< 25 GiB peak disk!).
            url = _hf_resolve_url(source_repo, src_shard_name)
            headers = _hf_auth_headers(token)
            base_off, hdr = fetch_remote_safetensors_header(source_repo, src_shard_name, token)
            w_meta, s_meta = hdr[f"{prefix}.weight"], hdr[f"{prefix}.scale"]
            width = int(w_meta["shape"][1])
            groups = width // 32
            row_bytes = width + groups * 4
            w_base = base_off + int(w_meta["data_offsets"][0])
            s_base = base_off + int(s_meta["data_offsets"][0])

            need_calib = not calib_npz.exists()
            calib_w = np.empty((len(unique_ids), width), dtype=np.uint8) if need_calib else None
            calib_s = np.empty((len(unique_ids), groups), dtype=np.uint8) if need_calib else None
            # If calib is missing, iterate ALL 48 shards to capture every unique row while uploading pending ones.
            iter_jobs = shard_jobs if need_calib else pending
            pending_set = {j[3] for j in pending}

            batch_add: dict[str, Path] = {}
            batch_parts: list[int] = []
            for part_idx, row_start, count, rel_path, tname in iter_jobs:
                do_write = rel_path in pending_set
                out_file = staging / rel_path
                shard_err = 0.0
                shard_en = 0.0

                def _range_gen(rs=row_start, cnt=count, emit=do_write):
                    nonlocal shard_err, shard_en
                    blk_rows = 131072  # 32 MiB weight + 1 MiB scale per HTTP Range request
                    for off in range(0, cnt, blk_rows):
                        n_r = min(blk_rows, cnt - off)
                        r0 = rs + off
                        r1 = r0 + n_r
                        w_raw = fetch_http_range(
                            url, w_base + r0 * width, w_base + r1 * width - 1, headers
                        )
                        s_raw = fetch_http_range(
                            url, s_base + r0 * groups, s_base + r1 * groups - 1, headers
                        )
                        w_arr = np.frombuffer(w_raw, dtype=np.uint8).reshape(n_r, width)
                        s_arr = np.frombuffer(s_raw, dtype=np.uint8).reshape(n_r, groups)
                        if need_calib:
                            lo = int(np.searchsorted(unique_ids, r0, side="left"))
                            hi = int(np.searchsorted(unique_ids, r1, side="left"))
                            if hi > lo:
                                rel_idx = unique_ids[lo:hi] - r0
                                calib_w[lo:hi] = w_arr[rel_idx]
                                calib_s[lo:hi] = s_arr[rel_idx]
                        if emit:
                            recs, err, en = convert_engram_chunk(w_arr, s_arr)
                            shard_err += err
                            shard_en += en
                            yield memoryview(recs).cast("B")

                if do_write:
                    rec = write_streaming_engram_shard(
                        out_file, tname, count, row_bytes, _range_gen()
                    )
                    state["engram_stats"]["err"] += shard_err
                    state["engram_stats"]["energy"] += shard_en
                    _record_shard(
                        state, rel_path, rec, [(tname, "U8", [count, row_bytes], count * row_bytes)]
                    )
                    batch_add[rel_path] = out_file
                    batch_parts.append(part_idx)
                    if len(batch_add) >= engram_batch_size:
                        uploader.commit_batch(
                            batch_add,
                            state,
                            f"feat(engram): add L{el:02d} host shards {batch_parts[0]:02d}-{batch_parts[-1]:02d}",
                        )
                        for p in batch_add.values():
                            p.unlink(missing_ok=True)
                        batch_add.clear()
                        batch_parts.clear()
                else:
                    for _ in _range_gen():
                        pass

            if batch_add:
                uploader.commit_batch(
                    batch_add,
                    state,
                    f"feat(engram): add L{el:02d} host shards {batch_parts[0]:02d}-{batch_parts[-1]:02d}",
                )
                for p in batch_add.values():
                    p.unlink(missing_ok=True)

            if need_calib:

                def _fetch_small(name: str, np_dt):
                    info = hdr[name]
                    b0, b1 = info["data_offsets"]
                    raw = fetch_http_range(url, base_off + b0, base_off + b1 - 1, headers)
                    return np.frombuffer(raw, dtype=np_dt).reshape(info["shape"]).copy()

                epfx = f"layers.{el}.engram"
                q_f32 = (_fetch_small(f"{epfx}.q_weight", "<u2").astype(np.uint32) << 16).view(
                    np.float32
                )
                k_f32 = (_fetch_small(f"{epfx}.k_weight", "<u2").astype(np.uint32) << 16).view(
                    np.float32
                )
                wkv_bf16 = to_bf16_u16(
                    _decode_fp8_block32(
                        _fetch_small(f"{epfx}.wkv.weight", np.uint8),
                        _fetch_small(f"{epfx}.wkv.scale", np.uint8),
                    )
                )
                np.savez(
                    calib_npz,
                    unique_ids=unique_ids.astype(np.int64),
                    w_fp8=calib_w,
                    s_e8m0=calib_s,
                    q_weight=q_f32.astype("<f4"),
                    k_weight=k_f32.astype("<f4"),
                    wkv_bf16=wkv_bf16.astype("<u2"),
                )
                uploader.commit_batch(
                    {work_calib_rel: calib_npz},
                    state,
                    f"chore(work): cache L{el:02d} engram calibration rows",
                )

        if el not in state["engram_layers_done"]:
            state["engram_layers_done"].append(el)

    rel_l2 = (
        math.sqrt(state["engram_stats"]["err"] / state["engram_stats"]["energy"])
        if state["engram_stats"]["energy"] > 0.0
        else 0.0
    )
    print(f"[Phase 1] All 96 Host Engram shards complete (rel_l2={rel_l2:.6f})", flush=True)


# ---------------------------------------------------------------------------
# 5. Shared Forward Helpers (Single-GPU Memory-Efficient Reference Trajectory)
# ---------------------------------------------------------------------------


def _apply_engram_from_cache(
    calib_npz: Path,
    cfg,
    dev: str,
    engram_hashes: list,
    h_list: list,
    l_idx: int,
    seq_len: int,
) -> float:
    """Apply exact official Engram layer using pre-extracted calibration rows."""
    import torch

    t0 = time.monotonic()
    with np.load(calib_npz) as data:
        unique_ids = data["unique_ids"]
        w_fp8 = data["w_fp8"]
        s_e8m0 = data["s_e8m0"]
        ew_prod = torch.from_numpy(data["q_weight"]).to(dev) * torch.from_numpy(
            data["k_weight"]
        ).to(dev)
        ewkv = torch.from_numpy(data["wkv_bf16"]).view(torch.bfloat16).to(dev)

    for b in range(len(h_list)):
        idx = engram_hashes[b][0, :, l_idx, :].numpy()
        pos = np.searchsorted(unique_ids, idx)
        if not np.array_equal(unique_ids[pos], idx):
            raise RuntimeError("Engram calibration cache missed a corpus hash index")
        vals = FP8_VALUES[w_fp8[pos]] * np.repeat(decode_scale(s_e8m0[pos]), 32, axis=-1)
        flat = torch.from_numpy(vals).to(device=dev, dtype=torch.bfloat16).reshape(1, seq_len, -1)
        kv = linear_official(flat, ewkv, quantized=True)
        key, val = kv.split([cfg.hc_mult * cfg.dim, cfg.dim], dim=-1)
        key = key.float().unflatten(-1, (cfg.hc_mult, cfg.dim))
        hb = h_list[b].to(dev).float()
        rstd = torch.rsqrt(hb.square().mean(-1) + cfg.norm_eps) * torch.rsqrt(
            key.square().mean(-1) + cfg.norm_eps
        )
        dot = (hb * ew_prod * key).sum(-1) * rstd * (cfg.dim**-0.5)
        mag = dot.abs().clamp_min(1e-6).sqrt()
        gate = torch.sigmoid(torch.where(dot < 0, -mag, mag))
        h_list[b] = (hb + gate.unsqueeze(-1) * val.float().unsqueeze(-2)).to(torch.bfloat16).cpu()
    return time.monotonic() - t0


def _load_layer_weights_dev(
    ckpt: Checkpoint, prefix: str, dev: str, *, ratio: int, is_kv_src: bool, is_idx_src: bool
):
    import torch

    def read_t(name: str, dtype):
        arr = ckpt.matrix(name) if name.endswith(".weight") else ckpt.read(name)
        return torch.from_numpy(np.array(arr, copy=True)).to(device=dev, dtype=dtype)

    ld = {
        "hc_attn_fn": read_t(f"{prefix}.hc_attn_fn", torch.float32),
        "hc_attn_scale": read_t(f"{prefix}.hc_attn_scale", torch.float32),
        "hc_attn_base": read_t(f"{prefix}.hc_attn_base", torch.float32),
        "hc_ffn_fn": read_t(f"{prefix}.hc_ffn_fn", torch.float32),
        "hc_ffn_scale": read_t(f"{prefix}.hc_ffn_scale", torch.float32),
        "hc_ffn_base": read_t(f"{prefix}.hc_ffn_base", torch.float32),
        "attn_norm": read_t(f"{prefix}.attn_norm.weight", torch.bfloat16),
        "ffn_norm": read_t(f"{prefix}.ffn_norm.weight", torch.bfloat16),
        "wq_a": read_t(f"{prefix}.attn.wq_a.weight", torch.bfloat16),
        "q_norm": read_t(f"{prefix}.attn.q_norm.weight", torch.bfloat16),
        "wq_b": read_t(f"{prefix}.attn.wq_b.weight", torch.bfloat16),
        "wkv": read_t(f"{prefix}.attn.wkv.weight", torch.bfloat16),
        "kv_norm": read_t(f"{prefix}.attn.kv_norm.weight", torch.bfloat16),
        "attn_sink": read_t(f"{prefix}.attn.attn_sink", torch.float32),
        "wo_a": read_t(f"{prefix}.attn.wo_a.weight", torch.bfloat16),
        "wo_b": read_t(f"{prefix}.attn.wo_b.weight", torch.bfloat16),
        "gate_w": read_t(f"{prefix}.ffn.gate.weight", torch.float32),
        "gate_b": read_t(f"{prefix}.ffn.gate.bias", torch.float32),
        "sh_w1": read_t(f"{prefix}.ffn.shared_experts.w1.weight", torch.bfloat16),
        "sh_w2": read_t(f"{prefix}.ffn.shared_experts.w2.weight", torch.bfloat16),
        "sh_w3": read_t(f"{prefix}.ffn.shared_experts.w3.weight", torch.bfloat16),
    }
    if is_kv_src:
        ld["comp_norm"] = read_t(f"{prefix}.attn.compressor.norm.weight", torch.bfloat16)
        ld["comp_wkv"] = read_t(
            f"{prefix}.attn.compressor.wkv.weight",
            torch.float32 if ratio > 1 else torch.bfloat16,
        )
        if ratio > 1:
            ld["comp_wgate"] = read_t(f"{prefix}.attn.compressor.wgate.weight", torch.float32)
        ld["idx_wk"] = read_t(f"{prefix}.attn.indexer.wk.weight", torch.bfloat16)
        ld["idx_k_norm"] = read_t(f"{prefix}.attn.indexer.k_norm.weight", torch.bfloat16)
    if is_idx_src:
        ld["idx_wqb"] = read_t(f"{prefix}.attn.indexer.wq_b.weight", torch.bfloat16)
        ld["idx_wp"] = read_t(f"{prefix}.attn.indexer.weights_proj.weight", torch.bfloat16)
    return ld


def _run_attention_and_shared(
    *,
    official,
    cfg,
    dev: str,
    layer_id: int,
    ld: dict,
    h_list: list,
    pre_mix_list: list,
    shared_states: list,
    freqs_plain,
    freqs_comp,
    topk_win,
    seq_len: int,
    collect_sq: bool,
):
    """Run attention + shared experts + routing across all sequences, updating h_list in-place."""
    import torch
    import torch.nn.functional as F

    from orinfer_build.models.deepseek_v41 import reference as ref_mod

    n_seqs = len(h_list)
    n_tot = n_seqs * seq_len
    ratio = cfg.compress_ratios[layer_id]
    is_kv_src = layer_id in cfg.kv_source_layers
    is_idx_src = layer_id in cfg.index_source_layers
    is_cand_src = layer_id == cfg.candidate_source_layer
    uses_cand = 0 <= cfg.candidate_source_layer < layer_id
    freqs = freqs_comp if ratio else freqs_plain
    rd = cfg.rope_head_dim

    xa_max = torch.zeros(5120, dtype=torch.float32, device=dev) if collect_sq else None
    qr_max = torch.zeros(1280, dtype=torch.float32, device=dev) if collect_sq else None
    xf_max = torch.zeros(5120, dtype=torch.float32, device=dev) if collect_sq else None
    sh_m_max = torch.zeros(2304, dtype=torch.float32, device=dev) if collect_sq else None
    sh_u_max = torch.zeros(2304, dtype=torch.float32, device=dev) if collect_sq else None
    H_ffn = torch.zeros((5120, 5120), dtype=torch.float32, device=dev) if collect_sq else None

    probe_xa, probe_qr, probe_xf, probe_shm = [], [], [], []
    ffn_post_loc, ffn_comb_loc, shared_out_loc = [], [], []
    x_buf = np.empty((n_tot, 5120), dtype=np.uint16)
    idx_buf = np.empty((n_tot, cfg.n_activated_experts), dtype=np.int32)
    wt_buf = np.empty((n_tot, cfg.n_activated_experts), dtype=np.float32)

    for b in range(n_seqs):
        x = h_list[b].to(dev)
        pm = pre_mix_list[b].to(dev)
        res = x
        xf = x.flatten(2).float()
        rs = torch.rsqrt(xf.square().mean(-1, keepdim=True) + cfg.norm_eps)
        mix = F.linear(xf, ld["hc_attn_fn"]) * rs
        attn_pre, attn_post, attn_comb = ref_mod.hc_split_sinkhorn(
            mix,
            ld["hc_attn_scale"],
            ld["hc_attn_base"],
            cfg.hc_mult,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
        )
        xa = rms_norm(
            torch.sum(pm.unsqueeze(-1) * x.float(), dim=2).to(x.dtype),
            ld["attn_norm"],
            cfg.norm_eps,
        )
        xa0 = xa[0]
        if collect_sq:
            xa_max = torch.maximum(xa_max, xa0.float().abs().amax(dim=0))

        qr = rms_norm(linear_official(xa, ld["wq_a"], True), ld["q_norm"], cfg.norm_eps)
        qr0 = qr[0]
        if collect_sq:
            qr_max = torch.maximum(qr_max, qr0.float().abs().amax(dim=0))

        q = linear_official(qr, ld["wq_b"], True).unflatten(-1, (cfg.n_heads, cfg.head_dim))
        ref_mod.apply_rotary_emb(q[..., -rd:], freqs)
        kv = rms_norm(linear_official(xa, ld["wkv"], True), ld["kv_norm"], cfg.norm_eps)
        ref_mod.apply_rotary_emb(kv[..., -rd:], freqs)
        kv = quantize_activation_npu(kv, 32, fp4=False)
        topk_idxs = topk_win

        st = shared_states[b]
        if ratio:
            compress_len = seq_len // ratio
            latent = None
            if is_kv_src:
                if ratio == 1:
                    latent = rms_norm(
                        linear_official(xa, ld["comp_wkv"], False), ld["comp_norm"], cfg.norm_eps
                    )
                else:
                    xaf = xa.float()
                    ckv = F.linear(xaf, ld["comp_wkv"]).unflatten(1, (-1, ratio))
                    cscore = F.linear(xaf, ld["comp_wgate"]).unflatten(1, (-1, ratio))
                    latent = rms_norm(
                        (ckv * cscore.softmax(dim=2)).sum(dim=2).to(xa.dtype),
                        ld["comp_norm"],
                        cfg.norm_eps,
                    )
            if is_idx_src:
                if is_kv_src:
                    f_comp = freqs[: seq_len - seq_len % ratio : ratio]
                    ik = rms_norm(
                        linear_official(latent, ld["idx_wk"], False),
                        ld["idx_k_norm"],
                        cfg.norm_eps,
                    )
                    ref_mod.apply_rotary_emb(ik[..., -rd:], f_comp)
                    st["index_k"] = quantize_activation_npu(
                        ik, 32, fp4=True, e4m3_scale=False
                    ).cpu()
                iq = linear_official(qr, ld["idx_wqb"], True).unflatten(
                    -1, (cfg.index_n_heads, cfg.index_head_dim)
                )
                ref_mod.apply_rotary_emb(iq[..., -rd:], freqs)
                iq = quantize_activation_npu(iq, 32, fp4=True, e4m3_scale=False)
                ik_all = st["index_k"][:, :compress_len].to(dev)
                iweights = linear_official(xa, ld["idx_wp"], False) * (
                    (cfg.index_head_dim**-0.5) * (cfg.index_n_heads**-0.5)
                )
                iscore = torch.empty((1, seq_len, compress_len), dtype=torch.float32, device=dev)
                for s0 in range(0, seq_len, 256):
                    s1 = min(s0 + 256, seq_len)
                    sc = torch.einsum(
                        "bshd,btd->bsht", iq[:, s0:s1].float(), ik_all.float()
                    ).relu_()
                    iscore[:, s0:s1] = (sc * iweights[:, s0:s1].float().unsqueeze(-1)).sum(dim=2)
                clens = (torch.arange(1, seq_len + 1, device=dev) // ratio).unsqueeze(-1)
                iscore.masked_fill_(torch.arange(compress_len, device=dev) >= clens, -torch.inf)
                if is_cand_src:
                    st["candidates"] = official.select_candidate_blocks(
                        iscore, clens, cfg.candidate_topk_blocks, cfg.candidate_block_size
                    ).cpu()
                elif uses_cand:
                    iscore = iscore.masked_fill(~st["candidates"].to(dev), -torch.inf)
                tk = min(cfg.index_topk, compress_len)
                cidxs = iscore.topk(tk, dim=-1, sorted=False).indices.sort(dim=-1).values
                st["topk_idxs"] = torch.where(cidxs < clens, cidxs + seq_len, -1).int().cpu()
            if latent is not None:
                f_comp = freqs[: seq_len - seq_len % ratio : ratio]
                ref_mod.apply_rotary_emb(latent[..., -rd:], f_comp)
                st["compress_kv"] = quantize_activation_npu(
                    latent, 16, fp4=True, e4m3_scale=True
                ).cpu()
            kv = torch.cat([kv, st["compress_kv"][:, :compress_len].to(dev)], dim=1)
            topk_idxs = torch.cat([topk_idxs, st["topk_idxs"].to(dev)], dim=-1)

        o = sparse_attn_npu(q, kv, ld["attn_sink"], topk_idxs, cfg.head_dim**-0.5)
        ref_mod.apply_rotary_emb(o[..., -rd:], freqs, True)
        o = quantize_activation_npu(o.view(1, seq_len, cfg.o_groups, -1), 32, fp4=False)
        ao = linear_official(
            torch.einsum(
                "bsgd,grd->bsgr", o, ld["wo_a"].view(cfg.o_groups, cfg.o_lora_rank, -1)
            ).flatten(2),
            ld["wo_b"],
            True,
        )
        x = (
            attn_post.unsqueeze(-1) * ao.unsqueeze(-2)
            + torch.sum(attn_comb.unsqueeze(-1) * res.unsqueeze(-2), dim=2)
        ).to(x.dtype)
        # Update h_list in-place with post-attention residual to halve host RAM (~10.7 GB saved).
        h_list[b] = x.cpu()

        xf2 = x.flatten(2).float()
        rs2 = torch.rsqrt(xf2.square().mean(-1, keepdim=True) + cfg.norm_eps)
        mix2 = F.linear(xf2, ld["hc_ffn_fn"]) * rs2
        ffn_pre, ffn_post, ffn_comb = ref_mod.hc_split_sinkhorn(
            mix2,
            ld["hc_ffn_scale"],
            ld["hc_ffn_base"],
            cfg.hc_mult,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
        )
        pre_mix_list[b] = ffn_pre.cpu()
        ffn_post_loc.append(ffn_post.cpu())
        ffn_comb_loc.append(ffn_comb.cpu())

        xffn = rms_norm(
            torch.sum(attn_pre.unsqueeze(-1) * x.float(), dim=2).to(x.dtype),
            ld["ffn_norm"],
            cfg.norm_eps,
        )[0]
        xffn_f = xffn.float()
        if collect_sq:
            xf_max = torch.maximum(xf_max, xffn_f.abs().amax(dim=0))
            H_ffn.addmm_(xffn_f.T, xffn_f)

        sg = linear_official(xffn, ld["sh_w1"], True).float()
        su = linear_official(xffn, ld["sh_w3"], True).float()
        if collect_sq:
            sh_u_max = torch.maximum(sh_u_max, su.abs().amax(dim=0))
        if cfg.swiglu_limit > 0:
            su = torch.clamp(su, min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
            sg = torch.clamp(sg, max=cfg.swiglu_limit)
        sh_mid = (F.silu(sg) * su).to(torch.bfloat16)
        if collect_sq:
            sh_m_max = torch.maximum(sh_m_max, sh_mid.float().abs().amax(dim=0))
        shared_out_loc.append(linear_official(sh_mid, ld["sh_w2"], True).float().cpu())

        if collect_sq and b < 4:
            probe_xa.append(xa0.cpu())
            probe_qr.append(qr0.cpu())
            probe_xf.append(xffn.cpu())
            probe_shm.append(sh_mid.cpu())

        scores = F.linear(xffn_f, ld["gate_w"]) / cfg.gate_temp
        scores = F.softplus(scores).sqrt()
        idxs = (scores + ld["gate_b"]).topk(cfg.n_activated_experts, dim=-1)[1]
        wts = scores.gather(1, idxs)
        wts = (wts / (wts.sum(dim=-1, keepdim=True) + 1e-20)) * cfg.route_scale

        t0_i = b * seq_len
        t1_i = t0_i + seq_len
        x_buf[t0_i:t1_i] = xffn.cpu().view(torch.uint16).numpy()
        idx_buf[t0_i:t1_i] = idxs.cpu().numpy().astype(np.int32)
        wt_buf[t0_i:t1_i] = wts.cpu().numpy().astype(np.float32)

    return dict(
        x_buf=x_buf,
        idx_buf=idx_buf,
        wt_buf=wt_buf,
        shared_out_loc=shared_out_loc,
        ffn_post_loc=ffn_post_loc,
        ffn_comb_loc=ffn_comb_loc,
        xa_max=xa_max,
        qr_max=qr_max,
        xf_max=xf_max,
        sh_m_max=sh_m_max,
        sh_u_max=sh_u_max,
        H_ffn=H_ffn,
        probe_xa=probe_xa,
        probe_qr=probe_qr,
        probe_xf=probe_xf,
        probe_shm=probe_shm,
    )


def _init_hidden_states(
    official, ckpt: Checkpoint, cfg, corpus_seqs: list[dict], seq_len: int, dev: str
):
    import torch

    emb_full = ckpt.matrix("embed.weight")
    h_list, pre_mix_list = [], []
    for s in corpus_seqs:
        toks = s["tokens"][:seq_len]
        hb = (
            torch.from_numpy(emb_full[np.asarray(toks, dtype=np.int64)])
            .to(dtype=torch.bfloat16)
            .unsqueeze(0)
        )
        hb = hb.unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)
        h_list.append(hb)
        pre_mix_list.append(official.make_identity_pre_mix(hb, cfg.hc_mult))
    del emb_full

    freqs_plain = official.precompute_freqs_cis(
        cfg.rope_head_dim,
        seq_len,
        0,
        cfg.rope_theta,
        cfg.rope_factor,
        cfg.beta_fast,
        cfg.beta_slow,
    ).to(dev)
    freqs_comp = official.precompute_freqs_cis(
        cfg.rope_head_dim,
        seq_len,
        cfg.original_seq_len,
        cfg.compress_rope_theta,
        cfg.rope_factor,
        cfg.beta_fast,
        cfg.beta_slow,
    ).to(dev)
    topk_win = official.get_window_topk_idxs(cfg.window_size, 1, seq_len, 0).to(dev)
    shared_states = [
        dict(compress_kv=None, index_k=None, topk_idxs=None, candidates=None)
        for _ in range(len(corpus_seqs))
    ]
    return h_list, pre_mix_list, shared_states, freqs_plain, freqs_comp, topk_win


def _sort_expert_routing(idx_buf: np.ndarray, wt_buf: np.ndarray, n_experts: int):
    n_tot, k_act = idx_buf.shape
    idx_flat = idx_buf.reshape(-1)
    tok_ids = np.repeat(np.arange(n_tot, dtype=np.int32), k_act)
    wt_flat = wt_buf.reshape(-1)
    order = np.argsort(idx_flat, kind="mergesort")
    loc_exp = idx_flat[order]
    loc_tok = tok_ids[order]
    loc_wt = wt_flat[order]
    bounds = np.searchsorted(loc_exp, np.arange(n_experts + 1))
    return loc_tok, loc_wt, bounds


# ---------------------------------------------------------------------------
# 6. Phase 2: 40-Layer W4A8 Residual-Impact Sensitivity Audit (32 x 1024)
# ---------------------------------------------------------------------------


def run_phase2_audit(
    *,
    source_repo: str,
    official_dir: Path,
    official,
    cfg,
    engram_layout,
    engram_hashes: list,
    corpus_seqs: list[dict],
    audit_seqs: int,
    seq_len: int,
    work_dir: Path,
    uploader: HFReleaseUploader,
    state: dict,
    token: str | None,
    dev: str,
    w8_policy: str = "top-impact",
) -> tuple[list[int], list[int]]:
    """Stream all 40 layers across audit_seqs x seq_len to pick optimal W8 (2) and CD (8) layers."""
    import torch
    import torch.nn.functional as F

    if state.get("audit") is not None:
        w8 = list(state["audit"]["chosen_w8_layers"])
        cd = list(state["audit"]["chosen_cd_layers"])
        print(f"[Phase 2] Reusing cached sensitivity audit: w8={w8}, cd={cd}", flush=True)
        return w8, cd

    t0 = time.monotonic()
    sub_seqs = corpus_seqs[:audit_seqs]
    sub_hashes = engram_hashes[:audit_seqs]
    n_tot = audit_seqs * seq_len
    cache_dir = work_dir / "native-cache"
    ckpt = Checkpoint(official_dir, Decoder(cache_dir))

    h_list, pre_mix_list, shared_states, freqs_plain, freqs_comp, topk_win = _init_hidden_states(
        official, ckpt, cfg, sub_seqs, seq_len, dev
    )

    # 1-slot background prefetcher for official 6.91 GiB layer shards.
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_fut = prefetch_pool.submit(
        _download_source_file, source_repo, "model-00003-of-00048.safetensors", official_dir, token
    )

    audit_records = []
    try:
        with torch.inference_mode():
            for layer_id in range(cfg.n_layers):
                tl0 = time.monotonic()
                shard_name = f"model-{layer_id + 3:05d}-of-00048.safetensors"
                shard_path = next_fut.result()
                if layer_id + 1 < cfg.n_layers:
                    nxt_name = f"model-{layer_id + 4:05d}-of-00048.safetensors"
                    next_fut = prefetch_pool.submit(
                        _download_source_file, source_repo, nxt_name, official_dir, token
                    )

                prefix = f"layers.{layer_id}"
                if layer_id in engram_layout.layer_ids:
                    _apply_engram_from_cache(
                        work_dir / "engram_calib" / f"L{layer_id:02d}.npz",
                        cfg,
                        dev,
                        sub_hashes,
                        h_list,
                        engram_layout.layer_ids.index(layer_id),
                        seq_len,
                    )

                ratio = cfg.compress_ratios[layer_id]
                ld = _load_layer_weights_dev(
                    ckpt,
                    prefix,
                    dev,
                    ratio=ratio,
                    is_kv_src=(layer_id in cfg.kv_source_layers),
                    is_idx_src=(layer_id in cfg.index_source_layers),
                )
                attn_out = _run_attention_and_shared(
                    official=official,
                    cfg=cfg,
                    dev=dev,
                    layer_id=layer_id,
                    ld=ld,
                    h_list=h_list,
                    pre_mix_list=pre_mix_list,
                    shared_states=shared_states,
                    freqs_plain=freqs_plain,
                    freqs_comp=freqs_comp,
                    topk_win=topk_win,
                    seq_len=seq_len,
                    collect_sq=False,
                )
                del ld
                x_buf = attn_out["x_buf"]
                loc_tok, loc_wt, bounds = _sort_expert_routing(
                    attn_out["idx_buf"], attn_out["wt_buf"], cfg.n_routed_experts
                )

                y_ref = torch.zeros((n_tot, cfg.dim), dtype=torch.float32, device=dev)
                y_w4 = torch.zeros((n_tot, cfg.dim), dtype=torch.float32, device=dev)
                nmse_u_list, nmse_d_list = [], []

                tl_mod = _get_tilelang_quant(dev)
                ssz_fn = tl_mod.ssz_w4_tilelang if tl_mod is not None else ssz_w4_torch
                for e in range(cfg.n_routed_experts):
                    p0, p1 = int(bounds[e]), int(bounds[e + 1])
                    n_e = p1 - p0
                    if n_e == 0:
                        continue
                    ep = f"{prefix}.ffn.experts.{e}"
                    w1_t = _read_expert_matrix_dev(ckpt, f"{ep}.w1.weight", dev, tl_mod)
                    w3_t = _read_expert_matrix_dev(ckpt, f"{ep}.w3.weight", dev, tl_mod)
                    w2_t = _read_expert_matrix_dev(ckpt, f"{ep}.w2.weight", dev, tl_mod)
                    w1_bf, w3_bf, w2_bf = (
                        w1_t.to(torch.bfloat16),
                        w3_t.to(torch.bfloat16),
                        w2_t.to(torch.bfloat16),
                    )

                    # GPU SSZ W4 quantization (TileLang-accelerated on CUDA) for this active expert.
                    w_up_t = torch.cat([w1_t, w3_t], dim=0)
                    q_u, s_u, nm_u = ssz_fn(w_up_t)
                    q_d, s_d, nm_d = ssz_fn(w2_t)
                    nmse_u_list.append(nm_u)
                    nmse_d_list.append(nm_d)
                    w_up_hat = (q_u.float() * s_u[:, None]).to(torch.bfloat16)
                    w1_hat, w3_hat = w_up_hat[:2304], w_up_hat[2304:]
                    w2_hat = (q_d.float() * s_d[:, None]).to(torch.bfloat16)
                    del w1_t, w3_t, w2_t, w_up_t, q_u, s_u, q_d, s_d, w_up_hat

                    tids = loc_tok[p0:p1]
                    wts_e = torch.from_numpy(loc_wt[p0:p1]).to(dev).unsqueeze(-1)
                    for c0 in range(0, n_e, 8192):
                        c1 = min(c0 + 8192, n_e)
                        ctids = tids[c0:c1]
                        ctids_dev = torch.from_numpy(ctids).to(dev, dtype=torch.long)
                        xe_bf = torch.from_numpy(x_buf[ctids]).view(torch.bfloat16).to(dev)
                        wt_c = wts_e[c0:c1]

                        # Official MXFP4+FP8 reference output
                        xe_q = quantize_activation_npu(xe_bf, 32, fp4=False)
                        g = F.linear(xe_q, w1_bf).float()
                        u = F.linear(xe_q, w3_bf).float()
                        if cfg.swiglu_limit > 0:
                            u = torch.clamp(u, min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
                            g = torch.clamp(g, max=cfg.swiglu_limit)
                        mid_w = ((F.silu(g) * u).to(torch.bfloat16).float() * wt_c).to(
                            torch.bfloat16
                        )
                        out_ref = F.linear(
                            quantize_activation_npu(mid_w, 32, fp4=False), w2_bf
                        ).float()
                        y_ref.index_add_(0, ctids_dev, out_ref)

                        # W4A8 simulated output
                        xe_a8 = _quant_a8_per_token(xe_bf)
                        g4 = F.linear(xe_a8, w1_hat).float()
                        u4 = F.linear(xe_a8, w3_hat).float()
                        if cfg.swiglu_limit > 0:
                            u4 = torch.clamp(u4, min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
                            g4 = torch.clamp(g4, max=cfg.swiglu_limit)
                        mid_a8 = _quant_a8_per_token((F.silu(g4) * u4).to(torch.bfloat16))
                        out_w4 = F.linear(mid_a8, w2_hat).float() * wt_c
                        y_w4.index_add_(0, ctids_dev, out_w4)
                    del w1_bf, w3_bf, w2_bf, w1_hat, w3_hat, w2_hat

                # Close & delete raw layer shard immediately.
                close_checkpoint_shard(ckpt, shard_name)
                shard_path.unlink(missing_ok=True)

                dy_all = (y_w4 - y_ref).cpu().reshape(audit_seqs, seq_len, cfg.dim)
                y_shared = torch.cat(attn_out["shared_out_loc"], dim=0)
                y_tot_f = (y_ref.cpu() + y_shared).reshape(audit_seqs, seq_len, cfg.dim)
                y_tot_bf = y_tot_f.to(torch.bfloat16)
                del y_ref, y_w4

                dy_sq = float(dy_all.square().sum(dtype=torch.float64).item())
                y_sq = float(y_tot_f.square().sum(dtype=torch.float64).item())
                dh_sq = 0.0
                h_after_sq = 0.0
                for b in range(audit_seqs):
                    yb = y_tot_bf[b : b + 1].to(dev)
                    res = h_list[b].to(dev)
                    post_b = attn_out["ffn_post_loc"][b].to(dev)
                    h_next = (
                        post_b.unsqueeze(-1) * yb.unsqueeze(-2)
                        + torch.sum(
                            attn_out["ffn_comb_loc"][b].to(dev).unsqueeze(-1) * res.unsqueeze(-2),
                            dim=2,
                        )
                    ).to(torch.bfloat16)
                    dy_b = dy_all[b : b + 1].to(dev)
                    dh_b = post_b.unsqueeze(-1) * dy_b.unsqueeze(-2)
                    dh_sq += float(dh_b.square().sum(dtype=torch.float64).item())
                    h_after_sq += float(h_next.float().square().sum(dtype=torch.float64).item())
                    h_list[b] = h_next.cpu()

                arec = dict(
                    layer=layer_id,
                    residual_impact=dh_sq / max(h_after_sq, 1e-30),
                    ffn_rel_err=dy_sq / max(y_sq, 1e-30),
                    mean_w4_nmse_up=float(np.mean(nmse_u_list)) if nmse_u_list else 0.0,
                    mean_w4_nmse_down=float(np.mean(nmse_d_list)) if nmse_d_list else 0.0,
                )
                audit_records.append(arec)
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()
                print(
                    f"[Phase 2 AUDIT] L{layer_id:02d}/39 {time.monotonic() - tl0:5.1f}s "
                    f"(tot {time.monotonic() - t0:6.1f}s) | res_impact={arec['residual_impact']:.6f} "
                    f"ffn_err={arec['ffn_rel_err']:.6f} | W4 NMSE up={arec['mean_w4_nmse_up']:.5f} "
                    f"dn={arec['mean_w4_nmse_down']:.5f}",
                    flush=True,
                )
    finally:
        prefetch_pool.shutdown(wait=True)
        ckpt.close()
        _cleanup_hf_local_cache(official_dir)

    rec = select_sensitive_layers(audit_records, w8_budget=2, cd_budget=8)
    chosen_w8 = (
        rec["w8_layers_with_tail_39"] if w8_policy == "tail-39" else rec["w8_layers_top_impact"]
    )
    w8_set = set(chosen_w8)
    chosen_cd = sorted([r["layer"] for r in rec["ranking"] if r["layer"] not in w8_set][:8])

    audit_doc = dict(
        schema_version=1,
        source_repo=source_repo,
        num_seqs=audit_seqs,
        seq_len=seq_len,
        tokens=n_tot,
        w8_policy=w8_policy,
        chosen_w8_layers=chosen_w8,
        chosen_cd_layers=chosen_cd,
        **rec,
    )
    state["audit"] = audit_doc
    audit_path = work_dir / "sensitivity-audit.json"
    atomic_json(audit_path, audit_doc)
    uploader.commit_batch(
        {"sensitivity-audit.json": audit_path},
        state,
        f"feat(audit): 40-layer W4A8 sensitivity audit (w8={chosen_w8}, cd={chosen_cd})",
    )
    print(
        f"[Phase 2] Complete in {time.monotonic() - t0:.1f}s | chosen_w8={chosen_w8}, chosen_cd={chosen_cd}",
        flush=True,
    )
    return chosen_w8, chosen_cd


# ---------------------------------------------------------------------------
# 7. Phase 3: Full 262K Calibration + GPU GPTQ + EP8 + Streaming Upload
# ---------------------------------------------------------------------------


def _extract_vision_block_tensors(ckpt: Checkpoint, layer_id: int, out_dir: Path) -> None:
    """Save the 8 BF16 vision.blocks.{L}.* tensors from layer shard L (L < 32)."""
    if layer_id >= 32:
        return
    out_file = out_dir / f"vision_block_{layer_id:02d}.safetensors"
    if out_file.exists():
        return
    prefix = f"vision.blocks.{layer_id}"
    names = [
        f"{prefix}.norm1.weight",
        f"{prefix}.norm2.weight",
        f"{prefix}.attn.wqkv.weight",
        f"{prefix}.attn.wqkv.bias",
        f"{prefix}.attn.wo.weight",
        f"{prefix}.attn.wo.bias",
        f"{prefix}.mlp.w1.weight",
        f"{prefix}.mlp.w2.weight",
    ]
    tensors = []
    for name in names:
        raw = ckpt.matrix(name) if name.endswith(".weight") else ckpt.read(name)
        bf16 = to_bf16_u16(raw)
        tensors.append((name, "BF16", list(bf16.shape), bf16))
    write_safetensors_shard(out_file, tensors)


def _stage_layer_common_and_rank_tensors(
    *,
    ckpt: Checkpoint,
    layer_id: int,
    rank_defs: list[dict],
    s_q: np.ndarray,
    s_attn: np.ndarray,
    s_shw: np.ndarray,
    s_ffn: np.ndarray,
    perm: list[int],
    is_w8: bool,
    up_qs: list[np.ndarray],
    up_ss: list[np.ndarray],
    dn_qs: list[np.ndarray],
    dn_ss: list[np.ndarray],
    engram_calib_dir: Path,
    head_full_bf16_parts: list[np.ndarray] | None,
    group_staging_dir: Path,
    common_dir: Path,
    vision_dir: Path,
    w8_staging_dir: Path,
) -> list[tuple[str, Path, list[tuple[str, str, list[int], int]]]]:
    """Build per-layer common, vision bias_vl, W8 shard, and 4-layer rank staging tensors."""
    pref = f"layers.{layer_id}"
    perm_idx = np.asarray(perm, dtype=np.int64)
    has_q = bool(np.any(s_q != 1.0))
    has_attn = bool(np.any(s_attn != 1.0))
    has_shw = bool(np.any(s_shw != 1.0))
    has_ffn = bool(np.any(s_ffn != 1.0))
    is_bf16_qkv = layer_id in KV_SOURCE_LAYERS

    common_items: list[tuple[str, str, list[int], np.ndarray]] = []

    def add_common(buf_name: str, arr: np.ndarray, dtype: str):
        if buf_name not in rank_defs[0]:
            return
        tname = rank_defs[0][buf_name]["prepared_tensor"]["name"]
        arr_c = np.ascontiguousarray(arr)
        common_items.append((tname, dtype, list(arr_c.shape), arr_c))

    # Norms
    attn_norm_w = ckpt.read(f"{pref}.attn_norm.weight").astype("<f4")
    if has_attn:
        attn_norm_w = attn_norm_w / s_attn
    ffn_norm_w = ckpt.read(f"{pref}.ffn_norm.weight").astype("<f4")
    if has_ffn:
        ffn_norm_w = ffn_norm_w / s_ffn
    q_norm_w = ckpt.read(f"{pref}.attn.q_norm.weight").astype("<f4")
    if has_q:
        q_norm_w = q_norm_w / s_q

    add_common(f"w.{pref}.attn_norm.weight.0-5120.0-1.f32", attn_norm_w.reshape(5120, 1), "F32")
    add_common(f"w.{pref}.ffn_norm.weight.0-5120.0-1.f32", ffn_norm_w.reshape(5120, 1), "F32")
    add_common(f"w.{pref}.attn.q_norm.weight.0-1280.0-1.f32", q_norm_w.reshape(1280, 1), "F32")
    add_common(
        f"w.{pref}.attn.kv_norm.weight.0-512.0-1.f32",
        ckpt.read(f"{pref}.attn.kv_norm.weight").reshape(512, 1).astype("<f4"),
        "F32",
    )

    # mHC
    for kind in ("attn", "ffn"):
        padded_fn = _pad_hc_fn(ckpt.read(f"{pref}.hc_{kind}_fn"))
        add_common(f"w.{pref}.hc_{kind}_fn", padded_fn.reshape(-1), "F32")
        add_common(f"parts.w.{pref}.hc_{kind}_fn", bf16_parts(padded_fn).astype("<u2"), "BF16")
        add_common(
            f"w.{pref}.hc_{kind}_scale", _pad_1d(ckpt.read(f"{pref}.hc_{kind}_scale"), 8), "F32"
        )
        add_common(
            f"w.{pref}.hc_{kind}_base", _pad_1d(ckpt.read(f"{pref}.hc_{kind}_base"), 32), "F32"
        )

    # Full attn_sink
    sink_full = ckpt.read(f"{pref}.attn.attn_sink").astype("<f4")
    add_common(f"{pref}.attn.attn_sink.query_attention.full_sink", sink_full.reshape(64, 1), "F32")

    # Router gate.weight & gate.bias (with SmoothQuant s_ffn + EP8 permutation)
    gw = ckpt.matrix(f"{pref}.ffn.gate.weight").astype("<f4")
    if has_ffn:
        gw = (gw * s_ffn[None, :]).astype("<f4")
    gb = ckpt.read(f"{pref}.ffn.gate.bias").astype("<f4")
    gw = np.ascontiguousarray(gw[perm_idx])
    gb = np.ascontiguousarray(gb[perm_idx])
    add_common(f"w.{pref}.ffn.gate.weight.0-384.0-5120.f32", gw, "F32")
    add_common(f"w.{pref}.ffn.gate.weight.0-384.0-5120.bf16", to_bf16_u16(gw), "BF16")
    add_common(f"w.{pref}.ffn.gate.bias.0-384.0-1.f32", gb.reshape(384, 1), "F32")

    # EP8-permuted vision bias_vl (saved for Phase 4 vision.safetensors)
    bias_vl = np.ascontiguousarray(ckpt.read(f"{pref}.ffn.gate.bias_vl").astype("<f4")[perm_idx])
    np.save(vision_dir / f"bias_vl_L{layer_id:02d}.npy", bias_vl)

    # wq_a & wkv
    for part, dim in (("wq_a", 1280), ("wkv", 512)):
        mat = ckpt.matrix(f"{pref}.attn.{part}.weight")
        bbase = f"w.{pref}.attn.{part}.weight"
        if is_bf16_qkv:
            add_common(f"{bbase}.0-{dim}.0-5120.i8", to_bf16_u16(mat), "BF16")
        else:
            q_m, s_m = quantize_per_channel_i8_f32(mat * s_attn[None, :] if has_attn else mat)
            add_common(f"{bbase}.0-{dim}.0-5120.i8", q_m, "I8")
            add_common(f"{bbase}_scale.0-{dim}.0-1.f32", s_m, "F32")

    # Compressor & Indexer
    if layer_id in (2, 8, 14, 20):
        add_common(
            f"w.{pref}.attn.compressor.norm.weight.0-512.0-1.f32",
            ckpt.read(f"{pref}.attn.compressor.norm.weight").reshape(512, 1).astype("<f4"),
            "F32",
        )
        add_common(
            f"w.{pref}.attn.indexer.wk.weight.0-128.0-512.bf16",
            to_bf16_u16(ckpt.matrix(f"{pref}.attn.indexer.wk.weight")),
            "BF16",
        )
        add_common(
            f"w.{pref}.attn.indexer.k_norm.weight.0-128.0-1.f32",
            ckpt.read(f"{pref}.attn.indexer.k_norm.weight").reshape(128, 1).astype("<f4"),
            "F32",
        )
    if layer_id in (2, 8, 14):
        for cname in ("wkv", "wgate"):
            mat = ckpt.matrix(f"{pref}.attn.compressor.{cname}.weight").astype("<f4")
            bname = f"w.{pref}.attn.compressor.{cname}.weight.0-512.0-5120.f32"
            add_common(bname, mat, "F32")
            add_common(f"parts.{bname}", bf16_parts(mat).astype("<u2"), "BF16")
    elif layer_id == 20:
        add_common(
            f"w.{pref}.attn.compressor.wkv.weight.0-512.0-5120.bf16",
            to_bf16_u16(ckpt.matrix(f"{pref}.attn.compressor.wkv.weight")),
            "BF16",
        )

    if layer_id in (2, 8, 14, 20, 24, 28, 32, 36):
        iwp = ckpt.matrix(f"{pref}.attn.indexer.weights_proj.weight")
        if has_attn:
            iwp = iwp * s_attn[None, :]
        add_common(
            f"w.{pref}.attn.indexer.weights_proj.weight.0-32.0-5120.bf16", to_bf16_u16(iwp), "BF16"
        )
        idx_wqb = ckpt.matrix(f"{pref}.attn.indexer.wq_b.weight")
        qi, si = quantize_per_channel_i8_f32(idx_wqb * s_q[None, :] if has_q else idx_wqb)
        add_common(f"w.{pref}.attn.indexer.wq_b.weight.0-4096.0-1280.i8", qi, "I8")
        add_common(f"w.{pref}.attn.indexer.wq_b.weight_scale.0-4096.0-1.f32", si, "F32")

    # Engram channel + per-rank wkv on L1 / L14
    engram_wkv_bf16 = None
    if layer_id in (1, 14):
        with np.load(engram_calib_dir / f"L{layer_id:02d}.npz") as ed:
            add_common(
                f"w.{pref}.engram.channel",
                (ed["q_weight"] * ed["k_weight"]).reshape(-1).astype("<f4"),
                "F32",
            )
            engram_wkv_bf16 = ed["wkv_bf16"].copy()

    # Shared experts
    sh_w1_m, sh_w3_m, sh_w2_m = (
        ckpt.matrix(f"{pref}.ffn.shared_experts.{k}.weight") for k in ("w1", "w3", "w2")
    )
    if has_ffn:
        sh_w1_m, sh_w3_m = sh_w1_m * s_ffn[None, :], sh_w3_m * s_ffn[None, :]
    if has_shw:
        sh_w3_m, sh_w2_m = sh_w3_m / s_shw[:, None], sh_w2_m * s_shw[None, :]
    (sh_w1_q, sh_w1_s), (sh_w3_q, sh_w3_s), (sh_w2_q, sh_w2_s) = (
        quantize_per_channel_i8_f32(m) for m in (sh_w1_m, sh_w3_m, sh_w2_m)
    )
    add_common(f"w.{pref}.ffn.shared_experts.w2.weight_scale.0-5120.0-1.f32", sh_w2_s, "F32")

    # Persist layer's common tensors cleanly on disk.
    common_file = common_dir / f"L{layer_id:02d}.safetensors"
    write_safetensors_shard(common_file, common_items)

    # Per-rank attention, shared experts, and EP8-permuted routed experts
    wqb_full = ckpt.matrix(f"{pref}.attn.wq_b.weight")
    if has_q:
        wqb_full = wqb_full * s_q[None, :]
    woa_full = ckpt.matrix(f"{pref}.attn.wo_a.weight")
    wob_full = ckpt.matrix(f"{pref}.attn.wo_b.weight")

    w8_shards_ready: list[tuple[str, Path, list[tuple[str, str, list[int], int]]]] = []
    for ri in range(8):
        rdef = rank_defs[ri]
        grp_items: list[tuple[str, str, list[int], np.ndarray]] = []

        def add_rank(buf_name: str, arr: np.ndarray, dtype: str, target_list=grp_items):
            tname = rdef[buf_name]["prepared_tensor"]["name"]
            arr_c = np.ascontiguousarray(arr)
            target_list.append((tname, dtype, list(arr_c.shape), arr_c))

        q_wqb, s_wqb = quantize_per_channel_i8_f32(wqb_full[ri * 4096 : (ri + 1) * 4096])
        sh_up = np.concatenate(
            [sh_w1_q[ri * 288 : (ri + 1) * 288], sh_w3_q[ri * 288 : (ri + 1) * 288]], axis=0
        )
        sh_sc = np.concatenate(
            [sh_w1_s[ri * 288 : (ri + 1) * 288, 0], sh_w3_s[ri * 288 : (ri + 1) * 288, 0]], axis=0
        )
        add_rank(f"w.{pref}.attn.wq_b.weight.{ri * 4096}-4096.0-1280.i8", q_wqb, "I8")
        add_rank(f"w.{pref}.attn.wq_b.weight_scale.{ri * 4096}-4096.0-1.f32", s_wqb, "F32")
        add_rank(
            f"w.{pref}.attn.attn_sink.{ri * 8}-8.0-1.f32",
            sink_full[ri * 8 : (ri + 1) * 8].reshape(8, 1),
            "F32",
        )
        add_rank(
            f"w.{pref}.attn.wo_a.weight.{ri * 1024}-1024.0-4096.bf16",
            to_bf16_u16(woa_full[ri * 1024 : (ri + 1) * 1024]),
            "BF16",
        )
        add_rank(
            f"w.{pref}.attn.wo_b.weight.0-5120.{ri * 1024}-1024.bf16",
            to_bf16_u16(wob_full[:, ri * 1024 : (ri + 1) * 1024]),
            "BF16",
        )
        add_rank(f"w.shared.{layer_id}.{ri}.up", sh_up, "I8")
        add_rank(f"w.shared.{layer_id}.{ri}.scale", sh_sc, "F32")
        add_rank(f"w.shared.{layer_id}.{ri}.down", sh_w2_q[:, ri * 288 : (ri + 1) * 288], "I8")

        if engram_wkv_bf16 is not None:
            add_rank(
                f"w.{pref}.engram.wkv.weight.{ri * 3200}-3200.0-6144.bf16",
                engram_wkv_bf16[ri * 3200 : (ri + 1) * 3200],
                "BF16",
            )
        if head_full_bf16_parts is not None and layer_id == 39:
            add_rank(
                f"w.head.weight.{ri * 16160}-16160.0-5120.f32",
                head_full_bf16_parts[ri],
                "BF16",
            )

        slots = perm[ri * 48 : (ri + 1) * 48]
        if is_w8:
            w8_items: list[tuple[str, str, list[int], np.ndarray]] = []
            for pfx, qs_all, ss_all, out_dim in (
                (f"w.L{layer_id}.['w1', 'w3']", up_qs, up_ss, 4608),
                (f"w.L{layer_id}.['w2']", dn_qs, dn_ss, 5120),
            ):
                w_kn = np.stack([qs_all[e] for e in slots], axis=0)
                s_bf16 = np.stack([ss_all[e] for e in slots], axis=0)
                packed_nz = int8_nz_from_kn(w_kn)
                add_rank(pfx + ".packed", packed_nz, "I8", target_list=w8_items)
                add_rank(pfx + ".scale", s_bf16, "BF16", target_list=w8_items)
                add_rank(pfx + ".assist", np.zeros((48, out_dim), dtype="<f4"), "F32")
            w8_rel = f"weights/gpu/rank-{ri:02}/layer-{layer_id:02}-w8.safetensors"
            w8_path = w8_staging_dir / w8_rel
            w8_rec = write_safetensors_shard(w8_path, w8_items)
            w8_meta = [(n, dt, sh, arr.nbytes) for n, dt, sh, arr in w8_items]
            w8_shards_ready.append((w8_rel, w8_path, w8_rec, w8_meta))
        else:
            for pfx, qs_all, ss_all in (
                (f"w.L{layer_id}.['w1', 'w3']", up_qs, up_ss),
                (f"w.L{layer_id}.['w2']", dn_qs, dn_ss),
            ):
                nz, sc, ast = pack_w4_nz_bank(
                    [qs_all[e] for e in slots], [ss_all[e] for e in slots]
                )
                add_rank(pfx + ".packed", nz, "I8")
                add_rank(pfx + ".scale", sc, "U64")
                add_rank(pfx + ".assist", ast, "F32")

        # Write per-(layer, rank) temporary safetensors file for the 4-layer group merge.
        stage_file = group_staging_dir / f"r{ri:02d}_L{layer_id:02d}.safetensors"
        write_safetensors_shard(stage_file, grp_items)

    return w8_shards_ready


def _merge_safetensors_files(
    src_files: list[Path], dst_path: Path
) -> tuple[dict, list[tuple[str, str, list[int], int]]]:
    """Merge multiple local safetensors files into one physical shard without extra copies."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict = {"__metadata__": {"format": "orinfer-a2-physical-v1"}}
    sources: list[tuple[str, Path, int, int, str, list[int]]] = []
    offset = 0
    for sf in src_files:
        base, hdr = local_header(sf)
        for name, info in sorted(
            ((k, v) for k, v in hdr.items() if k != "__metadata__"),
            key=lambda kv: kv[1]["data_offsets"][0],
        ):
            b0, b1 = info["data_offsets"]
            sz = b1 - b0
            if name in header:
                raise ValueError(f"Duplicate tensor while merging {dst_path.name}: {name}")
            header[name] = dict(
                dtype=info["dtype"], shape=info["shape"], data_offsets=[offset, offset + sz]
            )
            sources.append((name, sf, base + b0, sz, info["dtype"], info["shape"]))
            offset += sz

    if offset >= 4 << 30:
        raise ValueError(
            f"Merged shard {dst_path.name} exceeds 4 GiB: {offset / (1 << 30):.2f} GiB"
        )

    raw_hdr = json.dumps(header, separators=(",", ":")).encode()
    raw_hdr += b" " * ((-len(raw_hdr)) % 8)
    prefix = struct.pack("<Q", len(raw_hdr)) + raw_hdr

    digest = hashlib.sha256()
    tensor_hashes: dict[str, str] = {}
    partial = dst_path.with_suffix(".partial")
    with partial.open("wb") as out:
        out.write(prefix)
        digest.update(prefix)
        open_fds: dict[Path, int] = {}
        try:
            for name, sf, src_off, sz, _, _ in sources:
                fd = open_fds.get(sf)
                if fd is None:
                    fd = os.open(sf, os.O_RDONLY)
                    open_fds[sf] = fd
                th = hashlib.sha256()
                rem = sz
                pos = src_off
                while rem > 0:
                    n_read = min(rem, 8 << 20)
                    blk = os.pread(fd, n_read, pos)
                    if len(blk) != n_read:
                        raise EOFError(f"Truncated read from {sf}")
                    out.write(blk)
                    digest.update(blk)
                    th.update(blk)
                    rem -= n_read
                    pos += n_read
                tensor_hashes[name] = th.hexdigest()
        finally:
            for fd in open_fds.values():
                os.close(fd)
        out.flush()
        os.fsync(out.fileno())
    partial.replace(dst_path)
    local_header(dst_path)
    rec = dict(bytes=dst_path.stat().st_size, sha256=digest.hexdigest(), tensors=tensor_hashes)
    metas = [(name, dt, sh, sz) for name, _, _, sz, dt, sh in sources]
    return rec, metas


def run_phase3_calibrate_and_stream(
    *,
    source_repo: str,
    official_dir: Path,
    official,
    cfg,
    engram_layout,
    engram_hashes: list,
    corpus_seqs: list[dict],
    num_seqs: int,
    seq_len: int,
    model: dict,
    w8_layers: list[int],
    cd_layers: list[int],
    work_dir: Path,
    uploader: HFReleaseUploader,
    state: dict,
    token: str | None,
    dev: str,
) -> None:
    """Run full 262K calibration + GPU GPTQ + EP8 balancing + 4-layer streaming HF upload."""
    import torch
    import torch.nn.functional as F

    t_start = time.monotonic()
    w8_set = set(w8_layers)
    cd_set = set(cd_layers)
    kv_src_set = set(KV_SOURCE_LAYERS)
    n_tot = num_seqs * seq_len

    cache_dir = work_dir / "native-cache"
    n_cpus = max(1, int(os.cpu_count() or 4))
    main_gptq = GPTQQuantizer(cache_dir, n_threads=n_cpus)
    ckpt = Checkpoint(official_dir, Decoder(cache_dir))

    common_dir = work_dir / "common_layers"
    vision_dir = work_dir / "vision_staging"
    group_staging_dir = work_dir / "group_staging"
    w8_staging_dir = work_dir / "w8_staging"
    out_group_dir = work_dir / "out_groups"
    for d in (common_dir, vision_dir, group_staging_dir, w8_staging_dir, out_group_dir):
        d.mkdir(parents=True, exist_ok=True)

    rank_defs = [{b["name"]: b for b in r["buffers"]} for r in model["ranks"]]

    # Pre-split head.weight into 8 x 3-plane BF16 slices (needed when assembling L39).
    head_full = ckpt.matrix("head.weight")
    head_parts = [
        bf16_parts(head_full[ri * 16160 : (ri + 1) * 16160]).astype("<u2") for ri in range(8)
    ]
    del head_full

    sub_seqs = corpus_seqs[:num_seqs]
    sub_hashes = engram_hashes[:num_seqs]
    h_list, pre_mix_list, shared_states, freqs_plain, freqs_comp, topk_win = _init_hidden_states(
        official, ckpt, cfg, sub_seqs, seq_len, dev
    )

    completed_groups = set(state.get("completed_layer_groups", []))
    completed_w8 = set(state.get("completed_w8_layers", []))

    # Skip Phase 3 completely if all 10 groups and all W8 layers are already uploaded AND local artifacts restored.
    all_groups = list(range(0, 40, 4))
    if set(all_groups).issubset(completed_groups) and w8_set.issubset(completed_w8):
        # Ensure common/vision staging caches exist locally (download from _work if resuming on a fresh VM).
        restored_ok = True
        for g0 in all_groups:
            if not uploader.download_work_file(
                f"_work/common_g{g0:02d}.safetensors", common_dir / f"g{g0:02d}.safetensors"
            ):
                restored_ok = False
            if not uploader.download_work_file(
                f"_work/vision_g{g0:02d}.safetensors", vision_dir / f"g{g0:02d}.safetensors"
            ):
                restored_ok = False
        if restored_ok:
            print("[Phase 3] All 40 layers already calibrated and uploaded; skipping.", flush=True)
            ckpt.close()
            return

    # Restore latest hidden-state checkpoint from HF if available (avoids re-running FAST-FWD).
    start_layer = 0
    hckpt = state.get("hidden_ckpt")
    if isinstance(hckpt, dict) and isinstance(hckpt.get("layer"), int) and hckpt.get("path"):
        ckpt_layer = int(hckpt["layer"])
        req_groups = list(range(0, ckpt_layer + 1, 4))
        if (
            0 <= ckpt_layer < cfg.n_layers - 1
            and set(req_groups).issubset(completed_groups)
            and all((lv not in w8_set) or (lv in completed_w8) for lv in range(ckpt_layer + 1))
        ):
            work_ok = True
            for g0 in req_groups:
                if not uploader.download_work_file(
                    f"_work/common_g{g0:02d}.safetensors", common_dir / f"g{g0:02d}.safetensors"
                ) or not uploader.download_work_file(
                    f"_work/vision_g{g0:02d}.safetensors", vision_dir / f"g{g0:02d}.safetensors"
                ):
                    work_ok = False
                    break
            ckpt_local = work_dir / f"hidden_L{ckpt_layer:02d}.pt"
            if work_ok and uploader.download_work_file(str(hckpt["path"]), ckpt_local):
                t_hc = time.monotonic()
                del h_list, pre_mix_list, shared_states
                gc.collect()
                payload = torch.load(ckpt_local, map_location="cpu", weights_only=False)
                h_list = payload["h_list"]
                pre_mix_list = payload["pre_mix_list"]
                shared_states = payload["shared_states"]
                del payload
                ckpt_local.unlink(missing_ok=True)
                gc.collect()
                start_layer = ckpt_layer + 1
                print(
                    f"[Phase 3] Restored hidden-state checkpoint after L{ckpt_layer:02d} "
                    f"in {time.monotonic() - t_hc:.1f}s -> resuming directly at L{start_layer:02d}/39",
                    flush=True,
                )

    def _save_hidden_ckpt(done_layer: int) -> None:
        if uploader.dry_run:
            return
        t_sv = time.monotonic()
        rel_p = f"_work/hidden_L{done_layer:02d}.pt"
        loc_p = work_dir / f"hidden_L{done_layer:02d}.pt"
        torch.save(
            dict(
                layer=done_layer,
                h_list=h_list,
                pre_mix_list=pre_mix_list,
                shared_states=shared_states,
            ),
            loc_p,
        )
        prev = state.get("hidden_ckpt")
        prev_path = prev.get("path") if isinstance(prev, dict) else None
        del_list = [prev_path] if (prev_path and prev_path != rel_p) else None
        state["hidden_ckpt"] = dict(layer=done_layer, path=rel_p)
        print(
            f"[Phase 3] Saved hidden-state ckpt after L{done_layer:02d} "
            f"({loc_p.stat().st_size / (1 << 30):.2f} GiB in {time.monotonic() - t_sv:.1f}s), uploading...",
            flush=True,
        )
        uploader.commit_batch(
            {rel_p: loc_p},
            state,
            f"chore(work): checkpoint hidden state after L{done_layer:02d}",
            delete_paths=del_list,
        )
        loc_p.unlink(missing_ok=True)

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_fut = prefetch_pool.submit(
        _download_source_file,
        source_repo,
        f"model-{start_layer + 3:05d}-of-00048.safetensors",
        official_dir,
        token,
    )

    try:
        with torch.inference_mode():
            for layer_id in range(start_layer, cfg.n_layers):
                tl0 = time.monotonic()
                first_g = (layer_id // 4) * 4
                group_already_done = (first_g in completed_groups) and (
                    (layer_id not in w8_set) or (layer_id in completed_w8)
                )
                if group_already_done:
                    # Ensure resume artifacts exist for this group; if not, recompute.
                    has_c = uploader.download_work_file(
                        f"_work/common_g{first_g:02d}.safetensors",
                        common_dir / f"g{first_g:02d}.safetensors",
                    )
                    has_v = uploader.download_work_file(
                        f"_work/vision_g{first_g:02d}.safetensors",
                        vision_dir / f"g{first_g:02d}.safetensors",
                    )
                    if not (has_c and has_v):
                        group_already_done = False

                shard_name = f"model-{layer_id + 3:05d}-of-00048.safetensors"
                shard_path = next_fut.result()
                # Safe window (no prefetch thread active): purge HF/Xet caches every 8 layers or if disk < 120 GiB.
                if (layer_id % 8 == 0) or (shutil.disk_usage(work_dir).free < 120 * (1 << 30)):
                    _purge_xet_caches(work_dir, official_dir)
                if layer_id + 1 < cfg.n_layers:
                    nxt_name = f"model-{layer_id + 4:05d}-of-00048.safetensors"
                    next_fut = prefetch_pool.submit(
                        _download_source_file, source_repo, nxt_name, official_dir, token
                    )

                prefix = f"layers.{layer_id}"
                t_eng = 0.0
                if layer_id in engram_layout.layer_ids:
                    t_eng = _apply_engram_from_cache(
                        work_dir / "engram_calib" / f"L{layer_id:02d}.npz",
                        cfg,
                        dev,
                        sub_hashes,
                        h_list,
                        engram_layout.layer_ids.index(layer_id),
                        seq_len,
                    )

                ratio = cfg.compress_ratios[layer_id]
                is_kv_src = layer_id in cfg.kv_source_layers
                is_idx_src = layer_id in cfg.index_source_layers
                is_w8 = layer_id in w8_set

                ld = _load_layer_weights_dev(
                    ckpt, prefix, dev, ratio=ratio, is_kv_src=is_kv_src, is_idx_src=is_idx_src
                )
                attn_out = _run_attention_and_shared(
                    official=official,
                    cfg=cfg,
                    dev=dev,
                    layer_id=layer_id,
                    ld=ld,
                    h_list=h_list,
                    pre_mix_list=pre_mix_list,
                    shared_states=shared_states,
                    freqs_plain=freqs_plain,
                    freqs_comp=freqs_comp,
                    topk_win=topk_win,
                    seq_len=seq_len,
                    collect_sq=not group_already_done,
                )
                t_attn = time.monotonic() - tl0 - t_eng

                x_buf = attn_out["x_buf"]
                idx_buf = attn_out["idx_buf"]
                wt_buf = attn_out["wt_buf"]
                loc_tok, loc_wt, bounds = _sort_expert_routing(
                    idx_buf, wt_buf, cfg.n_routed_experts
                )

                # SmoothQuant fitting + EP8 placement
                s_q_np = np.ones(1280, dtype=np.float32)
                s_attn_np = np.ones(5120, dtype=np.float32)
                s_shw_np = np.ones(2304, dtype=np.float32)
                s_ffn_np = np.ones(5120, dtype=np.float32)
                sq_meta = {}
                perm_L = None

                if not group_already_done:
                    pxa = torch.cat(attn_out["probe_xa"], dim=0).to(dev)
                    pqr = torch.cat(attn_out["probe_qr"], dim=0).to(dev)
                    pxf = torch.cat(attn_out["probe_xf"], dim=0).to(dev)
                    pshm = torch.cat(attn_out["probe_shm"], dim=0).to(dev)

                    q_wlist = [ld["wq_b"]] + ([ld["idx_wqb"]] if is_idx_src else [])
                    s_q, a_q, r_q, e_q, g_q = fit_smoothquant_scale(
                        pqr, attn_out["qr_max"], q_wlist
                    )
                    if layer_id in kv_src_set:
                        s_attn, a_attn, r_attn, e_attn, g_attn = (
                            torch.ones(5120, device=dev),
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        )
                    else:
                        s_attn, a_attn, r_attn, e_attn, g_attn = fit_smoothquant_scale(
                            pxa, attn_out["xa_max"], [ld["wkv"], ld["wq_a"]]
                        )
                    s_shw, a_shw, r_shw, e_shw, g_shw = fit_shared_swiglu_sq(
                        pshm, attn_out["sh_m_max"], attn_out["sh_u_max"], ld["sh_w2"]
                    )
                    if is_w8:
                        s_ffn, a_ffn, g_ffn = torch.ones(5120, device=dev), 0.0, 0.0
                    else:
                        w4_samps = []
                        for se in (0, 96, 192, 288):
                            w4_samps.append(
                                torch.from_numpy(
                                    ckpt.matrix(f"{prefix}.ffn.experts.{se}.w1.weight")
                                ).to(dev, dtype=torch.bfloat16)
                            )
                            w4_samps.append(
                                torch.from_numpy(
                                    ckpt.matrix(f"{prefix}.ffn.experts.{se}.w3.weight")
                                ).to(dev, dtype=torch.bfloat16)
                            )
                        s_ffn, a_ffn, g_ffn = fit_ffn_w4a8_sq(
                            pxf, attn_out["xf_max"], w4_samps, [ld["sh_w1"], ld["sh_w3"]]
                        )
                        del w4_samps

                    s_q_np = s_q.cpu().numpy().astype(np.float32)
                    s_attn_np = s_attn.cpu().numpy().astype(np.float32)
                    s_shw_np = s_shw.cpu().numpy().astype(np.float32)
                    s_ffn_np = s_ffn.cpu().numpy().astype(np.float32)
                    sq_meta = dict(
                        q=dict(a=a_q, gain=round(g_q, 1)),
                        attn=dict(a=a_attn, gain=round(g_attn, 1)),
                        shw=dict(a=a_shw, gain=round(g_shw, 1)),
                        ffn=dict(a=a_ffn, gain=round(g_ffn, 1)),
                    )
                    del pxa, pqr, pxf, pshm

                    counts_L = np.bincount(
                        idx_buf.reshape(-1), minlength=cfg.n_routed_experts
                    ).astype(np.int64)
                    perm_L = solve_layer_placement(counts_L.astype(np.float64), num_ranks=8)
                    imb_before = rank_imbalance(counts_L, list(range(cfg.n_routed_experts)), 8)
                    imb_after = rank_imbalance(counts_L, perm_L, 8)
                    state["routing_counts"][str(layer_id)] = counts_L.tolist()
                    state["ep8_perms"][str(layer_id)] = perm_L

                del ld
                has_ffn_sq = bool(np.any(s_ffn_np != 1.0))
                s_ffn_dev = torch.from_numpy(s_ffn_np).to(dev) if has_ffn_sq else None

                H_ffn_scaled = None
                if not group_already_done and not is_w8:
                    H_ffn_t = attn_out["H_ffn"]
                    if has_ffn_sq:
                        inv_sf = 1.0 / s_ffn_dev
                        H_ffn_scaled = (H_ffn_t * inv_sf[:, None]) * inv_sf[None, :]
                    else:
                        H_ffn_scaled = H_ffn_t
                attn_out["H_ffn"] = None

                # Routed experts forward + GPU quantization
                y_routed = torch.zeros((n_tot, cfg.dim), dtype=torch.float32, device=dev)
                up_qs = [None] * cfg.n_routed_experts
                up_ss = [None] * cfg.n_routed_experts
                dn_qs = [None] * cfg.n_routed_experts
                dn_ss = [None] * cfg.n_routed_experts
                nmse_up_list = []
                nmse_dn_list = []
                swsq_cnt = 0
                cd_iters_up = 1 if (layer_id in cd_set and not is_w8) else 0

                tl_mod = _get_tilelang_quant(dev)
                ssz_fn = tl_mod.ssz_w4_tilelang if tl_mod is not None else ssz_w4_torch
                for e in range(cfg.n_routed_experts):
                    ep = f"{prefix}.ffn.experts.{e}"
                    p0, p1 = int(bounds[e]), int(bounds[e + 1])
                    n_e = p1 - p0
                    if group_already_done and n_e == 0:
                        continue

                    w1_f = _read_expert_matrix_dev(ckpt, f"{ep}.w1.weight", dev, tl_mod)
                    w3_f = _read_expert_matrix_dev(ckpt, f"{ep}.w3.weight", dev, tl_mod)
                    w2_f = _read_expert_matrix_dev(ckpt, f"{ep}.w2.weight", dev, tl_mod)
                    w1_bf, w3_bf, w2_bf = (
                        w1_f.to(torch.bfloat16),
                        w3_f.to(torch.bfloat16),
                        w2_f.to(torch.bfloat16),
                    )

                    need_h = (not group_already_done) and (not is_w8)
                    H_up_acc = None
                    H_dn_acc = None
                    mid_ch_max = None
                    u_ch_max = None
                    mid_probe_t = None
                    mean_wt2 = 1.0

                    if n_e > 0:
                        tids = loc_tok[p0:p1]
                        wts_np = loc_wt[p0:p1]
                        mean_wt2 = float(np.mean(wts_np * wts_np))
                        wts_e = torch.from_numpy(wts_np).to(dev).unsqueeze(-1)
                        if need_h:
                            H_up_acc = torch.zeros((5120, 5120), dtype=torch.float32, device=dev)
                            H_dn_acc = torch.zeros((2304, 2304), dtype=torch.float32, device=dev)
                            mid_ch_max = torch.zeros(2304, dtype=torch.float32, device=dev)
                            u_ch_max = torch.zeros(2304, dtype=torch.float32, device=dev)

                        for c0 in range(0, n_e, 8192):
                            c1 = min(c0 + 8192, n_e)
                            ctids = tids[c0:c1]
                            ctids_dev = torch.from_numpy(ctids).to(dev, dtype=torch.long)
                            xe_bf = torch.from_numpy(x_buf[ctids]).view(torch.bfloat16).to(dev)
                            xe_q = quantize_activation_npu(xe_bf, 32, fp4=False)
                            gate = F.linear(xe_q, w1_bf).float()
                            up = F.linear(xe_q, w3_bf).float()
                            if need_h:
                                u_ch_max = torch.maximum(u_ch_max, up.abs().amax(dim=0))
                            if cfg.swiglu_limit > 0:
                                up = torch.clamp(up, min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
                                gate = torch.clamp(gate, max=cfg.swiglu_limit)
                            mid_unw = (F.silu(gate) * up).to(torch.bfloat16)
                            wt_c = wts_e[c0:c1]
                            mid_w = (mid_unw.float() * wt_c).to(torch.bfloat16)
                            mid_q = quantize_activation_npu(mid_w, 32, fp4=False)
                            out = F.linear(mid_q, w2_bf).float()
                            y_routed.index_add_(0, ctids_dev, out)

                            if H_up_acc is not None:
                                xe_raw = xe_bf.float()
                                if has_ffn_sq:
                                    xe_raw = xe_raw / s_ffn_dev[None, :]
                                xe_w = xe_raw * wt_c
                                H_up_acc.addmm_(xe_w.T, xe_w)
                                mf = mid_unw.float()
                                mf_w = mf * wt_c
                                H_dn_acc.addmm_(mf_w.T, mf_w)
                                mid_ch_max = torch.maximum(mid_ch_max, mf.abs().amax(dim=0))
                                if mid_probe_t is None:
                                    mid_probe_t = mf[: min(mf.shape[0], 1024)].clone()

                    if not group_already_done:
                        if is_w8:
                            w_up_dev = torch.cat([w1_f, w3_f], dim=0)
                            s_up_ue = np.concatenate(
                                [ckpt.read(f"{ep}.w1.scale"), ckpt.read(f"{ep}.w3.scale")], axis=0
                            )
                            q_u, enc_u, nm_u = quantize_exact_w8_device(w_up_dev, s_up_ue)
                            del w_up_dev
                            q_d, enc_d, nm_d = quantize_exact_w8_device(
                                w2_f, ckpt.read(f"{ep}.w2.scale")
                            )
                            up_qs[e], up_ss[e] = q_u, enc_u
                            dn_qs[e], dn_ss[e] = q_d, enc_d
                            nmse_up_list.append(nm_u)
                            nmse_dn_list.append(nm_d)
                        else:
                            s_sw = None
                            if mid_probe_t is not None and mid_probe_t.shape[0] >= 128:
                                s_sw_t, a_sw, _ = fit_expert_swiglu_sq(
                                    mid_probe_t, w2_bf, mid_ch_max, u_ch_max
                                )
                                if a_sw > 0.0:
                                    s_sw = s_sw_t
                                    swsq_cnt += 1

                            w1_q = w1_f * s_ffn_dev[None, :] if has_ffn_sq else w1_f
                            w3_q = w3_f * s_ffn_dev[None, :] if has_ffn_sq else w3_f
                            if s_sw is not None:
                                w3_q = w3_q / s_sw[:, None]
                                w2_q = w2_f * s_sw[None, :]
                                inv_sw = 1.0 / s_sw
                                H_dn_use = (
                                    (H_dn_acc * inv_sw[:, None]) * inv_sw[None, :]
                                    if H_dn_acc is not None
                                    else None
                                )
                            else:
                                w2_q = w2_f
                                H_dn_use = H_dn_acc

                            w_up_q = torch.cat([w1_q, w3_q], dim=0)
                            prior_w = (max(512.0, 0.12 * float(n_e)) * max(mean_wt2, 1e-4)) / float(
                                n_tot
                            )
                            if H_up_acc is not None and n_e >= 64:
                                H_up_use = H_up_acc + prior_w * H_ffn_scaled
                            else:
                                H_up_use = H_ffn_scaled

                            q_u, s_u, nm_u = gptq_quantize_torch(
                                w_up_q,
                                H_up_use,
                                damp_frac=0.05,
                                block_size=128,
                                cd_pass_fn=main_gptq.cd_pass if cd_iters_up > 0 else None,
                                cd_iters=cd_iters_up,
                                cd_threads=n_cpus,
                            )
                            if H_dn_use is not None and n_e >= 64:
                                damp_dn = 0.05 if n_e >= 2048 else (0.10 if n_e >= 512 else 0.20)
                                q_d, s_d, nm_d = gptq_quantize_torch(
                                    w2_q, H_dn_use, damp_frac=damp_dn, block_size=128, cd_iters=0
                                )
                            else:
                                q_d_t, s_d_t, nm_d = ssz_fn(w2_q)
                                q_d = q_d_t.cpu().numpy().astype(np.int8)
                                s_d = s_d_t.cpu().numpy().astype(np.float32)

                            up_qs[e], up_ss[e] = q_u, s_u
                            dn_qs[e], dn_ss[e] = q_d, s_d
                            nmse_up_list.append(nm_u)
                            nmse_dn_list.append(nm_d)
                            del w_up_q, w1_q, w3_q, w2_q, H_up_use, H_dn_use

                    del w1_f, w3_f, w2_f, w1_bf, w3_bf, w2_bf, H_up_acc, H_dn_acc, mid_probe_t

                # Update h_list in-place with FFN output
                y_shared = torch.cat(attn_out["shared_out_loc"], dim=0)
                y_tot_bf = (
                    (y_routed.cpu() + y_shared)
                    .reshape(num_seqs, seq_len, cfg.dim)
                    .to(torch.bfloat16)
                )
                del y_routed, y_shared
                for b in range(num_seqs):
                    yb = y_tot_bf[b : b + 1].to(dev)
                    res = h_list[b].to(dev)
                    h_next = (
                        attn_out["ffn_post_loc"][b].to(dev).unsqueeze(-1) * yb.unsqueeze(-2)
                        + torch.sum(
                            attn_out["ffn_comb_loc"][b].to(dev).unsqueeze(-1) * res.unsqueeze(-2),
                            dim=2,
                        )
                    ).to(torch.bfloat16)
                    h_list[b] = h_next.cpu()
                del y_tot_bf, attn_out, H_ffn_scaled

                # Stage tensors + extract vision block before deleting official layer shard.
                w8_ready = []
                if not group_already_done:
                    _extract_vision_block_tensors(ckpt, layer_id, vision_dir)
                    w8_ready = _stage_layer_common_and_rank_tensors(
                        ckpt=ckpt,
                        layer_id=layer_id,
                        rank_defs=rank_defs,
                        s_q=s_q_np,
                        s_attn=s_attn_np,
                        s_shw=s_shw_np,
                        s_ffn=s_ffn_np,
                        perm=perm_L,
                        is_w8=is_w8,
                        up_qs=up_qs,
                        up_ss=up_ss,
                        dn_qs=dn_qs,
                        dn_ss=dn_ss,
                        engram_calib_dir=work_dir / "engram_calib",
                        head_full_bf16_parts=head_parts if layer_id == 39 else None,
                        group_staging_dir=group_staging_dir,
                        common_dir=common_dir,
                        vision_dir=vision_dir,
                        w8_staging_dir=w8_staging_dir,
                    )

                close_checkpoint_shard(ckpt, shard_name)
                shard_path.unlink(missing_ok=True)
                del up_qs, up_ss, dn_qs, dn_ss
                gc.collect()
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()

                if group_already_done:
                    free_gb = shutil.disk_usage(work_dir).free / (1 << 30)
                    ram_gb = _ram_avail_gb()
                    print(
                        f"[Phase 3] L{layer_id:02d}/39 [FAST-FWD] {time.monotonic() - tl0:5.1f}s "
                        f"(tot {time.monotonic() - t_start:6.1f}s, free {free_gb:5.1f}G, ram_avail {ram_gb:5.1f}G)",
                        flush=True,
                    )
                    if layer_id in (11, 15, 23):
                        _save_hidden_ckpt(layer_id)
                    continue

                # Record layer stats (sq_active is derived deterministically from layer_stats in Phase 4).
                state["layer_stats"][str(layer_id)] = dict(
                    is_w8=is_w8,
                    cd_iters=cd_iters_up,
                    swsq_experts=swsq_cnt,
                    mean_nmse_up=float(np.mean(nmse_up_list)),
                    mean_nmse_down=float(np.mean(nmse_dn_list)),
                    ep8_imb_before=round(imb_before, 4),
                    ep8_imb_after=round(imb_after, 4),
                    sq=sq_meta,
                )

                mode = "W8-NZ" if is_w8 else f"GPTQ(cd={cd_iters_up},sw={swsq_cnt})"
                free_gb = shutil.disk_usage(work_dir).free / (1 << 30)
                print(
                    f"[Phase 3] L{layer_id:02d}/39 [{mode:18s}] {time.monotonic() - tl0:5.1f}s "
                    f"(attn {t_attn:4.1f}s, tot {time.monotonic() - t_start:6.1f}s, free {free_gb:5.1f}G) | "
                    f"NMSE up={np.mean(nmse_up_list):.5f} dn={np.mean(nmse_dn_list):.5f} | "
                    f"EP8 {imb_before:.2f}->{imb_after:.2f} | "
                    f"SQ q={sq_meta['q']['gain']:+.0f}% a={sq_meta['attn']['gain']:+.0f}% "
                    f"sh={sq_meta['shw']['gain']:+.0f}% ffn={sq_meta['ffn']['gain']:+.0f}%",
                    flush=True,
                )

                # Upload W8 layer shards immediately if this is a W8 layer not yet uploaded.
                if is_w8 and w8_ready and (layer_id not in completed_w8):
                    add_w8: dict[str, Path] = {}
                    for w8_rel, w8_path, w8_rec, w8_meta in w8_ready:
                        _record_shard(state, w8_rel, w8_rec, w8_meta)
                        add_w8[w8_rel] = w8_path
                    if layer_id not in state["completed_w8_layers"]:
                        state["completed_w8_layers"].append(layer_id)
                        completed_w8.add(layer_id)
                    uploader.commit_batch(
                        add_w8, state, f"feat(weights): add L{layer_id:02d} W8 FRACTAL_NZ shards"
                    )
                    for p in add_w8.values():
                        p.unlink(missing_ok=True)
                elif is_w8 and w8_ready:
                    for _, w8_path, _, _ in w8_ready:
                        w8_path.unlink(missing_ok=True)

                # Every 4 layers (L % 4 == 3), merge & upload the 8 layers-XX-YY shards + work caches.
                if layer_id % 4 == 3:
                    add_grp: dict[str, Path] = {}
                    to_delete: list[Path] = []
                    for ri in range(8):
                        rel_g = f"weights/gpu/rank-{ri:02}/layers-{first_g:02}-{first_g + 3:02}.safetensors"
                        dst_g = out_group_dir / rel_g
                        src_list = [
                            group_staging_dir / f"r{ri:02d}_L{lv:02d}.safetensors"
                            for lv in range(first_g, first_g + 4)
                        ]
                        rec, metas = _merge_safetensors_files(src_list, dst_g)
                        for sp in src_list:
                            sp.unlink(missing_ok=True)
                        _record_shard(state, rel_g, rec, metas)
                        add_grp[rel_g] = dst_g
                        to_delete.append(dst_g)

                    # Also bundle the 4 layers' common tensors & vision blocks for resume safety.
                    common_bundle = common_dir / f"g{first_g:02d}.safetensors"
                    _merge_safetensors_files(
                        [
                            common_dir / f"L{lv:02d}.safetensors"
                            for lv in range(first_g, first_g + 4)
                        ],
                        common_bundle,
                    )
                    for lv in range(first_g, first_g + 4):
                        (common_dir / f"L{lv:02d}.safetensors").unlink(missing_ok=True)

                    vis_items: list[tuple[str, str, list[int], np.ndarray]] = []
                    vis_sources: list[Path] = []
                    for lv in range(first_g, first_g + 4):
                        vb = vision_dir / f"vision_block_{lv:02d}.safetensors"
                        if vb.exists():
                            vis_sources.append(vb)
                        bv = vision_dir / f"bias_vl_L{lv:02d}.npy"
                        if bv.exists():
                            arr = np.load(bv).astype("<f4")
                            vis_items.append(
                                (f"layers.{lv}.ffn.gate.bias_vl", "F32", list(arr.shape), arr)
                            )
                            bv.unlink(missing_ok=True)
                    bv_tmp = vision_dir / f"bias_vl_g{first_g:02d}.safetensors"
                    write_safetensors_shard(bv_tmp, vis_items)
                    vis_sources.append(bv_tmp)
                    vision_bundle = vision_dir / f"g{first_g:02d}.safetensors"
                    _merge_safetensors_files(vis_sources, vision_bundle)
                    for p in vis_sources:
                        p.unlink(missing_ok=True)

                    add_grp[f"_work/common_g{first_g:02d}.safetensors"] = common_bundle
                    add_grp[f"_work/vision_g{first_g:02d}.safetensors"] = vision_bundle

                    if first_g not in state["completed_layer_groups"]:
                        state["completed_layer_groups"].append(first_g)
                        completed_groups.add(first_g)
                    uploader.commit_batch(
                        add_grp,
                        state,
                        f"feat(weights): add calibrated layers {first_g:02d}-{first_g + 3:02d} (EP8-balanced)",
                    )
                    for p in to_delete:
                        p.unlink(missing_ok=True)
                    if layer_id in (27, 31, 35):
                        _save_hidden_ckpt(layer_id)
    finally:
        prefetch_pool.shutdown(wait=True)
        ckpt.close()
        _cleanup_hf_local_cache(official_dir)


# ---------------------------------------------------------------------------
# 8. Phase 4: DSpark, Embeddings, Vision, Model-Common, 512K Package & Finalize
# ---------------------------------------------------------------------------


def verify_model_contract(
    model: dict,
    weight_map: dict[str, str],
    manifest_files: dict[str, dict],
    tensor_meta: dict[str, dict],
    constants_set: set[str],
) -> dict:
    """Strict full-coverage + shape/dtype/extent check mirroring Rust plan.rs + validation.rs."""
    # 1. Every shard in weight_map matches manifest_files and tensor inventory is 1:1.
    wm_shards = set(weight_map.values())
    if wm_shards != set(manifest_files.keys()):
        raise RuntimeError(
            f"Shard set mismatch: weight_map={len(wm_shards)} vs manifest={len(manifest_files)}"
        )
    observed: dict[str, str] = {}
    for shard, rec in manifest_files.items():
        if rec["bytes"] >= 4 << 30:
            raise RuntimeError(f"Shard {shard} exceeds 4 GiB")
        for tname in rec["tensors"]:
            if tname in observed:
                raise RuntimeError(f"Duplicate tensor {tname} across {observed[tname]} and {shard}")
            observed[tname] = shard
    if observed != weight_map:
        missing = sorted(set(weight_map) - set(observed))[:5]
        extra = sorted(set(observed) - set(weight_map))[:5]
        raise RuntimeError(
            f"weight_map vs manifest_files mismatch: missing={missing}, extra={extra}"
        )

    # 2. Every prepared_tensor in model.ranks and model.vision matches exact dtype/shape/bytes.
    checked = 0
    for r in model["ranks"]:
        for b in r["buffers"]:
            pt = b.get("prepared_tensor")
            if pt is None:
                continue
            tn = pt["name"]
            if tn not in weight_map:
                raise RuntimeError(f"Missing prepared_tensor in weight_map: {tn} (buf {b['name']})")
            tm = tensor_meta[tn]
            if (
                tm["dtype"] != pt["dtype"]
                or tm["shape"] != pt["shape"]
                or tm["bytes"] != b["bytes"]
            ):
                raise RuntimeError(
                    f"Binding mismatch for {tn}: exported={tm} vs plan=({pt['dtype']}, {pt['shape']}, {b['bytes']})"
                )
            checked += 1
    if model.get("vision"):
        for b in model["vision"].get("buffers", []):
            pt = b.get("prepared_tensor")
            if pt is None:
                continue
            tn = pt["name"]
            if tn not in weight_map:
                raise RuntimeError(f"Missing vision prepared_tensor: {tn}")
            tm = tensor_meta[tn]
            if (
                tm["dtype"] != pt["dtype"]
                or tm["shape"] != pt["shape"]
                or tm["bytes"] != b["bytes"]
            ):
                raise RuntimeError(f"Vision binding mismatch for {tn}: {tm} vs {pt}")
            checked += 1

    # 3. Verify all preserved constants are strictly allowlisted.
    illegal = [c for c in constants_set if not is_allowed_constant_tensor(c)]
    if illegal:
        raise RuntimeError(f"Non-constant legacy tensors leaked: {illegal[:5]}")

    # 4. Required special tensors: embed, mtp.0.embed, 96 host shards, vision.safetensors.
    for req in ("embed.weight", "mtp.0.embed.weight"):
        if req not in weight_map:
            raise RuntimeError(f"Missing required embedding tensor: {req}")
    host_shards = [f for f in manifest_files if f.startswith("weights/host/")]
    if len(host_shards) != 96:
        raise RuntimeError(f"Expected 96 host Engram shards, found {len(host_shards)}")
    if (
        "vision.safetensors" not in manifest_files
        or len(manifest_files["vision.safetensors"]["tensors"]) != 309
    ):
        raise RuntimeError("Expected vision.safetensors with exactly 309 tensors")

    return dict(
        shards=len(manifest_files),
        tensors=len(weight_map),
        checked_bindings=checked,
        preserved_constants=len(constants_set),
        total_bytes=sum(r["bytes"] for r in manifest_files.values()),
    )


def _update_w8_buffer_bindings(model: dict, w8_layers: list[int]) -> None:
    """Ensure rank buffer prepared_tensor dtype/shape/bytes match target W8 (NZ) / W4 (TNZ)."""
    w8_set = set(w8_layers)
    for r in model["ranks"]:
        bmap = {b["name"]: b for b in r["buffers"]}
        for layer in range(40):
            is_w8 = layer in w8_set
            for pfx, k, n in (
                (f"w.L{layer}.['w1', 'w3']", 5120, 4608),
                (f"w.L{layer}.['w2']", 2304, 5120),
            ):
                p_buf = bmap[pfx + ".packed"]
                s_buf = bmap[pfx + ".scale"]
                a_buf = bmap[pfx + ".assist"]
                if is_w8:
                    p_buf.update(
                        bytes=48 * k * n,
                        prepared_tensor=dict(
                            name=p_buf["prepared_tensor"]["name"],
                            dtype="I8",
                            shape=[48, n // 32, k // 16, 16, 32],
                        ),
                    )
                    s_buf.update(
                        bytes=48 * n * 2,
                        prepared_tensor=dict(
                            name=s_buf["prepared_tensor"]["name"],
                            dtype="BF16",
                            shape=[48, n],
                        ),
                    )
                else:
                    p_buf.update(
                        bytes=48 * k * n // 2,
                        prepared_tensor=dict(
                            name=p_buf["prepared_tensor"]["name"],
                            dtype="I8",
                            shape=[48, k // 64, n // 16, 16, 32],
                        ),
                    )
                    s_buf.update(
                        bytes=48 * n * 8,
                        prepared_tensor=dict(
                            name=s_buf["prepared_tensor"]["name"],
                            dtype="U64",
                            shape=[48, 1, n],
                        ),
                    )
                a_buf.update(
                    bytes=48 * n * 4,
                    prepared_tensor=dict(
                        name=a_buf["prepared_tensor"]["name"],
                        dtype="F32",
                        shape=[48, n],
                    ),
                )


def run_phase4_finalize(
    *,
    source_repo: str,
    base_repo: str,
    target_repo: str,
    official_dir: Path,
    base_meta_dir: Path,
    base_exec_dir: Path,
    model: dict,
    base_index: dict,
    w8_layers: list[int],
    cd_layers: list[int],
    work_dir: Path,
    uploader: HFReleaseUploader,
    state: dict,
    token: str | None,
    dev: str,
) -> dict:
    """Export DSpark, embeddings, vision, model-common, 512K compact package, and finalize HF repo."""
    import torch

    t0 = time.monotonic()
    final_dir = work_dir / "final_staging"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.mkdir(parents=True)

    cache_dir = work_dir / "native-cache"
    ckpt = Checkpoint(official_dir, Decoder(cache_dir))
    rank_defs = [{b["name"]: b for b in r["buffers"]} for r in model["ranks"]]
    constants = fetch_base_constants(
        base_repo, model, base_index, token, work_dir / "constants.bin"
    )
    const_names = set(constants.keys())

    add_weights: dict[str, Path] = {}
    try:
        # 1. Embeddings (target + DSpark shared)
        emb_bf16 = to_bf16_u16(ckpt.matrix("embed.weight"))
        for rel, tname in (
            ("weights/shared/embedding.safetensors", "embed.weight"),
            ("weights/dspark/embedding.safetensors", "mtp.0.embed.weight"),
        ):
            p = final_dir / rel
            rec = write_safetensors_shard(p, [(tname, "BF16", list(emb_bf16.shape), emb_bf16)])
            _record_shard(state, rel, rec, [(tname, "BF16", list(emb_bf16.shape), emb_bf16.nbytes)])
            add_weights[rel] = p
        del emb_bf16

        # 2. DSpark shared + 8 rank shards (mtp.0/1/2 exact-grid W8 transposed_nz)
        dspark_shared_items: list[tuple[str, str, list[int], np.ndarray | bytes]] = []
        dspark_rank_items: list[list[tuple[str, str, list[int], np.ndarray]]] = [
            [] for _ in range(8)
        ]

        def add_ds_shared(buf_name: str, arr: np.ndarray, dtype: str):
            if buf_name not in rank_defs[0]:
                return
            tname = rank_defs[0][buf_name]["prepared_tensor"]["name"]
            arr_c = np.ascontiguousarray(arr)
            dspark_shared_items.append((tname, dtype, list(arr_c.shape), arr_c))

        def add_ds_rank(ri: int, buf_name: str, arr: np.ndarray, dtype: str):
            tname = rank_defs[ri][buf_name]["prepared_tensor"]["name"]
            arr_c = np.ascontiguousarray(arr)
            dspark_rank_items[ri].append((tname, dtype, list(arr_c.shape), arr_c))

        # DSpark constants referenced in model.json
        for name, (dt, sh, raw) in sorted(constants.items()):
            if base_index["weight_map"].get(name) == "weights/dspark/shared.safetensors":
                dspark_shared_items.append((name, dt, sh, raw))

        add_ds_shared(
            "dspark.warm_decode.w.mtp.0.main_proj.weight.0-5120.0-15360.bf16",
            to_bf16_u16(ckpt.matrix("mtp.0.main_proj.weight")),
            "BF16",
        )
        add_ds_shared(
            "dspark.warm_decode.w.mtp.0.main_norm.weight.0-5120.0-1.f32",
            ckpt.read("mtp.0.main_norm.weight").reshape(5120, 1).astype("<f4"),
            "F32",
        )
        add_ds_shared(
            "dspark.draft.w.mtp.2.norm.weight.0-5120.0-1.f32",
            ckpt.read("mtp.2.norm.weight").reshape(5120, 1).astype("<f4"),
            "F32",
        )
        add_ds_shared(
            "dspark.draft.w.mtp.2.markov_head.embed.weight.0-129280.0-256.bf16",
            to_bf16_u16(ckpt.matrix("mtp.2.markov_head.embed.weight")),
            "BF16",
        )
        add_ds_shared(
            "dspark.draft.w.mtp.2.confidence_head.proj.weight.0-1.0-5376.f32",
            ckpt.matrix("mtp.2.confidence_head.proj.weight").reshape(1, 5376).astype("<f4"),
            "F32",
        )

        # Shared head.weight (mtp.2.head) + markov_head.head
        head_full = ckpt.matrix("head.weight")
        mh_full = ckpt.matrix("mtp.2.markov_head.head.weight")
        for ri in range(8):
            add_ds_rank(
                ri,
                f"dspark.draft.w.mtp.2.head.weight.{ri * 16160}-16160.0-5120.f32",
                bf16_parts(head_full[ri * 16160 : (ri + 1) * 16160]).astype("<u2"),
                "BF16",
            )
            add_ds_rank(
                ri,
                f"dspark.draft.w.mtp.2.markov_head.head.weight.{ri * 16160}-16160.0-256.f32",
                bf16_exact(mh_full[ri * 16160 : (ri + 1) * 16160])[None, ...].astype("<u2"),
                "BF16",
            )
        del head_full, mh_full

        with torch.inference_mode():
            for di in range(3):
                dl = 40 + di
                mp = f"mtp.{di}"
                add_ds_shared(
                    f"dspark.warm_decode.w.{mp}.attn.kv_norm.weight.0-512.0-1.f32",
                    ckpt.read(f"{mp}.attn.kv_norm.weight").reshape(512, 1).astype("<f4"),
                    "F32",
                )
                q_wkv, s_wkv = quantize_per_channel_i8_f32(ckpt.matrix(f"{mp}.attn.wkv.weight"))
                add_ds_shared(
                    f"dspark.warm_decode.w.{mp}.attn.wkv.weight.0-512.0-5120.i8", q_wkv, "I8"
                )
                add_ds_shared(
                    f"dspark.warm_decode.w.{mp}.attn.wkv.weight_scale.0-512.0-1.f32", s_wkv, "F32"
                )
                for kind in ("attn", "ffn"):
                    add_ds_shared(
                        f"dspark.draft.w.{mp}.hc_{kind}_scale",
                        _pad_1d(ckpt.read(f"{mp}.hc_{kind}_scale"), 8),
                        "F32",
                    )
                    add_ds_shared(
                        f"dspark.draft.w.{mp}.hc_{kind}_base",
                        _pad_1d(ckpt.read(f"{mp}.hc_{kind}_base"), 32),
                        "F32",
                    )
                for bname, key, shape in (
                    (
                        f"dspark.draft.w.{mp}.attn_norm.weight.0-5120.0-1.f32",
                        f"{mp}.attn_norm.weight",
                        (5120, 1),
                    ),
                    (
                        f"dspark.draft.w.{mp}.attn.q_norm.weight.0-1280.0-1.f32",
                        f"{mp}.attn.q_norm.weight",
                        (1280, 1),
                    ),
                    (
                        f"dspark.draft.w.{mp}.ffn_norm.weight.0-5120.0-1.f32",
                        f"{mp}.ffn_norm.weight",
                        (5120, 1),
                    ),
                    (
                        f"dspark.draft.w.{mp}.ffn.gate.bias.0-128.0-1.f32",
                        f"{mp}.ffn.gate.bias",
                        (128, 1),
                    ),
                ):
                    add_ds_shared(bname, ckpt.read(key).reshape(shape).astype("<f4"), "F32")

                q_wqa, s_wqa = quantize_per_channel_i8_f32(ckpt.matrix(f"{mp}.attn.wq_a.weight"))
                add_ds_shared(f"dspark.draft.w.{mp}.attn.wq_a.weight.0-1280.0-5120.i8", q_wqa, "I8")
                add_ds_shared(
                    f"dspark.draft.w.{mp}.attn.wq_a.weight_scale.0-1280.0-1.f32", s_wqa, "F32"
                )

                wqb_full = ckpt.matrix(f"{mp}.attn.wq_b.weight")
                sink_full = ckpt.read(f"{mp}.attn.attn_sink").astype("<f4")
                woa_full = ckpt.matrix(f"{mp}.attn.wo_a.weight")
                wob_full = ckpt.matrix(f"{mp}.attn.wo_b.weight")
                (sh_w1_q, sh_w1_s), (sh_w3_q, sh_w3_s), (sh_w2_q, sh_w2_s) = (
                    quantize_per_channel_i8_f32(ckpt.matrix(f"{mp}.ffn.shared_experts.{k}.weight"))
                    for k in ("w1", "w3", "w2")
                )
                add_ds_shared(
                    f"dspark.draft.w.{mp}.ffn.shared_experts.w2.weight_scale.0-5120.0-1.f32",
                    sh_w2_s,
                    "F32",
                )

                for ri in range(8):
                    q_wqb, s_wqb = quantize_per_channel_i8_f32(
                        wqb_full[ri * 4096 : (ri + 1) * 4096]
                    )
                    sh_up = np.concatenate(
                        [sh_w1_q[ri * 288 : (ri + 1) * 288], sh_w3_q[ri * 288 : (ri + 1) * 288]],
                        axis=0,
                    )
                    sh_sc = np.concatenate(
                        [
                            sh_w1_s[ri * 288 : (ri + 1) * 288, 0],
                            sh_w3_s[ri * 288 : (ri + 1) * 288, 0],
                        ],
                        axis=0,
                    )
                    add_ds_rank(
                        ri,
                        f"dspark.draft.w.{mp}.attn.wq_b.weight.{ri * 4096}-4096.0-1280.i8",
                        q_wqb,
                        "I8",
                    )
                    add_ds_rank(
                        ri,
                        f"dspark.draft.w.{mp}.attn.wq_b.weight_scale.{ri * 4096}-4096.0-1.f32",
                        s_wqb,
                        "F32",
                    )
                    add_ds_rank(
                        ri,
                        f"dspark.draft.w.{mp}.attn.attn_sink.{ri * 8}-8.0-1.f32",
                        sink_full[ri * 8 : (ri + 1) * 8].reshape(8, 1),
                        "F32",
                    )
                    add_ds_rank(
                        ri,
                        f"dspark.draft.w.{mp}.attn.wo_a.weight.{ri * 1024}-1024.0-4096.bf16",
                        to_bf16_u16(woa_full[ri * 1024 : (ri + 1) * 1024]),
                        "BF16",
                    )
                    add_ds_rank(
                        ri,
                        f"dspark.draft.w.{mp}.attn.wo_b.weight.0-5120.{ri * 1024}-1024.bf16",
                        to_bf16_u16(wob_full[:, ri * 1024 : (ri + 1) * 1024]),
                        "BF16",
                    )
                    add_ds_rank(ri, f"dspark.draft.w.shared.{dl}.{ri}.up", sh_up, "I8")
                    add_ds_rank(ri, f"dspark.draft.w.shared.{dl}.{ri}.scale", sh_sc, "F32")
                    add_ds_rank(
                        ri,
                        f"dspark.draft.w.shared.{dl}.{ri}.down",
                        sh_w2_q[:, ri * 288 : (ri + 1) * 288],
                        "I8",
                    )

                    # Exact-grid W8 transposed_nz for 16 routed experts on this rank
                    up_q_list, up_s_list, dn_q_list, dn_s_list = [], [], [], []
                    for local_e in range(16):
                        ep = f"{mp}.ffn.experts.{ri * 16 + local_e}"
                        w_up = torch.from_numpy(
                            np.concatenate(
                                [ckpt.matrix(f"{ep}.w1.weight"), ckpt.matrix(f"{ep}.w3.weight")],
                                axis=0,
                            )
                        ).to(dev)
                        s_up_ue = np.concatenate(
                            [ckpt.read(f"{ep}.w1.scale"), ckpt.read(f"{ep}.w3.scale")], axis=0
                        )
                        qu, su, _ = quantize_exact_w8_device(w_up, s_up_ue)
                        del w_up
                        up_q_list.append(qu)
                        up_s_list.append(su)

                        w_dn = torch.from_numpy(ckpt.matrix(f"{ep}.w2.weight")).to(dev)
                        qd, sd, _ = quantize_exact_w8_device(w_dn, ckpt.read(f"{ep}.w2.scale"))
                        del w_dn
                        dn_q_list.append(qd)
                        dn_s_list.append(sd)

                    for pfx, qs_l, ss_l, out_dim in (
                        (f"dspark.draft.w.L{dl}.['w1', 'w3']", up_q_list, up_s_list, 4608),
                        (f"dspark.draft.w.L{dl}.['w2']", dn_q_list, dn_s_list, 5120),
                    ):
                        w_tnz = int8_transposed_nz_from_kn(np.stack(qs_l, axis=0))
                        add_ds_rank(ri, pfx + ".packed", w_tnz, "I8")
                        add_ds_rank(ri, pfx + ".scale", np.stack(ss_l, axis=0), "BF16")
                        add_ds_rank(
                            ri, pfx + ".assist", np.zeros((16, out_dim), dtype="<f4"), "F32"
                        )

        ds_shared_rel = "weights/dspark/shared.safetensors"
        ds_shared_path = final_dir / ds_shared_rel
        ds_shared_rec = write_safetensors_shard(ds_shared_path, dspark_shared_items)
        _record_shard(
            state,
            ds_shared_rel,
            ds_shared_rec,
            [
                (n, dt, sh, len(d) if isinstance(d, (bytes, bytearray)) else d.nbytes)
                for n, dt, sh, d in dspark_shared_items
            ],
        )
        add_weights[ds_shared_rel] = ds_shared_path

        for ri in range(8):
            rel = f"weights/dspark/rank-{ri:02}-layers-40-42.safetensors"
            p = final_dir / rel
            rec = write_safetensors_shard(p, dspark_rank_items[ri])
            _record_shard(
                state,
                rel,
                rec,
                [(n, dt, sh, arr.nbytes) for n, dt, sh, arr in dspark_rank_items[ri]],
            )
            add_weights[rel] = p

        # 3. Vision shard (309 tensors: patch_embed/aligner/markers + 32 blocks + 40 bias_vl + 3 mtp bias_vl)
        cfg_official = json.loads((official_dir / "config.json").read_text())
        vis_shapes = tensor_shapes(cfg_official)
        vis_head_items: list[tuple[str, str, list[int], np.ndarray]] = []
        for name, exp_sh in sorted(vis_shapes.items()):
            if name.startswith("vision.blocks."):
                continue
            raw = ckpt.matrix(name) if name.endswith(".weight") else ckpt.read(name)
            if list(raw.shape) != exp_sh:
                raise ValueError(f"Vision tensor {name} shape {list(raw.shape)} != {exp_sh}")
            bf16 = to_bf16_u16(raw)
            if name == "vision.patch_embed.proj.weight":
                padded_w = (exp_sh[1] + 127) // 128 * 128
                padded = np.zeros((exp_sh[0], padded_w), dtype="<u2")
                padded[:, : exp_sh[1]] = bf16
                bf16 = padded
            vis_head_items.append((name, "BF16", list(bf16.shape), bf16))
        for di in range(3):
            name = f"mtp.{di}.ffn.gate.bias_vl"
            vals = ckpt.read(name).astype("<f4")
            vis_head_items.append((name, "F32", list(vals.shape), vals))

        vis_head_file = final_dir / "vis_head.safetensors"
        write_safetensors_shard(vis_head_file, vis_head_items)
        vis_merge_list = [vis_head_file] + [
            work_dir / "vision_staging" / f"g{g0:02d}.safetensors" for g0 in range(0, 40, 4)
        ]
        vis_path = final_dir / "vision.safetensors"
        vis_rec, vis_metas = _merge_safetensors_files(vis_merge_list, vis_path)
        vis_head_file.unlink(missing_ok=True)
        _record_shard(state, "vision.safetensors", vis_rec, vis_metas)
        add_weights["vision.safetensors"] = vis_path

        ascend_cfg = json.loads((base_meta_dir / "config.json").read_text())
        vision_cert = certify_values(vis_path, ascend_cfg)
        print(f"[Phase 4] Vision certified: max_v={vision_cert['maximum']:.2f} < 65504", flush=True)

        # 4. Model-common shard (global norm.weight + 9 referenced constants + 10 layer-group bundles)
        common_extra: list[tuple[str, str, list[int], np.ndarray | bytes]] = []
        norm_tname = rank_defs[0]["w.norm.weight.0-5120.0-1.f32"]["prepared_tensor"]["name"]
        norm_arr = ckpt.read("norm.weight").reshape(5120, 1).astype("<f4")
        common_extra.append((norm_tname, "F32", [5120, 1], norm_arr))
        for name, (dt, sh, raw) in sorted(constants.items()):
            if base_index["weight_map"].get(name) == "weights/shared/model-common.safetensors":
                common_extra.append((name, dt, sh, raw))
        common_extra_file = final_dir / "common_extra.safetensors"
        write_safetensors_shard(common_extra_file, common_extra)
        common_merge_list = [common_extra_file] + [
            work_dir / "common_layers" / f"g{g0:02d}.safetensors" for g0 in range(0, 40, 4)
        ]
        common_rel = "weights/shared/model-common.safetensors"
        common_path = final_dir / common_rel
        common_rec, common_metas = _merge_safetensors_files(common_merge_list, common_path)
        common_extra_file.unlink(missing_ok=True)
        _record_shard(state, common_rel, common_rec, common_metas)
        add_weights[common_rel] = common_path

        # 5. Build refreshed package-embedded data/draft_*.bin weights from 1214.
        draft_data_overrides = build_draft_package_data(ckpt)
    finally:
        ckpt.close()

    # 6. Full-coverage & contract verification BEFORE uploading final weight shards!
    proof = verify_model_contract(
        model, state["weight_map"], state["manifest_files"], state["tensor_meta"], const_names
    )
    print(f"[Phase 4] Full-coverage contract verified: {json.dumps(proof)}", flush=True)

    # 7. Upload the remaining 13 weight shards in 1 commit (~24 GiB) and delete locally.
    uploader.commit_batch(
        add_weights,
        state,
        "feat(weights): add embeddings, DSpark W8-TNZ, vision (309), and model-common",
    )
    for p in add_weights.values():
        p.unlink(missing_ok=True)

    # 8. Build model.safetensors.index.json, compact 512K execution package, and all metadata!
    meta_dir = work_dir / "final_meta"
    if meta_dir.exists():
        shutil.rmtree(meta_dir)
    meta_dir.mkdir(parents=True)

    # Static frontend & attribution files
    shutil.copyfile(base_meta_dir / "config.json", meta_dir / "config.json")
    shutil.copyfile(base_meta_dir / "generation_config.json", meta_dir / "generation_config.json")
    shutil.copyfile(official_dir / "tokenizer.json", meta_dir / "tokenizer.json")
    shutil.copyfile(official_dir / "tokenizer_config.json", meta_dir / "tokenizer_config.json")
    tpl_path = ROOT / "python/orinfer_build/models/deepseek_v41/templates/chat.jinja"
    shutil.copyfile(tpl_path, meta_dir / "chat_template.jinja")
    shutil.copyfile(official_dir / "LICENSE", meta_dir / "LICENSE")
    shutil.copyfile(official_dir / "README.md", meta_dir / "SOURCE-README.md")

    # model.safetensors.index.json
    layout = json.loads((base_exec_dir / model["engram"]["file"]).read_text())
    row_records = {}
    logical_shapes = {}
    for l_info in layout["layers"]:
        el = int(l_info["layer"])
        epfx = f"layers.{el}.engram.embed"
        parts = [f"{epfx}.records.part{i:04}" for i in range(48)]
        row_records[epfx] = dict(format="i8-f32-g32-v1", parts=parts)
        logical_shapes[f"{epfx}.weight"] = [int(l_info["rows"]), 256]
        logical_shapes[f"{epfx}.scale"] = [int(l_info["rows"]), 8]
    logical_shapes.update(tensor_shapes(ascend_cfg))

    index_doc = dict(
        metadata=dict(
            format="orinfer-a2-physical-v1",
            w4_layout="transposed_nz",
            host_row_layout="i8-f32-g32-v1",
            fp32_head_layout="bf16-residual3",
            markov_bias_layout="bf16-exact",
        ),
        weight_map=dict(sorted(state["weight_map"].items())),
        row_shards={},
        row_records=row_records,
    )
    index_path = meta_dir / "model.safetensors.index.json"
    atomic_json(index_path, index_doc)

    # Update model.json index & config SHA256, repack compact 512K .tar.xz!
    model["index"] = dict(file="model.safetensors.index.json", sha256=file_hash(index_path))
    model["config"] = dict(file="config.json", sha256=file_hash(meta_dir / "config.json"))
    exec_archive = meta_dir / DEFAULT_EXEC_ARCHIVE_NAME
    exec_digest, _ = repack_compact_execution_package(
        base_exec_dir,
        model,
        work_dir / "compact_exec_out",
        data_overrides=draft_data_overrides,
        archive_path=exec_archive,
    )
    exec_archive_sha = file_hash(exec_archive)
    print(
        f"[Phase 4] Built compact 512K execution package: digest={exec_digest} "
        f"({exec_archive.stat().st_size / (1 << 20):.2f} MiB)",
        flush=True,
    )

    # cache/model.json
    desc = json.loads((base_meta_dir / "cache/model.json").read_text())
    desc["execution_package"] = exec_digest
    desc["frontend_assets"] = {
        name: file_hash(meta_dir / name)
        for name in ("tokenizer.json", "chat_template.jinja", "generation_config.json")
    }
    (meta_dir / "cache").mkdir(exist_ok=True)
    atomic_json(meta_dir / "cache/model.json", desc)

    # ep8-placement.json
    counts_mat = np.stack(
        [np.asarray(state["routing_counts"][str(i)], dtype=np.float64) for i in range(40)], axis=0
    )
    imbs_before = [rank_imbalance(counts_mat[i], list(range(384)), 8) for i in range(40)]
    imbs_after = [rank_imbalance(counts_mat[i], state["ep8_perms"][str(i)], 8) for i in range(40)]
    ep8_summary = dict(
        layers=40,
        num_ranks=8,
        mean_imbalance_before=round(float(np.mean(imbs_before)), 4),
        max_imbalance_before=round(float(np.max(imbs_before)), 4),
        mean_imbalance_after=round(float(np.mean(imbs_after)), 4),
        max_imbalance_after=round(float(np.max(imbs_after)), 4),
    )
    atomic_json(
        meta_dir / "ep8-placement.json",
        dict(
            schema_version=1,
            summary=ep8_summary,
            perms={str(i): state["ep8_perms"][str(i)] for i in range(40)},
        ),
    )
    atomic_json(meta_dir / "sensitivity-audit.json", state["audit"])

    # release-manifest.json
    base_manifest = json.loads((base_meta_dir / "release-manifest.json").read_text())
    engram_rel_l2 = (
        math.sqrt(state["engram_stats"]["err"] / state["engram_stats"]["energy"])
        if state["engram_stats"]["energy"] > 0.0
        else 0.0
    )
    sq_active = {
        k: sum(
            1
            for lv in range(40)
            if float(state["layer_stats"].get(str(lv), {}).get("sq", {}).get(k, {}).get("a", 0.0))
            > 0.0
        )
        for k in ("q", "attn", "shw", "ffn")
    }
    manifest_doc = deepcopy(base_manifest)
    manifest_doc.update(
        schema_version=1,
        source_package=exec_digest,
        files=dict(sorted(state["manifest_files"].items())),
        logical_shapes=logical_shapes,
        w4_layout="transposed_nz",
        host_row_layout="i8-f32-g32-v1",
        vision_value_compute=vision_cert,
        engram_quant_rel_l2=engram_rel_l2,
        norot_upgrade=dict(
            basis="unrotated-official-native-grid",
            full_refresh=True,
            source_checkpoint=source_repo,
            w8_expert_layers=sorted(w8_layers),
            cd_expert_layers=sorted(cd_layers),
            bf16_qkv_layers=list(KV_SOURCE_LAYERS),
            draft_mode="full_w8",
            smoothquant_calibrated=True,
            smoothquant_active_layers=sq_active,
            rewritten_shards=len(state["manifest_files"]),
            hardlinked_shards=0,
        ),
        w8_layout=dict(
            target_w8_layers=sorted(w8_layers),
            target="nz",
            dspark_layers_40_42="transposed_nz",
        ),
        ep8_expert_placement=True,
    )
    atomic_json(meta_dir / "release-manifest.json", manifest_doc)

    # publication.json
    w8_tag = "".join(f"l{l}" for l in sorted(w8_layers))
    pub_doc = dict(
        schema_version=2,
        runtime_version="0.5.1",
        source_checkpoint=source_repo,
        execution_package=exec_digest,
        execution_archive=DEFAULT_EXEC_ARCHIVE_NAME,
        execution_archive_sha256=exec_archive_sha,
        quantization_format=f"norot-sq-gptq-w4-{w8_tag}-w8-fractal-nz-ep8-kvsrc-bf16-draft-w8-tr-nz",
        weight_shards=len(state["manifest_files"]),
        container_bytes=proof["total_bytes"],
        features=["text", "thinking", "tools", "images", "multi-image", "dspark"],
        backend="ascend910b",
        cann="9.2",
        glibc_minimum="2.34",
    )
    atomic_json(meta_dir / "publication.json", pub_doc)

    # README.md
    readme_text = _render_readme(
        source_repo=source_repo,
        target_repo=target_repo,
        exec_digest=exec_digest,
        exec_archive_sha=exec_archive_sha,
        w8_layers=sorted(w8_layers),
        cd_layers=sorted(cd_layers),
        proof=proof,
        ep8_summary=ep8_summary,
        engram_rel_l2=engram_rel_l2,
        vision_max_v=vision_cert["maximum"],
    )
    (meta_dir / "README.md").write_text(readme_text)

    # SHA256SUMS across ALL 205 shards + all metadata files
    sha_entries: dict[str, str] = {
        rel: rec["sha256"] for rel, rec in state["manifest_files"].items()
    }
    for p in sorted(meta_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(meta_dir))
        if rel == "SHA256SUMS":
            continue
        sha_entries[rel] = file_hash(p)
    (meta_dir / "SHA256SUMS").write_text(
        "".join(f"{sha_entries[k]}  {k}\n" for k in sorted(sha_entries))
    )

    # Final atomic HF commit: add all metadata + compact execution package & delete `_work/`!
    final_add = {
        str(p.relative_to(meta_dir)): p for p in sorted(meta_dir.rglob("*")) if p.is_file()
    }
    uploader.commit_batch(
        final_add,
        state=None,
        message=(
            f"feat(release): finalize DeepSeek-V4.1-Flash-1214 Orinfer A2 W4A8 "
            f"(512K, exec={exec_digest[:12]}, w8={sorted(w8_layers)})"
        ),
        delete_paths=["_work/"],
        include_state=False,
    )

    summary = dict(
        target_repo=target_repo,
        execution_package=exec_digest,
        execution_archive=DEFAULT_EXEC_ARCHIVE_NAME,
        execution_archive_sha256=exec_archive_sha,
        w8_layers=sorted(w8_layers),
        cd_layers=sorted(cd_layers),
        engram_rel_l2=round(engram_rel_l2, 6),
        vision_max_v=round(vision_cert["maximum"], 2),
        ep8_summary=ep8_summary,
        proof=proof,
        phase4_s=round(time.monotonic() - t0, 1),
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _render_readme(
    *,
    source_repo: str,
    target_repo: str,
    exec_digest: str,
    exec_archive_sha: str,
    w8_layers: list[int],
    cd_layers: list[int],
    proof: dict,
    ep8_summary: dict,
    engram_rel_l2: float,
    vision_max_v: float,
) -> str:
    w8_str = ", ".join(f"L{l:02d}" for l in w8_layers)
    cd_str = ", ".join(f"L{l:02d}" for l in cd_layers)
    gib = proof["total_bytes"] / (1 << 30)
    return f"""---
license: mit
base_model: {source_repo}
base_model_relation: quantized
pipeline_tag: text-generation
language:
- zh
- en
tags:
- orinfer
- ascend910b
- w4a8
- smoothquant
- gptq
- safetensors
- dspark
- vision
inference: false
---

# DeepSeek-V4.1-Flash-1214 — Orinfer A2 W4A8 (`v0.5.1`-Compatible, 512K Context, EP8-Balanced + INT8 `FRACTAL_NZ` W8)

Full-refresh native Ascend 910B (TP8, CANN 9.2, Linux aarch64, glibc 2.34+) activation-calibrated quantized weights for **`{source_repo}`**, built with 100% refreshed weights (zero legacy 1017 weight inheritance) and supporting a **512K (`524,288` tokens) context window**, text, thinking, DSML tools, single/multi-image vision, and DSpark speculative decoding.

## Matching Execution Package (512K Compact `.tar.xz`)

```text
{exec_digest}
```

- **Bundled compact execution archive**: `{DEFAULT_EXEC_ARCHIVE_NAME}` (`sha256: {exec_archive_sha}`)
- **Weight shards**: `{proof["shards"]}` safetensors containers (`{gib:.2f} GiB` total, `{proof["tensors"]}` tensors, `{proof["preserved_constants"]}` immutable constants)

## Quantization & Full-Refresh Summary

- **Unrotated Native-Grid Activation-Calibrated Backbone**: 262,144-token (`256 × 1024`, eval-disjoint multi-domain corpus) SmoothQuant across all 40 layers (`q_norm`, `attn_norm`, TP8 `shared_experts`, W4A8-gated `ffn_norm`, per-expert SwiGLU) + routing-weight-exact Act-Order Blocked Hessian-GPTQ + exact closed-form H-optimal scales (`CD=1` on `{cd_str}`).
- **Data-Driven Sensitive-Layer W8 Protection**: Exact-grid lossless INT8 standard `FRACTAL_NZ` (`[48, N/32, K/16, 16, 32]`) on `{w8_str}` selected by 40-layer W4A8 residual-impact sensitivity audit (`sensitivity-audit.json`); BF16 KV-source projections on `L02, L08, L14, L20`.
- **EP8 Load-Balanced Expert Placement**: Deterministic per-layer LPT + 2-opt permutation across all 40 MoE layers (`mean imbalance {ep8_summary["mean_imbalance_before"]:.3f} -> {ep8_summary["mean_imbalance_after"]:.3f}`, `max {ep8_summary["max_imbalance_before"]:.3f} -> {ep8_summary["max_imbalance_after"]:.3f}`, recorded in `ep8-placement.json`).
- **Host Engram (`96` shards, `i8-f32-g32-v1`)**: Full C11 OpenMP group-32 INT8 + LS scale refresh from 1214 (`rel L2 = {engram_rel_l2:.6f}`).
- **DSpark (`mtp.0/1/2`)**: Full exact-grid INT8 `transposed_nz` (`[16, K/32, N/16, 16, 32]`) routed experts + refreshed package-embedded `data/draft_*.bin` mHC/gate weights.
- **Vision (`vision.safetensors`, `309` tensors)**: Full BF16 ViT/Aligner/markers + EP8-permuted `gate.bias_vl`, offline FP16 V-range certified (`max_v = {vision_max_v:.2f} < 65504`).

## Usage (Ascend 910B TP8)

```bash
hf download {target_repo} --local-dir ./DeepSeek-V4.1-Flash-1214-Orinfer-A2-W4A8
bin/orinfer package install ./DeepSeek-V4.1-Flash-1214-Orinfer-A2-W4A8/{DEFAULT_EXEC_ARCHIVE_NAME}
bin/orinfer validate-model ./DeepSeek-V4.1-Flash-1214-Orinfer-A2-W4A8

source /usr/local/Ascend/cann/set_env.sh
export ASCEND_COREDUMP_SIGNAL=none
export ORINFER_A2_HOST_TABLE_MIB=212000
export ORINFER_VISION_CACHE_MIB=1024
export HCCL_OP_EXPANSION_MODE=AIV HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_EXEC_TIMEOUT=120
bin/orinfer serve ./DeepSeek-V4.1-Flash-1214-Orinfer-A2-W4A8 \\
  --model deepseek-v4.1 --listen 127.0.0.1:8088 \\
  --mtp-drafts auto --max-speculative-tokens 0 --graph full \\
  --prefix-cache-mib 8192 --kv-offload-mib 262144 \\
  --request-body-mib 64
```

## Attribution

Model weights retain the upstream MIT license in `LICENSE`; upstream model documentation is preserved in `SOURCE-README.md`. Orinfer is licensed under LGPL-3.0-or-later.
"""


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-repo", default=DEFAULT_SOURCE_REPO)
    ap.add_argument("--base-repo", default=DEFAULT_BASE_REPO)
    ap.add_argument("--target-repo", required=True)
    ap.add_argument("--exec-url", default=DEFAULT_EXEC_URL)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/work"))
    ap.add_argument("--num-seqs", type=int, default=256)
    ap.add_argument("--audit-seqs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--w8-policy", choices=["top-impact", "tail-39"], default="top-impact")
    ap.add_argument("--engram-batch-size", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu_name = torch.cuda.get_device_name(dev)
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1 << 30)
        tl_mod = _get_tilelang_quant(dev)
        tl_tag = "TileLang=ON" if tl_mod is not None else "TileLang=OFF (PyTorch fallback)"
        print(
            f"Running on {dev}: {gpu_name} ({vram_gb:.1f} GiB VRAM, TF32=False, {tl_tag})",
            flush=True,
        )
    else:
        print("Running on CPU", flush=True)

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(work_dir / "hf_cache")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        tok_file = Path.home() / ".cache/huggingface/token"
        if tok_file.is_file():
            token = tok_file.read_text().strip()

    corpus_seqs = json.loads(args.corpus.read_text())["sequences"]
    if len(corpus_seqs) < args.num_seqs:
        raise ValueError(f"Corpus has {len(corpus_seqs)} sequences < --num-seqs={args.num_seqs}")

    uploader = HFReleaseUploader(args.target_repo, work_dir, token=token, dry_run=args.dry_run)
    state = uploader.load_state()

    # Phase 0: Bootstrap
    official_dir, base_meta_dir, base_exec_dir, base_model_plan, base_index = bootstrap_environment(
        source_repo=args.source_repo,
        base_repo=args.base_repo,
        exec_url=args.exec_url,
        work_dir=work_dir,
        token=token,
    )
    official, cfg, engram_layout, engram_hashes = precompute_engram_hashes(
        official_dir, corpus_seqs[: args.num_seqs], args.seq_len, dev
    )

    # Phase 1: Host Engram 96 shards + calibration lookup extraction
    run_phase1_engram(
        source_repo=args.source_repo,
        official_dir=official_dir,
        base_exec_dir=base_exec_dir,
        base_model_plan=base_model_plan,
        engram_hashes=engram_hashes,
        work_dir=work_dir,
        uploader=uploader,
        state=state,
        token=token,
        engram_batch_size=args.engram_batch_size,
        dev=dev,
    )

    # Phase 2: 40-layer W4A8 sensitivity audit
    chosen_w8, chosen_cd = run_phase2_audit(
        source_repo=args.source_repo,
        official_dir=official_dir,
        official=official,
        cfg=cfg,
        engram_layout=engram_layout,
        engram_hashes=engram_hashes,
        corpus_seqs=corpus_seqs,
        audit_seqs=args.audit_seqs,
        seq_len=args.seq_len,
        work_dir=work_dir,
        uploader=uploader,
        state=state,
        token=token,
        dev=dev,
        w8_policy=args.w8_policy,
    )

    # Apply chosen W8 layers to the decoded execution plan and sync buffer metadata!
    model = deepcopy(base_model_plan)
    w8_switch = rewrite_target_w8_layers(
        model, target_w8_layers=chosen_w8, w8_layout="nz", draft_w8_layout="transposed_nz"
    )
    _update_w8_buffer_bindings(model, chosen_w8)
    print(f"Execution plan W8 switch: {json.dumps(w8_switch)}", flush=True)

    # Phase 3: Full 262K calibration + GPU GPTQ + EP8 + 4-layer streaming upload
    run_phase3_calibrate_and_stream(
        source_repo=args.source_repo,
        official_dir=official_dir,
        official=official,
        cfg=cfg,
        engram_layout=engram_layout,
        engram_hashes=engram_hashes,
        corpus_seqs=corpus_seqs,
        num_seqs=args.num_seqs,
        seq_len=args.seq_len,
        model=model,
        w8_layers=chosen_w8,
        cd_layers=chosen_cd,
        work_dir=work_dir,
        uploader=uploader,
        state=state,
        token=token,
        dev=dev,
    )

    # Phase 4: DSpark, embeddings, vision, model-common, compact 512K package & final commit
    run_phase4_finalize(
        source_repo=args.source_repo,
        base_repo=args.base_repo,
        target_repo=args.target_repo,
        official_dir=official_dir,
        base_meta_dir=base_meta_dir,
        base_exec_dir=base_exec_dir,
        model=model,
        base_index=base_index,
        w8_layers=chosen_w8,
        cd_layers=chosen_cd,
        work_dir=work_dir,
        uploader=uploader,
        state=state,
        token=token,
        dev=dev,
    )


if __name__ == "__main__":
    main()
