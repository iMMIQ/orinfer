"""Full-refresh 1214 / v0.5.x release exporter for DeepSeek-V4.1 on Ascend 910B (TP8).

Rewrites 100% of model weights from an official MXFP4+FP8 DeepSeek-V4.1 checkpoint
(zero legacy weight inheritance from `--base-model`), while reusing an existing
v0.5.x 512K A2 execution package structure without recompiling TileLang AOT kernels:
  - Target 40 layers (shared + per-rank): all norms, mHC (fn/scale/base + 3-plane parts),
    attention (wq_a/wkv BF16 on KV-source layers or W8A8 with SmoothQuant, wq_b, wo_a, wo_b,
    attn_sink + full_sink, compressor, indexer), shared_experts, and routed experts.
  - Routed experts: W4 Transposed-NZ (`[48, K/64, N/16, 16, 32]`) + exact-grid W8
    (`standard FRACTAL_NZ [48, N/32, K/16, 16, 32]` or ND), with lossless offline EP8
    expert permutation across all 40 layers (banks + router weight/bias + vision bias_vl).
  - Dynamic W8 layer switching: if `--w8-layers` differs from the base package (e.g.
    switching away from `[15, 39]`), rewrites packet MoE chains bidirectionally using
    same-packet W4/W8 templates with zero kernel recompilation.
  - DSpark (`mtp.0/1/2`): full rewrite of `dspark/embedding.safetensors`, `dspark/shared`,
    `dspark/rank-0{0..7}` (exact-grid W8 in `transposed_nz [16, K/32, N/16, 16, 32]` or ND,
    3-plane BF16 `mtp.2.head`, exact BF16 `markov_head.head`, `confidence_head`, etc.).
  - Vision (`vision.safetensors`): all 309 tensors (patch_embed padded 588->640, 32 ViT
    blocks, aligner, image markers, EP8-permuted 40 `gate.bias_vl`, 3 `mtp.*.gate.bias_vl`)
    plus offline FP16 value certification (`certify_values`).
  - Host Engram (`weights/host/*`, 96 shards): streaming OpenMP C11 conversion from
    official F8_E4M3 + F8_E8M0 directly into packed `i8-f32-g32-v1` (288 B/row) shards.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import ctypes
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import threading
import time

import numpy as np

from orinfer_build.common.files import atomic_json, file_hash
from orinfer_build.common.native_c import load_shared_c
from orinfer_build.common.paths import ROOT
from orinfer_build.common.shared_json import decode as decode_shared_json
from orinfer_build.common.shared_json import encode as encode_shared_json
from orinfer_build.models.deepseek_v41.ep8_balance import (
    load_ep8_placement,
    solve_ep8_placement,
    validate_ep8_placement,
)
from orinfer_build.models.deepseek_v41.export_release import TensorRelease, verify_release
from orinfer_build.models.deepseek_v41.floating import bf16_exact, bf16_parts
from orinfer_build.models.deepseek_v41.official import Checkpoint, Decoder, FP8_VALUES
from orinfer_build.models.deepseek_v41.quantize_norot import (
    KV_SOURCE_LAYERS,
    SSZQuantizer,
    _prepare_bank,
    quantize_per_channel_i8_f32,
    to_bf16_u16,
)
from orinfer_build.models.deepseek_v41.vision import certify_values, tensor_shapes
from orinfer_build.models.deepseek_v41.weight_layout import (
    int8_nz_from_kn,
    int8_transposed_nz_from_kn,
)
from orinfer_build.weights.safetensors_source import local_header

# Exact allowlist of mathematical constant buffers that carry no model weights.
_CONSTANT_BUFFER_PATTERNS = (
    re.compile(r"^(?:native|dspark)\.\d+\.(?:batch\.(?:decode|prefill)\.vocab_length)$"),
    re.compile(r"^(?:native|dspark)\.\d+\.batch\.decoder\.identity$"),
    re.compile(r"^(?:native|dspark)\.\d+\.(?:batch\.decode\.)?ones\d+$"),
    re.compile(r"^(?:native|dspark)\.\d+\.dspark\.(?:warm|warm_decode|draft)\.ones\d+$"),
    re.compile(r"^native\.norot\.ones\d+$"),
)


def is_allowed_constant_tensor(name: str) -> bool:
    """Return True only for immutable mathematical constant tensors (ones/vocab/identity)."""
    return any(p.fullmatch(name) for p in _CONSTANT_BUFFER_PATTERNS)


class EngramQuantizer:
    """Hash-cached OpenMP C11 converter: official F8_E4M3+E8M0 -> i8-f32-g32-v1 host records."""

    def __init__(self, cache_dir: Path, n_threads: int = 4):
        self.n_threads = max(1, int(n_threads))
        self.lut = np.ascontiguousarray(FP8_VALUES, dtype="<f4")
        self.library = load_shared_c(
            Path(__file__).with_name("engram_quant.c"),
            Path(cache_dir),
            prefix="engram_quant",
            openmp=True,
            math_lib=True,
        )
        self.call = self.library.orinfer_engram_fp8_to_i8_records
        self.call.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.call.restype = None

    def convert_chunk(
        self, fp8_bytes: np.ndarray, scale_bytes: np.ndarray, *, n_threads: int | None = None
    ) -> tuple[np.ndarray, float, float]:
        w = np.ascontiguousarray(fp8_bytes, dtype=np.uint8)
        s = np.ascontiguousarray(scale_bytes, dtype=np.uint8)
        if w.ndim != 2 or s.ndim != 2 or w.shape[0] != s.shape[0] or w.shape[1] % 32:
            raise ValueError("Invalid Engram FP8/E8M0 chunk geometry")
        rows, width = w.shape
        groups = width // 32
        if s.shape[1] != groups:
            raise ValueError(f"Expected {groups} E8M0 scale groups, got {s.shape[1]}")
        out = np.empty((rows, width + groups * 4), dtype=np.uint8)
        err = ctypes.c_double(0.0)
        energy = ctypes.c_double(0.0)
        threads = self.n_threads if n_threads is None else max(1, int(n_threads))
        self.call(
            w.ctypes.data,
            s.ctypes.data,
            self.lut.ctypes.data,
            rows,
            width,
            out.ctypes.data,
            threads,
            ctypes.byref(err),
            ctypes.byref(energy),
        )
        return out, float(err.value), float(energy.value)


def engram_stream_chunks(
    *,
    quantizer: EngramQuantizer,
    w_file: str,
    w_offset: int,
    s_file: str,
    s_offset: int,
    rows: int,
    width: int,
    block_rows: int = 65536,
    n_threads: int = 2,
    stats_acc: dict | None = None,
    stats_lock=None,
):
    """Stream official F8_E4M3+E8M0 rows and yield quantized i8-f32-g32-v1 byte blocks."""
    if rows < 1 or width < 1 or width % 32:
        raise ValueError("Engram stream requires positive row count and group-32 width")
    groups = width // 32
    w_fd = os.open(w_file, os.O_RDONLY)
    s_fd = w_fd if s_file == w_file else os.open(s_file, os.O_RDONLY)
    local_err = 0.0
    local_energy = 0.0
    try:
        for first in range(0, rows, block_rows):
            count = min(block_rows, rows - first)
            w_raw = os.pread(w_fd, count * width, w_offset + first * width)
            s_raw = os.pread(s_fd, count * groups, s_offset + first * groups)
            if len(w_raw) != count * width or len(s_raw) != count * groups:
                raise EOFError("Truncated official Engram FP8/E8M0 tensor slice")
            w_arr = np.frombuffer(w_raw, dtype=np.uint8).reshape(count, width)
            s_arr = np.frombuffer(s_raw, dtype=np.uint8).reshape(count, groups)
            records, err, energy = quantizer.convert_chunk(w_arr, s_arr, n_threads=n_threads)
            local_err += err
            local_energy += energy
            yield memoryview(records).cast("B")
    finally:
        if s_fd != w_fd:
            os.close(s_fd)
        os.close(w_fd)
        if stats_acc is not None:
            if stats_lock is not None:
                with stats_lock:
                    stats_acc["err"] += local_err
                    stats_acc["energy"] += local_energy
            else:
                stats_acc["err"] += local_err
                stats_acc["energy"] += local_energy


def _pad_1d(values: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(values, dtype="<f4").reshape(-1)
    if arr.size > target_len:
        raise ValueError(f"Cannot pad length {arr.size} into {target_len}")
    out = np.zeros(target_len, dtype="<f4")
    out[: arr.size] = arr
    return out


def _pad_hc_fn(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype="<f4")
    if arr.shape != (24, 20480):
        raise ValueError(f"Expected hc_*_fn shape (24, 20480), got {arr.shape}")
    out = np.zeros((32, 20480), dtype="<f4")
    out[:24] = arr
    return out


def _replace_layer_refs(obj, old_layer: int, new_layer: int):
    """Deep-copy an instruction/value replacing layer tokens `L{old}` -> `L{new}`."""
    pat = re.compile(rf"(?<![A-Za-z0-9_])L{old_layer}(?![0-9])")

    def _walk(v):
        if isinstance(v, str):
            return pat.sub(f"L{new_layer}", v)
        if isinstance(v, list):
            return [_walk(x) for x in v]
        if isinstance(v, dict):
            return {k: _walk(val) for k, val in v.items()}
        return deepcopy(v)

    return _walk(obj)


def detect_target_w8_layers(model: dict) -> list[int]:
    """Inspect rank 0 target packets and return sorted MoE layers currently using op='w8'."""
    w8 = set()
    for packet in model["ranks"][0]["packets"]:
        if packet.get("role", "target") != "target":
            continue
        for step in packet["body"]:
            if step.get("op") == "w8":
                m = re.search(r"\.L(\d+)\.(?:up|down)$", step.get("name", ""))
                if m:
                    w8.add(int(m[1]))
    return sorted(w8)


def rewrite_target_w8_layers(
    model: dict,
    *,
    target_w8_layers: list[int],
    w8_layout: str = "nz",
    draft_w8_layout: str = "transposed_nz",
) -> dict:
    """Update target W4/W8 packet instructions and draft W8 layouts without kernel compilation.

    When `target_w8_layers` differs from the base package's W8 layers, performs exact
    bidirectional 4-step MoE block substitution (`[gather, up, swiglu/finish, down]`)
    using existing W4 and W8 templates from the same packet.
    """
    if w8_layout not in ("nd", "nz"):
        raise ValueError(f"Unsupported target W8 layout: {w8_layout}")
    if draft_w8_layout not in ("nd", "transposed_nz"):
        raise ValueError(f"Unsupported draft W8 layout: {draft_w8_layout}")

    base_w8 = set(detect_target_w8_layers(model))
    want_w8 = set(target_w8_layers)
    summary = dict(
        base_w8_layers=sorted(base_w8),
        target_w8_layers=sorted(want_w8),
        switched_to_w8=sorted(want_w8 - base_w8),
        switched_to_w4=sorted(base_w8 - want_w8),
        w8_layout=w8_layout,
        draft_w8_layout=draft_w8_layout,
    )

    for rank in model["ranks"]:
        for packet in rank["packets"]:
            body = packet["body"]
            role = packet.get("role", "target")
            if role == "draft":
                for step in body:
                    if step.get("op") == "w8" and re.search(
                        r"\.L4[0-2]\.(?:up|down)$", step.get("name", "")
                    ):
                        step["weight_layout"] = draft_w8_layout
                        step.pop("expected_expert_rows", None)
                continue

            # Discover existing MoE blocks in this packet:
            # [gather, up, act, down] plus optional trailing [join..., moe.combine/moe.combine_a4].
            ref_w4 = None
            ref_w8 = None
            blocks = []
            for i, step in enumerate(body):
                op = step.get("op")
                if op not in ("w4", "w4_a4", "w8"):
                    continue
                m_up = re.search(r"\.L(\d+)\.up$", step.get("name", ""))
                if not m_up:
                    continue
                layer = int(m_up[1])
                if i < 1 or i + 2 >= len(body):
                    raise ValueError(f"Malformed MoE up sequence at layer {layer}")
                down = body[i + 2]
                if not re.search(rf"\.L{layer}\.down$", down.get("name", "")):
                    raise ValueError(f"Expected matching L{layer}.down 2 steps after up")
                end_idx = i + 3
                j = end_idx
                while j < len(body) and body[j].get("op") == "join":
                    j += 1
                if j > end_idx and j < len(body) and body[j].get("op") == "kernel":
                    bufs = body[j].get("buffers", [])
                    if any(
                        "expert.local" in b or "expert.output" in b or "down.partial" in b
                        for b in bufs
                    ):
                        end_idx = j + 1
                blocks.append((i - 1, end_idx, layer, op == "w8"))
                if op == "w8":
                    if ref_w8 is None:
                        ref_w8 = (layer, deepcopy(body[i - 1 : end_idx]))
                elif ref_w4 is None:
                    ref_w4 = (layer, deepcopy(body[i - 1 : end_idx]))

            if want_w8 != base_w8:
                if (want_w8 - base_w8) and ref_w8 is None:
                    raise ValueError(
                        "Cannot switch a W4 layer to W8: base packet contains no W8 MoE template"
                    )
                if (base_w8 - want_w8) and ref_w4 is None:
                    raise ValueError(
                        "Cannot switch a W8 layer to W4: base packet contains no W4 MoE template"
                    )

            for start_idx, end_idx, layer, cur_is_w8 in blocks:
                want_is_w8 = layer in want_w8
                span = end_idx - start_idx
                if want_is_w8 and not cur_is_w8:
                    ref_layer, ref_seq = ref_w8
                    if len(ref_seq) != span:
                        raise ValueError(
                            f"W8 template length {len(ref_seq)} != W4 span {span} at L{layer}"
                        )
                    body[start_idx:end_idx] = _replace_layer_refs(ref_seq, ref_layer, layer)
                elif not want_is_w8 and cur_is_w8:
                    ref_layer, ref_seq = ref_w4
                    if len(ref_seq) != span:
                        raise ValueError(
                            f"W4 template length {len(ref_seq)} != W8 span {span} at L{layer}"
                        )
                    body[start_idx:end_idx] = _replace_layer_refs(ref_seq, ref_layer, layer)

                # Enforce target layout metadata on the resulting up/down steps.
                up_step = body[start_idx + 1]
                dn_step = body[start_idx + 3]
                if want_is_w8:
                    for st in (up_step, dn_step):
                        st["op"] = "w8"
                        st["weight_layout"] = w8_layout
                        st.pop("expected_expert_rows", None)
                else:
                    up_step["weight_layout"] = "transposed_nz"
                    dn_step["weight_layout"] = "transposed_nz"

    return summary


def build_draft_package_data(ckpt: Checkpoint) -> dict[str, bytes]:
    """Build updated DSpark package-embedded data/draft_*.bin payloads from an official checkpoint."""
    out: dict[str, bytes] = {}
    for di in range(3):
        mp = f"mtp.{di}"
        for kind in ("attn", "ffn"):
            padded = _pad_hc_fn(ckpt.read(f"{mp}.hc_{kind}_fn"))
            out[f"data/draft_parts_mtp{di}_hc_{kind}_fn.bin"] = (
                bf16_parts(padded).astype("<u2").tobytes()
            )
        out[f"data/draft_bf16_mtp{di}_ffn_gate.bin"] = to_bf16_u16(
            ckpt.matrix(f"{mp}.ffn.gate.weight")
        ).tobytes()
    return out


def apply_package_data_overrides(model: dict, data_overrides: dict[str, bytes]) -> dict[str, str]:
    """Update SHA256 digests in model rank buffers for any overridden package data/*.bin files."""
    digests = {rel: hashlib.sha256(raw).hexdigest() for rel, raw in data_overrides.items()}
    for rank in model["ranks"]:
        for buf in rank["buffers"]:
            data = buf.get("data")
            if data and data.get("file") in digests:
                rel = data["file"]
                if buf["bytes"] != len(data_overrides[rel]):
                    raise ValueError(
                        f"Overridden package asset {rel} size {len(data_overrides[rel])} != {buf['bytes']}"
                    )
                data["sha256"] = digests[rel]
    return digests


def repack_compact_execution_package(
    source_pkg_dir: Path,
    updated_model: dict,
    output_cache_dir: Path,
    *,
    data_overrides: dict[str, bytes] | None = None,
    archive_path: Path | None = None,
) -> tuple[str, Path]:
    """Repack an existing compact A2 execution package (preserving generated RoPE) without CANN.

    Updates `model.json` (encoded as `shared-json-v1`), optional `data/*.bin` assets (e.g. DSpark
    `draft_*.bin` weights) + their SHA256s in rank buffers, and `package.json`'s plan digest while
    keeping all AOT `.so` libraries and `generated/*.xor.xz` RoPE recipes byte-identical.
    """
    src = Path(source_pkg_dir).resolve(strict=True)
    out_cache = Path(output_cache_dir).resolve()
    out_cache.mkdir(parents=True, exist_ok=True)
    package = deepcopy(json.loads((src / "package.json").read_text()))
    if package.get("schema_version") != 1 or package.get("backend") != "ascend":
        raise ValueError("Expected schema-1 Ascend execution package")
    if not package.get("generated_assets"):
        raise ValueError("Expected a compact execution package containing generated_assets")

    model_copy = deepcopy(updated_model)
    overrides = data_overrides or {}
    if overrides:
        apply_package_data_overrides(model_copy, overrides)

    # Verify declared generated_assets still match model["rope"] exactly.
    rope_values = list(model_copy.get("rope", {}).values())
    for asset in package["generated_assets"]:
        out_id = asset["output"]
        if not any(
            r.get("file") == out_id.get("file")
            and r.get("sha256") == out_id.get("sha256")
            and r.get("tensor") == out_id.get("tensor")
            for r in rope_values
        ):
            raise ValueError(f"Generated asset {out_id.get('file')} does not match model.rope")

    with tempfile.TemporaryDirectory(prefix=".repack-", dir=out_cache) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        for path in src.rglob("*"):
            if path.is_dir():
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected regular file in source package: {path}")
            rel = path.relative_to(src)
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dst)

        for rel, raw in overrides.items():
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)

        # Ensure updated licenses are present.
        lic_dir = stage / "licenses"
        lic_dir.mkdir(exist_ok=True)
        for source_rel, dst_name in (
            ("LICENSE", "orinfer-LICENSE"),
            ("COPYING", "orinfer-COPYING"),
            ("kernels/ascend/LICENSE.tilelang", "TileLang-LICENSE"),
            ("python/orinfer_build/models/deepseek_v41/LICENSE", "DeepSeek-adapter-LICENSE"),
        ):
            src_lic = ROOT / source_rel
            if src_lic.exists():
                shutil.copyfile(src_lic, lic_dir / dst_name)

        encoded_plan = encode_shared_json(model_copy)
        if decode_shared_json(encoded_plan) != model_copy:
            raise ValueError("Shared JSON plan round-trip mismatch")
        plan_file = stage / package["plan"]["file"]
        atomic_json(plan_file, encoded_plan, compact=True)
        package["plan"]["sha256"] = file_hash(plan_file)
        pkg_json = stage / "package.json"
        atomic_json(pkg_json, package, compact=True)

        for p in stage.rglob("*.json"):
            p.chmod(0o644)

        digest = file_hash(pkg_json)
        dest = out_cache / digest
        if dest.exists():
            shutil.rmtree(dest)
        stage.rename(dest)

    if archive_path is not None:
        archive = Path(archive_path)
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(archive.suffix + ".partial")
        with tarfile.open(partial, "w:xz", preset=6) as tar:
            tar.add(dest, arcname=digest)
        partial.replace(archive)

    return digest, dest


def _stage_layer_experts(
    *,
    layer: int,
    prep_dir: Path,
    stage_dir: Path,
    is_w8: bool,
    w8_layout: str,
    perm: list[int] | None,
) -> list[Path]:
    """Assemble per-rank expert banks for one layer with optional EP8 permutation and FRACTAL_NZ."""
    n_ranks = 8
    e_per_rank = 48
    if perm is None:
        perm = list(range(n_ranks * e_per_rank))
    if len(perm) != n_ranks * e_per_rank:
        raise ValueError(f"Expected {n_ranks * e_per_rank} experts in EP8 permutation for L{layer}")

    # Load all 8 source rank banks for this layer (memory-mapped to stay bounded).
    stems = ("up", "down")
    if is_w8:
        src_w = {
            st: [
                np.load(prep_dir / f"L{layer:02d}_r{r}" / f"{st}_w8.npy", mmap_mode="r")
                for r in range(n_ranks)
            ]
            for st in stems
        }
        src_s = {
            st: [
                np.load(prep_dir / f"L{layer:02d}_r{r}" / f"{st}_scale_bf16.npy", mmap_mode="r")
                for r in range(n_ranks)
            ]
            for st in stems
        }
    else:
        src_nz = {
            st: [
                np.load(prep_dir / f"L{layer:02d}_r{r}" / f"{st}_nz.npy", mmap_mode="r")
                for r in range(n_ranks)
            ]
            for st in stems
        }
        src_sc = {
            st: [
                np.load(prep_dir / f"L{layer:02d}_r{r}" / f"{st}_scale.npy", mmap_mode="r")
                for r in range(n_ranks)
            ]
            for st in stems
        }
        src_as = {
            st: [
                np.load(prep_dir / f"L{layer:02d}_r{r}" / f"{st}_assist.npy", mmap_mode="r")
                for r in range(n_ranks)
            ]
            for st in stems
        }

    out_dirs = []
    for ri in range(n_ranks):
        dest = stage_dir / f"L{layer:02d}_r{ri}"
        dest.mkdir(parents=True, exist_ok=True)
        slots = perm[ri * e_per_rank : (ri + 1) * e_per_rank]
        for st in stems:
            if is_w8:
                w_kn = np.stack([src_w[st][e // e_per_rank][e % e_per_rank] for e in slots], axis=0)
                s_bf16 = np.stack(
                    [src_s[st][e // e_per_rank][e % e_per_rank] for e in slots], axis=0
                )
                packed = int8_nz_from_kn(w_kn) if w8_layout == "nz" else np.ascontiguousarray(w_kn)
                np.save(dest / f"{st}_w8_packed.npy", packed)
                np.save(dest / f"{st}_scale_bf16.npy", np.ascontiguousarray(s_bf16))
            else:
                nz = np.stack([src_nz[st][e // e_per_rank][e % e_per_rank] for e in slots], axis=0)
                sc = np.stack([src_sc[st][e // e_per_rank][e % e_per_rank] for e in slots], axis=0)
                ast = np.stack([src_as[st][e // e_per_rank][e % e_per_rank] for e in slots], axis=0)
                np.save(dest / f"{st}_nz.npy", np.ascontiguousarray(nz))
                np.save(dest / f"{st}_scale.npy", np.ascontiguousarray(sc))
                np.save(dest / f"{st}_assist.npy", np.ascontiguousarray(ast))
        out_dirs.append(dest)
    return out_dirs


def _stage_draft_experts(
    *,
    draft_prep_dir: Path,
    stage_dir: Path,
    draft_w8_layout: str,
) -> None:
    """Convert prepared draft W8 ND banks to transposed FRACTAL_NZ (or keep ND)."""
    for dl in (40, 41, 42):
        for ri in range(8):
            src = draft_prep_dir / f"L{dl}_r{ri}"
            dest = stage_dir / f"L{dl}_r{ri}"
            dest.mkdir(parents=True, exist_ok=True)
            for st in ("up", "down"):
                w_kn = np.load(src / f"{st}_w8.npy")
                s_bf16 = np.load(src / f"{st}_scale_bf16.npy")
                packed = (
                    int8_transposed_nz_from_kn(w_kn)
                    if draft_w8_layout == "transposed_nz"
                    else np.ascontiguousarray(w_kn)
                )
                np.save(dest / f"{st}_w8_packed.npy", packed)
                np.save(dest / f"{st}_scale_bf16.npy", np.ascontiguousarray(s_bf16))


class FullRefreshRelease(TensorRelease):
    """Full-refresh physical release rewriting 100% of model weights from an official checkpoint."""

    def __init__(
        self,
        *args,
        official_dir: Path,
        staged_prep_dir: Path,
        staged_draft_dir: Path,
        w8_layers: list[int],
        bf16_qkv_layers: list[int],
        w8_layout: str = "nz",
        draft_w8_layout: str = "transposed_nz",
        smoothquant_dir: Path | None = None,
        ep8_perms: dict[int, list[int]] | None = None,
        engram_quantizer: EngramQuantizer | None = None,
        engram_threads_per_shard: int = 2,
        **kwargs,
    ):
        super().__init__(*args, overlay=False, **kwargs)
        self.official_dir = Path(official_dir).resolve(strict=True)
        self.staged_prep_dir = Path(staged_prep_dir).resolve(strict=True)
        self.staged_draft_dir = Path(staged_draft_dir).resolve(strict=True)
        self.w8_layers = sorted(set(w8_layers))
        self.bf16_qkv_layers = sorted(set(bf16_qkv_layers))
        self.w8_layout = w8_layout
        self.draft_w8_layout = draft_w8_layout
        self.smoothquant_dir = Path(smoothquant_dir).resolve() if smoothquant_dir else None
        self.ep8_perms = ep8_perms or {}
        if self.ep8_perms:
            validate_ep8_placement(self.ep8_perms, expected_layers=40, total_experts=384)
        self.engram_quantizer = engram_quantizer
        self.engram_threads_per_shard = max(1, int(engram_threads_per_shard))
        self.engram_stats = dict(err=0.0, energy=0.0)
        self.engram_stats_lock = threading.Lock()
        self.file_replacements: dict[str, dict] = {}
        self.stream_replacements: dict[str, dict] = {}
        self.replaced_tensors: set[str] = set()
        self.refresh_summary: dict = {}

    def _load_layer_smoothquant(
        self, layer_id: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ones_q = np.ones(1280, dtype=np.float32)
        ones_d = np.ones(5120, dtype=np.float32)
        ones_sh = np.ones(2304, dtype=np.float32)
        if not self.smoothquant_dir:
            return ones_q, ones_d, ones_sh, ones_d
        path = self.smoothquant_dir / f"L{layer_id:02d}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing SmoothQuant calibration file: {path}")
        with np.load(path) as data:
            s_q = np.asarray(data["s_q"], dtype=np.float32)
            s_attn = np.asarray(data["s_attn"], dtype=np.float32)
            s_shw = np.asarray(data["s_shw"], dtype=np.float32)
            s_ffn = np.asarray(data["s_ffn"], dtype=np.float32)
        if (
            s_q.shape != (1280,)
            or s_attn.shape != (5120,)
            or s_shw.shape != (2304,)
            or s_ffn.shape != (5120,)
        ):
            raise ValueError(f"Invalid SmoothQuant vector shape in {path}")
        for name, vec in (("s_q", s_q), ("s_attn", s_attn), ("s_shw", s_shw), ("s_ffn", s_ffn)):
            if not np.isfinite(vec).all() or np.any(vec <= 0.0):
                raise ValueError(f"Non-positive or non-finite {name} in {path}")
        if np.any(s_shw < 1.0 - 1e-6):
            raise ValueError(f"Shared SwiGLU SmoothQuant s_shw must be >= 1.0 in {path}")
        if (layer_id in self.bf16_qkv_layers or layer_id in KV_SOURCE_LAYERS) and np.any(
            s_attn != 1.0
        ):
            raise ValueError(f"s_attn must be unity on BF16/KV-source layer {layer_id}")
        if layer_id in self.w8_layers and np.any(s_ffn != 1.0):
            raise ValueError(f"s_ffn must be unity on exact-grid W8 layer {layer_id}")
        return s_q, s_attn, s_shw, s_ffn

    @staticmethod
    def _npy_info(path: Path):
        with path.open("rb") as f:
            ver = np.lib.format.read_magic(f)
            shape, fortran, dtype = (
                np.lib.format.read_array_header_1_0(f)
                if ver == (1, 0)
                else np.lib.format.read_array_header_2_0(f)
            )
            if fortran:
                raise ValueError(f"Fortran-order array unsupported: {path}")
            offset = f.tell()
        nbytes = int(np.prod(shape)) * dtype.itemsize
        return str(path), offset, nbytes, list(shape)

    def overwrite_buffer_tensor(
        self, definition: dict, values: np.ndarray, *, dtype: str, group: str
    ) -> None:
        """Overwrite an existing buffer's prepared_tensor payload in-place (preserving its name)."""
        name = definition["prepared_tensor"]["name"]
        arr = np.ascontiguousarray(values)
        if name in self.payloads:
            prev = self.payloads[name]
            if prev.shape != arr.shape or prev.dtype != arr.dtype or not np.array_equal(prev, arr):
                raise ValueError(f"Conflicting overwrite for shared tensor {name}")
        else:
            self.payloads[name] = arr
            self.payload_dtypes[name] = dtype
            self.override_groups[name] = group
            self.replaced_tensors.add(name)
        definition.update(
            bytes=arr.nbytes,
            prepared_tensor=dict(name=name, dtype=dtype, shape=list(arr.shape)),
        )

    def overwrite_buffer_from_npy(
        self, definition: dict, npy_path: Path, *, dtype: str, group: str
    ) -> None:
        name = definition["prepared_tensor"]["name"]
        fpath, offset, nbytes, shape = self._npy_info(npy_path)
        self.file_replacements[name] = dict(
            file=fpath, offset=offset, bytes=nbytes, dtype=dtype, shape=shape, group=group
        )
        self.override_groups[name] = group
        self.replaced_tensors.add(name)
        definition.update(
            bytes=nbytes,
            prepared_tensor=dict(name=name, dtype=dtype, shape=shape),
        )

    def overwrite_named_tensor(
        self, name: str, values: np.ndarray, *, dtype: str, group: str
    ) -> None:
        arr = np.ascontiguousarray(values)
        self.payloads[name] = arr
        self.payload_dtypes[name] = dtype
        self.override_groups[name] = group
        self.replaced_tensors.add(name)

    def _overwrite_shared(
        self, rank_defs: list[dict], buf_name: str, values: np.ndarray, dtype: str, group: str
    ) -> None:
        for ri in range(8):
            self.overwrite_buffer_tensor(rank_defs[ri][buf_name], values, dtype=dtype, group=group)

    def _overwrite_shared_if_present(
        self, rank_defs: list[dict], buf_name: str, values: np.ndarray, dtype: str, group: str
    ) -> None:
        if buf_name in rank_defs[0]:
            self._overwrite_shared(rank_defs, buf_name, values, dtype, group)

    def _plan_shared_and_embeddings(self, ckpt: Checkpoint, rank_defs: list[dict]) -> None:
        common = "weights/shared/model-common.safetensors"
        dspark_shared = "weights/dspark/shared.safetensors"

        self._overwrite_shared_if_present(
            rank_defs, "rotation", np.eye(32, dtype="<f4"), "F32", common
        )
        self._overwrite_shared(
            rank_defs,
            "w.norm.weight.0-5120.0-1.f32",
            ckpt.read("norm.weight").reshape(5120, 1).astype("<f4"),
            "F32",
            common,
        )

        # Target & DSpark embeddings (official DSpark shares embed.weight).
        emb_bf16 = to_bf16_u16(ckpt.matrix("embed.weight"))
        self.overwrite_named_tensor(
            "embed.weight", emb_bf16, dtype="BF16", group="weights/shared/embedding.safetensors"
        )
        if "mtp.0.embed.weight" in self.old_index["weight_map"]:
            self.overwrite_named_tensor(
                "mtp.0.embed.weight",
                emb_bf16,
                dtype="BF16",
                group="weights/dspark/embedding.safetensors",
            )
        del emb_bf16

        # Target & DSpark vocabulary output heads (official DSpark shares head.weight).
        head_full = ckpt.matrix("head.weight")
        for ri in range(8):
            h_parts = bf16_parts(head_full[ri * 16160 : (ri + 1) * 16160]).astype("<u2")
            self.overwrite_buffer_tensor(
                rank_defs[ri][f"w.head.weight.{ri * 16160}-16160.0-5120.f32"],
                h_parts,
                dtype="BF16",
                group=f"weights/gpu/rank-{ri:02}/layers-36-39.safetensors",
            )
            d_head_buf = f"dspark.draft.w.mtp.2.head.weight.{ri * 16160}-16160.0-5120.f32"
            if d_head_buf in rank_defs[ri]:
                self.overwrite_buffer_tensor(
                    rank_defs[ri][d_head_buf],
                    h_parts,
                    dtype="BF16",
                    group=f"weights/dspark/rank-{ri:02}-layers-40-42.safetensors",
                )
        del head_full

        # Engram GPU weights: wkv (per-rank) and channel_product (shared).
        for el in (1, 14):
            q_w = ckpt.read(f"layers.{el}.engram.q_weight").astype("<f4")
            k_w = ckpt.read(f"layers.{el}.engram.k_weight").astype("<f4")
            self._overwrite_shared(
                rank_defs,
                f"w.layers.{el}.engram.channel",
                (q_w * k_w).reshape(-1),
                "F32",
                common,
            )
            ew = ckpt.matrix(f"layers.{el}.engram.wkv.weight")
            first = el // 4 * 4
            for ri in range(8):
                sl = to_bf16_u16(ew[ri * 3200 : (ri + 1) * 3200])
                bname = f"w.layers.{el}.engram.wkv.weight.{ri * 3200}-3200.0-6144.bf16"
                grp = f"weights/gpu/rank-{ri:02}/layers-{first:02}-{first + 3:02}.safetensors"
                self.overwrite_buffer_tensor(rank_defs[ri][bname], sl, dtype="BF16", group=grp)
            del ew

        # DSpark global shared weights (outside mtp.{0,1,2} layer loop).
        self._overwrite_shared_if_present(
            rank_defs,
            "dspark.warm_decode.w.mtp.0.main_proj.weight.0-5120.0-15360.bf16",
            to_bf16_u16(ckpt.matrix("mtp.0.main_proj.weight")),
            "BF16",
            dspark_shared,
        )
        self._overwrite_shared_if_present(
            rank_defs,
            "dspark.warm_decode.w.mtp.0.main_norm.weight.0-5120.0-1.f32",
            ckpt.read("mtp.0.main_norm.weight").reshape(5120, 1).astype("<f4"),
            "F32",
            dspark_shared,
        )
        self._overwrite_shared_if_present(
            rank_defs,
            "dspark.draft.w.mtp.2.norm.weight.0-5120.0-1.f32",
            ckpt.read("mtp.2.norm.weight").reshape(5120, 1).astype("<f4"),
            "F32",
            dspark_shared,
        )
        self._overwrite_shared_if_present(
            rank_defs,
            "dspark.draft.w.mtp.2.markov_head.embed.weight.0-129280.0-256.bf16",
            to_bf16_u16(ckpt.matrix("mtp.2.markov_head.embed.weight")),
            "BF16",
            dspark_shared,
        )
        self._overwrite_shared_if_present(
            rank_defs,
            "dspark.draft.w.mtp.2.confidence_head.proj.weight.0-1.0-5376.f32",
            ckpt.matrix("mtp.2.confidence_head.proj.weight").reshape(1, 5376).astype("<f4"),
            "F32",
            dspark_shared,
        )
        if "dspark.draft.w.mtp.2.markov_head.head.weight.0-16160.0-256.f32" in rank_defs[0]:
            mh_full = ckpt.matrix("mtp.2.markov_head.head.weight")
            for ri in range(8):
                mh_sl = bf16_exact(mh_full[ri * 16160 : (ri + 1) * 16160])[None, ...].astype("<u2")
                bname = f"dspark.draft.w.mtp.2.markov_head.head.weight.{ri * 16160}-16160.0-256.f32"
                grp = f"weights/dspark/rank-{ri:02}-layers-40-42.safetensors"
                self.overwrite_buffer_tensor(rank_defs[ri][bname], mh_sl, dtype="BF16", group=grp)
            del mh_full

    def _plan_target_layer(
        self, ckpt: Checkpoint, layer: int, rank_defs: list[dict], sq_active: dict
    ) -> None:
        common = "weights/shared/model-common.safetensors"
        pref = f"layers.{layer}"
        perm = self.ep8_perms.get(layer)
        perm_idx = np.asarray(perm, dtype=np.int64) if perm is not None else None

        s_q, s_attn, s_shw, s_ffn = self._load_layer_smoothquant(layer)
        has_q = bool(np.any(s_q != 1.0))
        has_attn = bool(np.any(s_attn != 1.0))
        has_shw = bool(np.any(s_shw != 1.0))
        has_ffn = bool(np.any(s_ffn != 1.0))
        sq_active["q"] += int(has_q)
        sq_active["attn"] += int(has_attn)
        sq_active["shw"] += int(has_shw)
        sq_active["ffn"] += int(has_ffn)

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

        for bname, vals in (
            (f"w.{pref}.attn_norm.weight.0-5120.0-1.f32", attn_norm_w.reshape(5120, 1)),
            (f"w.{pref}.ffn_norm.weight.0-5120.0-1.f32", ffn_norm_w.reshape(5120, 1)),
            (f"w.{pref}.attn.q_norm.weight.0-1280.0-1.f32", q_norm_w.reshape(1280, 1)),
            (
                f"w.{pref}.attn.kv_norm.weight.0-512.0-1.f32",
                ckpt.read(f"{pref}.attn.kv_norm.weight").reshape(512, 1),
            ),
        ):
            self._overwrite_shared(rank_defs, bname, vals.astype("<f4"), "F32", common)

        # mHC (fn, parts, scale, base)
        for kind in ("attn", "ffn"):
            padded_fn = _pad_hc_fn(ckpt.read(f"{pref}.hc_{kind}_fn"))
            self._overwrite_shared(
                rank_defs, f"w.{pref}.hc_{kind}_fn", padded_fn.reshape(-1), "F32", common
            )
            self._overwrite_shared_if_present(
                rank_defs,
                f"parts.w.{pref}.hc_{kind}_fn",
                bf16_parts(padded_fn).astype("<u2"),
                "BF16",
                common,
            )
            self._overwrite_shared(
                rank_defs,
                f"w.{pref}.hc_{kind}_scale",
                _pad_1d(ckpt.read(f"{pref}.hc_{kind}_scale"), 8),
                "F32",
                common,
            )
            self._overwrite_shared(
                rank_defs,
                f"w.{pref}.hc_{kind}_base",
                _pad_1d(ckpt.read(f"{pref}.hc_{kind}_base"), 32),
                "F32",
                common,
            )

        # Full attn_sink (used by SP8 query_attention) + per-rank attn_sink below
        sink_full = ckpt.read(f"{pref}.attn.attn_sink").astype("<f4")
        self._overwrite_shared_if_present(
            rank_defs,
            f"{pref}.attn.attn_sink.query_attention.full_sink",
            sink_full.reshape(64, 1),
            "F32",
            common,
        )

        # Router gate.weight & gate.bias (applying SmoothQuant s_ffn and EP8 permutation)
        gw = ckpt.matrix(f"{pref}.ffn.gate.weight").astype("<f4")
        if has_ffn:
            gw = (gw * s_ffn[None, :]).astype("<f4")
        gb = ckpt.read(f"{pref}.ffn.gate.bias").astype("<f4")
        if perm_idx is not None:
            gw = np.ascontiguousarray(gw[perm_idx])
            gb = np.ascontiguousarray(gb[perm_idx])
        self._overwrite_shared(
            rank_defs, f"w.{pref}.ffn.gate.weight.0-384.0-5120.f32", gw, "F32", common
        )
        self._overwrite_shared_if_present(
            rank_defs,
            f"w.{pref}.ffn.gate.weight.0-384.0-5120.bf16",
            to_bf16_u16(gw),
            "BF16",
            common,
        )
        self._overwrite_shared(
            rank_defs, f"w.{pref}.ffn.gate.bias.0-384.0-1.f32", gb.reshape(384, 1), "F32", common
        )

        # wq_a & wkv (BF16 on KV-source layers, W8A8 on remaining 36 layers)
        for part, dim in (("wq_a", 1280), ("wkv", 512)):
            mat = ckpt.matrix(f"{pref}.attn.{part}.weight")
            bbase = f"w.{pref}.attn.{part}.weight"
            if layer in self.bf16_qkv_layers:
                self._overwrite_shared(
                    rank_defs, f"{bbase}.0-{dim}.0-5120.i8", to_bf16_u16(mat), "BF16", common
                )
                self._overwrite_shared_if_present(
                    rank_defs,
                    f"{bbase}_scale.0-{dim}.0-1.f32",
                    np.ones((dim, 1), dtype="<f4"),
                    "F32",
                    common,
                )
            else:
                q_m, s_m = quantize_per_channel_i8_f32(mat * s_attn[None, :] if has_attn else mat)
                self._overwrite_shared(rank_defs, f"{bbase}.0-{dim}.0-5120.i8", q_m, "I8", common)
                self._overwrite_shared(
                    rank_defs, f"{bbase}_scale.0-{dim}.0-1.f32", s_m, "F32", common
                )

        # Compressor (L2, L8, L14, L20)
        if layer in (2, 8, 14, 20):
            self._overwrite_shared(
                rank_defs,
                f"w.{pref}.attn.compressor.norm.weight.0-512.0-1.f32",
                ckpt.read(f"{pref}.attn.compressor.norm.weight").reshape(512, 1).astype("<f4"),
                "F32",
                common,
            )
        if layer in (2, 8, 14):
            for cname in ("wkv", "wgate"):
                mat = ckpt.matrix(f"{pref}.attn.compressor.{cname}.weight").astype("<f4")
                bname = f"w.{pref}.attn.compressor.{cname}.weight.0-512.0-5120.f32"
                self._overwrite_shared(rank_defs, bname, mat, "F32", common)
                self._overwrite_shared_if_present(
                    rank_defs, f"parts.{bname}", bf16_parts(mat).astype("<u2"), "BF16", common
                )
        elif layer == 20:
            self._overwrite_shared(
                rank_defs,
                f"w.{pref}.attn.compressor.wkv.weight.0-512.0-5120.bf16",
                to_bf16_u16(ckpt.matrix(f"{pref}.attn.compressor.wkv.weight")),
                "BF16",
                common,
            )

        # Indexer
        if layer in (2, 8, 14, 20):
            self._overwrite_shared(
                rank_defs,
                f"w.{pref}.attn.indexer.wk.weight.0-128.0-512.bf16",
                to_bf16_u16(ckpt.matrix(f"{pref}.attn.indexer.wk.weight")),
                "BF16",
                common,
            )
            self._overwrite_shared(
                rank_defs,
                f"w.{pref}.attn.indexer.k_norm.weight.0-128.0-1.f32",
                ckpt.read(f"{pref}.attn.indexer.k_norm.weight").reshape(128, 1).astype("<f4"),
                "F32",
                common,
            )
        if layer in (2, 8, 14, 20, 24, 28, 32, 36):
            iwp = ckpt.matrix(f"{pref}.attn.indexer.weights_proj.weight")
            if has_attn:
                iwp = iwp * s_attn[None, :]
            self._overwrite_shared(
                rank_defs,
                f"w.{pref}.attn.indexer.weights_proj.weight.0-32.0-5120.bf16",
                to_bf16_u16(iwp),
                "BF16",
                common,
            )
            idx_wqb = ckpt.matrix(f"{pref}.attn.indexer.wq_b.weight")
            qi, si = quantize_per_channel_i8_f32(idx_wqb * s_q[None, :] if has_q else idx_wqb)
            self._overwrite_shared(
                rank_defs, f"w.{pref}.attn.indexer.wq_b.weight.0-4096.0-1280.i8", qi, "I8", common
            )
            self._overwrite_shared(
                rank_defs,
                f"w.{pref}.attn.indexer.wq_b.weight_scale.0-4096.0-1.f32",
                si,
                "F32",
                common,
            )

        # Per-rank attention & shared experts
        wqb_full = ckpt.matrix(f"{pref}.attn.wq_b.weight")
        if has_q:
            wqb_full = wqb_full * s_q[None, :]
        woa_full = ckpt.matrix(f"{pref}.attn.wo_a.weight")
        wob_full = ckpt.matrix(f"{pref}.attn.wo_b.weight")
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
        self._overwrite_shared(
            rank_defs,
            f"w.{pref}.ffn.shared_experts.w2.weight_scale.0-5120.0-1.f32",
            sh_w2_s,
            "F32",
            common,
        )

        first = layer // 4 * 4
        is_w8 = layer in self.w8_layers
        for ri in range(8):
            grp = f"weights/gpu/rank-{ri:02}/layers-{first:02}-{first + 3:02}.safetensors"
            exp_grp = f"weights/gpu/rank-{ri:02}/layer-{layer:02}-w8.safetensors" if is_w8 else grp
            q_wqb, s_wqb = quantize_per_channel_i8_f32(wqb_full[ri * 4096 : (ri + 1) * 4096])
            sh_up = np.concatenate(
                [sh_w1_q[ri * 288 : (ri + 1) * 288], sh_w3_q[ri * 288 : (ri + 1) * 288]], axis=0
            )
            sh_sc = np.concatenate(
                [sh_w1_s[ri * 288 : (ri + 1) * 288, 0], sh_w3_s[ri * 288 : (ri + 1) * 288, 0]],
                axis=0,
            )
            for bname, vals, dt in (
                (f"w.{pref}.attn.wq_b.weight.{ri * 4096}-4096.0-1280.i8", q_wqb, "I8"),
                (f"w.{pref}.attn.wq_b.weight_scale.{ri * 4096}-4096.0-1.f32", s_wqb, "F32"),
                (
                    f"w.{pref}.attn.attn_sink.{ri * 8}-8.0-1.f32",
                    sink_full[ri * 8 : (ri + 1) * 8].reshape(8, 1),
                    "F32",
                ),
                (
                    f"w.{pref}.attn.wo_a.weight.{ri * 1024}-1024.0-4096.bf16",
                    to_bf16_u16(woa_full[ri * 1024 : (ri + 1) * 1024]),
                    "BF16",
                ),
                (
                    f"w.{pref}.attn.wo_b.weight.0-5120.{ri * 1024}-1024.bf16",
                    to_bf16_u16(wob_full[:, ri * 1024 : (ri + 1) * 1024]),
                    "BF16",
                ),
                (f"w.shared.{layer}.{ri}.up", sh_up, "I8"),
                (f"w.shared.{layer}.{ri}.scale", sh_sc, "F32"),
                (
                    f"w.shared.{layer}.{ri}.down",
                    np.ascontiguousarray(sh_w2_q[:, ri * 288 : (ri + 1) * 288]),
                    "I8",
                ),
            ):
                self.overwrite_buffer_tensor(rank_defs[ri][bname], vals, dtype=dt, group=grp)

            edir = self.staged_prep_dir / f"L{layer:02d}_r{ri}"
            for pfx, stem, out_dim in (
                (f"w.L{layer}.['w1', 'w3']", "up", 4608),
                (f"w.L{layer}.['w2']", "down", 5120),
            ):
                if is_w8:
                    self.overwrite_buffer_from_npy(
                        rank_defs[ri][pfx + ".packed"],
                        edir / f"{stem}_w8_packed.npy",
                        dtype="I8",
                        group=exp_grp,
                    )
                    self.overwrite_buffer_from_npy(
                        rank_defs[ri][pfx + ".scale"],
                        edir / f"{stem}_scale_bf16.npy",
                        dtype="BF16",
                        group=exp_grp,
                    )
                    self.overwrite_buffer_tensor(
                        rank_defs[ri][pfx + ".assist"],
                        np.zeros((48, out_dim), dtype="<f4"),
                        dtype="F32",
                        group=grp,
                    )
                else:
                    self.overwrite_buffer_from_npy(
                        rank_defs[ri][pfx + ".packed"],
                        edir / f"{stem}_nz.npy",
                        dtype="I8",
                        group=grp,
                    )
                    self.overwrite_buffer_from_npy(
                        rank_defs[ri][pfx + ".scale"],
                        edir / f"{stem}_scale.npy",
                        dtype="U64",
                        group=grp,
                    )
                    self.overwrite_buffer_from_npy(
                        rank_defs[ri][pfx + ".assist"],
                        edir / f"{stem}_assist.npy",
                        dtype="F32",
                        group=grp,
                    )

    def _plan_dspark_layers(self, ckpt: Checkpoint, rank_defs: list[dict]) -> None:
        dspark_shared = "weights/dspark/shared.safetensors"
        for di in range(3):
            dl = 40 + di
            mp = f"mtp.{di}"
            if f"dspark.draft.w.{mp}.attn_norm.weight.0-5120.0-1.f32" not in rank_defs[0]:
                continue

            # Shared DSpark layer weights
            self._overwrite_shared(
                rank_defs,
                f"dspark.warm_decode.w.{mp}.attn.kv_norm.weight.0-512.0-1.f32",
                ckpt.read(f"{mp}.attn.kv_norm.weight").reshape(512, 1).astype("<f4"),
                "F32",
                dspark_shared,
            )
            q_wkv, s_wkv = quantize_per_channel_i8_f32(ckpt.matrix(f"{mp}.attn.wkv.weight"))
            self._overwrite_shared(
                rank_defs,
                f"dspark.warm_decode.w.{mp}.attn.wkv.weight.0-512.0-5120.i8",
                q_wkv,
                "I8",
                dspark_shared,
            )
            self._overwrite_shared(
                rank_defs,
                f"dspark.warm_decode.w.{mp}.attn.wkv.weight_scale.0-512.0-1.f32",
                s_wkv,
                "F32",
                dspark_shared,
            )

            for kind in ("attn", "ffn"):
                self._overwrite_shared_if_present(
                    rank_defs,
                    f"dspark.draft.w.{mp}.hc_{kind}_fn",
                    _pad_hc_fn(ckpt.read(f"{mp}.hc_{kind}_fn")).reshape(-1),
                    "F32",
                    dspark_shared,
                )
                self._overwrite_shared(
                    rank_defs,
                    f"dspark.draft.w.{mp}.hc_{kind}_scale",
                    _pad_1d(ckpt.read(f"{mp}.hc_{kind}_scale"), 8),
                    "F32",
                    dspark_shared,
                )
                self._overwrite_shared(
                    rank_defs,
                    f"dspark.draft.w.{mp}.hc_{kind}_base",
                    _pad_1d(ckpt.read(f"{mp}.hc_{kind}_base"), 32),
                    "F32",
                    dspark_shared,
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
                self._overwrite_shared(
                    rank_defs,
                    bname,
                    ckpt.read(key).reshape(shape).astype("<f4"),
                    "F32",
                    dspark_shared,
                )

            self._overwrite_shared_if_present(
                rank_defs,
                f"dspark.draft.w.{mp}.ffn.gate.weight.0-128.0-5120.f32",
                ckpt.matrix(f"{mp}.ffn.gate.weight").astype("<f4"),
                "F32",
                dspark_shared,
            )

            q_wqa, s_wqa = quantize_per_channel_i8_f32(ckpt.matrix(f"{mp}.attn.wq_a.weight"))
            self._overwrite_shared(
                rank_defs,
                f"dspark.draft.w.{mp}.attn.wq_a.weight.0-1280.0-5120.i8",
                q_wqa,
                "I8",
                dspark_shared,
            )
            self._overwrite_shared(
                rank_defs,
                f"dspark.draft.w.{mp}.attn.wq_a.weight_scale.0-1280.0-1.f32",
                s_wqa,
                "F32",
                dspark_shared,
            )

            wqb_full = ckpt.matrix(f"{mp}.attn.wq_b.weight")
            sink_full = ckpt.read(f"{mp}.attn.attn_sink").astype("<f4")
            woa_full = ckpt.matrix(f"{mp}.attn.wo_a.weight")
            wob_full = ckpt.matrix(f"{mp}.attn.wo_b.weight")
            (sh_w1_q, sh_w1_s), (sh_w3_q, sh_w3_s), (sh_w2_q, sh_w2_s) = (
                quantize_per_channel_i8_f32(ckpt.matrix(f"{mp}.ffn.shared_experts.{k}.weight"))
                for k in ("w1", "w3", "w2")
            )
            self._overwrite_shared(
                rank_defs,
                f"dspark.draft.w.{mp}.ffn.shared_experts.w2.weight_scale.0-5120.0-1.f32",
                sh_w2_s,
                "F32",
                dspark_shared,
            )

            for ri in range(8):
                dgrp = f"weights/dspark/rank-{ri:02}-layers-40-42.safetensors"
                q_wqb, s_wqb = quantize_per_channel_i8_f32(wqb_full[ri * 4096 : (ri + 1) * 4096])
                sh_up = np.concatenate(
                    [sh_w1_q[ri * 288 : (ri + 1) * 288], sh_w3_q[ri * 288 : (ri + 1) * 288]], axis=0
                )
                sh_sc = np.concatenate(
                    [sh_w1_s[ri * 288 : (ri + 1) * 288, 0], sh_w3_s[ri * 288 : (ri + 1) * 288, 0]],
                    axis=0,
                )
                for bname, vals, dt in (
                    (
                        f"dspark.draft.w.{mp}.attn.wq_b.weight.{ri * 4096}-4096.0-1280.i8",
                        q_wqb,
                        "I8",
                    ),
                    (
                        f"dspark.draft.w.{mp}.attn.wq_b.weight_scale.{ri * 4096}-4096.0-1.f32",
                        s_wqb,
                        "F32",
                    ),
                    (
                        f"dspark.draft.w.{mp}.attn.attn_sink.{ri * 8}-8.0-1.f32",
                        sink_full[ri * 8 : (ri + 1) * 8].reshape(8, 1),
                        "F32",
                    ),
                    (
                        f"dspark.draft.w.{mp}.attn.wo_a.weight.{ri * 1024}-1024.0-4096.bf16",
                        to_bf16_u16(woa_full[ri * 1024 : (ri + 1) * 1024]),
                        "BF16",
                    ),
                    (
                        f"dspark.draft.w.{mp}.attn.wo_b.weight.0-5120.{ri * 1024}-1024.bf16",
                        to_bf16_u16(wob_full[:, ri * 1024 : (ri + 1) * 1024]),
                        "BF16",
                    ),
                    (f"dspark.draft.w.shared.{dl}.{ri}.up", sh_up, "I8"),
                    (f"dspark.draft.w.shared.{dl}.{ri}.scale", sh_sc, "F32"),
                    (
                        f"dspark.draft.w.shared.{dl}.{ri}.down",
                        np.ascontiguousarray(sh_w2_q[:, ri * 288 : (ri + 1) * 288]),
                        "I8",
                    ),
                ):
                    self.overwrite_buffer_tensor(rank_defs[ri][bname], vals, dtype=dt, group=dgrp)

                folder = self.staged_draft_dir / f"L{dl}_r{ri}"
                for pfx, stem, out_dim in (
                    (f"dspark.draft.w.L{dl}.['w1', 'w3']", "up", 4608),
                    (f"dspark.draft.w.L{dl}.['w2']", "down", 5120),
                ):
                    self.overwrite_buffer_from_npy(
                        rank_defs[ri][pfx + ".packed"],
                        folder / f"{stem}_w8_packed.npy",
                        dtype="I8",
                        group=dgrp,
                    )
                    self.overwrite_buffer_from_npy(
                        rank_defs[ri][pfx + ".scale"],
                        folder / f"{stem}_scale_bf16.npy",
                        dtype="BF16",
                        group=dgrp,
                    )
                    self.overwrite_buffer_tensor(
                        rank_defs[ri][pfx + ".assist"],
                        np.zeros((16, out_dim), dtype="<f4"),
                        dtype="F32",
                        group=dgrp,
                    )

    def _plan_vision(self, ckpt: Checkpoint) -> None:
        if "vision.safetensors" not in self.old_records:
            return
        vis_grp = "vision.safetensors"
        config = json.loads((self.official_dir / "config.json").read_text())
        shapes = tensor_shapes(config)
        for name, expected_shape in sorted(shapes.items()):
            raw = ckpt.matrix(name) if name.endswith(".weight") else ckpt.read(name)
            if list(raw.shape) != expected_shape:
                raise ValueError(
                    f"Vision tensor {name} shape {list(raw.shape)} != {expected_shape}"
                )
            bf16 = to_bf16_u16(raw)
            if name == "vision.patch_embed.proj.weight":
                padded_w = (expected_shape[1] + 127) // 128 * 128
                padded = np.zeros((expected_shape[0], padded_w), dtype="<u2")
                padded[:, : expected_shape[1]] = bf16
                bf16 = padded
            self.overwrite_named_tensor(name, bf16, dtype="BF16", group=vis_grp)

        for layer in range(40):
            name = f"layers.{layer}.ffn.gate.bias_vl"
            if name in self.old_index["weight_map"]:
                vals = ckpt.read(name).astype("<f4")
                perm = self.ep8_perms.get(layer)
                if perm is not None:
                    vals = np.ascontiguousarray(vals[np.asarray(perm, dtype=np.int64)])
                self.overwrite_named_tensor(name, vals, dtype="F32", group=vis_grp)

        for di in range(3):
            name = f"mtp.{di}.ffn.gate.bias_vl"
            if name in self.old_index["weight_map"]:
                self.overwrite_named_tensor(
                    name, ckpt.read(name).astype("<f4"), dtype="F32", group=vis_grp
                )

    def _plan_host_engram(self, ckpt: Checkpoint) -> None:
        if self.engram_quantizer is None:
            raise ValueError(
                "FullRefreshRelease requires an EngramQuantizer for 100% Engram refresh"
            )
        layout = json.loads((self.package / self.model["engram"]["file"]).read_text())
        self.index["metadata"]["host_row_layout"] = "i8-f32-g32-v1"
        self.index["row_records"] = {}
        self.index["row_shards"] = {}
        self.manifest["host_row_layout"] = "i8-f32-g32-v1"

        for layer in layout["layers"]:
            el = int(layer["layer"])
            prefix = f"layers.{el}.engram.embed"
            w_name, s_name = f"{prefix}.weight", f"{prefix}.scale"
            w_file = self.official_dir / ckpt.index[w_name]
            s_file = self.official_dir / ckpt.index[s_name]
            w_start, w_hdr = local_header(w_file)
            s_start, s_hdr = local_header(s_file)
            w_meta, s_meta = w_hdr[w_name], s_hdr[s_name]
            if w_meta["dtype"] != "F8_E4M3" or s_meta["dtype"] != "F8_E8M0":
                raise ValueError(
                    f"Unexpected official Engram dtypes for L{el}: {w_meta['dtype']}/{s_meta['dtype']}"
                )
            total_rows, width = int(w_meta["shape"][0]), int(w_meta["shape"][1])
            groups = width // 32
            if total_rows != int(layer["rows"]) or s_meta["shape"] != [total_rows, groups]:
                raise ValueError(f"Engram table geometry mismatch on L{el}")
            row_bytes = width + groups * 4
            w_base = w_start + int(w_meta["data_offsets"][0])
            s_base = s_start + int(s_meta["data_offsets"][0])
            self.manifest["logical_shapes"][w_name] = [total_rows, width]
            self.manifest["logical_shapes"][s_name] = [total_rows, groups]

            parts = []
            first = 0
            for head, head_rows in enumerate(layer["primes"]):
                half = (head_rows + 1) // 2
                for part, begin in enumerate(range(0, head_rows, half)):
                    count = min(half, head_rows - begin)
                    group = f"weights/host/layer-{el:02}/head-{head:02}-part-{part:02}.safetensors"
                    tname = f"{prefix}.records.part{len(parts):04}"
                    parts.append(tname)
                    self.stream_replacements[tname] = dict(
                        group=group,
                        dtype="U8",
                        shape=[count, row_bytes],
                        bytes=count * row_bytes,
                        stream=dict(
                            w_file=str(w_file),
                            w_offset=w_base + (first + begin) * width,
                            s_file=str(s_file),
                            s_offset=s_base + (first + begin) * groups,
                            rows=count,
                            width=width,
                        ),
                    )
                    self.override_groups[tname] = group
                    self.replaced_tensors.add(tname)
                first += head_rows
            if first != total_rows:
                raise ValueError(f"Engram prime buckets sum to {first} != {total_rows} on L{el}")
            self.index["row_records"][prefix] = dict(format="i8-f32-g32-v1", parts=parts)

    def _assemble_and_verify_full_coverage(self) -> None:
        """Assemble shard groups and assert zero legacy model weights survived."""
        self.groups = defaultdict(list)
        self.rewrite_groups = set()
        self.index["weight_map"] = {}
        seen: set[str] = set()
        preserved_constants: list[str] = []
        dropped_orphans: list[str] = []
        leaked_legacy: list[str] = []

        referenced: set[str] | None = None
        if getattr(self, "model", None):
            referenced = {
                b["prepared_tensor"]["name"]
                for r in self.model.get("ranks", [])
                for b in r.get("buffers", [])
                if "prepared_tensor" in b
            }
            if self.model.get("vision"):
                referenced.update(
                    b["prepared_tensor"]["name"]
                    for b in self.model["vision"].get("buffers", [])
                    if "prepared_tensor" in b
                )

        # 1. Walk existing inventory so constant tensors stay in their exact original groups.
        for old_group, _, _, name, entry in self._iter_old_tensors():
            seen.add(name)
            if name in self.stream_replacements:
                sr = self.stream_replacements[name]
                tgt = sr["group"]
                self.index["weight_map"][name] = tgt
                self.groups[tgt].append(
                    (
                        name,
                        dict(
                            dtype=sr["dtype"],
                            shape=sr["shape"],
                            bytes=sr["bytes"],
                            source=dict(engram_stream=sr["stream"]),
                        ),
                    )
                )
                self.rewrite_groups.add(old_group)
                self.rewrite_groups.add(tgt)
            elif name in self.file_replacements:
                fr = self.file_replacements[name]
                tgt = fr["group"]
                self.index["weight_map"][name] = tgt
                self.groups[tgt].append(
                    (
                        name,
                        dict(
                            dtype=fr["dtype"],
                            shape=fr["shape"],
                            bytes=fr["bytes"],
                            source=dict(file=fr["file"], offset=fr["offset"]),
                        ),
                    )
                )
                self.rewrite_groups.add(old_group)
                self.rewrite_groups.add(tgt)
            elif name in self.payloads:
                tgt = self.override_groups[name]
                self.index["weight_map"][name] = tgt
                self.groups[tgt].append((name, self._payload_entry(name, self.payloads[name])))
                self.rewrite_groups.add(old_group)
                self.rewrite_groups.add(tgt)
            elif referenced is not None and name not in referenced:
                dropped_orphans.append(f"{old_group}:{name}")
                self.rewrite_groups.add(old_group)
            else:
                if not is_allowed_constant_tensor(name):
                    leaked_legacy.append(f"{old_group}:{name}")
                preserved_constants.append(name)
                self.index["weight_map"][name] = old_group
                self.groups[old_group].append((name, entry))

        # 2. Append any newly added tensors (e.g. moved to a new layer-XX-w8 shard).
        for name, sr in self.stream_replacements.items():
            if name not in seen:
                tgt = sr["group"]
                self.index["weight_map"][name] = tgt
                self.groups[tgt].append(
                    (
                        name,
                        dict(
                            dtype=sr["dtype"],
                            shape=sr["shape"],
                            bytes=sr["bytes"],
                            source=dict(engram_stream=sr["stream"]),
                        ),
                    )
                )
                self.rewrite_groups.add(tgt)
                seen.add(name)
        for name, fr in self.file_replacements.items():
            if name not in seen:
                tgt = fr["group"]
                self.index["weight_map"][name] = tgt
                self.groups[tgt].append(
                    (
                        name,
                        dict(
                            dtype=fr["dtype"],
                            shape=fr["shape"],
                            bytes=fr["bytes"],
                            source=dict(file=fr["file"], offset=fr["offset"]),
                        ),
                    )
                )
                self.rewrite_groups.add(tgt)
                seen.add(name)
        for name, arr in self.payloads.items():
            if name not in seen:
                tgt = self.override_groups[name]
                self.index["weight_map"][name] = tgt
                self.groups[tgt].append((name, self._payload_entry(name, arr)))
                self.rewrite_groups.add(tgt)
                seen.add(name)

        if leaked_legacy:
            sample = ", ".join(leaked_legacy[:10])
            raise RuntimeError(
                f"Full-refresh coverage check failed: {len(leaked_legacy)} legacy base-model "
                f"tensors were not overwritten (e.g. {sample})"
            )

        # Drop any shard group that became empty (e.g. old layer-15-w8 when switching W8 layers).
        self.groups = defaultdict(list, {g: items for g, items in self.groups.items() if items})
        self.rewrite_groups &= set(self.groups)
        for grp, items in self.groups.items():
            sz = sum(e["bytes"] for _, e in items)
            if sz >= 4 << 30:
                raise ValueError(f"Shard {grp} exceeds 4 GiB: {sz / (1 << 30):.2f} GiB")

        self.refresh_summary["preserved_constants"] = sorted(preserved_constants)
        self.refresh_summary["rewritten_tensors"] = len(self.replaced_tensors)

    def chunks(self, entry):
        stream = entry["source"].get("engram_stream")
        if stream is not None:
            yield from engram_stream_chunks(
                quantizer=self.engram_quantizer,
                n_threads=self.engram_threads_per_shard,
                stats_acc=self.engram_stats,
                stats_lock=self.engram_stats_lock,
                **stream,
            )
            return
        yield from super().chunks(entry)

    def plan(self):
        ckpt = Checkpoint(self.official_dir)
        t0 = time.monotonic()
        try:
            ranks = self.model["ranks"]
            rank_defs = [{b["name"]: b for b in r["buffers"]} for r in ranks]

            w8_switch = rewrite_target_w8_layers(
                self.model,
                target_w8_layers=self.w8_layers,
                w8_layout=self.w8_layout,
                draft_w8_layout=self.draft_w8_layout,
            )
            self._plan_shared_and_embeddings(ckpt, rank_defs)

            sq_active = dict(q=0, attn=0, shw=0, ffn=0)
            for layer in range(40):
                self._plan_target_layer(ckpt, layer, rank_defs, sq_active)

            self._plan_dspark_layers(ckpt, rank_defs)
            self._plan_vision(ckpt)
            self._plan_host_engram(ckpt)
            self._assemble_and_verify_full_coverage()

            self.manifest["norot_upgrade"] = dict(
                basis="unrotated-official-native-grid",
                full_refresh=True,
                w8_expert_layers=self.w8_layers,
                bf16_qkv_layers=self.bf16_qkv_layers,
                draft_mode="full_w8",
                smoothquant_calibrated=self.smoothquant_dir is not None,
                smoothquant_active_layers=sq_active,
                rewritten_shards=len(self.rewrite_groups),
                hardlinked_shards=len(self.groups) - len(self.rewrite_groups),
            )
            self.manifest["w8_layout"] = dict(
                target_w8_layers=self.w8_layers,
                target=self.w8_layout,
                dspark_layers_40_42=self.draft_w8_layout,
            )
            self.manifest["ep8_expert_placement"] = bool(self.ep8_perms)
            self.refresh_summary["w8_switch"] = w8_switch
            print(
                f"Full-refresh plan complete in {time.monotonic() - t0:.1f}s: "
                f"rewriting {len(self.rewrite_groups)}/{len(self.groups)} shards, "
                f"{self.refresh_summary['rewritten_tensors']} model tensors overwritten, "
                f"{len(self.refresh_summary['preserved_constants'])} immutable constants kept",
                flush=True,
            )
            return self
        finally:
            ckpt.close()

    def finish(self):
        # Preserve the Ascend-quantized config.json (matching data/engram.json config_sha256)
        # while syncing tokenizer & attribution from the new official checkpoint.
        shutil.copyfile(self.source / "config.json", self.output / "config.json")
        for name in ("tokenizer.json", "tokenizer_config.json"):
            src = self.official_dir / name
            if not src.exists():
                src = self.source / name
            shutil.copyfile(src, self.output / name)

        # Always keep Orinfer's canonical DSv4.1 Jinja template (matching crates/orinfer-api).
        repo_template = ROOT / "python/orinfer_build/models/deepseek_v41/templates/chat.jinja"
        tpl_src = repo_template if repo_template.exists() else (self.source / "chat_template.jinja")
        shutil.copyfile(tpl_src, self.output / "chat_template.jinja")

        gen_src = self.source / "generation_config.json"
        if not gen_src.exists():
            gen_src = self.official_dir / "generation_config.json"
        shutil.copyfile(gen_src, self.output / "generation_config.json")

        for src_name, dst_name in (("LICENSE", "LICENSE"), ("README.md", "SOURCE-README.md")):
            src = self.official_dir / src_name
            if not src.exists():
                src = self.source / dst_name
            if src.exists():
                shutil.copyfile(src, self.output / dst_name)

        # Certify Vision FP16 V-range on the newly exported vision.safetensors.
        vis_path = self.output / "vision.safetensors"
        if vis_path.exists():
            config = json.loads((self.output / "config.json").read_text())
            self.manifest["vision_value_compute"] = certify_values(vis_path, config)

        if self.engram_stats["energy"] > 0.0:
            self.manifest["engram_quant_rel_l2"] = math.sqrt(
                self.engram_stats["err"] / self.engram_stats["energy"]
            )

        index_path = self.output / "model.safetensors.index.json"
        atomic_json(index_path, self.index)
        self.model["index"] = dict(file=index_path.name, sha256=file_hash(index_path))
        self.model["config"] = dict(
            file="config.json", sha256=file_hash(self.output / "config.json")
        )

        # Refresh package-embedded DSpark data/draft_*.bin weights from the official checkpoint.
        ckpt = Checkpoint(self.official_dir)
        try:
            draft_data = build_draft_package_data(ckpt)
        finally:
            ckpt.close()
        apply_package_data_overrides(self.model, draft_data)

        missing_rope = [
            v["file"]
            for v in self.model.get("rope", {}).values()
            if not (self.package / v["file"]).is_file()
        ]
        if missing_rope:
            raise FileNotFoundError(
                "Source execution package is missing expanded RoPE files "
                f"({', '.join(missing_rope)}). Pass the installed execution cache directory "
                "(after `orinfer package install`) as --source-execution."
            )

        target = self.execution_output / ".building"
        target.mkdir(parents=True)
        from orinfer_build.models.deepseek_v41.publication import prepare_execution

        prepare_execution(self.model, self.package, target)
        for rel, raw in draft_data.items():
            dst = target / rel
            if dst.exists():
                dst.write_bytes(raw)
        atomic_json(target / "model.json", self.model, compact=True)
        atomic_json(
            target / "package.json",
            dict(
                schema_version=1,
                backend="ascend",
                plan=dict(file="model.json", sha256=file_hash(target / "model.json")),
            ),
            compact=True,
        )
        digest = file_hash(target / "package.json")
        target.rename(target.with_name(digest))

        desc = json.loads((self.source / "cache/model.json").read_text())
        desc["execution_package"] = digest
        desc["frontend_assets"] = {
            name: file_hash(self.output / name)
            for name in ("tokenizer.json", "chat_template.jinja", "generation_config.json")
        }
        (self.output / "cache").mkdir(exist_ok=True)
        atomic_json(self.output / "cache/model.json", desc)
        self.manifest["source_package"] = digest
        atomic_json(self.output / "release-manifest.json", self.manifest)
        atomic_json(
            self.output / "export-state.json",
            dict(
                phase="exported_pending_validation",
                files=len(self.groups),
                bytes=sum(v["bytes"] for v in self.manifest["files"].values()),
            ),
        )

        licenses = self.execution_output / digest / "licenses"
        licenses.mkdir(exist_ok=True)
        for source, name in [
            ("LICENSE", "orinfer-LICENSE"),
            ("COPYING", "orinfer-COPYING"),
            ("kernels/ascend/LICENSE.tilelang", "TileLang-LICENSE"),
            ("python/orinfer_build/models/deepseek_v41/LICENSE", "DeepSeek-adapter-LICENSE"),
        ]:
            shutil.copyfile(ROOT / source, licenses / name)
        for root in (self.output, self.execution_output / digest):
            for path in root.rglob("*.json"):
                path.chmod(0o644)


def write_sha256sums(model_dir: Path) -> Path:
    """Write deterministic SHA256SUMS for every non-temporary file in the release directory."""
    lines = []
    manifest_path = model_dir / "release-manifest.json"
    shard_hashes = (
        {k: v["sha256"] for k, v in json.loads(manifest_path.read_text())["files"].items()}
        if manifest_path.exists()
        else {}
    )
    for path in sorted(model_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(model_dir))
        if rel in ("SHA256SUMS", "export-state.json"):
            continue
        digest = shard_hashes.get(rel) or file_hash(path)
        lines.append(f"{digest}  {rel}\n")
    out = model_dir / "SHA256SUMS"
    out.write_text("".join(lines))
    return out


def refresh_command(args) -> dict:
    t0 = time.monotonic()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = args.prep_dir.resolve() if args.prep_dir else (work_dir / "prepared-experts")
    draft_prep_dir = (
        args.draft_prep_dir.resolve() if args.draft_prep_dir else (work_dir / "prepared-draft")
    )
    staged_prep_dir = work_dir / "staged-experts"
    staged_draft_dir = work_dir / "staged-draft"
    cache_dir = work_dir / "native-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    Decoder(cache_dir)
    SSZQuantizer(cache_dir)
    engram_q = EngramQuantizer(cache_dir, n_threads=args.engram_threads)

    w8_set = set(args.w8_layers)
    bf16_layers = (
        list(range(40))
        if args.bf16_qkv == "all"
        else (list(KV_SOURCE_LAYERS) if args.bf16_qkv == "kv-sources" else [])
    )

    # 1. Ensure target & draft expert banks exist (data-free SSZ/exact-W8 fallback if uncalibrated).
    ctx = multiprocessing.get_context("spawn")
    target_tasks = [
        (
            str(args.official_dir),
            layer,
            r,
            [f"layers.{layer}.ffn.experts.{r * 48 + local}" for local in range(48)],
            layer in w8_set,
            layer in w8_set,
            str(prep_dir),
            str(cache_dir),
            False,
        )
        for layer in range(40)
        for r in range(8)
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        list(pool.map(_prepare_bank, target_tasks))

    draft_tasks = [
        (
            str(args.official_dir),
            40 + di,
            r,
            [f"mtp.{di}.ffn.experts.{r * 16 + local}" for local in range(16)],
            True,
            True,
            str(draft_prep_dir),
            str(cache_dir),
            True,
        )
        for di in range(3)
        for r in range(8)
    ]
    with ProcessPoolExecutor(max_workers=min(args.workers, 24), mp_context=ctx) as pool:
        list(pool.map(_prepare_bank, draft_tasks))

    # 2. Resolve optional EP8 expert placement (from explicit file or routing-counts.json).
    ep8_perms = None
    ep8_summary = None
    if args.ep8_placement:
        ep8_perms = load_ep8_placement(args.ep8_placement)
    elif args.routing_counts:
        raw_rc = json.loads(args.routing_counts.read_text())
        counts = np.asarray(
            raw_rc["counts"] if isinstance(raw_rc, dict) else raw_rc, dtype=np.float64
        )
        ep8_perms, ep8_summary = solve_ep8_placement(counts, num_ranks=8)
        atomic_json(
            work_dir / "ep8-placement.json",
            dict(
                schema_version=1,
                summary=ep8_summary,
                perms={str(k): v for k, v in sorted(ep8_perms.items())},
            ),
        )

    # 3. Stage per-layer EP8-permuted and FRACTAL_NZ-packed expert banks on disk.
    if staged_prep_dir.exists():
        shutil.rmtree(staged_prep_dir)
    if staged_draft_dir.exists():
        shutil.rmtree(staged_draft_dir)
    staged_prep_dir.mkdir(parents=True)
    staged_draft_dir.mkdir(parents=True)

    print("Staging target expert banks (EP8 permutation + FRACTAL_NZ W8)...", flush=True)
    for layer in range(40):
        _stage_layer_experts(
            layer=layer,
            prep_dir=prep_dir,
            stage_dir=staged_prep_dir,
            is_w8=(layer in w8_set),
            w8_layout=args.w8_layout,
            perm=ep8_perms.get(layer) if ep8_perms else None,
        )
    print("Staging DSpark W8 expert banks...", flush=True)
    _stage_draft_experts(
        draft_prep_dir=draft_prep_dir,
        stage_dir=staged_draft_dir,
        draft_w8_layout=args.draft_w8_layout,
    )

    # 4. Run full-refresh export (zero legacy weight inheritance).
    model_out = work_dir / "model"
    exec_out = work_dir / "exec-cache"
    for d in (model_out, exec_out):
        if d.exists():
            shutil.rmtree(d)

    rel = FullRefreshRelease(
        args.base_model,
        model_out,
        execution_output=exec_out,
        source_execution=args.source_execution,
        official_dir=args.official_dir,
        staged_prep_dir=staged_prep_dir,
        staged_draft_dir=staged_draft_dir,
        w8_layers=args.w8_layers,
        bf16_qkv_layers=bf16_layers,
        w8_layout=args.w8_layout,
        draft_w8_layout=args.draft_w8_layout,
        smoothquant_dir=args.smoothquant_dir.resolve() if args.smoothquant_dir else None,
        ep8_perms=ep8_perms,
        engram_quantizer=engram_q,
        engram_threads_per_shard=args.engram_threads,
    )
    rel.plan().export(workers=args.export_workers)

    # Clean up temporary staged banks once physical safetensors are fsynced.
    shutil.rmtree(staged_prep_dir, ignore_errors=True)
    shutil.rmtree(staged_draft_dir, ignore_errors=True)

    desc = json.loads((model_out / "cache/model.json").read_text())
    orig_digest = desc["execution_package"]
    digest = orig_digest
    final_exec_cache = exec_out
    installed_exec_cache = exec_out
    if args.compact_engine:
        from orinfer_build.models.deepseek_v41.publication import publish_execution

        compact_cache = work_dir / "compact-cache"
        if compact_cache.exists():
            shutil.rmtree(compact_cache)
        compact_dir = publish_execution(
            exec_out / orig_digest,
            compact_cache,
            compact_rope=True,
            engine=args.compact_engine,
        )
        digest = compact_dir.name
        desc["execution_package"] = digest
        atomic_json(model_out / "cache/model.json", desc)
        manifest = json.loads((model_out / "release-manifest.json").read_text())
        manifest["source_package"] = digest
        atomic_json(model_out / "release-manifest.json", manifest)
        final_exec_cache = compact_cache

        # Also materialize an immediately runnable execution cache (compact package + expanded RoPE)
        # so `ORINFER_EXECUTION_CACHE=<installed_exec_cache> orinfer validate-model` works directly.
        installed_cache = work_dir / "installed-exec-cache"
        if installed_cache.exists():
            shutil.rmtree(installed_cache)
        installed_pkg = installed_cache / digest
        shutil.copytree(compact_dir, installed_pkg)
        orig_pkg = exec_out / orig_digest
        for rope_info in rel.model.get("rope", {}).values():
            rope_rel = rope_info["file"]
            dst = installed_pkg / rope_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(orig_pkg / rope_rel, dst)
        installed_exec_cache = installed_cache

    if ep8_perms:
        atomic_json(
            model_out / "ep8-placement.json",
            dict(
                schema_version=1,
                summary=ep8_summary,
                perms={str(k): v for k, v in sorted(ep8_perms.items())},
            ),
        )

    write_sha256sums(model_out)

    proof = None
    if not args.skip_verify:
        proof = verify_release(
            model_out, workers=args.export_workers, execution_output=installed_exec_cache
        )
        atomic_json(model_out / "export-state.json", proof)

    result = dict(
        model=str(model_out),
        execution_cache=str(final_exec_cache),
        installed_execution_cache=str(installed_exec_cache),
        execution_package=digest,
        w8_layers=sorted(w8_set),
        w8_layout=args.w8_layout,
        draft_w8_layout=args.draft_w8_layout,
        ep8_balanced=bool(ep8_perms),
        ep8_summary=ep8_summary,
        engram_rel_l2=rel.manifest.get("engram_quant_rel_l2"),
        vision_max_v=rel.manifest.get("vision_value_compute", {}).get("maximum"),
        verified=proof is not None,
        elapsed_s=round(time.monotonic() - t0, 1),
    )
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--source-execution", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--prep-dir", type=Path, default=None)
    parser.add_argument("--draft-prep-dir", type=Path, default=None)
    parser.add_argument("--smoothquant-dir", type=Path, default=None)
    parser.add_argument("--routing-counts", type=Path, default=None)
    parser.add_argument("--ep8-placement", type=Path, default=None)
    parser.add_argument("--w8-layers", type=int, nargs="*", default=[15, 39])
    parser.add_argument("--bf16-qkv", choices=["all", "kv-sources", "none"], default="kv-sources")
    parser.add_argument("--w8-layout", choices=["nz", "nd"], default="nz")
    parser.add_argument(
        "--draft-w8-layout", choices=["transposed_nz", "nd"], default="transposed_nz"
    )
    parser.add_argument("--compact-engine", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--export-workers", type=int, default=16)
    parser.add_argument("--engram-threads", type=int, default=4)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    refresh_command(args)


if __name__ == "__main__":
    main()
