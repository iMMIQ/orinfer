"""Convert Qwen4-35B-A3B W8 dense projections (and optionally lm_head) to single-resident row-Q4."""

from __future__ import annotations

from functools import partial
import hashlib
import json
import math
from pathlib import Path

import numpy as np


_DTYPE_BYTES = {
    "i8": 1,
    "u8": 1,
    "f16": 2,
    "bf16": 2,
    "u16": 2,
    "i16": 2,
    "f32": 4,
    "i32": 4,
    "u32": 4,
    "u64": 8,
}


def _tensor_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _retire_children(kernels, launches, base: str):
    for kind in ("/rows/", "/skip/", "/choice/"):
        prefix = base + kind
        for kname in list(kernels.keys()):
            if kname.startswith(prefix):
                kernels.pop(kname, None)
                launches.pop(kname, None)


def _emit_cached(
    compiler,
    work: Path,
    old,
    name: str,
    bindings,
    cap: int,
    *,
    build,
    key: str,
    symbolic: bool = True,
    pass_configs=None,
):
    folder = work / "aot" / key
    if (
        (folder / "kernel.cubin").exists()
        and (folder / "host.txt").exists()
        and (folder / "kernel.cu").exists()
    ):
        return compiler.emit(
            old,
            name,
            bindings,
            cap,
            key=key,
            symbolic=symbolic,
            artifact=folder,
        )
    return compiler.emit(
        old,
        name,
        bindings,
        cap,
        build=build,
        key=key,
        symbolic=symbolic,
        pass_configs=pass_configs,
    )


def _quantize_shards(
    weights_dir: Path,
    data: dict,
    package: dict,
    compiler,
    text: dict,
    *,
    include_pre: bool,
    include_out: bool,
    include_shexp: bool,
    include_lm_head: bool,
):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from orinfer_build.quantization.row_q4_gpu import fit

    index_path = weights_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    wmap = index["weight_map"]

    h = text["hidden_size"]
    f = text["shared_expert_intermediate_size"]
    qh = text["num_attention_heads"]
    hd = text["head_dim"]
    full_q = qh * hd  # 4096
    hk = text["linear_num_key_heads"]
    hv = text["linear_num_value_heads"]
    kd = text["linear_key_head_dim"]
    vd = text["linear_value_head_dim"]
    qkv_dim = 2 * hk * kd + hv * vd  # 8192
    mixer_dim = hv * vd  # 4096
    vocab = text["vocab_size"]
    layer_types = text["layer_types"]

    # Build conversion list: (weight_base, N, K, signs_name, signs_arr_or_existing_key)
    # Plus fused GDN qkv+z pairs: (qkv_base, z_base, qkvz_base, qkv_dim, mixer_dim, K, signs_name, signs_arr)
    specs: list[tuple[str, int, int, str, np.ndarray | str]] = []
    fused_pairs: list[tuple[str, str, str, int, int, int, str, np.ndarray]] = []

    def make_signs(seed: int, k: int) -> np.ndarray:
        return np.random.default_rng(seed).choice(np.array([-1, 1], np.int8), k)

    for layer, kind in enumerate(layer_types):
        p = f"model.language_model.layers.{layer}"
        if include_pre:
            sname = f"{p}.pre.q4_signs"
            sarr = make_signs(20261002 + 10000 + layer, h)
            if kind == "linear_attention":
                fused_pairs.append(
                    (
                        f"{p}.linear_attn.in_proj_qkv.weight",
                        f"{p}.linear_attn.in_proj_z.weight",
                        f"{p}.linear_attn.in_proj_qkvz.weight",
                        qkv_dim,
                        mixer_dim,
                        h,
                        sname,
                        sarr,
                    )
                )
            else:
                specs.append((f"{p}.self_attn.q_proj.weight", 2 * full_q, h, sname, sarr))
        if include_out:
            sname = f"{p}.out.q4_signs"
            sarr = make_signs(20261002 + 20000 + layer, mixer_dim)
            if kind == "linear_attention":
                specs.append((f"{p}.linear_attn.out_proj.weight", h, mixer_dim, sname, sarr))
            else:
                specs.append((f"{p}.self_attn.o_proj.weight", h, full_q, sname, sarr))
        if include_shexp:
            exp_signs = f"{p}.mlp.experts.gate_up_proj.signs"
            specs.append((f"{p}.mlp.shared_expert.gate_proj.weight", f, h, exp_signs, exp_signs))
            specs.append((f"{p}.mlp.shared_expert.up_proj.weight", f, h, exp_signs, exp_signs))
            sd_name = f"{p}.shared_down.q4_signs"
            sd_arr = make_signs(20261002 + 30000 + layer, f)
            specs.append((f"{p}.mlp.shared_expert.down_proj.weight", h, f, sd_name, sd_arr))

    # Also convert MTP layer 0 dense projections if present!
    mtp_q = "mtp.layers.0.self_attn.q_proj.weight"
    if f"{mtp_q}.int8" in compiler.buffers:
        mp = "mtp.layers.0"
        if include_pre:
            sname = f"{mp}.pre.q4_signs"
            sarr = make_signs(20261002 + 19999, h)
            specs.append((f"{mp}.self_attn.q_proj.weight", 2 * full_q, h, sname, sarr))
        if include_out:
            sname = f"{mp}.out.q4_signs"
            sarr = make_signs(20261002 + 29999, full_q)
            specs.append((f"{mp}.self_attn.o_proj.weight", h, full_q, sname, sarr))
        if include_shexp:
            exp_signs = f"{mp}.mlp.experts.gate_up_proj.signs"
            specs.append((f"{mp}.mlp.shared_expert.gate_proj.weight", f, h, exp_signs, exp_signs))
            specs.append((f"{mp}.mlp.shared_expert.up_proj.weight", f, h, exp_signs, exp_signs))
            sd_name = f"{mp}.shared_down.q4_signs"
            sd_arr = make_signs(20261002 + 39999, f)
            specs.append((f"{mp}.mlp.shared_expert.down_proj.weight", h, f, sd_name, sd_arr))

    if include_lm_head:
        sname = "lm_head.weight.q4_signs"
        sarr = make_signs(20261002 + 40000, h)
        specs.append(("lm_head.weight", vocab, h, sname, sarr))

    # Load any existing signs referenced from expert shards
    existing_signs_cache: dict[str, np.ndarray] = {}
    needed_existing_by_shard: dict[str, list[str]] = {}
    for _, _, _, _, sign_src in specs:
        if isinstance(sign_src, str) and sign_src not in existing_signs_cache:
            shard = wmap[sign_src]
            needed_existing_by_shard.setdefault(shard, []).append(sign_src)
    for shard, keys in sorted(needed_existing_by_shard.items()):
        with safe_open(weights_dir / shard, framework="pt", device="cpu") as sf:
            for k in sorted(set(keys)):
                existing_signs_cache[k] = sf.get_tensor(k).numpy().astype(np.int8, copy=True)

    # Group single-matrix conversions by target shard
    by_shard: dict[str, list[tuple[str, int, int, str, np.ndarray | str]]] = {}
    for item in specs:
        base = item[0]
        w_name = f"{base}.int8"
        s_name = f"{base}.scale"
        if w_name not in compiler.buffers or s_name not in compiler.buffers:
            raise ValueError(f"Missing W8 buffer for {base}")
        shard = wmap[compiler.buffers[w_name]["data"]["tensor"]]
        if wmap[compiler.buffers[s_name]["data"]["tensor"]] != shard:
            raise ValueError(f"Mismatched shard for {w_name} and {s_name}")
        by_shard.setdefault(shard, []).append(item)

    # Pre-plan fused GDN qkv+z conversions (handling same-shard or cross-shard sources cleanly)
    shard_deletes: dict[str, list[str]] = {}
    shard_adds: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    retired_buffers: set[str] = set()
    new_buffer_entries: list[dict] = []
    new_contract_entries: list[dict] = []

    if fused_pairs:
        needed_by_shard: dict[str, list[str]] = {}
        pair_sources: list[tuple[tuple, str, str, str, str, str]] = []
        for pair in fused_pairs:
            qkv_base, z_base, _qkvz, _n1, _n2, _k, _sn, _sa = pair
            for b in (qkv_base, z_base):
                if f"{b}.int8" not in compiler.buffers or f"{b}.scale" not in compiler.buffers:
                    raise ValueError(f"Missing W8 buffer for {b}")
            qkv_wk = compiler.buffers[f"{qkv_base}.int8"]["data"]["tensor"]
            qkv_sk = compiler.buffers[f"{qkv_base}.scale"]["data"]["tensor"]
            z_wk = compiler.buffers[f"{z_base}.int8"]["data"]["tensor"]
            z_sk = compiler.buffers[f"{z_base}.scale"]["data"]["tensor"]
            dst_shard = wmap[qkv_wk]
            for tk in (qkv_wk, qkv_sk, z_wk, z_sk):
                sh = wmap[tk]
                needed_by_shard.setdefault(sh, []).append(tk)
                shard_deletes.setdefault(sh, []).append(tk)
            pair_sources.append((pair, dst_shard, qkv_wk, qkv_sk, z_wk, z_sk))

        loaded_w8: dict[str, torch.Tensor] = {}
        for sh, keys in sorted(needed_by_shard.items()):
            with safe_open(weights_dir / sh, framework="pt", device="cpu") as sf:
                for tk in sorted(set(keys)):
                    loaded_w8[tk] = sf.get_tensor(tk)

        for (
            (qkv_base, z_base, qkvz_base, n1, n2, k_dim, signs_name, signs_arr),
            dst_shard,
            qkv_wk,
            qkv_sk,
            z_wk,
            z_sk,
        ) in pair_sources:
            qkv_i8 = loaded_w8.pop(qkv_wk)
            qkv_sc = loaded_w8.pop(qkv_sk)
            z_i8 = loaded_w8.pop(z_wk)
            z_sc = loaded_w8.pop(z_sk)
            if list(qkv_i8.shape) != [n1, k_dim] or list(z_i8.shape) != [n2, k_dim]:
                raise ValueError(f"Unexpected GDN qkv/z shapes: {qkv_i8.shape}, {z_i8.shape}")
            raw_qkv = qkv_i8.numpy().astype(np.float32) * qkv_sc.numpy().astype(np.float32)[:, None]
            raw_z = z_i8.numpy().astype(np.float32) * z_sc.numpy().astype(np.float32)[:, None]
            fit_qkv = fit(raw_qkv, signs_arr)
            fit_z = fit(raw_z, signs_arr)
            packed_u16 = np.ascontiguousarray(
                np.concatenate(
                    [
                        np.ascontiguousarray(fit_qkv.packed).view(np.uint16),
                        np.ascontiguousarray(fit_z.packed).view(np.uint16),
                    ],
                    axis=0,
                )
            )
            scales_f16 = np.ascontiguousarray(
                np.concatenate([fit_qkv.scales, fit_z.scales], axis=0)
            )
            for tk in (qkv_wk, qkv_sk, z_wk, z_sk):
                del wmap[tk]
            for dead_b in (
                f"{qkv_base}.int8",
                f"{qkv_base}.scale",
                f"{z_base}.int8",
                f"{z_base}.scale",
            ):
                retired_buffers.add(dead_b)
            shard_adds.setdefault(dst_shard, []).extend(
                [
                    (f"{qkvz_base}.q4_packed", "u16", packed_u16),
                    (f"{qkvz_base}.q4_scale", "f16", scales_f16),
                    (signs_name, "i8", np.ascontiguousarray(signs_arr)),
                ]
            )
        torch.cuda.empty_cache()

    all_shards = sorted(set(by_shard.keys()) | set(shard_deletes.keys()) | set(shard_adds.keys()))
    for shard in all_shards:
        entries = by_shard.get(shard, [])
        shard_path = weights_dir / shard
        tensors = {}
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            meta = dict(sf.metadata() or {})
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)

        for tk in shard_deletes.get(shard, []):
            tensors.pop(tk, None)
            meta.pop(f"orin.layout.{tk}", None)

        emitted_signs_in_shard: set[str] = set()
        for bname, dtype_str, arr in shard_adds.get(shard, []):
            tensors[bname] = torch.from_numpy(arr.copy())
            wmap[bname] = shard
            meta[f"orin.layout.{bname}"] = "native_contiguous"
            data_ref = dict(tensor=bname, sha256=_tensor_sha256(arr))
            desc = dict(
                name=bname,
                dtype=dtype_str,
                shape=list(arr.shape),
                alignment=256,
                layout="native_contiguous",
                access="read",
                data=data_ref,
            )
            new_buffer_entries.append(desc)
            new_contract_entries.append({k: v for k, v in desc.items() if k != "data"})
        for base, n_dim, k_dim, signs_name, sign_src in entries:
            w_name = f"{base}.int8"
            s_name = f"{base}.scale"
            w_key = compiler.buffers[w_name]["data"]["tensor"]
            s_key = compiler.buffers[s_name]["data"]["tensor"]
            w_i8 = tensors.pop(w_key)
            w_sc = tensors.pop(s_key)
            if list(w_i8.shape) != [n_dim, k_dim] or w_i8.dtype != torch.int8:
                raise ValueError(
                    f"Unexpected W8 shape/dtype for {w_name}: {w_i8.shape} {w_i8.dtype}"
                )
            if list(w_sc.shape) != [n_dim] or w_sc.dtype != torch.float16:
                raise ValueError(f"Unexpected W8 scale for {s_name}: {w_sc.shape} {w_sc.dtype}")

            signs_arr = existing_signs_cache[sign_src] if isinstance(sign_src, str) else sign_src
            # Chunk large matrices (like lm_head 248320x2048) on GPU so peak VRAM stays small!
            chunk_n = 32768
            if n_dim <= chunk_n:
                raw = w_i8.numpy().astype(np.float32) * w_sc.numpy().astype(np.float32)[:, None]
                fitted = fit(raw, signs_arr)
                packed_u16 = np.ascontiguousarray(fitted.packed).view(np.uint16)
                scales_f16 = np.ascontiguousarray(fitted.scales)
            else:
                packed_chunks = []
                scale_chunks = []
                w_np = w_i8.numpy()
                sc_np = w_sc.numpy().astype(np.float32)
                for row0 in range(0, n_dim, chunk_n):
                    row1 = min(row0 + chunk_n, n_dim)
                    raw = w_np[row0:row1].astype(np.float32) * sc_np[row0:row1, None]
                    fitted = fit(raw, signs_arr)
                    packed_chunks.append(np.ascontiguousarray(fitted.packed).view(np.uint16))
                    scale_chunks.append(np.ascontiguousarray(fitted.scales))
                packed_u16 = np.ascontiguousarray(np.concatenate(packed_chunks, axis=0))
                scales_f16 = np.ascontiguousarray(np.concatenate(scale_chunks, axis=0))

            del wmap[w_key]
            del wmap[s_key]
            meta.pop(f"orin.layout.{w_key}", None)
            meta.pop(f"orin.layout.{s_key}", None)
            retired_buffers.add(w_name)
            retired_buffers.add(s_name)

            to_add = [
                (f"{base}.q4_packed", "u16", packed_u16),
                (f"{base}.q4_scale", "f16", scales_f16),
            ]
            if not isinstance(sign_src, str) and signs_name not in emitted_signs_in_shard:
                emitted_signs_in_shard.add(signs_name)
                to_add.append((signs_name, "i8", np.ascontiguousarray(signs_arr)))

            for bname, dtype_str, arr in to_add:
                tensors[bname] = torch.from_numpy(arr.copy())
                wmap[bname] = shard
                meta[f"orin.layout.{bname}"] = "native_contiguous"
                data_ref = dict(tensor=bname, sha256=_tensor_sha256(arr))
                desc = dict(
                    name=bname,
                    dtype=dtype_str,
                    shape=list(arr.shape),
                    alignment=256,
                    layout="native_contiguous",
                    access="read",
                    data=data_ref,
                )
                new_buffer_entries.append(desc)
                new_contract_entries.append({k: v for k, v in desc.items() if k != "data"})

        tmp = shard_path.with_suffix(".tmp")
        save_file(tensors, str(tmp), metadata=meta)
        tmp.replace(shard_path)
        del tensors
        torch.cuda.empty_cache()

    data["metadata"]["buffers"] = [
        b for b in data["metadata"]["buffers"] if b["name"] not in retired_buffers
    ] + new_buffer_entries
    for dead in retired_buffers:
        data["buffer_scopes"].pop(dead, None)
        compiler.buffers.pop(dead, None)
    for b in new_buffer_entries:
        data["buffer_scopes"][b["name"]] = "weights"
        compiler.buffers[b["name"]] = b
    package["buffer_contracts"] = [
        b for b in package["buffer_contracts"] if b["name"] not in retired_buffers
    ] + new_contract_entries

    total_weight_bytes = sum(
        math.prod(b["shape"]) * _DTYPE_BYTES[b["dtype"]]
        for b in data["metadata"]["buffers"]
        if b.get("data") is not None
    )
    data["metadata"]["weight_bytes"] = total_weight_bytes
    if "metadata" in index and "total_size" in index["metadata"]:
        index["metadata"]["total_size"] = total_weight_bytes
    tmp_idx = index_path.with_suffix(".tmp")
    tmp_idx.write_text(json.dumps(index, indent=2) + "\n")
    tmp_idx.replace(index_path)
    print(
        f"  Q4 dense quantized {len(specs)} matrices + {len(fused_pairs)} fused QKVZ pairs -> weight_bytes={total_weight_bytes / 1e6:.2f} MB",
        flush=True,
    )


def publish(
    data: dict,
    package: dict,
    compiler,
    work: Path,
    kernels: dict,
    launches: dict,
    text: dict,
    *,
    weights_dir: Path,
    include_pre: bool = True,
    include_out: bool = True,
    include_shexp: bool = True,
    include_lm_head: bool = False,
):
    from kernels.cuda.model.int8_projection import int8_projection
    from kernels.cuda.model.q4_projection import (
        q4_decode,
        q4_dp4a_vec4,
        q4_linear_staged,
        q4_projection_swiz,
        q4_swiglu_gemv,
        q4_swiglu_staged,
        q4_swiglu_swiz,
        unpack_q4,
    )
    from kernels.cuda.model.rotation_a8 import (
        fused_quant_rot2048_a8,
        rotate_activation_a8,
        rotate_activation_a8_vec4,
    )

    _quantize_shards(
        weights_dir,
        data,
        package,
        compiler,
        text,
        include_pre=include_pre,
        include_out=include_out,
        include_shexp=include_shexp,
        include_lm_head=include_lm_head,
    )

    # Register temporary INT8 expansion workspaces for large-M prefill (M >= 257).
    # Single-resident Q4 weights remain the sole resident weight bank; these are
    # reusable per-call compute scratch buffers.
    def ensure_ws(ws_name: str, shape: list[int]) -> dict:
        desc = dict(
            name=ws_name,
            dtype="i8",
            shape=shape,
            alignment=256,
            layout="native_contiguous",
            access="read_write",
        )
        if ws_name not in compiler.buffers:
            data["metadata"]["buffers"].append(dict(desc, data=None))
            data["buffer_scopes"][ws_name] = "workspace"
            package["buffer_contracts"].append(desc)
            compiler.buffers[ws_name] = desc
        return dict(kind="buffer", name=ws_name)

    h = text["hidden_size"]
    f = text["shared_expert_intermediate_size"]
    qh = text["num_attention_heads"]
    hd = text["head_dim"]
    full_q = qh * hd  # 4096
    hk = text["linear_num_key_heads"]
    hv = text["linear_num_value_heads"]
    kd = text["linear_key_head_dim"]
    vd = text["linear_value_head_dim"]
    qkv_dim = 2 * hk * kd + hv * vd  # 8192
    mixer_dim = hv * vd  # 4096
    vocab = text["vocab_size"]
    layer_types = text["layer_types"]
    skip_tpl = next(k for n, k in kernels.items() if "/skip/" in n)

    ws_expand = {
        (qkv_dim + mixer_dim, h): ensure_ws("Qwen4ExpandedQkvz", [qkv_dim + mixer_dim, h]),
        (qkv_dim, h): ensure_ws("Qwen4ExpandedQkv", [qkv_dim, h]),
        (mixer_dim, h): ensure_ws("Qwen4ExpandedZ", [mixer_dim, h]),
        (h, mixer_dim): ensure_ws("Qwen4ExpandedOut", [h, mixer_dim]),
        (h, f): ensure_ws("Qwen4ExpandedSharedDown", [h, f]),
    }

    def buf(name: str) -> dict:
        return dict(kind="buffer", name=name)

    def emit_v(old, name, bindings, cap, build, key, *, symbolic=True, pass_configs=None):
        item, launch = _emit_cached(
            compiler,
            work,
            old,
            name,
            bindings,
            cap,
            build=build,
            key=key,
            symbolic=symbolic,
            pass_configs=pass_configs,
        )
        kernels[name] = item
        if symbolic:
            launches[name] = launch
        else:
            launch["capacity"] = cap
            launches[name] = launch

    def add_skip(base: str, lo: int, hi: int):
        sname = f"{base}/skip/{lo}-{hi}"
        kernels[sname] = dict(skip_tpl, name=sname)

    def replace_q4_linear(
        proj_name: str,
        weight_base: str,
        n_dim: int,
        k_dim: int,
        cap: int,
        *,
        a_buf: str,
        as_buf: str,
        out_dtype: str = "float16",
        dp4a_bn_small: int = 16,
        bk_tc: int = 256,
        verify_bn: int = 32,
        verify_bk: int = 0,
        verify_s16: int = 1,
        swiz_bk: int = 64,
        swiz_stages: int = 3,
        swiz_group_m: int = 4,
        m4_mode: str = "vec4",
        staged_range: tuple[int, int, int, int, int] | None = None,
        expand_from: int = 0,
        expand_g0_max: int = 0,
        split_n: int = 0,
        out2_buf: str | None = None,
    ):
        old = kernels[proj_name]
        p = compiler.pointers(old)
        if split_n:
            if not out2_buf:
                raise ValueError(f"split_n={split_n} requires out2_buf on {proj_name}")
            bind = dict(
                A=buf(a_buf),
                AS=buf(as_buf),
                W=buf(f"{weight_base}.q4_packed"),
                S=buf(f"{weight_base}.q4_scale"),
                Out1=p["Output"],
                Out2=buf(out2_buf),
            )
            sp_tag = f"-sp{split_n}"
        else:
            bind = dict(
                A=buf(a_buf),
                AS=buf(as_buf),
                W=buf(f"{weight_base}.q4_packed"),
                S=buf(f"{weight_base}.q4_scale"),
                Out=p["Output"],
            )
            sp_tag = ""
        _retire_children(kernels, launches, proj_name)
        # Base kernel: large-M prefill swizzled Q4 TC (for cap > 128) or TC 32x64 (for head cap=128)
        if cap > 128:
            gm_tag = f"-g{swiz_group_m}" if swiz_group_m != 4 else ""
            emit_v(
                old,
                proj_name,
                bind,
                cap,
                partial(
                    q4_projection_swiz.__wrapped__,
                    cap,
                    n_dim,
                    k_dim,
                    block_m=128,
                    block_n=128,
                    block_k=swiz_bk,
                    stages=swiz_stages,
                    group_m=swiz_group_m,
                    output_dtype=out_dtype,
                    dynamic_rows=True,
                    split_n=split_n,
                ),
                f"q4-lin-swiz-m128-n128-k{swiz_bk}-s{swiz_stages}{gm_tag}-{out_dtype}-{cap}-{n_dim}-{k_dim}{sp_tag}",
            )
            emit_v(
                old,
                f"{proj_name}/rows/33-128",
                bind,
                cap,
                partial(
                    q4_projection_swiz.__wrapped__,
                    cap,
                    n_dim,
                    k_dim,
                    block_m=64,
                    block_n=64,
                    block_k=swiz_bk,
                    stages=swiz_stages,
                    group_m=4,
                    output_dtype=out_dtype,
                    dynamic_rows=True,
                    split_n=split_n,
                ),
                f"q4-lin-swiz-m64-n64-k{swiz_bk}-s{swiz_stages}-{out_dtype}-{cap}-{n_dim}-{k_dim}{sp_tag}",
            )
            if expand_from and cap >= expand_from and (n_dim, k_dim) in ws_expand:
                exp_op = ws_expand[(n_dim, k_dim)]

                def emit_unpack(cname: str):
                    k0_item, _ = _emit_cached(
                        compiler,
                        work,
                        old,
                        f"{cname}/k0",
                        dict(W=bind["W"], Output=exp_op),
                        cap,
                        build=partial(unpack_q4.__wrapped__, n_dim, k_dim),
                        key=f"q4-unpack-{n_dim}-{k_dim}",
                        symbolic=False,
                    )
                    kernels[f"{cname}/k0"] = k0_item

                i8_bind = dict(
                    A=bind["A"],
                    Weight=exp_op,
                    WeightScale=bind["S"],
                    TokenScale=bind["AS"],
                )
                if split_n:
                    i8_bind["Out1"] = bind["Out1"]
                    i8_bind["Out2"] = bind["Out2"]
                else:
                    i8_bind["Output"] = bind["Out"]

                if expand_g0_max and expand_g0_max >= expand_from:
                    g0_hi = min(expand_g0_max, cap)
                    cbase_g0 = f"{proj_name}/choice/{expand_from}-{g0_hi}/1"
                    emit_unpack(cbase_g0)
                    emit_v(
                        old,
                        f"{cbase_g0}/k1",
                        i8_bind,
                        cap,
                        partial(
                            int8_projection.__wrapped__,
                            cap,
                            n_dim,
                            k_dim,
                            block_m=128,
                            block_n=128,
                            block_k=128,
                            group_m=0,
                            dynamic_rows=True,
                            cache_scales=False,
                            threads=128,
                            split_n=split_n,
                        ),
                        f"q4-exp-i8-m128-n128-k128-g0-ncs-{cap}-{n_dim}-{k_dim}{sp_tag}",
                    )
                    if cap > g0_hi:
                        cbase_hi = f"{proj_name}/choice/{g0_hi + 1}-{cap}/1"
                        emit_unpack(cbase_hi)
                        if split_n:
                            # Two power-of-2 slices (zero register spill, zero non-pow2 div at M>2048!)
                            n2 = n_dim - split_n
                            emit_v(
                                old,
                                f"{cbase_hi}/k1",
                                dict(
                                    A=bind["A"],
                                    Weight=exp_op,
                                    WeightScale=bind["S"],
                                    TokenScale=bind["AS"],
                                    Output=bind["Out1"],
                                ),
                                cap,
                                partial(
                                    int8_projection.__wrapped__,
                                    cap,
                                    split_n,
                                    k_dim,
                                    block_m=128,
                                    block_n=128,
                                    block_k=128,
                                    group_m=4,
                                    dynamic_rows=True,
                                    cache_scales=True,
                                    threads=128,
                                ),
                                f"q4-exp-i8-m128-n128-k128-g4-{cap}-{split_n}-{k_dim}",
                            )
                            emit_v(
                                old,
                                f"{cbase_hi}/k2",
                                dict(
                                    A=bind["A"],
                                    Weight=dict(
                                        kind="buffer_slice",
                                        name=exp_op["name"],
                                        offset=split_n * k_dim,
                                    ),
                                    WeightScale=dict(
                                        kind="buffer_slice",
                                        name=bind["S"]["name"],
                                        offset=split_n * 2,
                                    ),
                                    TokenScale=bind["AS"],
                                    Output=bind["Out2"],
                                ),
                                cap,
                                partial(
                                    int8_projection.__wrapped__,
                                    cap,
                                    n2,
                                    k_dim,
                                    block_m=128,
                                    block_n=128,
                                    block_k=128,
                                    group_m=4,
                                    dynamic_rows=True,
                                    cache_scales=True,
                                    threads=128,
                                ),
                                f"q4-exp-i8-m128-n128-k128-g4-{cap}-{n2}-{k_dim}",
                            )
                        else:
                            emit_v(
                                old,
                                f"{cbase_hi}/k1",
                                i8_bind,
                                cap,
                                partial(
                                    int8_projection.__wrapped__,
                                    cap,
                                    n_dim,
                                    k_dim,
                                    block_m=128,
                                    block_n=128,
                                    block_k=128,
                                    group_m=4,
                                    dynamic_rows=True,
                                    cache_scales=True,
                                    threads=128,
                                ),
                                f"q4-exp-i8-m128-n128-k128-g4-{cap}-{n_dim}-{k_dim}",
                            )
                else:
                    cbase = f"{proj_name}/choice/{expand_from}-{cap}/1"
                    emit_unpack(cbase)
                    emit_v(
                        old,
                        f"{cbase}/k1",
                        i8_bind,
                        cap,
                        partial(
                            int8_projection.__wrapped__,
                            cap,
                            n_dim,
                            k_dim,
                            block_m=128,
                            block_n=128,
                            block_k=128,
                            group_m=4,
                            dynamic_rows=True,
                            cache_scales=True,
                            threads=128,
                            split_n=split_n,
                        ),
                        f"q4-exp-i8-m128-n128-k128-g4-{cap}-{n_dim}-{k_dim}{sp_tag}",
                    )
        else:
            emit_v(
                old,
                proj_name,
                bind,
                cap,
                partial(
                    q4_decode,
                    cap,
                    n_dim,
                    k_dim,
                    algorithm="tensor_core",
                    block_m=32,
                    block_n=64,
                    block_k=min(bk_tc, 128),
                    stages=1,
                    output_dtype=out_dtype,
                    dynamic_rows=True,
                    split_n=split_n,
                ),
                f"q4-lin-tc-m32-n64-k{min(bk_tc, 128)}-s1-{out_dtype}-{cap}-{n_dim}-{k_dim}{sp_tag}",
            )

        # Decode / verify 1..32
        small_hi = (staged_range[0] - 1) if staged_range is not None else 4
        for m in range(1, small_hi + 1):
            if m == 4 and m4_mode == "tc_n64_k128":
                emit_v(
                    old,
                    f"{proj_name}/rows/4-4",
                    bind,
                    cap,
                    partial(
                        q4_decode,
                        4,
                        n_dim,
                        k_dim,
                        algorithm="tensor_core",
                        block_m=8,
                        block_n=64,
                        block_k=128,
                        stages=1,
                        output_dtype=out_dtype,
                        dynamic_rows=False,
                        split_n=split_n,
                    ),
                    f"q4-lin-tc-m8-n64-k128-s1-{out_dtype}-st-4-{n_dim}-{k_dim}{sp_tag}",
                    symbolic=False,
                )
            elif m == 4 and m4_mode == "tc_n64_k256":
                emit_v(
                    old,
                    f"{proj_name}/rows/4-4",
                    bind,
                    cap,
                    partial(
                        q4_decode,
                        4,
                        n_dim,
                        k_dim,
                        algorithm="tensor_core",
                        block_m=8,
                        block_n=64,
                        block_k=256,
                        stages=1,
                        output_dtype=out_dtype,
                        dynamic_rows=False,
                        split_n=split_n,
                    ),
                    f"q4-lin-tc-m8-n64-k256-s1-{out_dtype}-st-4-{n_dim}-{k_dim}{sp_tag}",
                    symbolic=False,
                )
            elif m == 4 and m4_mode == "dp4a_n16":
                emit_v(
                    old,
                    f"{proj_name}/rows/4-4",
                    bind,
                    cap,
                    partial(
                        q4_decode,
                        4,
                        n_dim,
                        k_dim,
                        algorithm="dp4a",
                        block_m=4,
                        block_n=16,
                        output_dtype=out_dtype,
                        dynamic_rows=False,
                    ),
                    f"q4-lin-dp4a-m4-n16-{out_dtype}-{n_dim}-{k_dim}",
                    symbolic=False,
                )
            else:
                bn = 8 if (m == 2 and dp4a_bn_small == 16 and n_dim <= 4096) else dp4a_bn_small
                emit_v(
                    old,
                    f"{proj_name}/rows/{m}-{m}",
                    bind,
                    cap,
                    partial(
                        q4_dp4a_vec4.__wrapped__,
                        m,
                        n_dim,
                        k_dim,
                        block_m=m,
                        block_n=bn,
                        output_dtype=out_dtype,
                        dynamic_rows=False,
                        split_n=split_n,
                    ),
                    f"q4-lin-vec4-m{m}-n{bn}-{out_dtype}-{n_dim}-{k_dim}{sp_tag}",
                    symbolic=False,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
        if staged_range is not None:
            s_lo, s_bn, s_bk, s_st, s_th = staged_range
            for rng, s_bm in ((f"{s_lo}-16", 16), ("17-32", 32)):
                emit_v(
                    old,
                    f"{proj_name}/rows/{rng}",
                    bind,
                    cap,
                    partial(
                        q4_linear_staged.__wrapped__,
                        cap,
                        n_dim,
                        k_dim,
                        block_m=s_bm,
                        block_n=s_bn,
                        block_k=s_bk,
                        stages=s_st,
                        threads=s_th,
                        output_dtype=out_dtype,
                        dynamic_rows=True,
                        split_n=split_n,
                    ),
                    f"q4-lin-st-m{s_bm}-n{s_bn}-k{s_bk}-s{s_st}-t{s_th}-{out_dtype}-{cap}-{n_dim}-{k_dim}{sp_tag}",
                    symbolic=True,
                )
        else:
            # Verify 5..32 via INT8 Tensor Core
            v_bk = verify_bk or bk_tc
            v32_bn = verify_bn if verify_bn == 64 else 32
            v32_bk = v_bk if verify_bn == 64 else bk_tc
            v32_st = verify_s16 if verify_bn == 64 else 1
            for rng, rows_arg, sym, bm, v_bn, v_k, v_st in (
                ("5-7", cap, True, 8, verify_bn, v_bk, 1),
                ("8-8", 8, False, 8, verify_bn, v_bk, 1),
                ("9-15", cap, True, 16, verify_bn, v_bk, verify_s16),
                ("16-16", 16, False, 16, verify_bn, v_bk, verify_s16),
                ("17-31", cap, True, 32, v32_bn, v32_bk, v32_st),
                ("32-32", 32, False, 32, v32_bn, v32_bk, v32_st),
            ):
                emit_v(
                    old,
                    f"{proj_name}/rows/{rng}",
                    bind,
                    cap,
                    partial(
                        q4_decode,
                        rows_arg,
                        n_dim,
                        k_dim,
                        algorithm="tensor_core",
                        block_m=bm,
                        block_n=v_bn,
                        block_k=v_k,
                        stages=v_st,
                        output_dtype=out_dtype,
                        dynamic_rows=sym,
                        split_n=split_n,
                    ),
                    f"q4-lin-tc-m{bm}-n{v_bn}-k{v_k}-s{v_st}-{out_dtype}-{'dyn' if sym else 'st'}-{rows_arg}-{n_dim}-{k_dim}{sp_tag}",
                    symbolic=sym,
                )

    layer_entries = [
        (f"qwen4_rows/layer{i}", f"model.language_model.layers.{i}", kind, 4096)
        for i, kind in enumerate(layer_types)
    ]
    if "qwen4_rows/mtp/pre/q" in kernels:
        mtp_cap = data["metadata"]["mtp"]["warm_plans"][0]["tokens"]
        layer_entries.append(("qwen4_rows/mtp", "mtp.layers.0", "full_attention", mtp_cap))

    # 1. PRE projections (gdn qkv+z, qsa q, mtp q)
    if include_pre:
        for sec, wp, kind, cap in layer_entries:
            # Upgrade pre/quant -> fused_quant_rot2048_a8 (A8/AS plain + MoeRotA8/MoeRotAS rotated)
            kq = kernels[f"{sec}/pre/quant"]
            pq = compiler.pointers(kq)
            _retire_children(kernels, launches, f"{sec}/pre/quant")
            emit_v(
                kq,
                f"{sec}/pre/quant",
                dict(
                    X=pq["X"],
                    Signs=buf(f"{wp}.pre.q4_signs"),
                    QPlain=pq["Q"],
                    SPlain=pq["S"],
                    QRot=buf("MoeRotA8"),
                    SRot=buf("MoeRotAS"),
                ),
                cap,
                partial(fused_quant_rot2048_a8.__wrapped__, cap, dynamic_rows=True),
                f"q4-fqr2048-{cap}",
            )
            if kind == "linear_attention":
                pz = compiler.pointers(kernels[f"{sec}/pre/z"])
                replace_q4_linear(
                    f"{sec}/pre/qkv",
                    f"{wp}.linear_attn.in_proj_qkvz.weight",
                    qkv_dim + mixer_dim,
                    h,
                    cap,
                    a_buf="MoeRotA8",
                    as_buf="MoeRotAS",
                    dp4a_bn_small=16,
                    bk_tc=256,
                    swiz_bk=128,
                    swiz_stages=2,
                    swiz_group_m=8,
                    staged_range=(4, 64, 128, 2, 128),
                    expand_from=321,
                    expand_g0_max=2048,
                    split_n=qkv_dim,
                    out2_buf=pz["Output"]["name"],
                )
                _retire_children(kernels, launches, f"{sec}/pre/z")
                kernels[f"{sec}/pre/z"] = dict(skip_tpl, name=f"{sec}/pre/z")
                launches.pop(f"{sec}/pre/z", None)
                add_skip(f"{sec}/pre/z", 1, cap)
            else:
                replace_q4_linear(
                    f"{sec}/pre/q",
                    f"{wp}.self_attn.q_proj.weight",
                    2 * full_q,
                    h,
                    cap,
                    a_buf="MoeRotA8",
                    as_buf="MoeRotAS",
                    dp4a_bn_small=16,
                    bk_tc=256,
                    swiz_bk=128,
                    swiz_stages=2,
                    staged_range=(4, 64, 128, 2, 128),
                    expand_from=321,
                    expand_g0_max=1024,
                )

    # 2. OUT projections (gdn out_proj, qsa o_proj, mtp o_proj)
    if include_out:
        for sec, wp, kind, cap in layer_entries:
            koq = kernels[f"{sec}/post/out_quant"]
            poq = compiler.pointers(koq)
            _retire_children(kernels, launches, f"{sec}/post/out_quant")
            k_in = mixer_dim if kind == "linear_attention" else full_q
            emit_v(
                koq,
                f"{sec}/post/out_quant",
                dict(X=poq["X"], Signs=buf(f"{wp}.out.q4_signs"), Q=poq["Q"], S=poq["S"]),
                cap,
                partial(
                    rotate_activation_a8_vec4.__wrapped__,
                    cap,
                    k_in,
                    dynamic_rows=True,
                ),
                f"q4-rot-vec4-k{k_in}-c{cap}",
                pass_configs={"tl.disable_thread_storage_sync": True},
            )
            wbase = (
                f"{wp}.linear_attn.out_proj.weight"
                if kind == "linear_attention"
                else f"{wp}.self_attn.o_proj.weight"
            )
            replace_q4_linear(
                f"{sec}/post/out",
                wbase,
                h,
                k_in,
                cap,
                a_buf=poq["Q"]["name"],
                as_buf=poq["S"]["name"],
                dp4a_bn_small=8,
                bk_tc=256,
                swiz_bk=128,
                swiz_stages=2,
                staged_range=(4, 32, 128, 3, 64),
                expand_from=257,
                expand_g0_max=1024,
            )

    # 3. SHARED EXPERT (fused Q4 SwiGLU gate+up reusing expert gate_up signs + Q4 down)
    if include_shexp:
        for sec, wp, _kind, cap in layer_entries:
            # Drop dead QPlain/SPlain writes in post/mlp_quant: both routed & Q4 shared experts read MoeRotA8!
            kmq = kernels[f"{sec}/post/mlp_quant"]
            pmq = compiler.pointers(kmq)
            _retire_children(kernels, launches, f"{sec}/post/mlp_quant")
            emit_v(
                kmq,
                f"{sec}/post/mlp_quant/rows/1-{cap}",
                dict(
                    X=pmq["X"],
                    Signs=buf(f"{wp}.mlp.experts.gate_up_proj.signs"),
                    Q=buf("MoeRotA8"),
                    S=buf("MoeRotAS"),
                ),
                cap,
                partial(rotate_activation_a8_vec4.__wrapped__, cap, h, dynamic_rows=True),
                f"q4-rot-vec4-k{h}-c{cap}",
                pass_configs={"tl.disable_thread_storage_sync": True},
            )
            ksg = kernels[f"{sec}/post/shared_gate"]
            psg = compiler.pointers(ksg)
            gate_out = dict(kind="buffer", name=psg["Output"]["name"])
            sw_bind = dict(
                A=buf("MoeRotA8"),
                W=buf(f"{wp}.mlp.shared_expert.gate_proj.weight.q4_packed"),
                U=buf(f"{wp}.mlp.shared_expert.up_proj.weight.q4_packed"),
                WS=buf(f"{wp}.mlp.shared_expert.gate_proj.weight.q4_scale"),
                US=buf(f"{wp}.mlp.shared_expert.up_proj.weight.q4_scale"),
                AS=buf("MoeRotAS"),
                Out=gate_out,
            )
            _retire_children(kernels, launches, f"{sec}/post/shared_gate")
            _retire_children(kernels, launches, f"{sec}/post/shared_up")
            # Base (129..cap): swizzled 128x64
            emit_v(
                ksg,
                f"{sec}/post/shared_gate",
                sw_bind,
                cap,
                partial(
                    q4_swiglu_swiz.__wrapped__,
                    cap,
                    f,
                    h,
                    block_m=128,
                    block_n=64,
                    block_k=64,
                    stages=2,
                    group_m=4,
                    dynamic_rows=True,
                ),
                f"q4-shexp-swiz-m128-n64-{cap}-{f}-{h}",
            )
            emit_v(
                ksg,
                f"{sec}/post/shared_gate/rows/33-128",
                sw_bind,
                cap,
                partial(
                    q4_swiglu_swiz.__wrapped__,
                    cap,
                    f,
                    h,
                    block_m=64,
                    block_n=64,
                    block_k=64,
                    stages=2,
                    group_m=4,
                    dynamic_rows=True,
                ),
                f"q4-shexp-swiz-m64-n64-{cap}-{f}-{h}",
            )
            for m in (1, 2, 3):
                emit_v(
                    ksg,
                    f"{sec}/post/shared_gate/rows/{m}-{m}",
                    sw_bind,
                    cap,
                    partial(
                        q4_swiglu_gemv.__wrapped__,
                        m,
                        f,
                        h,
                        BN=8,
                        block_m=m,
                        output_dtype="float16",
                        dynamic_rows=False,
                    ),
                    f"q4-shexp-dp4a-m{m}-n8-{f}-{h}",
                    symbolic=False,
                )
            for rng, s_bm in (("4-16", 16), ("17-32", 32)):
                emit_v(
                    ksg,
                    f"{sec}/post/shared_gate/rows/{rng}",
                    sw_bind,
                    cap,
                    partial(
                        q4_swiglu_staged.__wrapped__,
                        cap,
                        f,
                        h,
                        block_m=s_bm,
                        block_n=16,
                        block_k=128,
                        stages=2,
                        threads=64,
                        dynamic_rows=True,
                    ),
                    f"q4-shexp-st-m{s_bm}-n16-k128-s2-t64-{cap}-{f}-{h}",
                    symbolic=True,
                )
            kernels[f"{sec}/post/shared_up"] = dict(skip_tpl, name=f"{sec}/post/shared_up")
            launches.pop(f"{sec}/post/shared_up", None)
            add_skip(f"{sec}/post/shared_up", 1, cap)

            # shared_swiglu_quant -> rotate_activation_a8_vec4(cap, 512)
            kssq = kernels[f"{sec}/post/shared_swiglu_quant"]
            pssq = compiler.pointers(kssq)
            _retire_children(kernels, launches, f"{sec}/post/shared_swiglu_quant")
            emit_v(
                kssq,
                f"{sec}/post/shared_swiglu_quant",
                dict(
                    X=pssq["X"],
                    Signs=buf(f"{wp}.shared_down.q4_signs"),
                    Q=pssq["Q"],
                    S=pssq["S"],
                ),
                cap,
                partial(rotate_activation_a8_vec4.__wrapped__, cap, f, dynamic_rows=True),
                f"q4-rot-vec4-k{f}-c{cap}",
                pass_configs={"tl.disable_thread_storage_sync": True},
            )

            # shared_down (2048 x 512)
            replace_q4_linear(
                f"{sec}/post/shared_down",
                f"{wp}.mlp.shared_expert.down_proj.weight",
                h,
                f,
                cap,
                a_buf=pssq["Q"]["name"],
                as_buf=pssq["S"]["name"],
                dp4a_bn_small=8,
                bk_tc=128,
                swiz_bk=128,
                swiz_stages=2,
                staged_range=(4, 32, 128, 3, 64),
                expand_from=257,
                expand_g0_max=2048,
            )

    # 4. LM HEAD (optional, strictly quality-gated on score-model!)
    if include_lm_head:
        khq = kernels["qwen4_rows/head/quant"]
        phq = compiler.pointers(khq)
        _retire_children(kernels, launches, "qwen4_rows/head/quant")
        emit_v(
            khq,
            "qwen4_rows/head/quant",
            dict(X=phq["X"], Signs=buf("lm_head.weight.q4_signs"), Q=phq["Q"], S=phq["S"]),
            128,
            partial(
                rotate_activation_a8.__wrapped__, 128, h, False, dynamic_rows=True, registers=True
            ),
            f"q4-rot-reg-k{h}-c128",
        )
        replace_q4_linear(
            "qwen4_rows/head/project",
            "lm_head.weight",
            vocab,
            h,
            128,
            a_buf=phq["Q"]["name"],
            as_buf=phq["S"]["name"],
            out_dtype="float32",
            dp4a_bn_small=16,
            bk_tc=256,
            staged_range=(5, 32, 128, 3, 64),
        )

        khlq = kernels["qwen4_rows/head_last/quant"]
        phlq = compiler.pointers(khlq)
        item, _ = _emit_cached(
            compiler,
            work,
            khlq,
            "qwen4_rows/head_last/quant",
            dict(X=phlq["X"], Signs=buf("lm_head.weight.q4_signs"), Q=phlq["Q"], S=phlq["S"]),
            1,
            build=partial(
                rotate_activation_a8.__wrapped__, 1, h, False, dynamic_rows=False, registers=True
            ),
            key=f"q4-rot-reg-k{h}-static1",
            symbolic=False,
        )
        kernels["qwen4_rows/head_last/quant"] = item
        launches.pop("qwen4_rows/head_last/quant", None)

        khlp = kernels["qwen4_rows/head_last/project"]
        phlp = compiler.pointers(khlp)
        item, _ = _emit_cached(
            compiler,
            work,
            khlp,
            "qwen4_rows/head_last/project",
            dict(
                A=phlp["A"],
                AS=phlp["TokenScale"],
                W=buf("lm_head.weight.q4_packed"),
                S=buf("lm_head.weight.q4_scale"),
                Out=phlp["Output"],
            ),
            1,
            build=partial(
                q4_dp4a_vec4.__wrapped__,
                1,
                vocab,
                h,
                block_m=1,
                block_n=16,
                output_dtype="float32",
                dynamic_rows=False,
            ),
            key=f"q4-lin-vec4-m1-n16-float32-{vocab}-{h}",
            symbolic=False,
            pass_configs={"tl.disable_thread_storage_sync": True},
        )
        kernels["qwen4_rows/head_last/project"] = item
        launches.pop("qwen4_rows/head_last/project", None)
