"""Convert Qwen4-35B-A3B BF16 HC down/up weights (main + MTP) to single-resident W8 (INT8 + FP16 scale)."""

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


def _retire_rows_only(kernels, launches, base: str):
    for kind in ("/rows/", "/choice/"):
        prefix = base + kind
        for kname in list(kernels.keys()):
            if kname.startswith(prefix):
                kernels.pop(kname, None)
                launches.pop(kname, None)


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


def _quantize_hc_shards(
    weights_dir: Path,
    data: dict,
    package: dict,
    compiler,
    text: dict,
    *,
    skip_layers: tuple[int, ...] = (),
):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    index_path = weights_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    wmap = index["weight_map"]

    h = text["hidden_size"]
    rank = text["hc_lowrank"]
    layers = len(text["layer_types"])

    # (weight_base, kind) where kind in ("down", "up")
    specs: list[tuple[str, str]] = []
    for layer in range(layers):
        if layer in skip_layers:
            continue
        p = f"model.language_model.layers.{layer}"
        for hc_attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            specs.append((f"{p}.{hc_attr}.input_mix_weight_down.weight", "down"))
            specs.append((f"{p}.{hc_attr}.input_mix_weight_up.weight", "up"))

    # Also convert MTP HC weights if present (halves MTP HC DRAM from 25.2 MB -> 12.6 MB).
    for mtp_hc in (
        "mtp.layers.0.attn_hyper_connection",
        "mtp.layers.0.mlp_hyper_connection",
        "mtp.hyper_connection_mixer",
    ):
        down_name = f"{mtp_hc}.input_mix_weight_down.weight"
        up_name = f"{mtp_hc}.input_mix_weight_up.weight"
        if down_name in compiler.buffers and up_name in compiler.buffers:
            specs.append((down_name, "down"))
            specs.append((up_name, "up"))

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for base, kind in specs:
        if base not in compiler.buffers:
            raise ValueError(f"Missing BF16 HC buffer: {base}")
        tkey = compiler.buffers[base]["data"]["tensor"]
        shard = wmap[tkey]
        by_shard.setdefault(shard, []).append((base, kind))

    retired_buffers: set[str] = set()
    new_buffer_entries: list[dict] = []
    new_contract_entries: list[dict] = []

    for shard, entries in sorted(by_shard.items()):
        shard_path = weights_dir / shard
        tensors = {}
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            meta = dict(sf.metadata() or {})
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)

        for base, kind in entries:
            tkey = compiler.buffers[base]["data"]["tensor"]
            raw_bf16 = tensors.pop(tkey)
            raw_f32 = raw_bf16.float()
            if kind == "down":
                if list(raw_f32.shape) != [rank, 4 * h]:
                    raise ValueError(f"Unexpected HC down shape for {base}: {raw_f32.shape}")
                # [rank, 4, H] -> [4, rank, H] -> per-(branch, col) scale [4, rank], weight [4*rank, H]
                w_b = raw_f32.view(rank, 4, h).permute(1, 0, 2).contiguous()
                mx = w_b.abs().amax(dim=-1)
                sc = torch.where(
                    mx > 0, (mx / 127.0).clamp(min=5.960464477539063e-8), torch.ones_like(mx)
                ).half()
                q = (
                    torch.round(w_b / sc.float().unsqueeze(-1))
                    .clamp(-127.0, 127.0)
                    .to(torch.int8)
                    .view(4 * rank, h)
                    .contiguous()
                )
                q_np = np.ascontiguousarray(q.numpy())
                s_np = np.ascontiguousarray(sc.numpy())
            else:
                if list(raw_f32.shape) != [4 * h, rank]:
                    raise ValueError(f"Unexpected HC up shape for {base}: {raw_f32.shape}")
                # [4*H, rank] -> per-row scale [4*H], weight [4*H, rank]
                mx = raw_f32.abs().amax(dim=-1)
                sc = torch.where(
                    mx > 0, (mx / 127.0).clamp(min=5.960464477539063e-8), torch.ones_like(mx)
                ).half()
                q = (
                    torch.round(raw_f32 / sc.float().unsqueeze(-1))
                    .clamp(-127.0, 127.0)
                    .to(torch.int8)
                    .contiguous()
                )
                q_np = np.ascontiguousarray(q.numpy())
                s_np = np.ascontiguousarray(sc.numpy())

            del wmap[tkey]
            meta.pop(f"orin.layout.{tkey}", None)
            retired_buffers.add(base)

            for bname, dtype_str, arr in (
                (f"{base}.int8", "i8", q_np),
                (f"{base}.scale", "f16", s_np),
            ):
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
        f"  W8 HC quantized {len(specs)} matrices (skip_layers={skip_layers}) -> "
        f"weight_bytes={total_weight_bytes / 1e6:.2f} MB",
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
    skip_layers: tuple[int, ...] = (),
):
    from kernels.cuda.model import hc_prefill, hc_w8 as kmod

    CAPACITY = 4096
    h = text["hidden_size"]
    rank = text["hc_lowrank"]
    top = text["num_experts_per_tok"]
    layers = len(text["layer_types"])

    _quantize_hc_shards(
        weights_dir,
        data,
        package,
        compiler,
        text,
        skip_layers=skip_layers,
    )

    def ensure_ws(name: str, dtype: str, shape: list[int]) -> dict:
        desc = dict(
            name=name,
            dtype=dtype,
            shape=shape,
            alignment=256,
            layout="native_contiguous",
            access="read_write",
        )
        if name not in compiler.buffers:
            data["metadata"]["buffers"].append(dict(desc, data=None))
            data["buffer_scopes"][name] = "workspace"
            package["buffer_contracts"].append(desc)
            compiler.buffers[name] = desc
        return dict(kind="buffer", name=name)

    norm_a8_buf = ensure_ws("HcNormA8", "i8", [CAPACITY, 4, h])
    norm_as_buf = ensure_ws("HcNormAS", "f16", [CAPACITY, 4])
    down_a8_buf = ensure_ws("HcDownA8", "i8", [CAPACITY, rank])
    down_as_buf = ensure_ws("HcDownAS", "f16", [CAPACITY])
    inv_rms_buf = dict(kind="buffer", name="HcInvRms")
    inj_p_buf = dict(kind="buffer", name="HcInjPartials")
    inj_p2_buf = ensure_ws("HcInjPartials2", "f32", [CAPACITY, 4, 4])
    partials_buf = dict(kind="buffer", name="HcDownPartials")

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
            launches.pop(name, None)

    no_sync = {
        "tl.disable_thread_storage_sync": True,
        "tl.disable_shared_memory_reuse": True,
    }
    skip_tpl = next(k for name, k in kernels.items() if "/skip/" in name)

    # 16-CTA (4*M) deferred-partials decode/verify norm kernels + deferred-partials prefill kernels
    b_norm_dec = partial(
        kmod.hc_norm_inject_w8_decode.__wrapped__, 32, h, streams=4, dynamic_rows=True
    )
    b_norm_dec_full = partial(
        kmod.hc_norm_w8_decode.__wrapped__, CAPACITY, h, streams=4, dynamic_rows=True
    )
    b_comb_dec = partial(
        kmod.hc_combine_norm_inject_w8_decode.__wrapped__, 32, h, streams=4, dynamic_rows=True
    )
    b_comb_dec_full = partial(
        kmod.hc_combine_norm_w8_decode.__wrapped__, CAPACITY, h, streams=4, dynamic_rows=True
    )
    b_moe_dec = partial(
        kmod.moe_combine_hc_norm_inject_w8_decode.__wrapped__,
        32,
        h,
        top_k=top,
        streams=4,
        dynamic_rows=True,
    )

    b_norm_pre = partial(
        kmod.hc_norm_inject_w8_prefill.__wrapped__, CAPACITY, h, streams=4, dynamic_rows=True
    )
    b_comb_pre = partial(
        kmod.hc_combine_norm_inject_w8_prefill.__wrapped__,
        CAPACITY,
        h,
        streams=4,
        dynamic_rows=True,
    )
    b_moe_pre = partial(
        kmod.moe_combine_hc_norm_inject_w8_prefill.__wrapped__,
        CAPACITY,
        h,
        top_k=top,
        streams=4,
        dynamic_rows=True,
    )
    b_inj_red = partial(
        hc_prefill.hc_inject_reduce_prefill.__wrapped__, CAPACITY, streams=4, dynamic_rows=True
    )

    b_down_tc_dec = partial(
        kmod.hc_down_w8_tc_decode.__wrapped__,
        32,
        rank,
        h,
        splits_per_branch=1,
        block_m=16,
        block_n=32,
        block_k=128,
        stages=3,
        threads=64,
        dynamic_rows=True,
    )
    b_down_red_q = partial(
        kmod.hc_down_reduce_quant_w8.__wrapped__,
        32,
        total_splits=4,
        rank=rank,
        dynamic_rows=True,
    )
    b_up_tc_dec = partial(
        kmod.hc_up_w8_tc_decode.__wrapped__,
        32,
        h,
        rank,
        block_m=16,
        block_n=32,
        block_k=64,
        stages=3,
        threads=128,
        dynamic_rows=True,
    )
    b_up_tc_dec32 = partial(
        kmod.hc_up_w8_tc_decode.__wrapped__,
        32,
        h,
        rank,
        block_m=32,
        block_n=32,
        block_k=64,
        stages=2,
        threads=128,
        dynamic_rows=True,
    )

    b_down_p32 = partial(
        kmod.hc_down_w8_prefill.__wrapped__,
        CAPACITY,
        rank,
        h,
        block_m=32,
        block_k=128,
        stages=2,
        threads=256,
        dynamic_rows=True,
        padded_inputs=True,
    )
    b_down_p64 = partial(
        kmod.hc_down_w8_prefill.__wrapped__,
        CAPACITY,
        rank,
        h,
        block_m=64,
        block_k=128,
        stages=2,
        threads=256,
        dynamic_rows=True,
        padded_inputs=True,
    )
    b_up_p64 = partial(
        kmod.hc_up_w8_prefill.__wrapped__,
        CAPACITY,
        h,
        rank,
        block_m=64,
        block_n=32,
        block_k=64,
        stages=3,
        threads=128,
        dynamic_rows=True,
        padded_inputs=True,
    )

    def wire_hc_section(
        sec: str, lp: str, side: str, hc_attr: str, norm_op: str, cap: int, keep_inject: bool
    ):
        k_norm = kernels[f"{sec}/{norm_op}"]
        k_inj = kernels[f"{sec}/hc_inject"]
        k_down = kernels[f"{sec}/hc_down"]
        k_up = kernels[f"{sec}/hc_up"]

        p_norm = compiler.pointers(k_norm)
        p_inj = compiler.pointers(k_inj)
        p_up = compiler.pointers(k_up)

        down_base = f"{lp}.{hc_attr}.input_mix_weight_down.weight"
        up_base = f"{lp}.{hc_attr}.input_mix_weight_up.weight"

        # 1. Norm / combine_norm emitting NormedA8 + NormedAS + deferred NextInjPartials
        _retire_rows_only(kernels, launches, f"{sec}/{norm_op}")
        if side == "pre":
            dec_full_bind = dict(
                Residual=p_norm["Residual"],
                Weight=p_norm["Weight"],
                Normed=p_norm["Normed"],
                NormedA8=norm_a8_buf,
                NormedAS=norm_as_buf,
            )
            dec_inj_bind = dict(
                Residual=p_norm["Residual"],
                Weight=p_norm["Weight"],
                InjWeight=p_inj["Weight"],
                Normed=p_norm["Normed"],
                NormedA8=norm_a8_buf,
                NormedAS=norm_as_buf,
                NextInjPartials=inj_p_buf,
            )
            emit_v(
                k_norm,
                f"{sec}/{norm_op}",
                dec_full_bind,
                cap,
                b_norm_dec_full,
                f"q4-hc-w8-norm-dec-full-{h}",
                pass_configs=no_sync,
            )
            if f"{sec}/{norm_op}/skip/1-32" not in kernels:
                emit_v(
                    k_norm,
                    f"{sec}/{norm_op}/rows/1-32",
                    dec_inj_bind,
                    32,
                    b_norm_dec,
                    f"q4-hc-w8-norm-inj-def16-dec32-{h}",
                    pass_configs=no_sync,
                )
            if f"{sec}/{norm_op}/skip/33-{cap}" not in kernels:
                pre_bind = dict(
                    Residual=p_norm["Residual"],
                    Weight=p_norm["Weight"],
                    InjWeight=p_inj["Weight"],
                    NormedA8=norm_a8_buf,
                    NormedAS=norm_as_buf,
                    InvRms=inv_rms_buf,
                    InjPartials=inj_p_buf,
                )
                emit_v(
                    k_norm,
                    f"{sec}/{norm_op}/rows/33-{cap}",
                    pre_bind,
                    cap,
                    b_norm_pre,
                    f"q4-hc-w8-norm-inj-pre-{h}",
                    pass_configs=no_sync,
                )
        else:
            dec_full_bind = dict(
                Block=p_norm["Block"],
                Residual=p_norm["Residual"],
                Inject=p_norm["Inject"],
                Weight=p_norm["Weight"],
                Output=p_norm["Output"],
                Normed=p_norm["Normed"],
                NormedA8=norm_a8_buf,
                NormedAS=norm_as_buf,
            )
            dec_inj_bind = dict(
                Block=p_norm["Block"],
                Residual=p_norm["Residual"],
                InjPartials=inj_p_buf,
                Weight=p_norm["Weight"],
                InjWeight=p_inj["Weight"],
                Output=p_norm["Output"],
                Normed=p_norm["Normed"],
                NormedA8=norm_a8_buf,
                NormedAS=norm_as_buf,
                NextInjPartials=inj_p2_buf,
            )
            emit_v(
                k_norm,
                f"{sec}/{norm_op}",
                dec_full_bind,
                cap,
                b_comb_dec_full,
                f"q4-hc-w8-comb-norm-dec-full-{h}",
                pass_configs=no_sync,
            )
            emit_v(
                k_norm,
                f"{sec}/{norm_op}/rows/1-32",
                dec_inj_bind,
                32,
                b_comb_dec,
                f"q4-hc-w8-comb-norm-inj-def16-dec32-{h}",
                pass_configs=no_sync,
            )
            pre_bind = dict(
                Block=p_norm["Block"],
                Residual=p_norm["Residual"],
                InjPartials=inj_p_buf,
                Weight=p_norm["Weight"],
                InjWeight=p_inj["Weight"],
                Output=p_norm["Output"],
                NormedA8=norm_a8_buf,
                NormedAS=norm_as_buf,
                InvRms=inv_rms_buf,
                NextInjPartials=inj_p2_buf,
            )
            emit_v(
                k_norm,
                f"{sec}/{norm_op}/rows/33-{cap}",
                pre_bind,
                cap,
                b_comb_pre,
                f"q4-hc-w8-comb-norm-inj-def-pre-{h}",
                pass_configs=no_sync,
            )

        # Skip standalone hc_inject across 1..cap unless this post site feeds an unfused combine (layer 0, 39, mtp)!
        _retire_children(kernels, launches, f"{sec}/hc_inject")
        if keep_inject:
            emit_v(
                k_inj,
                f"{sec}/hc_inject",
                dict(Partials=inj_p2_buf, C=p_inj["Output"]),
                cap,
                b_inj_red,
                f"q4-hc-inj-reduce-def-{CAPACITY}",
            )
        else:
            inj_skip = f"{sec}/hc_inject/skip/1-{cap}"
            kernels[inj_skip] = dict(skip_tpl, name=inj_skip)
            launches.pop(inj_skip, None)

        # 2. W8 HC down (INT8 TC split-K + reduce-quant 1-32, INT8 TC prefill 33-cap)
        _retire_children(kernels, launches, f"{sec}/hc_down")
        down_tc_bind = dict(
            A=norm_a8_buf,
            AS=norm_as_buf,
            W=buf(f"{down_base}.int8"),
            WS=buf(f"{down_base}.scale"),
            Partials=partials_buf,
        )
        down_red_bind = dict(
            Partials=partials_buf,
            OutQ=down_a8_buf,
            OutS=down_as_buf,
        )
        down_pre_bind = dict(
            A=norm_a8_buf,
            AS=norm_as_buf,
            W=buf(f"{down_base}.int8"),
            WS=buf(f"{down_base}.scale"),
            OutQ=down_a8_buf,
            OutS=down_as_buf,
        )
        emit_v(
            k_down,
            f"{sec}/hc_down",
            down_pre_bind,
            cap,
            b_down_p64,
            f"q4-hc-w8-down-pre-m64-{rank}-{h}",
        )
        emit_v(
            k_down,
            f"{sec}/hc_down/choice/1-32/1/k0",
            down_tc_bind,
            32,
            b_down_tc_dec,
            f"q4-hc-w8-down-tc-sp4-m16-n32-k128-s3-{rank}-{h}",
        )
        emit_v(
            k_down,
            f"{sec}/hc_down/choice/1-32/1/k1",
            down_red_bind,
            32,
            b_down_red_q,
            f"q4-hc-w8-down-redq-sp4-{rank}",
            pass_configs=no_sync,
        )
        if cap > 32:
            mid_hi = min(448, cap)
            emit_v(
                k_down,
                f"{sec}/hc_down/rows/33-{mid_hi}",
                down_pre_bind,
                cap,
                b_down_p32,
                f"q4-hc-w8-down-pre-m32-{rank}-{h}",
            )
            if cap > 448:
                emit_v(
                    k_down,
                    f"{sec}/hc_down/rows/449-{cap}",
                    down_pre_bind,
                    cap,
                    b_down_p64,
                    f"q4-hc-w8-down-pre-m64-{rank}-{h}",
                )

        # 3. W8 HC up (INT8 TC decode 1-32 + INT8 TC prefill 33-cap)
        _retire_children(kernels, launches, f"{sec}/hc_up")
        up_dec_bind = dict(
            DownQ=down_a8_buf,
            DownS=down_as_buf,
            W=buf(f"{up_base}.int8"),
            WS=buf(f"{up_base}.scale"),
            Normed=p_up["Normed"],
            Out=p_up["Out"],
        )
        up_pre_bind = dict(
            DownQ=down_a8_buf,
            DownS=down_as_buf,
            W=buf(f"{up_base}.int8"),
            WS=buf(f"{up_base}.scale"),
            Residual=p_norm["Residual"],
            Weight=p_norm["Weight"],
            InvRms=inv_rms_buf,
            Out=p_up["Out"],
        )
        emit_v(
            k_up,
            f"{sec}/hc_up",
            up_pre_bind,
            cap,
            b_up_p64,
            f"q4-hc-w8-up-pre-m64-n32-k64-s3-{h}-{rank}",
        )
        emit_v(
            k_up,
            f"{sec}/hc_up/rows/1-16",
            up_dec_bind,
            32,
            b_up_tc_dec,
            f"q4-hc-w8-up-tc-m16-n32-k64-s3-{h}-{rank}",
        )
        emit_v(
            k_up,
            f"{sec}/hc_up/rows/17-32",
            up_dec_bind,
            32,
            b_up_tc_dec32,
            f"q4-hc-w8-up-tc-m32-n32-k64-s2-{h}-{rank}",
        )
        if cap > 32:
            emit_v(
                k_up,
                f"{sec}/hc_up/rows/33-{cap}",
                up_pre_bind,
                cap,
                b_up_p64,
                f"q4-hc-w8-up-pre-m64-n32-k64-s3-{h}-{rank}",
            )

    for layer in range(layers):
        if layer in skip_layers:
            continue
        lp = f"model.language_model.layers.{layer}"
        wire_hc_section(
            f"qwen4_rows/layer{layer}/pre",
            lp,
            "pre",
            "attn_hyper_connection",
            "hc_norm",
            CAPACITY,
            keep_inject=False,
        )
        keep_post_inj = layer == 0 or layer == layers - 1 or (layer + 1) in skip_layers
        wire_hc_section(
            f"qwen4_rows/layer{layer}/post",
            lp,
            "post",
            "mlp_hyper_connection",
            "hc_combine_norm",
            CAPACITY,
            keep_inject=keep_post_inj,
        )

    # 4. Update fused layer{1..38}/post/combine -> next-layer W8 pre/hc_norm (deferred InjPartials2 -> InjPartials)!
    for layer in range(1, layers - 1):
        next_layer = layer + 1
        if next_layer in skip_layers:
            continue
        sec = f"qwen4_rows/layer{layer}/post"
        kc = kernels[f"{sec}/combine"]
        khc = kernels[f"{sec}/hc_combine"]
        pc = compiler.pointers(kc)
        phc = compiler.pointers(khc)
        next_norm = kernels[f"qwen4_rows/layer{next_layer}/pre/hc_norm"]
        next_inj = kernels[f"qwen4_rows/layer{next_layer}/pre/hc_inject"]
        pn = compiler.pointers(next_norm)
        pi = compiler.pointers(next_inj)
        _retire_rows_only(kernels, launches, f"{sec}/combine")
        emit_v(
            kc,
            f"{sec}/combine/rows/1-32",
            dict(
                Expert=pc["Expert"],
                SlotMap=pc["SlotMap"],
                Prob=pc["Prob"],
                Shared=pc["Shared"],
                SharedGate=pc["SharedGate"],
                Residual=phc["Hidden"],
                InjPartials=inj_p2_buf,
                Weight=pn["Weight"],
                InjWeight=pi["Weight"],
                Output=phc["Hidden"],
                Normed=pn["Normed"],
                NormedA8=norm_a8_buf,
                NormedAS=norm_as_buf,
                NextInjPartials=inj_p_buf,
            ),
            32,
            b_moe_dec,
            f"q4-moe-w8-hc-norm-inj-def16-dec32-{h}-{top}",
            pass_configs=no_sync,
        )
        emit_v(
            kc,
            f"{sec}/combine/rows/33-{CAPACITY}",
            dict(
                Expert=pc["Expert"],
                SlotMap=pc["SlotMap"],
                Prob=pc["Prob"],
                Shared=pc["Shared"],
                SharedGate=pc["SharedGate"],
                Residual=phc["Hidden"],
                InjPartials=inj_p2_buf,
                Weight=pn["Weight"],
                InjWeight=pi["Weight"],
                Output=phc["Hidden"],
                NormedA8=norm_a8_buf,
                NormedAS=norm_as_buf,
                InvRms=inv_rms_buf,
                NextInjPartials=inj_p_buf,
            ),
            CAPACITY,
            b_moe_pre,
            f"q4-moe-w8-hc-norm-inj-def-pre-{h}-{top}",
            pass_configs=no_sync,
        )

    # 5. Wire MTP HC (mtp/pre, mtp/post, mtp/mixer) to W8 HC if quantized!
    if "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight.int8" in compiler.buffers:
        mtp_cap = data["metadata"]["mtp"]["warm_plans"][0]["tokens"]
        wire_hc_section(
            "qwen4_rows/mtp/pre",
            "mtp.layers.0",
            "pre",
            "attn_hyper_connection",
            "hc_norm",
            mtp_cap,
            keep_inject=False,
        )
        wire_hc_section(
            "qwen4_rows/mtp/post",
            "mtp.layers.0",
            "post",
            "mlp_hyper_connection",
            "hc_combine_norm",
            mtp_cap,
            keep_inject=True,
        )

    if "mtp.hyper_connection_mixer.input_mix_weight_down.weight.int8" in compiler.buffers:
        mn = kernels["qwen4_rows/mtp/mixer_norm"]
        md = kernels["qwen4_rows/mtp/mixer_down"]
        mu = kernels["qwen4_rows/mtp/mixer_up"]
        p_mn = compiler.pointers(mn)
        p_mu = compiler.pointers(mu)
        down_base = "mtp.hyper_connection_mixer.input_mix_weight_down.weight"
        up_base = "mtp.hyper_connection_mixer.input_mix_weight_up.weight"

        mn_bind = dict(
            Residual=p_mn["Residual"],
            Weight=p_mn["Weight"],
            Normed=p_mn["Normed"],
            NormedA8=norm_a8_buf,
            NormedAS=norm_as_buf,
        )
        _retire_children(kernels, launches, "qwen4_rows/mtp/mixer_norm")
        emit_v(
            mn,
            "qwen4_rows/mtp/mixer_norm",
            mn_bind,
            1,
            partial(kmod.hc_norm_w8_decode.__wrapped__, 1, h, streams=4, dynamic_rows=False),
            f"q4-hc-w8-norm-static1-{h}",
            symbolic=False,
            pass_configs=no_sync,
        )
        emit_v(
            mn,
            "qwen4_rows/mtp/mixer_norm/rows/2-32",
            mn_bind,
            32,
            partial(kmod.hc_norm_w8_decode.__wrapped__, 32, h, streams=4, dynamic_rows=True),
            f"q4-hc-w8-norm-dec32-{h}",
            pass_configs=no_sync,
        )

        md_static_bind = dict(
            A=norm_a8_buf,
            AS=norm_as_buf,
            W=buf(f"{down_base}.int8"),
            WS=buf(f"{down_base}.scale"),
            OutQ=down_a8_buf,
            OutS=down_as_buf,
        )
        md_tc_bind = dict(
            A=norm_a8_buf,
            AS=norm_as_buf,
            W=buf(f"{down_base}.int8"),
            WS=buf(f"{down_base}.scale"),
            Partials=partials_buf,
        )
        md_red_bind = dict(
            Partials=partials_buf,
            OutQ=down_a8_buf,
            OutS=down_as_buf,
        )
        _retire_children(kernels, launches, "qwen4_rows/mtp/mixer_down")
        emit_v(
            md,
            "qwen4_rows/mtp/mixer_down",
            md_static_bind,
            1,
            partial(
                kmod.hc_down_w8_prefill.__wrapped__,
                1,
                rank,
                h,
                block_m=32,
                block_k=128,
                stages=2,
                threads=256,
                dynamic_rows=False,
                padded_inputs=False,
            ),
            f"q4-hc-w8-down-static1-{rank}-{h}",
            symbolic=False,
        )
        emit_v(
            md,
            "qwen4_rows/mtp/mixer_down/choice/1-32/1/k0",
            md_tc_bind,
            32,
            b_down_tc_dec,
            f"q4-hc-w8-down-tc-sp4-m16-n32-k128-s3-{rank}-{h}",
        )
        emit_v(
            md,
            "qwen4_rows/mtp/mixer_down/choice/1-32/1/k1",
            md_red_bind,
            32,
            b_down_red_q,
            f"q4-hc-w8-down-redq-sp4-{rank}",
            pass_configs=no_sync,
        )

        mu_bind = dict(
            DownQ=down_a8_buf,
            DownS=down_as_buf,
            W=buf(f"{up_base}.int8"),
            WS=buf(f"{up_base}.scale"),
            Normed=p_mu["Normed"],
            Out=p_mu["Out"],
        )
        _retire_children(kernels, launches, "qwen4_rows/mtp/mixer_up")
        emit_v(
            mu,
            "qwen4_rows/mtp/mixer_up",
            mu_bind,
            1,
            partial(
                kmod.hc_up_w8_tc_decode.__wrapped__,
                1,
                h,
                rank,
                block_m=16,
                block_n=32,
                block_k=256,
                stages=1,
                threads=128,
                dynamic_rows=False,
            ),
            f"q4-hc-w8-up-tc-static1-{h}-{rank}",
            symbolic=False,
        )
        emit_v(
            mu,
            "qwen4_rows/mtp/mixer_up/rows/1-32",
            mu_bind,
            32,
            b_up_tc_dec,
            f"q4-hc-w8-up-tc-m16-n32-k64-s3-{h}-{rank}",
        )
