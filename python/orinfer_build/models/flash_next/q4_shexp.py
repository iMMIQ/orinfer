"""Convert Flash Next shared expert projections (gate, up, down; 48L) from W8 to single-resident row-Q4."""

from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re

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

_ROLES = (
    ("ffn_gate_shexp", 640, 2560, True),
    ("ffn_up_shexp", 640, 2560, False),
    ("ffn_down_shexp", 2560, 640, True),
)


def _tensor_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _quantize_shards(weights_dir: Path, data: dict, package: dict, compiler):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from orinfer_build.quantization.row_q4_gpu import fit

    index_path = weights_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    wmap = index["weight_map"]

    # Deterministic per-layer signs; gate and up share the same 2560-element sign vector.
    signs_in = {}
    signs_down = {}
    for layer in range(48):
        signs_in[layer] = np.random.default_rng(20261002 + 2000 + layer).choice(
            np.array([-1, 1], np.int8), 2560
        )
        signs_down[layer] = np.random.default_rng(20261002 + 3000 + layer).choice(
            np.array([-1, 1], np.int8), 640
        )

    by_shard: dict[str, list[tuple[int, str, int, int, bool]]] = {}
    for layer in range(48):
        for role, outputs, inputs, emit_signs in _ROLES:
            w_name = f"W_blk.{layer}.{role}.weight_weight"
            s_name = f"W_blk.{layer}.{role}.weight_scale"
            if w_name not in compiler.buffers or s_name not in compiler.buffers:
                raise ValueError(f"Missing W8 source buffer for layer {layer} {role}")
            shard = wmap[compiler.buffers[w_name]["data"]["tensor"]]
            if wmap[compiler.buffers[s_name]["data"]["tensor"]] != shard:
                raise ValueError(f"Mismatched shard for {w_name} and {s_name}")
            by_shard.setdefault(shard, []).append((layer, role, outputs, inputs, emit_signs))

    retired_buffers = set()
    new_buffer_entries = []
    new_contract_entries = []

    for shard, entries in sorted(by_shard.items()):
        shard_path = weights_dir / shard
        tensors = {}
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        for layer, role, outputs, inputs, emit_signs in entries:
            w_name = f"W_blk.{layer}.{role}.weight_weight"
            s_name = f"W_blk.{layer}.{role}.weight_scale"
            w_tensor_key = compiler.buffers[w_name]["data"]["tensor"]
            s_tensor_key = compiler.buffers[s_name]["data"]["tensor"]
            w_i8 = tensors.pop(w_tensor_key)
            w_sc = tensors.pop(s_tensor_key)
            if list(w_i8.shape) != [outputs, inputs] or w_i8.dtype != torch.int8:
                raise ValueError(
                    f"Unexpected W8 shape/dtype for {w_name}: {w_i8.shape} {w_i8.dtype}"
                )
            if list(w_sc.shape) != [outputs] or w_sc.dtype != torch.float16:
                raise ValueError(f"Unexpected W8 scale for {s_name}: {w_sc.shape} {w_sc.dtype}")

            raw = w_i8.numpy().astype(np.float32) * w_sc.numpy().astype(np.float32)[:, None]
            signs = signs_in[layer] if inputs == 2560 else signs_down[layer]
            fitted = fit(raw, signs)
            packed_u16 = np.ascontiguousarray(fitted.packed).view(np.uint16)
            scales_f16 = np.ascontiguousarray(fitted.scales)
            signs_i8 = np.ascontiguousarray(fitted.signs)

            del wmap[w_tensor_key]
            del wmap[s_tensor_key]
            meta.pop(f"orin.layout.{w_tensor_key}", None)
            meta.pop(f"orin.layout.{s_tensor_key}", None)
            retired_buffers.add(w_name)
            retired_buffers.add(s_name)

            prefix = f"Q4_blk.{layer}.{role}"
            outputs_spec = [("packed", "u16", packed_u16), ("scale", "f16", scales_f16)]
            if emit_signs:
                outputs_spec.append(("signs", "i8", signs_i8))
            for suffix, dtype_str, arr in outputs_spec:
                bname = f"{prefix}_{suffix}"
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


def publish(data, package, manifest, compiler, *, weights_dir: Path):
    from kernels.cuda.model.q4_projection import (
        q4_decode,
        q4_projection_swiz,
        q4_swiglu_gemv,
        q4_swiglu_projection,
        q4_swiglu_swiz,
    )
    from kernels.cuda.model.rotation_a8 import rotate_activation_a8

    if package["architecture"] != "flash_next":
        raise ValueError("Q4 shared-expert conversion requires Flash Next")

    _quantize_shards(weights_dir, data, package, compiler)

    kernels = {k["name"]: k for k in package["kernels"]}
    launches = {d["name"]: d for d in package["dynamic_batch_kernels"]}
    contracts = set(package["plan_kernel_contracts"])
    replaced, added, new_launches, retired = {}, {}, {}, set()

    def q4_buf(layer: int, role: str, suffix: str):
        return dict(kind="buffer", name=f"Q4_blk.{layer}.{role}_{suffix}")

    def replace_rot(rot_name: str, signs_op: dict, capacity: int, width: int, symbolic: bool):
        old = kernels[rot_name]
        p = compiler.pointers(old)
        if set(p) != {"Q", "S", "X"}:
            raise ValueError(f"Unexpected quantize_a8 ABI for {rot_name}: {set(p)}")
        bindings = {"X": p["X"], "Signs": signs_op, "Q": p["Q"], "S": p["S"]}
        item, launch = compiler.emit(
            old,
            rot_name,
            bindings,
            capacity,
            build=partial(
                rotate_activation_a8.__wrapped__,
                capacity,
                width,
                dynamic_rows=symbolic,
                registers=True,
            ),
            key=f"q4-shexp-rot-reg-k{width}-c{capacity}-{'dyn' if symbolic else 'static'}",
            symbolic=symbolic,
        )
        replaced[rot_name] = item
        if symbolic:
            new_launches[rot_name] = launch

    def retire_children(base_name: str):
        for prefix in (f"{base_name}/rows/", f"{base_name}/skip/", f"{base_name}/choice/"):
            for kname in list(kernels):
                if kname.startswith(prefix):
                    retired.add(kname)

    def emit_row_choice(old, suffix, bindings, cap, build, key, *, rows=None, symbolic=True):
        cname = f"{old['name']}/rows/{suffix}"
        item, launch = compiler.emit(
            old,
            cname,
            bindings,
            cap if rows is None else rows,
            build=build,
            key=key,
            symbolic=symbolic,
        )
        if not symbolic:
            launch["capacity"] = cap
        added[cname] = item
        new_launches[cname] = launch
        contracts.add(cname)

    gate_re = re.compile(r"W_blk\.(\d+)\.ffn_gate_shexp\.weight_weight")
    down_re = re.compile(r"W_blk\.(\d+)\.ffn_down_shexp\.weight_weight")

    # 1. decode (48 layers: rot2560 + fused swiglu + rot640 + down)
    dec_ops = [op["name"] for op in manifest["programs"]["decode"] if op["kind"] == "kernel"]
    dec_count = 0
    for idx, kname in enumerate(dec_ops):
        cur = kernels[kname]
        m = next(
            (
                gate_re.fullmatch(a.get("name", ""))
                for a in cur["args"]
                if gate_re.fullmatch(a.get("name", ""))
            ),
            None,
        )
        if m is None:
            continue
        layer = int(m.group(1))
        rot_in = dec_ops[idx - 1]
        rot_mid = dec_ops[idx + 1]
        down_name = dec_ops[idx + 2]
        down_k = kernels[down_name]
        if not any(down_re.fullmatch(a.get("name", "")) for a in down_k["args"]):
            raise ValueError(f"Unexpected decode shexp layout around {kname}")
        p_sw = compiler.pointers(cur)
        p_dn = compiler.pointers(down_k)
        replace_rot(rot_in, q4_buf(layer, "ffn_gate_shexp", "signs"), 1, 2560, False)
        sw_bind = {
            "A": p_sw["A"],
            "W": q4_buf(layer, "ffn_gate_shexp", "packed"),
            "U": q4_buf(layer, "ffn_up_shexp", "packed"),
            "WS": q4_buf(layer, "ffn_gate_shexp", "scale"),
            "US": q4_buf(layer, "ffn_up_shexp", "scale"),
            "AS": p_sw["TokenScale"],
            "Out": p_sw["Output"],
        }
        item_sw, _ = compiler.emit(
            cur,
            kname,
            sw_bind,
            1,
            build=partial(
                q4_swiglu_gemv.__wrapped__,
                1,
                640,
                2560,
                BN=16,
                block_m=1,
                output_dtype="float16",
                dynamic_rows=False,
            ),
            key="q4-shexp-swiglu-m1-dp4a-bn16",
            symbolic=False,
        )
        replaced[kname] = item_sw
        replace_rot(rot_mid, q4_buf(layer, "ffn_down_shexp", "signs"), 1, 640, False)
        dn_bind = {
            "A": p_dn["A"],
            "W": q4_buf(layer, "ffn_down_shexp", "packed"),
            "S": q4_buf(layer, "ffn_down_shexp", "scale"),
            "AS": p_dn["TokenScale"],
            "Out": p_dn["Output"],
        }
        item_dn, _ = compiler.emit(
            down_k,
            down_name,
            dn_bind,
            1,
            build=partial(
                q4_decode,
                1,
                2560,
                640,
                algorithm="tensor_core",
                block_m=8,
                block_n=32,
                block_k=128,
                stages=1,
                output_dtype="float16",
                dynamic_rows=False,
            ),
            key="q4-shexp-down-m1-tc-m8-n32-k128-s1",
            symbolic=False,
        )
        replaced[down_name] = item_dn
        dec_count += 1
    if dec_count != 48:
        raise ValueError(f"Expected 48 decode shexp slots, found {dec_count}")

    # 2. flash_decode/layer{0..47}/post (cap=1024)
    fd_count = 0
    for layer in range(48):
        ops = [
            op["name"]
            for op in manifest["programs"][f"flash_decode/layer{layer}/post"]
            if op["kind"] == "kernel"
        ]
        idx = next(
            i
            for i, n in enumerate(ops)
            if any(
                a.get("name") == f"W_blk.{layer}.ffn_gate_shexp.weight_weight"
                for a in kernels[n]["args"]
            )
        )
        rot_in, sw_name, up_name, _silu_name, rot_mid, down_name = ops[idx - 1 : idx + 5]
        sw_k, up_k, down_k = kernels[sw_name], kernels[up_name], kernels[down_name]
        cap = launches[sw_name]["capacity"]
        p_sw, p_up, p_dn = (
            compiler.pointers(sw_k),
            compiler.pointers(up_k),
            compiler.pointers(down_k),
        )

        replace_rot(rot_in, q4_buf(layer, "ffn_gate_shexp", "signs"), cap, 2560, True)
        sw_bind = {
            "A": p_sw["A"],
            "W": q4_buf(layer, "ffn_gate_shexp", "packed"),
            "U": q4_buf(layer, "ffn_up_shexp", "packed"),
            "WS": q4_buf(layer, "ffn_gate_shexp", "scale"),
            "US": q4_buf(layer, "ffn_up_shexp", "scale"),
            "AS": p_sw["TokenScale"],
            "Out": p_sw["Output"],
        }
        retire_children(sw_name)
        base_sw, launch_sw = compiler.emit(
            sw_k,
            sw_name,
            sw_bind,
            cap,
            build=partial(
                q4_swiglu_swiz.__wrapped__,
                cap,
                640,
                2560,
                block_m=128,
                block_n=64,
                block_k=128,
                stages=2,
                group_m=4,
                threads=128,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            key=f"q4-shexp-swiglu-swiz-128x64x128-s2-c{cap}",
            symbolic=True,
        )
        replaced[sw_name] = base_sw
        new_launches[sw_name] = launch_sw

        for suf, bm, bn, st in (("1-8", 8, 32, 1), ("9-16", 16, 32, 1), ("17-32", 32, 64, 2)):
            emit_row_choice(
                sw_k,
                suf,
                sw_bind,
                cap,
                partial(
                    q4_swiglu_projection.__wrapped__,
                    cap,
                    640,
                    2560,
                    BN=bn,
                    BK=128,
                    block_m=bm,
                    stages=st,
                    output_dtype="float16",
                    dynamic_rows=True,
                ),
                f"q4-shexp-swiglu-tc-m{bm}-n{bn}-k128-s{st}-c{cap}",
            )
        emit_row_choice(
            sw_k,
            "33-63",
            sw_bind,
            cap,
            partial(
                q4_swiglu_swiz.__wrapped__,
                cap,
                640,
                2560,
                block_m=64,
                block_n=64,
                block_k=128,
                stages=2,
                group_m=4,
                threads=128,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            f"q4-shexp-swiglu-swiz-64x64x128-s2-c{cap}",
        )

        # Update skipped k22 (up_shexp placeholder + skip entry) so no kernel references retired W8 up_shexp
        up_bind = {
            "A": p_up["A"],
            "W": q4_buf(layer, "ffn_up_shexp", "packed"),
            "S": q4_buf(layer, "ffn_up_shexp", "scale"),
            "AS": p_up["TokenScale"],
            "Out": p_up["Output"],
        }
        up_item, up_launch = compiler.emit(
            up_k,
            up_name,
            up_bind,
            cap,
            build=partial(
                q4_decode,
                cap,
                640,
                2560,
                algorithm="tensor_core",
                block_m=16,
                block_n=32,
                block_k=128,
                stages=1,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            key=f"q4-shexp-up-placeholder-c{cap}",
            symbolic=True,
        )
        replaced[up_name] = up_item
        new_launches[up_name] = up_launch
        up_skip = f"{up_name}/skip/1-{cap}"
        if up_skip in kernels:
            replaced[up_skip] = dict(up_item, name=up_skip)
            new_launches[up_skip] = dict(up_launch, name=up_skip)

        replace_rot(rot_mid, q4_buf(layer, "ffn_down_shexp", "signs"), cap, 640, True)
        dn_bind = {
            "A": p_dn["A"],
            "W": q4_buf(layer, "ffn_down_shexp", "packed"),
            "S": q4_buf(layer, "ffn_down_shexp", "scale"),
            "AS": p_dn["TokenScale"],
            "Out": p_dn["Output"],
        }
        retire_children(down_name)
        base_dn, launch_dn = compiler.emit(
            down_k,
            down_name,
            dn_bind,
            cap,
            build=partial(
                q4_projection_swiz.__wrapped__,
                cap,
                2560,
                640,
                block_m=128,
                block_n=128,
                block_k=128,
                stages=2,
                group_m=4,
                threads=128,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            key=f"q4-shexp-down-swiz-128x128x128-s2-c{cap}",
            symbolic=True,
        )
        replaced[down_name] = base_dn
        new_launches[down_name] = launch_dn

        for suf, bm, st in (("1-8", 8, 1), ("9-16", 16, 1), ("17-32", 32, 2)):
            emit_row_choice(
                down_k,
                suf,
                dn_bind,
                cap,
                partial(
                    q4_decode,
                    cap,
                    2560,
                    640,
                    algorithm="tensor_core",
                    block_m=bm,
                    block_n=32,
                    block_k=128,
                    stages=st,
                    output_dtype="float16",
                    dynamic_rows=True,
                ),
                f"q4-shexp-down-tc-m{bm}-n32-k128-s{st}-c{cap}",
            )
        emit_row_choice(
            down_k,
            "33-127",
            dn_bind,
            cap,
            partial(
                q4_projection_swiz.__wrapped__,
                cap,
                2560,
                640,
                block_m=64,
                block_n=128,
                block_k=128,
                stages=2,
                group_m=4,
                threads=128,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            f"q4-shexp-down-swiz-64x128x128-s2-c{cap}",
        )
        fd_count += 1
    if fd_count != 48:
        raise ValueError(f"Expected 48 flash_decode shexp slots, found {fd_count}")

    # 3. prefill (48 layers, cap=4096): fuse gate+up+silu_mul into q4_swiglu_swiz & skip up + silu_mul!
    pre_ops = [op["name"] for op in manifest["programs"]["prefill"] if op["kind"] == "kernel"]
    pre_count = 0
    for idx, kname in enumerate(pre_ops):
        cur = kernels[kname]
        m = next(
            (
                gate_re.fullmatch(a.get("name", ""))
                for a in cur["args"]
                if gate_re.fullmatch(a.get("name", ""))
            ),
            None,
        )
        if m is None:
            continue
        layer = int(m.group(1))
        rot_in = pre_ops[idx - 1]
        up_name = pre_ops[idx + 1]
        silu_name = pre_ops[idx + 2]
        rot_mid = pre_ops[idx + 3]
        down_name = pre_ops[idx + 4]
        up_k, silu_k, down_k = kernels[up_name], kernels[silu_name], kernels[down_name]
        cap = launches[kname]["capacity"]
        if cap != 4096:
            raise ValueError(f"Unexpected prefill shexp capacity: {cap}")
        p_g, p_u, p_silu, p_dn = (
            compiler.pointers(cur),
            compiler.pointers(up_k),
            compiler.pointers(silu_k),
            compiler.pointers(down_k),
        )
        # Verify silu_mul consumes gate/up outputs and produces rot_mid input
        p_rm = compiler.pointers(kernels[rot_mid])
        silu_out = next(v for k, v in p_silu.items() if v == p_rm["X"])

        replace_rot(rot_in, q4_buf(layer, "ffn_gate_shexp", "signs"), cap, 2560, True)

        # Canonical base k34/k35 point to Q4 banks so no retired W8 bank remains anywhere
        g_base_bind = {
            "A": p_g["A"],
            "W": q4_buf(layer, "ffn_gate_shexp", "packed"),
            "S": q4_buf(layer, "ffn_gate_shexp", "scale"),
            "AS": p_g["TokenScale"],
            "Out": p_g["Output"],
        }
        g_item, g_launch = compiler.emit(
            cur,
            kname,
            g_base_bind,
            cap,
            build=partial(
                q4_decode,
                cap,
                640,
                2560,
                algorithm="tensor_core",
                block_m=16,
                block_n=32,
                block_k=128,
                stages=1,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            key=f"q4-shexp-pre-gate-base-c{cap}",
            symbolic=True,
        )
        replaced[kname] = g_item
        new_launches[kname] = g_launch

        u_base_bind = {
            "A": p_u["A"],
            "W": q4_buf(layer, "ffn_up_shexp", "packed"),
            "S": q4_buf(layer, "ffn_up_shexp", "scale"),
            "AS": p_u["TokenScale"],
            "Out": p_u["Output"],
        }
        u_item, u_launch = compiler.emit(
            up_k,
            up_name,
            u_base_bind,
            cap,
            build=partial(
                q4_decode,
                cap,
                640,
                2560,
                algorithm="tensor_core",
                block_m=16,
                block_n=32,
                block_k=128,
                stages=1,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            key=f"q4-shexp-pre-up-base-c{cap}",
            symbolic=True,
        )
        replaced[up_name] = u_item
        new_launches[up_name] = u_launch

        # Fused Q4 SwiGLU choices across full 1..4096 + skip k35 (up) and k36 (silu_mul)!
        retire_children(kname)
        retire_children(up_name)
        retire_children(silu_name)
        sw_pre_bind = {
            "A": p_g["A"],
            "W": q4_buf(layer, "ffn_gate_shexp", "packed"),
            "U": q4_buf(layer, "ffn_up_shexp", "packed"),
            "WS": q4_buf(layer, "ffn_gate_shexp", "scale"),
            "US": q4_buf(layer, "ffn_up_shexp", "scale"),
            "AS": p_g["TokenScale"],
            "Out": silu_out,
        }
        for suf, build_fn, key in (
            (
                "1-32",
                partial(
                    q4_swiglu_projection.__wrapped__,
                    cap,
                    640,
                    2560,
                    BN=32,
                    BK=128,
                    block_m=16,
                    stages=1,
                    output_dtype="float16",
                    dynamic_rows=True,
                ),
                f"q4-shexp-pre-swiglu-tc-m16-n32-c{cap}",
            ),
            (
                "33-127",
                partial(
                    q4_swiglu_swiz.__wrapped__,
                    cap,
                    640,
                    2560,
                    block_m=64,
                    block_n=64,
                    block_k=128,
                    stages=2,
                    group_m=4,
                    threads=128,
                    output_dtype="float16",
                    dynamic_rows=True,
                ),
                f"q4-shexp-pre-swiglu-swiz-64x64x128-s2-c{cap}",
            ),
            (
                f"128-{cap}",
                partial(
                    q4_swiglu_swiz.__wrapped__,
                    cap,
                    640,
                    2560,
                    block_m=128,
                    block_n=64,
                    block_k=128,
                    stages=2,
                    group_m=4,
                    threads=128,
                    output_dtype="float16",
                    dynamic_rows=True,
                ),
                f"q4-shexp-pre-swiglu-swiz-128x64x128-s2-c{cap}",
            ),
        ):
            cname = f"{kname}/choice/{suf}/1/k0"
            item, launch = compiler.emit(
                cur, cname, sw_pre_bind, cap, build=build_fn, key=key, symbolic=True
            )
            added[cname] = item
            new_launches[cname] = launch
            contracts.add(cname)

        for skip_src, base_item, base_launch in (
            (up_name, u_item, u_launch),
            (silu_name, silu_k, launches[silu_name]),
        ):
            sname = f"{skip_src}/choice/1-{cap}/1/skip"
            added[sname] = dict(base_item, name=sname)
            new_launches[sname] = dict(base_launch, name=sname)
            contracts.add(sname)

        replace_rot(rot_mid, q4_buf(layer, "ffn_down_shexp", "signs"), cap, 640, True)
        dn_bind = {
            "A": p_dn["A"],
            "W": q4_buf(layer, "ffn_down_shexp", "packed"),
            "S": q4_buf(layer, "ffn_down_shexp", "scale"),
            "AS": p_dn["TokenScale"],
            "Out": p_dn["Output"],
        }
        retire_children(down_name)
        dn_base, dn_launch = compiler.emit(
            down_k,
            down_name,
            dn_bind,
            cap,
            build=partial(
                q4_projection_swiz.__wrapped__,
                cap,
                2560,
                640,
                block_m=128,
                block_n=128,
                block_k=128,
                stages=2,
                group_m=4,
                threads=128,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            key=f"q4-shexp-pre-down-swiz-128x128x128-s2-c{cap}",
            symbolic=True,
        )
        replaced[down_name] = dn_base
        new_launches[down_name] = dn_launch

        for suf, build_fn, key in (
            (
                "1-32",
                partial(
                    q4_decode,
                    cap,
                    2560,
                    640,
                    algorithm="tensor_core",
                    block_m=16,
                    block_n=32,
                    block_k=128,
                    stages=1,
                    output_dtype="float16",
                    dynamic_rows=True,
                ),
                f"q4-shexp-pre-down-tc-m16-n32-c{cap}",
            ),
            (
                "33-640",
                partial(
                    q4_projection_swiz.__wrapped__,
                    cap,
                    2560,
                    640,
                    block_m=64,
                    block_n=128,
                    block_k=128,
                    stages=2,
                    group_m=4,
                    threads=128,
                    output_dtype="float16",
                    dynamic_rows=True,
                ),
                f"q4-shexp-pre-down-swiz-64x128x128-s2-c{cap}",
            ),
        ):
            cname = f"{down_name}/choice/{suf}/1/k0"
            item, launch = compiler.emit(
                down_k, cname, dn_bind, cap, build=build_fn, key=key, symbolic=True
            )
            added[cname] = item
            new_launches[cname] = launch
            contracts.add(cname)

        pre_count += 1
    if pre_count != 48:
        raise ValueError(f"Expected 48 prefill shexp slots, found {pre_count}")

    for dead in retired - replaced.keys() - added.keys():
        kernels.pop(dead, None)
        launches.pop(dead, None)
        contracts.discard(dead)
    kernels.update(replaced)
    kernels.update(added)
    launches.update(new_launches)
    package["kernels"] = list(kernels.values())
    package["dynamic_batch_kernels"] = list(launches.values())
    package["plan_kernel_contracts"] = sorted(contracts)
    return sorted(replaced.keys() | added.keys())
