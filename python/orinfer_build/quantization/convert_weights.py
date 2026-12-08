"""Unified weight precision converter for single-resident row-Q4 and W8 projections.

Replaces the four duplicated post-hoc shard & kernel conversion scripts:
- flash_next.out_proj  (ssm_out 36L + attn_output 12L W8 -> row-Q4)
- flash_next.shexp     (shared expert gate/up/down 48L W8 -> row-Q4)
- qwen4.dense          (dense projections + optional lm_head W8 -> row-Q4)
- qwen4.hc_w8          (BF16 HC down/up main + MTP -> W8)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import shutil

import numpy as np

from orinfer_build.common.files import write_json
from orinfer_build.packaging.patch_ops import PackagePatcher, tensor_sha256


@dataclass(frozen=True)
class MatrixTarget:
    layer: int
    role: str
    weight_buf: str
    scale_buf: str | None
    outputs: int
    inputs: int
    seed: int
    emit_signs: bool = True
    mode: str = "row_q4"  # "row_q4" or "w8"


def _make_buf(name: str, dtype: str, shape: list[int], tensor_key: str, sha: str, layout: str):
    return dict(
        name=name,
        dtype=dtype,
        shape=shape,
        alignment=256,
        layout=layout,
        access="read",
        data=dict(tensor=tensor_key, sha256=sha),
    )


def _quantize_entry(entry: MatrixTarget, tensors, meta, wmap, shard, *, compiler):
    import torch

    w_key = compiler.buffers[entry.weight_buf]["data"]["tensor"]
    w_t = tensors.pop(w_key)
    retired = [entry.weight_buf]
    wmap.pop(w_key, None)
    meta.pop(f"orin.layout.{w_key}", None)

    if entry.scale_buf is not None:
        s_key = compiler.buffers[entry.scale_buf]["data"]["tensor"]
        s_t = tensors.pop(s_key)
        retired.append(entry.scale_buf)
        wmap.pop(s_key, None)
        meta.pop(f"orin.layout.{s_key}", None)
        raw = w_t.numpy().astype(np.float32) * s_t.numpy().astype(np.float32)[:, None]
    else:
        raw = w_t.float().numpy()

    if raw.shape != (entry.outputs, entry.inputs):
        raise ValueError(
            f"Unexpected shape for {entry.weight_buf}: {raw.shape} != {(entry.outputs, entry.inputs)}"
        )

    added_bufs = []
    added_tensors = {}

    if entry.mode == "row_q4":
        from orinfer_build.quantization.row_q4_gpu import fit

        signs = np.random.default_rng(entry.seed).choice(np.array([-1, 1], np.int8), entry.inputs)
        fitted = fit(raw, signs)
        packed_u16 = np.ascontiguousarray(fitted.packed).view(np.uint16)
        scales_f16 = np.ascontiguousarray(fitted.scales)
        base = entry.weight_buf.removesuffix("_weight").removesuffix(".int8")
        p_name, s_name = f"{base}.row_q4.packed", f"{base}.row_q4.scale"
        for bname, arr, dtype, layout in (
            (p_name, packed_u16, "u16", "row-q4-u16"),
            (s_name, scales_f16, "f16", "native_contiguous"),
        ):
            wmap[bname] = shard
            meta[f"orin.layout.{bname}"] = layout
            added_tensors[bname] = torch.from_numpy(arr)
            added_bufs.append(
                _make_buf(bname, dtype, list(arr.shape), bname, tensor_sha256(arr), layout)
            )
        if entry.emit_signs:
            sign_name = f"{base}.row_q4.signs"
            wmap[sign_name] = shard
            meta[f"orin.layout.{sign_name}"] = "native_contiguous"
            added_tensors[sign_name] = torch.from_numpy(np.ascontiguousarray(signs))
            added_bufs.append(
                _make_buf(
                    sign_name,
                    "i8",
                    [entry.inputs],
                    sign_name,
                    tensor_sha256(signs),
                    "native_contiguous",
                )
            )
    elif entry.mode == "w8":
        amax = np.max(np.abs(raw), axis=1).astype(np.float32)
        scales = np.maximum(amax / 127.0, 1e-8).astype(np.float16)
        q = np.clip(np.rint(raw / scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
        base = entry.weight_buf.removesuffix(".float16").removesuffix(".bfloat16")
        w_name, s_name = f"{base}.w8.int8", f"{base}.w8.scale"
        for bname, arr, dtype in ((w_name, q, "i8"), (s_name, scales, "f16")):
            wmap[bname] = shard
            meta[f"orin.layout.{bname}"] = "native_contiguous"
            added_tensors[bname] = torch.from_numpy(np.ascontiguousarray(arr))
            added_bufs.append(
                _make_buf(
                    bname,
                    dtype,
                    list(arr.shape),
                    bname,
                    tensor_sha256(arr),
                    "native_contiguous",
                )
            )
    else:
        raise ValueError(f"Unsupported conversion mode: {entry.mode}")
    return retired, added_bufs, added_tensors


def _collect_targets(recipe: str, compiler, text: dict | None = None) -> list[MatrixTarget]:
    targets: list[MatrixTarget] = []
    if recipe == "flash_next_out_proj":
        for layer in range(48):
            role, inputs = ("attn_output", 6144) if layer % 4 == 3 else ("ssm_out", 6144)
            targets.append(
                MatrixTarget(
                    layer=layer,
                    role=role,
                    weight_buf=f"W_blk.{layer}.{role}.weight_weight",
                    scale_buf=f"W_blk.{layer}.{role}.weight_scale",
                    outputs=2560,
                    inputs=inputs,
                    seed=20261002 + 1000 + layer,
                )
            )
    elif recipe == "flash_next_shexp":
        for layer in range(48):
            for role, out_d, in_d, emit_signs, offset in (
                ("ffn_gate_shexp", 640, 2560, True, 2000),
                ("ffn_up_shexp", 640, 2560, False, 2000),
                ("ffn_down_shexp", 2560, 640, True, 3000),
            ):
                targets.append(
                    MatrixTarget(
                        layer=layer,
                        role=role,
                        weight_buf=f"W_blk.{layer}.{role}.weight_weight",
                        scale_buf=f"W_blk.{layer}.{role}.weight_scale",
                        outputs=out_d,
                        inputs=in_d,
                        seed=20261002 + offset + layer,
                        emit_signs=emit_signs,
                    )
                )
    elif recipe == "qwen4_dense":
        layers = len((text or {}).get("layer_types", [])) or 40
        for layer in range(layers):
            prefix = f"model.language_model.layers.{layer}"
            for suffix in (
                "linear_attn.out_proj",
                "self_attn.o_proj",
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
                "mlp.shared_expert.down_proj",
            ):
                w_buf = f"{prefix}.{suffix}.weight.int8"
                s_buf = f"{prefix}.{suffix}.weight.scale"
                if w_buf in compiler.buffers and s_buf in compiler.buffers:
                    out_d, in_d = compiler.buffers[w_buf]["shape"]
                    targets.append(
                        MatrixTarget(
                            layer=layer,
                            role=suffix,
                            weight_buf=w_buf,
                            scale_buf=s_buf,
                            outputs=out_d,
                            inputs=in_d,
                            seed=20261002 + 4000 + layer * 16 + hash(suffix) % 16,
                        )
                    )
    elif recipe == "qwen4_hc_w8":
        for bname, buf in sorted(compiler.buffers.items()):
            if buf.get("access") == "read" and "hc_" in bname and len(buf["shape"]) == 2:
                out_d, in_d = buf["shape"]
                targets.append(
                    MatrixTarget(
                        layer=-1,
                        role=bname,
                        weight_buf=bname,
                        scale_buf=None,
                        outputs=out_d,
                        inputs=in_d,
                        seed=20261002,
                        emit_signs=False,
                        mode="w8",
                    )
                )
    else:
        raise ValueError(f"Unknown weight conversion recipe: {recipe}")
    return targets


def _rebind_kernels(recipe: str, patcher: PackagePatcher, targets: list[MatrixTarget]) -> None:
    from kernels.cuda.model.int8_projection import int8_projection
    from kernels.cuda.model.q4_projection import q4_decode, q4_projection_swiz

    by_weight = {t.weight_buf: t for t in targets}
    for kname, old in list(patcher.kernels.items()):
        if any(sep in kname for sep in ("/rows/", "/skip/", "/choice/")):
            continue
        ptrs = patcher.compiler.pointers(old)
        matched = None
        for operand in ptrs.values():
            if operand["name"] in by_weight:
                matched = by_weight[operand["name"]]
                break
        if matched is None:
            continue
        patcher.retire_children(kname)
        cap = patcher.launches[kname]["capacity"] if kname in patcher.launches else 1
        base = matched.weight_buf.removesuffix("_weight").removesuffix(".int8")
        if matched.mode == "row_q4":
            new_ptrs = dict(ptrs)
            for role, op in ptrs.items():
                if op["name"] == matched.weight_buf:
                    new_ptrs[role] = dict(kind="buffer", name=f"{base}.row_q4.packed")
                elif matched.scale_buf and op["name"] == matched.scale_buf:
                    new_ptrs[role] = dict(kind="buffer", name=f"{base}.row_q4.scale")
            patcher.replace_base(
                old,
                new_ptrs,
                cap,
                build=partial(q4_projection_swiz, cap, matched.outputs, matched.inputs),
                key=f"row-q4-swiz-m{cap}-n{matched.outputs}-k{matched.inputs}",
            )
            if cap >= 16:
                patcher.add_variant(
                    patcher.kernels[kname],
                    "1-8",
                    partial(q4_decode, 8, matched.outputs, matched.inputs),
                    f"row-q4-dec-n{matched.outputs}-k{matched.inputs}",
                    pointers=new_ptrs,
                    rows=8,
                )
        else:
            w_base = matched.weight_buf.removesuffix(".float16").removesuffix(".bfloat16")
            new_ptrs = dict(ptrs)
            for role, op in ptrs.items():
                if op["name"] == matched.weight_buf:
                    new_ptrs[role] = dict(kind="buffer", name=f"{w_base}.w8.int8")
            new_ptrs["S"] = dict(kind="buffer", name=f"{w_base}.w8.scale")
            patcher.replace_base(
                old,
                new_ptrs,
                cap,
                build=partial(int8_projection, cap, matched.outputs, matched.inputs),
                key=f"hc-w8-m{cap}-n{matched.outputs}-k{matched.inputs}",
            )


def publish(
    recipe: str,
    data: dict,
    package: dict,
    manifest: dict,
    compiler,
    *,
    weights_dir: Path,
    work: Path | None = None,
):
    """Convert selected weights and rebind matching kernels inside a staged model."""
    index = json.loads((weights_dir / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    targets = _collect_targets(recipe, compiler, data.get("config", {}).get("text_config"))
    by_shard: dict[str, list[MatrixTarget]] = {}
    for target in targets:
        if target.weight_buf not in compiler.buffers:
            raise ValueError(f"Missing source weight buffer: {target.weight_buf}")
        shard = wmap[compiler.buffers[target.weight_buf]["data"]["tensor"]]
        by_shard.setdefault(shard, []).append(target)

    patcher = PackagePatcher(data, package, compiler, work=work)
    shard_stats = patcher.replace_weight_shards(
        weights_dir, by_shard, partial(_quantize_entry, compiler=compiler)
    )
    _rebind_kernels(recipe, patcher, targets)
    added = patcher.finalize()
    return dict(recipe=recipe, targets=len(targets), added_variants=len(added), **shard_stats)


def main():
    from orinfer_build.compiler.cuda.common import configure
    from orinfer_build.compiler.host_compiler import Compiler
    from orinfer_build.packaging.compact import compact_package
    from orinfer_build.packaging.publication import atomic_model, clone_model, load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe",
        required=True,
        choices=["flash_next_out_proj", "flash_next_shexp", "qwen4_dense", "qwen4_hc_w8"],
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-output", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    manifest = {}
    data, origin, package = load_model(args.model, plan=manifest)
    buffers = {b["name"]: b for b in data["metadata"]["buffers"]}
    configure()
    with atomic_model(args.model_output) as staging:
        root = clone_model(args.model, staging, origin)
        compiler = Compiler(origin, root, args.output, buffers)
        report = publish(
            args.recipe,
            data,
            package,
            manifest,
            compiler,
            weights_dir=staging / "cache/weights",
            work=args.output,
        )
        digest = compact_package(root, package, staging / "cache/packages")
        shutil.rmtree(root)
        data["execution_package"] = digest
        write_json(staging / "cache/model.json", data)
    write_json(
        args.output / "results.json", dict(complete=True, execution_package=digest, **report)
    )
    print("COMPLETE", digest, flush=True)


if __name__ == "__main__":
    main()
