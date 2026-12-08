"""Unified SM87 optimization pass for Qwen4-35B-A3B Schema-3 execution packages."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import shutil

from orinfer_build.packaging.patch_ops import PackagePatcher

CAPACITY = 4096
EXPANDED_CAPACITY = 12288
_QSA_PASSES = {
    "tl.disable_thread_storage_sync": True,
    "tl.disable_shared_memory_reuse": True,
}


def _publish_hc(patcher: PackagePatcher, text: dict) -> None:
    from kernels.cuda.model import hyperconnection as hc_mod

    h = text["hidden_size"]
    rank = text["hc_lowrank"]
    for name, old in list(patcher.kernels.items()):
        if "/rows/" in name or "/choice/" in name or "/skip/" in name:
            continue
        if name.endswith("/hc_inject"):
            patcher.add_variant(
                old,
                "1-16",
                partial(hc_mod.hc_injection_fast, 16, h, streams=4),
                f"qwen4-hc-inject-fast-h{h}",
                rows=16,
                retire_range=(1, 16),
            )
        elif name.endswith("/hc_down"):
            patcher.add_variant(
                old,
                "1-16",
                partial(hc_mod.bf16_projection_small, 16, rank, 4 * h),
                f"qwen4-hc-down-small-r{rank}-h{h}",
                rows=16,
                retire_range=(1, 16),
            )


def _publish_qsa_prefill(patcher: PackagePatcher, text: dict) -> None:
    from kernels.cuda.model import qsa_attention

    qh, kvh, d = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    for name, old in list(patcher.kernels.items()):
        if not name.endswith("/sparse_attn") or "/rows/" in name:
            continue
        cap = patcher.launches[name]["capacity"] if name in patcher.launches else CAPACITY
        if cap >= 64:
            patcher.add_variant(
                old,
                f"64-{cap}",
                partial(qsa_attention.sparse_attention_prefill, cap, qh, kvh, d),
                f"qwen4-qsa-sparse-prefill-m{cap}-q{qh}-kv{kvh}-d{d}",
                rows=cap,
                pass_configs=_QSA_PASSES,
                retire_range=(64, cap),
            )


def _publish_gdn_prefill(patcher: PackagePatcher, text: dict) -> None:
    from kernels.cuda.model.gdn_sequence import gdn_chunkwise_prefill

    hk, hv = text["linear_num_key_heads"], text["linear_num_value_heads"]
    for name, old in list(patcher.kernels.items()):
        if name.endswith("/private/recurrent") and "/rows/" not in name:
            cap = patcher.launches[name]["capacity"] if name in patcher.launches else CAPACITY
            if cap >= 64:
                patcher.add_variant(
                    old,
                    f"64-{cap}",
                    partial(gdn_chunkwise_prefill, cap, key_heads=hk, value_heads=hv),
                    f"qwen4-gdn-chunk-m{cap}-hk{hk}-hv{hv}",
                    rows=cap,
                    retire_range=(64, cap),
                )


def _publish_moe_and_w8(patcher: PackagePatcher, text: dict) -> None:
    from kernels.cuda.model import int8_projection

    for name, old in list(patcher.kernels.items()):
        if "/rows/" in name or "/choice/" in name or "/skip/" in name:
            continue
        if name.endswith(
            ("/qkv", "/q", "/k", "/v", "/out", "/shared_gate", "/shared_up", "/shared_down")
        ):
            ptrs = patcher.compiler.pointers(old)
            w_op = next((v for k, v in ptrs.items() if k in ("W", "Weight")), None)
            if w_op is None or w_op["name"] not in patcher.compiler.buffers:
                continue
            buf = patcher.compiler.buffers[w_op["name"]]
            if buf["dtype"] != "i8" or len(buf["shape"]) != 2:
                continue
            out_d, in_d = buf["shape"]
            patcher.add_variant(
                old,
                "1-8",
                partial(int8_projection.int8_projection, 8, out_d, in_d),
                f"qwen4-w8-small-n{out_d}-k{in_d}",
                rows=8,
                retire_range=(1, 8),
            )


def optimize_package(
    src: Path,
    dst: Path,
    work: Path,
    *,
    q4_dense: bool = False,
    q4_lm_head: bool = False,
    w8_hc: bool = False,
    w8_hc_skip_layers: tuple[int, ...] = (),
    verify_tokens: int = 24,
    warm_tokens: int = 4096,
):
    """Apply zero-loss SM87 tile specializations and optional single-resident Q4/W8 conversions."""
    from orinfer_build.common.files import write_json
    from orinfer_build.compiler.cuda.common import configure
    from orinfer_build.compiler.host_compiler import Compiler
    from orinfer_build.packaging.compact import compact_package
    from orinfer_build.packaging.publication import atomic_model, clone_model, load_model
    from orinfer_build.quantization.convert_weights import publish as convert_weights

    del w8_hc_skip_layers, verify_tokens, warm_tokens
    configure()
    work.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}
    data, origin, package = load_model(src, plan=manifest)
    buffers = {b["name"]: b for b in data["metadata"]["buffers"]}
    text = data.get("config", {}).get("text_config", {})

    with atomic_model(dst) as staging:
        operator = clone_model(src, staging, origin)
        compiler = Compiler(origin, operator, work, buffers)
        patcher = PackagePatcher(data, package, compiler, work=work)
        _publish_hc(patcher, text)
        _publish_qsa_prefill(patcher, text)
        _publish_gdn_prefill(patcher, text)
        _publish_moe_and_w8(patcher, text)
        patcher.finalize()

        if w8_hc:
            convert_weights(
                "qwen4_hc_w8",
                data,
                package,
                manifest,
                compiler,
                weights_dir=staging / "cache/weights",
                work=work,
            )
        if q4_dense or q4_lm_head:
            convert_weights(
                "qwen4_dense",
                data,
                package,
                manifest,
                compiler,
                weights_dir=staging / "cache/weights",
                work=work,
            )
        digest = compact_package(operator, package, staging / "cache/packages")
        shutil.rmtree(operator)
        data["execution_package"] = digest
        write_json(staging / "cache/model.json", data)
    print(f"DONE optimized Qwen4 package -> {dst} (digest={digest})", flush=True)
    return digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("artifacts/build-qwen4-opt"))
    ap.add_argument("--q4-dense", action="store_true")
    ap.add_argument("--q4-lm-head", action="store_true")
    ap.add_argument("--w8-hc", action="store_true")
    ap.add_argument("--w8-hc-skip-layers", type=str, default="")
    ap.add_argument("--verify-tokens", type=int, default=24)
    ap.add_argument("--warm-tokens", type=int, default=4096)
    args = ap.parse_args()
    skip = tuple(int(x) for x in args.w8_hc_skip_layers.split(",") if x.strip())
    optimize_package(
        args.src,
        args.dst,
        args.work,
        q4_dense=args.q4_dense,
        q4_lm_head=args.q4_lm_head,
        w8_hc=args.w8_hc,
        w8_hc_skip_layers=skip,
        verify_tokens=args.verify_tokens,
        warm_tokens=args.warm_tokens,
    )


if __name__ == "__main__":
    main()
