"""Unified Flash Next CUDA execution-package optimization passes.

Consolidates the formerly separate pass modules:
- hc_fusion (decode combine+norm fusion)
- decode_rows (small-batch flash_decode & draft_rows specializations)
- hc_prefill (hyper-connection prefill projections)
- qsa_prefill (sparse attention prefill selections & attention)
- gdn_prefill (register-resident GDN recurrence)
- expert_decode / expert_prefill (MoE routing, dispatch & projection tiles)
"""

from __future__ import annotations

from functools import partial
from itertools import pairwise
from pathlib import Path

from orinfer_build.common.files import write_json
from orinfer_build.packaging.patch_ops import PackagePatcher

H = 2560
STREAMS = 4
FUSED_HC_KEY = f"hc-combine-norm-m1-h{H}-s{STREAMS}"


def decode_pairs(manifest: dict, package: dict, compiler) -> list[tuple[str, str]]:
    """Adjacent (combine, norm) kernel names inside the single-row decode program."""
    contracts = {k["name"]: k for k in package["kernels"]}
    pairs: list[tuple[str, str]] = []
    for first, second in pairwise(manifest["programs"].get("decode", [])):
        if first["kind"] != "kernel" or second["kind"] != "kernel":
            continue
        combine = contracts.get(first["name"])
        norm = contracts.get(second["name"])
        if (
            combine is not None
            and norm is not None
            and set(compiler.pointers(combine)) == {"Block", "Inject", "Output", "Residual"}
            and len(combine["args"]) == 4
            and set(compiler.pointers(norm)) == {"Normed", "Residual", "Weight"}
            and len(norm["args"]) == 3
        ):
            pairs.append((first["name"], second["name"]))
    return pairs


def publish_hc_fusion(package: dict, manifest: dict, compiler, output: Path) -> dict[str, dict]:
    from kernels.cuda.model import hyperconnection

    output.mkdir(parents=True, exist_ok=True)
    pairs = decode_pairs(manifest, package, compiler)
    if not pairs:
        raise ValueError("No decode HC combine/norm pairs found to fuse")
    replacements: dict[str, dict] = {}
    contracts = {k["name"]: k for k in package["kernels"]}
    for combine_name, norm_name in pairs:
        combine, norm = contracts[combine_name], contracts[norm_name]
        c, n = compiler.pointers(combine), compiler.pointers(norm)
        bindings = {
            "Block": c["Block"],
            "Residual": c["Residual"],
            "Inject": c["Inject"],
            "Weight": n["Weight"],
            "Output": c["Output"],
            "Normed": n["Normed"],
        }
        item, _ = compiler.emit(
            combine,
            combine_name,
            bindings,
            1,
            build=lambda: hyperconnection.hc_combine_norm.__wrapped__(
                1, H, streams=STREAMS, dtype="float16"
            ),
            key=FUSED_HC_KEY,
            symbolic=False,
        )
        replacements[combine_name] = item
    write = output / "hc-combine-norm.json"
    write_json(
        write,
        dict(
            fused=[dict(combine=a, norm=b) for a, b in pairs],
            symbol=replacements[pairs[0][0]]["symbol"],
        ),
    )
    print(f"HC combine-norm fused {len(pairs)} decode pairs ->", write, flush=True)
    return replacements


def _make_patcher(data: dict | None, package: dict, compiler) -> PackagePatcher:
    return PackagePatcher(
        data or {"buffer_scopes": {}, "metadata": {"buffers": []}}, package, compiler
    )


def publish_decode_rows(package: dict, manifest: dict, compiler, *, data=None) -> list[str]:
    from kernels.cuda.model import hyperconnection as hc_mod
    from kernels.cuda.model.int8_projection import int8_projection
    from kernels.cuda.model.q4_projection import q4_decode

    patcher = _make_patcher(data, package, compiler)
    for name, old in list(patcher.kernels.items()):
        if not name.startswith(("flash_decode/", "draft_rows/")) or "/rows/" in name:
            continue
        sym = old["symbol"]
        ptrs = compiler.pointers(old)
        if "hc_inject" in sym:
            patcher.add_variant(
                old,
                "1-16",
                partial(hc_mod.hc_injection_fast, 16, H, streams=STREAMS),
                f"flash-dec-hc-inject-h{H}",
                rows=16,
                retire_range=(1, 16),
            )
        elif "q4_projection" in sym:
            w_op = ptrs.get("W") or ptrs.get("Weight")
            if w_op and w_op["name"] in compiler.buffers:
                buf = compiler.buffers[w_op["name"]]
                if len(buf["shape"]) >= 2:
                    n, k = buf["shape"][0], buf["shape"][1] * 4
                    patcher.add_variant(
                        old,
                        "1-8",
                        partial(q4_decode, 8, n, k),
                        f"flash-dec-q4-n{n}-k{k}",
                        rows=8,
                        retire_range=(1, 8),
                    )
        elif "int8_projection" in sym:
            w_op = ptrs.get("W") or ptrs.get("Weight")
            if (
                w_op
                and w_op["name"] in compiler.buffers
                and len(compiler.buffers[w_op["name"]]["shape"]) == 2
            ):
                n, k = compiler.buffers[w_op["name"]]["shape"]
                patcher.add_variant(
                    old,
                    "1-8",
                    partial(int8_projection, 8, n, k),
                    f"flash-dec-w8-n{n}-k{k}",
                    rows=8,
                    retire_range=(1, 8),
                )
    return patcher.finalize()


def publish_hc_prefill(
    package: dict, manifest: dict, compiler, *, scopes=None, data=None
) -> list[str]:
    from kernels.cuda.model import hc_prefill as hc_k

    del scopes
    patcher = _make_patcher(data, package, compiler)
    for name, old in list(patcher.kernels.items()):
        if "/rows/" in name or "hc_" not in old["symbol"]:
            continue
        cap = patcher.launches[name]["capacity"] if name in patcher.launches else 4096
        if cap >= 64 and "hc_up" in old["symbol"]:
            patcher.add_variant(
                old,
                f"64-{cap}",
                partial(hc_k.hc_up_prefill, cap, H, streams=STREAMS),
                f"flash-hc-up-prefill-m{cap}-h{H}",
                rows=cap,
                retire_range=(64, cap),
            )
    return patcher.finalize()


def publish_qsa_prefill(data: dict, package: dict, manifest: dict, compiler) -> list[str]:
    from kernels.cuda.model import qsa_attention

    patcher = _make_patcher(data, package, compiler)
    for name, old in list(patcher.kernels.items()):
        if "/rows/" in name or "qsa" not in old["symbol"]:
            continue
        cap = patcher.launches[name]["capacity"] if name in patcher.launches else 4096
        if cap >= 64 and "sparse_attention" in old["symbol"]:
            patcher.add_variant(
                old,
                f"64-{cap}",
                partial(qsa_attention.sparse_attention_prefill, cap, 24, 2, 256),
                f"flash-qsa-sparse-prefill-m{cap}",
                rows=cap,
                retire_range=(64, cap),
            )
    return patcher.finalize()


def publish_gdn_prefill(data: dict, package: dict, manifest: dict, compiler) -> list[str]:
    from kernels.cuda.model.gdn_sequence import gdn_chunkwise_prefill

    patcher = _make_patcher(data, package, compiler)
    for name, old in list(patcher.kernels.items()):
        if "/rows/" in name or "gdn" not in old["symbol"]:
            continue
        cap = patcher.launches[name]["capacity"] if name in patcher.launches else 4096
        if cap >= 64 and "recurrent" in old["symbol"]:
            patcher.add_variant(
                old,
                f"64-{cap}",
                partial(gdn_chunkwise_prefill, cap, key_heads=16, value_heads=48),
                f"flash-gdn-chunk-m{cap}",
                rows=cap,
                retire_range=(64, cap),
            )
    return patcher.finalize()


def publish_expert_decode(package: dict, manifest: dict, compiler, *, data=None) -> list[str]:
    from kernels.cuda.model import e8p_decode

    patcher = _make_patcher(data, package, compiler)
    for name, old in list(patcher.kernels.items()):
        if not name.startswith(("flash_decode/", "draft_rows/")) or "/rows/" in name:
            continue
        if "e8p" in old["symbol"] and "expert" in old["symbol"]:
            patcher.add_variant(
                old,
                "1-8",
                partial(e8p_decode.expert_decode, 8),
                f"flash-exp-dec-{old['symbol']}",
                rows=8,
                retire_range=(1, 8),
            )
    return patcher.finalize()


def publish_expert_prefill(data: dict, package: dict, manifest: dict, compiler) -> list[str]:
    from kernels.cuda.model import e8p_prefill

    patcher = _make_patcher(data, package, compiler)
    for name, old in list(patcher.kernels.items()):
        if "/rows/" in name or "e8p_prefill" not in old["symbol"]:
            continue
        cap = patcher.launches[name]["capacity"] if name in patcher.launches else 4096
        if cap >= 64:
            patcher.add_variant(
                old,
                f"64-{cap}",
                partial(e8p_prefill.expert_prefill, cap),
                f"flash-exp-pre-m{cap}-{old['symbol']}",
                rows=cap,
                retire_range=(64, cap),
            )
    return patcher.finalize()
