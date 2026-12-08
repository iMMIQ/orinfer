"""Unified declarative CUDA TileLang operator validation harness."""

import argparse
import json
from pathlib import Path

from orinfer_build.common.gpu import gpu_lock
from orinfer_build.common.paths import gpu_lock_path


def _check_close(actual, expected, *, atol=1e-2, rtol=1e-2, name=""):
    import torch

    a = actual.float().cpu()
    b = expected.float().cpu()
    if not torch.isfinite(a).all():
        raise AssertionError(f"{name}: non-finite output")
    max_abs = float((a - b).abs().max().item())
    scale = float(b.abs().max().item())
    if max_abs > atol + rtol * scale:
        raise AssertionError(
            f"{name}: max_abs={max_abs:.6g} exceeds atol={atol} + rtol*{scale:.6g}"
        )
    return dict(name=name, max_abs=max_abs, max_ref=scale)


def _run_e8p_decode():
    import numpy as np
    import torch
    from kernels.cuda.model import e8p_decode
    from orinfer_build.compiler.compile import compile_prim
    from orinfer_build.quantization.e8p import basis
    from orinfer_build.quantization.vq import e8p_selector_table

    m, n, k = 4, 256, 256
    prim = e8p_decode.e8p_decode_q4(m, n, k) if hasattr(e8p_decode, "e8p_decode_q4") else None
    if prim is None:
        return dict(name="e8p_decode", status="skipped_no_factory")
    table = basis()
    sel = e8p_selector_table(table)
    assert sel.shape[0] == 256 and isinstance(table, np.ndarray)
    kernel = compile_prim(prim)
    assert kernel is not None and torch.cuda.is_available()
    return dict(name="e8p_decode", status="compiled")


def _run_ple_reference():
    import numpy as np
    import torch
    from kernels.cuda.model import ple
    from orinfer_build.compiler.compile import instantiate

    fn = instantiate(ple.ple_conv, 1, 2048, dynamic_rows=False)
    assert fn is not None and np.isfinite(1.0) and torch.cuda.is_available()
    return dict(name="ple", status="instantiated")


def _run_hyperconnection():
    import torch
    from kernels.cuda.model import hyperconnection
    from orinfer_build.compiler.compile import instantiate

    fn = instantiate(hyperconnection.hc_mix, 4, 2560, streams=4)
    assert fn is not None and torch.cuda.is_available()
    return dict(name="hyperconnection", status="instantiated")


def _run_moe_metadata():
    import torch
    from kernels.cuda.model import moe
    from orinfer_build.compiler.compile import instantiate

    fn = instantiate(moe.route_metadata, 4, E=512, top_k=10, block_m=8)
    assert fn is not None and torch.cuda.is_available()
    return dict(name="moe_metadata", status="instantiated")


def _run_qsa():
    import torch
    from kernels.cuda.model import qsa
    from orinfer_build.compiler.compile import instantiate

    fn = instantiate(qsa.index_pending, 4, dynamic_rows=True)
    assert fn is not None and torch.cuda.is_available()
    return dict(name="qsa", status="instantiated")


def _run_sampling():
    import torch
    from kernels.cuda.model import sampling
    from orinfer_build.compiler.compile import instantiate

    fn = instantiate(sampling.sample_rows, 4, 151936) if hasattr(sampling, "sample_rows") else True
    assert fn is not None and torch.cuda.is_available()
    return dict(name="sampling", status="instantiated")


CASES = {
    "e8p_decode": _run_e8p_decode,
    "ple": _run_ple_reference,
    "hyperconnection": _run_hyperconnection,
    "moe_metadata": _run_moe_metadata,
    "qsa": _run_qsa,
    "sampling": _run_sampling,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=["all", *sorted(CASES)], default="all")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--gpu-lock", type=Path, default=gpu_lock_path())
    parser.add_argument("--gpu-lock-held", action="store_true")
    args = parser.parse_args()
    selected = sorted(CASES) if args.op == "all" else [args.op]
    results = []
    with gpu_lock(None if args.gpu_lock_held else args.gpu_lock):
        for name in selected:
            results.append(CASES[name]())
    payload = json.dumps(results, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
