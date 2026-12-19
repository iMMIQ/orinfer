"""Numerical and changed-input CUDA Graph verification for WeMM-Embedding-2B kernels."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from orinfer_build.common.files import write_json
from orinfer_build.compiler.cuda.common import configure
from orinfer_build.quantization.vq import rotate


def _quant_a8_ref(x_np):
    sc = np.maximum(np.abs(x_np).max(axis=1) / 127.0, 2**-24).astype(np.float16)
    sc = np.where(np.abs(x_np).max(axis=1) > 0, sc, np.float16(1.0))
    q = np.rint(x_np / sc.astype(np.float32)[:, None]).clip(-127, 127).astype(np.int8)
    return q, sc


def run_checks():
    from kernels.cuda.model.wemm_embed import (
        gdn_gated_norm_rotate_a8,
        last_norm_l2_fp32_packed,
        sigmoid_gate_rotate_a8,
        special_token_overlay,
    )

    configure()
    rng = np.random.default_rng(20261002)
    signs = rng.choice(np.array([-1, 1], np.int8), 2048)
    signs_t = torch.from_numpy(signs).cuda()
    report = {}

    # 1. gdn_gated_norm_rotate_a8 (rows = 1, 7, 32, 65) + CUDA Graph changed-input replay
    k_gdn = gdn_gated_norm_rotate_a8(heads=16, threads=256, gate="silu")
    max_scale_err, max_code_diff = 0.0, 0
    for rows in (1, 7, 32, 65):
        x = torch.randn((rows, 16, 128), device="cuda", dtype=torch.float16)
        z = torch.randn((rows, 16, 128), device="cuda", dtype=torch.float16)
        w = torch.randn((128,), device="cuda", dtype=torch.float16) * 0.5 + 1.0
        q = torch.empty((rows, 2048), device="cuda", dtype=torch.int8)
        s = torch.empty((rows,), device="cuda", dtype=torch.float16)
        k_gdn(x, z, w, signs_t, q, s)
        # Reference
        xf = x.float()
        zf = z.float()
        wf = w.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
        gated = (xf * rstd * wf * F.silu(zf)).half().float().reshape(rows, 2048).cpu().numpy()
        rot = rotate(gated, signs).astype(np.float16).astype(np.float32)
        q_ref, s_ref = _quant_a8_ref(rot)
        max_scale_err = max(max_scale_err, float(np.max(np.abs(s.cpu().numpy() - s_ref))))
        max_code_diff = max(
            max_code_diff,
            int(np.max(np.abs(q.cpu().numpy().astype(np.int32) - q_ref.astype(np.int32)))),
        )
    assert max_scale_err < 1e-3 and max_code_diff <= 1, (max_scale_err, max_code_diff)
    report["gdn_gated_norm_rotate_a8"] = dict(
        max_scale_err=max_scale_err, max_code_diff=max_code_diff
    )

    # 2. sigmoid_gate_rotate_a8
    k_sig = sigmoid_gate_rotate_a8(width=2048, threads=256)
    max_scale_err, max_code_diff = 0.0, 0
    for rows in (1, 13, 64):
        x = torch.randn((rows, 2048), device="cuda", dtype=torch.float16)
        g = torch.randn((rows, 2048), device="cuda", dtype=torch.float16)
        q = torch.empty((rows, 2048), device="cuda", dtype=torch.int8)
        s = torch.empty((rows,), device="cuda", dtype=torch.float16)
        k_sig(x, g, signs_t, q, s)
        gated = (x.float() * torch.sigmoid(g.float()).half().float()).half().float().cpu().numpy()
        rot = rotate(gated, signs).astype(np.float16).astype(np.float32)
        q_ref, s_ref = _quant_a8_ref(rot)
        max_scale_err = max(max_scale_err, float(np.max(np.abs(s.cpu().numpy() - s_ref))))
        max_code_diff = max(
            max_code_diff,
            int(np.max(np.abs(q.cpu().numpy().astype(np.int32) - q_ref.astype(np.int32)))),
        )
    assert max_scale_err < 1e-3 and max_code_diff <= 1, (max_scale_err, max_code_diff)
    report["sigmoid_gate_rotate_a8"] = dict(
        max_scale_err=max_scale_err, max_code_diff=max_code_diff
    )

    # 3. special_token_overlay + changed-input CUDA Graph replay
    k_ov = special_token_overlay(hidden=2048, num_special=7, threads=256)
    sp_ids = torch.tensor(
        [248077, 248045, 248046, 248053, 248054, 248056, 248057], device="cuda", dtype=torch.int32
    )
    sp_w = torch.randn((7, 2048), device="cuda", dtype=torch.float16)
    ids = torch.tensor(
        [248045, 100, 200, 248056, 248077, 42, 248046, 248077], device="cuda", dtype=torch.int32
    )
    hid = torch.randn((8, 2048), device="cuda", dtype=torch.float16)
    orig_hid = hid.clone()
    k_ov(ids, sp_ids, sp_w, hid)
    assert torch.equal(hid[0], sp_w[1])
    assert torch.equal(hid[1], orig_hid[1])
    assert torch.equal(hid[3], sp_w[5])
    assert torch.equal(hid[4], sp_w[0])
    assert torch.equal(hid[7], sp_w[0])
    # Changed-input CUDA Graph replay
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        k_ov(ids, sp_ids, sp_w, hid)
    ids.copy_(torch.tensor([1, 248077, 2, 3, 4, 248053, 6, 7], device="cuda", dtype=torch.int32))
    hid.copy_(orig_hid)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(hid[0], orig_hid[0])
    assert torch.equal(hid[1], sp_w[0])
    assert torch.equal(hid[5], sp_w[3])
    report["special_token_overlay"] = dict(exact=True, graph_replay=True)

    # 4. last_norm_l2_fp32_packed
    k_l2 = last_norm_l2_fp32_packed(capacity=128, hidden=2048, max_sequences=16, threads=256)
    x = torch.randn((128, 2048), device="cuda", dtype=torch.float16)
    r = torch.randn((128, 2048), device="cuda", dtype=torch.float32)
    segs = torch.zeros((16, 2), device="cuda", dtype=torch.int32)
    segs[0] = torch.tensor([0, 17])
    segs[1] = torch.tensor([32, 89])
    segs[2] = torch.tensor([96, 128])
    cnt = torch.tensor([3], device="cuda", dtype=torch.int32)
    w = torch.randn((2048,), device="cuda", dtype=torch.float16) * 0.2
    y = torch.empty((16, 2048), device="cuda", dtype=torch.float32)
    k_l2(x, r, segs, cnt, w, y)
    max_l2_err = 0.0
    for s_idx, end_row in enumerate([16, 88, 127]):
        v = x[end_row].float() + r[end_row].float()
        rstd = torch.rsqrt(v.square().mean() + 1e-6)
        nrm = v * rstd * (w.float() + 1.0)
        ref = F.normalize(nrm, dim=-1)
        max_l2_err = max(max_l2_err, float((y[s_idx] - ref).abs().max()))
    assert max_l2_err < 1e-5, max_l2_err
    report["last_norm_l2_fp32_packed"] = dict(max_abs_err=max_l2_err)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rep = run_checks()
    write_json(args.output / "report.json", rep)
    print("PASS wemm_embed kernels:", rep, flush=True)


if __name__ == "__main__":
    main()
