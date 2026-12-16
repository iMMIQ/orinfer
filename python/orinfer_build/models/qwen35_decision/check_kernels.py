"""SM87 GPU numerical verification for Qwen3.5 decision kernels and non-causal GQA."""

import math
import torch
import torch.nn.functional as F

from kernels.cuda.model import decision as dec
from kernels.cuda.vision import encoder as ve
from orinfer_build.compiler.compile import primitive


def _check(name, actual, expected, atol, rtol=1e-2):
    diff = (actual.float() - expected.float()).abs()
    max_abs = float(diff.max().item())
    if not torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: max_abs={max_abs:.6f} exceeded atol={atol}, rtol={rtol}")
    print(f"PASS {name}: max_abs={max_abs:.6e}", flush=True)


def main():
    torch.manual_seed(2026)
    device = "cuda"
    m = 37
    cap = 128
    h = 2560
    qh, kvh, dim, rdim = 16, 4, 256, 64
    classes = 255

    # 1. prepare_decision
    step = torch.full((1,), 99, dtype=torch.int32, device=device)
    positions = torch.full((m,), -1, dtype=torch.int32, device=device)
    length = torch.zeros((1,), dtype=torch.int32, device=device)
    seg_len = torch.zeros((1,), dtype=torch.int32, device=device)
    last_idx = torch.zeros((1,), dtype=torch.int32, device=device)
    residual = torch.ones((m, h), dtype=torch.float32, device=device)
    primitive(dec.prepare_decision, cap, h)(step, positions, length, seg_len, last_idx, residual)
    assert (
        step.item() == 0 and length.item() == m and seg_len.item() == m and last_idx.item() == m - 1
    )
    assert torch.equal(positions, torch.arange(m, dtype=torch.int32, device=device))
    assert float(residual.abs().max().item()) == 0.0
    print("PASS prepare_decision", flush=True)

    # 2. full_prepare_mrope_fp16
    qwidth = qh * dim * 2
    kvwidth = kvh * dim
    fullx = torch.randn((m, qwidth + 2 * kvwidth), dtype=torch.float16, device=device) * 0.5
    wq = torch.randn((dim,), dtype=torch.float16, device=device) * 0.2
    wk = torch.randn((dim,), dtype=torch.float16, device=device) * 0.2
    freq = 1.0 / (
        10000000.0 ** (torch.arange(0, rdim, 2, dtype=torch.float32, device=device) / rdim)
    )
    angles = torch.arange(cap, dtype=torch.float32, device=device)[:, None] * freq[None]
    cache = torch.cat([angles.cos(), angles.sin()], dim=-1).to(torch.float16)
    mrope = torch.randint(0, cap, (cap, 3), dtype=torch.int32, device=device)
    fq = torch.empty((m, qh * dim), dtype=torch.float16, device=device)
    fg = torch.empty((m, qh * dim), dtype=torch.float16, device=device)
    fk = torch.empty((m, kvwidth), dtype=torch.float16, device=device)
    fv = torch.empty((m, kvwidth), dtype=torch.float16, device=device)
    primitive(
        dec.full_prepare_mrope_fp16,
        cap,
        (11, 11, 10),
        max_position=cap,
        query_heads=qh,
        kv_heads=kvh,
        dimension=dim,
        rotary_dim=rdim,
        gated=True,
        zero_centered=True,
    )(fullx, wq, wk, cache, mrope, fq, fg, fk, fv)

    # PyTorch reference for Q/Gate/K/V + zero-centered RMSNorm + interleaved MRoPE
    q_gate = fullx[:, :qwidth].view(m, qh, 2, dim)
    ref_q = q_gate[:, :, 0, :].float()
    ref_g = q_gate[:, :, 1, :].reshape(m, qh * dim)
    ref_k = fullx[:, qwidth : qwidth + kvwidth].view(m, kvh, dim).float()
    ref_v = fullx[:, qwidth + kvwidth :]
    ref_q = (
        ref_q * torch.rsqrt(ref_q.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + wq.float())
    ).to(torch.float16)
    ref_k = (
        ref_k * torch.rsqrt(ref_k.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + wk.float())
    ).to(torch.float16)
    section = (11, 11, 10)
    cos = torch.empty((m, rdim // 2), dtype=torch.float16, device=device)
    sin = torch.empty((m, rdim // 2), dtype=torch.float16, device=device)
    for idx in range(rdim // 2):
        axis = (
            1
            if (idx % 3 == 1 and idx < section[1] * 3)
            else (2 if (idx % 3 == 2 and idx < section[2] * 3) else 0)
        )
        pos = mrope[:m, axis].long()
        cos[:, idx] = cache[pos, idx]
        sin[:, idx] = cache[pos, idx + rdim // 2]

    def apply_rope(t):
        out = t.clone()
        x1 = t[:, :, : rdim // 2].float()
        x2 = t[:, :, rdim // 2 : rdim].float()
        c = cos[:, None, :].float()
        s = sin[:, None, :].float()
        out[:, :, : rdim // 2] = (
            (x1 * c).to(torch.float16).float() - (x2 * s).to(torch.float16).float()
        ).to(torch.float16)
        out[:, :, rdim // 2 : rdim] = (
            (x2 * c).to(torch.float16).float() + (x1 * s).to(torch.float16).float()
        ).to(torch.float16)
        return out

    ref_q = apply_rope(ref_q).reshape(m, qh * dim)
    ref_k = apply_rope(ref_k).reshape(m, kvwidth)
    _check("full_prepare_mrope_fp16.Q", fq, ref_q, atol=2e-3)
    _check("full_prepare_mrope_fp16.Gate", fg, ref_g, atol=0.0)
    _check("full_prepare_mrope_fp16.K", fk, ref_k, atol=2e-3)
    _check("full_prepare_mrope_fp16.V", fv, ref_v, atol=0.0)

    # 3. Non-causal GQA attention via unmodified encoder.attention (dim=256, kv_heads=4)
    att_out = torch.empty((m, qh * dim), dtype=torch.float16, device=device)
    primitive(
        ve.attention,
        qh * dim,
        qh,
        bm=16,
        bn=32,
        kv_heads=kvh,
        causal=False,
        segmented=False,
        head_group=qh // kvh,
        stages=0,
        base2=True,
        full_row=True,
    )(fq, fk, fv, length, att_out)
    q_pt = fq.view(m, qh, dim).transpose(0, 1).unsqueeze(0).float()
    k_pt = (
        fk.view(m, kvh, dim)
        .repeat_interleave(qh // kvh, dim=1)
        .transpose(0, 1)
        .unsqueeze(0)
        .float()
    )
    v_pt = (
        fv.view(m, kvh, dim)
        .repeat_interleave(qh // kvh, dim=1)
        .transpose(0, 1)
        .unsqueeze(0)
        .float()
    )
    ref_att = (
        F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=False)[0]
        .transpose(0, 1)
        .reshape(m, qh * dim)
    )
    _check("noncausal_gqa_attention", att_out, ref_att, atol=4e-3)

    # 4. apply_sigmoid_gate
    gated_out = torch.empty_like(att_out)
    primitive(dec.apply_sigmoid_gate, cap, qh * dim)(att_out, fg, gated_out)
    ref_gated = (att_out.float() * torch.sigmoid(fg.float()).to(torch.float16).float()).to(
        torch.float16
    )
    _check("apply_sigmoid_gate", gated_out, ref_gated, atol=1e-3)

    # 5. gdn_gated_norm
    hv = 32
    gx = torch.randn((m, hv, 128), dtype=torch.float16, device=device)
    gz = torch.randn((m, hv, 128), dtype=torch.float16, device=device)
    gw = torch.randn((128,), dtype=torch.float16, device=device)
    gy = torch.empty_like(gx)
    primitive(dec.gdn_gated_norm, heads=hv, gate="silu")(gx, gz, gw, gy)
    rstd = torch.rsqrt(gx.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ref_gy = ((gx.float() * rstd) * gw.float() * F.silu(gz.float())).to(torch.float16)
    _check("gdn_gated_norm", gy, ref_gy, atol=2e-3)

    # 6. last_norm_fp32 + readout_head
    hidden = torch.randn((cap, h), dtype=torch.float16, device=device)
    res = torch.randn((cap, h), dtype=torch.float32, device=device) * 0.2
    nw = torch.randn((h,), dtype=torch.float16, device=device) * 0.2
    head_h = torch.empty((1, h), dtype=torch.float32, device=device)
    primitive(dec.last_norm_fp32, cap, h, zero_centered=True)(hidden, res, last_idx, nw, head_h)
    row_sum = hidden[m - 1].float() + res[m - 1]
    ref_head = (row_sum * torch.rsqrt(row_sum.pow(2).mean() + 1e-6) * (nw.float() + 1.0)).unsqueeze(
        0
    )
    _check("last_norm_fp32", head_h, ref_head, atol=1e-4)

    rw = torch.randn((classes, h), dtype=torch.float32, device=device) * (1.0 / math.sqrt(h))
    logits = torch.empty((classes,), dtype=torch.float32, device=device)
    primitive(dec.readout_head, h, classes)(head_h, rw, logits)
    ref_logits = (head_h @ rw.T).squeeze(0)
    _check("readout_head", logits, ref_logits, atol=1e-4)
    print("ALL DECISION KERNELS PASSED", flush=True)


if __name__ == "__main__":
    main()
