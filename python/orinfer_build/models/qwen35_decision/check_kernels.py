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

    # 7. Fused gdn_gated_norm_a8 vs separate gdn_gated_norm + op30 a8_compile
    from kernels.cuda.operators.op30_activation_quantization import _compile as a8_compile

    ref_a8 = torch.empty((m, hv * 128), dtype=torch.int8, device=device)
    ref_as = torch.empty((m, 1), dtype=torch.float16, device=device)
    unused_mask = torch.zeros((hv * 128,), dtype=torch.uint8, device=device)
    primitive(a8_compile, hv * 128, hv * 128, False, False, 256)(
        gy.view(m, hv * 128), unused_mask, ref_a8, ref_as
    )
    fused_a8 = torch.empty((m, hv * 128), dtype=torch.int8, device=device)
    fused_as = torch.empty((m,), dtype=torch.float16, device=device)
    primitive(dec.gdn_gated_norm_a8, heads=hv, threads=256, gate="silu")(
        gx, gz, gw, fused_a8, fused_as
    )
    _check("gdn_gated_norm_a8.S", fused_as, ref_as.squeeze(-1), atol=1e-3, rtol=1e-3)
    max_q_diff = int((fused_a8.int() - ref_a8.int()).abs().max().item())
    if max_q_diff > 1:
        raise AssertionError(f"gdn_gated_norm_a8.Q max_diff={max_q_diff} > 1")
    print(f"PASS gdn_gated_norm_a8.Q: max_int_diff={max_q_diff}", flush=True)

    # 8. Fused sigmoid_gate_a8 vs separate apply_sigmoid_gate + a8_compile
    ref_sg_a8 = torch.empty((m, qh * dim), dtype=torch.int8, device=device)
    ref_sg_as = torch.empty((m, 1), dtype=torch.float16, device=device)
    primitive(a8_compile, qh * dim, qh * dim, False, False, 256)(
        gated_out, unused_mask, ref_sg_a8, ref_sg_as
    )
    fused_sg_a8 = torch.empty((m, qh * dim), dtype=torch.int8, device=device)
    fused_sg_as = torch.empty((m,), dtype=torch.float16, device=device)
    primitive(dec.sigmoid_gate_a8, width=qh * dim, threads=256)(
        att_out, fg, fused_sg_a8, fused_sg_as
    )
    _check("sigmoid_gate_a8.S", fused_sg_as, ref_sg_as.squeeze(-1), atol=0.0, rtol=0.0)
    if not torch.equal(fused_sg_a8, ref_sg_a8):
        diff_q = int((fused_sg_a8.int() - ref_sg_a8.int()).abs().max().item())
        raise AssertionError(f"sigmoid_gate_a8.Q not bit-exact: max_diff={diff_q}")
    print("PASS sigmoid_gate_a8: bit-exact", flush=True)

    # 9. Packed multi-sequence GDN conv + chunkwise GDN + isolation + prefix/suffix split parity
    from kernels.cuda.model import gdn_chunk
    from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep

    hk = 16
    qkv_dim = (2 * hk + hv) * 128
    # Two sequences of odd lengths sharing prefix P=37: seq0 = P+29 = 66, seq1 = P+45 = 82
    p_len, s0_len, s1_len = 37, 29, 45
    l0, l1 = p_len + s0_len, p_len + s1_len  # 66, 82
    pad0 = ((l0 + 31) // 32) * 32  # 96
    pad1 = ((l1 + 31) // 32) * 32  # 96
    total_rows = pad0 + pad1  # 192
    pack_cap = 256
    max_seqs = 16

    x_prefix = torch.randn((p_len, qkv_dim), dtype=torch.float16, device=device) * 0.25
    x_s0 = torch.randn((s0_len, qkv_dim), dtype=torch.float16, device=device) * 0.25
    x_s1 = torch.randn((s1_len, qkv_dim), dtype=torch.float16, device=device) * 0.25
    x_seq0 = torch.cat([x_prefix, x_s0], dim=0)
    x_seq1 = torch.cat([x_prefix, x_s1], dim=0)
    conv_w = torch.randn((qkv_dim, 4), dtype=torch.float16, device=device) * 0.25
    g_prefix = -torch.rand((p_len, hv), dtype=torch.float32, device=device) * 0.3
    g_s0 = -torch.rand((s0_len, hv), dtype=torch.float32, device=device) * 0.3
    g_s1 = -torch.rand((s1_len, hv), dtype=torch.float32, device=device) * 0.3
    b_prefix = torch.rand((p_len, hv), dtype=torch.float32, device=device) * 0.4 + 0.1
    b_s0 = torch.rand((s0_len, hv), dtype=torch.float32, device=device) * 0.4 + 0.1
    b_s1 = torch.rand((s1_len, hv), dtype=torch.float32, device=device) * 0.4 + 0.1

    def run_single_gdn(x_one, g_one, b_one):
        ll = x_one.shape[0]
        nc = (ll + 31) // 32
        hi = torch.zeros((1, 3, qkv_dim), dtype=torch.float16, device=device)
        ho = torch.empty_like(hi)
        lens = torch.tensor([ll], dtype=torch.int32, device=device)
        pos = torch.tensor([0], dtype=torch.int32, device=device)
        pos_out = torch.empty_like(pos)
        qq = torch.empty((hk, ll, 128), dtype=torch.float16, device=device)
        kk = torch.empty((hk, ll, 128), dtype=torch.float16, device=device)
        vv = torch.empty((hv, ll, 128), dtype=torch.float16, device=device)
        primitive(
            gdn_conv_prep,
            1,
            pack_cap,
            tile_tokens=16,
            dynamic_tokens=True,
            key_heads=hk,
            value_heads=hv,
        )(
            x_one.unsqueeze(0),
            conv_w,
            hi,
            lens,
            pos,
            qq.unsqueeze(0),
            kk.unsqueeze(0),
            vv.unsqueeze(0),
            ho,
            pos_out,
        )
        gw_buf = torch.empty((hv, nc, 32, 128), dtype=torch.float16, device=device)
        gu_buf = torch.empty((hv, nc, 32, 128), dtype=torch.float16, device=device)
        gd_buf = torch.empty((hv, nc, 32, 32), dtype=torch.float16, device=device)
        gg_buf = torch.empty((hv, nc, 32, 2), dtype=torch.float32, device=device)
        st = torch.zeros((hv, 128, 128), dtype=torch.float32, device=device)
        yy = torch.empty((ll, hv * 128), dtype=torch.float16, device=device)
        primitive(gdn_chunk.prepare, pack_cap, HK=hk, HV=hv, C=32, dynamic_rows=True)(
            qq, kk, vv, g_one, b_one, gw_buf, gu_buf, gd_buf, gg_buf, ll
        )
        primitive(gdn_chunk.recurrent, pack_cap, HK=hk, HV=hv, C=32, BV=32, dynamic_rows=True)(
            qq, kk, gw_buf, gu_buf, gd_buf, gg_buf, st, yy, ll
        )
        return yy

    ref_y0 = run_single_gdn(x_seq0, torch.cat([g_prefix, g_s0]), torch.cat([b_prefix, b_s0]))
    ref_y1 = run_single_gdn(x_seq1, torch.cat([g_prefix, g_s1]), torch.cat([b_prefix, b_s1]))

    # Now run packed multi-sequence zero-state path
    x_pack = torch.zeros((total_rows, qkv_dim), dtype=torch.float16, device=device)
    x_pack[:l0] = x_seq0
    x_pack[pad0 : pad0 + l1] = x_seq1
    g_pack = torch.zeros((total_rows, hv), dtype=torch.float32, device=device)
    g_pack[:l0] = torch.cat([g_prefix, g_s0])
    g_pack[pad0 : pad0 + l1] = torch.cat([g_prefix, g_s1])
    b_pack = torch.zeros((total_rows, hv), dtype=torch.float32, device=device)
    b_pack[:l0] = torch.cat([b_prefix, b_s0])
    b_pack[pad0 : pad0 + l1] = torch.cat([b_prefix, b_s1])
    ranges = torch.zeros((total_rows, 2), dtype=torch.int32, device=device)
    ranges[:pad0, 0] = 0
    ranges[:pad0, 1] = l0
    ranges[pad0:, 0] = pad0
    ranges[pad0:, 1] = pad0 + l1
    segments = torch.zeros((max_seqs, 2), dtype=torch.int32, device=device)
    segments[0] = torch.tensor([0, l0], dtype=torch.int32)
    segments[1] = torch.tensor([pad0, pad0 + l1], dtype=torch.int32)
    count = torch.tensor([2], dtype=torch.int32, device=device)

    qp = torch.empty((hk, total_rows, 128), dtype=torch.float16, device=device)
    kp = torch.empty((hk, total_rows, 128), dtype=torch.float16, device=device)
    vp = torch.empty((hv, total_rows, 128), dtype=torch.float16, device=device)
    primitive(
        dec.gdn_conv_prep_packed, key_heads=hk, value_heads=hv, tile_tokens=16, history_mode="none"
    )(x_pack, conv_w, ranges, qp, kp, vp)
    nc_pack = total_rows // 32
    wp = torch.empty((hv, nc_pack, 32, 128), dtype=torch.float16, device=device)
    up = torch.empty((hv, nc_pack, 32, 128), dtype=torch.float16, device=device)
    dp = torch.empty((hv, nc_pack, 32, 32), dtype=torch.float16, device=device)
    gp = torch.empty((hv, nc_pack, 32, 2), dtype=torch.float32, device=device)
    yp = torch.empty((total_rows, hv * 128), dtype=torch.float16, device=device)
    primitive(dec.gdn_chunk_prepare_packed, pack_cap, HK=hk, HV=hv, C=32, dynamic_rows=True)(
        qp, kp, vp, g_pack, b_pack, ranges, wp, up, dp, gp, total_rows
    )
    primitive(
        dec.gdn_chunk_recurrent_packed,
        pack_cap,
        HK=hk,
        HV=hv,
        C=32,
        BV=32,
        max_sequences=max_seqs,
        state_mode="zero",
        dynamic_rows=True,
    )(qp, kp, wp, up, dp, gp, ranges, yp, total_rows)
    _check("packed_gdn.seq0", yp[:l0], ref_y0, atol=1e-4, rtol=1e-4)
    _check("packed_gdn.seq1", yp[pad0 : pad0 + l1], ref_y1, atol=1e-4, rtol=1e-4)

    # Now test prefix ("out"/"write") + suffix ("in"/"read") split vs exact full sequences!
    p_pad = ((p_len + 31) // 32) * 32  # 64
    xp = torch.zeros((p_pad, qkv_dim), dtype=torch.float16, device=device)
    xp[:p_len] = x_prefix
    gp_in = torch.zeros((p_pad, hv), dtype=torch.float32, device=device)
    gp_in[:p_len] = g_prefix
    bp_in = torch.zeros((p_pad, hv), dtype=torch.float32, device=device)
    bp_in[:p_len] = b_prefix
    pranges = torch.zeros((p_pad, 2), dtype=torch.int32, device=device)
    pranges[:, 1] = p_len
    psegs = torch.zeros((max_seqs, 2), dtype=torch.int32, device=device)
    psegs[0] = torch.tensor([0, p_len], dtype=torch.int32)
    ho_pref = torch.empty((3, qkv_dim), dtype=torch.float16, device=device)
    st_pref = torch.empty((hv, 128, 128), dtype=torch.float32, device=device)
    q_pr = torch.empty((hk, p_pad, 128), dtype=torch.float16, device=device)
    k_pr = torch.empty((hk, p_pad, 128), dtype=torch.float16, device=device)
    v_pr = torch.empty((hv, p_pad, 128), dtype=torch.float16, device=device)
    primitive(
        dec.gdn_conv_prep_packed, key_heads=hk, value_heads=hv, tile_tokens=16, history_mode="out"
    )(xp, conv_w, pranges, q_pr, k_pr, v_pr, ho_pref)
    nc_pr = p_pad // 32
    w_pr = torch.empty((hv, nc_pr, 32, 128), dtype=torch.float16, device=device)
    u_pr = torch.empty((hv, nc_pr, 32, 128), dtype=torch.float16, device=device)
    d_pr = torch.empty((hv, nc_pr, 32, 32), dtype=torch.float16, device=device)
    g_pr = torch.empty((hv, nc_pr, 32, 2), dtype=torch.float32, device=device)
    y_pr = torch.empty((p_pad, hv * 128), dtype=torch.float16, device=device)
    primitive(dec.gdn_chunk_prepare_packed, pack_cap, HK=hk, HV=hv, C=32, dynamic_rows=True)(
        q_pr, k_pr, v_pr, gp_in, bp_in, pranges, w_pr, u_pr, d_pr, g_pr, p_pad
    )
    primitive(
        dec.gdn_chunk_recurrent_packed,
        pack_cap,
        HK=hk,
        HV=hv,
        C=32,
        BV=32,
        max_sequences=max_seqs,
        state_mode="write",
        dynamic_rows=True,
    )(q_pr, k_pr, w_pr, u_pr, d_pr, g_pr, pranges, st_pref, y_pr, p_pad)
    _check("prefix_split.prefix", y_pr[:p_len], ref_y0[:p_len], atol=1e-4, rtol=1e-4)

    # Run suffixes in parallel reading ho_pref & st_pref
    s0_pad = ((s0_len + 31) // 32) * 32  # 32
    s1_pad = ((s1_len + 31) // 32) * 32  # 64
    s_tot = s0_pad + s1_pad  # 96
    xs = torch.zeros((s_tot, qkv_dim), dtype=torch.float16, device=device)
    xs[:s0_len] = x_s0
    xs[s0_pad : s0_pad + s1_len] = x_s1
    gs_in = torch.zeros((s_tot, hv), dtype=torch.float32, device=device)
    gs_in[:s0_len] = g_s0
    gs_in[s0_pad : s0_pad + s1_len] = g_s1
    bs_in = torch.zeros((s_tot, hv), dtype=torch.float32, device=device)
    bs_in[:s0_len] = b_s0
    bs_in[s0_pad : s0_pad + s1_len] = b_s1
    sranges = torch.zeros((s_tot, 2), dtype=torch.int32, device=device)
    sranges[:s0_pad, 1] = s0_len
    sranges[s0_pad:, 0] = s0_pad
    sranges[s0_pad:, 1] = s0_pad + s1_len
    ssegs = torch.zeros((max_seqs, 2), dtype=torch.int32, device=device)
    ssegs[0] = torch.tensor([0, s0_len], dtype=torch.int32)
    ssegs[1] = torch.tensor([s0_pad, s0_pad + s1_len], dtype=torch.int32)
    q_su = torch.empty((hk, s_tot, 128), dtype=torch.float16, device=device)
    k_su = torch.empty((hk, s_tot, 128), dtype=torch.float16, device=device)
    v_su = torch.empty((hv, s_tot, 128), dtype=torch.float16, device=device)
    primitive(
        dec.gdn_conv_prep_packed, key_heads=hk, value_heads=hv, tile_tokens=16, history_mode="in"
    )(xs, conv_w, ho_pref, sranges, q_su, k_su, v_su)
    nc_su = s_tot // 32
    w_su = torch.empty((hv, nc_su, 32, 128), dtype=torch.float16, device=device)
    u_su = torch.empty((hv, nc_su, 32, 128), dtype=torch.float16, device=device)
    d_su = torch.empty((hv, nc_su, 32, 32), dtype=torch.float16, device=device)
    g_su = torch.empty((hv, nc_su, 32, 2), dtype=torch.float32, device=device)
    y_su = torch.empty((s_tot, hv * 128), dtype=torch.float16, device=device)
    primitive(dec.gdn_chunk_prepare_packed, pack_cap, HK=hk, HV=hv, C=32, dynamic_rows=True)(
        q_su, k_su, v_su, gs_in, bs_in, sranges, w_su, u_su, d_su, g_su, s_tot
    )
    primitive(
        dec.gdn_chunk_recurrent_packed,
        pack_cap,
        HK=hk,
        HV=hv,
        C=32,
        BV=32,
        max_sequences=max_seqs,
        state_mode="read",
        dynamic_rows=True,
    )(q_su, k_su, w_su, u_su, d_su, g_su, sranges, st_pref, y_su, s_tot)
    # Chunk boundary at P=37 shifts chunk alignment vs continuous sequence (FP16 WY rounding ~1e-2)
    _check("prefix_split.suffix0", y_su[:s0_len], ref_y0[p_len:], atol=2e-2, rtol=2e-2)
    _check(
        "prefix_split.suffix1", y_su[s0_pad : s0_pad + s1_len], ref_y1[p_len:], atol=2e-2, rtol=2e-2
    )

    # 10. Packed segmented non-causal GQA attention with stages=1
    fq_p = torch.randn((total_rows, qh * dim), dtype=torch.float16, device=device) * 0.25
    fk_p = torch.randn((total_rows, kvh * dim), dtype=torch.float16, device=device) * 0.25
    fv_p = torch.randn((total_rows, kvh * dim), dtype=torch.float16, device=device) * 0.25
    att_p = torch.empty_like(fq_p)
    primitive(
        ve.attention,
        qh * dim,
        qh,
        bm=16,
        bn=32,
        kv_heads=kvh,
        causal=False,
        segmented=True,
        head_group=qh // kvh,
        stages=1,
        base2=True,
        full_row=True,
    )(fq_p, fk_p, fv_p, ranges, att_p)
    for seg_i, (st_r, en_r) in enumerate([(0, l0), (pad0, pad0 + l1)]):
        ll = en_r - st_r
        q1 = fq_p[st_r:en_r].view(ll, qh, dim).transpose(0, 1).unsqueeze(0).float()
        k1 = (
            fk_p[st_r:en_r]
            .view(ll, kvh, dim)
            .repeat_interleave(qh // kvh, dim=1)
            .transpose(0, 1)
            .unsqueeze(0)
            .float()
        )
        v1 = (
            fv_p[st_r:en_r]
            .view(ll, kvh, dim)
            .repeat_interleave(qh // kvh, dim=1)
            .transpose(0, 1)
            .unsqueeze(0)
            .float()
        )
        ref1 = (
            F.scaled_dot_product_attention(q1, k1, v1, is_causal=False)[0]
            .transpose(0, 1)
            .reshape(ll, qh * dim)
        )
        _check(f"segmented_noncausal_gqa_s1.seq{seg_i}", att_p[st_r:en_r], ref1, atol=4e-3)

    # 11. Packed final_norm + readout_head + merge_prefix_suffix
    h_buf = torch.randn((pack_cap, h), dtype=torch.float16, device=device) * 0.3
    r_buf = torch.randn((pack_cap, h), dtype=torch.float32, device=device) * 0.3
    hh_p = torch.empty((max_seqs, h), dtype=torch.float32, device=device)
    lg_p = torch.empty((max_seqs, classes), dtype=torch.float32, device=device)
    primitive(dec.last_norm_fp32_packed, pack_cap, h, max_sequences=max_seqs, zero_centered=True)(
        h_buf, r_buf, segments, count, nw, hh_p
    )
    primitive(dec.readout_head_packed, h, classes, max_sequences=max_seqs)(hh_p, rw, count, lg_p)
    for seq_i, end_r in enumerate([l0, pad0 + l1]):
        rs = h_buf[end_r - 1].float() + r_buf[end_r - 1]
        rh = rs * torch.rsqrt(rs.pow(2).mean() + 1e-6) * (nw.float() + 1.0)
        _check(f"packed_readout.seq{seq_i}", lg_p[seq_i], rh @ rw.T, atol=1e-4)

    # 11b. merge_prefix_suffix
    ph = torch.randn((pack_cap, h), dtype=torch.float16, device=device) * 0.2
    pr = torch.randn((pack_cap, h), dtype=torch.float32, device=device) * 0.2
    sh = torch.randn((pack_cap, h), dtype=torch.float16, device=device) * 0.2
    sr = torch.randn((pack_cap, h), dtype=torch.float32, device=device) * 0.2
    msrc = torch.full((total_rows,), -1_000_000_000, dtype=torch.int32, device=device)
    msrc[:p_len] = torch.arange(p_len, dtype=torch.int32, device=device)
    msrc[p_len:l0] = -1 - torch.arange(s0_len, dtype=torch.int32, device=device)
    msrc[pad0 : pad0 + p_len] = torch.arange(p_len, dtype=torch.int32, device=device)
    msrc[pad0 + p_len : pad0 + l1] = -1 - torch.arange(
        s0_pad, s0_pad + s1_len, dtype=torch.int32, device=device
    )
    mh_out = torch.empty((total_rows, h), dtype=torch.float16, device=device)
    mr_out = torch.empty((total_rows, h), dtype=torch.float32, device=device)
    primitive(dec.merge_prefix_suffix, pack_cap, h)(ph, pr, sh, sr, msrc, mh_out, mr_out)
    _check("merge_prefix_suffix.seq0_pref_h", mh_out[:p_len], ph[:p_len], atol=0.0, rtol=0.0)
    _check("merge_prefix_suffix.seq0_suff_r", mr_out[p_len:l0], sr[:s0_len], atol=0.0, rtol=0.0)
    _check(
        "merge_prefix_suffix.seq1_suff_h",
        mh_out[pad0 + p_len : pad0 + l1],
        sh[s0_pad : s0_pad + s1_len],
        atol=0.0,
        rtol=0.0,
    )
    _check(
        "merge_prefix_suffix.pad_zero",
        mh_out[l0:pad0],
        torch.zeros((pad0 - l0, h), dtype=torch.float16, device=device),
        atol=0.0,
        rtol=0.0,
    )

    # 12. int8_projection_swiz(split_n), int8_projection_swiz_bias, and e8p_q4.projection(split_n)
    from kernels.cuda.model.int8_projection import int8_projection_swiz, int8_projection_swiz_bias
    from kernels.cuda.model import e8p_q4

    a_t = torch.randint(-64, 64, (192, 256), dtype=torch.int8, device=device)
    w_t = torch.randint(-64, 64, (384, 256), dtype=torch.int8, device=device)
    ws_t = torch.rand((384,), dtype=torch.float16, device=device) * 0.05 + 0.01
    ts_t = torch.rand((192,), dtype=torch.float16, device=device) * 0.05 + 0.01
    o1 = torch.empty((192, 256), dtype=torch.float16, device=device)
    o2 = torch.empty((192, 128), dtype=torch.float16, device=device)
    primitive(
        int8_projection_swiz,
        256,
        384,
        256,
        block_m=64,
        block_n=128,
        block_k=128,
        stages=2,
        dynamic_rows=True,
        split_n=256,
    )(a_t, w_t, ws_t, ts_t, o1, o2, 192)
    ref_mm = (a_t.float() @ w_t.float().T) * ws_t.float()[None, :] * ts_t.float()[:, None]
    _check("int8_swiz_split.o1", o1, ref_mm[:, :256].half(), atol=1e-2)
    _check("int8_swiz_split.o2", o2, ref_mm[:, 256:].half(), atol=1e-2)

    bias_t = torch.randn((384,), dtype=torch.float16, device=device) * 0.1
    ob = torch.empty((192, 384), dtype=torch.float16, device=device)
    primitive(
        int8_projection_swiz_bias,
        256,
        384,
        256,
        activation="gelu_tanh",
        block_m=64,
        block_n=128,
        block_k=128,
        stages=2,
        dynamic_rows=True,
    )(a_t, w_t, ws_t, ts_t, bias_t, ob, 192)
    ref_b = F.gelu((ref_mm + bias_t.float()[None, :]).half().float(), approximate="tanh").half()
    _check("int8_swiz_bias.gelu_tanh", ob, ref_b, atol=2e-2)

    # e8p_q4.projection with split_n AND e8p_q4.unpack + int8_projection_swiz equivalence (packed_k=128)
    from orinfer_build.quantization.e8p import basis
    from orinfer_build.quantization.vq import e8p_selector_table

    book_t = torch.from_numpy(e8p_selector_table(basis()).copy()).to(device)
    wp_t = torch.randint(
        0, 1 << 30, (256 // 128, 384, 128 // 8), dtype=torch.int32, device=device
    ).view(torch.uint32)
    e_full = torch.empty((192, 384), dtype=torch.float16, device=device)
    e_o1 = torch.empty((192, 256), dtype=torch.float16, device=device)
    e_o2 = torch.empty((192, 128), dtype=torch.float16, device=device)
    primitive(
        e8p_q4.projection,
        256,
        384,
        256,
        block_m=64,
        block_n=128,
        block_k=128,
        stages=2,
        packed_k=128,
        dynamic_rows=True,
    )(a_t, wp_t, book_t, ws_t, ts_t, e_full, 192)
    primitive(
        e8p_q4.projection,
        256,
        384,
        256,
        block_m=64,
        block_n=128,
        block_k=128,
        stages=2,
        packed_k=128,
        dynamic_rows=True,
        split_n=256,
    )(a_t, wp_t, book_t, ws_t, ts_t, e_o1, e_o2, 192)
    _check("e8p_q4_split.o1", e_o1, e_full[:, :256], atol=0.0, rtol=0.0)
    _check("e8p_q4_split.o2", e_o2, e_full[:, 256:], atol=0.0, rtol=0.0)

    w_unpacked = torch.empty((384, 256 // 4), dtype=torch.uint32, device=device)
    primitive(e8p_q4.unpack, 384, 256, packed_k=128)(wp_t, book_t, w_unpacked)
    u_o1 = torch.empty((192, 256), dtype=torch.float16, device=device)
    u_o2 = torch.empty((192, 128), dtype=torch.float16, device=device)
    primitive(
        int8_projection_swiz,
        256,
        384,
        256,
        block_m=64,
        block_n=128,
        block_k=128,
        stages=2,
        dynamic_rows=True,
        split_n=256,
    )(a_t, w_unpacked.view(torch.int8), ws_t, ts_t, u_o1, u_o2, 192)
    _check("e8p_unpack_swiz_split.o1", u_o1, e_full[:, :256], atol=0.0, rtol=0.0)
    _check("e8p_unpack_swiz_split.o2", u_o2, e_full[:, 256:], atol=0.0, rtol=0.0)

    # 13. Zero-spill streamed SMEM swiglu_rotate_a8 vs rotate_activation_a8
    from kernels.cuda.model.rotation_a8 import rotate_activation_a8

    gu_t = torch.randn((96, 2 * 9216), dtype=torch.float16, device=device) * 0.4
    sg_t = torch.where(torch.rand((9216,), device=device) > 0.5, 1, -1).to(torch.int8)
    sq1, ss1 = (
        torch.empty((96, 9216), dtype=torch.int8, device=device),
        torch.empty((96, 1), dtype=torch.float16, device=device),
    )
    sq2, ss2 = torch.empty_like(sq1), torch.empty_like(ss1)
    primitive(rotate_activation_a8, pack_cap, 9216, swiglu=True, dynamic_rows=True, registers=True)(
        gu_t, sg_t, sq1, ss1, 96
    )
    primitive(dec.swiglu_rotate_a8, pack_cap, 9216, threads=256)(gu_t, sg_t, sq2, ss2)
    _check("swiglu_rotate_a8.S", ss2, ss1, atol=0.0, rtol=0.0)
    assert torch.equal(sq1, sq2), "swiglu_rotate_a8.Q mismatch"
    print("PASS swiglu_rotate_a8: bit-exact", flush=True)

    print("ALL DECISION KERNELS PASSED", flush=True)


if __name__ == "__main__":
    main()
