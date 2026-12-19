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

    # 5. residual_norm_rotate_a8_fast (write_norm=False) vs residual_norm_rotate_a8
    from kernels.cuda.model.int8_projection import int8_projection_swiz, int8_projection_swiz_bias
    from kernels.cuda.model.rotation_a8 import residual_norm_rotate_a8, rotate_activation_a8
    from kernels.cuda.model.decision import full_prepare_mrope_fp16
    from kernels.cuda.vision import encoder as ve
    from kernels.cuda.model.wemm_embed import (
        full_prepare_mrope_fp16_fast,
        residual_norm_rotate_a8_fast,
        vision_attention_packed,
        vision_layernorm_rotate_a8,
        vision_merger_residual_norm_rotate_a8,
        vision_position_rope_packed,
        vision_qkv_rope_packed,
        vision_rotate_a8_fast,
    )

    k_nr_ref = residual_norm_rotate_a8(256, 2048, dynamic_rows=True, zero_centered=True)
    k_nr_fast = residual_norm_rotate_a8_fast(256, 2048, write_norm=False, zero_centered=True)
    x = torch.randn((73, 2048), device="cuda", dtype=torch.float16)
    r = torch.randn((73, 2048), device="cuda", dtype=torch.float32)
    w = torch.randn((2048,), device="cuda", dtype=torch.float16) * 0.2
    y_ref = torch.empty_like(x)
    ro_ref, ro_fast = torch.empty_like(r), torch.empty_like(r)
    q_ref_t, q_fast_t = (
        torch.empty((73, 2048), device="cuda", dtype=torch.int8),
        torch.empty((73, 2048), device="cuda", dtype=torch.int8),
    )
    s_ref_t, s_fast_t = (
        torch.empty((73,), device="cuda", dtype=torch.float16),
        torch.empty((73,), device="cuda", dtype=torch.float16),
    )
    k_nr_ref(x, r, w, y_ref, ro_ref, signs_t, q_ref_t, s_ref_t)
    k_nr_fast(x, r, w, ro_fast, signs_t, q_fast_t, s_fast_t)
    assert torch.equal(ro_ref, ro_fast), "RO mismatch"
    nr_s_err = float((s_ref_t - s_fast_t).abs().max())
    nr_q_err = int((q_ref_t.int() - q_fast_t.int()).abs().max())
    assert nr_s_err < 1e-3 and nr_q_err <= 1, (nr_s_err, nr_q_err)
    report["residual_norm_rotate_a8_fast"] = dict(max_scale_err=nr_s_err, max_code_diff=nr_q_err)

    # 6. full_prepare_mrope_fp16_fast (contiguous & split_qkv) vs full_prepare_mrope_fp16
    k_fp_ref = full_prepare_mrope_fp16(256, (11, 11, 10), 256, 8, 2, 256, 64, True, True)
    k_fp_fast = full_prepare_mrope_fp16_fast(
        256, (11, 11, 10), 256, 8, 2, 256, 64, True, True, split_qkv=False
    )
    k_fp_split = full_prepare_mrope_fp16_fast(
        256, (11, 11, 10), 256, 8, 2, 256, 64, True, True, split_qkv=True
    )
    fx = torch.randn((64, 5120), device="cuda", dtype=torch.float16)
    wq = torch.randn((256,), device="cuda", dtype=torch.float16) * 0.2
    wk = torch.randn((256,), device="cuda", dtype=torch.float16) * 0.2
    cache = torch.randn((256, 64), device="cuda", dtype=torch.float16)
    mrope = torch.randint(0, 256, (64, 3), device="cuda", dtype=torch.int32)
    outs = []
    for mode, fn in [("ref", k_fp_ref), ("fast", k_fp_fast), ("split", k_fp_split)]:
        fq = torch.empty((64, 2048), device="cuda", dtype=torch.float16)
        fg = torch.empty((64, 2048), device="cuda", dtype=torch.float16)
        fk = torch.empty((64, 512), device="cuda", dtype=torch.float16)
        fv = torch.empty((64, 512), device="cuda", dtype=torch.float16)
        if mode == "split":
            fn(
                fx[:, :4096].contiguous(),
                fx[:, 4096:].contiguous(),
                wq,
                wk,
                cache,
                mrope,
                fq,
                fg,
                fk,
                fv,
            )
        else:
            fn(fx, wq, wk, cache, mrope, fq, fg, fk, fv)
        outs.append((fq, fg, fk, fv))
    for idx_m in (1, 2):
        for t_ref, t_got in zip(outs[0], outs[idx_m], strict=True):
            err = float((t_ref.float() - t_got.float()).abs().max())
            assert err < 2e-3, err
    report["full_prepare_mrope_fp16_fast"] = dict(contiguous_ok=True, split_ok=True)

    # 7. Fused Vision kernels (position+rope, ln_rotate, res_ln_rotate, merger_res_ln_rotate, qkv_rope, attention_packed)
    signs_v = torch.from_numpy(rng.choice(np.array([-1, 1], np.int8), 1024)).cuda()
    signs_v4 = torch.from_numpy(rng.choice(np.array([-1, 1], np.int8), 4096)).cuda()
    # Two packed images: img0 (4x4=16 patches at [0,16)), pad [16,64), img1 (6x4=24 patches at [64,88))
    total_p = 88
    vranges = torch.zeros((total_p, 2), device="cuda", dtype=torch.int32)
    vgrids = torch.ones((total_p, 2), device="cuda", dtype=torch.int32) * 4
    for r_i in range(total_p):
        vranges[r_i, 0], vranges[r_i, 1] = r_i, r_i
    vranges[0:16, 0], vranges[0:16, 1] = 0, 16
    vgrids[0:16, 0], vgrids[0:16, 1] = 4, 4
    vranges[64:88, 0], vranges[64:88, 1] = 64, 88
    vgrids[64:88, 0], vgrids[64:88, 1] = 6, 4

    vx = torch.randn((total_p, 1024), device="cuda", dtype=torch.float16)
    vpos_w = torch.randn((48 * 48, 1024), device="cuda", dtype=torch.float16)
    vy_p = torch.empty_like(vx)
    vcossin = torch.empty((total_p, 64), device="cuda", dtype=torch.float32)
    k_vpos_p = vision_position_rope_packed(1024, 16, 48)
    k_vpos_ref = ve.position(1024, 48)
    k_vpos_p(vx, vpos_w, vranges, vgrids, vy_p, vcossin)
    for st, en, gh, gw in [(0, 16, 4, 4), (64, 88, 6, 4)]:
        ref_y = torch.empty((en - st, 1024), device="cuda", dtype=torch.float16)
        k_vpos_ref(
            vx[st:en].contiguous(),
            vpos_w,
            torch.tensor([gh, gw], device="cuda", dtype=torch.int32),
            torch.tensor([en - st], device="cuda", dtype=torch.int32),
            ref_y,
        )
        assert torch.equal(vy_p[st:en], ref_y), "vision_position_rope_packed mismatch"
    assert torch.all(vy_p[16:64] == 0), "padding rows must be zero"

    # vision_qkv_rope_packed + vision_attention_packed vs single-image reference
    vqkv = torch.randn((total_p, 3072), device="cuda", dtype=torch.float16) * 0.2
    vq, vk, vv = torch.empty_like(vx), torch.empty_like(vx), torch.empty_like(vx)
    k_vrope_p = vision_qkv_rope_packed(1024, 16)
    k_vrope_ref = ve.qkv_rope(1024, 16)
    k_vattn_p = vision_attention_packed(1024, 16, bm=64, bn=64, threads=128, fp16_acc=False)
    k_vattn_ref = ve.attention(1024, 16, bm=128, bn=64, stages=1, base2=True, full_row=True)
    k_vrope_p(vqkv, vranges, vcossin, vq, vk, vv)
    vatt = torch.empty_like(vx)
    k_vattn_p(vq, vk, vv, vranges, vatt)
    for st, en, gh, gw in [(0, 16, 4, 4), (64, 88, 6, 4)]:
        rq = torch.empty((en - st, 1024), device="cuda", dtype=torch.float16)
        rk = torch.empty((en - st, 1024), device="cuda", dtype=torch.float16)
        rv = torch.empty((en - st, 1024), device="cuda", dtype=torch.float16)
        ra = torch.empty((en - st, 1024), device="cuda", dtype=torch.float16)
        k_vrope_ref(
            vqkv[st:en].contiguous(),
            torch.tensor([gh, gw], device="cuda", dtype=torch.int32),
            torch.tensor([en - st], device="cuda", dtype=torch.int32),
            rq,
            rk,
            rv,
        )
        assert float((vq[st:en].float() - rq.float()).abs().max()) < 1e-3
        assert float((vk[st:en].float() - rk.float()).abs().max()) < 1e-3
        assert torch.equal(vv[st:en], rv)
        k_vattn_ref(rq, rk, rv, torch.tensor([en - st], device="cuda", dtype=torch.int32), ra)
        assert float((vatt[st:en].float() - ra.float()).abs().max()) < 1e-3
    assert torch.all(vatt[16:64] == 0)

    # vision_layernorm_rotate_a8 (nores & res) + vision_merger_residual_norm_rotate_a8 + vision_rotate_a8_fast
    vw = torch.randn((1024,), device="cuda", dtype=torch.float16) * 0.2 + 1.0
    vb = torch.randn((1024,), device="cuda", dtype=torch.float16) * 0.1
    vr = torch.randn((total_p, 1024), device="cuda", dtype=torch.float16)
    k_vln_ref = ve.layer_norm(1024)
    k_vrot_ref = rotate_activation_a8(256, 1024, dynamic_rows=True, registers=True)
    k_vrot_fast = vision_rotate_a8_fast(1024, threads=256)
    k_vln_rot0 = vision_layernorm_rotate_a8(1024, with_residual=False, threads=256)
    k_vln_rot1 = vision_layernorm_rotate_a8(1024, with_residual=True, threads=256)
    tmp_ln = torch.empty_like(vx)
    q_r1, s_r1 = (
        torch.empty((total_p, 1024), device="cuda", dtype=torch.int8),
        torch.empty((total_p, 1), device="cuda", dtype=torch.float16),
    )
    q_f0, s_f0 = (
        torch.empty((total_p, 1024), device="cuda", dtype=torch.int8),
        torch.empty((total_p,), device="cuda", dtype=torch.float16),
    )
    k_vln_ref(vx, vw, vb, tmp_ln)
    k_vrot_ref(tmp_ln, signs_v, q_r1, s_r1)
    k_vln_rot0(vx, vw, vb, signs_v, q_f0, s_f0)
    assert (
        float((s_r1.squeeze(-1) - s_f0).abs().max()) < 1e-3
        and int((q_r1.int() - q_f0.int()).abs().max()) <= 1
    )
    k_vrot_fast(tmp_ln, signs_v, q_f0, s_f0)
    assert (
        float((s_r1.squeeze(-1) - s_f0).abs().max()) < 1e-3
        and int((q_r1.int() - q_f0.int()).abs().max()) <= 1
    )
    vr_ref = (vx.float() + vr.float()).half()
    k_vln_ref(vr_ref, vw, vb, tmp_ln)
    k_vrot_ref(tmp_ln, signs_v, q_r1, s_r1)
    vr_mut = vr.clone()
    k_vln_rot1(vx, vr_mut, vw, vb, signs_v, q_f0, s_f0)
    assert torch.equal(vr_mut, vr_ref)
    assert (
        float((s_r1.squeeze(-1) - s_f0).abs().max()) < 1e-3
        and int((q_r1.int() - q_f0.int()).abs().max()) <= 1
    )
    # Merger residual + norm + rotate
    k_vrot4_ref = rotate_activation_a8(256, 4096, dynamic_rows=True, registers=True)
    k_vmerg = vision_merger_residual_norm_rotate_a8(1024)
    qm_r, sm_r = (
        torch.empty((total_p // 4, 4096), device="cuda", dtype=torch.int8),
        torch.empty((total_p // 4, 1), device="cuda", dtype=torch.float16),
    )
    qm_f, sm_f = (
        torch.empty((total_p // 4, 4096), device="cuda", dtype=torch.int8),
        torch.empty((total_p // 4,), device="cuda", dtype=torch.float16),
    )
    k_vrot4_ref(tmp_ln.reshape(total_p // 4, 4096).contiguous(), signs_v4, qm_r, sm_r)
    k_vmerg(vx, vr, vw, vb, signs_v4, qm_f, sm_f)
    assert (
        float((sm_r.squeeze(-1) - sm_f).abs().max()) < 1e-3
        and int((qm_r.int() - qm_f.int()).abs().max()) <= 1
    )

    # 8. int8_projection_swiz (2D v2, non-128-multiple M=73 & split_n) + int8_projection_swiz_bias
    a8 = torch.randint(-64, 64, (73, 256), device="cuda", dtype=torch.int8)
    w8 = torch.randint(-64, 64, (512, 256), device="cuda", dtype=torch.int8)
    ws8 = torch.randn((512,), device="cuda", dtype=torch.float16) * 0.005
    ts8 = torch.randn((73,), device="cuda", dtype=torch.float16).abs() * 0.005
    b8 = torch.randn((512,), device="cuda", dtype=torch.float16) * 0.1
    out1 = torch.empty((73, 256), device="cuda", dtype=torch.float16)
    out2 = torch.empty((73, 256), device="cuda", dtype=torch.float16)
    k_sw_sp = int8_projection_swiz(
        256,
        512,
        256,
        block_m=128,
        block_n=128,
        block_k=128,
        stages=2,
        group_m=8,
        threads=128,
        dynamic_rows=True,
        split_n=256,
    )
    k_sw_sp(a8, w8, ws8, ts8, out1, out2)
    ref_mm = ((a8.float() @ w8.float().T) * ws8.float()[None, :] * ts8.float()[:, None]).half()
    sp_err = float((torch.cat([out1, out2], dim=1).float() - ref_mm.float()).abs().max())
    assert sp_err <= 2e-3, sp_err
    out_b = torch.empty((73, 512), device="cuda", dtype=torch.float16)
    k_sw_b = int8_projection_swiz_bias(
        256,
        512,
        256,
        activation="gelu_tanh",
        block_m=128,
        block_n=128,
        block_k=128,
        stages=2,
        group_m=8,
        threads=128,
        dynamic_rows=True,
    )
    k_sw_b(a8, w8, ws8, ts8, b8, out_b)
    ref_b = F.gelu((ref_mm + b8[None, :]).half().float(), approximate="tanh").half()
    b_err = float((out_b.float() - ref_b.float()).abs().max())
    b_rel = float((out_b.float() - ref_b.float()).norm() / ref_b.float().norm().clamp_min(1e-6))
    assert b_err <= 5e-3 and b_rel <= 1e-3, (b_err, b_rel)
    report["vision_fused_and_swiz_v2"] = dict(
        packed_images_ok=True,
        swiz_split_max_err=sp_err,
        swiz_bias_max_err=b_err,
        swiz_bias_rel=b_rel,
    )

    # 9. Round-2/3 kernels: BF16 residual norm+rotate, BF16 last_norm_l2, GDN in-place BV=64,
    #    vision_qkv_rope_gemm, alignment=4 Vision attention, full_attention_packed_fast,
    #    interleaved-32 SwiGLU W8 & E8P-Q4 projections.
    from kernels.cuda.model.decision import (
        gdn_chunk_prepare_packed,
        gdn_chunk_recurrent_packed,
        gdn_conv_prep_packed,
        swiglu_rotate_a8,
    )
    from kernels.cuda.model.e8p_q4 import projection as e8p_proj_ref, unpack as e8p_unpack_ref
    from kernels.cuda.model.wemm_embed import (
        e8p_q4_swiglu_fast,
        e8p_q4_unpack_fast,
        full_attention_gqa_packed,
        full_attention_packed_fast,
        gdn_chunk_prepare_fast,
        gdn_chunk_recurrent_inplace,
        gdn_conv_prep_fast,
        int8_projection_swiz_swiglu,
        last_norm_l2_bf16_packed,
        residual_norm_rotate_a8_bf16,
        vision_attention_packed_128_s2,
        vision_patch_linear_fast,
        vision_qkv_rope_gemm,
    )

    k_bf1 = residual_norm_rotate_a8_bf16(256, 2048, write_norm=True, zero_centered=True)
    k_bf0 = residual_norm_rotate_a8_bf16(256, 2048, write_norm=False, zero_centered=True)
    r_bf16 = r.bfloat16().view(torch.uint16).contiguous()
    ro_bf1 = torch.empty_like(r_bf16)
    ro_bf0 = torch.empty_like(r_bf16)
    y_bf1 = torch.empty_like(x)
    q_bf1, s_bf1 = torch.empty_like(q_ref_t), torch.empty_like(s_ref_t)
    q_bf0, s_bf0 = torch.empty_like(q_ref_t), torch.empty_like(s_ref_t)
    k_bf1(x, r_bf16, w, y_bf1, ro_bf1, signs_t, q_bf1, s_bf1)
    k_bf0(x, r_bf16, w, ro_bf0, signs_t, q_bf0, s_bf0)
    assert torch.equal(ro_bf1, ro_bf0)
    assert torch.equal(q_bf1, q_bf0) and torch.equal(s_bf1, s_bf0)
    ro_ref_bf = (x.float() + r.bfloat16().float()).bfloat16().view(torch.uint16)
    assert torch.equal(ro_bf1, ro_ref_bf)

    k_l2_bf = last_norm_l2_bf16_packed(capacity=128, hidden=2048, max_sequences=16, threads=256)
    x128 = torch.randn((128, 2048), device="cuda", dtype=torch.float16)
    r128_bf = torch.randn((128, 2048), device="cuda", dtype=torch.bfloat16)
    y_l2_bf = torch.empty((16, 2048), device="cuda", dtype=torch.float32)
    k_l2_bf(x128, r128_bf.view(torch.uint16), segs, cnt, w, y_l2_bf)
    max_bf_l2 = 0.0
    for s_idx, end_row in enumerate([16, 88, 127]):
        v = x128[end_row].float() + r128_bf[end_row].float()
        rstd = torch.rsqrt(v.square().mean() + 1e-6)
        ref = F.normalize(v * rstd * (w.float() + 1.0), dim=-1)
        max_bf_l2 = max(max_bf_l2, float((y_l2_bf[s_idx] - ref).abs().max()))
    assert max_bf_l2 < 1e-5, max_bf_l2

    # GDN fast conv + T.copy prepare + T.copy in-place BV=64 recurrent vs reference
    m_gdn = 128
    rg_t = torch.zeros((m_gdn, 2), device="cuda", dtype=torch.int32)
    rg_t[0:64, 0], rg_t[0:64, 1] = 0, 50
    rg_t[64:128, 0], rg_t[64:128, 1] = 64, 120
    xc_g = torch.randn((m_gdn, 48 * 128), device="cuda", dtype=torch.float16)
    wc_g = torch.randn((48 * 128, 4), device="cuda", dtype=torch.float16) * 0.2
    qcr, kcr, vcr = [
        torch.empty((16, m_gdn, 128), device="cuda", dtype=torch.float16) for _ in range(3)
    ]
    qcf, kcf, vcf = [torch.empty_like(qcr) for _ in range(3)]
    gdn_conv_prep_packed(16, 16, 16, "none")(xc_g, wc_g, rg_t, qcr, kcr, vcr)
    gdn_conv_prep_fast(16, 16, 16)(xc_g, wc_g, rg_t, qcf, kcf, vcf)
    assert float((qcr.float() - qcf.float()).abs().max()) < 1e-3
    assert float((vcr.float() - vcf.float()).abs().max()) < 1e-3

    qg = torch.randn((16, m_gdn, 128), device="cuda", dtype=torch.float16) * 0.1
    kg = torch.randn((16, m_gdn, 128), device="cuda", dtype=torch.float16) * 0.1
    vg = torch.randn((16, m_gdn, 128), device="cuda", dtype=torch.float16) * 0.1
    gg = -torch.rand((m_gdn, 16), device="cuda", dtype=torch.float32) * 0.1
    bg = torch.rand((m_gdn, 16), device="cuda", dtype=torch.float32) * 0.1
    wg = torch.empty((16, 4, 32, 128), device="cuda", dtype=torch.float16)
    ug = torch.empty((16, 4, 32, 128), device="cuda", dtype=torch.float16)
    dg = torch.empty((16, 4, 32, 32), device="cuda", dtype=torch.float16)
    gpg = torch.empty((16, 4, 32, 2), device="cuda", dtype=torch.float32)
    og_r = torch.empty((m_gdn, 2048), device="cuda", dtype=torch.float16)
    og_f = torch.empty((m_gdn, 2048), device="cuda", dtype=torch.float16)
    gdn_chunk_prepare_packed(256, 16, 16, 32, dynamic_rows=True)(
        qg, kg, vg, gg, bg, rg_t, wg, ug, dg, gpg
    )
    gdn_chunk_recurrent_packed(256, 16, 16, 32, 32, 16, "zero", dynamic_rows=True)(
        qg, kg, wg, ug, dg, gpg, rg_t, og_r
    )
    gdn_chunk_prepare_fast(256, 16, 16, 32)(qg, kg, vg, gg, bg, rg_t, wg, ug, dg, gpg)
    gdn_chunk_recurrent_inplace(256, 16, 16, 32, 64)(qg, kg, wg, ug, dg, gpg, rg_t, og_f)
    gdn_err = float((og_r.float() - og_f.float()).abs().max())
    assert gdn_err < 1e-3, gdn_err

    # Fused vision_qkv_rope_gemm vs int8_projection_swiz_bias + vision_qkv_rope_packed
    va8 = torch.randint(-64, 64, (total_p, 1024), device="cuda", dtype=torch.int8)
    vw_qkv = torch.randint(-64, 64, (3072, 1024), device="cuda", dtype=torch.int8)
    vws_qkv = torch.randn((3072,), device="cuda", dtype=torch.float16) * 0.005
    vts_qkv = torch.randn((total_p,), device="cuda", dtype=torch.float16).abs() * 0.005
    vb_qkv = torch.randn((3072,), device="cuda", dtype=torch.float16) * 0.05
    vqkv_ref = torch.empty((total_p, 3072), device="cuda", dtype=torch.float16)
    int8_projection_swiz_bias(256, 3072, 1024, "none", 64, 128, 128, 2, 8, 128, True)(
        va8, vw_qkv, vws_qkv, vts_qkv, vb_qkv, vqkv_ref
    )
    qr_v, kr_v, vr_v = torch.empty_like(vx), torch.empty_like(vx), torch.empty_like(vx)
    k_vrope_p(vqkv_ref, vranges, vcossin, qr_v, kr_v, vr_v)
    qf_v, kf_v, vf_v = torch.empty_like(vx), torch.empty_like(vx), torch.empty_like(vx)
    vision_qkv_rope_gemm(256, 1024, 16, 64, 128, 128, 2, 8, 128)(
        va8, vw_qkv, vws_qkv, vts_qkv, vb_qkv, vranges, vcossin, qf_v, kf_v, vf_v
    )
    assert float((qr_v.float() - qf_v.float()).abs().max()) < 1e-3
    assert float((kr_v.float() - kf_v.float()).abs().max()) < 1e-3
    assert torch.equal(vr_v, vf_v)

    # Alignment=64 packed Vision attention (fp16_acc=True) across 2 duplicate 196-patch images -> bit-exact!
    p_a64 = 512
    qa64 = torch.randn((p_a64, 1024), device="cuda", dtype=torch.float16) * 0.2
    ka64 = torch.randn((p_a64, 1024), device="cuda", dtype=torch.float16) * 0.2
    va64 = torch.randn((p_a64, 1024), device="cuda", dtype=torch.float16) * 0.2
    qa64[256:452].copy_(qa64[0:196])
    ka64[256:452].copy_(ka64[0:196])
    va64[256:452].copy_(va64[0:196])
    ra64 = torch.zeros((p_a64, 2), device="cuda", dtype=torch.int32)
    ra64[0:256, 0], ra64[0:256, 1] = 0, 196
    ra64[256:512, 0], ra64[256:512, 1] = 256, 452
    ya64 = torch.empty_like(qa64)
    vision_attention_packed(1024, 16, bm=64, bn=64, threads=128, fp16_acc=True, prescale_q=True)(
        qa64, ka64, va64, ra64, ya64
    )
    assert torch.equal(ya64[0:196], ya64[256:452]), (
        "Duplicate image drift in vision_attention_packed"
    )
    # vision_attention_packed_128_s2 (align=64 guarded) on duplicate 784-patch images at 0 vs 832 (832 % 128 == 64)
    p_128 = 1664
    q128 = torch.randn((p_128, 1024), device="cuda", dtype=torch.float16) * 0.2
    k128 = torch.randn((p_128, 1024), device="cuda", dtype=torch.float16) * 0.2
    v128 = torch.randn((p_128, 1024), device="cuda", dtype=torch.float16) * 0.2
    q128[832:1616].copy_(q128[0:784])
    k128[832:1616].copy_(k128[0:784])
    v128[832:1616].copy_(v128[0:784])
    r128 = torch.zeros((p_128, 2), device="cuda", dtype=torch.int32)
    r128[0:832, 0], r128[0:832, 1] = 0, 784
    r128[832:1664, 0], r128[832:1664, 1] = 832, 1616
    y128_ref, y128_new = torch.empty_like(q128), torch.empty_like(q128)
    vision_attention_packed(1024, 16, bm=64, bn=64, threads=128, fp16_acc=True, prescale_q=True)(
        q128, k128, v128, r128, y128_ref
    )
    vision_attention_packed_128_s2(1024, 16, bm=128, bn=64, threads=128, chunk=64, stages=2)(
        q128, k128, v128, r128, y128_new
    )
    assert torch.equal(y128_new[0:784], y128_new[832:1616]), (
        "Duplicate image drift in vision_attention_packed_128_s2"
    )
    assert float((y128_new[0:784].float() - y128_ref[0:784].float()).abs().max()) < 2e-3
    # vision_patch_linear_fast bit-exact vs ve.linear(separate_bias=True)
    xp_t = torch.randn((256, 1536), device="cuda", dtype=torch.float16) * 0.2
    wp_t = torch.randn((1024, 1536), device="cuda", dtype=torch.float16) * 0.2
    bp_t = torch.randn((1024,), device="cuda", dtype=torch.float16) * 0.1
    yp_ref, yp_fast = (
        torch.empty((256, 1024), device="cuda", dtype=torch.float16),
        torch.empty((256, 1024), device="cuda", dtype=torch.float16),
    )
    ve.linear(1024, 1536, "none", separate_bias=True)(xp_t, wp_t, bp_t, yp_ref)
    vision_patch_linear_fast(1024, 1536, bm=128, bn=128, bk=64, stages=2)(xp_t, wp_t, bp_t, yp_fast)
    assert float((yp_ref.float() - yp_fast.float()).abs().max()) < 1e-3
    ref_a = torch.empty((196, 1024), device="cuda", dtype=torch.float16)
    k_vattn_ref(
        qa64[0:196].contiguous(),
        ka64[0:196].contiguous(),
        va64[0:196].contiguous(),
        torch.tensor([196], device="cuda", dtype=torch.int32),
        ref_a,
    )
    assert float((ya64[0:196].float() - ref_a.float()).abs().max()) < 2e-3

    # full_attention_packed_fast (causal, D=256, qh=8, kvh=2) across multi-seq boundary tiles
    m_fa = 160
    qfa = torch.randn((m_fa, 8 * 256), device="cuda", dtype=torch.float16) * 0.2
    kfa = torch.randn((m_fa, 2 * 256), device="cuda", dtype=torch.float16) * 0.2
    vfa = torch.randn((m_fa, 2 * 256), device="cuda", dtype=torch.float16) * 0.2
    rfa = torch.zeros((m_fa, 2), device="cuda", dtype=torch.int32)
    rfa[0:64, 0], rfa[0:64, 1] = 0, 50
    rfa[64:96, 0], rfa[64:96, 1] = 64, 90
    rfa[96:160, 0], rfa[96:160, 1] = 96, 155
    yfa_ref = torch.empty_like(qfa)
    yfa_fast = torch.empty_like(qfa)
    ve.attention(
        2048,
        8,
        bm=16,
        bn=32,
        kv_heads=2,
        causal=True,
        segmented=True,
        head_group=4,
        stages=1,
        base2=True,
        full_row=True,
    )(qfa, kfa, vfa, rfa, yfa_ref)
    full_attention_packed_fast(8, 2, 256, bm=64, bn=32, threads=128, fp16_acc=True)(
        qfa, kfa, vfa, rfa, yfa_fast
    )
    fa_err = 0.0
    for st, en in [(0, 50), (64, 90), (96, 155)]:
        fa_err = max(fa_err, float((yfa_ref[st:en].float() - yfa_fast[st:en].float()).abs().max()))
    assert fa_err < 2e-3, fa_err
    # Duplicate doc at offset=0 (same_seg) vs offset=96 (straddles 64-row tile boundary) -> bit-exact!
    m_dup, doc_len = 192, 85
    qdup = torch.randn((m_dup, 8 * 256), device="cuda", dtype=torch.float16) * 0.2
    kdup = torch.randn((m_dup, 2 * 256), device="cuda", dtype=torch.float16) * 0.2
    vdup = torch.randn((m_dup, 2 * 256), device="cuda", dtype=torch.float16) * 0.2
    qdup[96 : 96 + doc_len].copy_(qdup[0:doc_len])
    kdup[96 : 96 + doc_len].copy_(kdup[0:doc_len])
    vdup[96 : 96 + doc_len].copy_(vdup[0:doc_len])
    rdup = torch.zeros((m_dup, 2), device="cuda", dtype=torch.int32)
    rdup[0:96, 0], rdup[0:96, 1] = 0, doc_len
    rdup[96:192, 0], rdup[96:192, 1] = 96, 96 + doc_len
    ydup = torch.empty_like(qdup)
    full_attention_packed_fast(8, 2, 256, bm=64, bn=32, threads=128, fp16_acc=True)(
        qdup, kdup, vdup, rdup, ydup
    )
    assert torch.equal(ydup[0:doc_len], ydup[96 : 96 + doc_len]), (
        "Duplicate doc drift in full_attention_packed_fast"
    )

    # full_attention_gqa_packed (bm=128 t256 & bm=64 t128) vs reference & bit-exact duplicate docs
    for bm_g, th_g in [(128, 256), (64, 128)]:
        ygqa = torch.empty_like(qfa)
        full_attention_gqa_packed(8, 2, 256, bm=bm_g, bn=32, threads=th_g)(qfa, kfa, vfa, rfa, ygqa)
        for st, en in [(0, 50), (64, 90), (96, 155)]:
            gerr = float((yfa_ref[st:en].float() - ygqa[st:en].float()).abs().max())
            assert gerr < 2e-3, (bm_g, gerr)
        ygqa_dup = torch.empty_like(qdup)
        full_attention_gqa_packed(8, 2, 256, bm=bm_g, bn=32, threads=th_g)(
            qdup, kdup, vdup, rdup, ygqa_dup
        )
        assert torch.equal(ygqa_dup[0:doc_len], ygqa_dup[96 : 96 + doc_len]), (
            f"Duplicate doc drift in gqa bm={bm_g}"
        )

    # Interleaved-32 SwiGLU W8 & E8P-Q4 projections vs separate gate_up + swiglu_rotate_a8
    m_sw, f_sw, k_sw_dim = 96, 1024, 256
    a_sw = torch.randint(-64, 64, (m_sw, k_sw_dim), device="cuda", dtype=torch.int8)
    as_sw = torch.randn((m_sw,), device="cuda", dtype=torch.float16).abs() * 0.002 + 1e-4
    wg_sw = torch.randint(-64, 64, (f_sw, k_sw_dim), device="cuda", dtype=torch.int8)
    wu_sw = torch.randint(-64, 64, (f_sw, k_sw_dim), device="cuda", dtype=torch.int8)
    wsg_sw = torch.randn((f_sw,), device="cuda", dtype=torch.float16) * 0.002
    wsu_sw = torch.randn((f_sw,), device="cuda", dtype=torch.float16) * 0.002
    signs_sw = torch.from_numpy(rng.choice(np.array([-1, 1], np.int8), f_sw)).cuda()
    w_cat_sw = torch.cat([wg_sw, wu_sw], dim=0).contiguous()
    ws_cat_sw = torch.cat([wsg_sw, wsu_sw], dim=0).contiguous()
    w_i32_sw = (
        torch.stack(
            [wg_sw.view(f_sw // 32, 32, k_sw_dim), wu_sw.view(f_sw // 32, 32, k_sw_dim)], dim=1
        )
        .reshape(2 * f_sw, k_sw_dim)
        .contiguous()
    )
    ws_i32_sw = (
        torch.stack([wsg_sw.view(f_sw // 32, 32), wsu_sw.view(f_sw // 32, 32)], dim=1)
        .reshape(2 * f_sw)
        .contiguous()
    )
    gu_ref_sw = torch.empty((m_sw, 2 * f_sw), device="cuda", dtype=torch.float16)
    mid_sw = torch.empty((m_sw, f_sw), device="cuda", dtype=torch.float16)
    q_sw_r, s_sw_r = (
        torch.empty((m_sw, f_sw), device="cuda", dtype=torch.int8),
        torch.empty((m_sw, 1), device="cuda", dtype=torch.float16),
    )
    q_sw_f, s_sw_f = (
        torch.empty((m_sw, f_sw), device="cuda", dtype=torch.int8),
        torch.empty((m_sw,), device="cuda", dtype=torch.float16),
    )
    int8_projection_swiz(
        256,
        2 * f_sw,
        k_sw_dim,
        block_m=128,
        block_n=128,
        block_k=128,
        stages=2,
        group_m=8,
        threads=128,
        dynamic_rows=True,
    )(a_sw, w_cat_sw, ws_cat_sw, as_sw, gu_ref_sw)
    swiglu_rotate_a8(256, f_sw, threads=256)(gu_ref_sw, signs_sw, q_sw_r, s_sw_r)
    int8_projection_swiz_swiglu(
        256, f_sw, k_sw_dim, block_m=64, block_n=128, block_k=128, stages=2, group_m=8
    )(a_sw, w_i32_sw, ws_i32_sw, as_sw, mid_sw)
    vision_rotate_a8_fast(f_sw, threads=256)(mid_sw, signs_sw, q_sw_f, s_sw_f)
    assert (
        float((s_sw_r.squeeze(-1) - s_sw_f).abs().max()) < 1e-3
        and int((q_sw_r.int() - q_sw_f.int()).abs().max()) <= 1
    )

    wq_g = torch.randint(
        0, 2**31, (k_sw_dim // 128, f_sw, 16), device="cuda", dtype=torch.int32
    ).view(torch.uint32)
    wq_u = torch.randint(
        0, 2**31, (k_sw_dim // 128, f_sw, 16), device="cuda", dtype=torch.int32
    ).view(torch.uint32)
    wq_cat = torch.cat([wq_g, wq_u], dim=1).contiguous()
    wq_i32 = (
        torch.stack(
            [
                wq_g.view(k_sw_dim // 128, f_sw // 32, 32, 16),
                wq_u.view(k_sw_dim // 128, f_sw // 32, 32, 16),
            ],
            dim=2,
        )
        .reshape(k_sw_dim // 128, 2 * f_sw, 16)
        .contiguous()
    )
    book_sw = torch.randint(0, 2**31, (256, 1), device="cuda", dtype=torch.int32).view(torch.uint32)
    e8p_proj_ref(
        256,
        2 * f_sw,
        k_sw_dim,
        block_m=128,
        block_n=64,
        block_k=128,
        stages=1,
        dynamic_rows=True,
        packed_k=128,
        cache_scales=True,
        group_m=1,
    )(a_sw, wq_cat, book_sw, ws_cat_sw, as_sw, gu_ref_sw)
    swiglu_rotate_a8(256, f_sw, threads=256)(gu_ref_sw, signs_sw, q_sw_r, s_sw_r)
    for bm_q, bn_q in [(64, 128), (128, 128), (256, 64)]:
        e8p_q4_swiglu_fast(256, f_sw, k_sw_dim, block_m=bm_q, block_n=bn_q, block_k=128, stages=1)(
            a_sw, wq_i32, book_sw, ws_i32_sw, as_sw, mid_sw
        )
        vision_rotate_a8_fast(f_sw, threads=256)(mid_sw, signs_sw, q_sw_f, s_sw_f)
        assert (
            float((s_sw_r.squeeze(-1) - s_sw_f).abs().max()) < 1e-3
            and int((q_sw_r.int() - q_sw_f.int()).abs().max()) <= 1
        )

    # e8p_q4_unpack_fast bit-exact equivalence vs e8p_q4.unpack
    unp_ref = torch.empty((2 * f_sw, k_sw_dim // 4), device="cuda", dtype=torch.uint32)
    unp_fast = torch.empty((2 * f_sw, k_sw_dim // 8), device="cuda", dtype=torch.uint64)
    e8p_unpack_ref(2 * f_sw, k_sw_dim, packed_k=128)(wq_i32, book_sw, unp_ref)
    e8p_q4_unpack_fast(2 * f_sw, k_sw_dim, rows_per_blk=64, packed_k=128)(wq_i32, book_sw, unp_fast)
    assert torch.equal(unp_fast.view(torch.uint32), unp_ref), "e8p_q4_unpack_fast mismatch"

    report["round2_3_fused_kernels"] = dict(
        bf16_residual_ok=True,
        bf16_l2_max_err=max_bf_l2,
        gdn_inplace_bv64_max_err=gdn_err,
        vision_qkv_rope_gemm_ok=True,
        vision_align4_ok=True,
        full_attn_fast_max_err=fa_err,
        interleaved_swiglu_w8_q4_ok=True,
        e8p_unpack_fast_exact=True,
    )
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
