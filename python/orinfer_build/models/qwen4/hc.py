"""Qwen4 4-stream Hyper-Connections (HC) emission with decode/prefill specializations."""

from orinfer_build.compiler.compile import primitive


def emit_hc_read(
    b,
    section,
    weight_prefix,
    *,
    residual,
    normed,
    down,
    out,
    inject=None,
    combine_block=None,
    prev_inject=None,
    rows,
    dynamic=True,
):
    """Emit HC norm (or fused combine+norm) -> [inject] -> down(SiLU) -> up_mix."""
    from kernels.cuda.model import hyperconnection as hc, hc_prefill

    w, h, rank = b.weights, b.h, b.hc_rank
    k_in = 4 * h
    norm_w = w.immutable(weight_prefix + ".hc_norm.weight", cast="float32", shape=[4, h])
    down_w = w.immutable(weight_prefix + ".input_mix_weight_down.weight")
    up_w = w.immutable(weight_prefix + ".input_mix_weight_up.weight")

    if combine_block is not None:
        b.emit(
            section + "/hc_combine_norm",
            f"hc-combine-norm-4m-{h}-{rows}-{dynamic}",
            lambda: primitive(
                hc.hc_combine_norm_fast_4m, rows, H=h, streams=4, dynamic_rows=dynamic
            ),
            dict(
                Block=combine_block,
                Residual=residual,
                Inject=prev_inject,
                Weight=norm_w,
                Output=residual,
                Normed=normed,
            ),
            rows,
            dynamic=dynamic,
        )
    else:
        norm_role = section + ("/hc_norm" if inject is not None else "/mixer_norm")
        b.emit(
            norm_role,
            f"hc-norm-{h}-{rows}-{dynamic}",
            lambda: primitive(
                hc.hc_norm, rows, h, streams=4, dtype="float16", dynamic_rows=dynamic
            ),
            dict(Residual=residual, Weight=norm_w, Normed=normed),
            rows,
            dynamic=dynamic,
        )

    if inject is not None:
        inj_w = w.immutable(weight_prefix + ".block_inject_weight.weight")
        b.emit(
            section + "/hc_inject",
            f"hc-inject-fast-{k_in}-{rows}-{dynamic}",
            lambda: primitive(hc.hc_injection_fast, rows, K=k_in, outputs=4, dynamic_rows=dynamic),
            dict(A=normed, Weight=inj_w, Output=inject),
            rows,
            dynamic=dynamic,
        )

    # HC down (with fused /4 + SiLU)
    down_role = section + ("/hc_down" if inject is not None else "/mixer_down")
    if inject is None and not dynamic:
        down_role = section + "/mixer_down"
    b.emit(
        down_role,
        f"hc-down-{rank}-{k_in}-m16-{rows}-{dynamic}",
        lambda: primitive(
            hc.hc_projection,
            rows,
            rank,
            k_in,
            block_m=16,
            dtype="float16",
            block_n=64,
            silu=True,
            streams=4,
            dynamic_rows=dynamic,
        ),
        dict(A=normed, W=down_w, C=down),
        rows,
        dynamic=dynamic,
    )
    if dynamic and rows > 32:
        b.emit(
            f"{down_role}/rows/33-{rows}",
            f"hc-down-{rank}-{k_in}-m64-{rows}",
            lambda: primitive(
                hc.hc_projection,
                rows,
                rank,
                k_in,
                block_m=64,
                dtype="float16",
                block_n=64,
                silu=True,
                streams=4,
                dynamic_rows=True,
            ),
            dict(A=normed, W=down_w, C=down),
            rows,
            dynamic=True,
        )

    # HC up + sigmoid stream mix
    up_role = section + ("/hc_up" if inject is not None else "/mixer_up")
    up_bm = None if rows <= 8 else 16
    b.emit(
        up_role,
        f"hc-up-mix-{h}-{rank}-m{up_bm or 8}-{rows}-{dynamic}",
        lambda: primitive(
            hc.hc_up_mix, rows, h, rank, streams=4, dynamic_rows=dynamic, block_m=up_bm
        ),
        dict(A=down, W=up_w, Normed=normed, Out=out),
        rows,
        dynamic=dynamic,
    )
    if dynamic and rows > 32:
        b.emit(
            f"{up_role}/rows/33-{rows}",
            f"hc-up-mix-padded-{h}-{rank}-m64-{rows}",
            lambda: primitive(
                hc_prefill.hc_up_mix_packet_padded,
                rows,
                H=h,
                rank=rank,
                block_m=64,
                stages=2,
                threads=128,
            ),
            dict(A=down, W=up_w, Normed=normed, Out=out),
            rows,
            dynamic=True,
        )
