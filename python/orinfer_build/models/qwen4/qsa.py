"""Qwen4 QSA (16Q/2KV, head_dim=256, group-4 indexer, INT8 KV) emission helpers."""

from orinfer_build.compiler.compile import compile_function, instantiate, primitive

EXPANDED_CAPACITY = 8192
_QSA_PASSES = {
    "tl.disable_thread_storage_sync": True,
    "tl.disable_shared_memory_reuse": True,
}


def emit_qsa_private(
    b,
    section,
    weight_prefix,
    *,
    state_prefix,
    position,
    mrope,
    qg,
    k_in,
    v_in,
    idx_qk,
    q_buf,
    gate_buf,
    idx_q_buf,
    selected_buf,
    scores_buf,
    output_buf,
    rows,
    dynamic=True,
    prefill_fast=False,
    pending_prefix=None,
):
    """Emit QSA indexer + top-k selection + QK-norm/RoPE + INT8 KV store + attention."""
    from kernels.cuda.model import flash_mtp, qsa, qsa_attention, qsa_selection

    w = b.weights
    ctx = b.context
    qh = b.qh  # 16
    q_norm_w = w.plus_one_f32(weight_prefix + ".q_norm.weight")
    k_norm_w = w.plus_one_f32(weight_prefix + ".k_norm.weight")
    idx_q_w = w.plus_one_f32(weight_prefix + ".indexer.q_layernorm.weight")
    idx_k_w = w.plus_one_f32(weight_prefix + ".indexer.k_layernorm.weight")

    k_pages = state_prefix + "KPages"
    v_pages = state_prefix + "VPages"
    k_scales = state_prefix + "KPagesScale"
    v_scales = state_prefix + "VPagesScale"
    idx_cache = state_prefix + "Index"
    pending = state_prefix + "Pending"

    b.emit(
        section + "/index_query",
        f"qsa-idx-q-{ctx}-{rows}-{dynamic}",
        lambda: primitive(qsa.index_query, rows, capacity=ctx, dynamic_rows=dynamic),
        dict(
            QK=idx_qk,
            Weight=idx_q_w,
            Position=position,
            Query=idx_q_buf,
            Coordinates=mrope,
        ),
        rows,
        dynamic=dynamic,
    )
    b.emit(
        section + "/index_compress",
        f"qsa-idx-comp-{ctx}-{rows}-{dynamic}",
        lambda: primitive(qsa.index_compress, rows, ctx, mrope=True, dynamic_rows=dynamic),
        dict(
            QK=idx_qk,
            Pending=pending,
            Weight=idx_k_w,
            Position=position,
            Cache=idx_cache,
            Coordinates=mrope,
        ),
        rows,
        dynamic=dynamic,
    )
    if pending_prefix is not None:
        b.emit(
            section + "/pending_prefix",
            f"qsa-pending-prefix-{rows}-{dynamic}",
            lambda: primitive(flash_mtp.pending_prefix, rows, dynamic_rows=dynamic),
            dict(QK=idx_qk, State=pending, Position=position, Prefix=pending_prefix),
            rows,
            dynamic=dynamic,
        )
    b.emit(
        section + "/index_pending",
        f"qsa-idx-pend-{rows}-{dynamic}",
        lambda: primitive(qsa.index_pending, rows, dynamic_rows=dynamic),
        dict(QK=idx_qk, Position=position, Pending=pending),
        rows,
        dynamic=dynamic,
    )
    b.emit(
        section + "/index_scores",
        f"qsa-idx-scores-{ctx}-{rows}-{dynamic}",
        lambda: primitive(
            qsa.index_scores,
            rows,
            ctx,
            dynamic_rows=dynamic,
            stripes=8,
            query_major=True,
            query_tile=4,
            key_tile=64,
        ),
        dict(Query=idx_q_buf, Cache=idx_cache, Position=position, Scores=scores_buf),
        rows,
        dynamic=dynamic,
    )
    b.emit(
        section + "/select_partial",
        f"qsa-sel-stream-{ctx}-{rows}-{dynamic}",
        lambda: primitive(
            qsa_selection.select_streaming,
            rows,
            ctx,
            dynamic,
            parts=2,
            query_major=True,
            dense_scores=True,
            direct_blocks=2048,
        ),
        dict(Scores=scores_buf, Position=position, Selected="QsaCandidates"),
        rows,
        dynamic=dynamic,
    )
    b.emit(
        section + "/select_merge",
        f"qsa-sel-merge-{ctx}-{rows}-{dynamic}",
        lambda: primitive(
            qsa_selection.merge,
            rows,
            2,
            dynamic,
            threads=256,
            warp_sort=True,
            score_capacity=ctx,
            direct_blocks=2048,
        ),
        dict(
            Candidates="QsaCandidates",
            Position=position,
            Selected=selected_buf,
            Scores=scores_buf,
        ),
        rows,
        dynamic=dynamic,
    )
    b.emit(
        section + "/qk_norm",
        f"qsa-qk-norm-h{qh}-{ctx}-{rows}-{dynamic}",
        lambda: primitive(
            qsa.attn_qk_norm_warp_fast, rows, capacity=ctx, dynamic_rows=dynamic, query_heads=qh
        ),
        dict(
            Coordinates=mrope,
            Gate=gate_buf,
            KCache="QsaKScratch",
            KWeight=k_norm_w,
            Key=k_in,
            Position=position,
            QGate=qg,
            QWeight=q_norm_w,
            Query=q_buf,
            VCache="QsaVScratch",
            Value=v_in,
        ),
        rows,
        dynamic=dynamic,
    )
    b.emit(
        section + "/kv_store",
        f"qsa-kv-store-{ctx}-{rows}-{dynamic}",
        lambda: primitive(qsa.kv_store, rows, ctx, dynamic_rows=dynamic),
        dict(
            Key="QsaKScratch",
            Value="QsaVScratch",
            Position=position,
            K=k_pages,
            V=v_pages,
            KS=k_scales,
            VS=v_scales,
        ),
        rows,
        dynamic=dynamic,
    )

    if prefill_fast:
        from kernels.shared.rows import explicit_rows

        limit = min(ctx, EXPANDED_CAPACITY)
        dense_limit = min(limit, 2048)
        b.emit(
            section + "/expand_kv",
            f"qsa-expand-kv-{ctx}-{limit}-{rows}",
            lambda: compile_function(
                explicit_rows(qsa_attention.expand_prefill_kv(rows, ctx, limit))
            ),
            dict(
                K=k_pages,
                V=v_pages,
                KS=k_scales,
                VS=v_scales,
                Position=position,
                ExpandedK="QsaExpandedK",
                ExpandedV="QsaExpandedV",
            ),
            rows,
            dynamic=True,
        )
        b.emit(
            section + "/dense_attn",
            f"qsa-dense-bq8-h{qh}-{ctx}-{limit}-{rows}",
            lambda: primitive(
                qsa_attention.dense_causal_qsa_attention,
                rows,
                ctx,
                expanded_capacity=limit,
                dense_limit=dense_limit,
                block_q=8,
                block_k=32,
                threads=128,
                dynamic_rows=True,
                fuse_gate=True,
                query_heads=qh,
            ),
            dict(
                Query=q_buf,
                ExpandedK="QsaExpandedK",
                ExpandedV="QsaExpandedV",
                Position=position,
                Gate=gate_buf,
                Output=output_buf,
            ),
            rows,
            dynamic=True,
        )
        b.emit(
            section + "/sparse_blockq",
            f"qsa-sparse-bq7-h{qh}-{ctx}-{limit}-{rows}",
            lambda: primitive(
                qsa_attention.sparse_attention_blockq_fused_gate,
                rows,
                ctx,
                expanded_capacity=limit,
                block_q=7,
                block_k=64,
                threads=128,
                min_position=dense_limit,
                dynamic_rows=True,
                query_heads=qh,
            ),
            dict(
                Query=q_buf,
                ExpandedK="QsaExpandedK",
                ExpandedV="QsaExpandedV",
                Selected=selected_buf,
                Position=position,
                Gate=gate_buf,
                Output=output_buf,
            ),
            rows,
            dynamic=True,
        )
        b.emit(
            section + "/sparse_attn",
            f"qsa-sparse-fallback-h{qh}-{ctx}-{limit}-{rows}",
            lambda: compile_function(
                instantiate(
                    qsa_attention.sparse_attention,
                    rows,
                    ctx,
                    splits=8,
                    packed=True,
                    block_size=32,
                    threads=128,
                    single_buffer=True,
                    split_size=256,
                    dynamic_rows=True,
                    skip_empty=True,
                    async_scales=True,
                    vector_dequant=True,
                    explicit_barriers=True,
                    min_extent=limit + 1,
                    query_heads=qh,
                ),
                pass_configs=_QSA_PASSES,
            ),
            dict(
                Query=q_buf,
                K=k_pages,
                V=v_pages,
                KS=k_scales,
                VS=v_scales,
                Selected=selected_buf,
                Position=position,
                Max="QsaMax",
                Den="QsaDen",
                Out="QsaOut",
            ),
            rows,
            dynamic=True,
        )
        b.emit(
            section + "/sparse_merge",
            f"qsa-merge-fallback-h{qh}-{limit}-{rows}",
            lambda: primitive(
                qsa.sparse_merge,
                rows,
                splits=8,
                dynamic_rows=True,
                split_size=256,
                skip_below_limit=limit,
                query_heads=qh,
            ),
            dict(
                Max="QsaMax",
                Den="QsaDen",
                Out="QsaOut",
                Gate=gate_buf,
                Output=output_buf,
                Position=position,
            ),
            rows,
            dynamic=True,
        )
    else:
        b.emit(
            section + "/sparse_attn",
            f"qsa-sparse-packed-h{qh}-{ctx}-{rows}-{dynamic}",
            lambda: compile_function(
                instantiate(
                    qsa_attention.sparse_attention,
                    rows,
                    ctx,
                    splits=8,
                    packed=True,
                    block_size=32,
                    threads=128,
                    single_buffer=True,
                    split_size=256,
                    dynamic_rows=dynamic,
                    skip_empty=True,
                    async_scales=True,
                    vector_dequant=True,
                    explicit_barriers=True,
                    query_heads=qh,
                ),
                pass_configs=_QSA_PASSES,
            ),
            dict(
                Query=q_buf,
                K=k_pages,
                V=v_pages,
                KS=k_scales,
                VS=v_scales,
                Selected=selected_buf,
                Position=position,
                Max="QsaMax",
                Den="QsaDen",
                Out="QsaOut",
            ),
            rows,
            dynamic=dynamic,
        )
        b.emit(
            section + "/sparse_merge",
            f"qsa-merge-h{qh}-{rows}-{dynamic}",
            lambda: primitive(
                qsa.sparse_merge,
                rows,
                splits=8,
                dynamic_rows=dynamic,
                split_size=256,
                query_heads=qh,
            ),
            dict(
                Max="QsaMax",
                Den="QsaDen",
                Out="QsaOut",
                Gate=gate_buf,
                Output=output_buf,
                Position=position,
            ),
            rows,
            dynamic=dynamic,
        )
