"""Request-parallel M1 state for Qwen4 (GDN deferred + QSA + Layer 1 PLE)."""

from orinfer_build.compiler.compile import compile_function, instantiate as invoke, primitive
from orinfer_build.compiler.private_rows import PrivateRows
from orinfer_build.models.qwen35.parallel import (
    deferred_gdn_pointers,
    gdn_factory,
    setup_deferred_gdn,
    state_role,
)

TABLE = "Qwen4RowPointers"
SCRATCH = "Qwen4RowScratch"
LANES = 128
ROW_BUFFERS = {
    "Hidden",
    "PleNormed",
    "PleGated",
    "PleAdd",
    "QKV",
    "Zout",
    "AB",
    "FullQG",
    "FullK",
    "FullV",
    "IndexQK",
    "FullQ",
    "FullGate",
    "IndexQ",
    "QsaCandidates",
    "Selected",
    "QsaKScratch",
    "QsaVScratch",
    "QsaMax",
    "QsaDen",
    "QsaOut",
    "MixerIn",
}


def qsa_factory(role, rows, ctx, qh, dynamic_rows):
    from kernels.cuda.model import qsa, qsa_attention, qsa_selection

    factories = {
        "index_query": lambda: invoke(
            qsa.index_query, rows, capacity=ctx, dynamic_rows=dynamic_rows
        ),
        "index_compress": lambda: invoke(
            qsa.index_compress, rows, ctx, mrope=True, dynamic_rows=dynamic_rows
        ),
        "index_pending": lambda: invoke(qsa.index_pending, rows, dynamic_rows=dynamic_rows),
        "index_scores": lambda: invoke(
            qsa.index_scores,
            rows,
            ctx,
            dynamic_rows=dynamic_rows,
            stripes=8,
            query_major=True,
            query_tile=4,
            key_tile=64,
        ),
        "select_partial": lambda: invoke(
            qsa_selection.select_streaming,
            rows,
            ctx,
            dynamic_rows,
            parts=2,
            query_major=True,
            dense_scores=True,
            direct_blocks=2048,
        ),
        "select_merge": lambda: invoke(
            qsa_selection.merge,
            rows,
            2,
            dynamic_rows,
            threads=256,
            warp_sort=True,
            score_capacity=ctx,
            direct_blocks=2048,
        ),
        "qk_norm": lambda: invoke(
            qsa.attn_qk_norm_warp_fast,
            rows,
            capacity=ctx,
            dynamic_rows=dynamic_rows,
            query_heads=qh,
        ),
        "kv_store": lambda: invoke(qsa.kv_store, rows, ctx, dynamic_rows=dynamic_rows),
        "sparse_attn": lambda: invoke(
            qsa_attention.sparse_attention,
            rows,
            ctx,
            splits=8,
            packed=True,
            block_size=32,
            threads=128,
            single_buffer=True,
            split_size=256,
            dynamic_rows=dynamic_rows,
            skip_empty=True,
            async_scales=True,
            vector_dequant=True,
            explicit_barriers=True,
            query_heads=qh,
        ),
        "sparse_merge": lambda: invoke(
            qsa.sparse_merge,
            rows,
            splits=8,
            dynamic_rows=dynamic_rows,
            split_size=256,
            query_heads=qh,
        ),
    }
    if role not in factories:
        raise ValueError(f"Unknown QSA role: {role}")
    return factories[role]()


def ple_factory(role, rows, hc_w, dynamic_rows):
    from kernels.cuda.model import ple, qwen4

    if role == "ple_conv":
        return invoke(
            ple.ple_conv, rows, hc_w, taps=4, dilation=3, dtype="float16", dynamic_rows=dynamic_rows
        )
    if role == "ple_history":
        return invoke(
            ple.ple_history, rows, hc_w, history=9, dtype="float16", dynamic_rows=dynamic_rows
        )
    if role == "ple_add":
        return invoke(qwen4.ple_add, rows, hc_w, dynamic_rows=dynamic_rows)
    raise ValueError(f"Unknown PLE role: {role}")


def build(b):
    from kernels.cuda.model import qwen4
    from kernels.shared.rows import static_rows
    from orinfer_build.common.gpu import gpu_lock

    w = b.weights
    hk, hv, qh, ctx, hc_w = b.hk, b.hv, b.qh, b.context, 4 * b.h
    with gpu_lock(b.lock):
        recurrent = b.row_tuner.private_gdn()
    setup_deferred_gdn(b, list(b.row_choices(recurrent, LANES)))

    kernels = {k["name"]: k for k in b.aot.kernels}
    private = PrivateRows(w, ROW_BUFFERS, SCRATCH, state_role, LANES, len(b.text["layer_types"]))
    layers = []
    ple_entries = []

    for layer, kind in enumerate(b.text["layer_types"]):
        if layer == 1:
            for role in ("ple_conv", "ple_history", "ple_add"):
                old = kernels[f"qwen4_rows/layer1/ple_private/{role}"]
                pointers = b.aot.compiler.pointers(old)
                fn = static_rows(ple_factory(role, 1, hc_w, False))
                modes, normalized = private.bind(fn, pointers)
                ple_entries.append((role, fn, modes, normalized))

        entries = []
        if kind == "linear_attention":
            for name in ("gates", "conv", "recurrent", "gated_norm"):
                for suffix, cfg in (
                    b.row_choices(recurrent, LANES) if name == "recurrent" else [("", None)]
                ):
                    old = kernels[f"qwen4_rows/layer{layer}/private/{name}"]
                    pointers = b.aot.compiler.pointers(old)
                    if cfg and cfg.get("deferred"):
                        pointers.update(deferred_gdn_pointers(layer))
                    if name == "conv":
                        pointers["History"] = pointers["HI"]
                    fn = static_rows(gdn_factory(name, hk, hv, cfg, gate="sigmoid"))
                    modes, normalized = private.bind(fn, pointers)
                    entries.append((name, suffix, cfg, fn, modes, normalized))
        else:
            for name in (
                "index_query",
                "index_compress",
                "index_pending",
                "index_scores",
                "select_partial",
                "select_merge",
                "qk_norm",
                "kv_store",
                "sparse_attn",
                "sparse_merge",
            ):
                old = kernels[f"qwen4_rows/layer{layer}/private_decode/{name}"]
                pointers = b.aot.compiler.pointers(old)
                fn = static_rows(qsa_factory(name, 1, ctx, qh, False))
                modes, normalized = private.bind(fn, pointers)
                entries.append((name, "", None, fn, modes, normalized))
        layers.append(entries)

    offsets, cursor, columns = private.layout(first=("HistoryOut",))
    w.fixed(SCRATCH, "u8", [max(cursor, 256)], "sequence")
    b.state_columns = columns
    w.fixed(TABLE, "u64", [LANES * len(layers) * len(columns)])
    print(
        "QWEN4 PRIVATE ROWS", len(columns), "columns", cursor, "scratch bytes/request", flush=True
    )

    for role, fn, modes, pointers in ple_entries:
        if role == "ple_add":
            b.emit(
                "state/layer1/ple/ple_add",
                f"qwen4-priv-ple-add-direct-{hc_w}",
                lambda: primitive(qwen4.ple_add, LANES, hc_w, dynamic_rows=True),
                dict(Hidden="Hidden", Add="PleAdd"),
                LANES,
            )
            continue
        wrapped, bindings = private.wrap(fn, modes, pointers, 1, TABLE)
        b.emit(
            f"state/layer1/ple/{role}",
            f"qwen4-priv-ple-{role}-{hc_w}",
            lambda wrapped=wrapped: compile_function(wrapped),
            bindings,
            LANES,
        )

    for layer, entries in enumerate(layers):
        for role, suffix, cfg, fn, modes, pointers in entries:
            wrapped, bindings = private.wrap(fn, modes, pointers, layer, TABLE)
            key = f"qwen4-priv-{role}-{b.h}-{hv}-{qh}-{ctx}-{cfg}"

            def compile_wrapped(wrapped=wrapped, role=role, cfg=cfg):
                return compile_function(
                    wrapped,
                    pass_configs={
                        "tl.disable_thread_storage_sync": True,
                        "tl.disable_shared_memory_reuse": True,
                    }
                    if role == "sparse_attn"
                    or (role == "recurrent" and (cfg or {}).get("prefetch_qk"))
                    else {},
                )

            b.emit(f"state/layer{layer}/{role}{suffix}", key, compile_wrapped, bindings, LANES)
