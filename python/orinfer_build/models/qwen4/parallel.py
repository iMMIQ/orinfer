"""Request-parallel M1 state for Qwen4 (GDN deferred + QSA + Layer 1 PLE)."""

import re

from orinfer_build.compiler.compile import compile_function, instantiate as invoke, primitive
from orinfer_build.compiler.private_rows import PrivateRows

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


def state_role(name):
    return re.sub(r"^L\d+_", "", name)


def build(b):
    from kernels.cuda.model import (
        gdn_deferred,
        ple,
        qsa,
        qsa_attention,
        qsa_selection,
        qwen4,
    )
    from kernels.cuda.model.gdn_sequence import _gdn_sequence
    from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep
    from kernels.cuda.operators.op09_gdn_gates import _compile_gates
    from kernels.cuda.operators.op17_gdn_gated_norm import _compile_gated_norm
    from kernels.shared.rows import static_rows
    from orinfer_build.common.gpu import gpu_lock

    w = b.weights
    hk, hv, qh, ctx, hc_w = b.hk, b.hv, b.qh, b.context, 4 * b.h
    with gpu_lock(b.lock):
        recurrent = b.row_tuner.private_gdn()

    recurrent_choices = list(b.row_choices(recurrent, LANES))
    deferred_configs = [c for _, c in recurrent_choices if c.get("deferred")]
    deferred = bool(deferred_configs)
    if deferred:
        if len(recurrent_choices) != 1:
            raise ValueError("Deferred GDN requires one request-state geometry")
        config = deferred_configs[0]
        capacity = config["capacity"]
        b.gdn_execution["decode"] = dict(kind="deferred", capacity=capacity)
        gdn_deferred.validate_geometry(capacity, hk, hv, config["value_tile"], config["threads"])
        for layer, kind in enumerate(b.text["layer_types"]):
            if kind != "linear_attention":
                continue
            bindings = dict(State=f"L{layer}_State")
            for argument, suffix, dtype, shape in [
                ("LogK", "GdnLogKey", "f16", [capacity, hk, 128]),
                ("LogD", "GdnLogDelta", "f32", [capacity, hv, 128]),
                ("LogG", "GdnLogGate", "f32", [capacity, hv]),
                ("Count", "GdnLogCount", "i32", [hv, 128]),
            ]:
                name = f"L{layer}_{suffix}"
                w.fixed(name, dtype, shape, "sequence")
                b.reset.append(name)
                bindings[argument] = name
            b.emit(
                f"layer{layer}/private/recurrent_materialize",
                f"gdn-materialize-{hk}-{hv}-{capacity}",
                lambda: primitive(gdn_deferred.materialize, capacity, key_heads=hk, value_heads=hv),
                bindings,
                dynamic=False,
            )

    def gdn_factory(role, cfg):
        if role == "gates":
            fn = invoke(_compile_gates, packed_ab=True, heads=hv)
        elif role == "conv":
            fn = invoke(
                gdn_conv_prep,
                1,
                1,
                compact_decode=True,
                inplace_history=True,
                key_heads=hk,
                value_heads=hv,
            )
        elif role == "recurrent" and (cfg or {}).get("deferred"):
            fn = gdn_deferred.recurrent(
                cfg["capacity"],
                key_heads=hk,
                value_heads=hv,
                value_tile=cfg["value_tile"],
                threads=cfg["threads"],
            )
        elif role == "recurrent":
            fn = invoke(
                _gdn_sequence,
                1,
                in_place=True,
                key_heads=hk,
                value_heads=hv,
                **(cfg or dict(value_tile=16, threads=32, prefetch_qk=True)),
            )
        elif role == "gated_norm":
            fn = invoke(_compile_gated_norm, 1, heads=hv, gate="sigmoid")
        else:
            raise ValueError(f"Unknown GDN role: {role}")
        return static_rows(fn)

    def qsa_factory(role):
        if role == "index_query":
            fn = invoke(qsa.index_query, 1, capacity=ctx, dynamic_rows=False)
        elif role == "index_compress":
            fn = invoke(qsa.index_compress, 1, ctx, mrope=True, dynamic_rows=False)
        elif role == "index_pending":
            fn = invoke(qsa.index_pending, 1, dynamic_rows=False)
        elif role == "index_scores":
            fn = invoke(
                qsa.index_scores,
                1,
                ctx,
                dynamic_rows=False,
                stripes=8,
                query_major=True,
                query_tile=4,
                key_tile=64,
            )
        elif role == "select_partial":
            fn = invoke(
                qsa_selection.select_streaming,
                1,
                ctx,
                False,
                parts=2,
                query_major=True,
                dense_scores=True,
                direct_blocks=2048,
            )
        elif role == "select_merge":
            fn = invoke(
                qsa_selection.merge,
                1,
                2,
                False,
                threads=256,
                warp_sort=True,
                score_capacity=ctx,
                direct_blocks=2048,
            )
        elif role == "qk_norm":
            fn = invoke(
                qsa.attn_qk_norm_warp_fast, 1, capacity=ctx, dynamic_rows=False, query_heads=qh
            )
        elif role == "kv_store":
            fn = invoke(qsa.kv_store, 1, ctx, dynamic_rows=False)
        elif role == "sparse_attn":
            fn = invoke(
                qsa_attention.sparse_attention,
                1,
                ctx,
                splits=8,
                packed=True,
                block_size=32,
                threads=128,
                single_buffer=True,
                split_size=256,
                dynamic_rows=False,
                skip_empty=True,
                async_scales=True,
                vector_dequant=True,
                explicit_barriers=True,
                query_heads=qh,
            )
        elif role == "sparse_merge":
            fn = invoke(
                qsa.sparse_merge,
                1,
                splits=8,
                dynamic_rows=False,
                split_size=256,
                query_heads=qh,
            )
        else:
            raise ValueError(f"Unknown QSA role: {role}")
        return static_rows(fn)

    def ple_factory(role):
        if role == "ple_conv":
            fn = invoke(
                ple.ple_conv, 1, hc_w, taps=4, dilation=3, dtype="float16", dynamic_rows=False
            )
        elif role == "ple_history":
            fn = invoke(ple.ple_history, 1, hc_w, history=9, dtype="float16", dynamic_rows=False)
        elif role == "ple_add":
            fn = invoke(qwen4.ple_add, 1, hc_w, dynamic_rows=False)
        else:
            raise ValueError(f"Unknown PLE role: {role}")
        return static_rows(fn)

    kernels = {k["name"]: k for k in b.aot.kernels}
    private = PrivateRows(w, ROW_BUFFERS, SCRATCH, state_role, LANES, len(b.text["layer_types"]))
    layers = []
    ple_entries = []

    for layer, kind in enumerate(b.text["layer_types"]):
        if layer == 1:
            for role in ("ple_conv", "ple_history", "ple_add"):
                old = kernels[f"qwen4_rows/layer1/ple_private/{role}"]
                pointers = b.aot.compiler.pointers(old)
                fn = ple_factory(role)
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
                        pointers.update(
                            {
                                key: dict(kind="buffer", name=f"L{layer}_{val}")
                                for key, val in dict(
                                    LogK="GdnLogKey",
                                    LogD="GdnLogDelta",
                                    LogG="GdnLogGate",
                                    Count="GdnLogCount",
                                ).items()
                            }
                        )
                    if name == "conv":
                        pointers["History"] = pointers["HI"]
                    fn = gdn_factory(name, cfg)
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
                fn = qsa_factory(name)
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
