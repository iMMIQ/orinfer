"""Owner-parallel M2..24 verification kernels for Qwen4 (GDN deferred + QSA + PLE)."""

import hashlib

from orinfer_build.compiler.compile import compile_function, instantiate as invoke
from orinfer_build.compiler.private_rows import PrivateRows
from orinfer_build.models.qwen35.causal_parallel import symbolic_rows
from orinfer_build.models.qwen35.parallel import deferred_gdn_pointers, geometry
from orinfer_build.models.qwen4.parallel import (
    LANES,
    ROW_BUFFERS,
    SCRATCH,
    ple_factory,
    qsa_factory,
    state_role,
)

TABLE = "Qwen4VerifyPointers"
OFFSET = "Qwen4VerifyRowOffset"
VERIFY = 24


def build(b):
    from kernels.cuda.model import flash_mtp, gdn_deferred, speculative_factors
    from kernels.cuda.model.gdn_sequence import _gdn_sequence
    from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep
    from kernels.cuda.operators.op09_gdn_gates import _compile_gates
    from kernels.cuda.operators.op17_gdn_gated_norm import _compile_gated_norm

    conv = geometry(b.row_tuner.gdn_convolution())
    hk, hv, qh, ctx, hc_w = b.hk, b.hv, b.qh, b.context, 4 * b.h
    decode = b.gdn_execution["decode"]

    factories = {
        "gates": lambda: invoke(_compile_gates, packed_ab=True, heads=hv),
        "history": lambda: invoke(flash_mtp.history_prefix, VERIFY, b.qkv, 3, dynamic_rows=True),
        "conv": lambda: invoke(
            gdn_conv_prep, 1, VERIFY, dynamic_tokens=True, key_heads=hk, value_heads=hv, **conv
        ),
        "recurrent": (
            (
                lambda: gdn_deferred.verification(
                    decode["capacity"],
                    key_heads=hk,
                    value_heads=hv,
                    tokens=VERIFY,
                    value_tile=32,
                    threads=128,
                    staged=True,
                )
            )
            if decode["kind"] == "deferred"
            else (
                lambda: invoke(
                    _gdn_sequence,
                    VERIFY,
                    value_tile=16,
                    threads=32,
                    compact=True,
                    dynamic_rows=True,
                    key_heads=hk,
                    value_heads=hv,
                )
            )
        ),
        "factors": lambda: invoke(
            speculative_factors.save_gdn_factors,
            VERIFY,
            dynamic_rows=True,
            key_heads=hk,
            value_heads=hv,
        ),
        "gated_norm": lambda: invoke(_compile_gated_norm, None, heads=hv, gate="sigmoid"),
        "ple_prefix": lambda: invoke(flash_mtp.history_prefix, VERIFY, hc_w, 9, dynamic_rows=True),
        "pending_prefix": lambda: invoke(flash_mtp.pending_prefix, VERIFY, dynamic_rows=True),
        **{
            role: (lambda r=role: ple_factory(r, VERIFY, hc_w, True))
            for role in ("ple_conv", "ple_history", "ple_add")
        },
        **{
            role: (lambda r=role: qsa_factory(r, VERIFY, ctx, qh, True))
            for role in (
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
            )
        },
    }

    b.weights.fixed(OFFSET, "i32", [1], "sequence")
    original = {k["name"]: k for k in b.aot.kernels}
    private = PrivateRows(
        b.weights,
        ROW_BUFFERS - {"PleAdd"},
        SCRATCH,
        state_role,
        LANES,
        len(b.text["layer_types"]),
        columns=(OFFSET, "SegmentLength", "AcceptedInputs"),
    )

    entries = []
    for layer, kind in enumerate(b.text["layer_types"]):
        if layer == 1:
            for role in ("ple_prefix", "ple_conv", "ple_history", "ple_add"):
                fn, variables = symbolic_rows(factories[role]())
                pointers = b.aot.compiler.pointers(original[f"qwen4_rows/verify/layer1/{role}"])
                modes, pointers = private.bind(
                    fn, pointers, extents=dict.fromkeys(variables, VERIFY)
                )
                entries.append((1, f"ple/{role}", fn, variables, modes, pointers))

        if kind == "linear_attention":
            for role in ("gates", "history", "conv", "recurrent", "factors", "gated_norm"):
                verify_role = role in ("history", "recurrent", "factors")
                src_name = f"qwen4_rows/{'verify/' if verify_role else ''}layer{layer}/{'' if verify_role else 'private/'}{role}"
                fn, variables = symbolic_rows(factories[role]())
                pointers = b.aot.compiler.pointers(original[src_name])
                if role == "recurrent" and decode["kind"] == "deferred":
                    pointers.update(deferred_gdn_pointers(layer))
                modes, pointers = private.bind(
                    fn, pointers, extents=dict.fromkeys(variables, VERIFY)
                )
                entries.append((layer, role, fn, variables, modes, pointers))
        else:
            for role in (
                "index_query",
                "index_compress",
                "pending_prefix",
                "index_pending",
                "index_scores",
                "select_partial",
                "select_merge",
                "qk_norm",
                "kv_store",
                "sparse_attn",
                "sparse_merge",
            ):
                fn, variables = symbolic_rows(factories[role]())
                pointers = b.aot.compiler.pointers(
                    original[f"qwen4_rows/verify/layer{layer}/{role}"]
                )
                modes, pointers = private.bind(
                    fn, pointers, extents=dict.fromkeys(variables, VERIFY)
                )
                entries.append((layer, role, fn, variables, modes, pointers))

    offsets, cursor, columns = private.layout()
    b.weights.buffers[SCRATCH]["shape"][0] = max(b.weights.buffers[SCRATCH]["shape"][0], cursor)
    layers = len(b.text["layer_types"])
    b.weights.fixed(TABLE, "u64", [LANES * layers * len(columns)])
    b.mtp["verification_table"] = dict(
        buffer=TABLE,
        columns=columns,
        row_offset=OFFSET,
        deferred=decode["kind"] == "deferred",
        attention=[],
    )
    print("QWEN4 VERIFY ROWS", len(columns), "columns", cursor, "scratch bytes/request", flush=True)

    for layer, role, fn, variables, modes, pointers in entries:
        wrapped, bindings = private.wrap(
            fn,
            modes,
            pointers,
            layer,
            TABLE,
            scalar_columns={v.name: ("SegmentLength", VERIFY) for v in variables},
            row_offset=OFFSET,
            row_capacity=4096,
        )
        key = "qwen4-verify-" + role + "-" + hashlib.sha256(str(wrapped).encode()).hexdigest()
        b.emit(
            f"verify_state/layer{layer}/{role}",
            key,
            lambda wrapped=wrapped, role=role: compile_function(
                wrapped,
                pass_configs={
                    "tl.disable_thread_storage_sync": True,
                    "tl.disable_shared_memory_reuse": True,
                }
                if role == "sparse_attn"
                else {},
            ),
            bindings,
            LANES,
        )
