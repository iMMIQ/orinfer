"""Owner-parallel exact-prefix commit for Qwen4 (GDN + QSA pending + PLE history)."""

import hashlib
from kernels.cuda.model.gdn_sequence import gdn_commit_controlled
from kernels.cuda.model.speculation import select_prefix
from orinfer_build.compiler.compile import compile_function, instantiate
from orinfer_build.compiler.private_rows import wrap_private
from orinfer_build.models.qwen4.parallel import LANES

VERIFY = 24


def build(b):
    layers = len(b.text["layer_types"])
    table = b.mtp["verification_table"]
    columns = table["columns"]
    target = table["buffer"]
    decode = b.gdn_execution["decode"]
    capacity = decode["capacity"] if decode["kind"] == "deferred" else 0
    hc_w = 4 * b.h

    def emit_commit(layer, role, fn, mapping):
        roles = {name: ("private", identity) for name, identity in mapping.items()}
        wrapped, bindings = wrap_private(
            fn,
            LANES,
            roles,
            columns,
            {},
            target,
            table_offset=layer * len(columns) * 8,
            row_stride=layers * len(columns),
        )
        b.emit(
            f"commit/layer{layer}/{role}",
            "qwen4-commit-" + hashlib.sha256(str(wrapped).encode()).hexdigest(),
            lambda wrapped=wrapped: compile_function(wrapped),
            bindings,
            LANES,
        )

    for layer, kind in enumerate(b.text["layer_types"]):
        if layer == 1:
            emit_commit(
                1,
                "ple_history",
                instantiate(select_prefix, VERIFY, 9 * hc_w, "float16"),
                dict(Prefix="PleHistoryPrefix", Count="AcceptedInputs", State="PleHistory"),
            )
        if kind == "linear_attention":
            if capacity:
                from kernels.cuda.model.gdn_deferred import commit as gdn_def_commit

                fn_state = gdn_def_commit(capacity, key_heads=b.hk, value_heads=b.hv, tokens=VERIFY)
            else:
                fn_state = instantiate(
                    gdn_commit_controlled, VERIFY, key_heads=b.hk, value_heads=b.hv
                )
            mapping = dict(
                K="VerifyK",
                G="VerifyG",
                Update="VerifyUpdate",
                Accepted="AcceptedInputs",
                Length="SegmentLength",
                State="State",
            )
            if capacity:
                mapping.update(
                    LogK="GdnLogKey", LogD="GdnLogDelta", LogG="GdnLogGate", Count="GdnLogCount"
                )
            emit_commit(layer, "state", fn_state, mapping)
            emit_commit(
                layer,
                "history",
                instantiate(select_prefix, VERIFY, 3 * b.qkv, "float16"),
                dict(Prefix="HistoryPrefixes", Count="AcceptedInputs", State="History"),
            )
        else:
            emit_commit(
                layer,
                "pending",
                instantiate(select_prefix, VERIFY, 4 * 128, "float16"),
                dict(Prefix="PendingPrefix", Count="AcceptedInputs", State="Pending"),
            )
