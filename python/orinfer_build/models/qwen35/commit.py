"""Batch exact-prefix restoration with the shared independent-owner wrapper."""

import hashlib
from kernels.cuda.model.gdn_sequence import gdn_commit_controlled
from kernels.cuda.model.speculation import select_prefix
from orinfer_build.compiler.compile import compile_function, instantiate
from orinfer_build.compiler.private_rows import wrap_private
from orinfer_build.models.qwen35.parallel import LANES

TABLE = "QwenCommitPointers"
COLUMNS = (
    "VerifyK",
    "VerifyG",
    "VerifyUpdate",
    "AcceptedInputs",
    "SegmentLength",
    "State",
    "HistoryPrefixes",
    "History",
)


def factory(role, hk, hv, channels, capacity, *, tokens=8):
    if role == "state":
        if capacity:
            from kernels.cuda.model.gdn_deferred import commit

            kwargs = dict(key_heads=hk, value_heads=hv)
            if tokens != 8:
                kwargs["tokens"] = tokens
            fn = commit(capacity, **kwargs)
        else:
            fn = instantiate(gdn_commit_controlled, tokens, key_heads=hk, value_heads=hv)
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
    elif role == "history":
        fn = instantiate(select_prefix, tokens, 3 * channels, "float16")
        mapping = dict(Prefix="HistoryPrefixes", Count="AcceptedInputs", State="History")
    else:
        raise ValueError("Unknown commit role")
    roles = {name: ("private", identity) for name, identity in mapping.items()}
    return fn, roles


def build(b, *, verify=8, key_prefix="commit-rows-", has_ple_qsa=False):
    layers = len(b.text["layer_types"])
    table = b.mtp.get("verification_table")
    columns = table["columns"] if table else COLUMNS
    target = table["buffer"] if table else TABLE
    decode = b.gdn_execution["decode"]
    capacity = decode["capacity"] if decode["kind"] == "deferred" else 0
    if not table:
        b.weights.fixed(target, "u64", [LANES * layers * len(columns)])

    def emit_commit(layer, role, fn, roles):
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
            key_prefix + hashlib.sha256(str(wrapped).encode()).hexdigest(),
            lambda wrapped=wrapped: compile_function(wrapped),
            bindings,
            LANES,
        )

    for layer, kind in enumerate(b.text["layer_types"]):
        if has_ple_qsa and layer == 1:
            emit_commit(
                1,
                "ple_history",
                instantiate(select_prefix, verify, 9 * 4 * b.h, "float16"),
                {
                    "Prefix": ("private", "PleHistoryPrefix"),
                    "Count": ("private", "AcceptedInputs"),
                    "State": ("private", "PleHistory"),
                },
            )
        if kind == "linear_attention":
            for role in ("state", "history"):
                fn, roles = factory(role, b.hk, b.hv, b.qkv, capacity, tokens=verify)
                emit_commit(layer, role, fn, roles)
        elif has_ple_qsa:
            emit_commit(
                layer,
                "pending",
                instantiate(select_prefix, verify, 4 * 128, "float16"),
                {
                    "Prefix": ("private", "PendingPrefix"),
                    "Count": ("private", "AcceptedInputs"),
                    "State": ("private", "Pending"),
                },
            )
