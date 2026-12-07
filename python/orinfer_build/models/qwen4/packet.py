"""Qwen4 address-table packet boundaries and indirect packet-graph compilation."""

import math
import re

from orinfer_build.compiler.compile import compile_function, instantiate, primitive
from orinfer_build.compiler.packet_graph import build as shared_packet_graph
from orinfer_build.compiler.private_rows import wrap_private
from orinfer_build.models.qwen4.parallel import LANES, TABLE

# Shared with crates/orinfer-models/src/qwen4/mod.rs::PACKET_COLUMNS.
COLUMNS = (
    "Input",
    "Token",
    "TokenStatus",
    "Logits",
    "Step",
    "Positions",
    "SeqLength",
    "SegmentLength",
    "LastIndex",
    "Requests",
    "MRopePositions",
    "Features",
    "FeatureIndex",
    "PleInput",
    "MtpTargetHidden",
)
ROW_BUFFERS = {"Embed", "Hidden", "Ple", "HeadResidual", "HeadLogits", "Pairs"}


def build(b):
    from kernels.cuda.model import control, flash_control, packet_io, qwen35, qwen4
    from kernels.cuda.vision.features import overlay
    from kernels.shared.rows import static_rows

    w = b.weights
    hc_w = 4 * b.h
    base = LANES * len(b.text["layer_types"]) * len(b.state_columns)
    w.buffers[TABLE]["shape"] = [base + LANES * len(COLUMNS)]
    kernels = {k["name"]: k for k in b.aot.kernels}

    def invoke(factory, *args, **kwargs):
        return static_rows(instantiate(factory, *args, **kwargs))

    def emit(role, function, pointers):
        pointers = {
            key: dict(kind="buffer", name=value) if isinstance(value, str) else value
            for key, value in pointers.items()
        }
        modes = {}
        for buffer in function.buffer_map.values():
            if buffer.name not in pointers:
                continue
            name = pointers[buffer.name]["name"]
            modes[buffer.name] = (
                "weight"
                if w.buffers[name].get("data") is not None
                else "row"
                if name in ROW_BUFFERS
                else "private",
                name,
            )
        wrapped, bindings = wrap_private(
            function, LANES, modes, COLUMNS, pointers, TABLE, table_offset=base * 8
        )
        b.emit(
            "packet/" + role,
            f"qwen4-packet-{role}-{b.h}-{b.v}-{b.context}",
            lambda wrapped=wrapped: compile_function(wrapped),
            bindings,
            LANES,
        )

    def existing(role, factory, *args, original=None, **kwargs):
        old = kernels["qwen4_rows/" + (original or role)]
        emit(role, invoke(factory, *args, **kwargs), b.aot.compiler.pointers(old))

    emit("tokens", invoke(packet_io.token_input), dict(Token="Token", Input="Input"))
    existing("prepare", qwen4.prepare, 1, b.context, mrope_input=True, original="begin/prepare")
    existing("embedding", qwen35.embedding, 1, b.v, b.h, original="begin/embedding")
    if b.vision is not None:
        existing(
            "overlay",
            overlay,
            1,
            b.h,
            b.context,
            b.vision["max_features"],
            original="begin/overlay",
        )
    b.emit(
        "packet/hc_init",
        f"qwen4-packet-hc-init-{b.h}",
        lambda: primitive(qwen4.hc_init, LANES, b.h, streams=4, dynamic_rows=True),
        dict(Embed="Embed", Hidden="Hidden"),
        LANES,
    )
    existing(
        "ple_gather", qwen4.ple_gather, 1, b.h, dynamic_rows=False, original="begin/ple_gather"
    )

    existing("advance", control.advance, 1, original="end/advance")
    if b.mtp:
        existing(
            "capture",
            flash_control.capture,
            1,
            hc_w,
            ring=4096,
            dynamic_rows=False,
            original="capture/hidden",
        )
    existing(
        "gather_last",
        qwen4.gather_hc_last,
        1,
        hc_w,
        dynamic_rows=False,
        original="gather/gather_last",
    )
    emit(
        "outputs",
        invoke(packet_io.outputs, b.v),
        dict(
            Source="HeadLogits", Pair="Pairs", Logits="Logits", Token="Token", Status="TokenStatus"
        ),
    )


def build_indirect(b):
    columns = sorted(n for n, scope in b.weights.scopes.items() if scope == "sequence")
    hc_w = 4 * b.h
    copy_specs = [
        ("Token", "Input", 4),
        ("HeadLogits", "Logits", b.v * 4),
    ]
    if b.mtp:
        copy_specs.extend(
            [
                ("MtpToken", "MtpInput", 4),
                ("MtpLastResidual", "MtpCondition", hc_w * 2),
                ("MtpCondition", "MtpLastResidual", hc_w * 2),
                ("MtpLastHidden", "HeadHidden", b.h * 2),
                ("HeadLogits", "MtpLogits", b.v * 4),
                ("HeadLogits", "VerificationLogits", b.v * 4),
            ]
        )
    for destination in columns:
        if re.fullmatch(r"L\d+_History", destination):
            buffer = b.weights.buffers[destination]
            copy_specs.append(("HistoryOut", destination, math.prod(buffer["shape"]) * 2))
    b.packet_copies = copy_specs
    return shared_packet_graph(b)
