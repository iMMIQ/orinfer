"""Coalesce SP8 FFN/Attention AllGathers and shard Compressor partials on A2 plans.

Applies three bit-exact graph transforms to TP8 sequence-parallel packets:
1. FFN 4x AllGather (indices, weights, A8 activation, scale) -> 1x packed AllGather
   using `transport.pack_routed_quantized` + `transport.unpack_routed_metadata`
   with zero-copy strided reads in `dense.projection` and `expert.gather_split`.
2. Attention 3x AllGather (kv.rope, q.norm.quant, q.norm.quant.scale) -> 1x packed
   AllGather using `transport.pack_attn_shared` + `transport.unpack_attn_shared`.
3. Replicated Compressor `floating.partials` + `floating.reduce_partials`
   (`compress.wkv`, `compress.wgate`) -> SP8 local `rows // 8` compute + 1x paired
   BF16 AllGather (`transport.pack_pair_bf16` / `transport.unpack_pair_bf16`).
"""

from copy import deepcopy
from importlib import import_module
import json
import math

from orinfer_build.common.files import atomic_json
from orinfer_build.contracts.ascend.geometry import physical_shapes
from orinfer_build.contracts.row_contract import expression, resolve
from orinfer_build.models.deepseek_v41.batch import compile_task
from orinfer_build.models.deepseek_v41.fuse_ffn_collectives import (
    activation_readers,
    strided_task,
    zero_view,
)

SIZES = {"i8": 1, "i32": 4, "bf16": 2, "f16": 2, "f32": 4}


def _match_ffn_4gather(steps, index, definitions, capacity, ranks):
    chain = steps[index : index + 4]
    if [s["op"] for s in chain] != ["gather", "gather", "gather", "gather"]:
        return None
    if any(s.get("trace_only") for s in chain):
        return None
    g_idx, g_wt, g_act, g_sc = chain
    if (
        not g_idx["source"].endswith(".router.indices")
        or not g_wt["source"].endswith(".router.weights")
        or not g_sc["source"].endswith(".scale")
        or not g_idx.get("int32")
        or not g_wt.get("fp32")
        or not g_act.get("int32")
        or not g_sc.get("fp32")
    ):
        return None
    count = (capacity + ranks - 1) // ranks
    routes = g_idx["elements"] // count
    width = (g_act["elements"] // count) * 4
    if routes < 8 or routes % 8 or width < 32 or width % 32:
        return None
    for gather, cols in ((g_idx, routes), (g_wt, routes), (g_act, width // 4), (g_sc, 1)):
        if gather["elements"] != count * cols or "elements_expression" not in gather:
            return None
        if any(
            resolve(gather["elements_expression"], m) != ((m + ranks - 1) // ranks) * cols
            for m in (1, 7, 8, 9, 128, capacity)
        ):
            return None
    x_src = zero_view(g_act["source"], definitions)
    x_dst = zero_view(g_act["destination"], definitions)
    return dict(
        width=width,
        routes=routes,
        source=[x_src, g_sc["source"], g_idx["source"], g_wt["source"]],
        destination=[x_dst, g_sc["destination"], g_idx["destination"], g_wt["destination"]],
    )


def _match_attn_3gather(steps, index, describe, definitions, capacity, ranks):
    chain = steps[index : index + 4]
    if [s["op"] for s in chain] != ["gather", "kernel", "gather", "gather"]:
        return None
    g_kv, scatter, g_q, g_sc = chain
    if any(s.get("trace_only") for s in (g_kv, g_q, g_sc)):
        return None
    if (
        not g_kv["source"].endswith(".kv.rope")
        or describe(scatter)["op"] != "private_rows.kv_int8_scatter"
        or not g_sc["source"].endswith(".q.norm.quant.scale")
        or not g_q.get("int32")
        or not g_sc.get("fp32")
    ):
        return None
    count = (capacity + ranks - 1) // ranks
    kv_width = g_kv["elements"] // count
    q_width = (g_q["elements"] // count) * 4
    if kv_width != 512 or q_width != 1280:
        return None
    for gather, cols in ((g_kv, kv_width), (g_q, q_width // 4), (g_sc, 1)):
        if gather["elements"] != count * cols or "elements_expression" not in gather:
            return None
    q_src = zero_view(g_q["source"], definitions)
    q_dst = zero_view(g_q["destination"], definitions)
    return dict(
        kv_width=kv_width,
        q_width=q_width,
        scatter=scatter,
        source=[g_kv["source"], q_src, g_sc["source"]],
        destination=[g_kv["destination"], q_dst, g_sc["destination"]],
    )


def _match_compressor_pair(steps, index, describe, definitions, capacity):
    chain = steps[index : index + 4]
    if any(s["op"] != "kernel" for s in chain):
        return None
    specs = [describe(s) for s in chain]
    if [sp["op"] for sp in specs] != [
        "floating.partials",
        "floating.reduce_partials",
        "floating.partials",
        "floating.reduce_partials",
    ]:
        return None
    p1, r1, p2, r2 = chain
    if (
        not r1["buffers"][-1].endswith(".compress.wkv")
        or not r2["buffers"][-1].endswith(".compress.wgate")
        or p1["buffers"][0] != p2["buffers"][0]
    ):
        return None
    if (
        specs[0]["parameters"].get("rows") != capacity
        or specs[2]["parameters"].get("rows") != capacity
    ):
        return None
    local_in = p1["buffers"][0].replace("batch.prefill.m2048.", "batch.prefill.sequence.m2048.")
    if local_in == p1["buffers"][0] or local_in not in definitions:
        return None
    # Verify this packet actually populated local_in and gathered it into p1["buffers"][0]
    # with no intervening overwrite of local_in.
    gathered = False
    for prev in reversed(steps[:index]):
        if (
            prev["op"] == "gather"
            and prev.get("source") == local_in
            and prev.get("destination") == p1["buffers"][0]
        ):
            gathered = True
            break
        if prev["op"] == "kernel" and local_in in prev.get("buffers", [])[-2:]:
            break
    if not gathered:
        return None
    return dict(
        local_in=local_in,
        width=specs[0]["parameters"]["output"],
        steps=chain,
        specs=specs,
    )


def _split_engram14_buffers(model):
    """Give Layer 14 its own engram H2D buffers so lookahead overlaps Layers 0..13."""
    split_packets = 0
    for rank in model["ranks"]:
        definitions = {b["name"]: b for b in rank["buffers"]}

        def ensure_buf(src_name, dst_name):
            if dst_name in definitions:
                return
            defn = deepcopy(definitions[src_name])
            defn["name"] = dst_name
            if "view" in defn and "parent" in defn["view"]:
                defn["view"]["parent"] = defn["view"]["parent"].replace(".engram.", ".engram14.")
            definitions[dst_name] = defn
            rank["buffers"].append(defn)

        for packet in rank["packets"]:
            if packet.get("batch_decode") or packet.get("role", "target") != "target":
                continue
            body = packet.get("body", [])
            lookup_idx = next(
                (i for i, s in enumerate(body) if s.get("op") == "lookup" and s.get("layer") == 14),
                None,
            )
            if lookup_idx is None:
                continue
            step = body[lookup_idx]
            if ".engram14." in step["values"]:
                continue
            old_vals, old_scales, old_mask = step["values"], step["scales"], step["mask"]
            new_vals = old_vals.replace(".engram.", ".engram14.")
            new_scales = old_scales.replace(".engram.", ".engram14.")
            new_mask = old_mask.replace(".engram.", ".engram14.")
            ensure_buf(old_vals, new_vals)
            ensure_buf(old_scales, new_scales)
            ensure_buf(old_mask, new_mask)
            old_seq_mask = old_mask.replace("batch.prefill.m", "batch.prefill.sequence.m")
            new_seq_mask = new_mask.replace("batch.prefill.m", "batch.prefill.sequence.m")
            if old_seq_mask in definitions:
                ensure_buf(old_seq_mask, new_seq_mask)
            step["values"] = new_vals
            step["scales"] = new_scales
            step["mask"] = new_mask
            remap = {
                old_vals: new_vals,
                old_scales: new_scales,
                old_mask: new_mask,
                old_seq_mask: new_seq_mask,
            }
            for later in body[lookup_idx + 1 :]:
                if later.get("op") == "lookup":
                    break
                if "buffers" in later:
                    later["buffers"] = [remap.get(b, b) for b in later["buffers"]]
            if rank["rank"] == 0:
                split_packets += 1
    return split_packets


def _shard_engram1_h2d(model, ranks):
    """Shard Layer-1 Engram PCIe H2D 8-way per rank + HCCS AllGather on SP8 packets.

    Cuts Layer-1 host-to-device PCIe burst 8x (14.1 MB -> 1.76 MB per card) so DMA
    completes well within Layer 0 and eliminates cross-rank PCIe contention skew.
    """
    sharded = 0
    for rank in model["ranks"]:
        definitions = {b["name"]: b for b in rank["buffers"]}

        def ensure_local(name, size):
            defn = dict(name=name, bytes=size)
            if name not in definitions:
                definitions[name] = defn
                rank["buffers"].append(defn)
            elif definitions[name] != defn:
                raise ValueError("Conflicting sharded engram buffer: " + name)
            return name

        for packet in rank["packets"]:
            if (
                packet.get("batch_decode")
                or packet.get("role", "target") != "target"
                or packet.get("max_rows") is not None
            ):
                continue
            capacity = packet["rows"]
            if capacity % ranks != 0:
                continue
            local = capacity // ranks
            body = packet.get("body", [])
            lookup_idx = next(
                (i for i, s in enumerate(body) if s.get("op") == "lookup" and s.get("layer") == 1),
                None,
            )
            if lookup_idx is None:
                continue
            step = body[lookup_idx]
            if step.get("sharded_ranks"):
                continue
            full_values = step["values"]
            full_scales = step["scales"]
            local_values = ensure_local(
                full_values.replace("batch.prefill.m", "batch.prefill.sequence.m") + ".local",
                local * 24 * 256,
            )
            local_scales = ensure_local(
                full_scales.replace("batch.prefill.m", "batch.prefill.sequence.m") + ".local",
                local * 24 * 32,
            )
            new_lookup = dict(
                step,
                values=local_values,
                scales=local_scales,
                sharded_ranks=ranks,
            )
            g_values = dict(
                op="gather",
                source=local_values,
                destination=full_values,
                elements=local * 24 * 64,
                fp32=False,
                int32=True,
                elements_expression=expression(f"((m + {ranks - 1}) // {ranks}) * {24 * 64}"),
            )
            g_scales = dict(
                op="gather",
                source=local_scales,
                destination=full_scales,
                elements=local * 24 * 8,
                fp32=True,
                int32=False,
                elements_expression=expression(f"((m + {ranks - 1}) // {ranks}) * {24 * 8}"),
            )
            packet["body"] = (
                body[:lookup_idx] + [new_lookup, g_values, g_scales] + body[lookup_idx + 1 :]
            )
            if rank["rank"] == 0:
                sharded += 1
    return sharded


def _overlap_sp_schedule(model, describe):
    """Add bit-exact Fork/Switch/Join stream overlaps across all target layers.

    1. Overlap `private_rows.kv_int8_scatter` (aux) with subsequent disjoint
       Q-gather / wq_b / partial_rope / query alltoallv steps (main).
    2. Overlap `floating.partials(router) + routing.reduce_route` (aux) with
       `gather(ffn.act) + gather(ffn.scale)` (main) immediately after
       `model_ops.norm_quant_split`.
    3. Overlap `routing_parallel.restore` (aux) with `routing_parallel.pack` +
       `expert.gather_split` + GMM1 + `expert.finish_split` + GMM2 (main).
    """
    counts = dict(kv_scatter=0, router_gather=0, moe_restore=0)

    def op_name(step):
        if step.get("op") == "kernel":
            spec = describe(step)
            return spec["op"] if spec else ""
        return step.get("op", "")

    def step_buffers(step):
        bufs = set(step.get("buffers", ()))
        for k in (
            "source",
            "destination",
            "input",
            "output",
            "weights",
            "scales",
            "assist",
            "groups",
            "token",
            "partial",
        ):
            v = step.get(k)
            if isinstance(v, str):
                bufs.add(v)
        return bufs

    for rank in model["ranks"]:
        for packet in rank["packets"]:
            if packet.get("batch_decode") or packet.get("role", "target") != "target":
                continue
            body = packet.get("body", [])
            out = []
            stack = []  # False = on aux branch, True = on main branch
            i = 0
            n = len(body)
            while i < n:
                s = body[i]
                op = s.get("op")
                if op == "fork":
                    stack.append(False)
                    out.append(s)
                    i += 1
                    continue
                if op == "switch":
                    if stack:
                        stack[-1] = True
                    out.append(s)
                    i += 1
                    continue
                if op == "join":
                    if stack:
                        stack.pop()
                    out.append(s)
                    i += 1
                    continue
                on_main = all(stack)

                # 1. Overlap kv_int8_scatter (aux) with disjoint Q/wq_b/alltoallv steps (main).
                if on_main and len(stack) < 7 and op_name(s) == "private_rows.kv_int8_scatter":
                    kv_bufs = step_buffers(s)
                    k = i + 1
                    while k < n:
                        nxt = body[k]
                        nop = nxt.get("op")
                        kname = op_name(nxt)
                        if nop in (
                            "fork",
                            "switch",
                            "join",
                            "lookup",
                            "embed",
                            "snapshot",
                            "decoder_rows",
                            "limit_rows",
                            "route",
                        ):
                            break
                        if kname.startswith("private_rows."):
                            break
                        if any(b in kv_bufs or ".kv." in b for b in step_buffers(nxt)):
                            break
                        k += 1
                    if k - (i + 1) >= 2:
                        out.append(dict(op="fork"))
                        out.append(s)
                        out.append(dict(op="switch"))
                        out.extend(body[i + 1 : k])
                        out.append(dict(op="join"))
                        if rank["rank"] == 0:
                            counts["kv_scatter"] += 1
                        i = k
                        continue

                # 2. Overlap router compute (aux) with ffn.act/scale AllGathers (main).
                if (
                    on_main
                    and len(stack) < 7
                    and i + 6 < n
                    and op_name(s) == "model_ops.norm_quant_split"
                    and op_name(body[i + 1]) == "floating.partials"
                    and op_name(body[i + 2]) == "routing.reduce_route"
                    and body[i + 3].get("op") == "gather"
                    and body[i + 3].get("source", "").endswith(".router.indices")
                    and body[i + 4].get("op") == "gather"
                    and body[i + 4].get("source", "").endswith(".router.weights")
                    and body[i + 5].get("op") == "gather"
                    and body[i + 6].get("op") == "gather"
                    and body[i + 6].get("source", "").endswith(".scale")
                    and not any(body[i + j].get("trace_only") for j in range(3, 7))
                ):
                    out.append(s)
                    out.append(dict(op="fork"))
                    out.append(body[i + 1])
                    out.append(body[i + 2])
                    out.append(dict(op="switch"))
                    out.append(body[i + 5])
                    out.append(body[i + 6])
                    out.append(dict(op="join"))
                    out.append(body[i + 3])
                    out.append(body[i + 4])
                    if rank["rank"] == 0:
                        counts["router_gather"] += 1
                    i += 7
                    continue

                # 3. Overlap routing_parallel.restore (aux) with pack + gather + GMM1 + finish + GMM2 (main).
                if (
                    on_main
                    and len(stack) < 7
                    and i + 5 < n
                    and op_name(s) == "routing_parallel.pack"
                    and op_name(body[i + 1]) == "routing_parallel.restore"
                    and op_name(body[i + 2])
                    in ("expert.gather_split", "memory.gather_quantized_active")
                    and body[i + 3].get("op") in ("w4_a4", "w8", "w4")
                    and op_name(body[i + 4])
                    in ("expert.finish_split", "model_ops.swiglu_packed_quant_active_p20")
                    and body[i + 5].get("op") in ("w4_a4", "w8", "w4")
                ):
                    out.append(dict(op="fork"))
                    out.append(body[i + 1])
                    out.append(dict(op="switch"))
                    out.append(s)
                    out.append(body[i + 2])
                    out.append(body[i + 3])
                    out.append(body[i + 4])
                    out.append(body[i + 5])
                    out.append(dict(op="join"))
                    if rank["rank"] == 0:
                        counts["moe_restore"] += 1
                    i += 6
                    continue

                out.append(s)
                i += 1
            packet["body"] = out
    return counts


def build(
    plan,
    output,
    workers=4,
    model_dir=None,
    fuse_ffn=True,
    fuse_attn=True,
    shard_compressor=True,
    split_engram14=True,
    shard_engram1=True,
    overlap_schedule=True,
):
    from kernels.shared.rows import row_count
    from orinfer_build.models.deepseek_v41.transform import (
        compile_and_replace,
        finalize_plan,
        stage_plan,
    )

    model, base, describe = stage_plan(plan, output, workers=workers)
    ranks = len(model["ranks"])
    tasks, strided, geometries = {}, {}, {}
    original_selections = deepcopy(model.get("row_selections", {}))
    selections = model.setdefault("row_selections", {})
    stats = dict(
        ffn_fused=0,
        attn_fused=0,
        compressor_sharded=0,
        engram14_split=0,
        engram1_sharded=0,
    )

    def register(source):
        identity = json.dumps(source, sort_keys=True)
        if identity not in tasks:
            tasks[identity] = dict(source, key=f"@sp_opt{len(tasks)}")
        return tasks[identity]["key"]

    def transport(name, args, specs):
        return register(
            dict(
                module="kernels.ascend.transport",
                name=name,
                arguments=args,
                specs=specs,
                capacity=args["rows"],
                dynamic={"rows": 1},
            )
        )

    def stride_manifest(old, stride):
        key = (old, stride)
        if key not in strided:
            spec = describe(dict(op="kernel", manifest=old))
            replacement = register(strided_task(spec, stride))
            strided[key] = replacement
            variants = []
            for variant in original_selections.get(old, []):
                variant = deepcopy(variant)
                variant["kernels"] = [stride_manifest(k, stride) for k in variant["kernels"]]
                variants.append(variant)
            if variants:
                if replacement in selections and selections[replacement] != variants:
                    raise ValueError("Equivalent strided slots have different row selections")
                selections[replacement] = variants
        return strided[key]

    def local_floating(spec, count):
        args = {k: v for k, v in spec["parameters"].items() if not k.startswith("_")}
        args["rows"] = count
        key = json.dumps([spec["op"], args], sort_keys=True)
        if key not in geometries:
            module, name = spec["op"].split(".")
            factory = getattr(import_module("kernels.ascend." + module), name)
            geometries[key] = physical_shapes(
                factory(**dict(args, rows=row_count(count, True))), count
            )
        specs = deepcopy(spec["operands"])
        for op_spec, shape in zip(specs, geometries[key], strict=True):
            op_spec["shape"] = shape
        module, name = spec["op"].split(".")
        return (
            register(
                dict(
                    module="kernels.ascend." + module,
                    name=name,
                    arguments=args,
                    specs=specs,
                    capacity=count,
                    dynamic={"rows": 1},
                    grid_limit=spec["parameters"].get("_grid_limit", 64),
                )
            ),
            specs,
        )

    for rank in model["ranks"]:
        definitions = {b["name"]: b for b in rank["buffers"]}

        def define(name, size, view=None):
            defn = dict(name=name, bytes=size)
            if view is not None:
                defn["view"] = view
            if name not in definitions:
                definitions[name] = defn
                rank["buffers"].append(defn)
            elif definitions[name] != defn:
                raise ValueError("Conflicting SP opt buffer: " + name)
            return name

        for packet in rank["packets"]:
            if packet.get("batch_decode") or packet.get("role", "target") != "target":
                continue
            capacity = packet["rows"]
            if capacity % ranks != 0:
                continue
            local = capacity // ranks
            old = packet["body"]
            replacements_map = {}
            consumer_edits = {}
            index = 0
            while index < len(old):
                # 1. FFN 4-gather fusion
                ffn = (
                    _match_ffn_4gather(old, index, definitions, capacity, ranks)
                    if fuse_ffn
                    else None
                )
                if ffn is not None:
                    width, routes = ffn["width"], ffn["routes"]
                    pitch = ((width // 4 + 2 * routes + 8) // 8) * 8
                    prefix = f"collective.routed.m{capacity}.w{width}.r{routes}"
                    send = define(prefix + ".send", local * pitch * 4)
                    receive = define(prefix + ".receive", ranks * local * pitch * 4)
                    activation = define(
                        prefix + ".activation",
                        capacity * pitch * 4,
                        dict(parent=receive, offset=0),
                    )
                    readers = activation_readers(
                        old + packet["head"],
                        index + 4,
                        ffn["destination"][0],
                        ffn["source"][:2],
                        definitions,
                        describe,
                        model["batch"],
                    )
                    for reader in readers:
                        if reader >= len(old):
                            raise ValueError("Routed FFN activation reaches output head")
                        step = deepcopy(old[reader])
                        step["buffers"][0] = activation
                        for field in ("manifest", "uncompacted_manifest"):
                            if step.get(field):
                                step[field] = stride_manifest(step[field], pitch * 4)
                        if reader in consumer_edits and consumer_edits[reader] != step:
                            raise ValueError("Overlapping routed consumer edits")
                        consumer_edits[reader] = step
                    args = dict(rows=capacity, width=width, routes=routes, ranks=ranks)
                    pack = transport(
                        "pack_routed_quantized",
                        args,
                        [
                            dict(name="x", dtype="i8", shape=[local, width], access="read"),
                            dict(name="scales", dtype="f32", shape=[local], access="read"),
                            dict(name="indices", dtype="i32", shape=[local, routes], access="read"),
                            dict(name="weights", dtype="f32", shape=[local, routes], access="read"),
                            dict(name="out", dtype="i32", shape=[local, pitch], access="write"),
                        ],
                    )
                    unpack = transport(
                        "unpack_routed_metadata",
                        args,
                        [
                            dict(
                                name="source",
                                dtype="i32",
                                shape=[ranks * local, pitch],
                                access="read",
                            ),
                            dict(name="scales", dtype="f32", shape=[capacity], access="write"),
                            dict(
                                name="indices",
                                dtype="i32",
                                shape=[capacity, routes],
                                access="write",
                            ),
                            dict(
                                name="weights",
                                dtype="f32",
                                shape=[capacity, routes],
                                access="write",
                            ),
                        ],
                    )
                    replacements_map[index] = (
                        4,
                        [
                            dict(op="kernel", manifest=pack, buffers=[*ffn["source"], send]),
                            dict(
                                op="gather",
                                source=send,
                                destination=receive,
                                elements=local * pitch,
                                int32=True,
                                fp32=False,
                                elements_expression=expression(
                                    f"((m + {ranks - 1}) // {ranks}) * {pitch}"
                                ),
                            ),
                            dict(
                                op="kernel",
                                manifest=unpack,
                                buffers=[receive, *ffn["destination"][1:]],
                            ),
                        ],
                    )
                    if rank["rank"] == 0:
                        stats["ffn_fused"] += 1
                    index += 4
                    continue

                # 2. Attention 3-gather fusion
                attn = (
                    _match_attn_3gather(old, index, describe, definitions, capacity, ranks)
                    if fuse_attn
                    else None
                )
                if attn is not None:
                    kv_w, q_w = attn["kv_width"], attn["q_width"]
                    pitch = ((kv_w // 2 + q_w // 4 + 8) // 8) * 8
                    prefix = f"collective.attn_shared.m{capacity}.kv{kv_w}.q{q_w}"
                    send = define(prefix + ".send", local * pitch * 4)
                    receive = define(prefix + ".receive", ranks * local * pitch * 4)
                    args = dict(rows=capacity, kv_width=kv_w, q_width=q_w, ranks=ranks)
                    pack = transport(
                        "pack_attn_shared",
                        args,
                        [
                            dict(name="kv", dtype="bf16", shape=[local, kv_w], access="read"),
                            dict(name="q", dtype="i8", shape=[local, q_w], access="read"),
                            dict(name="scales", dtype="f32", shape=[local], access="read"),
                            dict(name="out", dtype="i32", shape=[local, pitch], access="write"),
                        ],
                    )
                    unpack = transport(
                        "unpack_attn_shared",
                        args,
                        [
                            dict(
                                name="source",
                                dtype="i32",
                                shape=[ranks * local, pitch],
                                access="read",
                            ),
                            dict(name="kv", dtype="bf16", shape=[capacity, kv_w], access="write"),
                            dict(name="q", dtype="i8", shape=[capacity, q_w], access="write"),
                            dict(name="scales", dtype="f32", shape=[capacity], access="write"),
                        ],
                    )
                    replacements_map[index] = (
                        4,
                        [
                            dict(op="kernel", manifest=pack, buffers=[*attn["source"], send]),
                            dict(
                                op="gather",
                                source=send,
                                destination=receive,
                                elements=local * pitch,
                                int32=True,
                                fp32=False,
                                elements_expression=expression(
                                    f"((m + {ranks - 1}) // {ranks}) * {pitch}"
                                ),
                            ),
                            dict(
                                op="kernel",
                                manifest=unpack,
                                buffers=[receive, *attn["destination"]],
                            ),
                            attn["scatter"],
                        ],
                    )
                    if rank["rank"] == 0:
                        stats["attn_fused"] += 1
                    index += 4
                    continue

                # 3. Compressor SP8 sharding
                comp = (
                    _match_compressor_pair(old, index, describe, definitions, capacity)
                    if shard_compressor
                    else None
                )
                if comp is not None:
                    w = comp["width"]
                    p1, r1, p2, r2 = comp["steps"]
                    sp_p1, sp_r1, sp_p2, sp_r2 = comp["specs"]
                    m_p1, ops_p1 = local_floating(sp_p1, local)
                    m_r1, ops_r1 = local_floating(sp_r1, local)
                    m_p2, ops_p2 = local_floating(sp_p2, local)
                    m_r2, ops_r2 = local_floating(sp_r2, local)
                    p1_shape = "x".join(map(str, ops_p1[2]["shape"]))
                    p2_shape = "x".join(map(str, ops_p2[2]["shape"]))
                    part_wkv = define(
                        f"sequence.compress.wkv.partials.m{local}.s{p1_shape}",
                        math.prod(ops_p1[2]["shape"]) * SIZES[ops_p1[2]["dtype"]],
                    )
                    part_wgate = define(
                        f"sequence.compress.wgate.partials.m{local}.s{p2_shape}",
                        math.prod(ops_p2[2]["shape"]) * SIZES[ops_p2[2]["dtype"]],
                    )
                    out_dtype = ops_r1[1]["dtype"]
                    if ops_r2[1]["dtype"] != out_dtype or out_dtype not in ("bf16", "f32"):
                        raise ValueError("Unsupported compressor output dtype: " + out_dtype)
                    elem_bytes = SIZES[out_dtype]
                    loc_wkv = define(
                        f"sequence.compress.wkv.m{local}.w{w}.{out_dtype}",
                        local * w * elem_bytes,
                    )
                    loc_wgate = define(
                        f"sequence.compress.wgate.m{local}.w{w}.{out_dtype}",
                        local * w * elem_bytes,
                    )
                    send = define(
                        f"collective.compress.m{capacity}.w{w}.{out_dtype}.send",
                        local * w * 2 * elem_bytes,
                    )
                    recv = define(
                        f"collective.compress.m{capacity}.w{w}.{out_dtype}.recv",
                        ranks * local * w * 2 * elem_bytes,
                    )
                    args = dict(rows=capacity, width=w, ranks=ranks)
                    pair_suffix = "fp32" if out_dtype == "f32" else "bf16"
                    pack = transport(
                        f"pack_pair_{pair_suffix}",
                        args,
                        [
                            dict(name="first", dtype=out_dtype, shape=[local, w], access="read"),
                            dict(name="second", dtype=out_dtype, shape=[local, w], access="read"),
                            dict(name="out", dtype=out_dtype, shape=[local, w * 2], access="write"),
                        ],
                    )
                    unpack = transport(
                        f"unpack_pair_{pair_suffix}",
                        args,
                        [
                            dict(
                                name="source",
                                dtype=out_dtype,
                                shape=[ranks * local, w * 2],
                                access="read",
                            ),
                            dict(
                                name="first", dtype=out_dtype, shape=[capacity, w], access="write"
                            ),
                            dict(
                                name="second", dtype=out_dtype, shape=[capacity, w], access="write"
                            ),
                        ],
                    )
                    row_expr = expression(f"(m + {ranks - 1}) // {ranks}")
                    replacements_map[index] = (
                        4,
                        [
                            dict(
                                op="kernel",
                                manifest=m_p1,
                                buffers=[comp["local_in"], p1["buffers"][1], part_wkv],
                                row_expression=row_expr,
                            ),
                            dict(
                                op="kernel",
                                manifest=m_r1,
                                buffers=[part_wkv, loc_wkv],
                                row_expression=row_expr,
                            ),
                            dict(
                                op="kernel",
                                manifest=m_p2,
                                buffers=[comp["local_in"], p2["buffers"][1], part_wgate],
                                row_expression=row_expr,
                            ),
                            dict(
                                op="kernel",
                                manifest=m_r2,
                                buffers=[part_wgate, loc_wgate],
                                row_expression=row_expr,
                            ),
                            dict(op="kernel", manifest=pack, buffers=[loc_wkv, loc_wgate, send]),
                            dict(
                                op="gather",
                                source=send,
                                destination=recv,
                                elements=local * w * 2,
                                fp32=(out_dtype == "f32"),
                                elements_expression=expression(
                                    f"((m + {ranks - 1}) // {ranks}) * {w * 2}"
                                ),
                            ),
                            dict(
                                op="kernel",
                                manifest=unpack,
                                buffers=[recv, r1["buffers"][-1], r2["buffers"][-1]],
                            ),
                        ],
                    )
                    if rank["rank"] == 0:
                        stats["compressor_sharded"] += 1
                    index += 4
                    continue

                index += 1

            if replacements_map or consumer_edits:
                body, i = [], 0
                while i < len(old):
                    if i in replacements_map:
                        span, new_steps = replacements_map[i]
                        body.extend(new_steps)
                        i += span
                    else:
                        body.append(consumer_edits.get(i, old[i]))
                        i += 1
                packet["body"] = body

    if split_engram14:
        stats["engram14_split"] = _split_engram14_buffers(model)
    if shard_engram1:
        stats["engram1_sharded"] = _shard_engram1_h2d(model, ranks)
    if overlap_schedule:
        stats["overlap_schedule"] = _overlap_sp_schedule(model, describe)

    if (
        not tasks
        and not stats["engram14_split"]
        and not stats["engram1_sharded"]
        and not any(stats.get("overlap_schedule", {}).values())
    ):
        raise ValueError("No SP collective or compressor optimizations matched")

    if tasks:
        replacements = compile_and_replace(
            model, tasks, base, workers, compiler=compile_task, include_uncompacted=True
        )
    else:
        replacements = {}
    referenced = {
        s.get(k)
        for r in model["ranks"]
        for p in r["packets"]
        for section in ("body", "head")
        for s in p.get(section, [])
        for k in ("manifest", "uncompacted_manifest")
    }
    model["row_selections"] = {
        replacements.get(slot, slot): [
            dict(v, kernels=[replacements.get(k, k) for k in v["kernels"]]) for v in variants
        ]
        for slot, variants in selections.items()
        if slot in referenced or replacements.get(slot, slot) in referenced
    }
    from orinfer_build.models.deepseek_v41.publication import manifests

    identities = {}
    for name in manifests(model):
        spec = json.loads((base / name).read_text())
        identities.setdefault(spec["op"], set()).add(spec["source_sha256"])
    mixed = {op for op, values in identities.items() if len(values) > 1}
    if mixed:
        from orinfer_build.models.deepseek_v41.build import rebuild_kernels

        convergence = base / "model-sp-opt.json"
        atomic_json(convergence, model)
        rebuild_kernels(convergence, workers, operators=mixed)
        model = json.loads(convergence.with_name("model-sp-opt-selected.json").read_text())
    return finalize_plan(
        model,
        base,
        output,
        model_dir=model_dir,
        report_name="sp-collectives-opt.json",
        report=dict(kernels=len(tasks), **stats),
    )


def main():
    from orinfer_build.models.deepseek_v41.transform import plan_parser

    parser = plan_parser(__doc__, default_workers=4)
    parser.add_argument("--no-ffn", action="store_true")
    parser.add_argument("--no-attn", action="store_true")
    parser.add_argument("--no-compressor", action="store_true")
    parser.add_argument("--no-split-engram14", action="store_true")
    parser.add_argument("--no-shard-engram1", action="store_true")
    parser.add_argument("--no-overlap-schedule", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.plan,
                args.output,
                args.compile_workers,
                args.model_dir,
                fuse_ffn=not args.no_ffn,
                fuse_attn=not args.no_attn,
                shard_compressor=not args.no_compressor,
                split_engram14=not args.no_split_engram14,
                shard_engram1=not args.no_shard_engram1,
                overlap_schedule=not args.no_overlap_schedule,
            )
        )
    )


if __name__ == "__main__":
    main()
