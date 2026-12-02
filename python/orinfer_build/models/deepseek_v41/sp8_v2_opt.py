"""SP8 v2 bit-exact collective fusion, branch overlap, BF16 pipelining, Ping-Pong ReduceScatter, and Draft opt.

Operates on an existing TP8 owner-row A2 execution package (M=4096/6144/8192) and applies:
1. Packed scale AllGathers in Packet[3]:
   - Attention Q: norm_quant(1280) + 2x AllGather -> norm_quant_packed + 1x AllGather + unpack_packed_scale + strided wq_b
   - FFN: norm_quant_split(5120) + 2x AllGather -> norm_quant_split_packed + 1x AllGather + unpack_packed_scale + strided consumers
   (Eliminates 80 redundant 2KB scale AllGathers across 40 layers, 40 in Trunk L0..20.)
2. Free branch overlaps in Packet[3]:
   - Overlap gather(kv.rope) (40 layers) on the main branch behind side-branch wq_a + norm_quant(_packed).
   - Hoist transport.pack_router_pair (40 layers) into the router side branch behind FFN AllGather.
3. BF16 dense.projection pipelining overrides & Draft Packet[4] fast_sync mHC / direct_bf16 upgrades.
4. SP8 Split-Halves Ping-Pong ReduceScatter overlap in Packet[3] (zero extra MoE weight reads, zero extra HBM):
   - Attention: interleave_partial_rope(split_halves=True) + wo_a/wo_b(Half 0) + fork{wo_a/wo_b(Half 1)} switch{RS(Half 0)} join + RS(Half 1).
   - MoE: combine_a4_half(0) + fork{combine_a4_half(1)} switch{RS(Half 0)} join + RS(Half 1).
"""

from copy import deepcopy
import json
from pathlib import Path
import struct

from orinfer_build.contracts.row_contract import expression, resolve
from orinfer_build.models.deepseek_v41.expand_prefill import _write_constant
from orinfer_build.models.deepseek_v41.fuse_ffn_collectives import (
    activation_readers,
    strided_task,
    zero_view,
)
from orinfer_build.models.deepseek_v41.transform import (
    finalize_plan,
    plan_parser,
    stage_plan,
)


def _operand(name: str, dtype: str, shape: list[int], access: str = "read") -> dict:
    return {"name": name, "dtype": dtype, "shape": list(shape), "access": access}


def _step_buffers(step: dict) -> set[str]:
    out = set(step.get("buffers", ()))
    for key in ("source", "destination", "values", "scales", "mask", "workspace", "groups"):
        val = step.get(key)
        if isinstance(val, str):
            out.add(val)
    return out


def _ensure_buf(
    rank: dict, defs: dict, name: str, size: int, view: dict | None = None, data: dict | None = None
) -> str:
    defn = dict(name=name, bytes=size)
    if view is not None:
        defn["view"] = view
    if data is not None:
        defn["data"] = data
    if name not in defs:
        defs[name] = defn
        rank["buffers"].append(defn)
    elif (
        defs[name]["bytes"] != size
        or defs[name].get("view") != view
        or defs[name].get("data") != data
    ):
        raise ValueError(f"Conflicting SP8 v2 buffer {name}: {defs[name]} != {defn}")
    return name


def _topo_sort_buffers(rank: dict) -> None:
    ordered, placed = [], set()
    remaining = list(rank["buffers"])
    while remaining:
        nxt = []
        progressed = False
        for item in remaining:
            v = item.get("view")
            if v is None or v["parent"] in placed:
                ordered.append(item)
                placed.add(item["name"])
                progressed = True
            else:
                nxt.append(item)
        if not progressed:
            raise ValueError("Cyclic buffer view dependency: " + str([x["name"] for x in nxt]))
        remaining = nxt
    rank["buffers"] = ordered


def rewrite_model(
    model: dict,
    describe,
    *,
    base: Path | None = None,
    fuse_packed_scales: bool = True,
    overlap_kv_gather: bool = True,
    hoist_pack_router: bool = True,
    ping_pong_attn: bool = True,
    ping_pong_moe: bool = True,
    upgrade_draft_mhc: bool = True,
    upgrade_verify_wob: bool = True,
    shard_engram14: bool = True,
    upgrade_bf16_mma_pipe: bool = True,
    bf16_overrides: dict[tuple[int, int], tuple[int, int, int, int]] | None = None,
    draft_direct_bf16: tuple[int, int, int, int] | None = None,
) -> tuple[dict[str, dict], dict[str, int]]:
    """Rewrite plan in-place; return (tasks_by_ident, stats).

    ``bf16_overrides`` maps ``(output, reduction)`` for BF16 ``unit_scale=True``
    ``dense.projection`` ops in Packet[3] to ``(block_k, tile_m, tile_n, pipeline_stages)``.
    """
    contract = model["batch"]
    ranks = len(model["ranks"])
    tasks: dict[str, dict] = {}
    placeholder_specs: dict[str, dict] = {}
    strided_cache: dict[tuple[str, int], str] = {}
    original_selections = deepcopy(model.get("row_selections", {}))
    selections = model.setdefault("row_selections", {})

    stats = dict(
        q_scale_packed=0,
        ffn_scale_packed=0,
        kv_gather_overlapped=0,
        pack_router_hoisted=0,
        bf16_proj_upgraded=0,
        verify_wob_upgraded=0,
        draft_mhc_sinkhorn_upgraded=0,
        draft_mhc_post_pre_upgraded=0,
        draft_direct_bf16_upgraded=0,
        attn_ping_pong=0,
        moe_ping_pong=0,
        engram14_sharded=0,
    )

    def register(
        module_name: str,
        fn_name: str,
        arguments: dict,
        specs: list,
        cap: int,
        *,
        grid_limit: int = 20,
        dynamic_arguments: dict | None = None,
    ) -> str:
        task = dict(
            module="kernels.ascend." + module_name,
            name=fn_name,
            arguments=arguments,
            specs=specs,
            row_capacity=cap,
            grid_limit=grid_limit,
            dynamic_arguments=dict(dynamic_arguments or {"rows": 1}),
            operator=f"{module_name}.{fn_name}",
        )
        ident = json.dumps(task, sort_keys=True)
        if ident not in tasks:
            key = f"@sp8v2_{len(tasks)}"
            task["placeholder"] = key
            tasks[ident] = task
            placeholder_specs[key] = dict(
                op=task["operator"],
                parameters=dict(
                    task["arguments"],
                    _row_capacity=cap,
                    _grid_limit=grid_limit,
                    _dynamic_arguments=task["dynamic_arguments"],
                ),
                operands=task["specs"],
            )
        return tasks[ident]["placeholder"]

    def describe_any(step: dict):
        if step.get("op") != "kernel":
            return None
        mp = step["manifest"]
        if mp in placeholder_specs:
            return placeholder_specs[mp]
        return describe(step)

    def op_of(step: dict) -> str:
        if step.get("op") != "kernel":
            return step.get("op", "")
        sp = describe_any(step)
        return sp["op"] if sp else ""

    def stride_manifest(old: str, stride: int) -> str:
        key = (old, stride)
        if key not in strided_cache:
            spec = describe_any(dict(op="kernel", manifest=old))
            st = strided_task(spec, stride)
            module_name = st["module"].split(".")[-1]
            replacement = register(
                module_name,
                st["name"],
                st["arguments"],
                st["specs"],
                st["capacity"],
                grid_limit=st.get("grid_limit", 64),
                dynamic_arguments=st["dynamic"],
            )
            strided_cache[key] = replacement
            variants = []
            for variant in original_selections.get(old, []):
                v2 = deepcopy(variant)
                v2["kernels"] = [stride_manifest(k, stride) for k in v2["kernels"]]
                variants.append(v2)
            if variants:
                selections[replacement] = variants
        return strided_cache[key]

    def with_rex(step: dict, template: dict) -> dict:
        if "row_expression" in template:
            step["row_expression"] = deepcopy(template["row_expression"])
        return step

    for rank in model["ranks"]:
        r_idx = rank["rank"]
        defs = {b["name"]: b for b in rank["buffers"]}

        for packet in rank["packets"]:
            role = packet.get("role", "target")
            is_decode = bool(packet.get("batch_decode"))

            # Draft Packet[4..6] upgrades (fast_sync mHC + optional direct_bf16 pipelining).
            if role == "draft":
                body = packet["body"]
                for idx, st in enumerate(body):
                    if st.get("op") != "kernel":
                        continue
                    sp = describe_any(st)
                    op = sp["op"]
                    pr = sp["parameters"]
                    if (
                        upgrade_draft_mhc
                        and op == "vector.mhc_normalized_sinkhorn"
                        and not pr.get("fast_sync", False)
                        and pr.get("splits") == 20
                    ):
                        cap = pr["_row_capacity"]
                        width = pr.get("width", 5120)
                        ph = register(
                            "vector",
                            "mhc_normalized_sinkhorn",
                            dict(
                                rows=cap,
                                width=width,
                                iterations=pr.get("iterations", 20),
                                eps=pr.get("eps", 1e-6),
                                tile_rows=2,
                                splits=20,
                                fast_sync=True,
                            ),
                            deepcopy(sp["operands"]),
                            cap,
                            grid_limit=20,
                        )
                        body[idx] = with_rex(
                            dict(op="kernel", manifest=ph, buffers=list(st["buffers"])), st
                        )
                        if r_idx == 0:
                            stats["draft_mhc_sinkhorn_upgraded"] += 1
                    elif (
                        draft_direct_bf16 is not None
                        and op == "floating.direct_bf16"
                        and pr.get("output") == 16160
                        and pr.get("reduction") == 256
                    ):
                        bk, tm, tn, ps = draft_direct_bf16
                        cap = pr["_row_capacity"]
                        if (
                            pr.get("block_k") != bk
                            or pr.get("tile_m") != tm
                            or pr.get("tile_n") != tn
                            or pr.get("pipeline_stages") != ps
                        ):
                            ph = register(
                                "floating",
                                "direct_bf16",
                                dict(
                                    rows=cap,
                                    output=16160,
                                    reduction=256,
                                    block_k=bk,
                                    tile_m=tm,
                                    tile_n=tn,
                                    pipeline_stages=ps,
                                ),
                                deepcopy(sp["operands"]),
                                cap,
                                grid_limit=20,
                            )
                            body[idx] = with_rex(
                                dict(op="kernel", manifest=ph, buffers=list(st["buffers"])), st
                            )
                            if r_idx == 0:
                                stats["draft_direct_bf16_upgraded"] += 1
                continue

            # Target verify packet (`Packet[2]`, max_rows <= 127): upgrade BF16 wo_b (5120x1024)
            # to silicon-verified tm=64, ps=2 (-3.2us/layer at M=60).
            if (
                upgrade_verify_wob
                and role == "target"
                and not is_decode
                and packet.get("max_rows") is not None
                and packet["max_rows"] <= 128
            ):
                body = packet["body"]
                for idx, st in enumerate(body):
                    if op_of(st) != "dense.projection":
                        continue
                    sp = describe_any(st)
                    pr = sp["parameters"]
                    if (
                        pr.get("integer")
                        or not pr.get("unit_scale")
                        or pr.get("output") != 5120
                        or pr.get("reduction") != 1024
                    ):
                        continue
                    cap = pr["_row_capacity"]
                    if (
                        pr.get("block_k") == 512
                        and pr.get("tile_m") == 64
                        and pr.get("tile_n") == 128
                        and pr.get("pipeline_stages") == 2
                    ):
                        continue
                    new_args = {k: v for k, v in pr.items() if not k.startswith("_")}
                    new_args.update(block_k=512, tile_m=64, tile_n=128, pipeline_stages=2)
                    new_specs = deepcopy(sp["operands"])
                    new_specs[-1]["shape"] = [((cap + 63) // 64) * 64, 5120]
                    ph = register(
                        "dense",
                        "projection",
                        new_args,
                        new_specs,
                        cap,
                        grid_limit=20,
                    )
                    old_manifest = st["manifest"]
                    if old_manifest in original_selections:
                        # Preserve [1..32] small-row selections while upgrading [33..127] to tm=64, ps=2.
                        kept = [
                            deepcopy(v)
                            for v in original_selections[old_manifest]
                            if v["max_rows"] <= 32
                        ]
                        if kept:
                            selections[ph] = kept
                    body[idx] = with_rex(
                        dict(op="kernel", manifest=ph, buffers=list(st["buffers"])), st
                    )
                    if r_idx == 0:
                        stats["verify_wob_upgraded"] += 1
                continue

            # Target full-capacity SP8 packet only (`Packet[3]`).
            if role != "target" or is_decode or packet.get("max_rows") is not None:
                continue

            capacity = packet["rows"]
            if capacity % (ranks * 2) != 0:
                continue
            local = capacity // ranks

            # ------------------------------------------------------------------
            # Pass 0: Shard unsharded Packet[3] Engram lookup (e.g. Layer 14) across
            # all TP ranks (8x less PCIe H2D traffic & host pinned memcpy) + HCCS AllGather.
            # ------------------------------------------------------------------
            if shard_engram14 and (
                "batch.prefill.m2048.engram.values" in defs
                and "batch.prefill.m2048.engram.scales" in defs
            ):
                body = packet["body"]
                out = []
                i = 0
                n = len(body)
                while i < n:
                    st = body[i]
                    if (
                        i + 1 < n
                        and st.get("op") == "lookup"
                        and st.get("sharded_ranks", 1) <= 1
                        and op_of(body[i + 1]) == "memory.dequant_rows"
                        and body[i + 1]["buffers"][0] == st["values"]
                        and body[i + 1]["buffers"][1] == st["scales"]
                        and st["values"] != "batch.prefill.m2048.engram.values"
                        and st["scales"] != "batch.prefill.m2048.engram.scales"
                    ):
                        nxt = body[i + 1]
                        v_buf, s_buf = st["values"], st["scales"]
                        tail_bufs = set()
                        for s in body[i + 2 :] + packet["head"]:
                            tail_bufs.update(s.get("buffers", ()))
                            for k in ("source", "destination", "values", "scales"):
                                if isinstance(s.get(k), str):
                                    tail_bufs.add(s[k])
                        if v_buf not in tail_bufs and s_buf not in tail_bufs:
                            v_local = _ensure_buf(
                                rank,
                                defs,
                                f"{v_buf}.local",
                                local * 24 * 256,
                                dict(parent=v_buf, offset=0),
                            )
                            s_local = _ensure_buf(
                                rank,
                                defs,
                                f"{s_buf}.local",
                                local * 24 * 32,
                                dict(parent=s_buf, offset=0),
                            )
                            out.append(
                                dict(
                                    op="lookup",
                                    layer=st["layer"],
                                    values=v_local,
                                    scales=s_local,
                                    mask=st["mask"],
                                    sharded_ranks=ranks,
                                )
                            )
                            out.append(
                                dict(
                                    op="gather",
                                    source=v_local,
                                    destination="batch.prefill.m2048.engram.values",
                                    elements=local * 1536,
                                    fp32=False,
                                    int32=True,
                                    elements_expression=expression(
                                        f"((rows + {ranks - 1}) // {ranks}) * 1536"
                                    ),
                                )
                            )
                            out.append(
                                dict(
                                    op="gather",
                                    source=s_local,
                                    destination="batch.prefill.m2048.engram.scales",
                                    elements=local * 192,
                                    fp32=True,
                                    int32=False,
                                    elements_expression=expression(
                                        f"((rows + {ranks - 1}) // {ranks}) * 192"
                                    ),
                                )
                            )
                            out.append(
                                dict(
                                    op="kernel",
                                    manifest=nxt["manifest"],
                                    buffers=[
                                        "batch.prefill.m2048.engram.values",
                                        "batch.prefill.m2048.engram.scales",
                                        nxt["buffers"][2],
                                    ],
                                )
                            )
                            if r_idx == 0:
                                stats["engram14_sharded"] += 1
                            i += 2
                            continue
                    out.append(st)
                    i += 1
                packet["body"] = out

            # ------------------------------------------------------------------
            # Pass 1: Packed scale AllGathers (Attention Q + FFN)
            # ------------------------------------------------------------------
            if fuse_packed_scales:
                body = packet["body"]
                # Pass 1A: Attention Q (model_ops.norm_quant W=1280 + 2 gathers -> 1 gather + unpack)
                q_stride = 1280 + 32
                q_words = q_stride // 4
                q_pk_local = _ensure_buf(
                    rank, defs, f"collective.packed.m{capacity}.w1280.local", local * q_stride
                )
                q_pk_local_i32 = _ensure_buf(
                    rank,
                    defs,
                    f"collective.packed.m{capacity}.w1280.local.i32",
                    local * q_stride,
                    dict(parent=q_pk_local, offset=0),
                )
                q_pk_global = _ensure_buf(
                    rank, defs, f"collective.packed.m{capacity}.w1280.global", capacity * q_stride
                )
                q_pk_global_i32 = _ensure_buf(
                    rank,
                    defs,
                    f"collective.packed.m{capacity}.w1280.global.i32",
                    capacity * q_stride,
                    dict(parent=q_pk_global, offset=0),
                )
                q_norm_ph = register(
                    "model_ops",
                    "norm_quant_packed",
                    dict(rows=local, width=1280),
                    [
                        _operand("x", "bf16", [local, 1280]),
                        _operand("weight", "f32", [1280]),
                        _operand("out", "i8", [local, q_stride], "write"),
                    ],
                    local,
                    grid_limit=20,
                )
                q_unpk_ph = register(
                    "transport",
                    "unpack_packed_scale",
                    dict(rows=capacity, width=1280, stride=q_stride),
                    [
                        _operand("source", "i32", [capacity, q_words]),
                        _operand("scales", "f32", [capacity], "write"),
                    ],
                    capacity,
                    grid_limit=20,
                )
                q_gather_expr = expression(f"((rows + {ranks - 1}) // {ranks}) * {q_words}")

                i = 0
                while i < len(body):
                    st = body[i]
                    if op_of(st) == "model_ops.norm_quant":
                        sp = describe_any(st)
                        pr = sp["parameters"]
                        if pr.get("width") == 1280 and pr.get("_row_capacity") == local:
                            q_local, s_local = st["buffers"][2], st["buffers"][3]
                            # Find matching 2-gather pair shortly after.
                            g = None
                            for k in range(i + 1, min(len(body) - 1, i + 16)):
                                if (
                                    body[k].get("op") == "gather"
                                    and body[k + 1].get("op") == "gather"
                                    and not body[k].get("trace_only")
                                    and not body[k + 1].get("trace_only")
                                    and body[k].get("int32")
                                    and body[k + 1].get("fp32")
                                    and zero_view(body[k]["source"], defs) == q_local
                                    and body[k + 1]["source"] == s_local
                                ):
                                    g = k
                                    break
                            if g is not None:
                                q_global = zero_view(body[g]["destination"], defs)
                                s_global = body[g + 1]["destination"]
                                try:
                                    readers = activation_readers(
                                        body + packet["head"],
                                        g + 2,
                                        q_global,
                                        [q_local, s_local],
                                        defs,
                                        describe_any,
                                        contract,
                                    )
                                except ValueError:
                                    readers = []
                                if readers and all(r < len(body) for r in readers):
                                    body[i] = with_rex(
                                        dict(
                                            op="kernel",
                                            manifest=q_norm_ph,
                                            buffers=[
                                                st["buffers"][0],
                                                st["buffers"][1],
                                                q_pk_local,
                                            ],
                                        ),
                                        st,
                                    )
                                    body[g] = dict(
                                        op="gather",
                                        source=q_pk_local_i32,
                                        destination=q_pk_global_i32,
                                        elements=local * q_words,
                                        fp32=False,
                                        int32=True,
                                        elements_expression=q_gather_expr,
                                    )
                                    body[g + 1] = dict(
                                        op="kernel",
                                        manifest=q_unpk_ph,
                                        buffers=[q_pk_global_i32, s_global],
                                    )
                                    for r in readers:
                                        rst = deepcopy(body[r])
                                        rst["buffers"][0] = q_pk_global
                                        for fld in ("manifest", "uncompacted_manifest"):
                                            if rst.get(fld):
                                                rst[fld] = stride_manifest(rst[fld], q_stride)
                                        body[r] = rst
                                    if r_idx == 0:
                                        stats["q_scale_packed"] += 1
                                    i = g + 2
                                    continue
                    i += 1

                # Pass 1B: FFN (model_ops.norm_quant_split W=5120 + 2 gathers -> 1 gather + unpack)
                f_stride = 5120 + 32
                f_words = f_stride // 4
                f_pk_local = _ensure_buf(
                    rank, defs, f"collective.packed.m{capacity}.w5120.local", local * f_stride
                )
                f_pk_local_i32 = _ensure_buf(
                    rank,
                    defs,
                    f"collective.packed.m{capacity}.w5120.local.i32",
                    local * f_stride,
                    dict(parent=f_pk_local, offset=0),
                )
                f_pk_global = _ensure_buf(
                    rank, defs, f"collective.packed.m{capacity}.w5120.global", capacity * f_stride
                )
                f_pk_global_i32 = _ensure_buf(
                    rank,
                    defs,
                    f"collective.packed.m{capacity}.w5120.global.i32",
                    capacity * f_stride,
                    dict(parent=f_pk_global, offset=0),
                )
                f_norm_ph = register(
                    "model_ops",
                    "norm_quant_split_packed",
                    dict(rows=local, width=5120),
                    [
                        _operand("x", "bf16", [local, 5120]),
                        _operand("weight", "f32", [5120]),
                        _operand("out", "i8", [local, f_stride], "write"),
                        _operand("parts", "bf16", [3, local, 5120], "write"),
                    ],
                    local,
                    grid_limit=20,
                )
                f_unpk_ph = register(
                    "transport",
                    "unpack_packed_scale",
                    dict(rows=capacity, width=5120, stride=f_stride),
                    [
                        _operand("source", "i32", [capacity, f_words]),
                        _operand("scales", "f32", [capacity], "write"),
                    ],
                    capacity,
                    grid_limit=20,
                )
                f_gather_expr = expression(f"((rows + {ranks - 1}) // {ranks}) * {f_words}")

                i = 0
                while i < len(body):
                    st = body[i]
                    if op_of(st) == "model_ops.norm_quant_split":
                        sp = describe_any(st)
                        pr = sp["parameters"]
                        if pr.get("width") == 5120 and pr.get("_row_capacity") == local:
                            f_local, s_local = st["buffers"][2], st["buffers"][3]
                            g = None
                            for k in range(i + 1, min(len(body) - 1, i + 16)):
                                if (
                                    body[k].get("op") == "gather"
                                    and body[k + 1].get("op") == "gather"
                                    and not body[k].get("trace_only")
                                    and not body[k + 1].get("trace_only")
                                    and body[k].get("int32")
                                    and body[k + 1].get("fp32")
                                    and zero_view(body[k]["source"], defs) == f_local
                                    and body[k + 1]["source"] == s_local
                                ):
                                    g = k
                                    break
                            if g is not None:
                                f_global = zero_view(body[g]["destination"], defs)
                                s_global = body[g + 1]["destination"]
                                try:
                                    readers = activation_readers(
                                        body + packet["head"],
                                        g + 2,
                                        f_global,
                                        [f_local, s_local],
                                        defs,
                                        describe_any,
                                        contract,
                                    )
                                except ValueError:
                                    readers = []
                                if readers and all(r < len(body) for r in readers):
                                    body[i] = with_rex(
                                        dict(
                                            op="kernel",
                                            manifest=f_norm_ph,
                                            buffers=[
                                                st["buffers"][0],
                                                st["buffers"][1],
                                                f_pk_local,
                                                st["buffers"][4],
                                            ],
                                        ),
                                        st,
                                    )
                                    body[g] = dict(
                                        op="gather",
                                        source=f_pk_local_i32,
                                        destination=f_pk_global_i32,
                                        elements=local * f_words,
                                        fp32=False,
                                        int32=True,
                                        elements_expression=f_gather_expr,
                                    )
                                    body[g + 1] = dict(
                                        op="kernel",
                                        manifest=f_unpk_ph,
                                        buffers=[f_pk_global_i32, s_global],
                                    )
                                    for r in readers:
                                        rst = deepcopy(body[r])
                                        rst["buffers"][0] = f_pk_global
                                        for fld in ("manifest", "uncompacted_manifest"):
                                            if rst.get(fld):
                                                rst[fld] = stride_manifest(rst[fld], f_stride)
                                        body[r] = rst
                                    if r_idx == 0:
                                        stats["ffn_scale_packed"] += 1
                                    i = g + 2
                                    continue
                    i += 1

            # ------------------------------------------------------------------
            # Pass 2: Free branch overlaps (gather(kv.rope) + pack_router_pair)
            # ------------------------------------------------------------------
            if overlap_kv_gather:
                body = packet["body"]
                out = []
                i = 0
                n = len(body)
                while i < n:
                    if body[i].get("op") == "fork":
                        # Match simple non-nested fork { A } switch { B } join; gather(kv.rope)
                        sw = None
                        jn = None
                        nested = False
                        for k in range(i + 1, min(n, i + 16)):
                            opk = body[k].get("op")
                            if opk == "fork":
                                nested = True
                                break
                            if opk == "switch" and sw is None:
                                sw = k
                            elif opk == "join":
                                jn = k
                                break
                        if (
                            not nested
                            and sw is not None
                            and jn is not None
                            and jn + 1 < n
                            and body[jn + 1].get("op") == "gather"
                            and not body[jn + 1].get("trace_only")
                            and body[jn + 1].get("source", "").endswith(".kv.rope")
                        ):
                            side_a = body[i + 1 : sw]
                            main_b = body[sw + 1 : jn]
                            kv_g = body[jn + 1]
                            hccl = {"gather", "reduce", "exchange"}
                            if (
                                side_a
                                and main_b
                                and all(s.get("op") not in hccl for s in side_a + main_b)
                                and kv_g["source"]
                                in set().union(*(_step_buffers(s) for s in side_a))
                                and not {kv_g["source"], kv_g["destination"]}.intersection(
                                    set().union(*(_step_buffers(s) for s in main_b))
                                )
                            ):
                                # Swap: main_b (wq_a + norm_quant_packed) -> side branch;
                                # side_a (wkv_a + norm_partial_rope) + gather(kv.rope) -> main branch!
                                out.append(dict(op="fork"))
                                out.extend(main_b)
                                out.append(dict(op="switch"))
                                out.extend(side_a)
                                out.append(kv_g)
                                out.append(dict(op="join"))
                                if r_idx == 0:
                                    stats["kv_gather_overlapped"] += 1
                                i = jn + 2
                                continue
                    out.append(body[i])
                    i += 1
                packet["body"] = out

            if hoist_pack_router:
                body = packet["body"]
                n = len(body)
                i = 0
                while i < n:
                    if op_of(body[i]) == "transport.pack_router_pair":
                        # Pattern: ... fork { [router_side... reduce_route] } switch { [ffn_gather...] } join
                        #          fork { [shared...] } switch { pack_router_pair, gather(router.pair) }
                        # Search backward for preceding `switch`, `fork`, `join`.
                        if (
                            i >= 8
                            and body[i - 1].get("op") == "switch"
                            and i + 1 < n
                            and body[i + 1].get("op") == "gather"
                            and body[i + 1].get("source") == body[i]["buffers"][2]
                        ):
                            # Find matching fork for body[i-1] (the shared fork)
                            sh_fork = None
                            depth = 0
                            for k in range(i - 2, max(-1, i - 16), -1):
                                opk = body[k].get("op")
                                if opk == "join":
                                    depth += 1
                                elif opk == "fork":
                                    if depth == 0:
                                        sh_fork = k
                                        break
                                    depth -= 1
                            if (
                                sh_fork is not None
                                and sh_fork >= 5
                                and body[sh_fork - 1].get("op") == "join"
                            ):
                                r_join = sh_fork - 1
                                # Find matching switch & fork of router/ffn gather block
                                r_sw = None
                                r_fork = None
                                depth = 0
                                for k in range(r_join - 1, max(-1, r_join - 16), -1):
                                    opk = body[k].get("op")
                                    if opk == "join":
                                        depth += 1
                                    elif opk == "switch" and depth == 0 and r_sw is None:
                                        r_sw = k
                                    elif opk == "fork":
                                        if depth == 0:
                                            r_fork = k
                                            break
                                        depth -= 1
                                if (
                                    r_fork is not None
                                    and r_sw is not None
                                    and r_sw > r_fork + 1
                                    and op_of(body[r_sw - 1]) == "routing.reduce_route"
                                ):
                                    pack_st = body[i]
                                    pack_bufs = _step_buffers(pack_st)
                                    r_main_bufs = set().union(
                                        *(_step_buffers(s) for s in body[r_sw + 1 : r_join])
                                    )
                                    sh_side_bufs = set().union(
                                        *(_step_buffers(s) for s in body[sh_fork + 1 : i - 1])
                                    )
                                    if not pack_bufs.intersection(r_main_bufs | sh_side_bufs):
                                        # Move pack_st from index i to right before r_sw!
                                        body.pop(i)
                                        body.insert(r_sw, pack_st)
                                        if r_idx == 0:
                                            stats["pack_router_hoisted"] += 1
                                        i += 1
                                        continue
                    i += 1

            # ------------------------------------------------------------------
            # Pass 3: Silicon-verified BF16 dense.projection pipelining overrides
            # ------------------------------------------------------------------
            if bf16_overrides or upgrade_bf16_mma_pipe:
                body = packet["body"]
                for idx, st in enumerate(body):
                    if op_of(st) != "dense.projection":
                        continue
                    sp = describe_any(st)
                    pr = sp["parameters"]
                    if pr.get("integer") or not pr.get("unit_scale"):
                        continue
                    shape_key = (pr.get("output"), pr.get("reduction"))
                    cap = pr["_row_capacity"]
                    if bf16_overrides and shape_key in bf16_overrides:
                        bk, tm, tn, ps = bf16_overrides[shape_key]
                        use_mma = False
                    elif (
                        upgrade_bf16_mma_pipe
                        and cap >= 2048
                        and shape_key[0] % 128 == 0
                        and shape_key[1] >= 512
                        and shape_key[1] % 256 == 0
                    ):
                        bk = 256
                        tm = 256
                        tn = 128
                        ps = 0
                        use_mma = True
                    else:
                        continue
                    if (
                        pr.get("block_k") == bk
                        and pr.get("tile_m") == tm
                        and pr.get("tile_n") == tn
                        and pr.get("pipeline_stages") == ps
                        and bool(pr.get("mma_pipe", False)) == use_mma
                    ):
                        continue
                    new_args = {k: v for k, v in pr.items() if not k.startswith("_")}
                    new_args.update(block_k=bk, tile_m=tm, tile_n=tn, pipeline_stages=ps)
                    if use_mma:
                        new_args["mma_pipe"] = True
                    else:
                        new_args.pop("mma_pipe", None)
                    new_specs = deepcopy(sp["operands"])
                    # Update workspace m_blocks * block_m if needed
                    m_blocks = (cap + tm - 1) // tm
                    new_specs[-1]["shape"] = [m_blocks * tm, shape_key[0]]
                    old_manifest = st["manifest"]
                    ph = register(
                        "dense",
                        "projection",
                        new_args,
                        new_specs,
                        cap,
                        grid_limit=20,
                    )
                    if old_manifest in original_selections and not use_mma:
                        selections[ph] = deepcopy(original_selections[old_manifest])
                    body[idx] = with_rex(
                        dict(op="kernel", manifest=ph, buffers=list(st["buffers"])), st
                    )
                    if r_idx == 0:
                        stats["bf16_proj_upgraded"] += 1

            # ------------------------------------------------------------------
            # Pass 4: SP8 Split-Halves Ping-Pong ReduceScatter (Attention + MoE)
            # ------------------------------------------------------------------
            if ping_pong_attn or ping_pong_moe:
                half_cap = capacity // 2
                half_local = local // 2
                # Guard L = 1 (rows = 1..8, offline assembly validation only; Packet[3] min_rows >= 128)
                # so h0 >= 1 for all rows in 1..capacity and h0 == L // 2 for all L >= 2 (rows >= 9).
                h0_str = (
                    f"((((rows + {ranks - 1}) // {ranks}) // 2)"
                    f" + (1 - min(((rows + {ranks - 1}) // {ranks}) // 2, 1)))"
                )
                h1_str = (
                    f"(((rows + {ranks - 1}) // {ranks})"
                    f" - (((rows + {ranks - 1}) // {ranks}) // 2))"
                )
                m0_expr = expression(f"({h0_str}) * {ranks}")
                m1_expr = expression(f"({h1_str}) * {ranks}")
                rs0_expr = expression(f"({h0_str}) * 5120")
                rs1_expr = expression(f"({h1_str}) * 5120")

                def half_views(parent_name: str, row_bytes: int, is_local: bool):
                    cnt_cap = half_local if is_local else half_cap
                    b0 = _ensure_buf(
                        rank,
                        defs,
                        f"{parent_name}.pp_h0",
                        cnt_cap * row_bytes,
                        dict(parent=parent_name, offset=0),
                    )
                    if is_local:
                        # Local RS destination must remain contiguous [0..local_rows) after join;
                        # RS(Half 1) runs strictly after join so it never overlaps any parallel branch.
                        off_expr = expression(
                            f"(((rows + {ranks - 1}) // {ranks}) // 2) * {row_bytes}"
                        )
                        off_cap = resolve(off_expr, capacity)
                        b1 = _ensure_buf(
                            rank,
                            defs,
                            f"{parent_name}.pp_h1",
                            cnt_cap * row_bytes,
                            dict(
                                parent=parent_name,
                                offset=off_cap,
                                offset_expression=off_expr,
                                row_capacity=capacity,
                            ),
                        )
                    else:
                        # Full-row staging buffers use static disjoint halves [0..half_cap) and
                        # [half_cap..capacity) so branches.rs sees zero physical overlap at all rows.
                        b1 = _ensure_buf(
                            rank,
                            defs,
                            f"{parent_name}.pp_h1",
                            cnt_cap * row_bytes,
                            dict(parent=parent_name, offset=cnt_cap * row_bytes),
                        )
                    return b0, b1

                if ping_pong_attn:
                    body = packet["body"]
                    out = []
                    i = 0
                    n = len(body)
                    while i < n:
                        if op_of(body[i]) == "model_ops.interleave_partial_rope" and i + 3 < n:
                            sp_r = describe_any(body[i])
                            pr_r = sp_r["parameters"]
                            s_woa = body[i + 1]
                            s_wob = body[i + 2]
                            has_zrt = op_of(body[i + 3]) == "memory.zero_row_tail"
                            rs_idx = i + 4 if has_zrt else i + 3
                            if (
                                not pr_r.get("split_halves", False)
                                and pr_r.get("_row_capacity") == capacity
                                and op_of(s_woa) == "dense.projection"
                                and op_of(s_wob) == "dense.projection"
                                and rs_idx < n
                                and body[rs_idx].get("op") == "reduce"
                                and body[rs_idx].get("scatter")
                            ):
                                sp_a = describe_any(s_woa)
                                sp_b = describe_any(s_wob)
                                pr_a, pr_b = sp_a["parameters"], sp_b["parameters"]
                                rs_st = body[rs_idx]
                                if (
                                    not pr_a.get("integer")
                                    and pr_a.get("unit_scale")
                                    and pr_a.get("output") == 1024
                                    and pr_a.get("reduction") == 4096
                                    and not pr_b.get("integer")
                                    and pr_b.get("unit_scale")
                                    and pr_b.get("output") == 5120
                                    and pr_b.get("reduction") == 1024
                                    and s_woa["buffers"][0] == body[i]["buffers"][3]
                                    and s_wob["buffers"][0] == s_woa["buffers"][4]
                                    and rs_st["source"] == s_wob["buffers"][4]
                                ):
                                    # Build split_halves interleave_partial_rope + half-capacity wo_a/wo_b!
                                    rope_args = {
                                        k: v for k, v in pr_r.items() if not k.startswith("_")
                                    }
                                    rope_args["split_halves"] = True
                                    rope_args["half_offset"] = half_cap
                                    rope_ph = register(
                                        "model_ops",
                                        "interleave_partial_rope",
                                        rope_args,
                                        deepcopy(sp_r["operands"]),
                                        capacity,
                                        grid_limit=64,
                                    )

                                    def half_proj_ph(sp_p):
                                        pr_p = sp_p["parameters"]
                                        args_p = {
                                            k: v for k, v in pr_p.items() if not k.startswith("_")
                                        }
                                        args_p["rows"] = half_cap
                                        if (
                                            bf16_overrides
                                            and (
                                                args_p["output"],
                                                args_p["reduction"],
                                            )
                                            in bf16_overrides
                                        ):
                                            bk, tm, tn, ps = bf16_overrides[
                                                (args_p["output"], args_p["reduction"])
                                            ]
                                            args_p.update(
                                                block_k=bk,
                                                tile_m=tm,
                                                tile_n=tn,
                                                pipeline_stages=ps,
                                            )
                                        tm = args_p["tile_m"]
                                        specs_p = deepcopy(sp_p["operands"])
                                        specs_p[0]["shape"][0] = half_cap
                                        specs_p[2]["shape"][0] = half_cap
                                        specs_p[4]["shape"][0] = half_cap
                                        specs_p[5]["shape"][0] = ((half_cap + tm - 1) // tm) * tm
                                        return register(
                                            "dense",
                                            "projection",
                                            args_p,
                                            specs_p,
                                            half_cap,
                                            grid_limit=20,
                                        )

                                    woa_ph = half_proj_ph(sp_a)
                                    wob_ph = half_proj_ph(sp_b)

                                    attn_in = s_woa["buffers"][0]
                                    oa_buf = s_woa["buffers"][4]
                                    ob_buf = s_wob["buffers"][4]
                                    ored_buf = rs_st["destination"]
                                    ones_buf = s_woa["buffers"][2]
                                    if base is not None:
                                        ones_data = _write_constant(
                                            base,
                                            f"data/ones_pp_{half_cap}.f32",
                                            struct.pack("<f", 1.0) * half_cap,
                                        )
                                        ones_h = _ensure_buf(
                                            rank,
                                            defs,
                                            f"ones_pp_{half_cap}",
                                            half_cap * 4,
                                            data=ones_data,
                                        )
                                    else:
                                        ones_h = _ensure_buf(
                                            rank,
                                            defs,
                                            f"{ones_buf}.pp_h0",
                                            half_cap * 4,
                                            dict(parent=ones_buf, offset=0),
                                        )
                                    ai_h0, ai_h1 = half_views(attn_in, 4096 * 2, False)
                                    oa_h0, oa_h1 = half_views(oa_buf, 1024 * 2, False)
                                    ob_h0, ob_h1 = half_views(ob_buf, 5120 * 2, False)
                                    or_h0, or_h1 = half_views(ored_buf, 5120 * 2, True)

                                    def mk_woa(in_b, out_b, rex):
                                        return dict(
                                            op="kernel",
                                            manifest=woa_ph,
                                            buffers=[
                                                in_b,
                                                s_woa["buffers"][1],
                                                ones_h,
                                                s_woa["buffers"][3],
                                                out_b,
                                                s_woa["buffers"][5],
                                            ],
                                            row_expression=rex,
                                        )

                                    def mk_wob(in_b, out_b, rex):
                                        return dict(
                                            op="kernel",
                                            manifest=wob_ph,
                                            buffers=[
                                                in_b,
                                                s_wob["buffers"][1],
                                                ones_h,
                                                s_wob["buffers"][3],
                                                out_b,
                                                s_wob["buffers"][5],
                                            ],
                                            row_expression=rex,
                                        )

                                    out.append(
                                        dict(
                                            op="kernel",
                                            manifest=rope_ph,
                                            buffers=list(body[i]["buffers"]),
                                        )
                                    )
                                    out.append(mk_woa(ai_h0, oa_h0, m0_expr))
                                    out.append(mk_wob(oa_h0, ob_h0, m0_expr))
                                    out.append(dict(op="fork"))
                                    out.append(mk_woa(ai_h1, oa_h1, m1_expr))
                                    out.append(mk_wob(oa_h1, ob_h1, m1_expr))
                                    out.append(dict(op="switch"))
                                    out.append(
                                        dict(
                                            op="reduce",
                                            source=ob_h0,
                                            destination=or_h0,
                                            elements=half_local * 5120,
                                            fp32=False,
                                            scatter=True,
                                            elements_expression=rs0_expr,
                                        )
                                    )
                                    out.append(dict(op="join"))
                                    out.append(
                                        dict(
                                            op="reduce",
                                            source=ob_h1,
                                            destination=or_h1,
                                            elements=half_local * 5120,
                                            fp32=False,
                                            scatter=True,
                                            elements_expression=rs1_expr,
                                        )
                                    )
                                    if r_idx == 0:
                                        stats["attn_ping_pong"] += 1
                                    i = rs_idx + 1
                                    continue
                        out.append(body[i])
                        i += 1
                    packet["body"] = out

                if ping_pong_moe:
                    body = packet["body"]
                    out = []
                    i = 0
                    n = len(body)
                    while i < n:
                        if op_of(body[i]) == "moe.combine_a4" and i + 1 < n:
                            sp_c = describe_any(body[i])
                            pr_c = sp_c["parameters"]
                            has_zrt = op_of(body[i + 1]) == "memory.zero_row_tail"
                            rs_idx = i + 2 if has_zrt else i + 1
                            if (
                                pr_c.get("_row_capacity") == capacity
                                and pr_c.get("width") == 5120
                                and pr_c.get("output_dtype", "bfloat16") == "bfloat16"
                                and rs_idx < n
                                and body[rs_idx].get("op") == "reduce"
                                and body[rs_idx].get("scatter")
                                and body[rs_idx]["source"] == body[i]["buffers"][7]
                            ):
                                rs_st = body[rs_idx]
                                loc_buf = body[i]["buffers"][7]
                                red_buf = rs_st["destination"]
                                loc_h0, loc_h1 = half_views(loc_buf, 5120 * 2, False)
                                red_h0, red_h1 = half_views(red_buf, 5120 * 2, True)

                                def mk_comb_ph(half_idx):
                                    args_c = {
                                        k: v for k, v in pr_c.items() if not k.startswith("_")
                                    }
                                    args_c["ranks"] = ranks
                                    args_c["half"] = half_idx
                                    specs_c = deepcopy(sp_c["operands"])
                                    specs_c[7]["shape"] = [half_cap, 5120]
                                    return register(
                                        "moe",
                                        "combine_a4_half",
                                        args_c,
                                        specs_c,
                                        capacity,
                                        grid_limit=64,
                                        dynamic_arguments=dict(pr_c["_dynamic_arguments"]),
                                    )

                                c0_ph = mk_comb_ph(0)
                                c1_ph = mk_comb_ph(1)
                                b0 = list(body[i]["buffers"])
                                b0[7] = loc_h0
                                b1 = list(body[i]["buffers"])
                                b1[7] = loc_h1
                                out.append(dict(op="kernel", manifest=c0_ph, buffers=b0))
                                out.append(dict(op="fork"))
                                out.append(dict(op="kernel", manifest=c1_ph, buffers=b1))
                                out.append(dict(op="switch"))
                                out.append(
                                    dict(
                                        op="reduce",
                                        source=loc_h0,
                                        destination=red_h0,
                                        elements=half_local * 5120,
                                        fp32=False,
                                        scatter=True,
                                        elements_expression=rs0_expr,
                                    )
                                )
                                out.append(dict(op="join"))
                                out.append(
                                    dict(
                                        op="reduce",
                                        source=loc_h1,
                                        destination=red_h1,
                                        elements=half_local * 5120,
                                        fp32=False,
                                        scatter=True,
                                        elements_expression=rs1_expr,
                                    )
                                )
                                if r_idx == 0:
                                    stats["moe_ping_pong"] += 1
                                i = rs_idx + 1
                                continue
                        out.append(body[i])
                        i += 1
                    packet["body"] = out

        _topo_sort_buffers(rank)

    return tasks, stats


def _parse_bf16_overrides(raw: str | None) -> dict[tuple[int, int], tuple[int, int, int, int]]:
    if not raw:
        return {}
    out = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        shape_part, cfg_part = item.split("=")
        out_n, red_k = (int(x) for x in shape_part.split("x"))
        bk, tm, tn, ps = (int(x) for x in cfg_part.split(":"))
        out[(out_n, red_k)] = (bk, tm, tn, ps)
    return out


def _pack_disjoint_workspaces(model: dict, base: Path) -> tuple[int, float]:
    """Pack provably non-overlapping leaf workspaces into large MoE scratch parents.

    Computes conservative fork-expanded live intervals across ALL packets (Packet[0..6])
    using the final compiled manifests, treating partial-write ops and consecutive writes
    as continuous live spans, and packs non-protected leaf buffers (>= 4 MiB) at
    256-byte-aligned disjoint offsets across all 8 ranks.
    """
    from collections import defaultdict

    r0 = model["ranks"][0]
    defs = {b["name"]: b for b in r0["buffers"]}
    contract = model["batch"]
    priv = set(contract.get("private", ()))

    def root(name: str) -> str:
        while name in defs and "view" in defs[name]:
            name = defs[name]["view"]["parent"]
        return name

    # Keep only the two primary large pools fixed; track each child inside a pool
    # separately so packing into a pool only checks direct pool live ranges against
    # the pool itself and per-child live ranges against each child's byte interval.
    pool_names = [
        p
        for p in (
            "batch.prefill.w4.workspace",
            "expert.split.m2048.down.partial",
        )
        if p in defs and "view" not in defs[p]
    ]
    pool_set = set(pool_names)

    def owner_key(name: str) -> str:
        while name in defs and "view" in defs[name]:
            parent = defs[name]["view"]["parent"]
            if parent in pool_set:
                return name
            name = parent
        return name

    columns = contract.get("columns", ())
    ptr_columns: dict[str, list[str]] = {
        pname: [columns[ci]["buffer"] for ci in cidxs]
        for pname, cidxs in (contract.get("pointers") or {}).items()
    }

    view_parents = {b["view"]["parent"] for b in defs.values() if "view" in b}
    protected = (
        set(priv)
        | set(contract.get("pointers", ()))
        | set(contract.get("work", ()))
        | {contract.get("active", ""), contract.get("endpoints", "")}
    )
    for col in contract.get("columns", ()):
        protected.add(col["buffer"])
        protected.add(root(col["buffer"]))
    for pkt in r0["packets"]:
        for key in ("logits", "best_value", "best_index", "confidence", "sampling_controls"):
            if pkt.get(key):
                protected.add(pkt[key])
                protected.add(root(pkt[key]))
        for coords in (pkt.get("coordinates") or {}, pkt.get("decoder_coordinates") or {}):
            for val in coords.values():
                if isinstance(val, str):
                    protected.add(val)
                    protected.add(root(val))
        for st in pkt["body"] + pkt["head"]:
            if st.get("op") in ("lookup", "embed"):
                for key in ("values", "scales", "mask", "destination"):
                    if st.get(key):
                        protected.add(st[key])
                        protected.add(root(st[key]))
            elif st.get("op") in ("w4", "w4_a4", "w8"):
                for bname in st["buffers"]:
                    protected.add(bname)
                    protected.add(root(bname))
                for key in ("workspace", "groups"):
                    if st.get(key):
                        protected.add(st[key])
                        protected.add(root(st[key]))
            elif st.get("op") == "snapshot":
                protected.add(st["buffer"])
                protected.add(root(st["buffer"]))

    spec_cache: dict[str, dict] = {}

    def get_spec(mp: str) -> dict:
        if mp not in spec_cache:
            spec_cache[mp] = json.loads((base / mp).read_text())
        return spec_cache[mp]

    partial_write_ops = {
        "vector.mean_sections",
        "memory.zero_row_tail",
    }

    def step_accesses(st: dict) -> list[tuple[str, str]]:
        op = st.get("op")
        out: list[tuple[str, str]] = []
        if op == "kernel":
            sp = get_spec(st["manifest"])
            kop = sp["op"]
            is_partial = kop in partial_write_ops or kop.startswith(
                ("routing_parallel.", "private_rows.")
            )
            owner_access = sp.get("parameters", {}).get("_owner_access") or []
            write_cols = {a["column"] for a in owner_access if a.get("write")}
            for bname, port in zip(st["buffers"], sp["operands"], strict=True):
                acc = port.get("access", "read")
                if acc == "scratch":
                    kind = "s"
                elif acc in ("write", "read_write"):
                    kind = "rw" if (acc == "read_write" or is_partial) else "w"
                else:
                    kind = "r"
                out.append((owner_key(bname), kind))
                if bname in ptr_columns:
                    for ci, cbuf in enumerate(ptr_columns[bname]):
                        out.append((owner_key(cbuf), "w" if ci in write_cols else "r"))
        elif op in ("w4", "w4_a4", "w8"):
            for idx, bname in enumerate(st["buffers"]):
                out.append((owner_key(bname), "w" if idx == 5 else "r"))
            out.append((owner_key(st["workspace"]), "w"))
            if st.get("groups"):
                out.append((owner_key(st["groups"]), "r"))
        elif op in ("gather", "reduce", "exchange"):
            out.append((owner_key(st["source"]), "r"))
            out.append((owner_key(st["destination"]), "w"))
        elif op == "lookup":
            for key in ("values", "scales", "mask"):
                out.append((owner_key(st[key]), "w"))
        elif op == "embed":
            out.append((owner_key(st["destination"]), "w"))
        return out

    cross_packet_read: set[str] = set()

    def packet_intervals(pkt: dict) -> dict[str, list[tuple[int, int]]]:
        steps = pkt["body"] + pkt["head"]
        stack: list[int] = []
        fj_span: dict[int, tuple[int, int]] = {}
        for i, st in enumerate(steps):
            if st.get("op") == "fork":
                stack.append(i)
            elif st.get("op") == "join":
                f = stack.pop()
                for k in range(f, i + 1):
                    if k in fj_span:
                        fj_span[k] = (min(fj_span[k][0], f), max(fj_span[k][1], i))
                    else:
                        fj_span[k] = (f, i)
        events: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for i, st in enumerate(steps):
            for bname, kind in step_accesses(st):
                events[bname].append((i, kind))
        intervals: dict[str, list[tuple[int, int]]] = {}
        for bname, evs in events.items():
            if evs and evs[0][1] == "r":
                cross_packet_read.add(bname)
            segs: list[tuple[int, int]] = []
            cs: int | None = None
            ce: int | None = None
            saw_read = False
            for idx, kind in evs:
                if kind == "s":
                    # Single-kernel scratch: live only during this step (expanded to fj_span below).
                    if cs is not None:
                        segs.append((cs, ce))
                        cs = ce = None
                        saw_read = False
                    segs.append((idx, idx))
                elif kind == "w":
                    # Only start a new independent live range after a prior read;
                    # consecutive writes stay one continuous span (protects multi-slice writes).
                    if cs is not None and saw_read:
                        segs.append((cs, ce))
                        cs = idx
                        ce = idx
                        saw_read = False
                    elif cs is None:
                        cs = idx
                        ce = idx
                    else:
                        ce = idx
                elif kind == "rw":
                    if cs is None:
                        cs = idx
                    ce = idx
                else:
                    if cs is None:
                        cs = 0
                    ce = idx
                    saw_read = True
            if cs is not None:
                segs.append((cs, ce))
            expanded: list[tuple[int, int]] = []
            for s, e in segs:
                s2, e2 = s, e
                for k in range(s, e + 1):
                    if k in fj_span:
                        s2 = min(s2, fj_span[k][0])
                        e2 = max(e2, fj_span[k][1])
                expanded.append((s2, e2))
            intervals[bname] = expanded
        return intervals

    pkt_ivs = [packet_intervals(p) for p in r0["packets"]]

    def iv_conflict(a: str, b: str) -> bool:
        for iv in pkt_ivs:
            ia, ib = iv.get(a), iv.get(b)
            if not ia or not ib:
                continue
            for sa, ea in ia:
                for sb, eb in ib:
                    if sa <= eb and sb <= ea:
                        return True
        return False

    placed: dict[str, list[tuple[str, int, int]]] = {
        p: [(p, 0, defs[p]["bytes"])] for p in pool_names
    }
    for b in defs.values():
        v = b.get("view")
        if v and v["parent"] in placed:
            off = v.get("offset", 0)
            placed[v["parent"]].append((b["name"], off, off + b["bytes"]))

    cands = [
        b
        for b in defs.values()
        if not any(k in b for k in ("weight", "prepared_weight", "prepared_tensor", "data", "view"))
        and b["name"] not in protected
        and b["name"] not in cross_packet_read
        and b["name"] not in pool_names
        and b["name"] not in view_parents
        and "residual." not in b["name"]
        and "engram14" not in b["name"]
        and "dspark.warm." not in b["name"]
        and not b["name"].endswith(".logits")
        and b["bytes"] >= 4 * 1048576
    ]
    cands.sort(key=lambda b: -b["bytes"])

    assignments: list[tuple[str, str, int, int]] = []
    for b in cands:
        name, sz = b["name"], b["bytes"]
        # Verify identical standalone size on all ranks.
        if any(
            next((rb["bytes"] for rb in r["buffers"] if rb["name"] == name), None) != sz
            for r in model["ranks"]
        ):
            continue
        for p in pool_names:
            if sz > defs[p]["bytes"] or iv_conflict(name, p):
                continue
            blocked = []
            for other, os_, oe_ in placed[p]:
                if other == p:
                    continue
                if iv_conflict(name, other):
                    blocked.append((os_, oe_))
            blocked.sort()
            off = 0
            for bs, be in blocked:
                if off + sz <= bs:
                    break
                off = max(off, (be + 255) & ~255)
            if off + sz <= defs[p]["bytes"]:
                placed[p].append((name, off, off + sz))
                assignments.append((name, p, off, sz))
                break

    if assignments:
        by_name = {name: (p, off) for name, p, off, _ in assignments}
        for rank in model["ranks"]:
            for b in rank["buffers"]:
                if b["name"] in by_name:
                    p, off = by_name[b["name"]]
                    b["view"] = dict(parent=p, offset=off)
            _topo_sort_buffers(rank)
    saved_mib = sum(sz for _, _, _, sz in assignments) / 1048576.0
    return len(assignments), round(saved_mib, 1)


def build(
    plan: Path,
    output: Path,
    *,
    workers: int = 16,
    model_dir: Path | None = None,
    fuse_packed_scales: bool = True,
    overlap_kv_gather: bool = True,
    hoist_pack_router: bool = True,
    ping_pong_attn: bool = True,
    ping_pong_moe: bool = True,
    upgrade_draft_mhc: bool = True,
    upgrade_verify_wob: bool = True,
    shard_engram14: bool = True,
    pack_workspaces: bool = True,
    upgrade_bf16_mma_pipe: bool = True,
    bf16_overrides: dict[tuple[int, int], tuple[int, int, int, int]] | None = None,
    draft_direct_bf16: tuple[int, int, int, int] | None = None,
    converge_sources: bool = False,
):
    from orinfer_build.models.deepseek_v41.build import compile_plan_tasks

    model, base, describe = stage_plan(
        plan,
        output,
        workers=workers,
        allow_resume=True,
        require_batch=True,
        validate_source=False,
        model_dir=model_dir,
    )
    tasks, stats = rewrite_model(
        model,
        describe,
        base=base,
        fuse_packed_scales=fuse_packed_scales,
        overlap_kv_gather=overlap_kv_gather,
        hoist_pack_router=hoist_pack_router,
        ping_pong_attn=ping_pong_attn,
        ping_pong_moe=ping_pong_moe,
        upgrade_draft_mhc=upgrade_draft_mhc,
        upgrade_verify_wob=upgrade_verify_wob,
        shard_engram14=shard_engram14,
        upgrade_bf16_mma_pipe=upgrade_bf16_mma_pipe,
        bf16_overrides=bf16_overrides,
        draft_direct_bf16=draft_direct_bf16,
    )
    if tasks:
        print(f"Compiling {len(tasks)} SP8 v2 kernels with {workers} workers...", flush=True)
        compiled = compile_plan_tasks(list(tasks.values()), base, workers, progress="sp8_v2_opt")

        def resolve_ph(mp: str) -> str:
            return compiled.get(mp, mp)

        for rank in model["ranks"]:
            for packet in rank["packets"]:
                for step in packet["body"] + packet["head"]:
                    if step.get("op") == "kernel":
                        step["manifest"] = resolve_ph(step["manifest"])
                        if step.get("uncompacted_manifest"):
                            step["uncompacted_manifest"] = resolve_ph(step["uncompacted_manifest"])
        live_manifests = {
            step["manifest"]
            for rank in model["ranks"]
            for packet in rank["packets"]
            for step in packet["body"] + packet["head"]
            if step.get("op") == "kernel"
        }
        model["row_selections"] = {
            resolve_ph(slot): [
                dict(v, kernels=[resolve_ph(k) for k in v["kernels"]]) for v in variants
            ]
            for slot, variants in model.get("row_selections", {}).items()
            if resolve_ph(slot) in live_manifests
        }

    # Optionally converge source_sha256 for operators touched by this pass.
    if converge_sources and tasks:
        from orinfer_build.common.files import atomic_json
        from orinfer_build.models.deepseek_v41.publication import manifests as plan_manifests

        touched = {t["operator"] for t in tasks.values()}
        identities: dict[str, set[str]] = {}
        for name in plan_manifests(model):
            spec = json.loads((base / name).read_text())
            identities.setdefault(spec["op"], set()).add(spec["source_sha256"])
        mixed = {op for op, vals in identities.items() if len(vals) > 1 and op in touched}
        if mixed:
            from orinfer_build.models.deepseek_v41.build import rebuild_kernels

            print(f"Converging source_sha256 for operators: {sorted(mixed)}", flush=True)
            convergence = base / "model-sp8-v2.json"
            atomic_json(convergence, model)
            rebuild_kernels(convergence, workers, operators=mixed)
            model = json.loads(convergence.with_name("model-sp8-v2-selected.json").read_text())

    packed_count, packed_mib = (0, 0.0)
    if pack_workspaces:
        packed_count, packed_mib = _pack_disjoint_workspaces(model, base)

    r0 = model["ranks"][0]
    standalone_mut = sum(
        b["bytes"]
        for b in r0["buffers"]
        if not any(k in b for k in ("weight", "prepared_weight", "prepared_tensor", "data", "view"))
    )
    report = dict(
        compiled_kernels=len(tasks),
        packed_workspaces=packed_count,
        packed_workspaces_mib=packed_mib,
        standalone_mutable_mib=round(standalone_mut / 1048576.0, 1),
        **stats,
    )
    return finalize_plan(
        model,
        base,
        output,
        owner_tables=True,
        model_dir=model_dir,
        report_name="sp8-v2-opt.json",
        report=report,
    )


def main():
    parser = plan_parser(__doc__, default_workers=16)
    parser.add_argument("--no-fuse-packed-scales", action="store_true")
    parser.add_argument("--no-overlap-kv-gather", action="store_true")
    parser.add_argument("--no-hoist-pack-router", action="store_true")
    parser.add_argument("--no-ping-pong-attn", action="store_true")
    parser.add_argument("--no-ping-pong-moe", action="store_true")
    parser.add_argument("--no-upgrade-draft-mhc", action="store_true")
    parser.add_argument("--no-upgrade-verify-wob", action="store_true")
    parser.add_argument("--no-shard-engram14", action="store_true")
    parser.add_argument("--no-pack-workspaces", action="store_true")
    parser.add_argument("--no-upgrade-bf16-mma-pipe", action="store_true")
    parser.add_argument("--converge-sources", action="store_true")
    parser.add_argument(
        "--bf16-overrides",
        default="",
        help="Comma-separated OUTxRED=BK:TM:TN:PS overrides for BF16 unit_scale dense.projection",
    )
    parser.add_argument(
        "--draft-direct-bf16",
        default="",
        help="Optional BK:TM:TN:PS override for Draft floating.direct_bf16 (16160x256)",
    )
    args = parser.parse_args()
    draft_cfg = (
        tuple(int(x) for x in args.draft_direct_bf16.split(":")) if args.draft_direct_bf16 else None
    )
    print(
        json.dumps(
            build(
                args.plan,
                args.output,
                workers=args.compile_workers,
                model_dir=args.model_dir,
                fuse_packed_scales=not args.no_fuse_packed_scales,
                overlap_kv_gather=not args.no_overlap_kv_gather,
                hoist_pack_router=not args.no_hoist_pack_router,
                ping_pong_attn=not args.no_ping_pong_attn,
                ping_pong_moe=not args.no_ping_pong_moe,
                upgrade_draft_mhc=not args.no_upgrade_draft_mhc,
                upgrade_verify_wob=not args.no_upgrade_verify_wob,
                shard_engram14=not args.no_shard_engram14,
                pack_workspaces=not args.no_pack_workspaces,
                upgrade_bf16_mma_pipe=not args.no_upgrade_bf16_mma_pipe,
                bf16_overrides=_parse_bf16_overrides(args.bf16_overrides),
                draft_direct_bf16=draft_cfg,
                converge_sources=args.converge_sources,
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
