"""Expand A2 DSv4.1 prefill row capacity (e.g. 2048 -> 4096), shrink/alias disjoint workspaces,
and apply bit-exact SP8 AIV/collective fusions.

Operates directly on a validated TP8 owner-row A2 execution package (such as pkg-v7),
preserving decode (pkt[0]), DSpark draft (pkt[4..6]), weights, vision, and sampling
contracts while upgrading target prefill packets (pkt[1..3]) and device_inputs.
"""

from copy import deepcopy
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
import struct

from orinfer_build.common.files import file_hash
from orinfer_build.contracts.ascend.geometry import physical_shapes
from orinfer_build.contracts.row_contract import expression, resolve
from orinfer_build.models.deepseek_v41.assembly import check_intermediate_liveness
from orinfer_build.models.deepseek_v41.batch import SIZES
from orinfer_build.models.deepseek_v41.transform import finalize_plan, plan_parser, stage_plan


def _operand(name: str, dtype: str, shape: list[int], access: str = "read") -> dict:
    return {"name": name, "dtype": dtype, "shape": list(shape), "access": access}


def _write_constant(base: Path, rel: str, payload: bytes) -> dict:
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            path.write_bytes(payload)
    else:
        path.write_bytes(payload)
    return dict(file=rel, sha256=file_hash(path))


def _ensure_buffer(rank: dict, defs: dict, name: str, size: int, view: dict | None = None) -> str:
    defn = dict(name=name, bytes=size)
    if view is not None:
        defn["view"] = view
    if name not in defs:
        defs[name] = defn
        rank["buffers"].append(defn)
    elif defs[name]["bytes"] != size or defs[name].get("view") != view:
        raise ValueError(f"Conflicting expanded buffer {name}: {defs[name]} != {defn}")
    return name


def _scale_exact(value: int, old_rows: int, new_rows: int) -> int:
    if (value * new_rows) % old_rows != 0:
        raise ValueError(f"Value {value} does not scale cleanly from {old_rows} to {new_rows}")
    return (value * new_rows) // old_rows


def _resize_kernel_task(
    spec: dict,
    old_rows: int,
    new_rows: int,
    ranks: int,
    *,
    old_swa: int | None = None,
    new_swa: int | None = None,
    decode_swa_only: bool = False,
):
    """Build a resized compiler task for a dynamic target prefill (or SWA-storage) kernel."""
    from kernels.ascend.private_rows import indirect
    from kernels.shared.rows import row_count
    from orinfer_build.models.deepseek_v41.build import kernel_rebuild_task

    old_local = old_rows // ranks
    task = kernel_rebuild_task(spec, "@pending")
    old_cap = task["row_capacity"]
    op = task["operator"]
    args = deepcopy(task["arguments"])
    is_swa_scatter = (
        op == "private_rows.kv_int8_scatter"
        and bool(args.get("logical_capacity"))
        and not args.get("retain_tail", False)
        and old_swa is not None
        and args.get("table_rows") == old_swa
    )
    is_swa_attn = (
        op
        in (
            "private_rows.attention_fused_selected_int8",
            "private_rows.kv_int8_gather_attention",
        )
        and old_swa is not None
        and args.get("swa_storage_rows") == old_swa
    )
    swa_changed = (
        old_swa is not None
        and new_swa is not None
        and new_swa != old_swa
        and (is_swa_scatter or is_swa_attn)
    )
    if decode_swa_only:
        if not swa_changed:
            return None, None, None
        new_cap = old_cap
    elif new_rows != old_rows and old_cap in (old_rows, old_local):
        new_cap = _scale_exact(old_cap, old_rows, new_rows)
    elif new_rows != old_rows and op == "memory.gather_rows" and args.get("table_rows") == old_rows:
        new_cap = old_cap
    elif swa_changed:
        new_cap = old_cap
    else:
        return None, None, None
    dynamic = dict(task["dynamic_arguments"])
    for key, factor in dynamic.items():
        args[key] = new_cap * factor
    if swa_changed:
        if is_swa_scatter:
            args["table_rows"] = new_swa
        if is_swa_attn:
            args["swa_storage_rows"] = new_swa
    # Resize secondary row-capacity parameters without touching private KV cache capacities
    # (e.g. kv_int8_scatter retain_tail has fixed owner-private table_rows=256).
    if not task.get("private") and not decode_swa_only:
        for key in ("table_rows", "scan_rows", "count"):
            if key in args and key not in dynamic:
                if args[key] in (old_rows, old_local, old_rows * 6, old_rows * 12):
                    args[key] = _scale_exact(args[key], old_rows, new_rows)
    if (
        not decode_swa_only
        and op == "memory.zero_row_tail"
        and args.get("capacity") in (old_rows, old_local)
    ):
        args["capacity"] = _scale_exact(args["capacity"], old_rows, new_rows)
    if (
        not decode_swa_only
        and op == "private_rows.attention_fused_selected_int8"
        and new_cap >= 512
        and args.get("rows_per_cta") == 13
    ):
        args["rows_per_cta"] = 1
        args["balanced_ctas"] = 20

    module = import_module(task["module"])
    factory = getattr(module, task["name"])
    eval_args = dict(args)
    m = row_count(new_cap, True)
    for key, factor in dynamic.items():
        eval_args[key] = m * factor
    function = factory(**eval_args)
    new_specs = deepcopy(spec["operands"])
    new_grid = None
    if task.get("private"):
        _, _, new_grid = indirect(
            function,
            task["columns"],
            task["owners"],
            new_cap,
            table_columns=task["table_columns"],
        )
        meta = deepcopy(task["metadata"])
        meta["_owner_token_capacity"] = new_cap
        meta["_owner_source_sha256"] = file_hash(Path(module.__file__))
        task.update(
            arguments=args,
            specs=new_specs,
            row_capacity=new_cap,
            capacity=new_cap,
            dynamic=dynamic,
            dynamic_arguments=dynamic,
            metadata=meta,
        )
    else:
        shapes = physical_shapes(function, new_cap)
        for port, shape in zip(new_specs, shapes, strict=True):
            port["shape"] = list(shape)
        task.update(
            arguments=args,
            specs=new_specs,
            row_capacity=new_cap,
            dynamic_arguments=dynamic,
        )
    return task, new_specs, new_grid


def _apply_sp8_fusions(
    model: dict,
    describe,
    *,
    new_rows: int,
    ranks: int,
    fuse_rope: bool,
    fuse_router: bool,
    overlap_shared: bool,
    hoist_weights_proj: bool = True,
):
    """Apply bit-exact SP8 AIV & collective fusions/overlaps on the full-capacity SP8 packet."""
    operand = _operand

    local = new_rows // ranks
    contract = model["batch"]
    extra_tasks = {}
    placeholder_specs = {}
    stats = dict(
        rope_partition_fused=0,
        interleave_rope_fused=0,
        weights_proj_hoisted=0,
        router_pair_fused=0,
        shared_router_overlapped=0,
    )

    def register(
        module_name: str,
        fn_name: str,
        arguments: dict,
        specs: list,
        cap: int,
        *,
        grid_limit: int = 64,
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
        if ident not in extra_tasks:
            key = f"@expand_opt_{len(extra_tasks)}"
            task["placeholder"] = key
            extra_tasks[ident] = task
            placeholder_specs[key] = dict(
                op=task["operator"],
                parameters=task["arguments"],
                operands=task["specs"],
            )
        return extra_tasks[ident]["placeholder"]

    def describe_any(step):
        if step.get("op") != "kernel":
            return None
        mp = step["manifest"]
        if mp in placeholder_specs:
            return placeholder_specs[mp]
        return describe(step)

    def op_of(step):
        if step.get("op") != "kernel":
            return step.get("op", "")
        sp = describe_any(step)
        return sp["op"] if sp else ""

    def step_buffers(step) -> set[str]:
        out = set(step.get("buffers", ()))
        for key in ("source", "destination", "values", "scales", "mask", "workspace", "groups"):
            val = step.get(key)
            if isinstance(val, str):
                out.add(val)
        return out

    # Indirect private_rows kernels' column buffers (for branch-safety check).
    indirect_bufs = {
        col["buffer"]
        for col in contract.get("columns", ())
        if col.get("role", "target") == "target" and col.get("decode") is False
    }

    for rank in model["ranks"]:
        r_idx = rank["rank"]
        defs = {b["name"]: b for b in rank["buffers"]}
        for packet in rank["packets"]:
            if (
                packet.get("batch_decode")
                or packet.get("role", "target") != "target"
                or packet.get("max_rows") is not None
            ):
                continue

            # Pass 1: Fuse ALL partial_rope + partition_rows (including non-adjacent L0 & Long+SWA layers)
            # and interleave_rows + inverse partial_rope.
            if fuse_rope:
                old = packet["body"]
                # Track open fork side-branch buffers so moving dst_buf write earlier never conflicts.
                side_stack = []
                side_at = []
                for step in old:
                    op = step.get("op")
                    if op == "fork":
                        side_stack.append([False, set()])
                    elif op == "switch":
                        side_stack[-1][0] = True
                    elif op == "join":
                        side_stack.pop()
                    else:
                        bufs = step_buffers(step)
                        if op == "kernel" and step.get("owners"):
                            bufs |= indirect_bufs
                        for frame in side_stack:
                            if not frame[0]:
                                frame[1] |= bufs
                    active_side = set()
                    for switched, bufs in side_stack:
                        if switched:
                            active_side |= bufs
                    side_at.append(active_side)

                skip_indices = set()
                new_body = []
                n = len(old)
                i = 0
                while i < n:
                    if i in skip_indices:
                        i += 1
                        continue
                    if op_of(old[i]) == "model_ops.partial_rope":
                        sp_r = describe(old[i])
                        pr_r = sp_r["parameters"]
                        if (
                            not pr_r.get("inverse", False)
                            and pr_r.get("batch_heads", False)
                            and pr_r.get("heads") == 8
                            and pr_r.get("dimension") == 512
                            and "row_expression" not in old[i]
                        ):
                            mid_buf = old[i]["buffers"][3]
                            # Find matching partition_rows consuming mid_buf without intervening conflict.
                            match_j = None
                            for j in range(i + 1, min(n, i + 64)):
                                if j in skip_indices:
                                    continue
                                if op_of(old[j]) == "memory.partition_rows":
                                    sp_p = describe(old[j])
                                    pr_p = sp_p["parameters"]
                                    if (
                                        "row_expression" not in old[j]
                                        and pr_p.get("all_partitions", False)
                                        and pr_p.get("dynamic_count", False)
                                        and pr_p.get("stride") == ranks
                                        and pr_p.get("first") == 0
                                        and pr_p.get("dtype") == "bfloat16"
                                        and pr_p.get("width") == 4096
                                        and old[j]["buffers"][0] == mid_buf
                                    ):
                                        dst_buf = old[j]["buffers"][1]
                                        intervening = set()
                                        for k in range(i + 1, j):
                                            if k not in skip_indices:
                                                intervening |= step_buffers(old[k])
                                        if (
                                            mid_buf not in intervening
                                            and dst_buf not in intervening
                                            and dst_buf not in side_at[i]
                                        ):
                                            match_j = j
                                        break
                                if mid_buf in step_buffers(old[j]):
                                    break
                            if match_j is not None:
                                dst_buf = old[match_j]["buffers"][1]
                                tail_steps = [
                                    old[k] for k in range(match_j + 1, n) if k not in skip_indices
                                ]
                                check_intermediate_liveness(
                                    tail_steps + packet["head"],
                                    [mid_buf],
                                    describe_any,
                                    contract,
                                    defs,
                                )
                                ph = register(
                                    "model_ops",
                                    "partial_rope_partition",
                                    dict(
                                        rows=new_rows,
                                        heads=8,
                                        dimension=512,
                                        stride=ranks,
                                        inverse=False,
                                    ),
                                    [
                                        operand("x", "bf16", [new_rows * 8, 512]),
                                        operand("cosine", "f32", [new_rows, 32]),
                                        operand("sine", "f32", [new_rows, 32]),
                                        operand("out", "bf16", [new_rows * 8, 512], "write"),
                                    ],
                                    new_rows,
                                )
                                new_body.append(
                                    dict(
                                        op="kernel",
                                        manifest=ph,
                                        buffers=[
                                            old[i]["buffers"][0],
                                            old[i]["buffers"][1],
                                            old[i]["buffers"][2],
                                            dst_buf,
                                        ],
                                    )
                                )
                                skip_indices.add(match_j)
                                if r_idx == 0:
                                    stats["rope_partition_fused"] += 1
                                i += 1
                                continue

                    if (
                        i + 1 < n
                        and (i + 1) not in skip_indices
                        and op_of(old[i]) == "memory.interleave_rows"
                        and op_of(old[i + 1]) == "model_ops.partial_rope"
                    ):
                        sp_i = describe(old[i])
                        sp_r = describe(old[i + 1])
                        pr_i = sp_i["parameters"]
                        pr_r = sp_r["parameters"]
                        if (
                            pr_r.get("inverse", False)
                            and pr_r.get("batch_heads", False)
                            and pr_r.get("heads") == 8
                            and pr_r.get("dimension") == 512
                            and "row_expression" not in old[i]
                            and "row_expression" not in old[i + 1]
                            and pr_i.get("dynamic_count", False)
                            and pr_i.get("ranks") == ranks
                            and pr_i.get("dtype") == "bfloat16"
                            and pr_i.get("width") == 4096
                            and old[i]["buffers"][1] == old[i + 1]["buffers"][0]
                        ):
                            mid_buf = old[i]["buffers"][1]
                            tail_steps = [old[k] for k in range(i + 2, n) if k not in skip_indices]
                            check_intermediate_liveness(
                                tail_steps + packet["head"],
                                [mid_buf],
                                describe_any,
                                contract,
                                defs,
                            )
                            ph = register(
                                "model_ops",
                                "interleave_partial_rope",
                                dict(
                                    rows=new_rows, heads=8, dimension=512, ranks=ranks, inverse=True
                                ),
                                [
                                    operand("x", "bf16", [new_rows * 8, 512]),
                                    operand("cosine", "f32", [new_rows, 32]),
                                    operand("sine", "f32", [new_rows, 32]),
                                    operand("out", "bf16", [new_rows * 8, 512], "write"),
                                ],
                                new_rows,
                            )
                            new_body.append(
                                dict(
                                    op="kernel",
                                    manifest=ph,
                                    buffers=[
                                        old[i]["buffers"][0],
                                        old[i + 1]["buffers"][1],
                                        old[i + 1]["buffers"][2],
                                        old[i + 1]["buffers"][3],
                                    ],
                                )
                            )
                            if r_idx == 0:
                                stats["interleave_rope_fused"] += 1
                            i += 2
                            continue

                    new_body.append(old[i])
                    i += 1
                packet["body"] = new_body

            # Pass 2: Hoist indexer weights_proj ([512,5120]->[512,32]) BEFORE norm.attn AllGather
            # on the 7 non-L20 Long+SWA layers, shrinking 5 MiB/rank AllGather to 32 KiB/rank (160x)!
            if hoist_weights_proj:
                old = packet["body"]
                n = len(old)
                replacements = {}  # idx -> list of steps
                seq_wt_buf = None
                all_wt_buf = None
                ws_wt_buf = None
                part32_ph = None
                for i, step in enumerate(old):
                    if (
                        step.get("op") != "gather"
                        or step.get("trace_only")
                        or not step.get("source", "").endswith(".norm.attn")
                        or not step.get("destination", "").endswith(".norm.attn")
                    ):
                        continue
                    dst = step["destination"]
                    # Collect ALL accesses to dst until next gather writing dst (or end of body).
                    uses = []
                    for j in range(i + 1, n):
                        st = old[j]
                        if st.get("op") == "gather" and st.get("destination") == dst:
                            break
                        if dst in step_buffers(st):
                            uses.append(j)
                    if len(uses) != 1:
                        continue
                    p_idx = uses[0]
                    if op_of(old[p_idx]) != "memory.partition_rows":
                        continue
                    sp_p = describe(old[p_idx])
                    pr_p = sp_p["parameters"]
                    if (
                        pr_p.get("all_partitions", False)
                        or not pr_p.get("dynamic_count", False)
                        or pr_p.get("stride") != ranks
                        or pr_p.get("first") != r_idx
                        or pr_p.get("width") != 5120
                        or pr_p.get("dtype") != "bfloat16"
                        or old[p_idx]["buffers"][0] != dst
                    ):
                        continue
                    hidden_buf = old[p_idx]["buffers"][1]
                    # Confirm hidden_buf is read ONLY by weights_proj before next write to hidden_buf.
                    h_uses = []
                    for k in range(p_idx + 1, n):
                        st = old[k]
                        if op_of(st) == "memory.partition_rows" and st["buffers"][1] == hidden_buf:
                            break
                        if hidden_buf in step_buffers(st):
                            h_uses.append(k)
                    if len(h_uses) != 1:
                        continue
                    w_idx = h_uses[0]
                    if op_of(old[w_idx]) != "dense.projection":
                        continue
                    sp_w = describe(old[w_idx])
                    pr_w = sp_w["parameters"]
                    if (
                        pr_w.get("output") != 32
                        or pr_w.get("reduction") != 5120
                        or pr_w.get("integer", False)
                        or old[w_idx]["buffers"][0] != hidden_buf
                    ):
                        continue
                    # Safe to hoist! Create tiny 32-col buffers and 32-col partition_rows.
                    if seq_wt_buf is None:
                        seq_wt_buf = _ensure_buffer(
                            rank, defs, "batch.prefill.sequence.index.weights", local * 32 * 2
                        )
                        all_wt_buf = _ensure_buffer(
                            rank, defs, "batch.prefill.index.weights.all", new_rows * 32 * 2
                        )
                        ws_wt_buf = _ensure_buffer(
                            rank, defs, "batch.prefill.sequence.index.weights.ws", local * 32 * 4
                        )
                    if part32_ph is None:
                        part32_ph = register(
                            "memory",
                            "partition_rows",
                            dict(
                                rows=new_rows,
                                count=local,
                                width=32,
                                first=r_idx,
                                stride=ranks,
                                dtype="bfloat16",
                                dynamic_count=True,
                            ),
                            [
                                operand("source", "bf16", [new_rows, 32]),
                                operand("out", "bf16", [local, 32], "write"),
                            ],
                            new_rows,
                        )
                    w_step = old[w_idx]
                    replacements[i] = [
                        dict(
                            op="kernel",
                            manifest=w_step["manifest"],
                            buffers=[
                                step["source"],
                                w_step["buffers"][1],
                                "norot.ones256",
                                w_step["buffers"][3],
                                seq_wt_buf,
                                ws_wt_buf,
                            ],
                            row_expression=expression(f"(m + {ranks - 1}) // {ranks}"),
                        ),
                        dict(
                            op="gather",
                            source=seq_wt_buf,
                            destination=all_wt_buf,
                            elements=local * 32,
                            fp32=False,
                            elements_expression=expression(f"((m + {ranks - 1}) // {ranks}) * 32"),
                        ),
                    ]
                    replacements[p_idx] = [
                        dict(
                            op="kernel",
                            manifest=part32_ph,
                            buffers=[all_wt_buf, w_step["buffers"][4]],
                        )
                    ]
                    replacements[w_idx] = []
                    if r_idx == 0:
                        stats["weights_proj_hoisted"] += 1

                if replacements:
                    new_body = []
                    for i, step in enumerate(old):
                        if i in replacements:
                            new_body.extend(replacements[i])
                        else:
                            new_body.append(step)
                    packet["body"] = new_body

            # Pass 3: Pack router.indices + router.weights into 1 AllGather, and optionally hoist
            # shared_expert fork BEFORE router AllGather so shared_expert overlaps HCCL + routing!
            if fuse_router:
                old = packet["body"]
                new_body = []
                i = 0
                n = len(old)
                send_buf = _ensure_buffer(
                    rank, defs, "batch.prefill.sequence.router.pair.send", local * 16 * 4
                )
                recv_buf = _ensure_buffer(
                    rank, defs, "batch.prefill.router.pair.recv", new_rows * 16 * 4
                )
                pk_ph = register(
                    "transport",
                    "pack_router_pair",
                    dict(rows=new_rows, routes=8, ranks=ranks),
                    [
                        operand("indices", "i32", [local, 8]),
                        operand("weights", "f32", [local, 8]),
                        operand("out", "i32", [local, 16], "write"),
                    ],
                    new_rows,
                )
                up_ph = register(
                    "transport",
                    "unpack_router_pair",
                    dict(rows=new_rows, routes=8, ranks=ranks),
                    [
                        operand("source", "i32", [new_rows, 16]),
                        operand("indices", "i32", [new_rows, 8], "write"),
                        operand("weights", "f32", [new_rows, 8], "write"),
                    ],
                    new_rows,
                )
                while i < n:
                    if (
                        i + 1 < n
                        and old[i].get("op") == "gather"
                        and old[i + 1].get("op") == "gather"
                        and old[i].get("source", "").endswith(".router.indices")
                        and old[i + 1].get("source", "").endswith(".router.weights")
                        and not old[i].get("trace_only")
                        and not old[i + 1].get("trace_only")
                    ):
                        g_idx, g_wt = old[i], old[i + 1]
                        router_seq = [
                            dict(
                                op="kernel",
                                manifest=pk_ph,
                                buffers=[g_idx["source"], g_wt["source"], send_buf],
                            ),
                            dict(
                                op="gather",
                                source=send_buf,
                                destination=recv_buf,
                                elements=local * 16,
                                fp32=False,
                                int32=True,
                                elements_expression=expression(
                                    f"((m + {ranks - 1}) // {ranks}) * 16"
                                ),
                            ),
                            dict(
                                op="kernel",
                                manifest=up_ph,
                                buffers=[recv_buf, g_idx["destination"], g_wt["destination"]],
                            ),
                        ]
                        if r_idx == 0:
                            stats["router_pair_fused"] += 1
                        # Check if immediately followed by fork { shared_expert (3 steps) } switch { routing + MoE }
                        if (
                            overlap_shared
                            and i + 6 < n
                            and old[i + 2].get("op") == "fork"
                            and op_of(old[i + 3]) == "dense.projection"
                            and op_of(old[i + 4]) == "model_ops.swiglu_packed_quant"
                            and op_of(old[i + 5]) == "dense.projection"
                            and old[i + 6].get("op") == "switch"
                        ):
                            new_body.extend(old[i + 2 : i + 7])  # fork, up, swiglu, down, switch
                            new_body.extend(router_seq)
                            if r_idx == 0:
                                stats["shared_router_overlapped"] += 1
                            i += 7
                            continue
                        new_body.extend(router_seq)
                        i += 2
                        continue
                    new_body.append(old[i])
                    i += 1
                packet["body"] = new_body

    return extra_tasks, stats


def build(
    plan: Path,
    output: Path,
    *,
    rows: int = 4096,
    workers: int = 16,
    model_dir: Path | None = None,
    fuse_rope: bool = True,
    fuse_router: bool = True,
    overlap_shared: bool = True,
    hoist_weights_proj: bool = True,
):
    model, base, describe = stage_plan(
        plan,
        output,
        workers=workers,
        allow_resume=True,
        require_batch=True,
        validate_source=True,
        model_dir=model_dir,
    )
    ranks = len(model["ranks"])
    prefill_packets = [
        p
        for p in model["ranks"][0]["packets"]
        if p.get("role", "target") == "target" and not p.get("batch_decode")
    ]
    old_rows = prefill_packets[0]["rows"]
    if rows < old_rows or rows % 1024 != 0 or rows % ranks != 0 or rows > 8192:
        raise ValueError(
            f"Target rows {rows} must be a multiple of 1024 and {ranks} in {old_rows}..8192"
        )
    new_local = rows // ranks
    contract = model["batch"]
    # Circular SWA KV storage must hold at least rows + 127 tokens (aligned to 256)
    # so scattering a full chunk never overwrites the 127-token lookback window of
    # the chunk's first token before attention reads it. Prefer power-of-2 8192 for
    # M in (3968, 8064] so modulo compiles to bitwise AND.
    r0_defs = {b["name"]: b for b in model["ranks"][0]["buffers"]}
    old_swa = r0_defs["cache.swa.0"]["bytes"] // 512 if "cache.swa.0" in r0_defs else None
    if old_swa is not None:
        need_swa = ((rows + 127 + 255) // 256) * 256
        new_swa = max(old_swa, need_swa)
    else:
        new_swa = None

    # 1. Update target prefill packet capacities & work_ranges.
    for rank in model["ranks"]:
        for packet in rank["packets"]:
            if packet.get("role", "target") == "target" and not packet.get("batch_decode"):
                packet["rows"] = rows
    for wr in contract.get("work_ranges", {}).values():
        if wr["max_rows"] == old_rows:
            wr["max_rows"] = rows
        elif wr["max_rows"] == old_rows // ranks:
            wr["max_rows"] = new_local

    # 2. Shrink non-SP attention workspace columns via max_rows so HBM stays bounded at M=4096.
    shrunk_columns = {}
    for col in contract["columns"]:
        if col.get("role", "target") != "target" or col.get("decode") is not False:
            continue
        if col.get("row_partition", 1) != 1:
            continue
        buf = col["buffer"]
        if any(
            buf.endswith(s)
            for s in (
                ".attention.gathered.640",
                ".attention.gathered.128",
                ".attention.mask.640",
                ".attention.mask.128",
            )
        ):
            col["max_rows"] = (
                new_local  # 512 for M=4096, covers both pkt[1..2] (<=127) and SP8 view (512)
            )
            shrunk_columns[buf] = new_local * col["row_bytes"]
        elif any(
            buf.endswith(s)
            for s in (
                ".attention.cube.score.640",
                ".attention.cube.score.128",
                ".attention.cube.prob.640",
                ".attention.cube.prob.128",
                ".attention.cube.workspace",
            )
        ):
            col["max_rows"] = rows // 2  # Matches SP8 64-head query_attention.view byte size
            shrunk_columns[buf] = (rows // 2) * col["row_bytes"]

    # 3. Write resized row-dependent constant data files.
    ones_full = _write_constant(base, f"data/ones{rows}.bin", struct.pack("<f", 1.0) * rows)
    ones_local = _write_constant(
        base, f"data/ones{new_local}.bin", struct.pack("<f", 1.0) * new_local
    )
    dec_ident = _write_constant(
        base,
        f"data/decoder-identity-{rows}.bin",
        b"".join(i.to_bytes(4, "little") for i in range(rows)),
    )
    exp_token = _write_constant(
        base, f"data/expert.split.m{rows}.token.bin", struct.pack("<f", 1.0) * (rows * 6 * 2)
    )

    # 4. Resize target prefill kernels (including row_selections & uncompacted_manifest) and track exact operand sizes.
    resized_tasks = {}  # old_manifest -> (placeholder, task, new_specs, new_grid)
    required_bytes = {}  # buffer_name -> (exact_or_none, max_scratch)

    def note_bytes(buf: str, size: int, scratch: bool = False):
        cur_exact, cur_scratch = required_bytes.get(buf, (None, 0))
        if scratch:
            required_bytes[buf] = (cur_exact, max(cur_scratch, size))
        else:
            if cur_exact is not None and cur_exact != size:
                raise ValueError(f"Conflicting exact size for {buf}: {cur_exact} != {size}")
            required_bytes[buf] = (size, cur_scratch)

    def ensure_resized_manifest(manifest_path: str, *, decode_swa_only: bool = False):
        cache_key = (manifest_path, decode_swa_only)
        if cache_key in resized_tasks:
            return resized_tasks[cache_key]
        spec = json.loads((base / manifest_path).read_text())
        task, new_specs, new_grid = _resize_kernel_task(
            spec,
            old_rows,
            rows,
            ranks,
            old_swa=old_swa,
            new_swa=new_swa,
            decode_swa_only=decode_swa_only,
        )
        if task is None:
            resized_tasks[cache_key] = (manifest_path, None, spec["operands"], None)
            return resized_tasks[cache_key]
        placeholder = f"@resize_{len(resized_tasks)}"
        task["placeholder"] = placeholder
        if task.get("private"):
            task["key"] = placeholder
        resized_tasks[cache_key] = (placeholder, task, new_specs, new_grid)
        return resized_tasks[cache_key]

    work_grid_updates = {}
    new_work_buffers = {}  # new_work_name -> (grid, bytes, old_work_name)
    replay_tables = set((contract.get("decoder_replay") or {}).get("tables", ()))
    for rank in model["ranks"]:
        for packet in rank["packets"]:
            if packet.get("role", "target") != "target":
                continue
            if packet.get("batch_decode"):
                if old_swa is not None and new_swa is not None and new_swa != old_swa:
                    for step in packet["body"] + packet["head"]:
                        if step.get("op") == "kernel":
                            ph, _, _, _ = ensure_resized_manifest(
                                step["manifest"], decode_swa_only=True
                            )
                            step["manifest"] = ph
                            if step.get("uncompacted_manifest"):
                                uph, _, _, _ = ensure_resized_manifest(
                                    step["uncompacted_manifest"], decode_swa_only=True
                                )
                                step["uncompacted_manifest"] = uph
                continue
            for step in packet["body"] + packet["head"]:
                op = step["op"]
                if op == "kernel":
                    old_m = step["manifest"]
                    ph, task, new_specs, new_grid = ensure_resized_manifest(old_m)
                    step["manifest"] = ph
                    if new_grid is not None:
                        old_w = step["buffers"][0]
                        if contract["work"].get(old_w) != new_grid:
                            prefix = old_w.rsplit(".", 1)[0] + "."
                            part = contract.get("partitioned_tables", {}).get(old_w)
                            wr = contract.get("work_ranges", {}).get(old_w)
                            in_replay = old_w in replay_tables
                            digest = hashlib.sha256(
                                json.dumps(
                                    dict(
                                        grid=new_grid,
                                        part=part,
                                        wr=wr,
                                        in_replay=in_replay,
                                    ),
                                    sort_keys=True,
                                ).encode()
                            ).hexdigest()[:16]
                            new_w = prefix + digest
                            step["buffers"][0] = new_w
                            w_bytes = (
                                math.prod(new_specs[0]["shape"]) * SIZES[new_specs[0]["dtype"]]
                            )
                            if new_w in new_work_buffers:
                                prev_old = new_work_buffers[new_w][2]
                                if (prev_old in replay_tables) != in_replay:
                                    raise ValueError(
                                        f"Work buffer replay collision: {new_w} ({prev_old} vs {old_w})"
                                    )
                            new_work_buffers[new_w] = (new_grid, w_bytes, old_w)
                        step["owner_work"] = new_grid
                        work_grid_updates[step["buffers"][0]] = new_grid
                    if task is not None:
                        for bname, port in zip(step["buffers"], new_specs, strict=True):
                            sz = math.prod(port["shape"]) * SIZES[port["dtype"]]
                            note_bytes(bname, sz, scratch=(port.get("access") == "scratch"))
                    if step.get("uncompacted_manifest"):
                        uph, _, _, _ = ensure_resized_manifest(step["uncompacted_manifest"])
                        step["uncompacted_manifest"] = uph
                elif op in ("w4", "w4_a4", "w8"):
                    step["rows"] = _scale_exact(step["rows"], old_rows, rows)
                    if op == "w4_a4":
                        note_bytes(step["buffers"][0], step["rows"] * step["input"] // 2)
                        note_bytes(step["buffers"][4], step["rows"] * 4)
                        note_bytes(step["buffers"][5], step["rows"] * step["output"] * 2)
                    elif op == "w8":
                        note_bytes(step["buffers"][0], step["rows"] * step["input"])
                        note_bytes(step["buffers"][4], step["rows"] * 4)
                        note_bytes(step["buffers"][5], step["rows"] * step["output"] * 2)
                    elif op == "w4":
                        note_bytes(step["buffers"][0], step["rows"] * step["input"])
                        note_bytes(step["buffers"][4], step["rows"] * 4)
                        note_bytes(step["buffers"][5], step["rows"] * step["output"] * 2)
                elif op in ("gather", "reduce", "exchange"):
                    if step.get("owners"):
                        continue
                    if "elements_expression" in step:
                        step["elements"] = resolve(step["elements_expression"], rows)
                    elif not step.get("fixed_rows"):
                        step["elements"] = _scale_exact(step["elements"], old_rows, rows)
                    el_bytes = 4 if (step.get("fp32") or step.get("int32")) else 2
                    rb = (
                        step["elements"]
                        * el_bytes
                        * (ranks if step.get("scatter") or op == "exchange" else 1)
                    )
                    wb = (
                        step["elements"] * el_bytes * (ranks if op in ("gather", "exchange") else 1)
                    )
                    note_bytes(step["source"], rb, scratch=True)
                    note_bytes(step["destination"], wb, scratch=True)
                elif op == "lookup":
                    sharded = step.get("sharded_ranks", 1)
                    lrows = rows // sharded
                    note_bytes(step["values"], lrows * 24 * 256)
                    note_bytes(step["scales"], lrows * 24 * 32)
                    note_bytes(step["mask"], rows)
                elif op == "embed":
                    cols = step.get("columns", 5120)
                    note_bytes(step["destination"], rows * cols * 2)

    for wname, grid in work_grid_updates.items():
        contract["work"][wname] = grid
    for new_w, (_, w_bytes, old_w) in new_work_buffers.items():
        if old_w in contract.get("work_ranges", {}) and new_w not in contract["work_ranges"]:
            contract["work_ranges"][new_w] = deepcopy(contract["work_ranges"][old_w])
        if (
            old_w in contract.get("partitioned_tables", {})
            and new_w not in contract["partitioned_tables"]
        ):
            contract["partitioned_tables"][new_w] = contract["partitioned_tables"][old_w]
        replay = contract.get("decoder_replay")
        if replay and old_w in replay.get("tables", ()) and new_w not in replay["tables"]:
            replay["tables"] = sorted(set(replay["tables"]) | {new_w})
        for rank in model["ranks"]:
            defs = {b["name"]: b for b in rank["buffers"]}
            _ensure_buffer(rank, defs, new_w, w_bytes)

    # Resize row_selections for target prefill slots and note any variant scratch extents.
    slot_buffers = {}
    for packet in model["ranks"][0]["packets"]:
        if packet.get("role", "target") != "target" or packet.get("batch_decode"):
            continue
        for step in packet["body"] + packet["head"]:
            if step.get("op") == "kernel" and not step.get("owners"):
                slot_buffers.setdefault(step["manifest"], []).append(step["buffers"])
    new_selections = {}
    for slot, variants in model.get("row_selections", {}).items():
        slot_entry = resized_tasks.get((slot, False))
        if slot_entry is not None and slot_entry[1] is not None:
            new_slot = slot_entry[0]
            new_vars = []
            for v in variants:
                v2 = deepcopy(v)
                new_ks = []
                for k in v["kernels"]:
                    kph, _, kspecs, _ = ensure_resized_manifest(k)
                    new_ks.append(kph)
                    for step_bufs in slot_buffers.get(new_slot, ()):
                        for bname, port in zip(step_bufs, kspecs, strict=True):
                            if port.get("access") == "scratch":
                                note_bytes(
                                    bname,
                                    math.prod(port["shape"]) * SIZES[port["dtype"]],
                                    scratch=True,
                                )
                v2["kernels"] = new_ks
                new_vars.append(v2)
            new_selections[new_slot] = new_vars
        else:
            new_selections[slot] = variants
    model["row_selections"] = new_selections

    # Also enforce column byte sizes on all target prefill columns.
    for col in contract["columns"]:
        if col.get("role", "target") != "target" or col.get("decode") is not False:
            continue
        if col.get("row_bytes") is None:
            continue
        stride = col.get("row_partition", 1)
        cap = col.get("max_rows", rows)
        col_rows = (cap + stride - 1) // stride + contract["owners"] * (
            col.get("row_alignment", 1) - 1
        )
        note_bytes(col["buffer"], col_rows * col["row_bytes"])

    # Coordinate / decoder_coordinate buffers.
    coord_row_bytes = dict(
        base_cos=128,
        base_sin=128,
        long_cos=128,
        long_sin=128,
        source_cos=128,
        source_sin=128,
        slots=4,
        c2_slots=4,
        swa_indices=512,
        source_swa_indices=512,
        c1_indices=4,
        c2_indices=4,
        c1_lengths=4,
        c2_lengths=4,
        ring=32,
        premix=32,
        input_ids=4,
        image_rows=4,
    )
    for p in prefill_packets:
        for coords in (p["coordinates"], p.get("decoder_coordinates") or {}):
            for k, bname in coords.items():
                if isinstance(bname, str) and k in coord_row_bytes:
                    note_bytes(bname, rows * coord_row_bytes[k])

    # 5. Update buffer definitions across all 8 ranks.
    for rank in model["ranks"]:
        defs = {b["name"]: b for b in rank["buffers"]}
        old_sizes = {b["name"]: b["bytes"] for b in rank["buffers"]}
        # Drop prior fixed workspace-pool views when resizing rows so stale offsets from
        # an earlier _pack_disjoint_workspaces pass cannot collide at the new row count.
        if rows != old_rows:
            workspace_pools = {
                "batch.prefill.w4.workspace",
                "expert.split.m2048.down.partial",
                "expert.split.m2048.k5120.n2304.e48.partial",
                "batch.prefill.m2048.expert.output",
                "batch.prefill.m2048.expert.up.output",
            }
            for b in rank["buffers"]:
                v = b.get("view")
                if v and v.get("parent") in workspace_pools and not v.get("offset_expression"):
                    b.pop("view", None)
        for b in rank["buffers"]:
            name = b["name"]
            if name in ("ones2048", "dspark.warm.ones2048"):
                b.pop("prepared_tensor", None)
                b["bytes"] = rows * 4
                b["data"] = ones_full
                continue
            if name == "norot.ones256":
                b.pop("prepared_tensor", None)
                b["bytes"] = new_local * 4
                b["data"] = ones_local
                continue
            if name == "batch.decoder.identity":
                b.pop("prepared_tensor", None)
                b["bytes"] = rows * 4
                b["data"] = dec_ident
                continue
            if name == "expert.split.m2048.k5120.n2304.e48.token":
                b["bytes"] = rows * 6 * 2 * 4
                b["data"] = exp_token
                continue
            if any(k in b for k in ("weight", "prepared_weight", "prepared_tensor", "data")):
                continue
            if name == "batch.prefill.indexer.packed.query":
                b["bytes"] = new_local * 32 * 128
                continue
            if name in (
                "batch.prefill.indexer.packed.scale",
                "batch.prefill.indexer.packed.weights",
            ):
                b["bytes"] = new_local * 32 * 2
                continue
            if name in contract["private"]:
                if (
                    old_swa is not None
                    and new_swa is not None
                    and new_swa != old_swa
                    and name.startswith("cache.swa.")
                ):
                    if name.endswith(".scale") and b["bytes"] == old_swa * 16:
                        b["bytes"] = new_swa * 16
                    elif not name.endswith(".scale") and b["bytes"] == old_swa * 512:
                        b["bytes"] = new_swa * 512
                continue
            # Update dynamic row_capacity views.
            view = b.get("view")
            if view and view.get("row_capacity") == old_rows:
                view["row_capacity"] = rows
                view["offset"] = resolve(view["offset_expression"], rows)
            if name in shrunk_columns:
                b["bytes"] = shrunk_columns[name]
            elif name in required_bytes:
                exact, scratch = required_bytes[name]
                target = exact if exact is not None else max(b["bytes"], scratch)
                if exact is not None and scratch > exact:
                    raise ValueError(
                        f"Scratch requirement {scratch} exceeds exact size {exact} for {name}"
                    )
                b["bytes"] = target
            elif (
                view
                and view.get("parent") in required_bytes
                and view.get("offset", 0) == 0
                and not view.get("offset_expression")
                and old_sizes[name] == old_sizes[view["parent"]]
            ):
                # Whole-buffer zero-offset transport view follows its parent.
                p_exact, p_scratch = required_bytes[view["parent"]]
                b["bytes"] = p_exact if p_exact is not None else max(b["bytes"], p_scratch)

        # Ensure view parents are at least as large as their children.
        for b in rank["buffers"]:
            v = b.get("view")
            if v and not any(
                k in defs[v["parent"]]
                for k in ("weight", "prepared_weight", "prepared_tensor", "data")
            ):
                need = v.get("offset", 0) + b["bytes"]
                if defs[v["parent"]]["bytes"] < need:
                    defs[v["parent"]]["bytes"] = need

        # Size ACLNN grouped-matmul workspace for expanded M (608 MiB at M=4096, 912 MiB at M=6144).
        if rows > old_rows and "batch.prefill.w4.workspace" in defs:
            target_ws = ((608 * rows + 4095) // 4096) << 20
            defs["batch.prefill.w4.workspace"]["bytes"] = max(
                defs["batch.prefill.w4.workspace"]["bytes"], target_ws
            )

        # 6. Apply disjoint workspace aliasing (saves ~2.4-3.2 GiB/card -> net HBM stays bounded).
        def alias(child: str, parent: str, offset: int = 0):
            if child not in defs or parent not in defs:
                return
            if defs[child]["bytes"] + offset > defs[parent]["bytes"]:
                raise ValueError(
                    f"Alias {child} ({defs[child]['bytes']} + {offset}) exceeds {parent} ({defs[parent]['bytes']})"
                )
            defs[child]["view"] = dict(parent=parent, offset=offset)

        # Single-kernel attention cube scratch (disjoint from MoE w4_a4) packs inside w4.workspace.
        # NOTE: attention.gathered.640 MUST stay standalone because Tail layers 21..39 use reuse_long=True
        # and read Long-KV from attention.gathered.640 across intervening MoE w4_a4 layers!
        if "batch.prefill.w4.workspace" in defs:
            ws_bytes = defs["batch.prefill.w4.workspace"]["bytes"]
            sc_name = "batch.prefill.m2048.attention.cube.score.640"
            pr_name = "batch.prefill.m2048.attention.cube.prob.640"
            cw_name = "batch.prefill.m2048.attention.cube.workspace"
            if sc_name in defs and pr_name in defs and cw_name in defs:
                off1 = (defs[sc_name]["bytes"] + 255) & ~255
                off2 = (off1 + defs[pr_name]["bytes"] + 255) & ~255
                if off2 + defs[cw_name]["bytes"] <= ws_bytes:
                    alias(sc_name, "batch.prefill.w4.workspace", 0)
                    alias(pr_name, "batch.prefill.w4.workspace", off1)
                    alias(cw_name, "batch.prefill.w4.workspace", off2)
            # Final head & warm-draft scratch never execute concurrently with body MoE w4_a4 or expert.split partials.
            if (
                "batch.prefill.m2048.fp32.partial.logits" in defs
                and defs["batch.prefill.m2048.fp32.partial.logits"]["bytes"] <= ws_bytes
            ):
                alias("batch.prefill.m2048.fp32.partial.logits", "batch.prefill.w4.workspace", 0)
        if "dspark.warm.batch.prefill.m2048.features" in defs:
            # Ensure incremental runs from older expanded plans drop any legacy alias.
            defs["dspark.warm.batch.prefill.m2048.features"].pop("view", None)
        if "expert.split.m2048.down.partial" in defs:
            dp_bytes = defs["expert.split.m2048.down.partial"]["bytes"]
            # NOTE: Do NOT alias dspark.warm.batch.prefill.m2048.features here!
            # In Packet[1..2], vector.mean_sections writes its 3 slices across L36/L37/L38
            # while L37/L38 MoE w4_a4 overwrites expert.split.m2048.down.partial.
            fn_fp32_end = 0
            if (
                "batch.prefill.m2048.final.norm.fp32" in defs
                and defs["batch.prefill.m2048.final.norm.fp32"]["bytes"] <= dp_bytes
            ):
                alias(
                    "batch.prefill.m2048.final.norm.fp32",
                    "expert.split.m2048.down.partial",
                    0,
                )
                fn_fp32_end = (defs["batch.prefill.m2048.final.norm.fp32"]["bytes"] + 255) & ~255
            if (
                "batch.prefill.m2048.final.norm" in defs
                and fn_fp32_end + defs["batch.prefill.m2048.final.norm"]["bytes"] <= dp_bytes
            ):
                alias(
                    "batch.prefill.m2048.final.norm",
                    "expert.split.m2048.down.partial",
                    fn_fp32_end,
                )
        if "batch.prefill.w4.workspace" in defs:
            ws_bytes = defs["batch.prefill.w4.workspace"]["bytes"]
            warm_cube = "dspark.warm.batch.prefill.m2048.cube.False.5120.2048"
            logits_part = "batch.prefill.m2048.fp32.partial.logits"
            warm_off = (
                (defs[logits_part]["bytes"] + 255) & ~255
                if logits_part in defs
                and defs[logits_part].get("view", {}).get("parent") == "batch.prefill.w4.workspace"
                else 0
            )
            if warm_cube in defs and warm_off + defs[warm_cube]["bytes"] <= ws_bytes:
                alias(warm_cube, "batch.prefill.w4.workspace", warm_off)
            elif "expert.split.m2048.k5120.n2304.e48.partial" in defs:
                up_bytes = defs["expert.split.m2048.k5120.n2304.e48.partial"]["bytes"]
                if warm_cube in defs and defs[warm_cube]["bytes"] <= up_bytes:
                    alias(warm_cube, "expert.split.m2048.k5120.n2304.e48.partial", 0)
        # SWA attention workspaces alias Long+SWA attention workspaces (disjoint layers, L0..19 only).
        alias(
            "batch.prefill.m2048.attention.gathered.128",
            "batch.prefill.m2048.attention.gathered.640",
            0,
        )
        alias("batch.prefill.m2048.attention.mask.128", "batch.prefill.m2048.attention.mask.640", 0)
        alias(
            "batch.prefill.m2048.attention.cube.score.128",
            "batch.prefill.m2048.attention.cube.score.640",
            0,
        )
        alias(
            "batch.prefill.m2048.attention.cube.prob.128",
            "batch.prefill.m2048.attention.cube.prob.640",
            0,
        )
        # DSpark draft workspaces alias target prefill workspaces (disjoint packets).
        alias("dspark.draft.batch.prefill.w4.workspace", "batch.prefill.w4.workspace", 0)
        alias(
            "dspark.draft.batch.prefill.m512.fp32.partial.logits",
            "batch.prefill.m2048.fp32.partial.logits",
            0,
        )
        alias(
            "dspark.draft.batch.prefill.m512.dspark.attention.gathered",
            "batch.prefill.m2048.attention.gathered.640",
            0,
        )
        # Engram compute-stream intermediates (L1/L14 pre-attention) pack inside w4.workspace
        # (disjoint from Attention and MoE) so up.partial / expert.up.output / expert.output
        # become leaf buffers eligible for liveness workspace packing (~1.3-1.8 GiB saved).
        alias("batch.prefill.m2048.engram.original", "expert.split.m2048.down.partial", 0)
        eg_names = (
            "batch.prefill.m2048.engram.gathered",
            "batch.prefill.m2048.engram.projected",
            "batch.prefill.m2048.engram.key",
        )
        if "batch.prefill.w4.workspace" in defs and all(n in defs for n in eg_names):
            ws_bytes = defs["batch.prefill.w4.workspace"]["bytes"]
            eg_off0 = 0
            eg_off1 = (defs[eg_names[0]]["bytes"] + 255) & ~255
            eg_off2 = (eg_off1 + defs[eg_names[1]]["bytes"] + 255) & ~255
            if eg_off2 + defs[eg_names[2]]["bytes"] <= ws_bytes:
                alias(eg_names[0], "batch.prefill.w4.workspace", eg_off0)
                alias(eg_names[1], "batch.prefill.w4.workspace", eg_off1)
                alias(eg_names[2], "batch.prefill.w4.workspace", eg_off2)
                # up.partial / expert.up.output / expert.output are strictly sequential & disjoint
                # from down.partial (w1w3 -> finish_split dies before w2 -> down.partial; W8 L15/L39
                # never uses down.partial). Aliasing at offset 0 preserves 2 MiB base alignment and
                # reclaims ~1.30 GiB @6144 / ~1.73 GiB @8192 while keeping liveness anchored to down.partial.
                if "expert.split.m2048.down.partial" in defs:
                    dp_bytes = defs["expert.split.m2048.down.partial"]["bytes"]
                    for moe_buf in (
                        "expert.split.m2048.k5120.n2304.e48.partial",
                        "batch.prefill.m2048.expert.up.output",
                        "batch.prefill.m2048.expert.output",
                    ):
                        if moe_buf in defs and defs[moe_buf]["bytes"] <= dp_bytes:
                            alias(moe_buf, "expert.split.m2048.down.partial", 0)
            else:
                alias(eg_names[0], "expert.split.m2048.k5120.n2304.e48.partial", 0)
                alias(eg_names[1], "batch.prefill.m2048.expert.up.output", 0)
                alias(eg_names[2], "batch.prefill.m2048.expert.output", 0)
        else:
            alias(
                "batch.prefill.m2048.engram.gathered",
                "expert.split.m2048.k5120.n2304.e48.partial",
                0,
            )
            alias("batch.prefill.m2048.engram.projected", "batch.prefill.m2048.expert.up.output", 0)
            alias("batch.prefill.m2048.engram.key", "batch.prefill.m2048.expert.output", 0)

        # Topologically order rank["buffers"] so every view parent precedes its children.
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

    # 7. Compile resized kernels BEFORE SP8 fusions (so describe() sees resized specs).
    from orinfer_build.models.deepseek_v41.build import compile_plan_tasks

    compile_list = [task for (_, task, _, _) in resized_tasks.values() if task is not None]
    # Deduplicate identical compiler tasks.
    dedup_tasks, ph_alias = {}, {}
    for task in compile_list:
        ph = task["placeholder"]
        ident = json.dumps(
            {k: v for k, v in task.items() if k not in ("placeholder", "key")}, sort_keys=True
        )
        if ident in dedup_tasks:
            ph_alias[ph] = dedup_tasks[ident]["placeholder"]
        else:
            dedup_tasks[ident] = task
            ph_alias[ph] = ph
    print(
        f"Compiling {len(dedup_tasks)} resized M={rows} kernels on {workers} workers...", flush=True
    )
    compiled = compile_plan_tasks(list(dedup_tasks.values()), base, workers, progress="resized")

    def resolve_ph(name: str) -> str:
        return compiled.get(ph_alias.get(name, name), name)

    for rank in model["ranks"]:
        for packet in rank["packets"]:
            for step in packet["body"] + packet["head"]:
                if step.get("op") == "kernel":
                    step["manifest"] = resolve_ph(step["manifest"])
                    if step.get("uncompacted_manifest"):
                        step["uncompacted_manifest"] = resolve_ph(step["uncompacted_manifest"])
    model["row_selections"] = {
        resolve_ph(slot): [dict(v, kernels=[resolve_ph(k) for k in v["kernels"]]) for v in variants]
        for slot, variants in model["row_selections"].items()
    }

    # 8. Apply SP8 fusions (partial_rope_partition, interleave_partial_rope, router_pair + shared overlap).
    spec_cache = {}

    def describe_new(step):
        if step.get("op") != "kernel":
            return None
        mp = step["manifest"]
        if mp not in spec_cache:
            spec_cache[mp] = json.loads((base / mp).read_text())
        return spec_cache[mp]

    extra_tasks, fusion_stats = _apply_sp8_fusions(
        model,
        describe_new,
        new_rows=rows,
        ranks=ranks,
        fuse_rope=fuse_rope,
        fuse_router=fuse_router,
        overlap_shared=overlap_shared,
        hoist_weights_proj=hoist_weights_proj,
    )
    if extra_tasks:
        print(f"Compiling {len(extra_tasks)} fused SP8 kernels...", flush=True)
        extra_compiled = compile_plan_tasks(
            list(extra_tasks.values()), base, workers, progress="fused"
        )
        for rank in model["ranks"]:
            for packet in rank["packets"]:
                for step in packet["body"] + packet["head"]:
                    if step.get("op") == "kernel" and step["manifest"] in extra_compiled:
                        step["manifest"] = extra_compiled[step["manifest"]]

    # 9. Re-attach device_inputs for new prefill capacity (e.g. 4096:0:0, 4096:0:1, 4096:640, hashes).
    from orinfer_build.models.deepseek_v41 import device_inputs

    print(f"Attaching device_inputs for capacity={rows}...", flush=True)
    device_inputs.attach(model, base)

    # 10. Verify standalone HBM footprint and finalize/validate.
    r0 = model["ranks"][0]
    standalone_mut = sum(
        b["bytes"]
        for b in r0["buffers"]
        if not any(k in b for k in ("weight", "prepared_weight", "prepared_tensor", "data", "view"))
    )
    print(
        f"Rank 0 standalone mutable buffers at M={rows}: {standalone_mut / 1048576:.1f} MiB",
        flush=True,
    )
    report = dict(
        old_rows=old_rows,
        new_rows=rows,
        old_swa_storage_rows=old_swa,
        new_swa_storage_rows=new_swa,
        resized_kernels=len(dedup_tasks),
        fused_kernels=len(extra_tasks),
        standalone_mutable_mib=round(standalone_mut / 1048576, 1),
        **fusion_stats,
    )
    return finalize_plan(
        model,
        base,
        output,
        owner_tables=True,
        model_dir=model_dir,
        report_name="expand-prefill.json",
        report=report,
    )


def main():
    parser = plan_parser(__doc__, default_workers=16)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--no-fuse-rope", action="store_true")
    parser.add_argument("--no-fuse-router", action="store_true")
    parser.add_argument("--no-overlap-shared", action="store_true")
    parser.add_argument("--no-hoist-weights-proj", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.plan,
                args.output,
                rows=args.rows,
                workers=args.compile_workers,
                model_dir=args.model_dir,
                fuse_rope=not args.no_fuse_rope,
                fuse_router=not args.no_fuse_router,
                overlap_shared=not args.no_overlap_shared,
                hoist_weights_proj=not args.no_hoist_weights_proj,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
