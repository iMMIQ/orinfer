"""Apply bit-exact DeepSeek A2 kernel fusions and mHC fast-sync schedules.

Operates on an existing TP8 owner-row A2 execution package (preserving weights,
vision, sampling, DSpark draft packets, and runtime contracts) and applies:
1. engram.cast_fp32 + engram.gate -> engram.gate_bf16 (eliminates engram.original)
2. Packet 0 mhc_prenorm_reduce + mhc_split_sinkhorn -> mhc_normalized_sinkhorn (fast_sync)
3. Indexer Key 4-op chain -> model_ops.norm_rope_quant_f16
4. Indexer Query RoPE+Quant(+Partition) -> model_ops.partial_rope_quant_partition
5. Dual-output norm(5120)+quantize(5120) -> model_ops.norm_quant_dual
6. mHC fast_sync upgrades (mhc_normalized_sinkhorn on Pkt1/2/3, mhc_post_pre on Pkt1)
"""

import json
import math
from pathlib import Path

from orinfer_build.models.deepseek_v41.assembly import check_intermediate_liveness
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


def rewrite_model(
    model: dict,
    describe,
    *,
    pkt2_sinkhorn_tile: int = 2,
    fuse_engram: bool = True,
    fuse_pkt0_mhc: bool = True,
    fuse_indexer_key: bool = True,
    fuse_indexer_query: bool = True,
    fuse_norm_quant_dual: bool = True,
    upgrade_mhc_fast_sync: bool = True,
) -> tuple[dict[str, dict], dict[str, int]]:
    """Rewrite target packets in-place; return (tasks_by_ident, stats)."""
    contract = model["batch"]
    tasks: dict[str, dict] = {}
    placeholder_specs: dict[str, dict] = {}
    stats = dict(
        engram_fused=0,
        pkt0_mhc_fused=0,
        indexer_key_fused=0,
        indexer_query_part_fused=0,
        indexer_query_local_fused=0,
        norm_quant_dual_fused=0,
        mhc_sinkhorn_upgraded=0,
        mhc_post_pre_upgraded=0,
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
            key = f"@deepseek_opt_{len(tasks)}"
            task["placeholder"] = key
            tasks[ident] = task
            placeholder_specs[key] = dict(
                op=task["operator"],
                parameters=task["arguments"],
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

    def with_rex(step: dict, template: dict) -> dict:
        if "row_expression" in template:
            step["row_expression"] = template["row_expression"]
        return step

    for rank in model["ranks"]:
        r_idx = rank["rank"]
        defs = {b["name"]: b for b in rank["buffers"]}
        for packet in rank["packets"]:
            if packet.get("role", "target") != "target":
                continue
            is_decode = bool(packet.get("batch_decode"))
            min_rows = packet.get("min_rows") or 1
            max_rows = packet.get("max_rows")

            old = packet["body"]
            n = len(old)
            skip: set[int] = set()
            new_body: list[dict] = []
            i = 0

            while i < n:
                if i in skip:
                    i += 1
                    continue

                st = old[i]
                op = op_of(st)

                # 1. Engram: engram.cast_fp32 + engram.gate -> engram.gate_bf16
                if (
                    fuse_engram
                    and op == "engram.cast_fp32"
                    and i + 1 < n
                    and (i + 1) not in skip
                    and op_of(old[i + 1]) == "engram.gate"
                    and st.get("row_expression") == old[i + 1].get("row_expression")
                ):
                    st1 = old[i + 1]
                    b0, b1 = st["buffers"], st1["buffers"]
                    if b0[0] == b1[0] and b0[1] == b1[1]:
                        sp1 = describe_any(st1)
                        cap = sp1["parameters"]["_row_capacity"]
                        width = sp1["parameters"]["width"]
                        tail = [old[k] for k in range(i + 2, n) if k not in skip]
                        check_intermediate_liveness(
                            tail + packet["head"], [b0[1]], describe_any, contract, defs
                        )
                        ph = register(
                            "engram",
                            "gate_bf16",
                            dict(rows=cap, width=width),
                            [
                                _operand("hidden", "bf16", [cap, 4, width]),
                                _operand("key", "bf16", [cap, 4, width]),
                                _operand("value", "bf16", [cap, width]),
                                _operand("channel_weight", "f32", [4, width]),
                                _operand("token_mask", "i8", [cap]),
                                _operand("out", "bf16", [cap, 4, width], "write"),
                            ],
                            cap,
                            grid_limit=20,
                        )
                        new_body.append(
                            with_rex(
                                dict(
                                    op="kernel",
                                    manifest=ph,
                                    buffers=[b1[0], b1[2], b1[3], b1[4], b1[5], b1[6]],
                                ),
                                st1,
                            )
                        )
                        if r_idx == 0:
                            stats["engram_fused"] += 1
                        i += 2
                        continue

                # 2. Packet 0 Decode mHC: mhc_prenorm_reduce + mhc_split_sinkhorn -> mhc_normalized_sinkhorn
                if (
                    fuse_pkt0_mhc
                    and is_decode
                    and op == "vector.mhc_prenorm_reduce"
                    and i + 1 < n
                    and (i + 1) not in skip
                    and op_of(old[i + 1]) == "vector.mhc_split_sinkhorn"
                    and st.get("row_expression") == old[i + 1].get("row_expression")
                ):
                    st1 = old[i + 1]
                    b0, b1 = st["buffers"], st1["buffers"]
                    if b0[1] == b1[0]:
                        sp0 = describe_any(st)
                        sp1 = describe_any(st1)
                        cap = sp0["parameters"]["_row_capacity"]
                        width = sp0["parameters"]["width"]
                        splits = sp0["parameters"].get("splits", 8)
                        iterations = sp1["parameters"].get("iterations", 20)
                        eps = sp1["parameters"].get("eps", 1e-6)
                        tail = [old[k] for k in range(i + 2, n) if k not in skip]
                        check_intermediate_liveness(
                            tail + packet["head"], [b0[1]], describe_any, contract, defs
                        )
                        ph = register(
                            "vector",
                            "mhc_normalized_sinkhorn",
                            dict(
                                rows=cap,
                                width=width,
                                iterations=iterations,
                                eps=eps,
                                tile_rows=2,
                                splits=splits,
                                fast_sync=True,
                            ),
                            [
                                _operand("mixes", "f32", [cap * splits, 32]),
                                _operand("scale", "f32", [8]),
                                _operand("base", "f32", [32]),
                                _operand("pre", "f32", [cap, 8], "write"),
                                _operand("post", "f32", [cap, 8], "write"),
                                _operand("combination", "f32", [cap, 16], "write"),
                            ],
                            cap,
                            grid_limit=20,
                        )
                        new_body.append(
                            with_rex(
                                dict(
                                    op="kernel",
                                    manifest=ph,
                                    buffers=[b0[0], b1[1], b1[2], b1[3], b1[4], b1[5]],
                                ),
                                st,
                            )
                        )
                        if r_idx == 0:
                            stats["pkt0_mhc_fused"] += 1
                        i += 2
                        continue

                # 3. Indexer Key 4-op chain -> model_ops.norm_rope_quant_f16
                if (
                    fuse_indexer_key
                    and op == "model_ops.norm"
                    and i + 3 < n
                    and all((i + d) not in skip for d in (1, 2, 3))
                    and op_of(old[i + 1]) == "model_ops.partial_rope"
                    and op_of(old[i + 2]) == "vector.quantize"
                    and op_of(old[i + 3]) == "model_ops.convert"
                ):
                    st1, st2, st3 = old[i + 1], old[i + 2], old[i + 3]
                    sp0, sp1, sp2, sp3 = (
                        describe_any(st),
                        describe_any(st1),
                        describe_any(st2),
                        describe_any(st3),
                    )
                    pr0, pr1, pr2, pr3 = (
                        sp0["parameters"],
                        sp1["parameters"],
                        sp2["parameters"],
                        sp3["parameters"],
                    )
                    b0, b1, b2, b3 = st["buffers"], st1["buffers"], st2["buffers"], st3["buffers"]
                    rex = st.get("row_expression")
                    if (
                        pr0.get("width") == 128
                        and pr1.get("heads") == 1
                        and pr1.get("dimension") == 128
                        and not pr1.get("inverse", False)
                        and pr2.get("width") == 128
                        and not pr2.get("fp16_query_scale", False)
                        and pr3.get("width") == 1
                        and pr3.get("source_dtype") == "float32"
                        and pr3.get("destination_dtype") == "float16"
                        and st1.get("row_expression") == rex
                        and st2.get("row_expression") == rex
                        and st3.get("row_expression") == rex
                        and b0[2] == b1[0]
                        and b1[3] == b2[0]
                        and b2[2] == b3[0]
                    ):
                        cap = pr0["_row_capacity"]
                        tail = [old[k] for k in range(i + 4, n) if k not in skip]
                        check_intermediate_liveness(
                            tail + packet["head"],
                            [b0[2], b0[3], b1[3], b2[2]],
                            describe_any,
                            contract,
                            defs,
                        )
                        ph = register(
                            "model_ops",
                            "norm_rope_quant_f16",
                            dict(rows=cap, dimension=128),
                            [
                                _operand("x", "bf16", [cap, 128]),
                                _operand("weight", "f32", [128]),
                                _operand("cosine", "f32", [cap, 32]),
                                _operand("sine", "f32", [cap, 32]),
                                _operand("out", "i8", [cap, 128], "write"),
                                _operand("scales", "f16", [cap, 1], "write"),
                            ],
                            cap,
                            grid_limit=20,
                        )
                        new_body.append(
                            with_rex(
                                dict(
                                    op="kernel",
                                    manifest=ph,
                                    buffers=[b0[0], b0[1], b1[1], b1[2], b2[1], b3[1]],
                                ),
                                st,
                            )
                        )
                        if r_idx == 0:
                            stats["indexer_key_fused"] += 1
                        i += 4
                        continue

                # 4. Indexer Query RoPE+Quant(+Partition) -> model_ops.partial_rope_quant_partition
                if (
                    fuse_indexer_query
                    and op == "model_ops.partial_rope"
                    and i + 1 < n
                    and (i + 1) not in skip
                    and op_of(old[i + 1]) == "vector.quantize"
                ):
                    st1 = old[i + 1]
                    sp0, sp1 = describe_any(st), describe_any(st1)
                    pr0, pr1 = sp0["parameters"], sp1["parameters"]
                    b0, b1 = st["buffers"], st1["buffers"]
                    rex = st.get("row_expression")
                    if (
                        pr0.get("heads") == 32
                        and pr0.get("dimension") == 128
                        and not pr0.get("inverse", False)
                        and pr0.get("batch_heads", False)
                        and pr1.get("width") == 128
                        and pr1.get("fp16_query_scale", False)
                        and st1.get("row_expression") == rex
                        and b0[3] == b1[0]
                    ):
                        cap = pr0["_row_capacity"]
                        roped, iq8, iqs = b0[3], b1[1], b1[2]
                        # Check for downstream partition_rows(stride=8) of iq8 & iqs (Packets 1 & 2).
                        part_q_idx, part_s_idx = None, None
                        for j in range(i + 2, min(n, i + 8)):
                            if j in skip:
                                continue
                            if op_of(old[j]) == "memory.partition_rows":
                                spj = describe_any(old[j])
                                prj = spj["parameters"]
                                bj = old[j]["buffers"]
                                if (
                                    prj.get("dynamic_count", False)
                                    and not prj.get("all_partitions", False)
                                    and prj.get("stride") == 8
                                    and old[j].get("row_expression") == rex
                                ):
                                    if (
                                        part_q_idx is None
                                        and bj[0] == iq8
                                        and prj.get("dtype") == "int8"
                                        and prj.get("width") == 4096
                                    ):
                                        part_q_idx = j
                                    elif (
                                        part_s_idx is None
                                        and bj[0] == iqs
                                        and prj.get("dtype") == "float16"
                                        and prj.get("width") == 32
                                    ):
                                        part_s_idx = j
                        if part_q_idx is not None and part_s_idx is not None:
                            pq, ps = old[part_q_idx], old[part_s_idx]
                            first_q = describe_any(pq)["parameters"]["first"]
                            first_s = describe_any(ps)["parameters"]["first"]
                            out_q, out_s = pq["buffers"][1], ps["buffers"][1]
                            max_p = max(part_q_idx, part_s_idx)
                            intervening = set()
                            for k in range(i + 2, max_p):
                                if k not in (part_q_idx, part_s_idx) and k not in skip:
                                    intervening |= _step_buffers(old[k])
                            if first_q == first_s and not (
                                intervening & {roped, iq8, iqs, out_q, out_s}
                            ):
                                tail = [
                                    old[k]
                                    for k in range(i + 2, n)
                                    if k not in skip and k not in (part_q_idx, part_s_idx)
                                ]
                                check_intermediate_liveness(
                                    tail + packet["head"],
                                    [roped, iq8, iqs],
                                    describe_any,
                                    contract,
                                    defs,
                                )
                                out_rows = math.ceil(cap / 8)
                                ph = register(
                                    "model_ops",
                                    "partial_rope_quant_partition",
                                    dict(
                                        rows=cap,
                                        heads=32,
                                        dimension=128,
                                        first=first_q,
                                        stride=8,
                                        head_tile=8,
                                    ),
                                    [
                                        _operand("x", "bf16", [cap * 32, 128]),
                                        _operand("cosine", "f32", [cap, 32]),
                                        _operand("sine", "f32", [cap, 32]),
                                        _operand("out", "i8", [out_rows * 32, 128], "write"),
                                        _operand("scales", "f16", [out_rows * 32], "write"),
                                    ],
                                    cap,
                                    grid_limit=20,
                                )
                                new_body.append(
                                    with_rex(
                                        dict(
                                            op="kernel",
                                            manifest=ph,
                                            buffers=[b0[0], b0[1], b0[2], out_q, out_s],
                                        ),
                                        st,
                                    )
                                )
                                skip.add(part_q_idx)
                                skip.add(part_s_idx)
                                if r_idx == 0:
                                    stats["indexer_query_part_fused"] += 1
                                i += 2
                                continue
                        elif not is_decode and cap <= 512:
                            # Packet 3 local stride=1 fusion (head_tile=16)
                            tail = [old[k] for k in range(i + 2, n) if k not in skip]
                            check_intermediate_liveness(
                                tail + packet["head"],
                                [roped],
                                describe_any,
                                contract,
                                defs,
                            )
                            ph = register(
                                "model_ops",
                                "partial_rope_quant_partition",
                                dict(
                                    rows=cap,
                                    heads=32,
                                    dimension=128,
                                    first=0,
                                    stride=1,
                                    head_tile=16,
                                ),
                                [
                                    _operand("x", "bf16", [cap * 32, 128]),
                                    _operand("cosine", "f32", [cap, 32]),
                                    _operand("sine", "f32", [cap, 32]),
                                    _operand("out", "i8", [cap * 32, 128], "write"),
                                    _operand("scales", "f16", [cap * 32], "write"),
                                ],
                                cap,
                                grid_limit=20,
                            )
                            new_body.append(
                                with_rex(
                                    dict(
                                        op="kernel",
                                        manifest=ph,
                                        buffers=[b0[0], b0[1], b0[2], iq8, iqs],
                                    ),
                                    st,
                                )
                            )
                            if r_idx == 0:
                                stats["indexer_query_local_fused"] += 1
                            i += 2
                            continue

                # 5. Dual-output norm(5120) + quantize(5120) -> model_ops.norm_quant_dual
                if (
                    fuse_norm_quant_dual
                    and op == "model_ops.norm"
                    and i + 1 < n
                    and (i + 1) not in skip
                    and op_of(old[i + 1]) == "vector.quantize"
                    and st.get("row_expression") == old[i + 1].get("row_expression")
                ):
                    st1 = old[i + 1]
                    sp0, sp1 = describe_any(st), describe_any(st1)
                    pr0, pr1 = sp0["parameters"], sp1["parameters"]
                    b0, b1 = st["buffers"], st1["buffers"]
                    if (
                        pr0.get("width") == 5120
                        and pr1.get("width") == 5120
                        and not pr1.get("fp16_query_scale", False)
                        and b0[2] == b1[0]
                    ):
                        cap = pr0["_row_capacity"]
                        tail = [old[k] for k in range(i + 2, n) if k not in skip]
                        check_intermediate_liveness(
                            tail + packet["head"], [b0[3]], describe_any, contract, defs
                        )
                        ph = register(
                            "model_ops",
                            "norm_quant_dual",
                            dict(rows=cap, width=5120),
                            [
                                _operand("x", "bf16", [cap, 5120]),
                                _operand("weight", "f32", [5120]),
                                _operand("normed", "bf16", [cap, 5120], "write"),
                                _operand("out", "i8", [cap, 5120], "write"),
                                _operand("scales", "f32", [cap], "write"),
                            ],
                            cap,
                            grid_limit=20,
                        )
                        new_body.append(
                            with_rex(
                                dict(
                                    op="kernel",
                                    manifest=ph,
                                    buffers=[b0[0], b0[1], b0[2], b1[1], b1[2]],
                                ),
                                st,
                            )
                        )
                        if r_idx == 0:
                            stats["norm_quant_dual_fused"] += 1
                        i += 2
                        continue

                # 6A. mhc_normalized_sinkhorn fast_sync upgrade (Packets 1, 2, 3)
                if (
                    upgrade_mhc_fast_sync
                    and not is_decode
                    and op == "vector.mhc_normalized_sinkhorn"
                ):
                    sp = describe_any(st)
                    pr = sp["parameters"]
                    splits = pr.get("splits", 8)
                    cap = pr["_row_capacity"]
                    width = pr.get("width", 5120)
                    iterations = pr.get("iterations", 20)
                    eps = pr.get("eps", 1e-6)
                    target_tr = None
                    if splits == 20 and max_rows is not None and max_rows <= 12:
                        target_tr = 2
                    elif splits == 20 and max_rows is not None and max_rows <= 127:
                        target_tr = pkt2_sinkhorn_tile
                    elif splits == 10 and min_rows >= 128:
                        target_tr = 8
                    if target_tr is not None and not pr.get("fast_sync", False):
                        ph = register(
                            "vector",
                            "mhc_normalized_sinkhorn",
                            dict(
                                rows=cap,
                                width=width,
                                iterations=iterations,
                                eps=eps,
                                tile_rows=target_tr,
                                splits=splits,
                                fast_sync=True,
                            ),
                            [
                                _operand("mixes", "f32", [cap * splits, 32]),
                                _operand("scale", "f32", [8]),
                                _operand("base", "f32", [32]),
                                _operand("pre", "f32", [cap, 8], "write"),
                                _operand("post", "f32", [cap, 8], "write"),
                                _operand("combination", "f32", [cap, 16], "write"),
                            ],
                            cap,
                            grid_limit=20,
                        )
                        new_body.append(
                            with_rex(
                                dict(op="kernel", manifest=ph, buffers=list(st["buffers"])),
                                st,
                            )
                        )
                        if r_idx == 0:
                            stats["mhc_sinkhorn_upgraded"] += 1
                        i += 1
                        continue

                # 6B. mhc_post_pre fast_sync upgrade ONLY on Packet 1 (rows <= 12, tile=2560)
                if (
                    upgrade_mhc_fast_sync
                    and not is_decode
                    and max_rows is not None
                    and max_rows <= 12
                    and op == "vector.mhc_post_pre"
                ):
                    sp = describe_any(st)
                    pr = sp["parameters"]
                    cap = pr["_row_capacity"]
                    width = pr.get("width", 5120)
                    if width == 5120 and not pr.get("fast_sync", False):
                        ph = register(
                            "vector",
                            "mhc_post_pre",
                            dict(
                                rows=cap,
                                width=width,
                                tile=2560,
                                reuse_residual=False,
                                fast_sync=True,
                            ),
                            [
                                _operand("layer", "bf16", [cap, width]),
                                _operand("residual", "bf16", [cap, 4, width]),
                                _operand("post", "f32", [cap, 8]),
                                _operand("combination", "f32", [cap, 16]),
                                _operand("out", "bf16", [cap, 4, width], "write"),
                                _operand("mix", "f32", [cap, 8]),
                                _operand("collapsed", "bf16", [cap, width], "write"),
                            ],
                            cap,
                            grid_limit=20,
                        )
                        new_body.append(
                            with_rex(
                                dict(op="kernel", manifest=ph, buffers=list(st["buffers"])),
                                st,
                            )
                        )
                        if r_idx == 0:
                            stats["mhc_post_pre_upgraded"] += 1
                        i += 1
                        continue

                new_body.append(st)
                i += 1

            packet["body"] = new_body

    return tasks, stats


def build(
    plan: Path,
    output: Path,
    *,
    workers: int = 8,
    model_dir: Path | None = None,
    pkt2_sinkhorn_tile: int = 2,
    fuse_engram: bool = True,
    fuse_pkt0_mhc: bool = True,
    fuse_indexer_key: bool = True,
    fuse_indexer_query: bool = True,
    fuse_norm_quant_dual: bool = True,
    upgrade_mhc_fast_sync: bool = True,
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
        pkt2_sinkhorn_tile=pkt2_sinkhorn_tile,
        fuse_engram=fuse_engram,
        fuse_pkt0_mhc=fuse_pkt0_mhc,
        fuse_indexer_key=fuse_indexer_key,
        fuse_indexer_query=fuse_indexer_query,
        fuse_norm_quant_dual=fuse_norm_quant_dual,
        upgrade_mhc_fast_sync=upgrade_mhc_fast_sync,
    )
    if tasks:
        print(f"Compiling {len(tasks)} DeepSeek-opt kernels with {workers} workers...", flush=True)
        compiled = compile_plan_tasks(list(tasks.values()), base, workers, progress="deepseek_opt")
        for rank in model["ranks"]:
            for packet in rank["packets"]:
                for step in packet["body"] + packet["head"]:
                    if step.get("op") == "kernel" and step["manifest"] in compiled:
                        step["manifest"] = compiled[step["manifest"]]

    report = dict(compiled_kernels=len(tasks), pkt2_sinkhorn_tile=pkt2_sinkhorn_tile, **stats)
    return finalize_plan(
        model,
        base,
        output,
        owner_tables=True,
        model_dir=model_dir,
        report_name="deepseek-opt.json",
        report=report,
    )


def main():
    parser = plan_parser(__doc__, default_workers=8)
    parser.add_argument("--pkt2-sinkhorn-tile", type=int, default=2, choices=[2, 4])
    parser.add_argument("--no-fuse-engram", action="store_true")
    parser.add_argument("--no-fuse-pkt0-mhc", action="store_true")
    parser.add_argument("--no-fuse-indexer-key", action="store_true")
    parser.add_argument("--no-fuse-indexer-query", action="store_true")
    parser.add_argument("--no-fuse-norm-quant-dual", action="store_true")
    parser.add_argument("--no-upgrade-mhc-fast-sync", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.plan,
                args.output,
                workers=args.compile_workers,
                model_dir=args.model_dir,
                pkt2_sinkhorn_tile=args.pkt2_sinkhorn_tile,
                fuse_engram=not args.no_fuse_engram,
                fuse_pkt0_mhc=not args.no_fuse_pkt0_mhc,
                fuse_indexer_key=not args.no_fuse_indexer_key,
                fuse_indexer_query=not args.no_fuse_indexer_query,
                fuse_norm_quant_dual=not args.no_fuse_norm_quant_dual,
                upgrade_mhc_fast_sync=not args.no_upgrade_mhc_fast_sync,
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
