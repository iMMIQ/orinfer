"""Publish Flash Next native prefill & mixed QSA selections and FP16 KV staging."""

import hashlib
from itertools import pairwise
from functools import partial


def dense_selection(local, merge, compiler, rows, context):
    from kernels.cuda.model.qsa_selection import select_streaming, merge as merge_selection

    producer = compiler.pointers(local)
    consumer = compiler.pointers(merge)
    if (
        producer.keys() != {"Scores", "Position", "Selected"}
        or consumer.keys() != {"Candidates", "Position", "Selected"}
        or producer["Selected"] != consumer["Candidates"]
        or producer["Position"] != consumer["Position"]
        or local["grid"] != [rows, 2, 1]
        or merge["grid"] != [rows, 1, 1]
        or any(kernel["block"] != [128, 1, 1] for kernel in (local, merge))
    ):
        raise ValueError(f"Unexpected native QSA selection pair: {local['name']}")
    direct_blocks = 2048
    return (
        (
            local,
            producer,
            partial(
                select_streaming.__wrapped__,
                rows,
                context,
                True,
                query_major=True,
                dense_scores=True,
                direct_blocks=direct_blocks,
            ),
            "partial-streaming",
        ),
        (
            merge,
            consumer | {"Scores": producer["Scores"]},
            partial(
                merge_selection.__wrapped__,
                rows,
                2,
                True,
                threads=256,
                warp_sort=True,
                score_capacity=context,
                direct_blocks=direct_blocks,
            ),
            "merge",
        ),
    )


def publish(data, package, manifest, compiler):
    from kernels.cuda.model.qsa import sparse_merge
    from kernels.cuda.model.qsa_attention import (
        dense_causal_qsa_attention,
        expand_prefill_kv,
        sparse_attention_blockq_fused_gate,
    )
    from orinfer_build.tuning.auxiliary_tuning import (
        _QSA_ATTENTION,
        _QSA_PREFILL_PASSES,
        _QSA_STATE,
        _packed_qsa,
    )

    context = manifest["max_context"]
    limit = min(context, 12288)
    dense_limit = min(limit, 2048)
    first = 64
    expanded = {}
    for role in ("K", "V"):
        name = f"FlashPrefillQsaExpanded{role}"
        desc = dict(
            name=name,
            dtype="f16",
            shape=[limit, 2, 256],
            alignment=256,
            layout="native_contiguous",
            access="read_write",
        )
        scopes = data["buffer_scopes"]
        if name in compiler.buffers:
            existing = compiler.buffers[name]
            if (
                scopes.get(name) != "workspace"
                or existing.get("data") is not None
                or existing.get("dtype") != "f16"
                or existing.get("shape", [0, 0, 0])[1:] != [2, 256]
            ):
                raise ValueError(f"Invalid QSA expansion workspace: {name}")
            if existing["shape"][0] != limit:
                existing["shape"] = [limit, 2, 256]
                for b in data["metadata"]["buffers"]:
                    if b["name"] == name:
                        b["shape"] = [limit, 2, 256]
                for b in package["buffer_contracts"]:
                    if b["name"] == name:
                        b["shape"] = [limit, 2, 256]
        else:
            data["metadata"]["buffers"].append(dict(desc, data=None))
            scopes[name] = "workspace"
            package["buffer_contracts"].append(desc)
            compiler.buffers[name] = desc
        expanded[f"Expanded{role}"] = dict(kind="buffer", name=name)

    kernels = {k["name"]: k for k in package["kernels"]}
    dynamic = {k["name"]: k for k in package["dynamic_batch_kernels"]}
    added, launches, retired = {}, {}, set()
    for plan in manifest["prefill_plans"]:
        rows = plan["chunk_tokens"]
        operations = manifest["programs"][plan["prefill_program"]]
        for op, following in pairwise(operations):
            if op["kind"] != "kernel":
                continue
            name = op["name"]
            old = kernels[name]
            if old["symbol"] == "qsa_select_partial_kernel":
                merge = kernels.get(following.get("name"))
                if merge is None or merge["symbol"] != "qsa_select_merge_kernel":
                    raise ValueError(f"Missing native QSA candidate merge: {name}")
                for kernel, bindings, build, role in dense_selection(
                    old, merge, compiler, rows, context
                ):
                    choice = f"{kernel['name']}/choice/1-{rows}/1/k0"
                    if dynamic[kernel["name"]]["capacity"] != rows:
                        raise ValueError(f"Unexpected native QSA row capacity: {kernel['name']}")
                    added[choice], launches[choice] = compiler.emit(
                        kernel,
                        choice,
                        bindings,
                        rows,
                        build=build,
                        key=f"flash-qsa-bounded-select-{role}-{context}-{rows}",
                    )
                continue
            if old["grid"] != [rows, 2, 8]:
                continue
            operands = compiler.pointers(old)
            if operands.keys() != _QSA_ATTENTION:
                continue
            if dynamic[name]["capacity"] != rows or old["block"] != [128, 1, 1]:
                raise ValueError(f"Unexpected native QSA attention geometry: {name}")
            merge = kernels.get(following.get("name"))
            if merge is None or merge["grid"] != [rows, 24, 1]:
                raise ValueError(f"Missing native QSA partition merge: {name}")
            merge_args = compiler.pointers(merge)
            position = operands["Position"]
            if (
                merge_args.keys() - {"Position"} != {"Max", "Den", "Out", "Gate", "Output"}
                or any(operands[role] != merge_args[role] for role in ("Max", "Den", "Out"))
                or merge_args.get("Position", position) != position
                or dynamic[merge["name"]]["capacity"] != rows
            ):
                raise ValueError(f"Unexpected native QSA merge contract: {merge['name']}")
            for existing in list(kernels):
                if existing.startswith((f"{old['name']}/choice/", f"{merge['name']}/choice/")):
                    retired.add(existing)
            stage = {role: operands[role] for role in _QSA_STATE} | expanded
            gate_out = {role: merge_args[role] for role in ("Gate", "Output")}
            dense_bindings = (
                {role: operands[role] for role in ("Query", "Position")} | expanded | gate_out
            )
            sparse_fused_bindings = (
                {role: operands[role] for role in ("Query", "Selected", "Position")}
                | expanded
                | gate_out
            )
            # For Position + m <= limit (8192), expand KV once and run fused-gate
            # dense causal (<2048) + high-occupancy bk16/t64 single-split sparse (>=2048),
            # writing directly to Output and eliding split-Out DRAM roundtrips & merge.
            # For Position + m > limit (>8192), k3 (_packed_qsa) + merge handle full context.
            for kernel, i, role, bindings, build in (
                (old, 0, "expand", stage, partial(expand_prefill_kv, rows, context, limit)),
                (
                    old,
                    1,
                    "dense-causal-bq5-bk32-qk16-fused",
                    dense_bindings,
                    partial(
                        dense_causal_qsa_attention,
                        rows,
                        context,
                        expanded_capacity=limit,
                        dense_limit=dense_limit,
                        block_q=5,
                        block_k=32,
                        threads=128,
                        dynamic_rows=True,
                        fuse_gate=True,
                        qk_f16=True,
                    ),
                ),
                (
                    old,
                    2,
                    "sparse-blockq5-bk64-qk16-fused",
                    sparse_fused_bindings,
                    partial(
                        sparse_attention_blockq_fused_gate,
                        rows,
                        context,
                        expanded_capacity=limit,
                        block_q=5,
                        block_k=64,
                        threads=128,
                        min_position=dense_limit,
                        dynamic_rows=True,
                        qk_f16=True,
                    ),
                ),
                (
                    old,
                    3,
                    "attention-packed-overflow",
                    operands | expanded,
                    partial(
                        _packed_qsa,
                        rows,
                        context,
                        limit,
                        skip_empty=True,
                        min_position=0,
                        min_extent=limit + 1,
                    ),
                ),
                (
                    merge,
                    0,
                    "merge-overflow",
                    merge_args | {"Position": position},
                    partial(
                        sparse_merge.__wrapped__,
                        rows,
                        dynamic_rows=True,
                        split_size=256,
                        dense_limit=0,
                        skip_below_limit=limit,
                    ),
                ),
            ):
                choice = f"{kernel['name']}/choice/{first}-{rows}/1/k{i}"
                key = f"flash-qsa-v5-blockq5-{role}-{context}-{limit}-{dense_limit}-{rows}"
                added[choice], launches[choice] = compiler.emit(
                    kernel,
                    choice,
                    bindings,
                    rows,
                    build=build,
                    key=key,
                    pass_configs=_QSA_PREFILL_PASSES,
                )
    if not added:
        raise ValueError("Missing native QSA prefill expansion bindings")

    # Also upgrade causal_rows/verify/layer*/private/k18 (capacity=8) to packed
    # single-buffer vector-dequant sparse_attention (matching causal_rows/target/),
    # along with its packet_table indirect wrapper.
    from kernels.cuda.model.independent_rows import indirect_parameters
    from kernels.cuda.model.qsa import index_scores
    from kernels.cuda.model.qsa_selection import merge as merge_selection, select_streaming
    from kernels.shared.rows import explicit_rows

    table = data["metadata"].get("packet_table") or (data["metadata"].get("mtp") or {}).get(
        "packet_table"
    )
    if table is None:
        table = manifest.get("packet_table") or (manifest.get("mtp") or {}).get("packet_table")
    columns = {name: i for i, name in enumerate(table["columns"])} if table else {}

    def register_indirect(vname, item, vlaunch, bindings, factory, ind_key, *, pass_configs=None):
        if table is None:
            return
        private = {role: arg["name"] for role, arg in bindings.items() if arg["name"] in columns}
        if not private:
            return
        offsets = {role: bindings[role].get("offset", 0) for role in private}
        alias = "qwen_rows/packet_kernel/" + hashlib.sha256(vname.encode()).hexdigest()

        def build_indirect(factory=factory, private=private, offsets=offsets):
            fn = explicit_rows(factory())
            wrapped_fn, _ = indirect_parameters(fn, columns, private, offsets)
            return wrapped_fn

        ind_bindings = {role: arg for role, arg in bindings.items() if role not in private}
        ind_bindings["Pointers"] = dict(kind="buffer", name=table["buffer"])
        ind_item, _ = compiler.emit(
            item,
            alias,
            ind_bindings,
            vlaunch["capacity"],
            build=build_indirect,
            key=ind_key
            + f"-ind-{len(columns)}-"
            + "-".join(f"{k}_{v}" for k, v in sorted(offsets.items())),
            symbolic=False,
            constants={"column_" + role: columns[buf] for role, buf in private.items()},
            pass_configs=pass_configs,
        )
        orig_host = compiler.host(item)
        ind_host = compiler.host(ind_item)
        ind_scalar_pos = {
            arg["value"]: idx
            for idx, arg in enumerate(ind_host["ordered_arguments"])
            if arg["ctype"] in ("ctypes.c_int32", "c_int32")
        }
        scalar_map = []
        for idx, arg in enumerate(orig_host["ordered_arguments"]):
            if arg["ctype"] in ("ctypes.c_int32", "c_int32"):
                if arg["value"] not in ind_scalar_pos:
                    raise ValueError(f"QSA indirection lost scalar {arg['value']} on {vname}")
                scalar_map.append([idx, ind_scalar_pos[arg["value"]]])
        remap = dict(scalar_map)
        ind_dyn = dict(
            vlaunch,
            name=alias,
            arguments=[dict(arg, index=remap[arg["index"]]) for arg in vlaunch["arguments"]],
        )
        added[alias] = ind_item
        launches[alias] = ind_dyn
        table["kernels"][vname] = alias
        table["scalar_arguments"][vname] = scalar_map

    # Upgrade causal_rows/target/layer{3,7,...,47}/private (mixed prefill, rows=64..segment_tokens)
    # to the full Wave-6 QSA pipeline (query-major index_scores, direct_blocks=2048 selection,
    # expanded FP16 KV, block_q=5 bk32 qk_f16 dense_causal & sparse_blockq fused-gate, + overflow).
    mixed_rows = manifest["batch_layout"]["segment_tokens"]
    mixed_qsa_layers = 0
    retired_aliases = set()
    for layer in range(3, 48, 4):
        prefix = f"causal_rows/target/layer{layer}/private"
        k5 = kernels.get(f"{prefix}/k5")
        k6 = kernels.get(f"{prefix}/k6")
        k16 = kernels.get(f"{prefix}/k16")
        k17 = kernels.get(f"{prefix}/k17")
        k18 = kernels.get(f"{prefix}/k18")
        if any(x is None for x in (k5, k6, k16, k17, k18)):
            raise ValueError(f"Missing mixed QSA private kernels on layer {layer}")
        for base_k in (k5, k6, k16, k17, k18):
            if dynamic[base_k["name"]]["capacity"] != mixed_rows:
                raise ValueError(f"Unexpected mixed QSA capacity on {base_k['name']}")
            for existing in list(kernels):
                if existing.startswith(f"{base_k['name']}/choice/"):
                    retired.add(existing)
                    if table is not None:
                        old_alias = table["kernels"].pop(existing, None)
                        table["scalar_arguments"].pop(existing, None)
                        if old_alias:
                            retired_aliases.add(old_alias)

        p5 = compiler.pointers(k5)
        p6 = compiler.pointers(k6)
        p16 = compiler.pointers(k16)
        p17 = compiler.pointers(k17)
        p18 = compiler.pointers(k18)
        position = p17["Position"]
        stage = {role: p17[role] for role in _QSA_STATE} | expanded
        gate_out = {role: p18[role] for role in ("Gate", "Output")}
        dense_bindings = {role: p17[role] for role in ("Query", "Position")} | expanded | gate_out
        sparse_fused_bindings = (
            {role: p17[role] for role in ("Query", "Selected", "Position")} | expanded | gate_out
        )
        direct_blocks = 2048
        mixed_specs = (
            (
                k5,
                0,
                "index-scores-qm",
                p5,
                partial(
                    index_scores.__wrapped__,
                    mixed_rows,
                    context,
                    dynamic_rows=True,
                    stripes=32,
                    query_major=True,
                    query_tile=8,
                    key_tile=128,
                ),
                None,
            ),
            (
                k6,
                0,
                "partial-streaming",
                p6,
                partial(
                    select_streaming.__wrapped__,
                    mixed_rows,
                    context,
                    True,
                    query_major=True,
                    dense_scores=True,
                    direct_blocks=direct_blocks,
                ),
                None,
            ),
            (
                k16,
                0,
                "merge-selection",
                p16 | {"Scores": p6["Scores"]},
                partial(
                    merge_selection.__wrapped__,
                    mixed_rows,
                    2,
                    True,
                    threads=256,
                    warp_sort=True,
                    score_capacity=context,
                    direct_blocks=direct_blocks,
                ),
                None,
            ),
            (
                k17,
                0,
                "expand",
                stage,
                partial(expand_prefill_kv, mixed_rows, context, limit),
                _QSA_PREFILL_PASSES,
            ),
            (
                k17,
                1,
                "dense-causal-bq5-bk32-qk16-fused",
                dense_bindings,
                partial(
                    dense_causal_qsa_attention,
                    mixed_rows,
                    context,
                    expanded_capacity=limit,
                    dense_limit=dense_limit,
                    block_q=5,
                    block_k=32,
                    threads=128,
                    dynamic_rows=True,
                    fuse_gate=True,
                    qk_f16=True,
                ),
                _QSA_PREFILL_PASSES,
            ),
            (
                k17,
                2,
                "sparse-blockq5-bk32-qk16-fused",
                sparse_fused_bindings,
                partial(
                    sparse_attention_blockq_fused_gate,
                    mixed_rows,
                    context,
                    expanded_capacity=limit,
                    block_q=5,
                    block_k=32,
                    threads=128,
                    min_position=dense_limit,
                    dynamic_rows=True,
                    qk_f16=True,
                ),
                _QSA_PREFILL_PASSES,
            ),
            (
                k17,
                3,
                "attention-packed-overflow",
                p17 | expanded,
                partial(
                    _packed_qsa,
                    mixed_rows,
                    context,
                    limit,
                    skip_empty=True,
                    min_position=0,
                    min_extent=limit + 1,
                ),
                _QSA_PREFILL_PASSES,
            ),
            (
                k18,
                0,
                "merge-overflow",
                p18 | {"Position": position},
                partial(
                    sparse_merge.__wrapped__,
                    mixed_rows,
                    dynamic_rows=True,
                    split_size=256,
                    dense_limit=0,
                    skip_below_limit=limit,
                ),
                _QSA_PREFILL_PASSES,
            ),
        )
        for base_k, idx, role, bindings, factory, pcfg in mixed_specs:
            choice = f"{base_k['name']}/choice/{first}-{mixed_rows}/1/k{idx}"
            key = f"flash-qsa-mixed-v1-{role}-{context}-{limit}-{dense_limit}-{mixed_rows}"
            item, vlaunch = compiler.emit(
                base_k,
                choice,
                bindings,
                mixed_rows,
                build=factory,
                key=key,
                pass_configs=pcfg,
            )
            added[choice], launches[choice] = item, vlaunch
            register_indirect(choice, item, vlaunch, bindings, factory, key, pass_configs=pcfg)
        mixed_qsa_layers += 1
    if mixed_qsa_layers != 12:
        raise ValueError(f"Expected 12 mixed QSA layers, found {mixed_qsa_layers}")
    verify_rows = max(
        (plan["tokens"] for plan in (manifest.get("mtp") or {}).get("verification_plans", [])),
        default=0,
    )
    verify_updated = 0
    if verify_rows:
        for name, old in list(kernels.items()):
            if not name.startswith("causal_rows/verify/") or old["grid"] != [verify_rows, 2, 8]:
                continue
            operands = compiler.pointers(old)
            if set(operands) != _QSA_ATTENTION:
                continue
            if dynamic[name]["capacity"] != verify_rows or old["block"] != [128, 1, 1]:
                raise ValueError(f"Unexpected verify QSA geometry: {name}")
            vkey = f"qsa-verify-single-buffer-explicit-sync-{context}-{verify_rows}"
            rebuilt, vlaunch = compiler.emit(
                old,
                name,
                operands,
                verify_rows,
                build=partial(_packed_qsa, verify_rows, context),
                key=vkey,
                pass_configs=_QSA_PREFILL_PASSES,
            )
            if rebuilt["args"] != old["args"] or vlaunch != dynamic[name]:
                raise ValueError(f"Changed verify QSA parameter or launch contract: {name}")
            added[name], launches[name] = rebuilt, vlaunch
            if table and name in table["kernels"]:
                private = {
                    role: arg["name"] for role, arg in operands.items() if arg["name"] in columns
                }
                if private.keys() != _QSA_STATE:
                    raise ValueError(f"Unexpected verify QSA private operands: {name}")
                offsets = {role: operands[role].get("offset", 0) for role in private}
                alias_name = table["kernels"][name]
                alias_old = kernels[alias_name]
                ind_bindings = {role: arg for role, arg in operands.items() if role not in private}
                ind_bindings["Pointers"] = dict(kind="buffer", name=table["buffer"])
                ind_item, ind_launch = compiler.emit(
                    alias_old,
                    alias_name,
                    ind_bindings,
                    verify_rows,
                    build=lambda p=private, o=offsets: indirect_parameters(
                        _packed_qsa(verify_rows, context), columns, p, o
                    )[0],
                    key=vkey
                    + f"-indirect-{len(columns)}-"
                    + "-".join(f"{k}_{v}" for k, v in sorted(offsets.items())),
                    constants={"column_" + role: columns[buff] for role, buff in private.items()},
                    pass_configs=_QSA_PREFILL_PASSES,
                )
                ind_launch["arguments"] = [
                    arg for arg in ind_launch["arguments"] if arg["value"]["op"] != "constant"
                ]
                if ind_item["args"] != alias_old["args"] or ind_launch != dynamic[alias_name]:
                    raise ValueError(f"Changed verify QSA indirect contract: {alias_name}")
                added[alias_name], launches[alias_name] = ind_item, ind_launch
            verify_updated += 1
        if verify_updated != 12:
            raise ValueError(f"Expected 12 verify QSA bindings, found {verify_updated}")

    for dead in (retired - added.keys()) | (retired_aliases - added.keys()):
        kernels.pop(dead, None)
        dynamic.pop(dead, None)
    kernels.update(added)
    dynamic.update(launches)
    package["kernels"] = list(kernels.values())
    package["dynamic_batch_kernels"] = list(dynamic.values())
    package["plan_kernel_contracts"] = sorted(
        (set(package["plan_kernel_contracts"]) - retired)
        | {k for k in added if not k.startswith("qwen_rows/packet_kernel/")}
    )
    return sorted(added)
