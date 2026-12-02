"""Rebuild the Flash prefill & mixed GDN recurrence with fast exact-decay chunkwise TC."""

import hashlib
from functools import partial
from math import prod


def publish(data, package, manifest, compiler):
    from kernels.cuda.model.gdn_chunk import gdn_chunk_fused, prepare_precise_f16, recurrent_fast
    from kernels.cuda.model.gdn_sequence import _gdn_sequence
    from kernels.cuda.model.independent_rows import indirect_parameters
    from kernels.shared.rows import explicit_rows

    scopes = data["buffer_scopes"]
    capacity, short_first, fused_first, chunk_first, chunk = 4096, 32, 64, 128, 32
    text = package["config_signature"]["text"]
    hk, hv = text["linear_num_key_heads"], text["linear_num_value_heads"]
    if (text["linear_key_head_dim"], text["linear_value_head_dim"]) != (128, 128):
        raise ValueError("Unsupported Flash prefill GDN head dimensions")
    plan = next(p for p in manifest["prefill_plans"] if p["chunk_tokens"] == capacity)
    program = {
        op["name"] for op in manifest["programs"][plan["prefill_program"]] if op["kind"] == "kernel"
    }

    # Register reusable chunkwise GDN scratch workspaces (FP16 L/D for C=32, FP32 GP)
    ws = {}
    for role, buf_name, dtype, stride in (
        ("L", "FlashPrefillGdnL16", "f16", chunk),
        ("D", "FlashPrefillGdnD16", "f16", chunk),
        ("GP", "FlashPrefillGdnGP", "f32", 2),
    ):
        desc = dict(
            name=buf_name,
            dtype=dtype,
            shape=[hv, capacity, stride],
            alignment=256,
            layout="native_contiguous",
            access="read_write",
        )
        if buf_name in compiler.buffers:
            existing = compiler.buffers[buf_name]
            if (
                any(existing.get(k) != v for k, v in desc.items())
                or existing.get("data") is not None
                or scopes.get(buf_name) != "workspace"
            ):
                raise ValueError(f"Invalid GDN chunk workspace: {buf_name}")
        else:
            data["metadata"]["buffers"].append(dict(desc, data=None))
            scopes[buf_name] = "workspace"
            package["buffer_contracts"].append(desc)
            compiler.buffers[buf_name] = desc
        ws[role] = dict(kind="buffer", name=buf_name)

    kernels = {k["name"]: k for k in package["kernels"]}
    launches = {k["name"]: k for k in package["dynamic_batch_kernels"]}
    geometry = {
        "Q": ("f16", hk * capacity * 128),
        "K": ("f16", hk * capacity * 128),
        "V": ("f16", hv * capacity * 128),
        "G": ("f32", capacity * hv),
        "Beta": ("f32", capacity * hv),
        "State": ("f32", hv * 128 * 128),
        "Out": ("f16", capacity * hv * 128),
    }
    build_seq = partial(
        _gdn_sequence,
        capacity,
        in_place=True,
        value_tile=16,
        threads=32,
        prefetch_qk=True,
        dynamic_rows=True,
        token_unroll=8,
        key_heads=hk,
        value_heads=hv,
        register_qk=True,
    )
    build_fused = partial(gdn_chunk_fused, capacity, HK=hk, HV=hv, C=16, BV=64, dynamic_rows=True)
    build_prep = partial(prepare_precise_f16, capacity, HK=hk, HV=hv, C=chunk, dynamic_rows=True)
    build_rec = partial(recurrent_fast, capacity, HK=hk, HV=hv, C=chunk, BV=64, dynamic_rows=True)

    extra, retired = {}, set()
    slots = 0
    for name in sorted(program):
        old = kernels[name]
        if not any(a["kind"] == "buffer" and a["name"].endswith("_gdn") for a in old["args"]):
            continue
        operands = compiler.pointers(old)
        launch = launches[name]
        if (
            set(operands) != set(geometry)
            or len({v["name"] for v in operands.values()}) != len(operands)
            or launch["capacity"] != capacity
        ):
            raise ValueError(f"Unexpected Flash GDN recurrence contract: {name}")
        for role, (dtype, elements) in geometry.items():
            operand = operands[role]
            buffer = compiler.buffers[operand["name"]]
            if (
                operand["kind"] != "buffer"
                or scopes[operand["name"]] != ("sequence" if role == "State" else "workspace")
                or buffer["dtype"] != dtype
                or buffer["layout"] != "native_contiguous"
                or prod(buffer["shape"]) != elements
            ):
                raise ValueError(f"Invalid Flash GDN prefill operand {role}: {name}")
        for existing in list(kernels):
            if existing.startswith(f"{name}/choice/"):
                retired.add(existing)
        short = f"{name}/choice/{short_first}-{fused_first - 1}/1/k0"
        rebuilt, rebuilt_launch = compiler.emit(
            old,
            short,
            operands,
            capacity,
            build=build_seq,
            key=f"causal-gdn-flash-register-{capacity}-{hk}-{hv}",
        )
        if rebuilt["args"] != old["args"] or rebuilt_launch != dict(launch, name=short):
            raise ValueError(f"Changed Flash GDN operand or launch contract: {name}")
        extra[short], launches[short] = rebuilt, rebuilt_launch

        mid = f"{name}/choice/{fused_first}-{chunk_first - 1}/1/k0"
        extra[mid], launches[mid] = compiler.emit(
            old,
            mid,
            operands,
            capacity,
            build=build_fused,
            key=f"gdn-chunk-fused-c16-bv64-{capacity}-{hk}-{hv}",
        )

        bindings = operands | ws
        for i, (factory, roles, key) in enumerate(
            (
                (
                    build_prep,
                    ("Q", "K", "G", "Beta", "L", "D", "GP"),
                    f"gdn-precise-f16-prep-blocktri-v2-t64-tc16-c{chunk}-{capacity}-{hk}-{hv}",
                ),
                (
                    build_rec,
                    ("Q", "K", "V", "Beta", "L", "D", "GP", "State", "Out"),
                    f"gdn-fast-rec-swiz-v2-c{chunk}-bv64-{capacity}-{hk}-{hv}",
                ),
            )
        ):
            choice = f"{name}/choice/{chunk_first}-{capacity}/1/k{i}"
            extra[choice], launches[choice] = compiler.emit(
                old,
                choice,
                {r: bindings[r] for r in roles},
                capacity,
                build=factory,
                key=key,
            )
        slots += 1
    if slots != 36:
        raise ValueError(f"Expected 36 Flash prefill GDN recurrence bindings, found {slots}")

    # Also accelerate causal_rows/target/layer*/private/k1 (mixed prefill, capacity=segment_tokens)
    # with multi-kernel /choice/ variants:
    #   64..127: single-kernel gdn_chunk_fused(C=16, BV=64)
    #   128..mixed_cap: two-kernel prepare_precise_f16(C=32) + recurrent_fast(C=32, BV=64)
    # registering packet_table indirect wrappers for every variant that reads State.
    packet_table = data["metadata"].get("packet_table")
    if packet_table is None and data["metadata"].get("mtp"):
        packet_table = data["metadata"]["mtp"].get("packet_table")
    packet_indices = (
        {col: idx for idx, col in enumerate(packet_table["columns"])} if packet_table else {}
    )
    mixed_cap = manifest["batch_layout"]["segment_tokens"]
    mixed_fused_first = 64
    mixed_chunk_first = 128
    build_mixed_fused = partial(
        gdn_chunk_fused, mixed_cap, HK=hk, HV=hv, C=16, BV=64, dynamic_rows=True
    )
    build_mixed_prep = partial(
        prepare_precise_f16, mixed_cap, HK=hk, HV=hv, C=chunk, dynamic_rows=True
    )
    build_mixed_rec = partial(
        recurrent_fast, mixed_cap, HK=hk, HV=hv, C=chunk, BV=64, dynamic_rows=True
    )

    def register_indirect(vname, item, vlaunch, operands, factory, ind_key):
        if packet_table is None:
            return
        state_name = operands["State"]["name"]
        if state_name not in packet_indices:
            raise ValueError(f"Missing packet_table column for {state_name}")
        alias = "qwen_rows/packet_kernel/" + hashlib.sha256(vname.encode()).hexdigest()

        def build_indirect(state_name=state_name, factory=factory):
            fn = explicit_rows(factory())
            wrapped_fn, _ = indirect_parameters(
                fn, packet_indices, {"State": state_name}, {"State": 0}
            )
            return wrapped_fn

        ind_bindings = {r: v for r, v in operands.items() if r != "State"}
        ind_bindings["Pointers"] = dict(kind="buffer", name=packet_table["buffer"])
        ind_item, _ = compiler.emit(
            item,
            alias,
            ind_bindings,
            mixed_cap,
            build=build_indirect,
            key=ind_key,
            symbolic=False,
            constants={"column_State": packet_indices[state_name]},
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
                    raise ValueError(f"MTP indirection lost scalar {arg['value']} on {vname}")
                scalar_map.append([idx, ind_scalar_pos[arg["value"]]])
        remap = dict(scalar_map)
        ind_dyn = dict(
            vlaunch,
            name=alias,
            arguments=[dict(arg, index=remap[arg["index"]]) for arg in vlaunch["arguments"]],
        )
        packet_extra[alias] = ind_item
        launches[alias] = ind_dyn
        packet_table["kernels"][vname] = alias
        packet_table["scalar_arguments"][vname] = scalar_map

    mixed_slots = 0
    packet_extra = {}
    retired_aliases = set()
    for layer in range(48):
        if layer % 4 == 3:
            continue
        kname = f"causal_rows/target/layer{layer}/private/k1"
        old = kernels.get(kname)
        if old is None or kname not in launches or launches[kname]["capacity"] != mixed_cap:
            continue
        operands = compiler.pointers(old)
        if set(operands) != set(geometry):
            raise ValueError(f"Unexpected mixed GDN recurrence operands: {kname}")
        for existing in list(kernels):
            if existing.startswith((f"{kname}/rows/", f"{kname}/choice/")):
                retired.add(existing)
                if packet_table is not None:
                    old_alias = packet_table["kernels"].pop(existing, None)
                    packet_table["scalar_arguments"].pop(existing, None)
                    if old_alias:
                        retired_aliases.add(old_alias)

        mid = f"{kname}/choice/{mixed_fused_first}-{mixed_chunk_first - 1}/1/k0"
        item, vlaunch = compiler.emit(
            old,
            mid,
            operands,
            mixed_cap,
            build=build_mixed_fused,
            key=f"gdn-mixed-fused-c16-bv64-{mixed_cap}-{hk}-{hv}",
        )
        extra[mid], launches[mid] = item, vlaunch
        register_indirect(
            mid,
            item,
            vlaunch,
            operands,
            build_mixed_fused,
            f"gdn-mixed-fused-indirect-c16-bv64-{mixed_cap}-{hk}-{hv}-{len(packet_indices)}",
        )

        bindings = operands | ws
        prep_name = f"{kname}/choice/{mixed_chunk_first}-{mixed_cap}/1/k0"
        prep_ops = {r: bindings[r] for r in ("Q", "K", "G", "Beta", "L", "D", "GP")}
        extra[prep_name], launches[prep_name] = compiler.emit(
            old,
            prep_name,
            prep_ops,
            mixed_cap,
            build=build_mixed_prep,
            key=f"gdn-mixed-precise-f16-prep-blocktri-v2-t64-tc16-c{chunk}-{mixed_cap}-{hk}-{hv}",
        )

        rec_name = f"{kname}/choice/{mixed_chunk_first}-{mixed_cap}/1/k1"
        rec_ops = {r: bindings[r] for r in ("Q", "K", "V", "Beta", "L", "D", "GP", "State", "Out")}
        rec_item, rec_launch = compiler.emit(
            old,
            rec_name,
            rec_ops,
            mixed_cap,
            build=build_mixed_rec,
            key=f"gdn-mixed-fast-rec-swiz-v2-c{chunk}-bv64-{mixed_cap}-{hk}-{hv}",
        )
        extra[rec_name], launches[rec_name] = rec_item, rec_launch
        register_indirect(
            rec_name,
            rec_item,
            rec_launch,
            rec_ops,
            build_mixed_rec,
            f"gdn-mixed-fast-rec-swiz-v2-indirect-c{chunk}-bv64-{mixed_cap}-{hk}-{hv}-{len(packet_indices)}",
        )
        mixed_slots += 1
    if mixed_slots != 36:
        raise ValueError(f"Expected 36 mixed GDN recurrence bindings, found {mixed_slots}")

    for dead in (retired - extra.keys()) | (retired_aliases - packet_extra.keys()):
        kernels.pop(dead, None)
        launches.pop(dead, None)
    kernels.update(extra)
    kernels.update(packet_extra)
    package["kernels"] = list(kernels.values())
    package["dynamic_batch_kernels"] = list(launches.values())
    package["plan_kernel_contracts"] = sorted(
        (set(package["plan_kernel_contracts"]) - retired) | extra.keys()
    )
    return sorted(extra)
