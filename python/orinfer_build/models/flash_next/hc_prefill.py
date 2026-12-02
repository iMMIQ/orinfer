"""Publish exact HC prefill and large packet projections."""

import math
from functools import partial


def _publish_packet_up_mix(kernels, launches, compiler, scopes):
    from kernels.cuda.model.hc_prefill import hc_up_mix_packet_padded

    hidden, rank = 2560, 320
    first = 17
    additions, obsolete = {}, set()
    for name, old in kernels.items():
        is_flash = name.startswith("flash_decode/layer")
        is_draft = name in ("draft_rows/post/k6", "draft_rows/head/k3")
        if (
            not (is_flash or is_draft)
            or "/rows/" in name
            or old["symbol"] != "hc_up13_vector_project_kernel"
        ):
            continue
        capacity = launches[name]["capacity"]
        rows = {
            "A": capacity * rank,
            "Normed": capacity * 4 * hidden,
            "Out": capacity * hidden,
        }
        pointers = compiler.pointers(old)
        if not rows.keys() <= pointers.keys():
            raise ValueError(f"Invalid packet HC geometry: {name}")
        bindings = {role: pointers[role] for role in rows}
        for role, extent in rows.items():
            operand = bindings[role]
            buffer = compiler.buffers[operand["name"]]
            if (
                operand["kind"] != "buffer"
                or scopes[operand["name"]] != "workspace"
                or buffer["dtype"] != "f16"
                or buffer["layout"] != "native_contiguous"
                or math.prod(buffer["shape"]) < extent
            ):
                raise ValueError(f"Invalid packet HC workspace for {role}: {name}")

        # The HC13 cache encodes this same immutable BF16 bank losslessly.
        low = pointers["Lo"]["name"]
        weight = low.removeprefix("HC13_").removesuffix("_Lo")
        buffer = compiler.buffers[weight]
        if (
            low != f"HC13_{weight}_Lo"
            or pointers["Hi"]["name"] != f"HC13_{weight}_Hi"
            or buffer["dtype"] != "bf16"
            or buffer["shape"] != [4 * hidden, rank]
            or buffer["layout"] != "native_contiguous"
            or scopes[weight] != "weights"
            or buffer.get("data") is None
        ):
            raise ValueError(f"Invalid packet HC BF16 source: {name}")
        bindings["W"] = dict(kind="buffer", name=weight)

        prefix = name + "/rows/"
        for choice in kernels.keys():
            if choice.startswith(prefix):
                lo_r, hi_r = map(int, choice[len(prefix) :].split("-"))
                if hi_r < first:
                    continue
                if lo_r < first:
                    raise ValueError(f"Overlapping packet HC choice: {choice}")
                obsolete.add(choice)

        for suffix, bm, th in ((f"{first}-48", 32, 128), (f"49-{capacity}", 64, 256)):
            choice = f"{prefix}{suffix}"
            additions[choice], launches[choice] = compiler.emit(
                old,
                choice,
                bindings,
                capacity,
                build=partial(
                    hc_up_mix_packet_padded.__wrapped__,
                    capacity,
                    hidden,
                    rank,
                    block_m=bm,
                    stages=2,
                    threads=th,
                ),
                key=f"flash-hc-packet-up-sw8-padded-bm{bm}-t{th}-{capacity}",
            )
    for name in obsolete - additions.keys():
        del kernels[name]
        del launches[name]
    kernels.update(additions)
    return additions.keys(), obsolete


def publish(package, manifest, compiler, *, scopes, data=None):
    from kernels.cuda.model.hc_prefill import (
        hc_combine_norm_inject_prefill_vec,
        hc_combine_norm_prefill,
        hc_down_fused_prefill,
        hc_inject_reduce_prefill,
        hc_norm_inject_prefill_vec,
        hc_norm_prefill,
        hc_up_mix_prefill,
    )

    capacity, hidden, rank, tile = 4096, 2560, 320, 128
    plan = next(p for p in manifest["prefill_plans"] if p["chunk_tokens"] == capacity)
    ops_list = [
        op["name"] for op in manifest["programs"][plan["prefill_program"]] if op["kind"] == "kernel"
    ]
    program = set(ops_list)
    shapes = {
        "A": ("bf16", capacity * rank),
        "Residual": ("f16", capacity * 4 * hidden),
        "InvRms": ("f32", capacity * 4),
        "Out": ("f16", capacity * hidden),
    }
    launches = {v["name"]: v for v in package["dynamic_batch_kernels"]}
    kernels = {k["name"]: k for k in package["kernels"]}

    # Register tiny [4096, 4, 4] f32 workspace for fused HC combine/norm + inject partial dots
    inj_partials = None
    if data is not None:
        buf_name = "FlashPrefillHcInjPartials"
        desc = dict(
            name=buf_name,
            dtype="f32",
            shape=[capacity, 4, 4],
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
                raise ValueError(f"Invalid HC inject partials workspace: {buf_name}")
        else:
            data["metadata"]["buffers"].append(dict(desc, data=None))
            scopes[buf_name] = "workspace"
            package["buffer_contracts"].append(desc)
            compiler.buffers[buf_name] = desc
        inj_partials = dict(kind="buffer", name=buf_name)

    # Map each norm/combine_norm op to its matching [4, 10240] hc_*_inject projection op
    inject_pairs = {}
    if inj_partials is not None:
        for idx, name in enumerate(ops_list):
            old = kernels[name]
            if old["symbol"] not in ("hc_prefill_norm_kernel", "hc_prefill_combine_norm_kernel"):
                continue
            p_norm = compiler.pointers(old)
            norm_bf = p_norm.get("NormedBF")
            for lookahead in range(1, 8):
                if idx + lookahead >= len(ops_list):
                    break
                cand_name = ops_list[idx + lookahead]
                cand = kernels[cand_name]
                if cand["symbol"] in ("hc_prefill_norm_kernel", "hc_prefill_combine_norm_kernel"):
                    break
                if cand["symbol"] in (
                    "hc_prefill_projection_kernel",
                    "hc_prefill_inject_reduce_kernel",
                ):
                    p_inj = compiler.pointers(cand)
                    if (
                        set(p_inj) == {"A", "W", "C"}
                        and p_inj["A"] == norm_bf
                        and compiler.buffers[p_inj["W"]["name"]]["shape"] == [4, 4 * hidden]
                        and compiler.buffers[p_inj["W"]["name"]]["dtype"] == "bf16"
                    ):
                        inject_pairs[name] = (cand_name, p_inj)
                        break

    replacements, small, retired_hc = {}, {}, set()
    for old in package["kernels"]:
        name = old["name"]
        if name not in program:
            continue
        if old["symbol"] == "hc_prefill_norm_kernel":
            pointers = compiler.pointers(old)
            if set(pointers) != {"Residual", "Weight", "NormedBF", "InvRms"}:
                raise ValueError(f"Unexpected HC prefill norm arguments: {name}")
            if launches[name]["capacity"] != capacity:
                raise ValueError(f"Incompatible HC prefill norm capacity: {name}")
            if name in inject_pairs:
                inj_name, p_inj = inject_pairs[name]
                inj_old = kernels[inj_name]
                fused_bindings = {
                    "Residual": pointers["Residual"],
                    "Weight": pointers["Weight"],
                    "InjWeight": p_inj["W"],
                    "NormedBF": pointers["NormedBF"],
                    "InvRms": pointers["InvRms"],
                    "InjPartials": inj_partials,
                }
                c_norm = f"{name}/choice/1-{capacity}/1/k0"
                small[c_norm], launches[c_norm] = compiler.emit(
                    old,
                    c_norm,
                    fused_bindings,
                    capacity,
                    build=partial(
                        hc_norm_inject_prefill_vec.__wrapped__,
                        capacity,
                        hidden,
                        streams=4,
                        dynamic_rows=True,
                    ),
                    key="flash-hc-prefill-norm-inject-vec-v3",
                )
                c_inj = f"{inj_name}/choice/1-{capacity}/1/k0"
                small[c_inj], launches[c_inj] = compiler.emit(
                    inj_old,
                    c_inj,
                    {"Partials": inj_partials, "C": p_inj["C"]},
                    capacity,
                    build=partial(
                        hc_inject_reduce_prefill.__wrapped__,
                        capacity,
                        streams=4,
                        dynamic_rows=True,
                    ),
                    key="flash-hc-prefill-inject-reduce-v1",
                )
            rebuilt, launch = compiler.emit(
                old,
                name,
                pointers,
                capacity,
                build=partial(
                    hc_norm_prefill.__wrapped__,
                    capacity,
                    hidden,
                    streams=4,
                    dtype="float16",
                    dynamic_rows=True,
                ),
                key="flash-hc-prefill-norm-vec",
            )
            if rebuilt["args"] != old["args"] or launch != launches[name]:
                raise ValueError(f"Changed HC prefill norm contract: {name}")
            replacements[name] = rebuilt
            continue
        if old["symbol"] == "hc_prefill_combine_norm_kernel":
            pointers = compiler.pointers(old)
            if set(pointers) != {
                "Block",
                "Residual",
                "Inject",
                "Weight",
                "Output",
                "NormedBF",
                "InvRms",
            }:
                raise ValueError(f"Unexpected HC prefill combine-norm arguments: {name}")
            if launches[name]["capacity"] != capacity:
                raise ValueError(f"Incompatible HC prefill combine-norm capacity: {name}")
            if name in inject_pairs:
                inj_name, p_inj = inject_pairs[name]
                inj_old = kernels[inj_name]
                fused_bindings = {
                    "Block": pointers["Block"],
                    "Residual": pointers["Residual"],
                    "Inject": pointers["Inject"],
                    "Weight": pointers["Weight"],
                    "InjWeight": p_inj["W"],
                    "Output": pointers["Output"],
                    "NormedBF": pointers["NormedBF"],
                    "InvRms": pointers["InvRms"],
                    "InjPartials": inj_partials,
                }
                c_norm = f"{name}/choice/1-{capacity}/1/k0"
                small[c_norm], launches[c_norm] = compiler.emit(
                    old,
                    c_norm,
                    fused_bindings,
                    capacity,
                    build=partial(
                        hc_combine_norm_inject_prefill_vec.__wrapped__,
                        capacity,
                        hidden,
                        streams=4,
                        dynamic_rows=True,
                    ),
                    key="flash-hc-prefill-combine-norm-inject-vec-v3",
                )
                c_inj = f"{inj_name}/choice/1-{capacity}/1/k0"
                small[c_inj], launches[c_inj] = compiler.emit(
                    inj_old,
                    c_inj,
                    {"Partials": inj_partials, "C": p_inj["C"]},
                    capacity,
                    build=partial(
                        hc_inject_reduce_prefill.__wrapped__,
                        capacity,
                        streams=4,
                        dynamic_rows=True,
                    ),
                    key="flash-hc-prefill-inject-reduce-v1",
                )
            rebuilt, launch = compiler.emit(
                old,
                name,
                pointers,
                capacity,
                build=partial(
                    hc_combine_norm_prefill.__wrapped__,
                    capacity,
                    hidden,
                    streams=4,
                    dtype="float16",
                    dynamic_rows=True,
                ),
                key="flash-hc-prefill-combine-norm-vec-v2",
            )
            if rebuilt["args"] != old["args"] or launch != launches[name]:
                raise ValueError(f"Changed HC prefill combine-norm contract: {name}")
            replacements[name] = rebuilt
            continue
        if old["symbol"] == "hc_prefill_projection_grouped_kernel":
            # Retire legacy 768/1200 choices; keep hc_partials(128x128_s2)+finish through M=1024
            # (-9.5ms @ 890) and use fused 4-branch 128x128_s2_sw8 on 1025..4096 (-7.6ms @ 2048).
            for stale_lo in (768, 1200):
                stale_down = f"{name}/choice/{stale_lo}-{capacity}/1/k0"
                if stale_down in kernels:
                    retired_hc.add(stale_down)
            pointers = compiler.pointers(old)
            if set(pointers) == {"A", "W", "C"} and launches[name]["capacity"] == capacity:
                c_down = f"{name}/choice/1025-{capacity}/1/k0"
                small[c_down], launches[c_down] = compiler.emit(
                    old,
                    c_down,
                    pointers,
                    capacity,
                    build=partial(
                        hc_down_fused_prefill.__wrapped__,
                        capacity,
                        rank,
                        4 * hidden,
                        block_m=128,
                        block_n=128,
                        threads=128,
                        streams=4,
                        dynamic_rows=True,
                        swizzle=8,
                    ),
                    key=f"flash-hc-prefill-down-fused-128x128-sw8-v2-{capacity}",
                )
            continue
        if old["symbol"] != "hc_prefill_up_mix_kernel":
            continue
        pointers = compiler.pointers(old)
        if set(pointers) != set(shapes) | {"W", "Weight"}:
            raise ValueError(f"Unexpected HC prefill arguments: {name}")
        for role, (dtype, elements) in shapes.items():
            operand = pointers[role]
            buf = compiler.buffers[operand["name"]]
            if (
                operand["kind"] != "buffer"
                or scopes[operand["name"]] != "workspace"
                or buf["dtype"] != dtype
                or buf["layout"] != "native_contiguous"
                or math.prod(buf["shape"]) < elements
            ):
                raise ValueError(f"HC prefill requires a full workspace for {role}: {name}")
        if len({pointers[role]["name"] for role in shapes}) != len(shapes):
            raise ValueError(f"Aliased HC prefill workspace: {name}")
        if launches[name]["capacity"] != capacity:
            raise ValueError(f"Incompatible HC prefill row capacity: {name}")

        # Keep base launch contract intact, retire legacy 128-4096 aligned choice, and emit
        # block_m=64 padded choice on 16..4096 (-3.2ms @ 640, -2.5ms @ 768, -6.5ms @ 2048).
        rebuilt, launch = compiler.emit(
            old,
            name,
            pointers,
            capacity,
            build=partial(
                hc_up_mix_prefill.__wrapped__,
                capacity,
                hidden,
                rank,
                block_m=tile,
                dynamic_rows=True,
                padded_inputs=True,
            ),
            key="flash-hc-prefill-up-sw8-padded-v3",
        )
        if rebuilt["args"] != old["args"] or launch != launches[name]:
            raise ValueError(f"Changed HC prefill operand or launch contract: {name}")
        aligned = f"{name}/choice/{tile}-{capacity}/{tile}/k0"
        if aligned in kernels:
            retired_hc.add(aligned)
        fast_up = f"{name}/choice/16-{capacity}/1/k0"
        small[fast_up], launches[fast_up] = compiler.emit(
            old,
            fast_up,
            pointers,
            capacity,
            build=partial(
                hc_up_mix_prefill.__wrapped__,
                capacity,
                hidden,
                rank,
                block_m=64,
                dynamic_rows=True,
                padded_inputs=True,
            ),
            key=f"flash-hc-prefill-up-bm64-sw8-padded-v4-{capacity}",
        )
        # Keep the original path for very short tails where the padding
        # costs more than the masked operands.
        short = f"{name}/choice/1-15/1/k0"
        if short not in kernels:
            small[short] = dict(old, name=short)
            launches[short] = dict(launch, name=short)
        replacements[name] = rebuilt
    if not replacements:
        raise ValueError("Missing native HC prefill up/mix bindings")
    # Also replace head_m4096/body/k0..k3 (output_hc norm/down/up/mix) with exact
    # last-row-only kernels so prefill never wastes 9-31 ms on discarded M-1 rows!
    from kernels.cuda.model.hc_prefill import (
        hc_head_last_row_down,
        hc_head_last_row_mix,
        hc_head_last_row_norm,
        hc_head_last_row_up,
    )

    head_specs = (
        (
            f"head_m{capacity}/body/k0",
            {"Residual", "Weight", "Normed"},
            partial(hc_head_last_row_norm.__wrapped__, capacity, hidden, streams=4),
            "flash-head-hc-last-norm-v1",
        ),
        (
            f"head_m{capacity}/body/k1",
            {"A", "W", "C"},
            partial(hc_head_last_row_down.__wrapped__, capacity, rank, 4 * hidden, streams=4),
            "flash-head-hc-last-down-v1",
        ),
        (
            f"head_m{capacity}/body/k2",
            {"A", "W", "C"},
            partial(hc_head_last_row_up.__wrapped__, capacity, 4 * hidden, rank),
            "flash-head-hc-last-up-v1",
        ),
        (
            f"head_m{capacity}/body/k3",
            {"Normed", "Up", "Mixed"},
            partial(hc_head_last_row_mix.__wrapped__, capacity, hidden, streams=4),
            "flash-head-hc-last-mix-v1",
        ),
    )
    for hname, expected_roles, build_fn, key in head_specs:
        old = kernels.get(hname)
        if old is None:
            continue
        pointers = compiler.pointers(old)
        if set(pointers) != expected_roles or launches[hname]["capacity"] != capacity:
            raise ValueError(f"Unexpected head HC contract: {hname} {set(pointers)}")
        rebuilt, launch = compiler.emit(
            old,
            hname,
            pointers,
            capacity,
            build=build_fn,
            key=key,
        )
        replacements[hname] = rebuilt
        launches[hname] = launch
    for dead in retired_hc:
        kernels.pop(dead, None)
        launches.pop(dead, None)
    kernels.update(replacements)
    kernels.update(small)
    packet, obsolete = _publish_packet_up_mix(kernels, launches, compiler, scopes)
    obsolete = obsolete | retired_hc
    package["kernels"] = list(kernels.values())
    package["dynamic_batch_kernels"] = list(launches.values())
    package["plan_kernel_contracts"] = sorted(
        (set(package["plan_kernel_contracts"]) - obsolete) | small.keys() | packet
    )
    return sorted(replacements.keys() | packet)
