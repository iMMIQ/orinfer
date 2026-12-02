"""Rebuild Flash Next decode, verification, multi-owner lookup, and draft expert projections."""

import re
from functools import partial

from orinfer_build.tuning.expert_tuning import tile_capacity


def publish(package, manifest, compiler):
    from kernels.cuda.model.e8p_exact import e8p_exact_grouped
    from kernels.cuda.model.rotation_a8 import rotate_expert_a8

    text = package["config_signature"]["text"]
    experts, top = text["num_experts"], text["num_experts_per_tok"]
    geometry = {(1280, 2560), (2560, 640)}
    kernels = {k["name"]: k for k in package["kernels"]}
    launches = {d["name"]: d for d in package["dynamic_batch_kernels"]}
    contracts = set(package["plan_kernel_contracts"])
    added = {}

    # 1. Upgrade all flash_decode small-batch and multi-owner lookup ranges (1..32) to warp_private=True
    flash_existing = {
        "1-1": (1, False),
        "2-2": (2, False),
        "3-3": (3, False),
        "4-4": (4, False),
        "6-7": (1024, True),
        "8-8": (8, False),
        "9-15": (1024, True),
        "16-16": (16, False),
        "17-27": (1024, True),
        "31-31": (1024, True),
        "32-32": (32, False),
    }
    flash_new_gaps = {
        "5-5": (5, False),
        "28-30": (1024, True),
    }
    pairs = {}
    base_flash = []
    for name, old in list(kernels.items()):
        if (
            re.fullmatch(r"flash_decode/layer\d+/post/k\d+", name)
            and old["symbol"] == "exact_e8p_int4_kernel"
        ):
            base_flash.append(old)

    for old in base_flash:
        base_name = old["name"]
        section = base_name.rsplit("/", 1)[0]
        pointers = compiler.pointers(old)
        bank = compiler.buffers[pointers["P"]["name"]]
        count, blocks, outputs, words = bank["shape"]
        inputs = blocks * 64
        if (
            bank["dtype"] != "u16"
            or count != experts
            or words != 8
            or (outputs, inputs) not in geometry
        ):
            raise ValueError(f"Unexpected Flash decode expert contract: {base_name}")

        for extent, (rows, dynamic) in {**flash_existing, **flash_new_gaps}.items():
            vname = f"{base_name}/rows/{extent}"
            if extent in flash_existing and vname not in kernels:
                raise ValueError(f"Missing expected Flash decode expert variant: {vname}")
            tiles = tile_capacity(rows, experts, top, 8)
            new, rebuilt_launch = compiler.emit(
                kernels.get(vname, old),
                vname,
                pointers,
                rows if not dynamic else 1024,
                build=partial(
                    e8p_exact_grouped.__wrapped__,
                    rows * top,
                    experts,
                    tiles,
                    outputs,
                    inputs,
                    block_m=8,
                    stages=4,
                    warp_private=True,
                    direct_reg=True,
                    minimum_blocks=2,
                    dynamic_rows=dynamic,
                ),
                key=f"expert-decode-reg-v4-mb2-{rows}-{dynamic}-{experts}-{top}-{outputs}-{inputs}",
                symbolic=dynamic,
                multiplier=top if dynamic else 1,
            )
            if not dynamic:
                rebuilt_launch["capacity"] = 1024
            added[vname] = new
            launches[vname] = rebuilt_launch
            contracts.add(vname)
            pairs.setdefault((section, extent), set()).add((outputs, inputs))

    sections = [
        name for name in manifest["programs"] if re.fullmatch(r"flash_decode/layer\d+/post", name)
    ]
    all_extents = set(flash_existing) | set(flash_new_gaps)
    expected = {(section, ext) for section in sections for ext in all_extents}
    if not expected or pairs.keys() != expected or any(pair != geometry for pair in pairs.values()):
        raise ValueError("Missing paired Flash decode expert projections")

    # 2. Optimize draft_rows/post E8P experts (warp_private decode variants 1..32 + fused rotate/scatter/split)
    draft_post = manifest["programs"].get("draft_rows/post", [])
    draft_e8p = [
        kernels[op["name"]]
        for op in draft_post
        if op["kind"] == "kernel" and kernels[op["name"]]["symbol"] == "exact_e8p_int4_kernel"
    ]
    if len(draft_e8p) == 2:
        draft_cap = launches[draft_e8p[0]["name"]]["capacity"]  # 512
        draft_ranges = {
            "1-1": (1, False),
            "2-2": (2, False),
            "3-3": (3, False),
            "4-4": (4, False),
            "5-8": (draft_cap, True),
            "9-16": (draft_cap, True),
            "17-32": (draft_cap, True),
        }
        for old in draft_e8p:
            pointers = compiler.pointers(old)
            bank = compiler.buffers[pointers["P"]["name"]]
            count, blocks, outputs, words = bank["shape"]
            inputs = blocks * 64
            if (
                bank["dtype"] != "u16"
                or count != experts
                or words != 8
                or (outputs, inputs) not in geometry
            ):
                raise ValueError(f"Unexpected draft_rows expert contract: {old['name']}")
            # Upgrade base kernel itself to warp_private=True
            base_tiles = tile_capacity(draft_cap, experts, top, 8)
            base_new, base_launch = compiler.emit(
                old,
                old["name"],
                pointers,
                draft_cap,
                build=partial(
                    e8p_exact_grouped.__wrapped__,
                    draft_cap * top,
                    experts,
                    base_tiles,
                    outputs,
                    inputs,
                    block_m=8,
                    stages=4,
                    warp_private=True,
                    direct_reg=True,
                    minimum_blocks=2,
                    dynamic_rows=True,
                ),
                key=f"expert-draft-reg-v4-mb2-base-{draft_cap}-{experts}-{top}-{outputs}-{inputs}",
                symbolic=True,
                multiplier=top,
            )
            added[old["name"]] = base_new
            launches[old["name"]] = base_launch
            for extent, (rows, dynamic) in draft_ranges.items():
                vname = f"{old['name']}/rows/{extent}"
                tiles = tile_capacity(rows, experts, top, 8)
                new, rlaunch = compiler.emit(
                    old,
                    vname,
                    pointers,
                    rows if not dynamic else draft_cap,
                    build=partial(
                        e8p_exact_grouped.__wrapped__,
                        rows * top,
                        experts,
                        tiles,
                        outputs,
                        inputs,
                        block_m=8,
                        stages=4,
                        warp_private=True,
                        direct_reg=True,
                        minimum_blocks=2,
                        dynamic_rows=dynamic,
                    ),
                    key=f"expert-draft-reg-v4-mb2-{rows}-{dynamic}-{experts}-{top}-{outputs}-{inputs}",
                    symbolic=dynamic,
                    multiplier=top if dynamic else 1,
                )
                if not dynamic:
                    rlaunch["capacity"] = draft_cap
                added[vname] = new
                launches[vname] = rlaunch
                contracts.add(vname)

        # Fuse draft_rows/post gate_up rotate + scatter + a8_split -> rows_rotate_scatter
        k11 = kernels.get("draft_rows/post/k11")
        k12 = kernels.get("draft_rows/post/k12")
        k13_split = kernels.get("draft_rows/post/k13/a8_split")
        if k11 and k12 and k13_split and k13_split["symbol"] == "pack_exact_a8_kernel":
            p11 = compiler.pointers(k11)
            p12 = compiler.pointers(k12)
            p13s = compiler.pointers(k13_split)
            if (
                set(p11) == {"X", "Signs", "Q", "S"}
                and {"IDs", "RelativeSlot", "RowOffsets", "DS", "SlotMap"} <= set(p12)
                and {"Low", "High", "Sum"} <= set(p13s)
            ):
                scatter_bindings = {
                    "X": p11["X"],
                    "Signs": p11["Signs"],
                    "Q": p11["Q"],
                    "S": p11["S"],
                    "Low": p13s["Low"],
                    "High": p13s["High"],
                    "Sum": p13s["Sum"],
                    "IDs": p12["IDs"],
                    "RelativeSlot": p12["RelativeSlot"],
                    "RowOffsets": p12["RowOffsets"],
                    "DS": p12["DS"],
                    "SlotMap": p12["SlotMap"],
                }
                sname = f"{k11['name']}/rows/1-{draft_cap}"
                item, launch = compiler.emit(
                    k11,
                    sname,
                    scatter_bindings,
                    draft_cap,
                    build=partial(
                        rotate_expert_a8.__wrapped__,
                        draft_cap,
                        2560,
                        swiglu=False,
                        dynamic_rows=True,
                        routing="scatter",
                        top_k=top,
                        experts=experts,
                    ),
                    key=f"draft-rotate-scatter-2560-{draft_cap}-{top}-{experts}",
                    symbolic=True,
                )
                added[sname] = item
                launches[sname] = launch
                contracts.add(sname)
                for skip_src in (k12, k13_split):
                    sk = f"{skip_src['name']}/skip/1-{draft_cap}"
                    added[sk] = dict(skip_src, name=sk)
                    launches[sk] = dict(launches[skip_src["name"]], name=sk)
                    contracts.add(sk)

        # Fuse draft_rows/post down swiglu + rotate + a8_split -> rows_rotate_split
        k14 = kernels.get("draft_rows/post/k14")
        k15_split = kernels.get("draft_rows/post/k15/a8_split")
        if k14 and k15_split and k15_split["symbol"] == "pack_exact_a8_kernel":
            p14 = compiler.pointers(k14)
            p15s = compiler.pointers(k15_split)
            if set(p14) == {"X", "Signs", "Q", "S"} and {"Low", "High", "Sum"} <= set(p15s):
                split_bindings = {
                    "X": p14["X"],
                    "Signs": p14["Signs"],
                    "Q": p14["Q"],
                    "S": p14["S"],
                    "Low": p15s["Low"],
                    "High": p15s["High"],
                    "Sum": p15s["Sum"],
                }
                sname = f"{k14['name']}/rows/1-{draft_cap}"
                item, launch = compiler.emit(
                    k14,
                    sname,
                    split_bindings,
                    draft_cap,
                    build=partial(
                        rotate_expert_a8.__wrapped__,
                        draft_cap * top,
                        640,
                        swiglu=True,
                        dynamic_rows=True,
                    ),
                    key=f"draft-rotate-split-640-{draft_cap}-{top}",
                    symbolic=True,
                    multiplier=top,
                )
                added[sname] = item
                launches[sname] = launch
                contracts.add(sname)
                sk = f"{k15_split['name']}/skip/1-{draft_cap}"
                added[sk] = dict(k15_split, name=sk)
                launches[sk] = dict(launches[k15_split["name"]], name=sk)
                contracts.add(sk)

    kernels.update(added)
    package["kernels"] = list(kernels.values())
    package["dynamic_batch_kernels"] = list(launches.values())
    package["plan_kernel_contracts"] = sorted(contracts)
    return sorted(added)
