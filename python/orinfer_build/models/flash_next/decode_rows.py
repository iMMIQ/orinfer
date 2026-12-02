"""Publish measured flash_decode, draft_rows, and prefill fusions/specializations."""

from itertools import pairwise
from functools import partial
import math


def publish(package, manifest, compiler, *, data=None):
    from kernels.cuda.model.hyperconnection import (
        bf16_projection_small,
        hc_combine_norm,
        hc_combine_norm_fast_4m,
        hc_injection_fast,
        hc_up13_vector_project,
        moe_combine_hc_norm_4m,
        moe_combine_vec4,
        qsa_kvi_fused,
        shexp_gate_fast,
        ssm_alpha_beta_fused,
    )
    from kernels.cuda.model.int8_projection import int8_projection
    from kernels.cuda.model.int8_swiglu import int8_swiglu
    from kernels.cuda.model import moe
    from kernels.cuda.model.q4_projection import (
        q4_decode,
        q4_dp4a_vec4,
        q4_projection_swiz,
    )
    from kernels.cuda.model.qsa import attn_qk_norm_warp_fast
    from kernels.cuda.model.rotation_a8 import (
        fused_quant_rot2560_a8,
        fused_rot2560_shexp_gate,
        rows_rotate_scatter_fast,
        ssm_norm_rotate_a8,
        ssm_norm_rotate_a8_vec4,
    )

    kernels = {k["name"]: k for k in package["kernels"]}
    launches = {d["name"]: d for d in package["dynamic_batch_kernels"]}
    added = {}
    retired = set()
    next_op = {}
    prev_op = {}
    for pname, ops in manifest["programs"].items():
        if pname.startswith(("flash_decode/", "draft_rows/")):
            knames = [op["name"] for op in ops if op["kind"] == "kernel"]
            for a, b in pairwise(knames):
                next_op[a] = b
                prev_op[b] = a

    def retire_overlap(base_name, lo, hi):
        for prefix in (f"{base_name}/rows/", f"{base_name}/skip/", f"{base_name}/choice/"):
            for kname in list(kernels.keys()) + list(added.keys()):
                if kname.startswith(prefix):
                    rng = kname[len(prefix) :].split("/", 1)[0]
                    a, b = map(int, rng.split("-"))
                    if a <= hi and b >= lo:
                        retired.add(kname)
                        added.pop(kname, None)
                        if kname not in kernels:
                            launches.pop(kname, None)

    def add_choice(
        old,
        suffix,
        build,
        key,
        *,
        pointers=None,
        allow_replace=True,
        rows=None,
        symbolic=True,
        multiplier=1,
        constants=None,
        pass_configs=None,
    ):
        name = f"{old['name']}/rows/{suffix}"
        if name in kernels and not allow_replace:
            raise ValueError(f"Overlapping decode row specialization: {name}")
        capacity = launches[old["name"]]["capacity"]
        bindings = compiler.pointers(old) if pointers is None else pointers
        item, launch = compiler.emit(
            old,
            name,
            bindings,
            capacity if rows is None else rows,
            build=build,
            key=key,
            symbolic=symbolic,
            multiplier=multiplier,
            constants=constants,
            pass_configs=pass_configs,
        )
        if not symbolic:
            launch["capacity"] = capacity
        added[name] = item
        launches[name] = launch

    for name, old in list(kernels.items()):
        is_flash = name.startswith("flash_decode/")
        is_draft = name.startswith("draft_rows/")
        if not (is_flash or is_draft) or "/rows/" in name or "/skip/" in name or "/choice/" in name:
            continue
        if name not in launches:
            continue
        capacity = launches[name]["capacity"]
        pointers = compiler.pointers(old)
        roles = set(pointers)

        # 0. Fast vectorized HC injection (4 x 10240 BF16) and shared-expert gate (1 x 2560 BF16)
        if roles == {"A", "W", "C"} and (name.startswith("flash_decode/layer") or is_draft):
            w = compiler.buffers[pointers["W"]["name"]]
            if w["dtype"] == "bf16" and w["shape"] == [4, 10240]:
                old_87 = f"{name}/rows/1-87"
                if old_87 in kernels:
                    retired.add(old_87)
                add_choice(
                    old,
                    f"1-{capacity}",
                    partial(
                        hc_injection_fast.__wrapped__,
                        capacity,
                        10240,
                        outputs=4,
                        dynamic_rows=True,
                    ),
                    f"flash-hc-inject-fast-v2-10240-{capacity}",
                    pointers={"A": pointers["A"], "Weight": pointers["W"], "Output": pointers["C"]},
                    allow_replace=True,
                )
            elif w["dtype"] == "bf16" and w["shape"] == [1, 2560]:
                add_choice(
                    old,
                    f"1-{capacity}",
                    partial(
                        shexp_gate_fast.__wrapped__,
                        capacity,
                        2560,
                        dynamic_rows=True,
                    ),
                    f"flash-shexp-gate-fast-2560-{capacity}",
                    pointers={"A": pointers["A"], "Weight": pointers["W"], "Output": pointers["C"]},
                    allow_replace=True,
                )
            continue

        # 0b. Shared-expert gate when ABI uses {"A", "Weight", "Output"}
        if roles == {"A", "Weight", "Output"} and (
            name.startswith("flash_decode/layer") or is_draft
        ):
            w = compiler.buffers[pointers["Weight"]["name"]]
            out = compiler.buffers[pointers["Output"]["name"]]
            if w["dtype"] == "bf16" and w["shape"] == [1, 2560] and out["dtype"] == "f16":
                add_choice(
                    old,
                    f"1-{capacity}",
                    partial(
                        shexp_gate_fast.__wrapped__,
                        capacity,
                        2560,
                        dynamic_rows=True,
                    ),
                    f"flash-shexp-gate-fast-2560-{capacity}",
                    pointers=pointers,
                    allow_replace=True,
                )
                continue

        # 1. BF16 HC down (320 x 10240, fused direct SiLU on M<=32!) and MoE router (512 x 2560, stages=4)
        if old["symbol"] == "bf16_rows_kernel_kernel" and roles == {"A", "Weight", "Output"}:
            w = compiler.buffers[pointers["Weight"]["name"]]
            out = compiler.buffers[pointers["Output"]["name"]]
            if w["dtype"] != "bf16" or out["dtype"] != "f32" or len(w["shape"]) != 2:
                continue
            n_dim, k_dim = w["shape"]
            a_buf = compiler.buffers[pointers["A"]["name"]]
            can_pad = (
                capacity % 8 == 0
                and math.prod(a_buf["shape"]) >= capacity * k_dim
                and a_buf["dtype"] == "f16"
            )
            if (n_dim, k_dim) == (320, 10240) and old["grid"][1:] == [5, 4]:
                # Cold-L2 benchmarks proved splits=4 (40 CTAs on 16 SMs) + hc_down_finish
                # crushes splits=1 direct_silu (10 CTAs): 8.63 vs 12.51ms @ M=4, 10.84 vs 15.29ms @ M=11.
                # Retire any old 2-32 / 3-32 direct_silu & finish skips, and specialize BM=8 / 16 / 32!
                first_row = (
                    2 if f"{name}/rows/1-1" in kernels and f"{name}/rows/1-2" not in kernels else 3
                )
                fin_name = next_op.get(name)
                for old_suf in ("2-32", "3-32"):
                    if f"{name}/rows/{old_suf}" in kernels:
                        retired.add(f"{name}/rows/{old_suf}")
                    if fin_name and f"{fin_name}/skip/{old_suf}" in kernels:
                        retired.add(f"{fin_name}/skip/{old_suf}")
                for suffix, bm in ((f"{first_row}-8", 8), ("9-16", 16), ("17-32", 32)):
                    pad_ok = can_pad and (capacity % bm == 0)
                    add_choice(
                        old,
                        suffix,
                        partial(
                            bf16_projection_small.__wrapped__,
                            capacity,
                            n_dim,
                            k_dim,
                            splits=4,
                            block_m=bm,
                            block_n=32,
                            block_k=128,
                            stages=4,
                            threads=64,
                            dynamic_rows=True,
                            padded_inputs=pad_ok,
                        ),
                        f"flash-bf16-hc-down-s4-m{bm}-n32-k128-s4-p{int(pad_ok)}-{capacity}",
                        allow_replace=True,
                    )
                if capacity > 32:
                    add_choice(
                        old,
                        f"33-{capacity}",
                        partial(
                            bf16_projection_small.__wrapped__,
                            capacity,
                            n_dim,
                            k_dim,
                            splits=4,
                            block_m=64,
                            block_n=64,
                            block_k=64,
                            stages=2,
                            threads=128,
                            dynamic_rows=True,
                            padded_inputs=True,
                        ),
                        f"flash-bf16-hc-down-pad-m64-n64-k64-s2-{capacity}",
                    )
            elif (n_dim, k_dim) == (512, 2560) and old["grid"][1:] == [8, 1]:
                add_choice(
                    old,
                    "4-32",
                    partial(
                        bf16_projection_small.__wrapped__,
                        capacity,
                        n_dim,
                        k_dim,
                        splits=1,
                        block_m=8,
                        block_n=32,
                        block_k=128,
                        stages=4,
                        threads=64,
                        dynamic_rows=True,
                        padded_inputs=can_pad,
                    ),
                    f"flash-bf16-router-m8-n32-k128-s4-p{int(can_pad)}-{capacity}",
                )
                if capacity > 32:
                    add_choice(
                        old,
                        f"33-{capacity}",
                        partial(
                            bf16_projection_small.__wrapped__,
                            capacity,
                            n_dim,
                            k_dim,
                            splits=1,
                            block_m=64,
                            block_n=64,
                            block_k=64,
                            stages=2,
                            threads=128,
                            dynamic_rows=True,
                            padded_inputs=True,
                        ),
                        f"flash-bf16-router-pad-m64-n64-k64-s2-{capacity}",
                    )
            continue

        # 1b. draft_rows/post/k8 router (uses main_kernel symbol with same BF16 512x2560 ABI)
        if is_draft and roles == {"A", "Weight", "Output"}:
            w = compiler.buffers[pointers["Weight"]["name"]]
            out = compiler.buffers[pointers["Output"]["name"]]
            if w["dtype"] == "bf16" and out["dtype"] == "f32" and w["shape"] == [512, 2560]:
                a_buf = compiler.buffers[pointers["A"]["name"]]
                can_pad = (
                    capacity % 8 == 0
                    and math.prod(a_buf["shape"]) >= capacity * 2560
                    and a_buf["dtype"] == "f16"
                )
                add_choice(
                    old,
                    "1-32",
                    partial(
                        bf16_projection_small.__wrapped__,
                        capacity,
                        512,
                        2560,
                        splits=1,
                        block_m=8,
                        block_n=32,
                        block_k=128,
                        stages=4,
                        threads=64,
                        dynamic_rows=True,
                        padded_inputs=can_pad,
                    ),
                    f"draft-bf16-router-m8-n32-k128-s4-p{int(can_pad)}-{capacity}",
                )
                if capacity > 32:
                    add_choice(
                        old,
                        f"33-{capacity}",
                        partial(
                            bf16_projection_small.__wrapped__,
                            capacity,
                            512,
                            2560,
                            splits=1,
                            block_m=64,
                            block_n=64,
                            block_k=64,
                            stages=2,
                            threads=128,
                            dynamic_rows=True,
                            padded_inputs=True,
                        ),
                        f"draft-bf16-router-pad-m64-n64-k64-s2-{capacity}",
                    )
                continue

        # 1c. Optimize flash_decode pre Q4 projections (6144/10240/12288 x 2560) across rows 4..31
        if (
            is_flash
            and name.startswith("flash_decode/layer")
            and "/pre/" in name
            and roles == {"A", "W", "S", "AS", "Out"}
        ):
            w = compiler.buffers[pointers["W"]["name"]]
            out = compiler.buffers[pointers["Out"]["name"]]
            if (
                w["dtype"] == "u16"
                and out["dtype"] == "f16"
                and len(w["shape"]) == 2
                and w["shape"][1] == 640
            ):
                n_dim = w["shape"][0]
                if n_dim in (6144, 10240, 12288):
                    if n_dim == 6144:
                        add_choice(
                            old,
                            "4-4",
                            partial(
                                q4_decode,
                                4,
                                n_dim,
                                2560,
                                algorithm="tensor_core",
                                block_m=8,
                                block_n=32,
                                block_k=256,
                                stages=1,
                                output_dtype="float16",
                                dynamic_rows=False,
                            ),
                            f"flash-pre-q4-tc-m8-n32-k256-s1-r4-{n_dim}",
                            rows=4,
                            symbolic=False,
                            allow_replace=True,
                        )
                    add_choice(
                        old,
                        "5-7",
                        partial(
                            q4_decode,
                            capacity,
                            n_dim,
                            2560,
                            algorithm="tensor_core",
                            block_m=8,
                            block_n=32,
                            block_k=256,
                            stages=1,
                            output_dtype="float16",
                            dynamic_rows=True,
                        ),
                        f"flash-pre-q4-tc-m8-n32-k256-s1-{n_dim}-{capacity}",
                        allow_replace=True,
                    )
                    add_choice(
                        old,
                        "8-8",
                        partial(
                            q4_decode,
                            8,
                            n_dim,
                            2560,
                            algorithm="tensor_core",
                            block_m=8,
                            block_n=32,
                            block_k=256,
                            stages=1,
                            output_dtype="float16",
                            dynamic_rows=False,
                        ),
                        f"flash-pre-q4-tc-m8-n32-k256-s1-r8-{n_dim}",
                        rows=8,
                        symbolic=False,
                        allow_replace=True,
                    )
                    if n_dim in (10240, 12288):
                        add_choice(
                            old,
                            "9-15",
                            partial(
                                q4_decode,
                                capacity,
                                n_dim,
                                2560,
                                algorithm="tensor_core",
                                block_m=16,
                                block_n=32,
                                block_k=256,
                                stages=1,
                                output_dtype="float16",
                                dynamic_rows=True,
                            ),
                            f"flash-pre-q4-tc-m16-n32-k256-s1-{n_dim}-{capacity}",
                            allow_replace=True,
                        )
                    else:
                        add_choice(
                            old,
                            "9-15",
                            partial(
                                q4_decode,
                                capacity,
                                n_dim,
                                2560,
                                algorithm="tensor_core",
                                block_m=16,
                                block_n=64,
                                block_k=128,
                                stages=2,
                                output_dtype="float16",
                                dynamic_rows=True,
                            ),
                            f"flash-pre-q4-tc-m16-n64-k128-s2-{n_dim}-{capacity}",
                            allow_replace=True,
                        )
                    if n_dim in (10240, 12288):
                        add_choice(
                            old,
                            "17-31",
                            partial(
                                q4_decode,
                                capacity,
                                n_dim,
                                2560,
                                algorithm="tensor_core",
                                block_m=32,
                                block_n=64,
                                block_k=256,
                                stages=1,
                                output_dtype="float16",
                                dynamic_rows=True,
                            ),
                            f"flash-pre-q4-tc-m32-n64-k256-s1-{n_dim}-{capacity}",
                            allow_replace=True,
                        )
                    elif f"{name}/rows/17-31" not in kernels:
                        add_choice(
                            old,
                            "17-31",
                            partial(
                                q4_decode,
                                capacity,
                                n_dim,
                                2560,
                                algorithm="tensor_core",
                                block_m=32,
                                block_n=64,
                                block_k=128,
                                stages=2,
                                output_dtype="float16",
                                dynamic_rows=True,
                            ),
                            f"flash-pre-q4-tc-m32-n64-k128-s2-{n_dim}-{capacity}",
                        )
                    continue

        # 1d. Fill 1-CTA BASE fallback gap (17-31) on ssm_alpha / ssm_beta (48 x 2560 W8).
        # Rows 1-16 are fused into ssm_alpha_beta_g_beta_fused in Section 9 below.
        if (
            is_flash
            and name.startswith("flash_decode/layer")
            and "/pre/" in name
            and roles == {"A", "Weight", "WeightScale", "TokenScale", "Output"}
        ):
            w = compiler.buffers[pointers["Weight"]["name"]]
            out = compiler.buffers[pointers["Output"]["name"]]
            if w["dtype"] == "i8" and w["shape"] == [48, 2560] and out["dtype"] in ("f16", "f32"):
                odtype = "float16" if out["dtype"] == "f16" else "float32"
                add_choice(
                    old,
                    "17-31",
                    partial(
                        int8_projection.__wrapped__,
                        capacity,
                        48,
                        2560,
                        output_dtype=odtype,
                        block_m=32,
                        block_n=64,
                        block_k=128,
                        dynamic_rows=True,
                        cache_scales=True,
                    ),
                    f"flash-pre-w8-tc-m32-n64-k128-48-2560-{odtype}-{capacity}",
                    allow_replace=True,
                )
                continue

        # 2. Shared expert SwiGLU W8 (640 x 2560): flash_decode gaps + full draft_rows coverage
        if roles == {"A", "Gate", "Up", "GateScale", "UpScale", "TokenScale", "Output"}:
            w = compiler.buffers[pointers["Gate"]["name"]]
            if w["dtype"] == "i8" and w["shape"] == [640, 2560]:
                if is_draft:
                    for r in (1, 2, 3, 4):
                        add_choice(
                            old,
                            f"{r}-{r}",
                            partial(
                                int8_swiglu.__wrapped__,
                                r,
                                640,
                                2560,
                                16,
                                False,
                                algorithm="dp4a",
                                block_m=r,
                            ),
                            f"draft-swiglu-dp4a-m{r}-n16",
                            rows=r,
                            symbolic=False,
                        )
                    for suffix, bm in (("5-16", 16), ("17-31", 32)):
                        add_choice(
                            old,
                            suffix,
                            partial(
                                int8_swiglu.__wrapped__,
                                capacity,
                                640,
                                2560,
                                64,
                                True,
                                algorithm="tensor_core",
                                block_m=bm,
                            ),
                            f"flash-swiglu-tc-m{bm}-n64-{capacity}",
                        )
                else:
                    for suffix, bm in (("5-7", 16), ("9-15", 16), ("17-31", 32)):
                        add_choice(
                            old,
                            suffix,
                            partial(
                                int8_swiglu.__wrapped__,
                                capacity,
                                640,
                                2560,
                                64,
                                True,
                                algorithm="tensor_core",
                                block_m=bm,
                            ),
                            f"flash-swiglu-tc-m{bm}-n64-{capacity}",
                        )
            continue

        # 3. LM Head Q4 (248320 x 2560, f32): vec4 on 1-1, tc_m8n32k256 on 8-8, fill 5-7/9-15/17-31
        if name in ("flash_decode/head/k6", "draft_rows/head/k6") and roles == {
            "A",
            "W",
            "S",
            "AS",
            "Out",
        }:
            w = compiler.buffers[pointers["W"]["name"]]
            if w["dtype"] == "u16" and w["shape"] == [248320, 640]:
                add_choice(
                    old,
                    "1-1",
                    partial(
                        q4_dp4a_vec4.__wrapped__,
                        1,
                        248320,
                        2560,
                        block_m=1,
                        block_n=16,
                        output_dtype="float32",
                        dynamic_rows=False,
                    ),
                    "flash-head-q4-dp4a-vec4-m1-n16-v1",
                    rows=1,
                    symbolic=False,
                    allow_replace=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                add_choice(
                    old,
                    "5-7",
                    partial(
                        q4_decode,
                        capacity,
                        248320,
                        2560,
                        algorithm="tensor_core",
                        block_m=8,
                        block_n=32,
                        block_k=256,
                        stages=2,
                        output_dtype="float32",
                        dynamic_rows=True,
                    ),
                    f"flash-head-q4-tc-m8-n32-k256-s2-{capacity}",
                )
                add_choice(
                    old,
                    "8-8",
                    partial(
                        q4_decode,
                        8,
                        248320,
                        2560,
                        algorithm="tensor_core",
                        block_m=8,
                        block_n=32,
                        block_k=256,
                        stages=1,
                        output_dtype="float32",
                        dynamic_rows=False,
                    ),
                    "flash-head-q4-tc-m8-n32-k256-s1-r8",
                    rows=8,
                    symbolic=False,
                    allow_replace=True,
                )
                add_choice(
                    old,
                    "9-15",
                    partial(
                        q4_decode,
                        capacity,
                        248320,
                        2560,
                        algorithm="tensor_core",
                        block_m=16,
                        block_n=64,
                        block_k=256,
                        stages=1,
                        output_dtype="float32",
                        dynamic_rows=True,
                    ),
                    f"flash-head-q4-tc-m16-n64-k256-s1-{capacity}",
                )
                add_choice(
                    old,
                    "17-31",
                    partial(
                        q4_decode,
                        capacity,
                        248320,
                        2560,
                        algorithm="tensor_core",
                        block_m=32,
                        block_n=32,
                        block_k=256,
                        stages=1,
                        output_dtype="float32",
                        dynamic_rows=True,
                    ),
                    f"flash-head-q4-tc-m32-n32-k256-s1-{capacity}",
                    allow_replace=True,
                )

    # 4. Dynamic HC fusions in flash_decode:
    #    (a) 48 intra-layer post pairs: hc_combine + hc_norm + hc_ffn_inject -> 1 kernel
    #    (b) 46 cross-layer chains (layers 1..46): moe_combine + hc_combine + hc_norm + hc_attn_inject -> 1 kernel
    #    (c) draft_rows/post: hc_combine + hc_norm -> hc_combine_norm
    def is_combine_norm_pair(first_name, second_name):
        c_k = kernels.get(first_name)
        n_k = kernels.get(second_name)
        if c_k is None or n_k is None or first_name not in launches or second_name not in launches:
            return None
        if launches[first_name]["capacity"] != launches[second_name]["capacity"]:
            return None
        c_p = compiler.pointers(c_k)
        n_p = compiler.pointers(n_k)
        if (
            set(c_p) == {"Block", "Inject", "Output", "Residual"}
            and set(n_p) == {"Normed", "Residual", "Weight"}
            and c_p["Output"] == n_p["Residual"]
        ):
            return c_k, n_k, c_p, n_p
        return None

    def find_inject_for_norm(op_list, normed_op):
        for cand_name in op_list:
            cand = kernels.get(cand_name)
            if cand is None or cand_name not in launches:
                continue
            cp = compiler.pointers(cand)
            w_op = cp.get("W") or cp.get("Weight")
            out_op = cp.get("C") or cp.get("Output")
            if (
                cp.get("A") == normed_op
                and w_op is not None
                and out_op is not None
                and compiler.buffers[w_op["name"]]["dtype"] == "bf16"
                and compiler.buffers[w_op["name"]]["shape"] == [4, 10240]
            ):
                return cand_name, cand, w_op, out_op
        return None

    def retire_skips(base_name, lo, hi):
        prefix = f"{base_name}/skip/"
        for kname in list(kernels.keys()) + list(added.keys()):
            if kname.startswith(prefix):
                a, b = map(int, kname[len(prefix) :].split("-"))
                if a <= hi and b >= lo:
                    retired.add(kname)
                    added.pop(kname, None)
                    if kname not in kernels:
                        launches.pop(kname, None)

    intra_fused = 0
    cross_fused = 0
    programs = manifest["programs"]
    for layer in range(48):
        post_ops = [
            op["name"]
            for op in programs.get(f"flash_decode/layer{layer}/post", [])
            if op["kind"] == "kernel"
        ]
        for a, b in pairwise(post_ops):
            pair = is_combine_norm_pair(a, b)
            if pair is None:
                continue
            c_k, n_k, c_p, n_p = pair
            inj_match = find_inject_for_norm(post_ops, n_p["Normed"])
            cap = launches[a]["capacity"]
            retire_overlap(a, 1, cap)
            retire_overlap(b, 1, cap)
            if inj_match is not None:
                # Keep Section 0's hc_injection_fast live on the parallel hc side stream.
                retire_skips(inj_match[0], 1, cap)
            bindings = {
                "Block": c_p["Block"],
                "Residual": c_p["Residual"],
                "Inject": c_p["Inject"],
                "Weight": n_p["Weight"],
                "Output": c_p["Output"],
                "Normed": n_p["Normed"],
            }
            add_choice(
                c_k,
                f"1-{cap}",
                partial(
                    hc_combine_norm_fast_4m.__wrapped__,
                    cap,
                    2560,
                    streams=4,
                    dynamic_rows=True,
                ),
                f"flash-hc-combine-norm-fast-4m-v1-2560-4-{cap}",
                pointers=bindings,
                allow_replace=True,
                pass_configs={"tl.disable_thread_storage_sync": True},
            )
            sn = f"{b}/skip/1-{cap}"
            added[sn] = dict(n_k, name=sn)
            launches[sn] = dict(launches[b], name=sn)
            intra_fused += 1

        if 1 <= layer <= 46 and len(post_ops) >= 2:
            next_pre = [
                op["name"]
                for op in programs.get(f"flash_decode/layer{layer + 1}/pre", [])
                if op["kind"] == "kernel"
            ]
            pair = is_combine_norm_pair(post_ops[-1], next_pre[0]) if next_pre else None
            if pair is not None:
                c_k, n_k, c_p, n_p = pair
                moe_name = post_ops[-2]
                moe_k = kernels.get(moe_name)
                moe_p = compiler.pointers(moe_k) if moe_k is not None else {}
                inj_match = find_inject_for_norm(next_pre, n_p["Normed"])
                if (
                    moe_k is None
                    or moe_name not in launches
                    or set(moe_p) != {"Expert", "SlotMap", "Prob", "Shared", "SharedGate", "Output"}
                    or moe_p["Output"] != c_p["Block"]
                ):
                    raise ValueError(f"Unexpected cross-layer MoE+HC chain at layer {layer}")
                cap = launches[moe_name]["capacity"]
                for target_n in (moe_name, post_ops[-1], next_pre[0]):
                    retire_overlap(target_n, 1, cap)
                if inj_match is not None:
                    # Keep Section 0's hc_injection_fast live on the parallel hc side stream.
                    retire_skips(inj_match[0], 1, cap)
                bindings = {
                    "Expert": moe_p["Expert"],
                    "SlotMap": moe_p["SlotMap"],
                    "Prob": moe_p["Prob"],
                    "Shared": moe_p["Shared"],
                    "SharedGate": moe_p["SharedGate"],
                    "Residual": c_p["Residual"],
                    "Inject": c_p["Inject"],
                    "Weight": n_p["Weight"],
                    "Output": c_p["Output"],
                    "Normed": n_p["Normed"],
                }
                add_choice(
                    moe_k,
                    f"1-{cap}",
                    partial(
                        moe_combine_hc_norm_4m.__wrapped__,
                        cap,
                        2560,
                        10,
                        4,
                        dynamic_rows=True,
                    ),
                    f"flash-moe-hc-combine-norm-4m-v1-2560-4-{cap}",
                    pointers=bindings,
                    allow_replace=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                for sk_name, sk_k in (
                    (post_ops[-1], c_k),
                    (next_pre[0], n_k),
                ):
                    sn = f"{sk_name}/skip/1-{cap}"
                    added[sn] = dict(sk_k, name=sn)
                    launches[sn] = dict(launches[sk_name], name=sn)
                cross_fused += 1
    if intra_fused != 48 or cross_fused != 46:
        raise ValueError(
            f"Expected 48 intra-layer HC and 46 cross-layer MoE+HC fusions, found {intra_fused} and {cross_fused}"
        )

    draft_post_ops = [
        op["name"] for op in programs.get("draft_rows/post", []) if op["kind"] == "kernel"
    ]
    for a, b in pairwise(draft_post_ops):
        pair = is_combine_norm_pair(a, b)
        if pair is None:
            continue
        c_k, n_k, c_p, n_p = pair
        cap = launches[a]["capacity"]
        bindings = {
            "Block": c_p["Block"],
            "Residual": c_p["Residual"],
            "Inject": c_p["Inject"],
            "Weight": n_p["Weight"],
            "Output": c_p["Output"],
            "Normed": n_p["Normed"],
        }
        add_choice(
            c_k,
            f"1-{cap}",
            partial(
                hc_combine_norm.__wrapped__,
                cap,
                2560,
                streams=4,
                dtype="float16",
                dynamic_rows=True,
            ),
            f"flash-hc-combine-norm-rows-v2-2560-4-{cap}",
            pointers=bindings,
            allow_replace=True,
        )
        skip_name = f"{b}/skip/1-{cap}"
        added[skip_name] = dict(n_k, name=skip_name)
        launches[skip_name] = dict(launches[b], name=skip_name)

    # 5. Fuse GDN ssm_norm + Q4 K=6144 rotation in flash_decode (36L) AND prefill_m4096 (36L)
    gdn_fused_decode = 0
    for layer in range(48):
        if layer % 4 == 3:
            continue
        k0 = kernels.get(f"flash_decode/layer{layer}/post/k0")
        k1 = kernels.get(f"flash_decode/layer{layer}/post/k1")
        if k0 is None or k1 is None or k0["name"] not in launches or k1["name"] not in launches:
            continue
        p0, p1 = compiler.pointers(k0), compiler.pointers(k1)
        if (
            set(p0) == {"X", "Z", "Weight", "Y"}
            and set(p1) == {"X", "Signs", "Q", "S"}
            and p0["Y"] == p1["X"]
            and p1["Signs"]["name"].endswith("_signs")
        ):
            cap = launches[k0["name"]]["capacity"]
            bindings = {
                "X": p0["X"],
                "Z": p0["Z"],
                "Weight": p0["Weight"],
                "Signs": p1["Signs"],
                "Q": p1["Q"],
                "S": p1["S"],
            }
            # threads=512 beats BASE k0+k1 & t256 at M<=32 decode (-0.31ms, bit-exact);
            # threads=256 is faster at M>=33 mixed prefill.
            retire_overlap(k0["name"], 1, cap)
            retire_overlap(k1["name"], 1, cap)
            add_choice(
                k0,
                "1-32",
                partial(
                    ssm_norm_rotate_a8.__wrapped__, cap, 48, 128, dynamic_rows=True, threads=512
                ),
                f"flash-ssm-norm-rotate-t512-6144-{cap}",
                pointers=bindings,
                allow_replace=True,
            )
            skip_small = f"{k1['name']}/skip/1-32"
            added[skip_small] = dict(k1, name=skip_small)
            launches[skip_small] = dict(launches[k1["name"]], name=skip_small)
            add_choice(
                k0,
                f"33-{cap}",
                partial(ssm_norm_rotate_a8_vec4.__wrapped__, cap, 48, 128, dynamic_rows=True),
                f"flash-ssm-norm-rotate-vec4-v2-6144-{cap}",
                pointers=bindings,
                allow_replace=True,
                pass_configs={"tl.disable_thread_storage_sync": True},
            )
            skip_name = f"{k1['name']}/skip/33-{cap}"
            added[skip_name] = dict(k1, name=skip_name)
            launches[skip_name] = dict(launches[k1["name"]], name=skip_name)
            gdn_fused_decode += 1
    if gdn_fused_decode != 36:
        raise ValueError(
            f"Expected 36 flash_decode GDN ssm_norm+rot fusions, found {gdn_fused_decode}"
        )

    # Prefill_m4096 fusions: 36x ssm_norm+q4_rot AND 48x shexp_gate_fast
    gdn_fused_prefill = 0
    shexp_prefill = 0
    for plan in manifest["prefill_plans"]:
        rows = plan["chunk_tokens"]
        ops = [op["name"] for op in programs[plan["prefill_program"]] if op["kind"] == "kernel"]
        for a, b in pairwise(ops):
            ka, kb = kernels.get(a), kernels.get(b)
            if ka is None or kb is None:
                continue
            pa, pb = compiler.pointers(ka), compiler.pointers(kb)
            if (
                set(pa) == {"X", "Z", "Weight", "Y"}
                and set(pb) == {"X", "Signs", "Q", "S"}
                and pa["Y"] == pb["X"]
                and pb["Signs"]["name"].endswith(".ssm_out_signs")
            ):
                cname = f"{a}/choice/1-{rows}/1/k0"
                bindings = {
                    "X": pa["X"],
                    "Z": pa["Z"],
                    "Weight": pa["Weight"],
                    "Signs": pb["Signs"],
                    "Q": pb["Q"],
                    "S": pb["S"],
                }
                item, launch = compiler.emit(
                    ka,
                    cname,
                    bindings,
                    rows,
                    build=partial(
                        ssm_norm_rotate_a8_vec4.__wrapped__, rows, 48, 128, dynamic_rows=True
                    ),
                    key=f"prefill-ssm-norm-rotate-vec4-v2-6144-{rows}",
                    symbolic=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                added[cname] = item
                launches[cname] = launch
                sname = f"{b}/choice/1-{rows}/1/skip"
                added[sname] = dict(kb, name=sname)
                launches[sname] = dict(launches[b], name=sname)
                gdn_fused_prefill += 1
        # Wave 13 prefill_m4096 upgrades:
        # (a) 48x fused rot2560 + shexp_gate (replaces separate shexp_rot + shexp_gate_fast)
        # (b) 48x moe_combine_vec4 (uint4 8-FP16 coalesced loads/stores, -4.5ms @ 2048)
        # (c) 48x shexp_down (2560x640) q4_projection_swiz 128x128x128_s2 on 641-4096 (-1.2ms @ 2048)
        pref_rot_by_layer = {}
        pref_gate_by_layer = {}
        moe_comb_prefill = 0
        shexp_dn_prefill = 0
        for a in ops:
            ka = kernels.get(a)
            if ka is None:
                continue
            pa = compiler.pointers(ka)
            roles_a = set(pa)
            if roles_a == {"X", "Signs", "Q", "S"} and pa["Signs"]["name"].endswith(
                ".ffn_gate_shexp_signs"
            ):
                layer_key = pa["Signs"]["name"].split(".")[1]
                pref_rot_by_layer[layer_key] = (a, ka, pa)
            elif roles_a == {"A", "Weight", "Output"}:
                w = compiler.buffers[pa["Weight"]["name"]]
                out = compiler.buffers[pa["Output"]["name"]]
                if (
                    w["dtype"] == "bf16"
                    and w["shape"] == [1, 2560]
                    and out["dtype"] == "f16"
                    and pa["Weight"]["name"].endswith(".ffn_gate_inp_shexp.weight_value")
                ):
                    layer_key = pa["Weight"]["name"].split(".")[1]
                    pref_gate_by_layer[layer_key] = (a, ka, pa)
            elif roles_a == {"Expert", "Output", "Prob", "Shared", "SharedGate", "SlotMap"}:
                cname = f"{a}/choice/1-{rows}/1/k0"
                item, launch = compiler.emit(
                    ka,
                    cname,
                    pa,
                    rows,
                    build=partial(moe_combine_vec4.__wrapped__, rows, 2560, 10, dynamic_rows=True),
                    key=f"prefill-moe-combine-vec4-v1-{rows}",
                    symbolic=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                added[cname] = item
                launches[cname] = launch
                moe_comb_prefill += 1
            elif roles_a == {"A", "W", "S", "AS", "Out"} and pa["W"]["name"].endswith(
                ".ffn_down_shexp_packed"
            ):
                cname = f"{a}/choice/641-{rows}/1/k0"
                item, launch = compiler.emit(
                    ka,
                    cname,
                    pa,
                    rows,
                    build=partial(
                        q4_projection_swiz.__wrapped__,
                        rows,
                        2560,
                        640,
                        block_m=128,
                        block_n=128,
                        block_k=128,
                        stages=2,
                        group_m=4,
                        threads=128,
                        output_dtype="float16",
                        dynamic_rows=True,
                    ),
                    key=f"prefill-shexp-down-swiz-v1-128x128x128-s2-{rows}",
                    symbolic=True,
                )
                added[cname] = item
                launches[cname] = launch
                shexp_dn_prefill += 1
        for layer_key, (ra, rka, rpa) in pref_rot_by_layer.items():
            if layer_key in pref_gate_by_layer:
                ga, gka, gpa = pref_gate_by_layer[layer_key]
                if rpa["X"] == gpa["A"]:
                    for existing in list(kernels.keys()):
                        if existing.startswith(f"{ga}/choice/"):
                            retired.add(existing)
                    cname = f"{ra}/choice/1-{rows}/1/k0"
                    item, launch = compiler.emit(
                        rka,
                        cname,
                        {
                            "X": rpa["X"],
                            "Signs": rpa["Signs"],
                            "GateWeight": gpa["Weight"],
                            "Q": rpa["Q"],
                            "S": rpa["S"],
                            "GateOut": gpa["Output"],
                        },
                        rows,
                        build=partial(
                            fused_rot2560_shexp_gate.__wrapped__, rows, dynamic_rows=True
                        ),
                        key=f"prefill-fused-rot2560-shexp-gate-v1-{rows}",
                        symbolic=True,
                        pass_configs={"tl.disable_thread_storage_sync": True},
                    )
                    added[cname] = item
                    launches[cname] = launch
                    sname = f"{ga}/choice/1-{rows}/1/skip"
                    added[sname] = dict(gka, name=sname)
                    launches[sname] = dict(launches[ga], name=sname)
                    shexp_prefill += 1
        if moe_comb_prefill != 48 or shexp_dn_prefill != 48:
            raise ValueError(
                f"Expected 48 prefill moe_combine_vec4 and shexp_down swiz, found {moe_comb_prefill} and {shexp_dn_prefill}"
            )
    if gdn_fused_prefill != 36 or shexp_prefill != 48:
        raise ValueError(
            f"Expected 36 GDN and 48 shexp prefill fusions, found {gdn_fused_prefill} and {shexp_prefill}"
        )

    # Also accelerate prefill_m4096 Router (512 x 2560 BF16) across gaps 385-544 & 769-4096!
    router_prefill = 0
    for plan in manifest["prefill_plans"]:
        rows = plan["chunk_tokens"]
        ops = [op["name"] for op in programs[plan["prefill_program"]] if op["kind"] == "kernel"]
        for a in ops:
            ka = kernels.get(a)
            if ka is None:
                continue
            pa = compiler.pointers(ka)
            if set(pa) == {"A", "Weight", "Output"}:
                w = compiler.buffers[pa["Weight"]["name"]]
                out = compiler.buffers[pa["Output"]["name"]]
                if w["dtype"] == "bf16" and w["shape"] == [512, 2560] and out["dtype"] == "f32":
                    retire_overlap(a, 385, 544)
                    retire_overlap(a, 769, rows)
                    cname_mid = f"{a}/choice/385-544/1/k0"
                    item_m, launch_m = compiler.emit(
                        ka,
                        cname_mid,
                        pa,
                        rows,
                        build=partial(
                            bf16_projection_small.__wrapped__,
                            rows,
                            512,
                            2560,
                            splits=1,
                            block_m=32,
                            block_n=64,
                            block_k=64,
                            stages=3,
                            threads=128,
                            dynamic_rows=True,
                            padded_inputs=True,
                        ),
                        key=f"prefill-bf16-router-m32-n64-k64-s3-t128-{rows}",
                        symbolic=True,
                    )
                    added[cname_mid] = item_m
                    launches[cname_mid] = launch_m
                    cname = f"{a}/choice/769-{rows}/1/k0"
                    item, launch = compiler.emit(
                        ka,
                        cname,
                        pa,
                        rows,
                        build=partial(
                            bf16_projection_small.__wrapped__,
                            rows,
                            512,
                            2560,
                            splits=1,
                            block_m=64,
                            block_n=128,
                            block_k=64,
                            stages=3,
                            threads=128,
                            dynamic_rows=True,
                            padded_inputs=True,
                        ),
                        key=f"prefill-bf16-router-m64-n128-k64-s3-t128-{rows}",
                        symbolic=True,
                    )
                    added[cname] = item
                    launches[cname] = launch
                    router_prefill += 1
    if router_prefill != 48:
        raise ValueError(f"Expected 48 prefill Router choices, found {router_prefill}")

    # 6. Upgrade ALL 97 flash_decode hc_up13_vector_project_kernel layers (82 no-patch + 15 patched):
    #    - rows/1-8: fuse preceding hc_down_finish (from_partials=True, BM=8, -0.49ms & -97 launches!)
    #      and emit /skip/1-8 on hc_down_finish.
    #    - rows/9-16: zero-sync BM=16 (from_partials=False, faster than fused on M=9..16).
    hc13_upgraded = 0
    for name, old in list(kernels.items()):
        if (
            name.startswith("flash_decode/")
            and "/rows/" not in name
            and "/choice/" not in name
            and old["symbol"] == "hc_up13_vector_project_kernel"
        ):
            retire_overlap(name, 1, 16)
            ptrs = compiler.pointers(old)
            prev_name = prev_op.get(name)
            prev_k = kernels.get(prev_name) if prev_name else None
            if prev_k is None or prev_name not in launches:
                raise ValueError(f"Missing preceding hc_down_finish for {name}")
            prev_p = compiler.pointers(prev_k)
            if set(prev_p) != {"Partials", "Out"} or prev_p["Out"] != ptrs.get("A"):
                raise ValueError(f"Unexpected hc_down_finish contract before {name}: {prev_name}")
            if set(ptrs) == {"A", "Hi", "Lo", "Normed", "Out"} and len(old["args"]) == 7:
                num_patches = 0
                base_exp = old["args"][5]["value"]
            elif (
                set(ptrs) == {"A", "Hi", "Lo", "Normed", "Out", "Patches"} and len(old["args"]) == 8
            ):
                num_patches = compiler.buffers[ptrs["Patches"]["name"]]["shape"][0]
                base_exp = old["args"][6]["value"]
            else:
                raise ValueError(f"Unexpected HC13 contract: {name} {set(ptrs)}")
            cap = launches[name]["capacity"]
            ptrs_fp = {k: v for k, v in ptrs.items() if k != "A"}
            ptrs_fp["Partials"] = prev_p["Partials"]
            add_choice(
                old,
                "1-8",
                partial(
                    hc_up13_vector_project.__wrapped__,
                    cap,
                    2560,
                    320,
                    block_m=8,
                    dynamic_rows=True,
                    from_partials=True,
                    num_patches=num_patches,
                ),
                f"flash-hc-up13-fp-p{num_patches}-bm8-{cap}",
                pointers=ptrs_fp,
                allow_replace=True,
                constants={"base_exp": base_exp},
                pass_configs={"tl.disable_thread_storage_sync": True},
            )
            retire_overlap(prev_name, 1, 8)
            skip_fin = f"{prev_name}/skip/1-8"
            added[skip_fin] = dict(prev_k, name=skip_fin)
            launches[skip_fin] = dict(launches[prev_name], name=skip_fin)
            add_choice(
                old,
                "9-16",
                partial(
                    hc_up13_vector_project.__wrapped__,
                    cap,
                    2560,
                    320,
                    block_m=16,
                    dynamic_rows=True,
                    from_partials=False,
                    num_patches=num_patches,
                ),
                f"flash-hc-up13-nosync-p{num_patches}-bm16-{cap}",
                pointers=ptrs,
                allow_replace=True,
                constants={"base_exp": base_exp},
                pass_configs={"tl.disable_thread_storage_sync": True},
            )
            hc13_upgraded += 1
    if hc13_upgraded != 97:
        raise ValueError(f"Expected 97 flash_decode HC13 upgrades, found {hc13_upgraded}")

    # 7. Upgrade flash_decode E8P MoE projections for M>=64 (mixed prefill!):
    #    gate_up uses BN=128 BM=32 mb=2; down uses K-cached n_mult=5 mb=2 (-6.5ms @ 768).
    from kernels.cuda.model.e8p_prefill import e8p_down_kcached, e8p_prefill_grouped

    e8p_mixed = 0
    for name, old in list(kernels.items()):
        if (
            name.startswith("flash_decode/layer")
            and "/rows/" not in name
            and "/choice/" not in name
            and old["symbol"] == "exact_e8p_int4_kernel"
            and name in launches
        ):
            cap = launches[name]["capacity"]
            ptrs = compiler.pointers(old)
            bank = compiler.buffers[ptrs["P"]["name"]]
            experts, blocks, n_dim, words = bank["shape"]
            if bank["dtype"] == "u16" and words == 8 and cap == 1024:
                k_dim = blocks * 64
                tiles = (cap * 10 + 15) // 16 + experts
                if n_dim == 2560 and k_dim == 640:
                    add_choice(
                        old,
                        f"64-{cap}",
                        partial(
                            e8p_down_kcached.__wrapped__,
                            cap * 10,
                            experts,
                            tiles,
                            n_dim,
                            k_dim,
                            n_mult=5,
                            minimum_blocks=2,
                            dynamic_rows=True,
                            row_major=True,
                            merge_routed_tiles=True,
                        ),
                        f"expert-decode-mixed-down-kc5-mb2-v1-{cap}-{experts}-{n_dim}-{k_dim}",
                        allow_replace=True,
                        multiplier=10,
                    )
                else:
                    role_tag = "gate-up" if n_dim == 1280 else "down"
                    add_choice(
                        old,
                        f"64-{cap}",
                        partial(
                            e8p_prefill_grouped.__wrapped__,
                            cap * 10,
                            experts,
                            tiles,
                            n_dim,
                            k_dim,
                            dynamic_rows=True,
                            row_major=True,
                            block_m=32,
                            block_n=128,
                            minimum_blocks=2,
                            specialize_tails=True,
                            merge_routed_tiles=True,
                        ),
                        f"expert-decode-mixed-{role_tag}-bm32-bn128-mb2-{cap}-{experts}-{n_dim}-{k_dim}",
                        allow_replace=True,
                        multiplier=10,
                    )
                e8p_mixed += 1
    if e8p_mixed != 96:
        raise ValueError(f"Expected 96 flash_decode E8P mixed choices, found {e8p_mixed}")

    # 8. Fuse flash_decode quant_a8 + q4_rotation across all 48 pre layers + head (49 total)
    qr_fused = 0
    for pname in [f"flash_decode/layer{layer}/pre" for layer in range(48)] + ["flash_decode/head"]:
        knames = [op["name"] for op in programs.get(pname, []) if op["kind"] == "kernel"]
        for qname, rname in pairwise(knames):
            if not rname.endswith("/q4_rotation"):
                continue
            kq, kr = kernels.get(qname), kernels.get(rname)
            if kq is None or kr is None or qname not in launches or rname not in launches:
                continue
            pq, pr = compiler.pointers(kq), compiler.pointers(kr)
            cap = launches[qname]["capacity"]
            if (
                set(pq) == {"X", "Q", "S"}
                and set(pr) == {"X", "Signs", "Q", "S"}
                and pq["X"] == pr["X"]
                and compiler.buffers[pr["Signs"]["name"]]["shape"] == [2560]
                and launches[rname]["capacity"] == cap
            ):
                retire_overlap(qname, 1, cap)
                retire_overlap(rname, 1, cap)
                bindings = {
                    "X": pq["X"],
                    "Signs": pr["Signs"],
                    "QPlain": pq["Q"],
                    "SPlain": pq["S"],
                    "QRot": pr["Q"],
                    "SRot": pr["S"],
                }
                add_choice(
                    kq,
                    f"1-{cap}",
                    partial(fused_quant_rot2560_a8.__wrapped__, cap, dynamic_rows=True),
                    f"flash-fused-quant-rot2560-v1-{cap}",
                    pointers=bindings,
                    allow_replace=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                skip_r = f"{rname}/skip/1-{cap}"
                added[skip_r] = dict(kr, name=skip_r)
                launches[skip_r] = dict(launches[rname], name=skip_r)
                qr_fused += 1
    if qr_fused != 49:
        raise ValueError(f"Expected 49 flash_decode quant+rot2560 fusions, found {qr_fused}")

    # 9. Fuse GDN ssm_alpha+ssm_beta+g_beta (36L, rows/1-16) AND QSA attn_k+attn_v+index_qk (12L, rows/1-16)
    gdn_ab_fused = 0
    qsa_kvi_count = 0
    w8_roles = {"A", "Weight", "WeightScale", "TokenScale", "Output"}
    for layer in range(48):
        knames = [
            op["name"]
            for op in programs.get(f"flash_decode/layer{layer}/pre", [])
            if op["kind"] == "kernel"
        ]
        for idx in range(len(knames) - 2):
            ka = kernels.get(knames[idx])
            kb = kernels.get(knames[idx + 1])
            kc = kernels.get(knames[idx + 2])
            if ka is None or kb is None or kc is None:
                continue
            pa, pb, pc = compiler.pointers(ka), compiler.pointers(kb), compiler.pointers(kc)
            cap = launches[ka["name"]]["capacity"]
            if (
                layer % 4 != 3
                and set(pa) == w8_roles
                and set(pb) == w8_roles
                and set(pc) == {"A", "B", "Beta", "DtBias", "G", "Parameter"}
                and pa["A"] == pb["A"]
                and pa["TokenScale"] == pb["TokenScale"]
                and pa["Output"] == pc["A"]
                and pb["Output"] == pc["B"]
                and compiler.buffers[pa["Weight"]["name"]]["shape"] == [48, 2560]
                and compiler.buffers[pb["Weight"]["name"]]["shape"] == [48, 2560]
            ):
                retire_overlap(ka["name"], 1, 32)
                retire_overlap(kb["name"], 1, 32)
                retire_overlap(kc["name"], 1, 32)
                # Fuse ONLY ssm_alpha + ssm_beta so g_beta (kc) stays live as the
                # side-stream join point overlapping with qkv + gate!
                bindings = {
                    "A": pa["A"],
                    "AS": pa["TokenScale"],
                    "Wa": pa["Weight"],
                    "WSa": pa["WeightScale"],
                    "Wb": pb["Weight"],
                    "WSb": pb["WeightScale"],
                    "OutA": pa["Output"],
                    "OutB": pb["Output"],
                }
                add_choice(
                    ka,
                    "1-32",
                    partial(ssm_alpha_beta_fused.__wrapped__, cap, dynamic_rows=True),
                    f"flash-ssm-ab-only-fused-v2-{cap}",
                    pointers=bindings,
                    allow_replace=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                sn = f"{kb['name']}/skip/1-32"
                added[sn] = dict(kb, name=sn)
                launches[sn] = dict(launches[kb["name"]], name=sn)
                gdn_ab_fused += 1
            elif (
                layer % 4 == 3
                and set(pa) == w8_roles
                and set(pb) == w8_roles
                and set(pc) == w8_roles
                and pa["A"] == pb["A"] == pc["A"]
                and pa["TokenScale"] == pb["TokenScale"] == pc["TokenScale"]
                and compiler.buffers[pa["Weight"]["name"]]["shape"] == [512, 2560]
                and compiler.buffers[pb["Weight"]["name"]]["shape"] == [512, 2560]
                and compiler.buffers[pc["Weight"]["name"]]["shape"] == [640, 2560]
            ):
                retire_overlap(ka["name"], 1, 32)
                retire_overlap(kb["name"], 1, 32)
                retire_overlap(kc["name"], 1, 32)
                bindings = {
                    "A": pa["A"],
                    "AS": pa["TokenScale"],
                    "Wk": pa["Weight"],
                    "WSk": pa["WeightScale"],
                    "Ok": pa["Output"],
                    "Wv": pb["Weight"],
                    "WSv": pb["WeightScale"],
                    "Ov": pb["Output"],
                    "Wi": pc["Weight"],
                    "WSi": pc["WeightScale"],
                    "Oi": pc["Output"],
                }
                add_choice(
                    ka,
                    "1-32",
                    partial(qsa_kvi_fused.__wrapped__, cap, dynamic_rows=True),
                    f"flash-qsa-kvi-fused-v2-{cap}",
                    pointers=bindings,
                    allow_replace=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                for sk in (kb, kc):
                    sn = f"{sk['name']}/skip/1-32"
                    added[sn] = dict(sk, name=sn)
                    launches[sn] = dict(launches[sk["name"]], name=sn)
                qsa_kvi_count += 1
    if gdn_ab_fused != 36 or qsa_kvi_count != 12:
        raise ValueError(
            f"Expected 36 GDN ab+gb and 12 QSA KVI fusions, found {gdn_ab_fused} and {qsa_kvi_count}"
        )

    # 10. Prefill QSA attn_qk_norm warp-uint4 (12L): -9.8ms @ 2048, -4.5ms @ 890
    qk_norm_prefill = 0
    qk_roles = {
        "Coordinates",
        "Gate",
        "KCache",
        "KWeight",
        "Key",
        "Position",
        "QGate",
        "QWeight",
        "Query",
        "VCache",
        "Value",
    }
    for plan in manifest["prefill_plans"]:
        rows = plan["chunk_tokens"]
        ops = [op["name"] for op in programs[plan["prefill_program"]] if op["kind"] == "kernel"]
        for a in ops:
            ka = kernels.get(a)
            if ka is None:
                continue
            pa = compiler.pointers(ka)
            if set(pa) == qk_roles:
                coords_cap = compiler.buffers[pa["Coordinates"]["name"]]["shape"][0]
                cname = f"{a}/choice/1-{rows}/1/k0"
                item, launch = compiler.emit(
                    ka,
                    cname,
                    pa,
                    rows,
                    build=partial(
                        attn_qk_norm_warp_fast.__wrapped__,
                        rows,
                        capacity=coords_cap,
                        dynamic_rows=True,
                    ),
                    key=f"prefill-attn-qk-norm-warp-v1-{rows}-{coords_cap}",
                    symbolic=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                added[cname] = item
                launches[cname] = launch
                qk_norm_prefill += 1
    if qk_norm_prefill != 12:
        raise ValueError(f"Expected 12 prefill attn_qk_norm warp choices, found {qk_norm_prefill}")

    # 11. Upgrade flash_decode M>=128/256 (mixed prefill) to native prefill speed:
    #     (a) Q4 Dense unpack_q4 + int8_projection(64x128x128) on 256-1024 (132x, reuses FlashPrefillExpanded*)
    #     (b) shexp_down int8_projection(64x64x128) on 128-1024 (48x, fills 128..940 1D GEMV gap!)
    #     (c) Parallel MoE routing on 128-1024 (48x, replaces 1-CTA serial rows_route_metadata!)
    q4_ws = {
        (6144, 2560): "FlashPrefillExpandedGdnGate",
        (10240, 2560): "FlashPrefillExpandedAttention",
        (12288, 2560): "FlashPrefillExpandedAttention",
        (2560, 6144): "FlashPrefillExpandedOutProj",
    }
    q4_decode_expanded = 0
    shexp_down_wide = 0
    for name, old in list(kernels.items()):
        if (
            not name.startswith("flash_decode/layer")
            or "/rows/" in name
            or "/skip/" in name
            or "/choice/" in name
        ):
            continue
        if name not in launches:
            continue
        cap = launches[name]["capacity"]
        ptrs = compiler.pointers(old)
        roles = set(ptrs)
        if roles == {"A", "W", "S", "AS", "Out"} and cap == 1024:
            wname = ptrs["W"]["name"]
            if wname.startswith("Q4_blk.") and wname.endswith("_packed"):
                wbuf = compiler.buffers[wname]
                outputs, packed_w = wbuf["shape"]
                in_width = packed_w * 4
                ws_name = q4_ws.get((outputs, in_width))
                if ws_name and ws_name in compiler.buffers:
                    for existing in list(kernels.keys()):
                        if existing.startswith(f"{name}/choice/"):
                            retired.add(existing)
                    retire_overlap(name, 64, cap)
                    swiz_name = f"{name}/choice/64-{cap}/1/k0"
                    swiz_item, swiz_launch = compiler.emit(
                        old,
                        swiz_name,
                        ptrs,
                        cap,
                        build=partial(
                            q4_projection_swiz.__wrapped__,
                            cap,
                            outputs,
                            in_width,
                            block_m=128,
                            block_n=128,
                            block_k=128,
                            stages=2,
                            group_m=4,
                            threads=128,
                            output_dtype="float16",
                            dynamic_rows=True,
                        ),
                        key=f"q4-swiz-v2-{cap}-{outputs}-{in_width}-128x128x128-s2-g4",
                        symbolic=True,
                    )
                    added[swiz_name] = swiz_item
                    launches[swiz_name] = swiz_launch
                    q4_decode_expanded += 1
        elif roles == {"A", "Weight", "WeightScale", "TokenScale", "Output"} and cap == 1024:
            wname = ptrs["Weight"]["name"]
            if wname.endswith(".ffn_down_shexp.weight_weight"):
                retire_overlap(name, 128, cap)
                add_choice(
                    old,
                    f"128-{cap}",
                    partial(
                        int8_projection.__wrapped__,
                        cap,
                        2560,
                        640,
                        block_m=64,
                        block_n=64,
                        block_k=128,
                        dynamic_rows=True,
                        cache_scales=True,
                    ),
                    f"flash-shexp-down-tc-m64-n64-k128-{cap}",
                    allow_replace=True,
                )
                shexp_down_wide += 1
    if q4_decode_expanded != 132:
        raise ValueError(
            f"Expected 132 flash_decode Q4 expanded choices, found {q4_decode_expanded}"
        )
    if shexp_down_wide not in (0, 48):
        raise ValueError(
            f"Expected 0 or 48 flash_decode shexp_down wide choices, found {shexp_down_wide}"
        )

    if data is not None:
        route_ws = {}
        for role in ("Partial", "Offsets"):
            bname = f"FlashDecodeRoute{role}"
            desc = dict(
                name=bname,
                dtype="i32",
                shape=[5120],
                alignment=256,
                layout="native_contiguous",
                access="read_write",
            )
            if bname in compiler.buffers:
                existing = compiler.buffers[bname]
                if (
                    any(existing.get(k) != v for k, v in desc.items())
                    or existing.get("data") is not None
                    or data["buffer_scopes"].get(bname) != "workspace"
                ):
                    raise ValueError(f"Invalid decode route workspace: {bname}")
            else:
                data["metadata"]["buffers"].append(dict(desc, data=None))
                data["buffer_scopes"][bname] = "workspace"
                package["buffer_contracts"].append(desc)
                compiler.buffers[bname] = desc
            route_ws[role] = dict(kind="buffer", name=bname)

        route_parallel = 0
        for name, old in list(kernels.items()):
            if (
                name.startswith("flash_decode/layer")
                and "/rows/" not in name
                and "/choice/" not in name
                and old["symbol"] == "rows_route_metadata_kernel"
                and name in launches
                and launches[name]["capacity"] == 1024
            ):
                ptrs = compiler.pointers(old)
                cap = 1024
                for existing in list(kernels.keys()):
                    if existing.startswith(f"{name}/choice/"):
                        retired.add(existing)
                retire_overlap(name, 128, cap)
                base = f"{name}/choice/128-{cap}/1"
                steps = (
                    (
                        {
                            "IDs": ptrs["IDs"],
                            "Partial": route_ws["Partial"],
                            "Slots": ptrs["RelativeSlot"],
                        },
                        partial(
                            moe.expert_histogram_local_smem.__wrapped__,
                            cap,
                            512,
                            10,
                            1024,
                            dynamic_rows=True,
                        ),
                        f"flash-decode-route-hist-smem-{cap}",
                        True,
                    ),
                    (
                        {
                            "Partial": route_ws["Partial"],
                            "Offsets": route_ws["Offsets"],
                            "Counts": ptrs["Counts"],
                        },
                        partial(
                            moe.expert_histogram_offsets.__wrapped__,
                            cap,
                            512,
                            10,
                            1024,
                            dynamic_rows=True,
                        ),
                        f"flash-decode-route-hist-offsets-{cap}",
                        True,
                    ),
                    (
                        {
                            "IDs": ptrs["IDs"],
                            "Offsets": route_ws["Offsets"],
                            "Slots": ptrs["RelativeSlot"],
                        },
                        partial(
                            moe.expert_histogram_finish.__wrapped__,
                            cap,
                            512,
                            10,
                            1024,
                            dynamic_rows=True,
                        ),
                        f"flash-decode-route-hist-finish-{cap}",
                        True,
                    ),
                    (
                        {
                            "Counts": ptrs["Counts"],
                            "RowOffsets": ptrs["RowOffsets"],
                            "TileOffsets": ptrs["TileOffsets"],
                            "TileCount": ptrs["TileCount"],
                        },
                        partial(moe.expert_offsets.__wrapped__, 512, 16),
                        "flash-routing-offsets-512-16",
                        False,
                    ),
                    (
                        {
                            "Counts": ptrs["Counts"],
                            "TileOffsets": ptrs["TileOffsets"],
                            "TileExpert": ptrs["TileExpert"],
                            "TileRow": ptrs["TileRow"],
                        },
                        partial(moe.expert_tiles.__wrapped__, cap, 512, 10, 16, dynamic_rows=True),
                        f"flash-routing-tiles-{cap}-512-10-16",
                        True,
                    ),
                )
                for idx, (bindings, build_fn, key, sym) in enumerate(steps):
                    cname = f"{base}/k{idx}"
                    item, launch = compiler.emit(
                        old, cname, bindings, cap, build=build_fn, key=key, symbolic=sym
                    )
                    added[cname] = item
                    if sym:
                        launches[cname] = launch
                route_parallel += 1
        if route_parallel != 48:
            raise ValueError(
                f"Expected 48 flash_decode parallel route choices, found {route_parallel}"
            )

    # 12. Upgrade flash_decode post/k15 (rotate_expert_a8 scatter, 48L) on M<=16 to register-FHT128
    #     rows_rotate_scatter_fast (-0.63ms on critical path, leaving k20/k26 on FFN side stream).
    rs_roles = {
        "X",
        "Signs",
        "Q",
        "S",
        "Low",
        "High",
        "Sum",
        "IDs",
        "RelativeSlot",
        "RowOffsets",
        "DS",
        "SlotMap",
    }
    rs_fast_count = 0
    for name, old in list(kernels.items()):
        if (
            name.startswith("flash_decode/layer")
            and "/post/" in name
            and "/rows/" not in name
            and "/choice/" not in name
            and "/skip/" not in name
            and name in launches
        ):
            ptrs = compiler.pointers(old)
            cap = launches[name]["capacity"]
            if (
                set(ptrs) == rs_roles
                and cap == 1024
                and compiler.buffers[ptrs["Signs"]["name"]]["shape"] == [2560]
            ):
                retire_overlap(name, 1, 16)
                add_choice(
                    old,
                    "1-16",
                    partial(
                        rows_rotate_scatter_fast.__wrapped__,
                        cap,
                        2560,
                        512,
                        10,
                        dynamic_rows=True,
                    ),
                    f"flash-rows-rotate-scatter-fast-v1-2560-{cap}",
                    pointers=ptrs,
                    allow_replace=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                rs_fast_count += 1
    if rs_fast_count != 48:
        raise ValueError(
            f"Expected 48 flash_decode rows_rotate_scatter_fast choices, found {rs_fast_count}"
        )

    # 13. Wave 12/14 flash_decode upgrades:
    #     (a) 48L fused rot2560 + shexp_gate (post/k20 + skip post/k26, bit-exact)
    #     (b) 48L Q4 out_proj 17-31 & 32-32 -> stages=1
    #     (c) 36L Q4 attn_gate (6144x2560) 4-32 -> tensor_core bn=64 bk=128 s=1 (-0.13..0.45ms)
    #     (Note: shexp dp4a_vec4 and flash_decode_state shared_state=True regressed B=4/B=11
    #      and are explicitly excluded.)
    shexp_rg_fused = 0
    out_proj_upgraded = 0
    attn_gate_upgraded = 0
    for layer in range(48):
        pre_ops = [
            op["name"]
            for op in programs.get(f"flash_decode/layer{layer}/pre", [])
            if op["kind"] == "kernel"
        ]
        for kname in pre_ops:
            kk = kernels.get(kname)
            if kk is None or kname not in launches:
                continue
            kp = compiler.pointers(kk)
            if (
                set(kp) == {"A", "W", "S", "AS", "Out"}
                and kp["W"]["name"] == f"Q4_blk.{layer}.attn_gate_packed"
            ):
                cap = launches[kname]["capacity"]
                retire_overlap(kname, 4, 32)
                for rng, bm, rows_arg, sym in (
                    ("4-4", 8, 4, False),
                    ("5-7", 8, cap, True),
                    ("8-8", 8, 8, False),
                    ("9-15", 16, cap, True),
                    ("16-16", 16, 16, False),
                    ("17-31", 32, cap, True),
                    ("32-32", 32, 32, False),
                ):
                    add_choice(
                        kk,
                        rng,
                        partial(
                            q4_decode,
                            rows_arg,
                            6144,
                            2560,
                            algorithm="tensor_core",
                            block_m=bm,
                            block_n=64,
                            block_k=128,
                            stages=1,
                            output_dtype="float16",
                            dynamic_rows=sym,
                        ),
                        f"q4-attngate-6144x2560-{rng}-tc-m{bm}-n64-k128-s1-c{rows_arg}",
                        pointers=kp,
                        rows=rows_arg,
                        symbolic=sym,
                        allow_replace=True,
                    )
                attn_gate_upgraded += 1
        post_ops = [
            op["name"]
            for op in programs.get(f"flash_decode/layer{layer}/post", [])
            if op["kind"] == "kernel"
        ]
        rot_cand = None
        gate_cand = None
        for kname in post_ops:
            kk = kernels.get(kname)
            if kk is None or kname not in launches:
                continue
            kp = compiler.pointers(kk)
            kr = set(kp)
            cap = launches[kname]["capacity"]
            if (
                kr == {"X", "Signs", "Q", "S"}
                and kp["Signs"]["name"] == f"Q4_blk.{layer}.ffn_gate_shexp_signs"
            ):
                rot_cand = (kname, kk, kp, cap)
            elif (kp.get("W") or kp.get("Weight") or {}).get(
                "name"
            ) == f"W_blk.{layer}.ffn_gate_inp_shexp.weight_value":
                gate_cand = (kname, kk, kp, cap)
            elif kr == {"A", "W", "S", "AS", "Out"} and kp["W"]["name"] in (
                f"Q4_blk.{layer}.ssm_out_packed",
                f"Q4_blk.{layer}.attn_output_packed",
            ):
                retire_overlap(kname, 17, 32)
                add_choice(
                    kk,
                    "17-31",
                    partial(
                        q4_decode,
                        cap,
                        2560,
                        6144,
                        algorithm="tensor_core",
                        block_m=32,
                        block_n=32,
                        block_k=256,
                        stages=1,
                        output_dtype="float16",
                        dynamic_rows=True,
                    ),
                    f"q4-outproj-2560x6144-17-31-tc-m32-n32-k256-s1-c{cap}",
                    pointers=kp,
                    allow_replace=True,
                )
                add_choice(
                    kk,
                    "32-32",
                    partial(
                        q4_decode,
                        32,
                        2560,
                        6144,
                        algorithm="tensor_core",
                        block_m=32,
                        block_n=32,
                        block_k=256,
                        stages=1,
                        output_dtype="float16",
                        dynamic_rows=False,
                    ),
                    "q4-outproj-2560x6144-32-32-tc-m32-n32-k256-s1",
                    pointers=kp,
                    rows=32,
                    symbolic=False,
                    allow_replace=True,
                )
                out_proj_upgraded += 1
        if rot_cand is not None and gate_cand is not None:
            rname, rk, rp, rcap = rot_cand
            gname, gk, gp, gcap = gate_cand
            gw = gp.get("W") or gp.get("Weight")
            gout = gp.get("C") or gp.get("Output")
            if rcap == gcap and rp["X"] == gp["A"]:
                retire_overlap(rname, 1, rcap)
                retire_overlap(gname, 1, gcap)
                add_choice(
                    rk,
                    f"1-{rcap}",
                    partial(fused_rot2560_shexp_gate.__wrapped__, rcap, dynamic_rows=True),
                    f"flash-fused-rot2560-shexp-gate-v1-{rcap}",
                    pointers={
                        "X": rp["X"],
                        "Signs": rp["Signs"],
                        "GateWeight": gw,
                        "Q": rp["Q"],
                        "S": rp["S"],
                        "GateOut": gout,
                    },
                    allow_replace=True,
                    pass_configs={"tl.disable_thread_storage_sync": True},
                )
                sn = f"{gname}/skip/1-{gcap}"
                added[sn] = dict(gk, name=sn)
                launches[sn] = dict(launches[gname], name=sn)
                shexp_rg_fused += 1
    if shexp_rg_fused not in (0, 48):
        raise ValueError(f"Expected 0 or 48 rot2560+shexp_gate fusions, found {shexp_rg_fused}")
    if out_proj_upgraded not in (0, 48):
        raise ValueError(f"Unexpected Q4 out_proj upgrade count: {out_proj_upgraded}")
    if attn_gate_upgraded not in (0, 36):
        raise ValueError(f"Unexpected Q4 attn_gate upgrade count: {attn_gate_upgraded}")

    if not added:
        raise ValueError("No flash_decode small-row specializations produced")
    for dead in retired - added.keys():
        kernels.pop(dead, None)
        launches.pop(dead, None)
    kernels.update(added)
    package["kernels"] = list(kernels.values())
    package["dynamic_batch_kernels"] = list(launches.values())
    package["plan_kernel_contracts"] = sorted(
        (set(package["plan_kernel_contracts"]) - retired) | added.keys()
    )
    return sorted(added)
