"""Wave-based SM87 zero-loss optimization pass for Qwen4-35B-A3B Schema-2 packages."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import shutil


CAPACITY = 4096
EXPANDED_CAPACITY = 12288
_QSA_PASSES = {
    "tl.disable_thread_storage_sync": True,
    "tl.disable_shared_memory_reuse": True,
}


def _ensure_workspace(data, package, compiler, name, dtype, shape):
    scopes = data["buffer_scopes"]
    desc = dict(
        name=name,
        dtype=dtype,
        shape=list(shape),
        alignment=256,
        layout="native_contiguous",
        access="read_write",
    )
    if name in compiler.buffers:
        existing = compiler.buffers[name]
        if existing.get("dtype") != dtype or scopes.get(name) != "workspace":
            raise ValueError(f"Incompatible workspace buffer {name}: {existing}")
        existing["shape"] = list(shape)
        for buf in data["metadata"]["buffers"]:
            if buf["name"] == name:
                buf["shape"] = list(shape)
        for buf in package["buffer_contracts"]:
            if buf["name"] == name:
                buf["shape"] = list(shape)
    else:
        data["metadata"]["buffers"].append(dict(desc, data=None))
        scopes[name] = "workspace"
        package["buffer_contracts"].append(desc)
        compiler.buffers[name] = desc
    return dict(kind="buffer", name=name)


def _find_skip_template(kernels):
    for name, k in kernels.items():
        if "/skip/" in name:
            return k
    raise ValueError("Package has no existing /skip/ kernel template")


def _emit(
    compiler,
    work,
    old,
    name,
    bindings,
    cap,
    *,
    build,
    key,
    symbolic=True,
    multiplier=1,
    pass_configs=None,
):
    folder = work / "aot" / key
    if (
        (folder / "kernel.cubin").exists()
        and (folder / "host.txt").exists()
        and (folder / "kernel.cu").exists()
    ):
        return compiler.emit(
            old,
            name,
            bindings,
            cap,
            key=key,
            symbolic=symbolic,
            multiplier=multiplier,
            artifact=folder,
        )
    return compiler.emit(
        old,
        name,
        bindings,
        cap,
        build=build,
        key=key,
        symbolic=symbolic,
        multiplier=multiplier,
        pass_configs=pass_configs,
    )


def _retire_overlap(kernels, launches, base, lo, hi):
    for kind in ("/rows/", "/skip/", "/choice/"):
        prefix = base + kind
        for kname in list(kernels.keys()):
            if kname.startswith(prefix):
                rng = kname[len(prefix) :].split("/", 1)[0]
                a, b = map(int, rng.split("-"))
                if a <= hi and b >= lo:
                    kernels.pop(kname, None)
                    launches.pop(kname, None)


def _register_indirect(
    data,
    compiler,
    work,
    kernels,
    launches,
    vname,
    item,
    vlaunch,
    operands,
    build,
    ind_key,
    *,
    cap=CAPACITY,
    symbolic=True,
    pass_configs=None,
):
    import hashlib
    from kernels.cuda.model.independent_rows import indirect_parameters
    from kernels.shared.rows import explicit_rows

    packet_table = data["metadata"].get("packet_table")
    if packet_table is None:
        return
    indices = {col: idx for idx, col in enumerate(packet_table["columns"])}
    private = {
        role: arg["name"]
        for role, arg in operands.items()
        if arg.get("kind") == "buffer" and arg["name"] in indices
    }
    if not private:
        return
    offsets = {role: operands[role].get("offset", 0) for role in private}
    alias = "qwen_rows/packet_kernel/" + hashlib.sha256(vname.encode()).hexdigest()

    def build_indirect():
        fn = explicit_rows(build()) if symbolic else build()
        wrapped_fn, _ = indirect_parameters(fn, indices, private, offsets)
        return wrapped_fn

    ind_bindings = {role: arg for role, arg in operands.items() if role not in private}
    ind_bindings["Pointers"] = dict(kind="buffer", name=packet_table["buffer"])
    constants = {"column_" + role: indices[target] for role, target in private.items()}
    folder = work / "aot" / ind_key
    if (
        (folder / "kernel.cubin").exists()
        and (folder / "host.txt").exists()
        and (folder / "kernel.cu").exists()
    ):
        ind_item, _ = compiler.emit(
            item,
            alias,
            ind_bindings,
            cap,
            key=ind_key,
            symbolic=False,
            constants=constants,
            artifact=folder,
        )
    else:
        ind_item, _ = compiler.emit(
            item,
            alias,
            ind_bindings,
            cap,
            build=build_indirect,
            key=ind_key,
            symbolic=False,
            constants=constants,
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
                raise ValueError(f"Packet indirection lost scalar {arg['value']} on {vname}")
            scalar_map.append([idx, ind_scalar_pos[arg["value"]]])
    remap = dict(scalar_map)
    if vlaunch is not None:
        ind_dyn = dict(
            vlaunch,
            name=alias,
            arguments=[dict(arg, index=remap[arg["index"]]) for arg in vlaunch["arguments"]],
        )
        launches[alias] = ind_dyn
    kernels[alias] = ind_item
    packet_table["kernels"][vname] = alias
    packet_table["scalar_arguments"][vname] = scalar_map


def _publish_hc(data, package, compiler, work, kernels, launches, text):
    from kernels.cuda.model import hc_prefill, hyperconnection as hc

    h = text["hidden_size"]
    k_in = 4 * h
    p0_down = compiler.pointers(kernels["qwen4_rows/layer0/pre/hc_down"])
    rank = compiler.buffers[p0_down["W"]["name"]]["shape"][0]
    layers = len(text["layer_types"])

    partials_buf = _ensure_workspace(
        data, package, compiler, "HcDownPartials", "f32", [4, 32, rank]
    )
    norm_bf_buf = _ensure_workspace(data, package, compiler, "HcNormBF", "bf16", [CAPACITY, 4, h])
    down_bf_buf = _ensure_workspace(data, package, compiler, "HcDownBF", "bf16", [CAPACITY, rank])
    inv_rms_buf = _ensure_workspace(data, package, compiler, "HcInvRms", "f32", [CAPACITY, 4])
    inj_p_buf = _ensure_workspace(data, package, compiler, "HcInjPartials", "f32", [CAPACITY, 4, 4])

    # Shared factories (compiled once per unique key)
    down_1_16 = partial(
        hc.bf16_projection_small.__wrapped__,
        32,
        rank,
        k_in,
        splits=4,
        block_m=8,
        block_n=32,
        block_k=128,
        stages=4,
        threads=64,
        dynamic_rows=True,
        padded_inputs=True,
    )
    down_17_32 = partial(
        hc.bf16_projection_small.__wrapped__,
        32,
        rank,
        k_in,
        splits=4,
        block_m=16,
        block_n=32,
        block_k=128,
        stages=4,
        threads=128,
        dynamic_rows=True,
        padded_inputs=True,
    )
    up_1_16 = partial(
        hc.hc_up_mix_from_partials.__wrapped__,
        32,
        h,
        rank,
        splits=4,
        streams=4,
        block_m=8,
        block_n=32,
        threads=128,
        stages=2,
        dynamic_rows=True,
    )
    up_17_32 = partial(
        hc.hc_up_mix_from_partials.__wrapped__,
        32,
        h,
        rank,
        splits=4,
        streams=4,
        block_m=16,
        block_n=32,
        threads=128,
        stages=2,
        dynamic_rows=True,
    )
    down_static_1 = partial(
        hc.bf16_projection_small.__wrapped__,
        1,
        rank,
        k_in,
        splits=4,
        block_m=8,
        block_n=32,
        block_k=128,
        stages=2,
        threads=64,
        dynamic_rows=False,
    )
    up_static_1 = partial(
        hc.hc_up_mix_from_partials.__wrapped__,
        1,
        h,
        rank,
        splits=4,
        streams=4,
        block_m=8,
        block_n=32,
        threads=128,
        stages=2,
        dynamic_rows=False,
    )

    prefill_norm_inj = partial(
        hc_prefill.hc_norm_inject_prefill_vec.__wrapped__,
        CAPACITY,
        h,
        streams=4,
        dynamic_rows=True,
    )
    prefill_comb_norm_inj = partial(
        hc_prefill.hc_combine_norm_inject_prefill_vec.__wrapped__,
        CAPACITY,
        h,
        streams=4,
        dynamic_rows=True,
    )
    prefill_inj_red = partial(
        hc_prefill.hc_inject_reduce_prefill.__wrapped__,
        CAPACITY,
        streams=4,
        dynamic_rows=True,
    )
    prefill_down_tiers = (
        ("33-704", 64, 64),
        ("705-1408", 128, 64),
        ("1409-4096", 128, 128),
    )
    prefill_up_64 = partial(
        hc_prefill.hc_up_mix_prefill_vec.__wrapped__,
        CAPACITY,
        h,
        rank,
        block_m=64,
        block_n=32,
        stages=2,
        threads=128,
        dynamic_rows=True,
        padded_inputs=True,
    )

    def emit_dyn(old, name, bindings, cap, build, key):
        k, dyn = _emit(
            compiler, work, old, name, bindings, cap, build=build, key=key, symbolic=True
        )
        kernels[name] = k
        launches[name] = dyn

    for layer in range(layers):
        for side, norm_op in (("pre", "hc_norm"), ("post", "hc_combine_norm")):
            sec = f"qwen4_rows/layer{layer}/{side}"
            k_norm = kernels[f"{sec}/{norm_op}"]
            k_inj = kernels[f"{sec}/hc_inject"]
            k_down = kernels[f"{sec}/hc_down"]
            k_up = kernels[f"{sec}/hc_up"]

            p_norm = compiler.pointers(k_norm)
            p_inj = compiler.pointers(k_inj)
            p_down = compiler.pointers(k_down)
            p_up = compiler.pointers(k_up)

            # Remove obsolete /rows/33-4096 variants before re-emitting
            for stale in (f"{sec}/hc_down/rows/33-4096", f"{sec}/hc_up/rows/33-4096"):
                kernels.pop(stale, None)
                launches.pop(stale, None)

            # 1. Decode/verify HC down & up (M=1..32, single-resident BF16)
            down_bind = dict(A=p_down["A"], Weight=p_down["W"], Output=partials_buf)
            up_bind = dict(
                Partials=partials_buf, W=p_up["W"], Normed=p_up["Normed"], Out=p_up["Out"]
            )
            emit_dyn(
                k_down,
                f"{sec}/hc_down/rows/1-16",
                down_bind,
                32,
                down_1_16,
                f"q4-hc-down-s4-bm8-bn32-st4-pad-{rank}-{k_in}",
            )
            emit_dyn(
                k_down,
                f"{sec}/hc_down/rows/17-32",
                down_bind,
                32,
                down_17_32,
                f"q4-hc-down-s4-bm16-bn32-st4-pad-{rank}-{k_in}",
            )
            emit_dyn(
                k_up,
                f"{sec}/hc_up/rows/1-16",
                up_bind,
                32,
                up_1_16,
                f"q4-hc-up-p4-bm8-bn32-{h}-{rank}",
            )
            emit_dyn(
                k_up,
                f"{sec}/hc_up/rows/17-32",
                up_bind,
                32,
                up_17_32,
                f"q4-hc-up-p4-bm16-bn32-{h}-{rank}",
            )

            # 2. Prefill HC norm+inject, down, up (M=33..4096)
            if side == "pre":
                ni_bind = dict(
                    Residual=p_norm["Residual"],
                    Weight=p_norm["Weight"],
                    InjWeight=p_inj["Weight"],
                    NormedBF=norm_bf_buf,
                    InvRms=inv_rms_buf,
                    InjPartials=inj_p_buf,
                )
                emit_dyn(
                    k_norm,
                    f"{sec}/{norm_op}/rows/33-{CAPACITY}",
                    ni_bind,
                    CAPACITY,
                    prefill_norm_inj,
                    f"q4-hc-prefill-norm-inj-{h}",
                )
            else:
                ni_bind = dict(
                    Block=p_norm["Block"],
                    Residual=p_norm["Residual"],
                    Inject=p_norm["Inject"],
                    Weight=p_norm["Weight"],
                    InjWeight=p_inj["Weight"],
                    Output=p_norm["Output"],
                    NormedBF=norm_bf_buf,
                    InvRms=inv_rms_buf,
                    InjPartials=inj_p_buf,
                )
                emit_dyn(
                    k_norm,
                    f"{sec}/{norm_op}/rows/33-{CAPACITY}",
                    ni_bind,
                    CAPACITY,
                    prefill_comb_norm_inj,
                    f"q4-hc-prefill-comb-norm-inj-{h}",
                )
            emit_dyn(
                k_inj,
                f"{sec}/hc_inject/rows/33-{CAPACITY}",
                dict(Partials=inj_p_buf, C=p_inj["Output"]),
                CAPACITY,
                prefill_inj_red,
                "q4-hc-prefill-inj-red",
            )
            p_down_bf = dict(A=norm_bf_buf, W=p_down["W"], C=down_bf_buf)
            for rng, bm, bn in prefill_down_tiers:
                emit_dyn(
                    k_down,
                    f"{sec}/hc_down/rows/{rng}",
                    p_down_bf,
                    CAPACITY,
                    partial(
                        hc_prefill.hc_down_fused_prefill.__wrapped__,
                        CAPACITY,
                        rank,
                        k_in,
                        block_m=bm,
                        block_n=bn,
                        threads=128,
                        streams=4,
                        dynamic_rows=True,
                        swizzle=8,
                    ),
                    f"q4-hc-prefill-down-bm{bm}-bn{bn}-sw8-{rank}-{k_in}",
                )
            p_up_bf = dict(
                A=down_bf_buf,
                W=p_up["W"],
                Residual=p_norm["Residual"],
                Weight=p_norm["Weight"],
                InvRms=inv_rms_buf,
                Out=p_up["Out"],
            )
            emit_dyn(
                k_up,
                f"{sec}/hc_up/rows/33-{CAPACITY}",
                p_up_bf,
                CAPACITY,
                prefill_up_64,
                f"q4-hc-prefill-up-vec-bm64-pad-{h}-{rank}",
            )

    # 3. Head mixer (head_mix dynamic cap=32 + head_mix_last static M=1)
    hm_down = kernels["qwen4_rows/head_mix/mixer_down"]
    hm_up = kernels["qwen4_rows/head_mix/mixer_up"]
    p_hd = compiler.pointers(hm_down)
    p_hu = compiler.pointers(hm_up)
    hd_bind = dict(A=p_hd["A"], Weight=p_hd["W"], Output=partials_buf)
    hu_bind = dict(Partials=partials_buf, W=p_hu["W"], Normed=p_hu["Normed"], Out=p_hu["Out"])
    emit_dyn(
        hm_down,
        "qwen4_rows/head_mix/mixer_down/rows/1-16",
        hd_bind,
        32,
        down_1_16,
        f"q4-hc-down-s4-bm8-bn32-st4-pad-{rank}-{k_in}",
    )
    emit_dyn(
        hm_down,
        "qwen4_rows/head_mix/mixer_down/rows/17-32",
        hd_bind,
        32,
        down_17_32,
        f"q4-hc-down-s4-bm16-bn32-st4-pad-{rank}-{k_in}",
    )
    emit_dyn(
        hm_up,
        "qwen4_rows/head_mix/mixer_up/rows/1-16",
        hu_bind,
        32,
        up_1_16,
        f"q4-hc-up-p4-bm8-bn32-{h}-{rank}",
    )
    emit_dyn(
        hm_up,
        "qwen4_rows/head_mix/mixer_up/rows/17-32",
        hu_bind,
        32,
        up_17_32,
        f"q4-hc-up-p4-bm16-bn32-{h}-{rank}",
    )

    hml_down = kernels["qwen4_rows/head_mix_last/mixer_down"]
    hml_up = kernels["qwen4_rows/head_mix_last/mixer_up"]
    p_hld = compiler.pointers(hml_down)
    p_hlu = compiler.pointers(hml_up)
    k_hld, _ = _emit(
        compiler,
        work,
        hml_down,
        hml_down["name"],
        dict(A=p_hld["A"], Weight=p_hld["W"], Output=partials_buf),
        1,
        build=down_static_1,
        key=f"q4-hc-down-s4-static1-{rank}-{k_in}",
        symbolic=False,
    )
    k_hlu, _ = _emit(
        compiler,
        work,
        hml_up,
        hml_up["name"],
        dict(Partials=partials_buf, W=p_hlu["W"], Normed=p_hlu["Normed"], Out=p_hlu["Out"]),
        1,
        build=up_static_1,
        key=f"q4-hc-up-p4-static1-{h}-{rank}",
        symbolic=False,
    )
    kernels[hml_down["name"]] = k_hld
    kernels[hml_up["name"]] = k_hlu

    # 4. MTP HC (mtp/pre + mtp/post + batched mtp/mixer_*)
    if "qwen4_rows/mtp/pre/hc_down" in kernels:
        mtp_cap = data["metadata"]["mtp"]["warm_plans"][0]["tokens"]
        for side, norm_op in (("pre", "hc_norm"), ("post", "hc_combine_norm")):
            sec = f"qwen4_rows/mtp/{side}"
            k_norm = kernels[f"{sec}/{norm_op}"]
            k_inj = kernels[f"{sec}/hc_inject"]
            k_down = kernels[f"{sec}/hc_down"]
            k_up = kernels[f"{sec}/hc_up"]
            p_norm = compiler.pointers(k_norm)
            p_inj = compiler.pointers(k_inj)
            p_down = compiler.pointers(k_down)
            p_up = compiler.pointers(k_up)
            for base in (f"{sec}/{norm_op}", f"{sec}/hc_inject", f"{sec}/hc_down", f"{sec}/hc_up"):
                _retire_overlap(kernels, launches, base, 1, mtp_cap)

            down_bind = dict(A=p_down["A"], Weight=p_down["W"], Output=partials_buf)
            up_bind = dict(
                Partials=partials_buf, W=p_up["W"], Normed=p_up["Normed"], Out=p_up["Out"]
            )
            emit_dyn(
                k_down,
                f"{sec}/hc_down/rows/1-16",
                down_bind,
                32,
                down_1_16,
                f"q4-hc-down-s4-bm8-bn32-st4-pad-{rank}-{k_in}",
            )
            emit_dyn(
                k_down,
                f"{sec}/hc_down/rows/17-32",
                down_bind,
                32,
                down_17_32,
                f"q4-hc-down-s4-bm16-bn32-st4-pad-{rank}-{k_in}",
            )
            emit_dyn(
                k_up,
                f"{sec}/hc_up/rows/1-16",
                up_bind,
                32,
                up_1_16,
                f"q4-hc-up-p4-bm8-bn32-{h}-{rank}",
            )
            emit_dyn(
                k_up,
                f"{sec}/hc_up/rows/17-32",
                up_bind,
                32,
                up_17_32,
                f"q4-hc-up-p4-bm16-bn32-{h}-{rank}",
            )

            if side == "pre":
                ni_bind = dict(
                    Residual=p_norm["Residual"],
                    Weight=p_norm["Weight"],
                    InjWeight=p_inj["Weight"],
                    NormedBF=norm_bf_buf,
                    InvRms=inv_rms_buf,
                    InjPartials=inj_p_buf,
                )
                emit_dyn(
                    k_norm,
                    f"{sec}/{norm_op}/rows/33-{mtp_cap}",
                    ni_bind,
                    mtp_cap,
                    prefill_norm_inj,
                    f"q4-hc-prefill-norm-inj-{h}",
                )
            else:
                ni_bind = dict(
                    Block=p_norm["Block"],
                    Residual=p_norm["Residual"],
                    Inject=p_norm["Inject"],
                    Weight=p_norm["Weight"],
                    InjWeight=p_inj["Weight"],
                    Output=p_norm["Output"],
                    NormedBF=norm_bf_buf,
                    InvRms=inv_rms_buf,
                    InjPartials=inj_p_buf,
                )
                emit_dyn(
                    k_norm,
                    f"{sec}/{norm_op}/rows/33-{mtp_cap}",
                    ni_bind,
                    mtp_cap,
                    prefill_comb_norm_inj,
                    f"q4-hc-prefill-comb-norm-inj-{h}",
                )
            emit_dyn(
                k_inj,
                f"{sec}/hc_inject/rows/33-{mtp_cap}",
                dict(Partials=inj_p_buf, C=p_inj["Output"]),
                mtp_cap,
                prefill_inj_red,
                "q4-hc-prefill-inj-red",
            )
            emit_dyn(
                k_down,
                f"{sec}/hc_down/rows/33-{mtp_cap}",
                dict(A=norm_bf_buf, W=p_down["W"], C=down_bf_buf),
                mtp_cap,
                partial(
                    hc_prefill.hc_down_fused_prefill.__wrapped__,
                    CAPACITY,
                    rank,
                    k_in,
                    block_m=64,
                    block_n=64,
                    threads=128,
                    streams=4,
                    dynamic_rows=True,
                    swizzle=8,
                ),
                f"q4-hc-prefill-down-bm64-bn64-sw8-{rank}-{k_in}",
            )
            emit_dyn(
                k_up,
                f"{sec}/hc_up/rows/33-{mtp_cap}",
                dict(
                    A=down_bf_buf,
                    W=p_up["W"],
                    Residual=p_norm["Residual"],
                    Weight=p_norm["Weight"],
                    InvRms=inv_rms_buf,
                    Out=p_up["Out"],
                ),
                mtp_cap,
                prefill_up_64,
                f"q4-hc-prefill-up-vec-bm64-pad-{h}-{rank}",
            )

        # Resize MtpLast* workspace buffers to 32 rows for batched MTP mixer!
        _ensure_workspace(data, package, compiler, "MtpLastResidual", "f16", [32, 4, h])
        _ensure_workspace(data, package, compiler, "MtpLastHcNorm", "f16", [32, 4, h])
        _ensure_workspace(data, package, compiler, "MtpLastHcDown", "f16", [32, rank])
        _ensure_workspace(data, package, compiler, "MtpLastHidden", "f16", [32, h])

        mn = kernels["qwen4_rows/mtp/mixer_norm"]
        md = kernels["qwen4_rows/mtp/mixer_down"]
        mu = kernels["qwen4_rows/mtp/mixer_up"]
        p_mn = compiler.pointers(mn)
        p_md = compiler.pointers(md)
        p_mu = compiler.pointers(mu)
        # Upgrade static M=1 base mixer_down / mixer_up (used by single-req mtp_head & segments.len()==1)
        k_md1, _ = _emit(
            compiler,
            work,
            md,
            md["name"],
            dict(A=p_md["A"], Weight=p_md["W"], Output=partials_buf),
            1,
            build=down_static_1,
            key=f"q4-hc-down-s4-static1-{rank}-{k_in}",
            symbolic=False,
        )
        k_mu1, _ = _emit(
            compiler,
            work,
            mu,
            mu["name"],
            dict(Partials=partials_buf, W=p_mu["W"], Normed=p_mu["Normed"], Out=p_mu["Out"]),
            1,
            build=up_static_1,
            key=f"q4-hc-up-p4-static1-{h}-{rank}",
            symbolic=False,
        )
        kernels[md["name"]] = k_md1
        kernels[mu["name"]] = k_mu1
        # Emit batched dynamic 2..32 mixer_norm / mixer_down / mixer_up
        emit_dyn(
            mn,
            "qwen4_rows/mtp/mixer_norm/rows/2-32",
            p_mn,
            32,
            partial(hc.hc_norm.__wrapped__, 32, h, streams=4, dtype="float16", dynamic_rows=True),
            f"q4-hc-norm-dyn32-{h}",
        )
        md_bind = dict(A=p_md["A"], Weight=p_md["W"], Output=partials_buf)
        mu_bind = dict(Partials=partials_buf, W=p_mu["W"], Normed=p_mu["Normed"], Out=p_mu["Out"])
        emit_dyn(
            md,
            "qwen4_rows/mtp/mixer_down/rows/2-16",
            md_bind,
            32,
            down_1_16,
            f"q4-hc-down-s4-bm8-bn32-st4-pad-{rank}-{k_in}",
        )
        emit_dyn(
            md,
            "qwen4_rows/mtp/mixer_down/rows/17-32",
            md_bind,
            32,
            down_17_32,
            f"q4-hc-down-s4-bm16-bn32-st4-pad-{rank}-{k_in}",
        )
        emit_dyn(
            mu,
            "qwen4_rows/mtp/mixer_up/rows/2-16",
            mu_bind,
            32,
            up_1_16,
            f"q4-hc-up-p4-bm8-bn32-{h}-{rank}",
        )
        emit_dyn(
            mu,
            "qwen4_rows/mtp/mixer_up/rows/17-32",
            mu_bind,
            32,
            up_17_32,
            f"q4-hc-up-p4-bm16-bn32-{h}-{rank}",
        )


def _publish_qsa_prefill(data, package, compiler, work, kernels, launches, text):
    from kernels.cuda.model import qsa, qsa_attention

    ctx = data["metadata"]["max_context"]
    qh = text["num_attention_heads"]
    limit = min(ctx, EXPANDED_CAPACITY)
    dense_limit = min(limit, 2048)

    _ensure_workspace(data, package, compiler, "QsaExpandedK", "f16", [2, limit, 256])
    _ensure_workspace(data, package, compiler, "QsaExpandedV", "f16", [2, limit, 256])

    b_expand = partial(qsa_attention.expand_prefill_kv, CAPACITY, ctx, limit)
    b_dense = partial(
        qsa_attention.dense_causal_qsa_attention,
        CAPACITY,
        ctx,
        expanded_capacity=limit,
        dense_limit=dense_limit,
        block_q=8,
        block_k=32,
        threads=128,
        dynamic_rows=True,
        fuse_gate=True,
        qk_f16=True,
        query_heads=qh,
    )
    b_sparse = partial(
        qsa_attention.sparse_attention_blockq_fused_gate,
        CAPACITY,
        ctx,
        expanded_capacity=limit,
        block_q=8,
        block_k=32,
        threads=128,
        min_position=dense_limit,
        dynamic_rows=True,
        qk_f16=True,
        query_heads=qh,
        pipelined=True,
    )
    b_fallback = partial(
        qsa_attention.sparse_attention.__wrapped__,
        CAPACITY,
        ctx,
        splits=8,
        packed=True,
        block_size=32,
        threads=128,
        single_buffer=True,
        split_size=256,
        dynamic_rows=True,
        skip_empty=True,
        async_scales=True,
        vector_dequant=True,
        explicit_barriers=True,
        min_extent=limit + 1,
        query_heads=qh,
    )
    b_merge = partial(
        qsa.sparse_merge.__wrapped__,
        CAPACITY,
        splits=8,
        dynamic_rows=True,
        split_size=256,
        skip_below_limit=limit,
        query_heads=qh,
    )
    b_scores_fast = partial(
        qsa.index_scores.__wrapped__,
        CAPACITY,
        ctx,
        dynamic_rows=True,
        stripes=32,
        query_major=True,
        query_tile=8,
        key_tile=128,
    )

    for layer, kind in enumerate(text["layer_types"]):
        if kind != "full_attention":
            continue
        sec = f"qwen4_rows/layer{layer}/private"
        for op, build, key, passes in (
            ("expand_kv", b_expand, f"q4-qsa-expand-{ctx}-{limit}", None),
            ("dense_attn", b_dense, f"q4-qsa-dense-bq8-qk16-h{qh}-{ctx}-{limit}", None),
            ("sparse_blockq", b_sparse, f"q4-qsa-sparse-bq8-bk32-h{qh}-{ctx}-{limit}", None),
            ("sparse_attn", b_fallback, f"q4-qsa-fallback-h{qh}-{ctx}-{limit}", _QSA_PASSES),
            ("sparse_merge", b_merge, f"q4-qsa-merge-h{qh}-{limit}", None),
        ):
            name = f"{sec}/{op}"
            old = kernels[name]
            ops_bind = compiler.pointers(old)
            k, dyn = _emit(
                compiler,
                work,
                old,
                name,
                ops_bind,
                CAPACITY,
                build=build,
                key=key,
                symbolic=True,
                pass_configs=passes,
            )
            kernels[name] = k
            launches[name] = dyn
            _register_indirect(
                data,
                compiler,
                work,
                kernels,
                launches,
                name,
                k,
                dyn,
                ops_bind,
                build,
                f"ind-{key}",
                cap=CAPACITY,
                symbolic=True,
                pass_configs=passes,
            )

        # Fast prefill indexer scores for M=33..4096
        idx_name = f"{sec}/index_scores"
        old_idx = kernels[idx_name]
        idx_bind = compiler.pointers(old_idx)
        vname = f"{idx_name}/rows/33-{CAPACITY}"
        k, dyn = _emit(
            compiler,
            work,
            old_idx,
            vname,
            idx_bind,
            CAPACITY,
            build=b_scores_fast,
            key=f"q4-qsa-idx-scores-s32-q8-k128-{ctx}",
            symbolic=True,
        )
        kernels[vname] = k
        launches[vname] = dyn
        _register_indirect(
            data,
            compiler,
            work,
            kernels,
            launches,
            vname,
            k,
            dyn,
            idx_bind,
            b_scores_fast,
            f"ind-q4-qsa-idx-scores-s32-q8-k128-{ctx}",
            cap=CAPACITY,
            symbolic=True,
        )

    # Also speed up MTP prefill warm index_scores (M=33..mtp_cap)
    if "qwen4_rows/mtp/index_scores" in kernels:
        mtp_idx = kernels["qwen4_rows/mtp/index_scores"]
        mtp_idx_bind = compiler.pointers(mtp_idx)
        mtp_cap = data["metadata"]["mtp"]["warm_plans"][0]["tokens"]
        b_mtp_scores = partial(
            qsa.index_scores.__wrapped__,
            mtp_cap,
            ctx,
            dynamic_rows=True,
            stripes=32,
            query_major=True,
            query_tile=8,
            key_tile=128,
        )
        mvname = f"{mtp_idx['name']}/rows/33-{mtp_cap}"
        mk, mdyn = _emit(
            compiler,
            work,
            mtp_idx,
            mvname,
            mtp_idx_bind,
            mtp_cap,
            build=b_mtp_scores,
            key=f"q4-mtp-idx-scores-s32-q8-k128-{mtp_cap}-{ctx}",
            symbolic=True,
        )
        kernels[mvname] = mk
        launches[mvname] = mdyn
        _register_indirect(
            data,
            compiler,
            work,
            kernels,
            launches,
            mvname,
            mk,
            mdyn,
            mtp_idx_bind,
            b_mtp_scores,
            f"ind-q4-mtp-idx-scores-s32-q8-k128-{mtp_cap}-{ctx}",
            cap=mtp_cap,
            symbolic=True,
        )

    # Also speed up MTP warm sparse attention (M=17..mtp_cap) using expanded FP16 KV + block_q=8 TC!
    if "qwen4_rows/mtp/sparse_attn" in kernels and "qwen4_rows/mtp/sparse_merge" in kernels:
        mtp_cap = data["metadata"]["mtp"]["warm_plans"][0]["tokens"]
        msa = kernels["qwen4_rows/mtp/sparse_attn"]
        msm = kernels["qwen4_rows/mtp/sparse_merge"]
        psa = compiler.pointers(msa)
        psm = compiler.pointers(msm)
        b_mtp_expand = partial(qsa_attention.expand_prefill_kv, mtp_cap, ctx, limit)
        b_mtp_dense = partial(
            qsa_attention.dense_causal_qsa_attention,
            mtp_cap,
            ctx,
            expanded_capacity=limit,
            dense_limit=dense_limit,
            block_q=8,
            block_k=32,
            threads=128,
            dynamic_rows=True,
            fuse_gate=True,
            qk_f16=True,
            query_heads=qh,
        )
        b_mtp_sparse = partial(
            qsa_attention.sparse_attention_blockq_fused_gate,
            mtp_cap,
            ctx,
            expanded_capacity=limit,
            block_q=8,
            block_k=32,
            threads=128,
            min_position=dense_limit,
            dynamic_rows=True,
            qk_f16=True,
            query_heads=qh,
            pipelined=True,
        )
        b_mtp_fallback = partial(
            qsa_attention.sparse_attention.__wrapped__,
            mtp_cap,
            ctx,
            splits=8,
            packed=True,
            block_size=32,
            threads=128,
            single_buffer=True,
            split_size=256,
            dynamic_rows=True,
            skip_empty=True,
            async_scales=True,
            vector_dequant=True,
            explicit_barriers=True,
            min_extent=limit + 1,
            query_heads=qh,
        )
        b_mtp_merge = partial(
            qsa.sparse_merge.__wrapped__,
            mtp_cap,
            splits=8,
            dynamic_rows=True,
            split_size=256,
            skip_below_limit=limit,
            query_heads=qh,
        )
        exp_k = dict(kind="buffer", name="QsaExpandedK")
        exp_v = dict(kind="buffer", name="QsaExpandedV")
        cbase = f"qwen4_rows/mtp/sparse_attn/choice/17-{mtp_cap}/1"
        for idx, (cbind, cbuild, ckey, cpass) in enumerate(
            (
                (
                    dict(
                        K=psa["K"],
                        V=psa["V"],
                        KS=psa["KS"],
                        VS=psa["VS"],
                        Position=psa["Position"],
                        ExpandedK=exp_k,
                        ExpandedV=exp_v,
                    ),
                    b_mtp_expand,
                    f"q4-mtp-qsa-expand-{mtp_cap}-{ctx}-{limit}",
                    None,
                ),
                (
                    dict(
                        Query=psa["Query"],
                        ExpandedK=exp_k,
                        ExpandedV=exp_v,
                        Position=psa["Position"],
                        Gate=psm["Gate"],
                        Output=psm["Output"],
                    ),
                    b_mtp_dense,
                    f"q4-mtp-qsa-dense-bq8-qk16-h{qh}-{mtp_cap}-{ctx}-{limit}",
                    None,
                ),
                (
                    dict(
                        Query=psa["Query"],
                        ExpandedK=exp_k,
                        ExpandedV=exp_v,
                        Selected=psa["Selected"],
                        Position=psa["Position"],
                        Gate=psm["Gate"],
                        Output=psm["Output"],
                    ),
                    b_mtp_sparse,
                    f"q4-mtp-qsa-sparse-bq8-bk32-h{qh}-{mtp_cap}-{ctx}-{limit}",
                    None,
                ),
                (
                    psa,
                    b_mtp_fallback,
                    f"q4-mtp-qsa-fallback-h{qh}-{mtp_cap}-{ctx}-{limit}",
                    _QSA_PASSES,
                ),
            )
        ):
            cname = f"{cbase}/k{idx}"
            ck, cdyn = _emit(
                compiler,
                work,
                msa,
                cname,
                cbind,
                mtp_cap,
                build=cbuild,
                key=ckey,
                symbolic=True,
                pass_configs=cpass,
            )
            kernels[cname] = ck
            launches[cname] = cdyn
            _register_indirect(
                data,
                compiler,
                work,
                kernels,
                launches,
                cname,
                ck,
                cdyn,
                cbind,
                cbuild,
                f"ind-{ckey}",
                cap=mtp_cap,
                symbolic=True,
                pass_configs=cpass,
            )
        mname = f"qwen4_rows/mtp/sparse_merge/rows/17-{mtp_cap}"
        mk, mdyn = _emit(
            compiler,
            work,
            msm,
            mname,
            psm,
            mtp_cap,
            build=b_mtp_merge,
            key=f"q4-mtp-qsa-merge-h{qh}-{mtp_cap}-{limit}",
            symbolic=True,
        )
        kernels[mname] = mk
        launches[mname] = mdyn
        _register_indirect(
            data,
            compiler,
            work,
            kernels,
            launches,
            mname,
            mk,
            mdyn,
            psm,
            b_mtp_merge,
            f"ind-q4-mtp-qsa-merge-h{qh}-{mtp_cap}-{limit}",
            cap=mtp_cap,
            symbolic=True,
        )


def _publish_gdn_prefill(data, package, compiler, work, kernels, launches, text):
    from kernels.cuda.model.gdn_chunk import gdn_chunk_fused, prepare_precise_f16, recurrent_fast
    from kernels.cuda.model.gdn_sequence import _gdn_sequence

    hk = text["linear_num_key_heads"]
    hv = text["linear_num_value_heads"]
    chunk = 32
    skip_tpl = _find_skip_template(kernels)

    ws = {
        "L": _ensure_workspace(data, package, compiler, "GdnFastL16", "f16", [hv, CAPACITY, chunk]),
        "D": _ensure_workspace(data, package, compiler, "GdnFastD16", "f16", [hv, CAPACITY, chunk]),
        "GP": _ensure_workspace(data, package, compiler, "GdnFastGP", "f32", [hv, CAPACITY, 2]),
    }

    b_seq = partial(
        _gdn_sequence,
        CAPACITY,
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
    b_fused = partial(gdn_chunk_fused, CAPACITY, HK=hk, HV=hv, C=16, BV=64, dynamic_rows=True)
    b_prep = partial(prepare_precise_f16, CAPACITY, HK=hk, HV=hv, C=chunk, dynamic_rows=True)
    b_rec = partial(recurrent_fast, CAPACITY, HK=hk, HV=hv, C=chunk, BV=64, dynamic_rows=True)

    for layer, kind in enumerate(text["layer_types"]):
        if kind != "linear_attention":
            continue
        sec = f"qwen4_rows/layer{layer}/private"
        k_prep = kernels[f"{sec}/recurrent_prepare"]
        k_chunk = kernels[f"{sec}/recurrent_chunk"]
        p_prep = compiler.pointers(k_prep)
        p_chunk = compiler.pointers(k_chunk)

        # Skip prepare for M=1..127; run prepare_precise_f16 for M=128..4096
        skip_name = f"{sec}/recurrent_prepare/skip/1-127"
        kernels[skip_name] = dict(skip_tpl, name=skip_name)

        prep_name = f"{sec}/recurrent_prepare/rows/128-{CAPACITY}"
        prep_bind = {
            "Q": p_prep["Q"],
            "K": p_prep["K"],
            "G": p_prep["G"],
            "Beta": p_prep["Beta"],
            **ws,
        }
        k, dyn = _emit(
            compiler,
            work,
            k_prep,
            prep_name,
            prep_bind,
            CAPACITY,
            build=b_prep,
            key=f"q4-gdn-prep-f16-c{chunk}-{hk}-{hv}",
            symbolic=True,
        )
        kernels[prep_name] = k
        launches[prep_name] = dyn

        # Chunk recurrence: 1..63 register seq, 64..127 fused C=16, 128..4096 recurrent_fast C=32
        base_rec = {
            "Q": p_prep["Q"],
            "K": p_prep["K"],
            "V": p_prep["V"],
            "G": p_prep["G"],
            "Beta": p_prep["Beta"],
            "State": p_chunk["State"],
            "Out": p_chunk["Out"],
        }
        k_s, d_s = _emit(
            compiler,
            work,
            k_chunk,
            f"{sec}/recurrent_chunk/rows/1-63",
            base_rec,
            CAPACITY,
            build=b_seq,
            key=f"causal-gdn-q4-reg-{CAPACITY}-{hk}-{hv}",
            symbolic=True,
        )
        kernels[k_s["name"]] = k_s
        launches[k_s["name"]] = d_s
        _register_indirect(
            data,
            compiler,
            work,
            kernels,
            launches,
            k_s["name"],
            k_s,
            d_s,
            base_rec,
            b_seq,
            f"causal-gdn-ind-q4-reg-{CAPACITY}-{hk}-{hv}",
            cap=CAPACITY,
            symbolic=True,
        )

        k_f, d_f = _emit(
            compiler,
            work,
            k_chunk,
            f"{sec}/recurrent_chunk/rows/64-127",
            base_rec,
            CAPACITY,
            build=b_fused,
            key=f"q4-gdn-fused-c16-bv64-{hk}-{hv}",
            symbolic=True,
        )
        kernels[k_f["name"]] = k_f
        launches[k_f["name"]] = d_f
        _register_indirect(
            data,
            compiler,
            work,
            kernels,
            launches,
            k_f["name"],
            k_f,
            d_f,
            base_rec,
            b_fused,
            f"ind-q4-gdn-fused-c16-bv64-{hk}-{hv}",
            cap=CAPACITY,
            symbolic=True,
        )

        rec_bind = {
            "Q": p_prep["Q"],
            "K": p_prep["K"],
            "V": p_prep["V"],
            "Beta": p_prep["Beta"],
            **ws,
            "State": p_chunk["State"],
            "Out": p_chunk["Out"],
        }
        k_r, d_r = _emit(
            compiler,
            work,
            k_chunk,
            f"{sec}/recurrent_chunk/rows/128-{CAPACITY}",
            rec_bind,
            CAPACITY,
            build=b_rec,
            key=f"q4-gdn-rec-fast-c{chunk}-bv64-{hk}-{hv}",
            symbolic=True,
        )
        kernels[k_r["name"]] = k_r
        launches[k_r["name"]] = d_r
        _register_indirect(
            data,
            compiler,
            work,
            kernels,
            launches,
            k_r["name"],
            k_r,
            d_r,
            rec_bind,
            b_rec,
            f"ind-q4-gdn-rec-fast-c{chunk}-bv64-{hk}-{hv}",
            cap=CAPACITY,
            symbolic=True,
        )


def _publish_moe_and_w8(data, package, compiler, work, kernels, launches, text):
    from kernels.cuda.model import e8p_prefill, hyperconnection as hc, moe, rotation_a8
    from orinfer_build.tuning.expert_tuning import EXACT_EXPERT_PASSES

    h = text["hidden_size"]
    f = text["moe_intermediate_size"]
    e = text["num_experts"]
    top = text["num_experts_per_tok"]
    layers = len(text["layer_types"])
    skip_tpl = _find_skip_template(kernels)
    cold_cap = compiler.buffers["MoeColdTileExpert"]["shape"][0]
    tile_cap = compiler.buffers["MoeTileExpert"]["shape"][0]

    def add_skip(base, lo, hi):
        _retire_overlap(kernels, launches, base, lo, hi)
        sname = f"{base}/skip/{lo}-{hi}"
        kernels[sname] = dict(skip_tpl, name=sname)

    def emit_v(old, name, bindings, cap, build, key, *, multiplier=1, pass_configs=None):
        k, dyn = _emit(
            compiler,
            work,
            old,
            name,
            bindings,
            cap,
            build=build,
            key=key,
            symbolic=True,
            multiplier=multiplier,
            pass_configs=pass_configs,
        )
        kernels[name] = k
        launches[name] = dyn

    # Shared factories
    b_route_32 = partial(
        moe.route_metadata.__wrapped__, 32, E=e, top_k=top, block_m=8, dynamic_rows=True
    )
    b_dp_128 = partial(e8p_prefill.dispatch_planes_fused, 128, h, e, top)
    b_rp512_128 = partial(
        rotation_a8.rotate_pack_swiglu_k512_warp.__wrapped__,
        128 * top,
        f,
        dynamic_rows=True,
        rows_per_cta=4,
    )
    b_shared_gu_32 = partial(
        hc.w8_pair_fused.__wrapped__, 32, f, f, h, shared_output=True, dynamic_rows=True
    )
    b_up_dec_32 = partial(
        e8p_prefill.e8p_q4_unfolded_grouped.__wrapped__,
        32 * top,
        e,
        tile_cap,
        2 * f,
        h,
        block_m=8,
        minimum_blocks=1,
        dynamic_rows=True,
    )
    b_dn_dec_32 = partial(
        e8p_prefill.e8p_down_kcached.__wrapped__,
        32 * top,
        e,
        tile_cap,
        h,
        f,
        n_mult=2,
        minimum_blocks=1,
        dynamic_rows=True,
        codec="e8p_q4",
        block_m=8,
        unfolded=True,
    )
    b_comb_hc_norm_32 = partial(
        hc.moe_combine_hc_norm_4m.__wrapped__,
        32,
        H=h,
        top_k=top,
        streams=4,
        dynamic_rows=True,
    )

    sections = [(f"qwen4_rows/layer{i}/post", CAPACITY, i) for i in range(layers)]
    if "qwen4_rows/mtp/post/combine" in kernels:
        sections.append(
            ("qwen4_rows/mtp/post", data["metadata"]["mtp"]["warm_plans"][0]["tokens"], -1)
        )

    for sec, cap, layer_idx in sections:
        # 1. Fuse mlp_quant + mlp_rotate -> fused_quant_rot2048_a8 (1..cap)
        kq = kernels[f"{sec}/mlp_quant"]
        kr = kernels[f"{sec}/mlp_rotate"]
        pq = compiler.pointers(kq)
        pr = compiler.pointers(kr)
        _retire_overlap(kernels, launches, f"{sec}/mlp_quant", 1, cap)
        emit_v(
            kq,
            f"{sec}/mlp_quant/rows/1-{cap}",
            dict(
                X=pq["X"],
                Signs=pr["Signs"],
                QPlain=pq["Q"],
                SPlain=pq["S"],
                QRot=pr["Q"],
                SRot=pr["S"],
            ),
            cap,
            partial(rotation_a8.fused_quant_rot2048_a8.__wrapped__, cap, dynamic_rows=True),
            f"q4-fqr2048-{cap}",
        )
        add_skip(f"{sec}/mlp_rotate", 1, cap)

        # 2. Decode route_metadata (1..32, BM=8) + prefill smem histogram (256..cap)
        khl = kernels[f"{sec}/histogram_local"]
        koff = kernels[f"{sec}/offsets"]
        ktil = kernels[f"{sec}/tiles"]
        phl = compiler.pointers(khl)
        poff = compiler.pointers(koff)
        ptil = compiler.pointers(ktil)
        _retire_overlap(kernels, launches, f"{sec}/histogram_local", 1, cap)
        emit_v(
            khl,
            f"{sec}/histogram_local/rows/1-32",
            dict(
                IDs=phl["IDs"],
                Counts=poff["Counts"],
                RelativeSlot=phl["Slots"],
                RowOffsets=poff["RowOffsets"],
                TileOffsets=poff["TileOffsets"],
                TileCount=poff["TileCount"],
                TileExpert=ptil["TileExpert"],
                TileRow=ptil["TileRow"],
            ),
            32,
            b_route_32,
            f"q4-route-meta-32-{e}-{top}-bm8",
        )
        emit_v(
            khl,
            f"{sec}/histogram_local/rows/256-{cap}",
            phl,
            cap,
            partial(
                moe.expert_histogram_local_smem.__wrapped__, cap, e, top, 1024, dynamic_rows=True
            ),
            f"q4-hist-smem-{cap}-{e}-{top}",
        )
        add_skip(f"{sec}/histogram_offsets", 1, 32)
        add_skip(f"{sec}/histogram_finish", 1, 32)
        # Narrow offsets/rows/1-128 and tiles/rows/1-128 -> 33-128 before skipping 1-32
        for role in ("offsets", "tiles"):
            old128 = f"{sec}/{role}/rows/1-128"
            new128 = f"{sec}/{role}/rows/33-128"
            if old128 in kernels:
                k_mv = dict(kernels.pop(old128), name=new128)
                kernels[new128] = k_mv
                if old128 in launches:
                    launches[new128] = dict(launches.pop(old128), name=new128)
            add_skip(f"{sec}/{role}", 1, 32)

        # 3. Fuse dispatch + expert_up_planes on 1..128 (all decode/verify + small prefill)
        kd = kernels[f"{sec}/dispatch"]
        kup = kernels[f"{sec}/expert_up_planes"]
        pd = compiler.pointers(kd)
        pup = compiler.pointers(kup)
        _retire_overlap(kernels, launches, f"{sec}/dispatch", 1, 128)
        emit_v(
            kd,
            f"{sec}/dispatch/rows/1-128",
            dict(
                A=pd["A"],
                Scale=pd["Scale"],
                IDs=pd["IDs"],
                RelativeSlot=pd["RelativeSlot"],
                RowOffsets=pd["RowOffsets"],
                Low=pup["Low"],
                High=pup["High"],
                Sum=pup["Sum"],
                DS=pd["DS"],
                SlotMap=pd["SlotMap"],
            ),
            128,
            b_dp_128,
            f"q4-dispatch-planes-128-{h}-{e}-{top}",
        )
        add_skip(f"{sec}/expert_up_planes", 1, 128)

        # 4. Fuse expert_rotate + expert_down_planes on 1..128
        ker = kernels[f"{sec}/expert_rotate"]
        kdp = kernels[f"{sec}/expert_down_planes"]
        per = compiler.pointers(ker)
        pdp = compiler.pointers(kdp)
        _retire_overlap(kernels, launches, f"{sec}/expert_rotate", 1, 128)
        emit_v(
            ker,
            f"{sec}/expert_rotate/rows/1-128",
            dict(
                X=per["X"],
                Signs=per["Signs"],
                S=per["S"],
                Low=pdp["Low"],
                High=pdp["High"],
                Sum=pdp["Sum"],
            ),
            128,
            b_rp512_128,
            f"q4-rot-pack-k512-128-{top}",
            multiplier=top,
        )
        add_skip(f"{sec}/expert_down_planes", 1, 128)
        if cap > 128:
            _retire_overlap(kernels, launches, f"{sec}/expert_rotate", 129, cap)
            emit_v(
                ker,
                f"{sec}/expert_rotate/rows/129-{cap}",
                per,
                cap,
                partial(
                    rotation_a8.rotate_swiglu_k512_warp.__wrapped__,
                    cap * top,
                    f,
                    dynamic_rows=True,
                    rows_per_cta=4,
                ),
                f"q4-rot-swiglu-warp4-k{f}-{cap}-{top}",
                multiplier=top,
                pass_configs={"tl.disable_thread_storage_sync": True},
            )

        # 5. Decode/verify 1..32 unfolded BM=8 E8P-Q4 experts + narrow 6-128 -> 33-128
        for role, b_dec, dec_key in (
            ("expert_up", b_up_dec_32, f"q4-up-dec-u8-mb1-32-{e}-{top}-{2 * f}-{h}"),
            ("expert_down", b_dn_dec_32, f"q4-dn-dec-kc8-u-nm2-mb1-32-{e}-{top}-{h}-{f}"),
        ):
            k6 = kernels[f"{sec}/{role}/rows/6-128"]
            p6 = compiler.pointers(k6)
            old6 = f"{sec}/{role}/rows/6-128"
            new33 = f"{sec}/{role}/rows/33-128"
            kernels[new33] = dict(kernels.pop(old6), name=new33)
            if old6 in launches:
                launches[new33] = dict(launches.pop(old6), name=new33)
            _retire_overlap(kernels, launches, f"{sec}/{role}", 1, 32)
            emit_v(
                k6,
                f"{sec}/{role}/rows/1-32",
                p6,
                32,
                b_dec,
                dec_key,
                multiplier=top,
                pass_configs=EXACT_EXPERT_PASSES,
            )

        # 5b. Upgrade expert_down_cold -> unfolded e8p_down_kcached q4
        kdc = kernels[f"{sec}/expert_down_cold"]
        emit_v(
            kdc,
            kdc["name"],
            compiler.pointers(kdc),
            cap,
            partial(
                e8p_prefill.e8p_down_kcached.__wrapped__,
                cap * top,
                e,
                cold_cap,
                h,
                f,
                n_mult=4,
                minimum_blocks=2,
                dynamic_rows=True,
                codec="e8p_q4",
                block_m=32,
                unfolded=True,
            ),
            f"q4-dn-cold-kc4-u-mb2-{cap}-{e}-{top}-{h}-{f}",
            multiplier=top,
            pass_configs=EXACT_EXPERT_PASSES,
        )

        # 6. Fuse combine + hc_combine (+ next-layer pre/hc_norm on layers 1..38 for 1..cap!)
        kc = kernels[f"{sec}/combine"]
        khc = kernels[f"{sec}/hc_combine"]
        pc = compiler.pointers(kc)
        phc = compiler.pointers(khc)
        _retire_overlap(kernels, launches, f"{sec}/combine", 1, cap)
        if 1 <= layer_idx <= layers - 2:
            next_norm_name = f"qwen4_rows/layer{layer_idx + 1}/pre/hc_norm"
            next_inj_name = f"qwen4_rows/layer{layer_idx + 1}/pre/hc_inject"
            kn_next = kernels[next_norm_name]
            ki_next = kernels[next_inj_name]
            pn_next = compiler.pointers(kn_next)
            pi_next = compiler.pointers(ki_next)
            emit_v(
                kc,
                f"{sec}/combine/rows/1-32",
                dict(
                    Expert=pc["Expert"],
                    SlotMap=pc["SlotMap"],
                    Prob=pc["Prob"],
                    Shared=pc["Shared"],
                    SharedGate=pc["SharedGate"],
                    Residual=phc["Hidden"],
                    Inject=phc["Inject"],
                    Weight=pn_next["Weight"],
                    Output=phc["Hidden"],
                    Normed=pn_next["Normed"],
                ),
                32,
                b_comb_hc_norm_32,
                f"q4-moe-combine-hc-norm-4m-32-{h}-{top}",
                pass_configs={"tl.disable_thread_storage_sync": True},
            )
            add_skip(next_norm_name, 1, 32)
            from kernels.cuda.model import hc_prefill

            emit_v(
                kc,
                f"{sec}/combine/rows/33-{cap}",
                dict(
                    Expert=pc["Expert"],
                    SlotMap=pc["SlotMap"],
                    Prob=pc["Prob"],
                    Shared=pc["Shared"],
                    SharedGate=pc["SharedGate"],
                    Residual=phc["Hidden"],
                    Inject=phc["Inject"],
                    Weight=pn_next["Weight"],
                    InjWeight=pi_next["Weight"],
                    Output=phc["Hidden"],
                    NormedBF=dict(kind="buffer", name="HcNormBF"),
                    InvRms=dict(kind="buffer", name="HcInvRms"),
                    InjPartials=dict(kind="buffer", name="HcInjPartials"),
                ),
                cap,
                partial(
                    hc_prefill.moe_combine_hc_norm_inject_prefill_vec.__wrapped__,
                    cap,
                    H=h,
                    top_k=top,
                    streams=4,
                    dynamic_rows=True,
                ),
                f"q4-moe-combine-hc-norm-inj-prefill-{cap}-{h}-{top}",
                pass_configs={"tl.disable_thread_storage_sync": True},
            )
            _retire_overlap(kernels, launches, next_norm_name, 33, cap)
            add_skip(next_norm_name, 33, cap)
        else:
            emit_v(
                kc,
                f"{sec}/combine/rows/1-{cap}",
                dict(
                    Expert=pc["Expert"],
                    SlotMap=pc["SlotMap"],
                    Prob=pc["Prob"],
                    Shared=pc["Shared"],
                    SharedGate=pc["SharedGate"],
                    Hidden=phc["Hidden"],
                    Inject=phc["Inject"],
                ),
                cap,
                partial(
                    hc.moe_combine_hc_vec4.__wrapped__,
                    cap,
                    H=h,
                    top_k=top,
                    streams=4,
                    dynamic_rows=True,
                ),
                f"q4-moe-combine-hc-vec4-{cap}-{h}-{top}",
            )
        add_skip(f"{sec}/hc_combine", 1, cap)

        # 7. Fuse shared_gate + shared_up on 1..32 (zero duplicate weights!)
        ksg = kernels[f"{sec}/shared_gate"]
        ksu = kernels[f"{sec}/shared_up"]
        psg = compiler.pointers(ksg)
        psu = compiler.pointers(ksu)
        _retire_overlap(kernels, launches, f"{sec}/shared_gate", 1, 32)
        emit_v(
            ksg,
            f"{sec}/shared_gate/rows/1-32",
            dict(
                A=psg["A"],
                AS=psg["TokenScale"],
                W0=psg["Weight"],
                WS0=psg["WeightScale"],
                W1=psu["Weight"],
                WS1=psu["WeightScale"],
                Out=dict(kind="buffer", name=psg["Output"]["name"]),
            ),
            32,
            b_shared_gu_32,
            f"q4-w8-shared-gu-32-{f}-{h}",
        )
        add_skip(f"{sec}/shared_up", 1, 32)

    # 8. Split QSA pre/{k,v,idx_qk} 1..32 -> 1..8 (DP4A qsa_kvi_fused) + 9..32 (INT8 TC 16x64x128)
    from kernels.cuda.model.int8_projection import int8_projection

    qsa_pre_sections = [
        (f"qwen4_rows/layer{i}/pre", CAPACITY)
        for i, kind in enumerate(text["layer_types"])
        if kind == "full_attention"
    ]
    if "qwen4_rows/mtp/pre/k/rows/1-32" in kernels:
        qsa_pre_sections.append(
            ("qwen4_rows/mtp/pre", data["metadata"]["mtp"]["warm_plans"][0]["tokens"])
        )
    for psec, pcap in qsa_pre_sections:
        old_k32 = f"{psec}/k/rows/1-32"
        if old_k32 not in kernels:
            continue
        new_k8 = f"{psec}/k/rows/1-8"
        kernels[new_k8] = dict(kernels.pop(old_k32), name=new_k8)
        if old_k32 in launches:
            launches[new_k8] = dict(launches.pop(old_k32), name=new_k8)
        for skip_role in ("v", "idx_qk"):
            old_s = f"{psec}/{skip_role}/skip/1-32"
            if old_s in kernels:
                new_s = f"{psec}/{skip_role}/skip/1-8"
                kernels[new_s] = dict(kernels.pop(old_s), name=new_s)
        for role in ("k", "v", "idx_qk"):
            base_k = kernels[f"{psec}/{role}"]
            pb = compiler.pointers(base_k)
            n_dim = compiler.buffers[pb["Weight"]["name"]]["shape"][0]
            for rng, kbm in (("9-16", 16), ("17-32", 32)):
                emit_v(
                    base_k,
                    f"{psec}/{role}/rows/{rng}",
                    pb,
                    pcap,
                    partial(
                        int8_projection.__wrapped__,
                        pcap,
                        n_dim,
                        h,
                        block_m=kbm,
                        block_n=64,
                        block_k=128,
                        stages=2,
                        dynamic_rows=True,
                    ),
                    f"q4-qsa-kvi-tc-m{kbm}-n64-k128-s2-{pcap}-{n_dim}-{h}",
                )


def _resize_buffer(data, package, compiler, name, shape):
    shape = list(shape)
    if name in compiler.buffers:
        compiler.buffers[name]["shape"] = shape
    for buf in data["metadata"]["buffers"]:
        if buf["name"] == name:
            buf["shape"] = shape
    for buf in package["buffer_contracts"]:
        if buf["name"] == name:
            buf["shape"] = shape


def _upgrade_verify_capacity(data, package, compiler, work, kernels, launches, text, *, verify=24):
    import hashlib
    from types import SimpleNamespace

    from kernels.cuda.model import (
        causal_rows,
        flash_control,
        flash_mtp,
        gdn_deferred,
        ple,
        qsa,
        qsa_attention,
        qsa_selection,
        qwen4,
        speculation,
        speculative_factors,
    )
    from kernels.cuda.model.gdn_sequence import _gdn_sequence, gdn_commit, gdn_commit_controlled
    from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep
    from kernels.cuda.operators.op09_gdn_gates import _compile_gates
    from kernels.cuda.operators.op17_gdn_gated_norm import _compile_gated_norm
    from orinfer_build.compiler.compile import instantiate as invoke
    from orinfer_build.compiler.private_rows import PrivateRows, wrap_private
    from orinfer_build.models.qwen35.causal_parallel import symbolic_rows
    from orinfer_build.models.qwen4.causal_parallel import OFFSET, TABLE
    from orinfer_build.models.qwen4.parallel import LANES, ROW_BUFFERS, SCRATCH, state_role

    mtp = data["metadata"].get("mtp")
    if not mtp or not mtp.get("verification_plans"):
        return
    cur_verify = mtp["verification_plans"][0]["tokens"]
    if cur_verify >= verify:
        return

    h = text["hidden_size"]
    hc_w = 4 * h
    vocab = text["vocab_size"]
    hk = text["linear_num_key_heads"]
    hv = text["linear_num_value_heads"]
    qh = text["num_attention_heads"]
    qkv = (2 * hk + hv) * 128
    ctx = data["metadata"]["max_context"]
    layer_types = text["layer_types"]
    layers = len(layer_types)

    # 1. Resize verification sequence/workspace buffers and update metadata contracts.
    _resize_buffer(data, package, compiler, "VerificationLogits", [verify, vocab])
    _resize_buffer(data, package, compiler, "VerificationTokens", [verify])
    _resize_buffer(data, package, compiler, "VerificationStatus", [verify])
    _resize_buffer(data, package, compiler, "PleHistoryPrefix", [verify, 9, hc_w])
    _resize_buffer(data, package, compiler, "VerifyIndexScores", [ctx // 4 * verify])
    kv_meta = data["metadata"].get("kv_cache")
    if kv_meta and "VerifyIndexScores" in kv_meta.get("prefill_workspace", {}):
        kv_meta["prefill_workspace"]["VerifyIndexScores"] = verify
    for layer, kind in enumerate(layer_types):
        if kind == "linear_attention":
            _resize_buffer(data, package, compiler, f"L{layer}_HistoryPrefixes", [verify, 3, qkv])
            _resize_buffer(data, package, compiler, f"L{layer}_VerifyK", [hk, verify, 128])
            _resize_buffer(data, package, compiler, f"L{layer}_VerifyG", [verify, hv])
            _resize_buffer(data, package, compiler, f"L{layer}_VerifyUpdate", [verify, hv, 128])
        else:
            _resize_buffer(data, package, compiler, f"L{layer}_PendingPrefix", [verify, 4, 128])
    mtp["verification_plans"][0]["tokens"] = verify

    # Update indirect VerificationLogits packet copy capacity from cur_verify -> verify.
    vcopy = "qwen_rows/packet_copy/HeadLogits/VerificationLogits"
    if vcopy in launches and vcopy in kernels:
        launches[vcopy]["capacity"] = verify
        kcopy = kernels[vcopy]
        if kcopy["grid"][0] % cur_verify == 0:
            kcopy["grid"][0] = (kcopy["grid"][0] // cur_verify) * verify
        for arg in kcopy["args"]:
            if arg.get("kind") == "i32" and arg.get("value") == cur_verify:
                arg["value"] = verify

    def reemit_verify(name, build, key, *, symbolic=True, pass_configs=None, drop_bindings=()):
        old = kernels[name]
        ops_bind = {k: v for k, v in compiler.pointers(old).items() if k not in drop_bindings}
        k, dyn = _emit(
            compiler,
            work,
            old,
            name,
            ops_bind,
            verify,
            build=build,
            key=key,
            symbolic=symbolic,
            pass_configs=pass_configs,
        )
        kernels[name] = k
        launches[name] = dyn
        _register_indirect(
            data,
            compiler,
            work,
            kernels,
            launches,
            name,
            k,
            dyn,
            ops_bind,
            build,
            f"ind-{key}",
            cap=verify,
            symbolic=symbolic,
            pass_configs=pass_configs,
        )

    # 2. Re-emit single-sequence verify/* and restore/* kernels for cap=verify.
    b_ple_prefix = partial(invoke, flash_mtp.history_prefix, verify, hc_w, 9, dynamic_rows=True)
    b_ple_conv = partial(
        invoke, ple.ple_conv, verify, hc_w, taps=4, dilation=3, dtype="float16", dynamic_rows=True
    )
    b_ple_hist = partial(
        invoke, ple.ple_history, verify, hc_w, history=9, dtype="float16", dynamic_rows=True
    )
    b_ple_add = partial(invoke, qwen4.ple_add, verify, hc_w, dynamic_rows=True)
    b_ple_restore = partial(
        invoke, speculation.select_prefix, verify, 9 * hc_w, "float16", dynamic_rows=True
    )

    b_gdn_hist = partial(invoke, flash_mtp.history_prefix, verify, qkv, 3, dynamic_rows=True)
    b_gdn_rec = partial(
        invoke,
        _gdn_sequence,
        verify,
        value_tile=16,
        threads=32,
        compact=True,
        dynamic_rows=True,
        key_heads=hk,
        value_heads=hv,
    )
    b_gdn_fac = partial(
        invoke,
        speculative_factors.save_gdn_factors,
        verify,
        dynamic_rows=True,
        key_heads=hk,
        value_heads=hv,
    )
    b_gdn_commit = partial(
        invoke, gdn_commit, verify, value_tile=16, key_heads=hk, value_heads=hv, dynamic_rows=True
    )
    b_gdn_restore = partial(
        invoke, speculation.select_prefix, verify, 3 * qkv, "float16", dynamic_rows=True
    )

    b_qsa_idx_q = partial(invoke, qsa.index_query, verify, capacity=ctx, dynamic_rows=True)
    b_qsa_idx_c = partial(invoke, qsa.index_compress, verify, ctx, mrope=True, dynamic_rows=True)
    b_qsa_ppref = partial(invoke, flash_mtp.pending_prefix, verify, dynamic_rows=True)
    b_qsa_ipend = partial(invoke, qsa.index_pending, verify, dynamic_rows=True)
    b_qsa_scores = partial(
        invoke,
        qsa.index_scores,
        verify,
        ctx,
        dynamic_rows=True,
        stripes=8,
        query_major=True,
        query_tile=4,
        key_tile=64,
    )
    b_qsa_sel_p = partial(
        invoke,
        qsa_selection.select_streaming,
        verify,
        ctx,
        True,
        parts=2,
        query_major=True,
        dense_scores=True,
        direct_blocks=2048,
    )
    b_qsa_sel_m = partial(
        invoke,
        qsa_selection.merge,
        verify,
        2,
        True,
        threads=256,
        warp_sort=True,
        score_capacity=ctx,
        direct_blocks=2048,
    )
    b_qsa_qkn = partial(
        invoke,
        qsa.attn_qk_norm_warp_fast,
        verify,
        capacity=ctx,
        dynamic_rows=True,
        query_heads=qh,
    )
    b_qsa_kvs = partial(invoke, qsa.kv_store, verify, ctx, dynamic_rows=True)
    b_qsa_sattn = partial(
        invoke,
        qsa_attention.verify_sparse_blockq_i8,
        verify,
        ctx,
        splits=8,
        block_k=32,
        query_heads=qh,
        dynamic_rows=True,
    )
    b_qsa_smerge = partial(
        invoke,
        qsa.sparse_merge,
        verify,
        splits=8,
        dynamic_rows=True,
        split_size=None,
        query_heads=qh,
    )
    b_qsa_restore = partial(
        invoke, speculation.select_prefix, verify, 4 * 128, "float16", dynamic_rows=True
    )

    for layer, kind in enumerate(layer_types):
        if layer == 1:
            reemit_verify(
                "qwen4_rows/verify/layer1/ple_prefix",
                b_ple_prefix,
                f"q4-v{verify}-ple-prefix-{hc_w}",
            )
            reemit_verify(
                "qwen4_rows/verify/layer1/ple_conv", b_ple_conv, f"q4-v{verify}-ple-conv-{hc_w}"
            )
            reemit_verify(
                "qwen4_rows/verify/layer1/ple_history", b_ple_hist, f"q4-v{verify}-ple-hist-{hc_w}"
            )
            reemit_verify(
                "qwen4_rows/verify/layer1/ple_add", b_ple_add, f"q4-v{verify}-ple-add-{hc_w}"
            )
            reemit_verify(
                "qwen4_rows/restore/layer1/ple_history",
                b_ple_restore,
                f"q4-v{verify}-ple-restore-{hc_w}",
            )
        if kind == "linear_attention":
            reemit_verify(
                f"qwen4_rows/verify/layer{layer}/history",
                b_gdn_hist,
                f"q4-v{verify}-gdn-hist-{qkv}",
            )
            reemit_verify(
                f"qwen4_rows/verify/layer{layer}/recurrent",
                b_gdn_rec,
                f"q4-v{verify}-gdn-rec-{hk}-{hv}",
            )
            reemit_verify(
                f"qwen4_rows/verify/layer{layer}/factors",
                b_gdn_fac,
                f"q4-v{verify}-gdn-fac-{hk}-{hv}",
            )
            reemit_verify(
                f"qwen4_rows/restore/layer{layer}/state",
                b_gdn_commit,
                f"q4-v{verify}-gdn-commit-{hk}-{hv}",
            )
            reemit_verify(
                f"qwen4_rows/restore/layer{layer}/history",
                b_gdn_restore,
                f"q4-v{verify}-gdn-restore-{qkv}",
            )
        else:
            for role, bfn, rkey, rpass, rdrop in (
                ("index_query", b_qsa_idx_q, f"q4-v{verify}-qsa-idx-q-{ctx}", None, ()),
                ("index_compress", b_qsa_idx_c, f"q4-v{verify}-qsa-idx-c-{ctx}", None, ()),
                ("pending_prefix", b_qsa_ppref, f"q4-v{verify}-qsa-ppref", None, ()),
                ("index_pending", b_qsa_ipend, f"q4-v{verify}-qsa-ipend", None, ()),
                ("index_scores", b_qsa_scores, f"q4-v{verify}-qsa-scores-{ctx}", None, ()),
                ("select_partial", b_qsa_sel_p, f"q4-v{verify}-qsa-sel-p-{ctx}", None, ()),
                ("select_merge", b_qsa_sel_m, f"q4-v{verify}-qsa-sel-m-{ctx}", None, ()),
                ("qk_norm", b_qsa_qkn, f"q4-v{verify}-qsa-qkn-h{qh}-{ctx}", None, ()),
                ("kv_store", b_qsa_kvs, f"q4-v{verify}-qsa-kvs-{ctx}", None, ()),
                (
                    "sparse_attn",
                    b_qsa_sattn,
                    f"q4-v{verify}-qsa-sbq8-i8-1b-h{qh}-{ctx}",
                    _QSA_PASSES,
                    (),
                ),
                (
                    "sparse_merge",
                    b_qsa_smerge,
                    f"q4-v{verify}-qsa-smerge-nosz-h{qh}",
                    None,
                    ("Position",),
                ),
            ):
                reemit_verify(
                    f"qwen4_rows/verify/layer{layer}/{role}",
                    bfn,
                    rkey,
                    pass_configs=rpass,
                    drop_bindings=rdrop,
                )
            reemit_verify(
                f"qwen4_rows/restore/layer{layer}/pending",
                b_qsa_restore,
                f"q4-v{verify}-qsa-restore",
            )

    reemit_verify(
        "qwen4_rows/verify/gather_all",
        partial(invoke, qwen4.gather_hc_all, verify, hc_w, dynamic_rows=True),
        f"q4-v{verify}-gather-hc-{hc_w}",
    )
    reemit_verify(
        "qwen4_rows/verify/logits",
        partial(invoke, causal_rows.copy, verify, vocab, "float32"),
        f"q4-v{verify}-logits-{vocab}",
    )
    reemit_verify(
        "qwen4_rows/verify/selections",
        partial(invoke, flash_control.selections, verify, dynamic_rows=True),
        f"q4-v{verify}-selections",
    )

    # 3. Rebuild owner-parallel verify_state/* and commit/* kernels for VERIFY=verify.
    vtable = mtp.get("verification_table")
    if not vtable:
        return
    deferred = bool(vtable.get("deferred"))
    deferred_cap = compiler.buffers["L0_GdnLogKey"]["shape"][0] if deferred else 0

    factories = {
        "gates": lambda: invoke(_compile_gates, packed_ab=True, heads=hv),
        "history": lambda: invoke(flash_mtp.history_prefix, verify, qkv, 3, dynamic_rows=True),
        "conv": lambda: invoke(
            gdn_conv_prep,
            1,
            verify,
            tile_tokens=8,
            dynamic_tokens=True,
            key_heads=hk,
            value_heads=hv,
        ),
        "recurrent": (
            (
                lambda: gdn_deferred.verification(
                    deferred_cap,
                    key_heads=hk,
                    value_heads=hv,
                    tokens=verify,
                    value_tile=32,
                    threads=128,
                    staged=True,
                )
            )
            if deferred
            else (
                lambda: invoke(
                    _gdn_sequence,
                    verify,
                    value_tile=16,
                    threads=32,
                    compact=True,
                    dynamic_rows=True,
                    key_heads=hk,
                    value_heads=hv,
                )
            )
        ),
        "factors": lambda: invoke(
            speculative_factors.save_gdn_factors,
            verify,
            dynamic_rows=True,
            key_heads=hk,
            value_heads=hv,
        ),
        "gated_norm": lambda: invoke(_compile_gated_norm, None, heads=hv, gate="sigmoid"),
        "ple_prefix": lambda: invoke(flash_mtp.history_prefix, verify, hc_w, 9, dynamic_rows=True),
        "ple_conv": lambda: invoke(
            ple.ple_conv, verify, hc_w, taps=4, dilation=3, dtype="float16", dynamic_rows=True
        ),
        "ple_history": lambda: invoke(
            ple.ple_history, verify, hc_w, history=9, dtype="float16", dynamic_rows=True
        ),
        "ple_add": lambda: invoke(qwen4.ple_add, verify, hc_w, dynamic_rows=True),
        "index_query": lambda: invoke(qsa.index_query, verify, capacity=ctx, dynamic_rows=True),
        "index_compress": lambda: invoke(
            qsa.index_compress, verify, ctx, mrope=True, dynamic_rows=True
        ),
        "pending_prefix": lambda: invoke(flash_mtp.pending_prefix, verify, dynamic_rows=True),
        "index_pending": lambda: invoke(qsa.index_pending, verify, dynamic_rows=True),
        "index_scores": lambda: invoke(
            qsa.index_scores,
            verify,
            ctx,
            dynamic_rows=True,
            stripes=8,
            query_major=True,
            query_tile=4,
            key_tile=64,
        ),
        "select_partial": lambda: invoke(
            qsa_selection.select_streaming,
            verify,
            ctx,
            True,
            parts=2,
            query_major=True,
            dense_scores=True,
            direct_blocks=2048,
        ),
        "select_merge": lambda: invoke(
            qsa_selection.merge,
            verify,
            2,
            True,
            threads=256,
            warp_sort=True,
            score_capacity=ctx,
            direct_blocks=2048,
        ),
        "qk_norm": lambda: invoke(
            qsa.attn_qk_norm_warp_fast, verify, capacity=ctx, dynamic_rows=True, query_heads=qh
        ),
        "kv_store": lambda: invoke(qsa.kv_store, verify, ctx, dynamic_rows=True),
        "sparse_attn": lambda: invoke(
            qsa_attention.verify_sparse_blockq_i8,
            verify,
            ctx,
            splits=8,
            block_k=32,
            query_heads=qh,
            dynamic_rows=True,
        ),
        "sparse_merge": lambda: invoke(
            qsa.sparse_merge, verify, splits=8, dynamic_rows=True, split_size=None, query_heads=qh
        ),
    }

    weights_view = SimpleNamespace(buffers=compiler.buffers, scopes=data["buffer_scopes"])
    private = PrivateRows(
        weights_view,
        ROW_BUFFERS - {"PleAdd"},
        SCRATCH,
        state_role,
        LANES,
        layers,
        columns=(OFFSET, "SegmentLength", "AcceptedInputs"),
    )
    entries = []
    for layer, kind in enumerate(layer_types):
        if layer == 1:
            for role in ("ple_prefix", "ple_conv", "ple_history", "ple_add"):
                fn, variables = symbolic_rows(factories[role]())
                pointers = compiler.pointers(kernels[f"qwen4_rows/verify/layer1/{role}"])
                modes, pointers = private.bind(
                    fn, pointers, extents=dict.fromkeys(variables, verify)
                )
                entries.append((1, f"ple/{role}", fn, variables, modes, pointers))
        if kind == "linear_attention":
            for role in ("gates", "history", "conv", "recurrent", "factors", "gated_norm"):
                verify_role = role in ("history", "recurrent", "factors")
                src_name = f"qwen4_rows/{'verify/' if verify_role else ''}layer{layer}/{'' if verify_role else 'private/'}{role}"
                fn, variables = symbolic_rows(factories[role]())
                pointers = compiler.pointers(kernels[src_name])
                if role == "recurrent" and deferred:
                    pointers.update(
                        {
                            arg: dict(kind="buffer", name=f"L{layer}_{target}")
                            for arg, target in dict(
                                LogK="GdnLogKey",
                                LogD="GdnLogDelta",
                                LogG="GdnLogGate",
                                Count="GdnLogCount",
                            ).items()
                        }
                    )
                modes, pointers = private.bind(
                    fn, pointers, extents=dict.fromkeys(variables, verify)
                )
                entries.append((layer, role, fn, variables, modes, pointers))
        else:
            for role in (
                "index_query",
                "index_compress",
                "pending_prefix",
                "index_pending",
                "index_scores",
                "select_partial",
                "select_merge",
                "qk_norm",
                "kv_store",
                "sparse_attn",
                "sparse_merge",
            ):
                fn, variables = symbolic_rows(factories[role]())
                pointers = compiler.pointers(kernels[f"qwen4_rows/verify/layer{layer}/{role}"])
                modes, pointers = private.bind(
                    fn, pointers, extents=dict.fromkeys(variables, verify)
                )
                entries.append((layer, role, fn, variables, modes, pointers))

    _offsets, cursor, columns = private.layout()
    cur_scratch = compiler.buffers[SCRATCH]["shape"][0]
    _resize_buffer(data, package, compiler, SCRATCH, [max(cur_scratch, cursor)])
    vtable["columns"] = columns
    _resize_buffer(data, package, compiler, TABLE, [LANES * layers * len(columns)])
    print(
        f"  Upgraded VERIFY {cur_verify} -> {verify}: {len(columns)} columns, scratch={max(cur_scratch, cursor)} B/req",
        flush=True,
    )

    for layer, role, fn, variables, modes, pointers in entries:
        wrapped, bindings = private.wrap(
            fn,
            modes,
            pointers,
            layer,
            TABLE,
            scalar_columns={v.name: ("SegmentLength", verify) for v in variables},
            row_offset=OFFSET,
            row_capacity=CAPACITY,
        )
        kname = f"qwen4_rows/verify_state/layer{layer}/{role}"
        key = (
            f"q4-v{verify}-state-"
            + role.replace("/", "_")
            + "-"
            + hashlib.sha256(str(wrapped).encode()).hexdigest()[:16]
        )
        k, dyn = _emit(
            compiler,
            work,
            kernels[kname],
            kname,
            bindings,
            LANES,
            build=lambda wrapped=wrapped: wrapped,
            key=key,
            symbolic=False,
            pass_configs=_QSA_PASSES if role == "sparse_attn" else None,
        )
        kernels[kname] = k
        launches[kname] = dyn

    def reemit_commit(layer, role, fn, mapping):
        roles = {name: ("private", identity) for name, identity in mapping.items()}
        wrapped, bindings = wrap_private(
            fn,
            LANES,
            roles,
            columns,
            {},
            TABLE,
            table_offset=layer * len(columns) * 8,
            row_stride=layers * len(columns),
        )
        kname = f"qwen4_rows/commit/layer{layer}/{role}"
        key = (
            f"q4-v{verify}-commit-{role}-" + hashlib.sha256(str(wrapped).encode()).hexdigest()[:16]
        )
        k, dyn = _emit(
            compiler,
            work,
            kernels[kname],
            kname,
            bindings,
            LANES,
            build=lambda wrapped=wrapped: wrapped,
            key=key,
            symbolic=False,
        )
        kernels[kname] = k
        launches[kname] = dyn

    fn_ple_commit = invoke(speculation.select_prefix, verify, 9 * hc_w, "float16")
    fn_gdn_state_commit = (
        gdn_deferred.commit(deferred_cap, key_heads=hk, value_heads=hv, tokens=verify)
        if deferred
        else invoke(gdn_commit_controlled, verify, key_heads=hk, value_heads=hv)
    )
    fn_gdn_hist_commit = invoke(speculation.select_prefix, verify, 3 * qkv, "float16")
    fn_qsa_pend_commit = invoke(speculation.select_prefix, verify, 4 * 128, "float16")

    for layer, kind in enumerate(layer_types):
        if layer == 1:
            reemit_commit(
                1,
                "ple_history",
                fn_ple_commit,
                dict(Prefix="PleHistoryPrefix", Count="AcceptedInputs", State="PleHistory"),
            )
        if kind == "linear_attention":
            mapping = dict(
                K="VerifyK",
                G="VerifyG",
                Update="VerifyUpdate",
                Accepted="AcceptedInputs",
                Length="SegmentLength",
                State="State",
            )
            if deferred:
                mapping.update(
                    LogK="GdnLogKey", LogD="GdnLogDelta", LogG="GdnLogGate", Count="GdnLogCount"
                )
            reemit_commit(layer, "state", fn_gdn_state_commit, mapping)
            reemit_commit(
                layer,
                "history",
                fn_gdn_hist_commit,
                dict(Prefix="HistoryPrefixes", Count="AcceptedInputs", State="History"),
            )
        else:
            reemit_commit(
                layer,
                "pending",
                fn_qsa_pend_commit,
                dict(Prefix="PendingPrefix", Count="AcceptedInputs", State="Pending"),
            )


def _upgrade_warm_capacity(data, package, compiler, work, kernels, launches, text, *, warm=4096):
    from kernels.cuda.model import (
        control,
        flash_mtp,
        qsa,
        qsa_attention,
        qsa_selection,
        qwen35,
        qwen4,
        speculation,
    )
    from kernels.cuda.vision.features import overlay as vision_overlay
    from orinfer_build.compiler.compile import instantiate as invoke

    mtp = data["metadata"].get("mtp")
    if not mtp or not mtp.get("warm_plans"):
        return
    cur_warm = mtp["warm_plans"][0]["tokens"]
    if cur_warm >= warm:
        return
    if warm != CAPACITY:
        raise ValueError(f"MTP warm upgrade expects warm={CAPACITY}, got {warm}")

    h = text["hidden_size"]
    hc_w = 4 * h
    vocab = text["vocab_size"]
    qh = text["num_attention_heads"]
    ctx = data["metadata"]["max_context"]
    ring = compiler.buffers[mtp["hidden_ring"]]["shape"][0]

    # 1. Resize MTP warm sequence/workspace buffers and update warm plan contract.
    for b in data["metadata"]["buffers"]:
        name = b["name"]
        if name in {
            "MtpInput",
            "MtpPositions",
            "MtpCondition",
            "MtpEmbedding",
            "MtpNormEmb",
            "MtpNormHid",
            "MtpFcEmb",
            "MtpFcHid",
            "MtpHidden",
            "MtpHcNorm",
            "MtpHcDown",
            "MtpHcInject",
            "MtpNorm",
            "MtpBlockOut",
            "MtpFullQG",
            "MtpFullK",
            "MtpFullV",
            "MtpIndexQK",
            "MtpFullQ",
            "MtpFullGate",
            "MtpIndexQ",
            "MtpSelected",
            "MtpMixerIn",
            "MtpGateUp",
        }:
            shape = list(b["shape"])
            shape[0] = warm
            _resize_buffer(data, package, compiler, name, shape)
    _resize_buffer(data, package, compiler, "DraftIndexScores", [ctx // 4 * warm])
    kv_meta = data["metadata"].get("kv_cache")
    if kv_meta and "DraftIndexScores" in kv_meta.get("prefill_workspace", {}):
        kv_meta["prefill_workspace"]["DraftIndexScores"] = warm
    mtp["warm_plans"][0]["tokens"] = warm

    # 2. Re-emit MTP begin / QSA / advance / gather_last kernels for cap=warm.
    def reemit_warm(
        name, build, key, *, symbolic=True, multiplier=1, pass_configs=None, indirect=False
    ):
        old = kernels[name]
        ops_bind = compiler.pointers(old)
        k, dyn = _emit(
            compiler,
            work,
            old,
            name,
            ops_bind,
            warm if symbolic else 1,
            build=build,
            key=key,
            symbolic=symbolic,
            multiplier=multiplier,
            pass_configs=pass_configs,
        )
        kernels[name] = k
        if not symbolic:
            dyn = None
        if dyn is not None:
            launches[name] = dyn
        else:
            launches.pop(name, None)
        if indirect:
            _register_indirect(
                data,
                compiler,
                work,
                kernels,
                launches,
                name,
                k,
                dyn,
                ops_bind,
                build,
                f"ind-{key}",
                cap=warm if symbolic else 1,
                symbolic=symbolic,
                pass_configs=pass_configs,
            )

    reemit_warm(
        "qwen4_rows/mtp/gather",
        partial(
            invoke, speculation.gather_target_hidden, warm, hc_w, ring, ring=True, dynamic_rows=True
        ),
        f"q4-mtp-gather-{warm}-{hc_w}-{ring}",
        indirect=True,
    )
    reemit_warm(
        "qwen4_rows/mtp/prepare",
        partial(invoke, qwen4.prepare, warm, ctx, mrope_input=True),
        f"q4-mtp-prepare-{warm}-{ctx}",
        indirect=True,
    )
    reemit_warm(
        "qwen4_rows/mtp/embedding",
        partial(invoke, qwen35.embedding, warm, vocab, h),
        f"q4-mtp-embedding-w8-{warm}-{vocab}-{h}",
        indirect=True,
    )
    if "qwen4_rows/mtp/overlay" in kernels and data["metadata"].get("vision"):
        max_feat = data["metadata"]["vision"]["max_features"]
        reemit_warm(
            "qwen4_rows/mtp/overlay",
            partial(invoke, vision_overlay, warm, h, ctx, max_feat, dynamic_rows=True),
            f"q4-mtp-overlay-{warm}-{ctx}-{max_feat}",
            indirect=True,
        )
    reemit_warm(
        "qwen4_rows/mtp/norm_emb",
        partial(invoke, flash_mtp.norm, warm, h, dynamic_rows=True),
        f"q4-mtp-norm-{warm}-{h}",
    )
    reemit_warm(
        "qwen4_rows/mtp/norm_hid",
        partial(invoke, flash_mtp.norm, warm, hc_w, dynamic_rows=True),
        f"q4-mtp-norm-{warm}-{hc_w}",
        indirect=True,
    )
    reemit_warm(
        "qwen4_rows/mtp/fc_emb",
        partial(invoke, qwen4.bf16_linear, warm, h, h, dynamic_rows=True),
        f"q4-mtp-fc-emb-{warm}-{h}",
    )
    reemit_warm(
        "qwen4_rows/mtp/fc_hid",
        partial(invoke, qwen4.bf16_linear, warm * 4, h, h, dynamic_rows=True),
        f"q4-mtp-fc-hid-{warm}-{h}",
        multiplier=4,
    )
    reemit_warm(
        "qwen4_rows/mtp/fuse",
        partial(invoke, flash_mtp.fuse, warm, h, branches=4, dynamic_rows=True),
        f"q4-mtp-fuse-{warm}-{h}",
    )
    reemit_warm(
        "qwen4_rows/mtp/advance",
        partial(invoke, control.advance, warm, dynamic_rows=True),
        f"q4-mtp-advance-{warm}",
        indirect=True,
    )
    reemit_warm(
        "qwen4_rows/mtp/gather_last",
        partial(invoke, qwen4.gather_hc_last, warm, hc_w, dynamic_rows=False),
        f"q4-mtp-gather-last-{warm}-{hc_w}",
        symbolic=False,
        indirect=True,
    )

    for role, bfn, rkey, rpass in (
        (
            "index_query",
            partial(invoke, qsa.index_query, warm, capacity=ctx, dynamic_rows=True),
            f"q4-mtp-idx-q-{warm}-{ctx}",
            None,
        ),
        (
            "index_compress",
            partial(invoke, qsa.index_compress, warm, ctx, mrope=True, dynamic_rows=True),
            f"q4-mtp-idx-c-{warm}-{ctx}",
            None,
        ),
        (
            "index_pending",
            partial(invoke, qsa.index_pending, warm, dynamic_rows=True),
            f"q4-mtp-idx-p-{warm}",
            None,
        ),
        (
            "index_scores",
            partial(
                invoke,
                qsa.index_scores,
                warm,
                ctx,
                dynamic_rows=True,
                stripes=8,
                query_major=True,
                query_tile=4,
                key_tile=64,
            ),
            f"q4-mtp-idx-scores-{warm}-{ctx}",
            None,
        ),
        (
            "select_partial",
            partial(
                invoke,
                qsa_selection.select_streaming,
                warm,
                ctx,
                True,
                parts=2,
                query_major=True,
                dense_scores=True,
                direct_blocks=2048,
            ),
            f"q4-mtp-sel-p-{warm}-{ctx}",
            None,
        ),
        (
            "select_merge",
            partial(
                invoke,
                qsa_selection.merge,
                warm,
                2,
                True,
                threads=256,
                warp_sort=True,
                score_capacity=ctx,
                direct_blocks=2048,
            ),
            f"q4-mtp-sel-m-{warm}-{ctx}",
            None,
        ),
        (
            "qk_norm",
            partial(
                invoke,
                qsa.attn_qk_norm_warp_fast,
                warm,
                capacity=ctx,
                dynamic_rows=True,
                query_heads=qh,
            ),
            f"q4-mtp-qk-norm-h{qh}-{warm}-{ctx}",
            None,
        ),
        (
            "kv_store",
            partial(invoke, qsa.kv_store, warm, ctx, dynamic_rows=True),
            f"q4-mtp-kv-store-{warm}-{ctx}",
            None,
        ),
        (
            "sparse_attn",
            partial(
                invoke,
                qsa_attention.sparse_attention,
                warm,
                ctx,
                splits=8,
                packed=True,
                block_size=32,
                threads=128,
                single_buffer=True,
                split_size=256,
                dynamic_rows=True,
                skip_empty=True,
                async_scales=True,
                vector_dequant=True,
                explicit_barriers=True,
                query_heads=qh,
            ),
            f"q4-mtp-sattn-h{qh}-{warm}-{ctx}",
            _QSA_PASSES,
        ),
        (
            "sparse_merge",
            partial(
                invoke,
                qsa.sparse_merge,
                warm,
                splits=8,
                dynamic_rows=True,
                split_size=256,
                query_heads=qh,
            ),
            f"q4-mtp-smerge-h{qh}-{warm}",
            None,
        ),
    ):
        reemit_warm(f"qwen4_rows/mtp/{role}", bfn, rkey, pass_configs=rpass, indirect=True)

    # 3. Clone full-attention layer3 pre/* and post/* (cap=4096) into mtp/pre/* and mtp/post/*.
    ref_layer = next(i for i, kind in enumerate(text["layer_types"]) if kind == "full_attention")
    bmap = {}
    for side in ("pre", "post"):
        mtp_prefix = f"qwen4_rows/mtp/{side}/"
        ref_prefix = f"qwen4_rows/layer{ref_layer}/{side}/"
        for name, mk in list(kernels.items()):
            if not name.startswith(mtp_prefix):
                continue
            rest = name[len(mtp_prefix) :]
            if "/" in rest:
                continue
            ref_name = ref_prefix + rest
            if ref_name not in kernels:
                continue
            for la, ma in zip(kernels[ref_name]["args"], mk["args"], strict=True):
                if (
                    la.get("kind") == "buffer"
                    and ma.get("kind") == "buffer"
                    and la["name"] != ma["name"]
                ):
                    bmap[la["name"]] = ma["name"]

    for side in ("pre", "post"):
        mtp_prefix = f"qwen4_rows/mtp/{side}/"
        ref_prefix = f"qwen4_rows/layer{ref_layer}/{side}/"
        for name in [n for n in list(kernels) if n.startswith(mtp_prefix)]:
            del kernels[name]
            launches.pop(name, None)
        for ref_name, rk in list(kernels.items()):
            if not ref_name.startswith(ref_prefix):
                continue
            dst_name = mtp_prefix + ref_name[len(ref_prefix) :]
            mapped_args = [
                (
                    dict(arg, name=bmap.get(arg["name"], arg["name"]))
                    if arg.get("kind") == "buffer"
                    else dict(arg)
                )
                for arg in rk["args"]
            ]
            kernels[dst_name] = dict(rk, name=dst_name, args=mapped_args)
            if ref_name in launches:
                launches[dst_name] = dict(launches[ref_name], name=dst_name)


def optimize_package(
    src: Path,
    dst: Path,
    work: Path,
    *,
    q4_dense: bool = False,
    q4_lm_head: bool = False,
    w8_hc: bool = False,
    w8_hc_skip_layers: tuple[int, ...] = (),
    verify_tokens: int = 24,
    warm_tokens: int = 4096,
):
    from orinfer_build.compiler.host_compiler import Compiler
    from orinfer_build.packaging.compact import compact_package
    from orinfer_build.packaging.publication import (
        atomic_model,
        clone_model,
        load_model,
        write_json,
    )

    src = src.resolve()
    dst = dst.resolve()
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)

    data, origin, package = load_model(src)
    text = package["config_signature"]["text"]
    buffers = {b["name"]: b for b in data["metadata"]["buffers"]}

    with atomic_model(dst) as staging:
        operator = clone_model(src, staging, origin)
        compiler = Compiler(origin, operator, work, buffers)

        kernels = {k["name"]: k for k in package["kernels"]}
        launches = {d["name"]: d for d in package["dynamic_batch_kernels"]}

        if verify_tokens > 8:
            print(
                f"=== Wave 0: Upgrade exact-prefix verification capacity to VERIFY={verify_tokens} ===",
                flush=True,
            )
            _upgrade_verify_capacity(
                data, package, compiler, work, kernels, launches, text, verify=verify_tokens
            )
        if warm_tokens > 512:
            print(
                f"=== Wave 0B: Upgrade MTP warm capacity to WARM={warm_tokens} ===",
                flush=True,
            )
            _upgrade_warm_capacity(
                data, package, compiler, work, kernels, launches, text, warm=warm_tokens
            )
        print(
            "=== Wave 1A: HC decode/verify (split-K + fused up-from-partials) + HC prefill ===",
            flush=True,
        )
        _publish_hc(data, package, compiler, work, kernels, launches, text)
        print(
            "=== Wave 1B: QSA prefill (qk_f16 + EXPANDED_CAPACITY=12288 + index_scores) ===",
            flush=True,
        )
        _publish_qsa_prefill(data, package, compiler, work, kernels, launches, text)
        print(
            "=== Wave 1C: GDN prefill (prepare_precise_f16 + recurrent_fast + gdn_chunk_fused) ===",
            flush=True,
        )
        _publish_gdn_prefill(data, package, compiler, work, kernels, launches, text)
        print(
            "=== Wave 2D: MoE & W8 fusions (route_meta + fqr2048 + dispatch_planes + rp512 + cold_sp32/kc4 + combine_hc + shared_gu + qkvz) ===",
            flush=True,
        )
        _publish_moe_and_w8(data, package, compiler, work, kernels, launches, text)
        if w8_hc:
            from orinfer_build.models.qwen4 import hc_w8 as hc_w8_mod

            print(
                f"=== Wave 6: Single-resident W8 HC (skip_layers={w8_hc_skip_layers}) ===",
                flush=True,
            )
            hc_w8_mod.publish(
                data,
                package,
                compiler,
                work,
                kernels,
                launches,
                text,
                weights_dir=staging / "cache/weights",
                skip_layers=w8_hc_skip_layers,
            )
        if q4_dense or q4_lm_head:
            from orinfer_build.models.qwen4 import q4_dense as q4_dense_mod

            print(
                f"=== Wave 5: Single-resident row-Q4 dense={q4_dense} lm_head={q4_lm_head} ===",
                flush=True,
            )
            q4_dense_mod.publish(
                data,
                package,
                compiler,
                work,
                kernels,
                launches,
                text,
                weights_dir=staging / "cache/weights",
                include_pre=q4_dense,
                include_out=q4_dense,
                include_shexp=q4_dense,
                include_lm_head=q4_lm_head,
            )

        package["kernels"] = list(kernels.values())
        package["dynamic_batch_kernels"] = list(launches.values())
        preserved = [
            name
            for name in package.get("plan_kernel_contracts", [])
            if name in kernels and not ("/rows/" in name or "/skip/" in name or "/choice/" in name)
        ]
        package["plan_kernel_contracts"] = sorted(
            set(preserved)
            | {
                k["name"]
                for k in package["kernels"]
                if "/rows/" in k["name"]
                or "/skip/" in k["name"]
                or "/choice/" in k["name"]
                or k["name"].startswith("qwen4_rows/packet/")
            }
        )
        digest = compact_package(operator, package, staging / "cache/packages")
        shutil.rmtree(operator)
        data["execution_package"] = digest
        write_json(staging / "cache/model.json", data)
    print(f"DONE optimized Qwen4 package -> {dst} (digest={digest})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("artifacts/build-qwen4-opt-w1"))
    ap.add_argument("--q4-dense", action="store_true")
    ap.add_argument("--q4-lm-head", action="store_true")
    ap.add_argument("--w8-hc", action="store_true")
    ap.add_argument("--w8-hc-skip-layers", type=str, default="")
    ap.add_argument("--verify-tokens", type=int, default=24)
    ap.add_argument("--warm-tokens", type=int, default=4096)
    args = ap.parse_args()
    skip_layers = tuple(int(x) for x in args.w8_hc_skip_layers.split(",") if x.strip())
    optimize_package(
        args.src,
        args.dst,
        args.work,
        q4_dense=args.q4_dense,
        q4_lm_head=args.q4_lm_head,
        w8_hc=args.w8_hc,
        w8_hc_skip_layers=skip_layers,
        verify_tokens=args.verify_tokens,
        warm_tokens=args.warm_tokens,
    )


if __name__ == "__main__":
    main()
