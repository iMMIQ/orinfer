"""Offline A2 AOT compilation with a checked, pointer-table C ABI for Rust."""

from orinfer_build.common.paths import ROOT, work_path


import errno
import fcntl
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import threading

import tilelang
from tilelang.jit.adapter.libgen import LibraryGenerator

from orinfer_build.common.files import atomic_json, file_hash, source_hash
from orinfer_build.common.elf import strip_library
from orinfer_build.common.sources import source_closure
from orinfer_build.compiler.build_cache import BuildCache
from orinfer_build.packaging.publication import link_or_copy
from orinfer_build.compiler.ascend.vector_launch import (
    lower_independent_cube,
    lower_independent_vector,
)
from orinfer_build.compiler.ascend.rows import bounded_grid, split_resources
from orinfer_build.compiler.ascend.scalar_cache import check_scalar_strides, lower_scalar_cache
from orinfer_build.compiler.ascend.pipeline import lower_gather_pipeline
from orinfer_build.compiler.ascend.toolchain import cann_version
from orinfer_build.compiler.ascend.host_launch import lower_host_arguments


KERNEL_ROOT = ROOT / "kernels/ascend"
SOURCES = [
    p
    for directory in (KERNEL_ROOT, Path(__file__).parent)
    for p in directory.glob("*.py")
    if not p.name.startswith("test_")
]
LOWER_LOCK = threading.RLock()


@lru_cache(maxsize=1)
def _bisheng_version():
    return subprocess.check_output(["bisheng", "--version"], text=True).splitlines()[0]


def _shared_aot_cache():
    override = os.environ.get("ORINFER_ASCEND_AOT_CACHE")
    if override == "off":
        return None
    return Path(override).expanduser().resolve() if override else work_path("cache", "ascend-aot")


def _verify_cached_entry(output, identity):
    manifest = json.loads((output / "kernel.json").read_text())
    if any(manifest.get(k) != v for k, v in identity.items()):
        raise ValueError("AOT cache identity differs")
    if file_hash(output / manifest["library"]["file"]) != manifest["library"]["sha256"]:
        raise ValueError("AOT cache library hash differs")
    return output / "kernel.json"


def _publish_output(cache, key, identity, populate):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    locks = cache / ".locks"
    locks.mkdir(exist_ok=True)
    output = cache / key
    with (locks / f"{key}.lock").open("a") as lock_stream:
        fcntl.flock(lock_stream, fcntl.LOCK_SH)
        if output.exists():
            return _verify_cached_entry(output, identity)
    with (locks / f"{key}.lock").open("a") as lock_stream:
        fcntl.flock(lock_stream, fcntl.LOCK_EX)
        if output.exists():
            return _verify_cached_entry(output, identity)
        with tempfile.TemporaryDirectory(prefix="aot-", dir=cache) as temporary:
            stage = Path(temporary) / "package"
            stage.mkdir()
            populate(stage)
            try:
                stage.rename(output)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
                return _verify_cached_entry(output, identity)
    return output / "kernel.json"


def lower_a2(function, configs):
    # The pinned compiler probes torch.npu.is_available() when choosing the
    # storage rewrite. In a device-free compiler container that enables an
    # unsafe generic reuse pass, despite the explicit Ascend target. Select the
    # NPU rewrite directly; GPU visibility must not alter the generated program.
    with LOWER_LOCK:
        rewrite = tilelang.transform.AscendStorageRewrite
        tilelang.transform.AscendStorageRewrite = lambda **_: rewrite(is_npu=True)
        try:
            with tilelang.tvm.transform.PassContext(opt_level=3, config=configs):
                return tilelang.engine.lower(function, target="ascendc", platform="A2")
        finally:
            tilelang.transform.AscendStorageRewrite = rewrite


def compile_kernel(
    function, name, operands, parameters, cache, *, row_capacity=None, grid_limit=64
):
    """Checked pointer ABI, optionally with one explicit bounded row scalar."""
    if row_capacity is not None:
        if type(row_capacity) is not int or not 2 <= row_capacity <= 16384:
            raise ValueError("Invalid dynamic row capacity")
        parameters = dict(parameters, _row_capacity=row_capacity, _grid_limit=grid_limit)
    # The advertised tensors describe physical capacity. Check that the actual
    # compiler geometry agrees, including padded scratch and expert row factors.
    tir = tilelang.tvm.tir
    scalars = [p for p in function.params if p not in function.buffer_map]
    # This Ascend frontend appends free shape variables to its host ABI itself.
    # Appending CUDA's explicit shape parameter would declare m twice.
    for tensor in function.buffer_map.values():
        for dimension in tensor.shape:

            def visit(node):
                if isinstance(node, tir.Var) and not any(node.same_as(v) for v in scalars):
                    scalars.append(node)

            tir.stmt_functor.post_order_visit(dimension, visit)
    if row_capacity is None and scalars:
        raise ValueError("Static AOT has implicit scalar arguments")
    if row_capacity is not None and (len(scalars) != 1 or scalars[0].name != "m"):
        raise ValueError("Dynamic AOT requires exactly the shared m row scalar")
    if row_capacity is not None and not any(
        dimension.same_as(scalars[0])
        for tensor in function.buffer_map.values()
        for dimension in tensor.shape
    ):
        # The old frontend only discovers direct shape variables. Expert-only
        # operators have shapes such as 6*m; expose m explicitly in that case.
        function = tir.PrimFunc(
            list(function.params) + [scalars[0]],
            function.body,
            function.ret_type,
            function.buffer_map,
            function.attrs,
        )
    tensors = [function.buffer_map[p] for p in function.params if p in function.buffer_map]
    if len(tensors) != len(operands):
        raise ValueError("AOT tensor count differs from compiler ABI")
    if any(p["access"] not in ("read", "write", "read_write", "scratch") for p in operands):
        raise ValueError("AOT operand has an invalid access mode")
    if not any(p["access"] in ("write", "read_write") for p in operands) and not (
        name.startswith("private_rows.") and parameters.get("_owner_writes")
    ):
        raise ValueError("AOT kernel requires a declared output")
    analyzer = tilelang.tvm.arith.Analyzer()
    operands = [dict(spec) for spec in operands]
    for tensor, spec in zip(tensors, operands, strict=True):
        shape = [
            int(analyzer.simplify(tir.stmt_functor.substitute(d, {scalars[0]: row_capacity})))
            if scalars
            else int(d)
            for d in tensor.shape
        ]
        dtype = {
            "bf16": "bfloat16",
            "f16": "float16",
            "f32": "float32",
            "i8": "int8",
            "u8": "uint8",
            "i32": "int32",
            "i64": "int64",
            "u64": "uint64",
        }.get(spec["dtype"], spec["dtype"])
        if str(tensor.dtype) != dtype or math.prod(shape) != math.prod(spec["shape"]):
            raise ValueError(f"AOT physical tensor contract differs: {spec['name']} {shape} {spec}")
        # Model bindings may flatten contiguous dimensions. Publish the actual
        # compiler tensor geometry while retaining the checked physical span.
        spec["shape"] = shape
    coupled = bool(function.attrs and function.attrs.get("orinfer.coupled_resources", False))
    stages = split_resources(function) if row_capacity is not None and not coupled else [function]
    explicit_sync = bool(function.attrs and function.attrs.get("orinfer.explicit_sync", False))
    explicit_cross = bool(
        function.attrs and function.attrs.get("orinfer.explicit_cross_sync", False)
    )
    linear_allocation = bool(
        function.attrs and function.attrs.get("orinfer.linear_allocation", False)
    )
    if explicit_sync and len(stages) != 1:
        raise ValueError("Explicit pipeline synchronization requires a single native stage")
    if row_capacity is not None:
        stages = [bounded_grid(stage, grid_limit) for stage in stages]
    compiler = {
        "tilelang": tilelang.__version__,
        "bisheng": _bisheng_version(),
        "cann_version": cann_version(os.environ["ASCEND_HOME_PATH"]),
        "storage_rewrite": "explicit-npu-v1",
        "vector_launch": "paired-aiv-v2",
        "scalar_cache": "entry-invalidate-exit-clean-v1",
        "cube_launch": "independent-aic-v1",
        "host_launch": "packed-host-v1",
    }
    if explicit_sync:
        compiler["pipeline_sync"] = "explicit-v1"
    if coupled:
        compiler["resource_schedule"] = "coupled-cube-vector-v1"
    if explicit_cross:
        compiler["cross_core_sync"] = "explicit-v1"
    if linear_allocation:
        compiler["memory_schedule"] = "linear-v1"
    module = KERNEL_ROOT / (name.split(".")[0] + ".py")
    # Production names identify the source module. Include its inlined math
    # and the shared compiler/file helpers; unrelated operators have independent
    # cache identities. Legacy validation names retain the conservative closure.
    sources = (
        source_closure(
            [
                "kernels.ascend." + module.stem,
                "orinfer_build.compiler.ascend.build",
            ]
        )
        if "." in name and module in SOURCES
        else SOURCES
    )
    if function.attrs and function.attrs.get("orinfer.component_sources"):
        sources += [ROOT / str(name) for name in function.attrs["orinfer.component_sources"]]
    identity = {
        "source_sha256": source_hash(
            ROOT,
            sources
            + [
                ROOT / "python/orinfer_build/common/files.py",
                ROOT / "python/orinfer_build/common/elf.py",
                ROOT / "kernels/shared/rows.py",
            ],
        ),
        "compiler": compiler,
        "target": {
            "host_arch": platform.machine(),
            "backend": "ascend",
            "device_arch": "ascend910b",
        },
        "op": name,
        "operands": operands,
        "parameters": parameters,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = Path(cache)
    output = cache / key
    if output.exists():
        return _publish_output(cache, key, identity, lambda _: None)

    def build_into(stage):
        configs = {
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: not explicit_sync,
            tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: not explicit_cross,
            tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: not explicit_cross,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: not linear_allocation,
        }
        if len(stages) > 1:
            configs[tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC] = False
            configs[tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE] = False
        stage_sources, calls, used = [], [], set()
        by_pointer = {f"{p['name']}_handle": i for i, p in enumerate(operands)}
        for index, stage_function in enumerate(stages):
            artifact = lower_a2(stage_function, configs)
            source = lower_independent_vector(
                artifact.kernel_source, grid_limit=grid_limit if row_capacity is not None else None
            )
            source = lower_independent_cube(source)
            if name.startswith("private_rows."):
                from kernels.ascend.private_rows import lower_aliases

                source = lower_aliases(source, parameters["_owner_aliases"])
            if function.attrs and function.attrs.get("orinfer.gather_pipeline", False):
                source = lower_gather_pipeline(source, required=True)
            components = (
                function.attrs.get("orinfer.component_sources", []) if function.attrs else []
            )
            headers = [ROOT / str(path) for path in components if Path(str(path)).suffix == ".h"]
            if headers:
                include = '#include "tl_templates/ascend/common.h"'
                if include not in source:
                    raise ValueError("Device helpers require the Ascend template include")
                source = source.replace(
                    include, include + "\n" + "\n".join(path.read_text() for path in headers), 1
                )
            source = lower_scalar_cache(source)
            check_scalar_strides(source, operands)
            prototype = re.search(r'extern "C" void call\(([^)]*)\)', source)
            if prototype is None:
                raise ValueError("TileLang did not emit an AOT call wrapper")
            actual = [p.strip() for p in prototype[1].split(",")]
            if actual[-1] != "aclrtStream stream":
                raise ValueError("AOT call has no final stream argument")
            arguments, row_arguments = [], 0
            for argument in actual[:-1]:
                pointer = re.fullmatch(r"uint8_t\* (\w+)", argument)
                if pointer and pointer[1] in by_pointer:
                    slot = by_pointer[pointer[1]]
                    used.add(slot)
                    arguments.append(f"static_cast<uint8_t*>(args[{slot}])")
                elif row_capacity is not None and argument in ("int64_t m", "int32_t m", "int m"):
                    row_arguments += 1
                    arguments.append("static_cast<int64_t>(rows)")
                else:
                    raise ValueError(f"Unexpected generated AOT argument: {argument}")
            if row_arguments != int(row_capacity is not None):
                raise ValueError("AOT row scalar differs from its declared ABI")
            kernels = re.findall(r'extern "C" __global__ __aicore__ void (\w+)\(', source)
            if len(kernels) != 1:
                raise ValueError("Expected one device kernel per AOT stage")
            # Device traces identify the operator and exact compiled template.
            # The pointer-table host ABI retains its versioned public symbols.
            operator = re.sub(r"[^a-zA-Z0-9_]", "_", name)
            source = source.replace(kernels[0], f"orinfer_{operator}_{key[:12]}_s{index}")
            source = lower_host_arguments(source)
            if len(stages) > 1:
                source = re.sub(r"\bcall\b", f"orinfer_stage{index}_call", source)
            entry = f"orinfer_stage{index}_call" if len(stages) > 1 else "call"
            calls.append(
                f"{{ int32_t status = {entry}({', '.join(arguments)}, stream); "
                "if (status) return status; }"
            )
            stage_sources.append(source)
        if used != set(range(len(operands))):
            raise ValueError("AOT pipeline contains an unused declared operand")
        count = len(operands)
        seen_headers = set()

        def header(match):
            line = match[0]
            if line in seen_headers:
                return ""
            seen_headers.add(line)
            return line

        source = re.sub(r"(?m)^#include[^\n]*\n", header, "\n".join(stage_sources))
        version = 2 if row_capacity is not None else 1
        row_parameter = ", uint64_t rows" if row_capacity is not None else ""
        row_check = (
            f"if (rows == 0 || rows > {row_capacity}) return ACL_ERROR_INVALID_PARAM;"
            if row_capacity is not None
            else ""
        )
        calls_code = "\n    ".join(calls)
        source += f"""
extern "C" const char* orinfer_ascend_kernel_spec_v1() {{
    return {json.dumps(json.dumps(identity, sort_keys=True))};
}}
extern "C" int32_t orinfer_ascend_kernel_v{version}(void* const* args, uint64_t count{row_parameter}, aclrtStream stream) {{
    if (!args || count != {count} || !stream) return ACL_ERROR_INVALID_PARAM;
    {row_check}
    for (uint64_t i = 0; i < count; ++i) if (!args[i]) return ACL_ERROR_INVALID_PARAM;
    {calls_code}
    return ACL_SUCCESS;
}}
"""
        generator = LibraryGenerator(target="ascendc", platform="A2")
        generator.update_lib_code(source)
        generator.compile_lib(timeout=120)
        shutil.copyfile(generator.get_lib_path(), stage / "kernel.so")
        strip_library(stage / "kernel.so")
        (stage / "kernel.cpp").write_text(source)
        manifest = {
            "schema_version": 1,
            **identity,
            "library": {"file": "kernel.so", "sha256": file_hash(stage / "kernel.so")},
        }
        atomic_json(stage / "kernel.json", manifest)

    shared_root = _shared_aot_cache()
    if shared_root is not None:
        cached_dir, _ = BuildCache(shared_root).get(identity, build_into)

        def materialize(stage):
            for filename in ("kernel.so", "kernel.cpp", "kernel.json"):
                link_or_copy(cached_dir / filename, stage / filename)

        return _publish_output(cache, key, identity, materialize)
    return _publish_output(cache, key, identity, build_into)


def operand(name, dtype, shape, access="read"):
    return {"name": name, "dtype": dtype, "shape": list(shape), "access": access}
