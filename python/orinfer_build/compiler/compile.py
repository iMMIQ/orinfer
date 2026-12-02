"""Shared native AOT compilation with explicit runtime row scalars."""

from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import inspect
import multiprocessing
import os
from pathlib import Path

from orinfer_build.compiler.build_cache import BuildCache


def instantiate(function, *args, **kwargs):
    return inspect.unwrap(getattr(function, "func", function))(*args, **kwargs)


def compile_function(function, **options):
    import tilelang

    return tilelang.compile(
        function,
        out_idx=[],
        execution_backend="nvrtc",
        target={"kind": "cuda", "arch": "sm_87"},
        **options,
    )


def primitive(function, *args, compiler_options=None, **kwargs):
    from kernels.shared.rows import explicit_rows

    fn = instantiate(function, *args, **kwargs)
    if kwargs.get("dynamic_rows"):
        fn = explicit_rows(fn)
    passes = (
        {
            "tl.disable_thread_storage_sync": True,
            "tl.disable_shared_memory_reuse": True,
        }
        if kwargs.get("prefetch_qk")
        else {}
    )
    passes.update(compiler_options or {})
    return compile_function(fn, pass_configs=passes)


def _compile_cached_job(job):
    from orinfer_build.compiler.cuda.common import export_kernel

    cache_root, contract, module_name, fn_name, args, kwargs = job
    cache = BuildCache(Path(cache_root))

    def construct(folder):
        module = import_module(module_name)
        kernel = primitive(getattr(module, fn_name), *args, **kwargs)
        export_kernel(kernel, folder)

    artifact, hit = cache.get(contract, construct)
    return contract["operator"], str(artifact), hit


def compile_batch(cache_root, jobs, *, workers=None):
    """Compile independent CPU-side TileLang/NVRTC primitives into BuildCache in parallel."""
    if not jobs:
        return {}
    limit = workers if workers is not None else min(os.cpu_count() or 1, 4, len(jobs))
    payloads = [
        (str(cache_root), contract, module_name, fn_name, args, kwargs)
        for contract, module_name, fn_name, args, kwargs in jobs
    ]
    if limit <= 1 or len(payloads) <= 1:
        results = [_compile_cached_job(job) for job in payloads]
    else:
        with ProcessPoolExecutor(
            max_workers=limit, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(_compile_cached_job, payloads))
    return {key: (Path(path), hit) for key, path, hit in results}
