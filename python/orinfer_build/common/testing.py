"""Discover CPU/offline unittest suites by source, with explicit environments."""

from orinfer_build.common.paths import ROOT


import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import io
import os
from pathlib import Path
import time
import unittest


def test_modules(root=ROOT, environment="cpu"):
    result = []
    for directory in ["python/orinfer_build", "tools", "tests"]:
        base = Path(root) / directory
        if not base.exists():
            continue
        for current, directories, files in base.walk():
            directories[:] = [
                d
                for d in directories
                if not d.startswith(".") and d not in {"environments", "__pycache__"}
            ]
            for name in files:
                if not name.startswith("test_") or not name.endswith(".py"):
                    continue
                path = current / name
                selected = (
                    "cuda"
                    if "/tests/cuda/" in str(path) or "/validation/cuda/" in str(path)
                    else "cpu"
                )
                for node in ast.parse(path.read_text()).body:
                    if isinstance(node, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "TEST_ENVIRONMENT" for t in node.targets
                    ):
                        selected = ast.literal_eval(node.value)
                if selected not in {"cpu", "cuda", "ascend"}:
                    raise ValueError(f"Unknown test environment: {path}")
                if selected == environment:
                    relative = path.relative_to(root)
                    if relative.parts[0] == "python":
                        relative = relative.relative_to("python")
                    result.append(".".join(relative.with_suffix("").parts))
    return sorted(result)


def _init_worker():
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def _run_module(name):
    started = time.perf_counter()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName(name)
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    elapsed = time.perf_counter() - started
    return dict(
        module=name,
        tests=result.testsRun,
        ok=result.wasSuccessful(),
        skipped=len(result.skipped),
        failures=len(result.failures),
        errors=len(result.errors),
        elapsed=elapsed,
        output=stream.getvalue(),
    )


def run_modules(modules, *, workers=1):
    if workers <= 1 or len(modules) <= 1:
        suite = unittest.TestSuite(
            unittest.defaultTestLoader.loadTestsFromName(name) for name in modules
        )
        return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    started = time.perf_counter()
    total_tests = 0
    total_skipped = 0
    failed = []
    with ProcessPoolExecutor(
        max_workers=min(workers, len(modules)), initializer=_init_worker
    ) as pool:
        for record in pool.map(_run_module, modules):
            total_tests += record["tests"]
            total_skipped += record["skipped"]
            if not record["ok"]:
                failed.append(record)
    elapsed = time.perf_counter() - started
    for record in failed:
        print(f"\n=== FAIL: {record['module']} ({record['elapsed']:.2f}s) ===", flush=True)
        print(record["output"], flush=True)
    status = "OK" if not failed else f"FAILED ({len(failed)} modules)"
    skip_note = f", skipped={total_skipped}" if total_skipped else ""
    print(
        f"Ran {total_tests} tests across {len(modules)} modules in {elapsed:.3f}s "
        f"(workers={min(workers, len(modules))}{skip_note})\n\n{status}",
        flush=True,
    )
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", choices=["cpu", "cuda", "ascend"], default="cpu")
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker processes (defaults to min(cpu_count, 8) for cpu, 1 for device envs)",
    )
    args = parser.parse_args()
    modules = test_modules(environment=args.environment)
    if not modules:
        parser.error("No test modules found for this environment")
    workers = (
        args.workers
        if args.workers is not None
        else (min(os.cpu_count() or 1, 8) if args.environment == "cpu" else 1)
    )
    if workers < 1:
        parser.error("--workers must be >= 1")
    print(f"Selected {len(modules)} {args.environment} test modules", flush=True)
    if args.list:
        print("\n".join(modules))
        return
    raise SystemExit(not run_modules(modules, workers=workers))


if __name__ == "__main__":
    main()
