"""Cache dependencies follow production imports rather than neighboring tests."""

from pathlib import Path
import ast
import tempfile
import unittest

from orinfer_build.common.sources import component_identity, source_closure
from orinfer_build.common.paths import ROOT


class SourceClosureTests(unittest.TestCase):
    def test_inlined_dependency_invalidates_cache_unrelated_sources_do_not(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "kernels/cuda"
            package.mkdir(parents=True)
            (package / "projection.py").write_text("from kernels.cuda import arithmetic\n")
            (package / "arithmetic.py").write_text("VALUE = 1\n")
            (package / "test_projection.py").write_text("assert False\n")

            def key():
                return component_identity(["kernels.cuda.projection"], root=root)

            first = key()
            (package / "test_projection.py").write_text("assert True\n")
            (root / "unrelated.py").write_text("VALUE = 9\n")
            self.assertEqual(key(), first)
            (package / "arithmetic.py").write_text("VALUE = 2\n")
            self.assertNotEqual(key(), first)

    def test_declared_component_headers_participate_in_source_closure_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kernels/cuda/include/sm87").mkdir(parents=True)
            header = root / "kernels/cuda/include/sm87/helper.cuh"
            header.write_text("__device__ int f() { return 1; }\n")
            (root / "kernels/cuda/op.py").write_text(
                'COMPONENT_HEADERS = ("kernels/cuda/include/sm87/helper.cuh",)\n'
            )

            before = component_identity(["kernels.cuda.op"], root=root)
            self.assertIn(header, source_closure(["kernels.cuda.op"], root=root))
            header.write_text("__device__ int f() { return 2; }\n")
            self.assertNotEqual(component_identity(["kernels.cuda.op"], root=root), before)

    def test_cuda_core_modules_track_extracted_sm87_ptx_headers(self):
        e8p_closure = {
            str(p.relative_to(ROOT)) for p in source_closure(["kernels.cuda.model.e8p_core"])
        }
        self.assertIn("kernels/cuda/include/sm87/e8p_mma.cuh", e8p_closure)
        self.assertIn("kernels/cuda/include/sm87/e8p_dense.cuh", e8p_closure)
        self.assertIn("kernels/cuda/include/sm87/dp4a.cuh", e8p_closure)

        fp_closure = {
            str(p.relative_to(ROOT)) for p in source_closure(["kernels.cuda.model.floating_core"])
        }
        self.assertIn("kernels/cuda/include/sm87/bf16_round.cuh", fp_closure)

    def test_build_library_does_not_depend_on_command_implementations(self):
        violations = []
        for path in (ROOT / "python/orinfer_build").rglob("*.py"):
            if path.name.startswith("test_"):
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                modules = (
                    [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module]
                    if isinstance(node, ast.ImportFrom) and node.module
                    else []
                )
                if any(name.startswith("tools.") for name in modules):
                    violations.append(str(path.relative_to(ROOT)))
        self.assertEqual(violations, [])
