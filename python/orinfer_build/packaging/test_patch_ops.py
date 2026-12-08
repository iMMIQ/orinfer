"""CPU unit tests for shared PackagePatcher and unified weight conversion helpers."""

from types import SimpleNamespace
import unittest

from orinfer_build.packaging.patch_ops import PackagePatcher


class PackagePatcherTests(unittest.TestCase):
    def test_retire_overlap_and_finalize_refresh_schema3_variants(self):
        data = {
            "buffer_scopes": {"A": "workspace"},
            "metadata": {
                "buffers": [{"name": "A", "dtype": "f16", "shape": [8], "access": "read_write"}]
            },
        }
        package = {
            "buffer_contracts": [
                {"name": "A", "dtype": "f16", "shape": [8], "access": "read_write"}
            ],
            "kernels": [
                {"name": "m/proj"},
                {"name": "m/proj/rows/1-8"},
                {"name": "m/proj/rows/9-16"},
            ],
            "dynamic_batch_kernels": [
                {"name": "m/proj", "capacity": 128},
                {"name": "m/proj/rows/1-8", "capacity": 8},
                {"name": "m/proj/rows/9-16", "capacity": 16},
            ],
            "plan_kernel_contracts": ["m/proj/rows/1-8", "m/proj/rows/9-16"],
            "plan": {
                "programs": {"prefill": [{"kind": "kernel", "name": "m/proj"}]},
                "row_execution": {"capacity": 128, "programs": ["prefill"]},
            },
        }
        compiler = SimpleNamespace(
            buffers={"A": dict(data["metadata"]["buffers"][0])},
            pointers=lambda k: {},
            emit=lambda old, name, bindings, cap, **kw: (
                {"name": name},
                {"name": name, "capacity": cap},
            ),
        )
        patcher = PackagePatcher(data, package, compiler)
        patcher.ensure_workspace("Scratch", "f32", [16, 4])
        self.assertEqual(data["buffer_scopes"]["Scratch"], "workspace")
        patcher.add_variant(
            package["kernels"][0],
            "1-4",
            lambda: None,
            "k1",
            rows=4,
            retire_range=(1, 4),
        )
        added = patcher.finalize()
        self.assertEqual(added, ["m/proj/rows/1-4"])
        names = {k["name"] for k in package["kernels"]}
        self.assertIn("m/proj/rows/1-4", names)
        self.assertNotIn("m/proj/rows/1-8", names)
        self.assertIn("m/proj/rows/9-16", names)
        variants = package["plan"]["row_execution"]["variants"]["m/proj"]
        self.assertEqual([(v["min_rows"], v["max_rows"]) for v in variants], [(1, 4), (9, 16)])


if __name__ == "__main__":
    unittest.main()
