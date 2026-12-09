import tempfile
import unittest
from pathlib import Path

from orinfer_build.models.deepseek_v41.expand_prefill import (
    _apply_sp8_fusions,
    _ensure_buffer,
    _scale_exact,
    _write_constant,
)


class ExpandPrefillTests(unittest.TestCase):
    def test_scale_exact_supports_rational_6144_and_rejects_inexact(self):
        self.assertEqual(_scale_exact(4096, 4096, 6144), 6144)
        self.assertEqual(_scale_exact(512, 4096, 6144), 768)
        self.assertEqual(_scale_exact(4096 * 10240, 4096, 6144), 6144 * 10240)
        self.assertEqual(_scale_exact(4096, 4096, 8192), 8192)
        with self.assertRaisesRegex(ValueError, "does not scale cleanly"):
            _scale_exact(3, 4096, 6144)

    def test_ensure_buffer_is_idempotent_and_rejects_conflicts(self):
        rank = dict(rank=0, buffers=[])
        defs = {}
        self.assertEqual(_ensure_buffer(rank, defs, "buf.a", 1024), "buf.a")
        self.assertEqual(_ensure_buffer(rank, defs, "buf.a", 1024), "buf.a")
        self.assertEqual(len(rank["buffers"]), 1)
        with self.assertRaisesRegex(ValueError, "Conflicting expanded buffer"):
            _ensure_buffer(rank, defs, "buf.a", 2048)

    def test_write_constant_reuses_identical_payload_and_updates_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            first = _write_constant(base, "data/test.bin", b"\x01\x02\x03\x04")
            second = _write_constant(base, "data/test.bin", b"\x01\x02\x03\x04")
            self.assertEqual(first, second)
            third = _write_constant(base, "data/test.bin", b"\x05\x06\x07\x08")
            self.assertNotEqual(first["sha256"], third["sha256"])

    def test_apply_sp8_fusions_packs_router_pair_and_overlaps_shared_expert(self):
        specs = {
            "dense": dict(op="dense.projection", parameters={}, operands=[]),
            "swiglu": dict(op="model_ops.swiglu_packed_quant", parameters={}, operands=[]),
            "other": dict(op="vector.add", parameters={}, operands=[]),
        }
        body = [
            dict(
                op="gather",
                source="l0.router.indices",
                destination="g.router.indices",
                elements=512 * 8,
                int32=True,
                fp32=False,
            ),
            dict(
                op="gather",
                source="l0.router.weights",
                destination="g.router.weights",
                elements=512 * 8,
                int32=False,
                fp32=True,
            ),
            dict(op="fork"),
            dict(op="kernel", manifest="dense", buffers=["a", "b"]),
            dict(op="kernel", manifest="swiglu", buffers=["b", "c"]),
            dict(op="kernel", manifest="dense", buffers=["c", "d"]),
            dict(op="switch"),
            dict(op="kernel", manifest="other", buffers=["g.router.indices", "e"]),
            dict(op="join"),
        ]
        model = dict(
            batch=dict(columns=[]),
            ranks=[
                dict(
                    rank=0,
                    buffers=[],
                    packets=[
                        dict(role="target", batch_decode=False, rows=4096, body=body, head=[]),
                    ],
                )
            ],
        )

        tasks, stats = _apply_sp8_fusions(
            model,
            lambda step: specs[step["manifest"]],
            new_rows=4096,
            ranks=8,
            fuse_rope=False,
            fuse_router=True,
            overlap_shared=True,
            hoist_weights_proj=False,
        )
        self.assertEqual(stats["router_pair_fused"], 1)
        self.assertEqual(stats["shared_router_overlapped"], 1)
        self.assertEqual(len(tasks), 2)
        new_body = model["ranks"][0]["packets"][0]["body"]
        # Shared expert fork/switch must precede the packed router gather sequence.
        self.assertEqual(new_body[0]["op"], "fork")
        self.assertEqual(new_body[4]["op"], "switch")
        self.assertEqual(new_body[5]["op"], "kernel")
        self.assertEqual(new_body[6]["op"], "gather")
        self.assertEqual(new_body[6]["elements"], 512 * 16)
        self.assertEqual(new_body[7]["op"], "kernel")
        self.assertEqual(new_body[8]["op"], "kernel")
        self.assertEqual(new_body[9]["op"], "join")
        buf_names = {b["name"]: b["bytes"] for b in model["ranks"][0]["buffers"]}
        self.assertEqual(buf_names["batch.prefill.sequence.router.pair.send"], 512 * 16 * 4)
        self.assertEqual(buf_names["batch.prefill.router.pair.recv"], 4096 * 16 * 4)


if __name__ == "__main__":
    unittest.main()
