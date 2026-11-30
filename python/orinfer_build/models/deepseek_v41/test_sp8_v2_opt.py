import unittest

from orinfer_build.contracts.row_contract import resolve
from orinfer_build.models.deepseek_v41.sp8_v2_opt import _parse_bf16_overrides, rewrite_model


class Sp8V2OptTests(unittest.TestCase):
    def test_parse_bf16_overrides(self):
        parsed = _parse_bf16_overrides("1024x4096=256:128:128:2, 5120x1024=512:64:128:2")
        self.assertEqual(
            parsed,
            {
                (1024, 4096): (256, 128, 128, 2),
                (5120, 1024): (512, 64, 128, 2),
            },
        )
        self.assertEqual(_parse_bf16_overrides(""), {})

    def test_overlap_kv_gather_and_ping_pong_attn_moe_and_draft_mhc(self):
        cap = 6144
        local = cap // 8
        specs = {
            "wkv_a": dict(op="dense.projection", parameters={}, operands=[]),
            "kv_rope": dict(op="model_ops.norm_partial_rope", parameters={}, operands=[]),
            "wq_a": dict(op="dense.projection", parameters={}, operands=[]),
            "q_norm": dict(op="model_ops.norm_quant", parameters=dict(width=1280), operands=[]),
            "interleave": dict(
                op="model_ops.interleave_partial_rope",
                parameters=dict(
                    rows=cap,
                    heads=8,
                    dimension=512,
                    ranks=8,
                    inverse=True,
                    _row_capacity=cap,
                ),
                operands=[
                    dict(name="x", dtype="bf16", shape=[cap * 8, 512], access="read"),
                    dict(name="cos", dtype="f32", shape=[cap, 32], access="read"),
                    dict(name="sin", dtype="f32", shape=[cap, 32], access="read"),
                    dict(name="out", dtype="bf16", shape=[cap * 8, 512], access="write"),
                ],
            ),
            "wo_a": dict(
                op="dense.projection",
                parameters=dict(
                    rows=cap,
                    output=1024,
                    reduction=4096,
                    integer=False,
                    unit_scale=True,
                    block_k=512,
                    tile_m=128,
                    tile_n=128,
                    pipeline_stages=0,
                    _row_capacity=cap,
                ),
                operands=[
                    dict(name="a", dtype="bf16", shape=[cap, 4096], access="read"),
                    dict(name="w", dtype="bf16", shape=[1024, 4096], access="read"),
                    dict(name="ts", dtype="f32", shape=[cap], access="read"),
                    dict(name="cs", dtype="f32", shape=[1024], access="read"),
                    dict(name="out", dtype="bf16", shape=[cap, 1024], access="write"),
                    dict(name="ws", dtype="f32", shape=[cap, 1024], access="scratch"),
                ],
            ),
            "wo_b": dict(
                op="dense.projection",
                parameters=dict(
                    rows=cap,
                    output=5120,
                    reduction=1024,
                    integer=False,
                    unit_scale=True,
                    block_k=512,
                    tile_m=128,
                    tile_n=128,
                    pipeline_stages=0,
                    _row_capacity=cap,
                ),
                operands=[
                    dict(name="a", dtype="bf16", shape=[cap, 1024], access="read"),
                    dict(name="w", dtype="bf16", shape=[5120, 1024], access="read"),
                    dict(name="ts", dtype="f32", shape=[cap], access="read"),
                    dict(name="cs", dtype="f32", shape=[5120], access="read"),
                    dict(name="out", dtype="bf16", shape=[cap, 5120], access="write"),
                    dict(name="ws", dtype="f32", shape=[cap, 5120], access="scratch"),
                ],
            ),
            "zrt": dict(op="memory.zero_row_tail", parameters={}, operands=[]),
            "combine_a4": dict(
                op="moe.combine_a4",
                parameters=dict(
                    rows=cap,
                    expert_rows=cap * 6,
                    width=5120,
                    experts=32,
                    base=0,
                    selected=6,
                    output_dtype="bfloat16",
                    _row_capacity=cap,
                    _dynamic_arguments={"rows": 1, "expert_rows": 6},
                ),
                operands=[
                    dict(name="raw", dtype="f16", shape=[cap * 12, 5120], access="read"),
                    dict(name="assist", dtype="f32", shape=[32, 5120], access="read"),
                    dict(name="ts", dtype="f32", shape=[cap * 6], access="read"),
                    dict(name="shared", dtype="bf16", shape=[cap, 5120], access="read"),
                    dict(name="rmap", dtype="i32", shape=[cap, 8], access="read"),
                    dict(name="rids", dtype="i32", shape=[cap, 8], access="read"),
                    dict(name="rw", dtype="f32", shape=[cap, 8], access="read"),
                    dict(name="out", dtype="bf16", shape=[cap, 5120], access="write"),
                    dict(name="err", dtype="i32", shape=[cap], access="write"),
                ],
            ),
            "draft_mhc": dict(
                op="vector.mhc_normalized_sinkhorn",
                parameters=dict(
                    rows=160,
                    width=5120,
                    iterations=20,
                    eps=1e-6,
                    tile_rows=32,
                    splits=20,
                    fast_sync=False,
                    _row_capacity=160,
                ),
                operands=[
                    dict(name="p", dtype="f32", shape=[160, 10], access="read"),
                    dict(name="s", dtype="f32", shape=[10], access="read"),
                    dict(name="b", dtype="f32", shape=[10], access="read"),
                    dict(name="o", dtype="f32", shape=[160, 10], access="write"),
                ],
            ),
        }

        buffers = [
            dict(name="kv.in", bytes=local * 1024),
            dict(name="l0.kv.rope", bytes=local * 1024),
            dict(name="kv.global", bytes=cap * 1024),
            dict(name="q.in", bytes=local * 2560),
            dict(name="q.out", bytes=local * 1280),
            dict(name="attn.recv", bytes=cap * 4096 * 2),
            dict(name="cos", bytes=cap * 32 * 4),
            dict(name="sin", bytes=cap * 32 * 4),
            dict(name="attn.irope", bytes=cap * 4096 * 2),
            dict(name="wo_a.w", bytes=1024 * 4096 * 2),
            dict(name="wo_b.w", bytes=5120 * 1024 * 2),
            dict(name="ones", bytes=cap * 4),
            dict(name="cs_a", bytes=1024 * 4),
            dict(name="cs_b", bytes=5120 * 4),
            dict(name="o.a", bytes=cap * 1024 * 2),
            dict(name="o.b", bytes=cap * 5120 * 2),
            dict(name="o.red", bytes=local * 5120 * 2),
            dict(name="ws_a", bytes=cap * 1024 * 4),
            dict(name="ws_b", bytes=cap * 5120 * 4),
            dict(name="slots", bytes=cap * 4),
            dict(name="moe.raw", bytes=cap * 12 * 5120 * 2),
            dict(name="moe.assist", bytes=32 * 5120 * 4),
            dict(name="moe.ts", bytes=cap * 6 * 4),
            dict(name="moe.shared", bytes=cap * 5120 * 2),
            dict(name="moe.rmap", bytes=cap * 8 * 4),
            dict(name="moe.rids", bytes=cap * 8 * 4),
            dict(name="moe.rw", bytes=cap * 8 * 4),
            dict(name="moe.loc", bytes=cap * 5120 * 2),
            dict(name="moe.red", bytes=local * 5120 * 2),
            dict(name="moe.err", bytes=cap * 4),
        ]
        p3_body = [
            dict(op="fork"),
            dict(op="kernel", manifest="wkv_a", buffers=["kv.in", "l0.kv.rope"]),
            dict(op="kernel", manifest="kv_rope", buffers=["l0.kv.rope"]),
            dict(op="switch"),
            dict(op="kernel", manifest="wq_a", buffers=["q.in", "q.out"]),
            dict(op="kernel", manifest="q_norm", buffers=["q.out"]),
            dict(op="join"),
            dict(
                op="gather",
                source="l0.kv.rope",
                destination="kv.global",
                elements=local * 512,
                fp32=False,
                int32=False,
            ),
            dict(
                op="kernel",
                manifest="interleave",
                buffers=["attn.recv", "cos", "sin", "attn.irope"],
            ),
            dict(
                op="kernel",
                manifest="wo_a",
                buffers=["attn.irope", "wo_a.w", "ones", "cs_a", "o.a", "ws_a"],
            ),
            dict(
                op="kernel",
                manifest="wo_b",
                buffers=["o.a", "wo_b.w", "ones", "cs_b", "o.b", "ws_b"],
            ),
            dict(op="kernel", manifest="zrt", buffers=["slots", "o.b"]),
            dict(
                op="reduce",
                source="o.b",
                destination="o.red",
                elements=local * 5120,
                fp32=False,
                scatter=True,
            ),
            dict(
                op="kernel",
                manifest="combine_a4",
                buffers=[
                    "moe.raw",
                    "moe.assist",
                    "moe.ts",
                    "moe.shared",
                    "moe.rmap",
                    "moe.rids",
                    "moe.rw",
                    "moe.loc",
                    "moe.err",
                ],
            ),
            dict(op="kernel", manifest="zrt", buffers=["slots", "moe.loc"]),
            dict(
                op="reduce",
                source="moe.loc",
                destination="moe.red",
                elements=local * 5120,
                fp32=False,
                scatter=True,
            ),
        ]
        p2_body = [
            dict(
                op="kernel",
                manifest="wo_b",
                buffers=["o.a", "wo_b.w", "ones", "cs_b", "o.b", "ws_b"],
            ),
        ]
        p4_body = [
            dict(op="kernel", manifest="draft_mhc", buffers=["p", "s", "b", "o"]),
        ]
        model = dict(
            batch=dict(owners=32, columns=[]),
            row_selections={},
            ranks=[
                dict(
                    rank=r,
                    buffers=[dict(b) for b in buffers],
                    packets=[
                        dict(
                            role="target",
                            batch_decode=False,
                            rows=cap,
                            min_rows=13,
                            max_rows=127,
                            body=[dict(s) for s in p2_body],
                            head=[],
                        ),
                        dict(
                            role="target",
                            batch_decode=False,
                            rows=cap,
                            min_rows=128,
                            body=[dict(s) for s in p3_body],
                            head=[],
                        ),
                        dict(
                            role="draft",
                            batch_decode=False,
                            rows=160,
                            body=[dict(s) for s in p4_body],
                            head=[],
                        ),
                    ],
                )
                for r in range(8)
            ],
        )

        tasks, stats = rewrite_model(
            model,
            lambda st: specs[st["manifest"]],
            fuse_packed_scales=False,
        )
        self.assertEqual(stats["kv_gather_overlapped"], 1)
        self.assertEqual(stats["attn_ping_pong"], 1)
        self.assertEqual(stats["moe_ping_pong"], 1)
        self.assertEqual(stats["verify_wob_upgraded"], 1)
        self.assertEqual(stats["draft_mhc_sinkhorn_upgraded"], 1)

        r0 = model["ranks"][0]
        bmap = {b["name"]: b for b in r0["buffers"]}
        # Full-row ping-pong slices must be statically disjoint (no offset_expression).
        for parent, rb in (("attn.irope", 8192), ("o.a", 2048), ("o.b", 10240), ("moe.loc", 10240)):
            h0 = bmap[f"{parent}.pp_h0"]
            h1 = bmap[f"{parent}.pp_h1"]
            self.assertEqual(h0["view"]["offset"], 0)
            self.assertEqual(h1["view"]["offset"], (cap // 2) * rb)
            self.assertNotIn("offset_expression", h1["view"])
        # Local RS destinations must keep dynamic offset_expression for contiguous layout after join.
        for parent in ("o.red", "moe.red"):
            h1 = bmap[f"{parent}.pp_h1"]
            self.assertIn("offset_expression", h1["view"])
            self.assertEqual(resolve(h1["view"]["offset_expression"], cap), h1["view"]["offset"])

        # All row/element expressions must stay in [1, bound] for every row in 1..cap.
        p3_out = r0["packets"][1]["body"]
        for st in p3_out:
            if "row_expression" in st:
                vals = [resolve(st["row_expression"], r) for r in (1, 8, 9, 128, 129, 6136, cap)]
                self.assertGreaterEqual(min(vals), 1)
                self.assertEqual(vals[-1], cap // 2)
            if "elements_expression" in st:
                vals = [
                    resolve(st["elements_expression"], r) for r in (1, 8, 9, 128, 129, 6136, cap)
                ]
                self.assertGreaterEqual(min(vals), 1)
                self.assertEqual(vals[-1], (local // 2) * 5120)

        # Verify interleave_partial_rope task has half_offset = cap // 2.
        rope_tasks = [t for t in tasks.values() if t["name"] == "interleave_partial_rope"]
        self.assertEqual(len(rope_tasks), 1)
        self.assertTrue(rope_tasks[0]["arguments"]["split_halves"])
        self.assertEqual(rope_tasks[0]["arguments"]["half_offset"], cap // 2)

    def test_upgrade_bf16_mma_pipe_targets_large_unit_scale_and_skips_small_or_scaled(self):
        cap = 6144

        def dense_spec(row_cap, *, unit_scale):
            return dict(
                op="dense.projection",
                parameters=dict(
                    _row_capacity=row_cap,
                    integer=False,
                    unit_scale=unit_scale,
                    output=1024,
                    reduction=4096,
                    block_k=64,
                    tile_m=128,
                    tile_n=128,
                    pipeline_stages=0,
                ),
                operands=[
                    dict(name="x", dtype="bf16", shape=[row_cap, 4096], access="read"),
                    dict(name="w", dtype="bf16", shape=[1024, 4096], access="read"),
                    dict(name="s", dtype="f32", shape=[1024], access="read"),
                    dict(name="y", dtype="bf16", shape=[row_cap, 1024], access="write"),
                ],
            )

        specs = {
            "m_wo_a_large": dense_spec(cap, unit_scale=True),
            "m_wo_a_scaled": dense_spec(cap, unit_scale=False),
            "m_wo_a_small": dense_spec(127, unit_scale=True),
        }
        model = dict(
            batch=dict(columns=[], decoder_replay=dict(keep=128)),
            row_selections={
                "m_wo_a_large": [
                    dict(max_rows=127, kernels=["m_wo_a_small"]),
                    dict(max_rows=cap, kernels=["m_wo_a_large"]),
                ]
            },
            ranks=[
                dict(
                    rank=0,
                    buffers=[
                        dict(name="x", bytes=cap * 4096 * 2),
                        dict(name="w", bytes=1024 * 4096 * 2),
                        dict(name="s", bytes=1024 * 4),
                        dict(name="y", bytes=cap * 1024 * 2),
                    ],
                    packets=[
                        dict(
                            role="target",
                            batch_decode=False,
                            rows=127,
                            body=[
                                dict(
                                    op="kernel",
                                    manifest="m_wo_a_small",
                                    buffers=["x", "w", "s", "y"],
                                )
                            ],
                            head=[],
                        ),
                        dict(
                            role="target",
                            batch_decode=False,
                            rows=cap,
                            body=[
                                dict(
                                    op="kernel",
                                    manifest="m_wo_a_large",
                                    buffers=["x", "w", "s", "y"],
                                ),
                                dict(
                                    op="kernel",
                                    manifest="m_wo_a_scaled",
                                    buffers=["x", "w", "s", "y"],
                                ),
                            ],
                            head=[],
                        ),
                    ],
                )
            ],
        )

        tasks, stats = rewrite_model(
            model,
            lambda st: specs[st["manifest"]],
            fuse_packed_scales=False,
            overlap_kv_gather=False,
            hoist_pack_router=False,
            ping_pong_attn=False,
            ping_pong_moe=False,
            upgrade_draft_mhc=False,
            upgrade_verify_wob=False,
            shard_engram14=False,
            upgrade_bf16_mma_pipe=True,
        )
        self.assertEqual(stats["bf16_proj_upgraded"], 1)
        p3_body = model["ranks"][0]["packets"][1]["body"]
        self.assertNotEqual(p3_body[0]["manifest"], "m_wo_a_large")
        self.assertEqual(p3_body[1]["manifest"], "m_wo_a_scaled")
        self.assertEqual(model["ranks"][0]["packets"][0]["body"][0]["manifest"], "m_wo_a_small")
        self.assertEqual(len(tasks), 1)
        task = next(iter(tasks.values()))
        self.assertEqual(task["operator"], "dense.projection")
        self.assertTrue(task["arguments"]["mma_pipe"])
        self.assertEqual(task["arguments"]["block_k"], 256)
        self.assertEqual(task["arguments"]["tile_m"], 256)
        self.assertEqual(task["arguments"]["tile_n"], 128)
        # mma_pipe manifest must not inherit small-row <=127 row_selections.
        self.assertNotIn(p3_body[0]["manifest"], model["row_selections"])


if __name__ == "__main__":
    unittest.main()
