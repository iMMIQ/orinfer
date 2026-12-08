"""CPU unit tests for DeepSeek-V4.1 native A2 plan assembly and validation contracts."""

from copy import deepcopy
from pathlib import Path
import unittest

from orinfer_build.models.deepseek_v41.assembly import (
    check_intermediate_liveness,
    compact_buffers,
    retarget_packet_boundary,
    selected_packet_ranges,
)


class AssemblyContractTests(unittest.TestCase):
    def test_selected_packet_ranges_splits_only_target_non_decode_packets(self):
        packets = [
            {
                "role": "target",
                "rows": 2048,
                "min_rows": 1,
                "max_rows": 2048,
                "body": [],
                "head": [],
            },
            {"role": "target", "batch_decode": True, "rows": 128, "body": [], "head": []},
            {"role": "dspark", "rows": 512, "min_rows": 1, "max_rows": 512, "body": [], "head": []},
        ]
        split = selected_packet_ranges(packets, 512, 1024)
        self.assertEqual(
            [(p["min_rows"], p["max_rows"]) for p in split[:3]],
            [(1, 511), (512, 1024), (1025, 2048)],
        )
        self.assertTrue(split[3]["batch_decode"])
        self.assertEqual(split[4]["role"], "dspark")

    def test_compact_buffers_prunes_unreferenced_workspace(self):
        model = {
            "ranks": [
                {
                    "rank": 0,
                    "buffers": [
                        {"name": "Used", "bytes": 16},
                        {"name": "Dead", "bytes": 32},
                    ],
                    "packets": [
                        {
                            "coordinates": {},
                            "reset": [],
                            "body": [{"op": "kernel", "manifest": "k", "buffers": ["Used"]}],
                            "head": [],
                        }
                    ],
                }
            ]
        }
        compact_buffers(model)
        self.assertEqual([b["name"] for b in model["ranks"][0]["buffers"]], ["Used"])

    def test_retarget_packet_boundary_updates_matching_rows(self):
        model = {
            "ranks": [
                {
                    "packets": [
                        {"rows": 2048, "min_rows": 1, "max_rows": 511, "body": [], "head": []},
                        {"rows": 2048, "min_rows": 512, "max_rows": 2048, "body": [], "head": []},
                    ]
                }
            ]
        }
        updated = retarget_packet_boundary(model, 512, 256)
        self.assertEqual(
            [(p["min_rows"], p["max_rows"]) for p in updated["ranks"][0]["packets"]],
            [(1, 255), (256, 2048)],
        )

    def test_check_intermediate_liveness_rejects_escaped_intermediate(self):
        manifests = {
            "r": {"operands": [{"access": "read"}, {"access": "write"}]},
            "w": {"operands": [{"access": "write"}]},
        }
        defs = {"Tmp": {"name": "Tmp"}, "Out": {"name": "Out"}}
        leaked = [{"op": "kernel", "manifest": "r", "buffers": ["Tmp", "Out"]}]
        with self.assertRaises(ValueError):
            check_intermediate_liveness(
                leaked, {"Tmp"}, lambda s: manifests[s["manifest"]], {}, defs
            )
        overwritten = [{"op": "kernel", "manifest": "w", "buffers": ["Tmp"]}]
        check_intermediate_liveness(
            overwritten, {"Tmp"}, lambda s: manifests[s["manifest"]], {}, defs
        )


class TopKTreeTests(unittest.TestCase):
    def fixture(self):
        descriptions = {
            str(i): dict(op="topk.merge", parameters=dict(sources=s, _row_capacity=256))
            for i, s in enumerate([32, 8, 2])
        }
        steps = [
            dict(op="kernel", manifest=str(i), buffers=[f"b{i}", f"b{i + 1}"], fixed_rows=17)
            for i in range(3)
        ]
        producer = dict(op="kernel", manifest="producer", buffers=["work", "pointers", "active"])
        descriptions["producer"] = dict(
            op="private_rows.indexer_fused_causal_topk",
            parameters=dict(
                length=131072,
                _owner_token_capacity=256,
                _owner_aliases=dict(
                    query_owner="int8", indices_owner="int32", candidates_owner="float32"
                ),
            ),
        )
        batch = dict(
            pointers=dict(pointers=[0, 1, 2]),
            columns=[
                {},
                dict(buffer="lengths", row_bytes=4, row_partition=8),
                dict(buffer="b0", row_bytes=131072, row_partition=8),
            ],
        )
        return steps, producer, descriptions, batch, dict(lengths=dict(bytes=1024))

    def test_complete_tree_retains_row_binding(self):
        from orinfer_build.models.deepseek_v41.fuse_topk import merge_chain

        steps, _, descriptions, _, _ = self.fixture()

        def describe(step):
            return descriptions[step["manifest"]]

        self.assertEqual(merge_chain(steps, 0, describe), steps)
        self.assertIsNone(merge_chain(steps, 1, describe))
        with self.assertRaises(ValueError):
            merge_chain(steps[:-1], 0, describe)
        for key, value in [("fixed_rows", 18), ("buffers", ["other", "b2"])]:
            bad = deepcopy(steps)
            bad[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                merge_chain(bad, 0, describe)

    def test_causal_mask_uses_matching_partitioned_producer_lengths(self):
        from orinfer_build.models.deepseek_v41.fuse_topk import causal_lengths

        steps, producer, descriptions, batch, definitions = self.fixture()

        def describe(step):
            return descriptions[step["manifest"]]

        self.assertEqual(causal_lengths(producer, steps, describe, batch, definitions), "lengths")
        for key, value in [("row_bytes", 8), ("row_partition", 4), ("buffer", "other")]:
            bad = deepcopy(batch)
            bad["columns"][1 if key != "buffer" else 2][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                causal_lengths(producer, steps, describe, bad, definitions)
        descriptions["0"]["parameters"]["selected"] = 256
        with self.assertRaises(ValueError):
            causal_lengths(producer, steps, describe, batch, definitions)
        descriptions["0"]["parameters"]["selected"] = 512
        descriptions["producer"]["parameters"]["length"] = 65536
        with self.assertRaises(ValueError):
            causal_lengths(producer, steps, describe, batch, definitions)

    def test_128_way_four_level_tree_fuses_end_to_end_and_rejects_nested_subchains(self):
        from unittest.mock import patch
        from orinfer_build.models.deepseek_v41 import fuse_topk

        sources_seq = [128, 32, 8, 2]
        descriptions = {
            f"m{i}.json": dict(
                op="topk.merge",
                parameters=dict(sources=s, selected=512, _row_capacity=256),
                operands=[
                    dict(name="candidates", dtype="f32", shape=[256, s, 1024], access="read"),
                    dict(
                        name="out",
                        dtype="f32",
                        shape=[256, (s + 3) // 4, 1024],
                        access="write",
                    ),
                ],
            )
            for i, s in enumerate(sources_seq)
        }
        producer = dict(
            op="kernel", manifest="producer.json", buffers=["work", "pointers", "active"]
        )
        descriptions["producer.json"] = dict(
            op="private_rows.indexer_fused_causal_topk",
            parameters=dict(
                length=128 * 4096,
                _owner_token_capacity=256,
                _owner_aliases=dict(
                    query_owner="int8", indices_owner="int32", candidates_owner="float32"
                ),
            ),
            operands=[],
        )
        merge_steps = [
            dict(op="kernel", manifest=f"m{i}.json", buffers=[f"b{i}", f"b{i + 1}"], fixed_rows=17)
            for i in range(4)
        ]
        full_body = [producer, *merge_steps]

        def describe(step):
            return descriptions[step["manifest"]]

        self.assertEqual(fuse_topk.merge_chain(full_body, 1, describe), merge_steps)
        # Nested 32->8->2 subchain preceded by 128-way merge must not match as a root.
        self.assertIsNone(fuse_topk.merge_chain(full_body, 2, describe))
        with self.assertRaises(ValueError):
            fuse_topk.merge_chain(merge_steps[:-1], 0, describe)

        batch = dict(
            active="active",
            pointers=dict(pointers=[0, 1, 2]),
            columns=[
                dict(buffer="q", row_bytes=4, row_partition=8),
                dict(buffer="lengths", row_bytes=4, row_partition=8),
                dict(buffer="b0", row_bytes=128 * 1024 * 4, row_partition=8),
            ],
        )
        definitions = dict(
            active=dict(name="active", bytes=4),
            lengths=dict(name="lengths", bytes=256 * 4),
            b0=dict(name="b0", bytes=256 * 128 * 1024 * 4),
            b1=dict(name="b1", bytes=256 * 32 * 1024 * 4),
            b2=dict(name="b2", bytes=256 * 8 * 1024 * 4),
            b3=dict(name="b3", bytes=256 * 2 * 1024 * 4),
            b4=dict(name="b4", bytes=256 * 1024 * 4),
        )
        self.assertEqual(
            fuse_topk.causal_lengths(producer, merge_steps, describe, batch, definitions), "lengths"
        )

        model = dict(
            batch=batch,
            ranks=[
                dict(
                    rank=0,
                    buffers=list(definitions.values()),
                    packets=[
                        dict(
                            role="target",
                            batch_decode=False,
                            min_rows=512,
                            rows=512,
                            body=deepcopy(full_body),
                            head=[],
                        )
                    ],
                )
            ],
        )
        captured_tasks = {}

        def fake_compile_and_replace(m, tasks, base, workers, compiler):
            captured_tasks.update(tasks)
            task = next(iter(tasks.values()))
            for rank in m["ranks"]:
                for packet in rank["packets"]:
                    for step in packet["body"]:
                        if step.get("manifest") == task["key"]:
                            step["manifest"] = "compiled/merge_tree_128.json"

        with (
            patch.object(
                fuse_topk,
                "stage_plan",
                return_value=(model, Path("unused"), describe),
            ),
            patch.object(fuse_topk, "compile_and_replace", side_effect=fake_compile_and_replace),
            patch.object(fuse_topk, "finalize_plan", side_effect=lambda *a, **kw: kw["report"]),
        ):
            report = fuse_topk.build(Path("in.json"), Path("out"), workers=1)

        self.assertEqual(report["kernels"], 1)
        self.assertEqual(report["families"], [dict(rank=0, family=512, trees=1)])
        task = next(iter(captured_tasks.values()))
        self.assertEqual(task["module"], "kernels.ascend.topk")
        self.assertEqual(task["name"], "merge_tree")
        self.assertEqual(task["arguments"]["sources"], 128)
        self.assertTrue(task["arguments"]["active_guard"])
        new_body = model["ranks"][0]["packets"][0]["body"]
        self.assertEqual(len(new_body), 2)
        self.assertEqual(new_body[1]["manifest"], "compiled/merge_tree_128.json")
        self.assertEqual(new_body[1]["buffers"], ["b0", "lengths", "b4", "active"])


if __name__ == "__main__":
    unittest.main()
