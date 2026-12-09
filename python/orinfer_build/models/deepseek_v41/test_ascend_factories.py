"""Ascend offline checks for published DSv4.1 kernel factory resolution."""

from importlib import import_module
from inspect import signature
import json
import os
from pathlib import Path
import unittest

TEST_ENVIRONMENT = "ascend"


class AscendFactoryResolutionTests(unittest.TestCase):
    def test_copy_words_rebuild_task_resolves_and_preserves_abi(self):
        from orinfer_build.models.deepseek_v41.build import kernel_rebuild_task

        spec = dict(
            op="private_rows.copy_words",
            operands=[
                dict(name="OwnerWork", dtype="i32", shape=[8192, 2], access="read"),
                dict(name="OwnerPointers", dtype="u64", shape=[4096, 3], access="read"),
                dict(name="PacketActive", dtype="i32", shape=[1], access="read"),
            ],
            parameters=dict(
                max_spans=4096,
                chunk=2048,
                _owner_aliases=dict(src_owner="int32", dst_owner="int32"),
                _owner_writes=["dst"],
                _row_capacity=4096,
                _grid_limit=64,
            ),
        )
        task = kernel_rebuild_task(spec, "@copy")
        self.assertEqual(task["module"], "kernels.ascend.memory")
        self.assertEqual(task["name"], "copy_words")
        self.assertEqual(task["operator"], "private_rows.copy_words")
        self.assertEqual(task["arguments"], dict(chunk=2048, rows=4096))
        self.assertEqual(task["columns"], dict(src=0, dst=1))
        self.assertEqual(task["owners"], 4096)
        self.assertEqual(task["table_columns"], 2)
        self.assertEqual(task["metadata"]["max_spans"], 4096)
        factory = getattr(import_module(task["module"]), task["name"])
        signature(factory).bind(**task["arguments"])

    def test_restored_production_factories_bind_arguments(self):
        from orinfer_build.models.deepseek_v41.build import kernel_rebuild_task

        cases = [
            dict(
                op="transport.pack_pair_fp32",
                operands=[],
                parameters=dict(rows=128, width=512, ranks=8, _row_capacity=128),
            ),
            dict(
                op="transport.unpack_pair_fp32",
                operands=[],
                parameters=dict(rows=128, width=512, ranks=8, _row_capacity=128),
            ),
            dict(
                op="floating.reduce_partials",
                operands=[],
                parameters=dict(rows=128, output=16160, splits=8, _row_capacity=128),
            ),
            dict(
                op="floating.direct_bf16",
                operands=[],
                parameters=dict(rows=128, output=16160, reduction=256, _row_capacity=128),
            ),
            dict(
                op="dense.projection",
                operands=[],
                parameters=dict(
                    rows=128,
                    output=512,
                    reduction=5120,
                    mma_pipe=True,
                    unit_scale=True,
                    _row_capacity=128,
                ),
            ),
            dict(
                op="vector.mhc_normalized_sinkhorn",
                operands=[],
                parameters=dict(
                    rows=128,
                    width=5120,
                    splits=10,
                    tile_rows=8,
                    fast_sync=True,
                    _row_capacity=128,
                ),
            ),
            dict(
                op="private_rows.indexer_fused_causal_topk",
                operands=[
                    dict(name="OwnerWork", dtype="i32", shape=[8192, 2], access="read"),
                    dict(name="OwnerPointers", dtype="u64", shape=[32, 7], access="read"),
                    dict(name="PacketActive", dtype="i32", shape=[1], access="read"),
                ],
                parameters=dict(
                    rows=256,
                    length=128 * 4096,
                    _owner_token_capacity=256,
                    _owner_aliases=dict(
                        query_owner="int8",
                        scales_owner="float16",
                        weights_owner="bfloat16",
                        keys_owner="int8",
                        key_scales_owner="float16",
                        indices_owner="int32",
                    ),
                    _owner_access=[dict(column=i, write=(i == 5)) for i in range(6)],
                ),
            ),
            dict(
                op="private_rows.attention_fused_selected_int8",
                operands=[
                    dict(name="OwnerWork", dtype="i32", shape=[8192, 2], access="read"),
                    dict(name="OwnerPointers", dtype="u64", shape=[32, 2], access="read"),
                    dict(name="PacketActive", dtype="i32", shape=[1], access="read"),
                ],
                parameters=dict(
                    rows=256,
                    capacity=524288,
                    compressed_capacity=65536,
                    heads=8,
                    _owner_token_capacity=256,
                    _owner_aliases=dict(query_owner="bfloat16"),
                    _owner_access=[dict(column=0, write=False)],
                ),
            ),
        ]
        for spec in cases:
            task = kernel_rebuild_task(spec, spec["op"])
            factory = getattr(import_module(task["module"]), task["name"])
            signature(factory).bind(**task["arguments"])

    def test_optional_published_plan_manifests_all_resolve(self):
        plan_env = os.environ.get("ORINFER_A2_PUBLISHED_PLAN")
        if not plan_env:
            return
        from orinfer_build.models.deepseek_v41.build import kernel_rebuild_task
        from orinfer_build.models.deepseek_v41.publication import manifests

        plan = Path(plan_env)
        for path in manifests(json.loads(plan.read_text())):
            spec = json.loads((plan.parent / path).read_text())
            task = kernel_rebuild_task(spec, path)
            factory = getattr(import_module(task["module"]), task["name"])
            signature(factory).bind(**task["arguments"])


if __name__ == "__main__":
    unittest.main()
