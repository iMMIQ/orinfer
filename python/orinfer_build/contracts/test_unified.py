"""CPU contract tests for Schema-3 UnifiedPlan normalization and schema alignment."""

import unittest

from orinfer_build.contracts.unified import (
    UNIFIED_PLAN_SCHEMA_VERSION,
    from_ascend_plan,
    from_cuda_manifest,
    load_schema,
    validate_unified_plan,
)


class UnifiedPlanContractTests(unittest.TestCase):
    def test_schema_file_loads_and_matches_version(self):
        schema = load_schema()
        self.assertEqual(
            schema["properties"]["schema_version"]["const"], UNIFIED_PLAN_SCHEMA_VERSION
        )

    def test_cuda_manifest_normalizes_hybrid_states_and_programs(self):
        manifest = {
            "schema_version": 2,
            "target": "sm_87",
            "max_context": 262144,
            "vocab": 151936,
            "kv_cache": {"buffers": {"k_cache_0": 512}},
            "reset_buffers": ["gdn_state_0"],
            "buffers": [
                {"name": "k_cache_0", "dtype": "i8", "shape": [262144, 512]},
                {"name": "gdn_state_0", "dtype": "f32", "shape": [16, 128, 128]},
            ],
            "programs": {"decode": [{"kind": "kernel", "name": "layer0/attn"}]},
        }
        plan = from_cuda_manifest(manifest, architecture="qwen3_5", compute_policy="int8_quality")
        self.assertEqual(plan["schema_version"], 3)
        self.assertEqual(plan["topology"]["ranks"], 1)
        by_name = {s["buffer"]: s["kind"] for s in plan["states"]}
        self.assertEqual(by_name, {"k_cache_0": "growable_shared", "gdn_state_0": "fixed_snapshot"})

    def test_ascend_plan_validates_collectives_vendor_ops_and_rejects_side_branch_hccl(self):
        states = [
            {
                "buffer": "kv_k_0",
                "kind": "growable_shared",
                "bytes": 262144 * 576,
                "row_bytes": 576,
                "tokens_per_row": 1,
                "circular": False,
                "rollback_supported": True,
                "address_table_column": 0,
            }
        ]
        valid = from_ascend_plan(
            target="ascend910b",
            architecture="deepseek_v41",
            compute_policy="w4a8",
            rank_ids=list(range(8)),
            max_context=262144,
            vocab=129280,
            states=states,
            programs={
                "decode": [
                    {"kind": "branch", "action": "fork"},
                    {
                        "kind": "vendor_op",
                        "op": "aclnnGroupedMatmulV5",
                        "inputs": ["x", "w4"],
                        "outputs": ["y"],
                    },
                    {"kind": "branch", "action": "switch"},
                    {
                        "kind": "collective",
                        "collective": "all_reduce",
                        "input": "y",
                        "output": "y",
                        "count": 5120,
                        "dtype": "bf16",
                    },
                    {"kind": "branch", "action": "join"},
                ]
            },
        )
        validate_unified_plan(valid)

        bad = dict(valid)
        bad["programs"] = {
            "decode": [
                {"kind": "branch", "action": "fork"},
                {
                    "kind": "collective",
                    "collective": "all_reduce",
                    "input": "y",
                    "output": "y",
                    "count": 5120,
                    "dtype": "bf16",
                },
                {"kind": "branch", "action": "switch"},
                {"kind": "kernel", "name": "norm"},
                {"kind": "branch", "action": "join"},
            ]
        }
        with self.assertRaisesRegex(ValueError, "side branch"):
            validate_unified_plan(bad)
