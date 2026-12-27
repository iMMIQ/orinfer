"""CPU unit tests for Schema-3 CompiledPlan offline builders."""

import unittest

from orinfer_build.contracts.plan import (
    build_row_variants,
    encoder_plan,
    qwen_rows_plan,
    refresh_row_variants,
    wemm_embed_plan,
)


class CompiledPlanTests(unittest.TestCase):
    def test_row_variants_parse_rows_skip_and_choices(self):
        programs = {
            "prefill": [
                {"kind": "kernel", "name": "m/layer0/proj"},
                {"kind": "kernel", "name": "m/layer0/norm"},
            ]
        }
        kernels = [
            "m/layer0/proj",
            "m/layer0/proj/rows/1-8",
            "m/layer0/proj/choice/9-64/1/k0",
            "m/layer0/proj/choice/9-64/1/k1",
            "m/layer0/norm",
            "m/layer0/norm/skip/1-1",
        ]
        rows = build_row_variants(programs, kernels, capacity=128)
        self.assertEqual(rows["capacity"], 128)
        self.assertEqual(rows["programs"], ["prefill"])
        self.assertEqual(
            rows["variants"]["m/layer0/proj"],
            [
                {
                    "min_rows": 1,
                    "max_rows": 8,
                    "multiple_of": 1,
                    "kernels": ["m/layer0/proj/rows/1-8"],
                },
                {
                    "min_rows": 9,
                    "max_rows": 64,
                    "multiple_of": 1,
                    "kernels": [
                        "m/layer0/proj/choice/9-64/1/k0",
                        "m/layer0/proj/choice/9-64/1/k1",
                    ],
                },
            ],
        )
        self.assertEqual(
            rows["variants"]["m/layer0/norm"],
            [{"min_rows": 1, "max_rows": 1, "multiple_of": 1, "kernels": []}],
        )

    def test_encoder_plan_covers_nemotron_and_reranker(self):
        nemotron = encoder_plan(
            "nemotron_embed",
            {"chunk_tokens": 512, "embedding": {"max_patches": 1024, "rows": {}}},
            [{"name": "nemotron/text/layer0/qkv/rows/1-16"}],
        )
        self.assertEqual(sorted(nemotron["programs"]), ["embed", "embed_vision"])
        self.assertEqual(nemotron["row_execution"]["capacity"], 1024)
        self.assertIn("nemotron/text/layer0/qkv", nemotron["row_execution"]["variants"])

        reranker = encoder_plan(
            "qwen3_reranker",
            {"chunk_tokens": 2048, "reranking": {"rows": {}}},
            [],
        )
        self.assertEqual(sorted(reranker["programs"]), ["rerank"])
        self.assertEqual(reranker["row_execution"]["capacity"], 2048)

        qwen3_kernels = [
            {"name": f"qwen3_embed/layer{layer}/rotate_down"}
            for layer in range(36)
            if layer not in (6, 35)
        ] + [{"name": "qwen3_embed/layer0/qkv/rows/1-16"}]
        qwen3 = encoder_plan(
            "qwen3_embed",
            {"chunk_tokens": 4096, "embedding": {"max_patches": 0, "rows": {}}},
            qwen3_kernels,
        )
        self.assertEqual(sorted(qwen3["programs"]), ["embed"])
        qwen3_ops = [op["name"] for op in qwen3["programs"]["embed"]]
        self.assertIn("qwen3_embed/embedding", qwen3_ops)
        self.assertIn("qwen3_embed/layer0/rotate_down", qwen3_ops)
        self.assertNotIn("qwen3_embed/layer6/rotate_down", qwen3_ops)
        self.assertNotIn("qwen3_embed/layer35/rotate_down", qwen3_ops)
        self.assertIn("qwen3_embed/last_token_normalize", qwen3_ops)
        self.assertEqual(qwen3["row_execution"]["capacity"], 4096)
        self.assertIn("qwen3_embed/layer0/qkv", qwen3["row_execution"]["variants"])

    def test_wemm_embed_plan_emits_split_kv_and_w8_vision(self):
        cfg = {
            "text_config": {
                "layer_types": ["linear_attention", "full_attention", "full_attention"]
            },
            "vision_config": {"depth": 1},
            "quantization_config": {"vision": "w8-rotated", "rotated_w8_layers": [0, 2]},
        }
        metadata = {
            "chunk_tokens": 1024,
            "vision": {"max_patches": 2048},
            "buffers": [
                {"name": "model.visual.blocks.0.attn.qkv.weight.int8"},
                {"name": "model.visual.blocks.0.attn.proj.weight.int8"},
                {"name": "model.visual.blocks.0.mlp.linear_fc1.weight.int8"},
                {"name": "model.visual.blocks.0.mlp.linear_fc2.weight.int8"},
                {"name": "model.visual.merger.linear_fc1.weight.int8"},
                {"name": "model.visual.merger.linear_fc2.weight.int8"},
            ],
        }
        plan = wemm_embed_plan(cfg, metadata, [])
        self.assertEqual(sorted(plan["programs"]), ["embed", "vision"])
        embed_ops = [op["name"] for op in plan["programs"]["embed"]]
        self.assertIn("wemm_embed/begin/special_embed", embed_ops)
        self.assertIn("wemm_embed/layer0/gated_norm_rotate_a8", embed_ops)
        self.assertIn("wemm_embed/layer1/q", embed_ops)
        self.assertIn("wemm_embed/layer1/kv", embed_ops)
        self.assertIn("wemm_embed/layer2/qkv", embed_ops)
        self.assertIn("wemm_embed/end/final_norm_l2", embed_ops)
        vis_ops = [op["name"] for op in plan["programs"]["vision"]]
        self.assertIn("wemm_embed/vision/layer0/qkv_rotate", vis_ops)
        self.assertNotIn("wemm_embed/vision/layer0/qkv_unpack", vis_ops)

        batched_meta = dict(
            metadata,
            vision={"max_patches": 2048, "batch": {"alignment": 64, "ranges": "VR", "grids": "VG"}},
        )
        batched_plan = wemm_embed_plan(cfg, batched_meta, [])
        bvis_ops = [op["name"] for op in batched_plan["programs"]["vision"]]
        self.assertIn("wemm_embed/vision/layer0/norm1_rotate", bvis_ops)
        self.assertIn("wemm_embed/vision/end/merger_res2_norm_rotate", bvis_ops)
        self.assertNotIn("wemm_embed/vision/layer0/residual1", bvis_ops)
        self.assertNotIn("wemm_embed/vision/layer0/rope", bvis_ops)

    def test_qwen_rows_plan_emits_programs_stages_kv_growth_and_refresh(self):
        config = {
            "model_type": "qwen3_5_text",
            "hidden_size": 16,
            "layer_types": ["linear_attention", "full_attention"],
        }
        metadata = {
            "token": "Token",
            "input": "Input",
            "logits": "Logits",
            "position": "Step",
            "vocab": 32,
            "buffers": [
                {"name": "Hidden", "dtype": "f16", "shape": [4096, 16], "data": None},
                {"name": "QwenBatchPointers", "dtype": "u64", "shape": [128], "data": None},
            ],
            "kv_cache": {"buffers": {"L1_KPages": 32}, "prefill_workspace": {}},
            "batch_layout": {
                "layers": ["linear_attention", "full_attention"],
                "hidden": 16,
                "row_strides": {},
            },
        }
        kernels = [
            {"name": "qwen_rows/layer0/pre/qkv"},
            {"name": "qwen_rows/layer0/pre/qkv/rows/1-4"},
        ]
        plan = qwen_rows_plan("qwen3_5", config, metadata, kernels)
        self.assertIn("prefill", plan["programs"])
        self.assertIn("decode", plan["programs"])
        self.assertIn("head", plan["programs"])
        self.assertEqual(plan["prefill_plans"][0]["stages"], ["prefill/stage0"])
        self.assertEqual(
            plan["state_pointer_table"], {"buffer": "QwenBatchPointers", "max_rows": 128}
        )
        self.assertIn("qwen_rows/layer0/pre/qkv", plan["row_execution"]["variants"])
        refresh_row_variants(plan, [{"name": "qwen_rows/layer0/pre/qkv/rows/1-8"}])
        self.assertEqual(
            plan["row_execution"]["variants"]["qwen_rows/layer0/pre/qkv"][0]["max_rows"], 8
        )


if __name__ == "__main__":
    unittest.main()
