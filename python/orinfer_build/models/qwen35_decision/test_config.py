"""CPU contract tests for Qwen3.5 d3-code-readout-v1 decision configuration and plan."""

import copy
import unittest

from orinfer_build.contracts.plan import decision_plan
from orinfer_build.models.qwen35_decision.config import (
    configuration,
    signature,
    validate_decision_config,
)


def _sample_config(*, quantized=False):
    layers = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)]
    cfg = {
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": {
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "num_hidden_layers": 32,
            "vocab_size": 248320,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attn_output_gate": True,
            "attention_bias": False,
            "tie_word_embeddings": True,
            "layer_types": layers,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
        },
        "vision_config": {
            "depth": 24,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2560,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": 3,
            "deepstack_visual_indexes": [],
        },
    }
    if quantized:
        cfg["quantization_config"] = {
            "quant_method": "orinfer_e8p_q4_int8",
            "version": 1,
            "rotation": "signed-block128",
            "scale": "fp16-output-row",
            "compute_dtype": "int8_quality",
            "coefficients": [4, 1],
            "basis_tensor": "orinfer.e8p_q4.basis",
            "layout": "u32-low-coarse-high-residual",
            "embedding": "e8p_q4",
            "vision": "e8p_q4",
            "decision": "d3-code-readout-v1-fp32",
        }
    return cfg


def _sample_decision_config():
    return {
        "format_version": 1,
        "format_id": "d3-code-readout-v1",
        "prompt": "d3",
        "attention_mode": "noncausal_full_attention",
        "pooling": "last",
        "temperature": 1.0,
        "codes": ["A", "B", "C"],
    }


class Qwen35DecisionConfigTest(unittest.TestCase):
    def test_validates_bf16_and_quantized_configs(self):
        dc = _sample_decision_config()
        cfg = _sample_config(quantized=False)
        self.assertEqual(configuration(cfg, dc, quantized=False)["hidden_size"], 2560)
        qcfg = _sample_config(quantized=True)
        self.assertEqual(configuration(qcfg, dc, quantized=True)["hidden_size"], 2560)
        self.assertEqual(signature(cfg), signature(qcfg))
        self.assertNotIn("quantization_config", signature(qcfg))

    def test_rejects_bad_decision_config(self):
        for mutate in (
            lambda d: d.__setitem__("format_id", "wrong"),
            lambda d: d.__setitem__("attention_mode", "bidirectional"),
            lambda d: d.__setitem__("codes", ["A"]),
            lambda d: d.__setitem__("codes", ["A", "A"]),
            lambda d: d.__setitem__("temperature", 0.0),
        ):
            dc = copy.deepcopy(_sample_decision_config())
            mutate(dc)
            with self.assertRaises(ValueError):
                validate_decision_config(dc)

    def test_decision_plan_includes_zero_gdn_state_and_vision_program(self):
        cfg = _sample_config(quantized=True)
        metadata = {
            "chunk_tokens": 8192,
            "buffers": [
                {"name": "model.visual.blocks.0.attn.qkv.weight.packed"},
                {"name": "GdnState"},
            ],
            "vision": {"max_patches": 8192},
        }
        plan = decision_plan(cfg, metadata, kernels=[])
        self.assertIn("decision", plan["programs"])
        self.assertIn("vision", plan["programs"])
        zero_ops = [op for op in plan["programs"]["decision"] if op["kind"] == "zero"]
        self.assertEqual(len(zero_ops), 24)
        self.assertEqual(zero_ops[0]["destination"], "GdnState")
        self.assertEqual(zero_ops[0]["bytes"], 32 * 128 * 128 * 4)
        self.assertEqual(plan["row_execution"]["program_capacities"]["decision"], 8192)
        self.assertEqual(plan["row_execution"]["program_capacities"]["vision"], 8192)


if __name__ == "__main__":
    unittest.main()
