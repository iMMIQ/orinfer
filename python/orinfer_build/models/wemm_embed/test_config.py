"""Unit tests for WeMM-Embedding-2B arithmetic contract and S3 precision policy."""

import copy
import unittest

from orinfer_build.models.wemm_embed.config import (
    MATRYOSHKA_DIMENSIONS,
    POLICY,
    ROPE,
    ROTATED_W8_LAYERS,
    SPECIAL_FP16_TOKENS,
    TEXT,
    TOKEN_IDS,
    VISION,
    configuration,
    s3_policy,
    signature,
)


def _sample_config(*, quantized=False):
    layers = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(TEXT["num_hidden_layers"])
    ]
    cfg = dict(
        architectures=["Qwen3_5ForConditionalGeneration"],
        model_type="qwen3_5",
        dtype="bfloat16",
        tie_word_embeddings=False,
        matryoshka_dimensions=list(MATRYOSHKA_DIMENSIONS),
        **TOKEN_IDS,
        text_config=dict(
            **TEXT,
            layer_types=layers,
            rope_parameters=dict(ROPE),
            tie_word_embeddings=False,
            max_position_embeddings=262144,
        ),
        vision_config=dict(VISION),
    )
    if quantized:
        cfg["quantization_config"] = dict(
            quant_method="orinfer_e8p_q4_int8",
            version=1,
            coefficients=[4, 1],
            rotation="signed-block128",
            scale="fp16-output-row",
            compute_dtype="int8_quality",
            basis_tensor="orinfer.e8p_q4.basis",
            layout="u32-low-coarse-high-residual",
            policy=POLICY,
            embedding="e8p_q4_special_fp16",
            vision="w8-rotated",
            out_proj="w8-rotated",
            kv_proj="w8-rotated",
            lm_head="dropped",
            rotated_w8_layers=list(ROTATED_W8_LAYERS),
            special_fp16_token_ids=[248077, 248045, 248046, 248053, 248054, 248056, 248057],
        )
    return cfg


class WemmEmbedConfigTests(unittest.TestCase):
    def test_validates_original_and_quantized_contracts(self):
        orig = _sample_config(quantized=False)
        quant = _sample_config(quantized=True)
        configuration(orig, quantized=False)
        configuration(quant, quantized=True)
        self.assertEqual(signature(orig), signature(quant))
        self.assertNotIn("quantization_config", signature(quant))

        bad = copy.deepcopy(quant)
        bad["quantization_config"]["rotated_w8_layers"] = [0, 1]
        with self.assertRaises(ValueError):
            configuration(bad, quantized=True)

        bad_vocab = copy.deepcopy(orig)
        bad_vocab["text_config"]["vocab_size"] = 248320
        with self.assertRaises(ValueError):
            configuration(bad_vocab, quantized=False)

    def test_s3_policy_assigns_expected_codecs(self):
        cases = [
            ("lm_head.weight", [248078, 2048], "skip"),
            ("model.language_model.embed_tokens.weight", [248078, 2048], "e8p-q4"),
            ("model.visual.pos_embed.weight", [2304, 1024], "original"),
            ("model.visual.patch_embed.proj.weight", [1024, 3, 2, 16, 16], "original"),
            ("model.visual.blocks.0.attn.qkv.weight", [3072, 1024], "w8-rotated"),
            ("model.visual.blocks.23.mlp.linear_fc2.weight", [1024, 4096], "w8-rotated"),
            ("model.visual.merger.linear_fc1.weight", [4096, 4096], "w8-rotated"),
            ("model.visual.merger.linear_fc2.weight", [2048, 4096], "w8-rotated"),
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                [6144, 2048],
                "w8-rotated",
            ),
            ("model.language_model.layers.0.linear_attn.in_proj_a.weight", [16, 2048], "original"),
            (
                "model.language_model.layers.1.linear_attn.in_proj_qkv.weight",
                [6144, 2048],
                "e8p-q4",
            ),
            (
                "model.language_model.layers.1.linear_attn.out_proj.weight",
                [2048, 2048],
                "w8-rotated",
            ),
            ("model.language_model.layers.1.mlp.down_proj.weight", [2048, 6144], "e8p-q4"),
            ("model.language_model.layers.3.self_attn.q_proj.weight", [4096, 2048], "e8p-q4"),
            ("model.language_model.layers.3.self_attn.k_proj.weight", [512, 2048], "w8-rotated"),
            ("model.language_model.layers.3.self_attn.v_proj.weight", [512, 2048], "w8-rotated"),
            ("model.language_model.layers.3.self_attn.o_proj.weight", [2048, 2048], "w8-rotated"),
            ("model.language_model.layers.3.mlp.gate_proj.weight", [6144, 2048], "e8p-q4"),
            ("model.language_model.layers.5.mlp.up_proj.weight", [6144, 2048], "w8-rotated"),
            ("model.language_model.layers.19.self_attn.q_proj.weight", [4096, 2048], "w8-rotated"),
            ("model.language_model.layers.23.mlp.down_proj.weight", [2048, 6144], "w8-rotated"),
            ("model.language_model.norm.weight", [2048], "original"),
        ]
        for name, shape, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(s3_policy(name, dict(dtype="BF16", shape=shape)), expected)
        self.assertEqual(len(SPECIAL_FP16_TOKENS), 7)


if __name__ == "__main__":
    unittest.main()
