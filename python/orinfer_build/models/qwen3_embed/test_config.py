"""CPU unit tests for the Qwen3-8B (CLM-v0.1-8B) embedding configuration contract."""

import copy
import unittest

from orinfer_build.models.qwen3_embed.config import EXPECTED, configuration, signature


def sample_config(*, quantized=False):
    cfg = copy.deepcopy(EXPECTED)
    if quantized:
        cfg["quantization_config"] = {
            "quant_method": "orinfer_e8p_q4_int8",
            "policy": "clm-qwen3-8b-e8p-hq-v3",
            "embedding": "w8",
            "o_proj": "w8_rotated",
            "sign_scope": "per_layer",
            "rotated_w8_layers": [0, 1, 2, 3, 6, 16, 34, 35],
            "a16_down_layers": [6, 34, 35],
        }
    return cfg


class Qwen3EmbedConfigTests(unittest.TestCase):
    def test_accepts_bf16_and_quantized_configs(self):
        bf16 = configuration(sample_config(quantized=False), quantized=False)
        quant = configuration(sample_config(quantized=True), quantized=True)
        self.assertEqual(signature(quant), signature(bf16))
        self.assertNotIn("quantization_config", signature(quant))

    def test_rejects_mismatched_policy_and_invalid_layers(self):
        bad_policy = sample_config(quantized=True)
        bad_policy["quantization_config"]["policy"] = "other"
        with self.assertRaises(ValueError):
            configuration(bad_policy, quantized=True)

        bad_layer = sample_config(quantized=True)
        bad_layer["quantization_config"]["a16_down_layers"] = [36]
        with self.assertRaises(ValueError):
            configuration(bad_layer, quantized=True)

        bad_embed = sample_config(quantized=True)
        bad_embed["quantization_config"]["embedding"] = "fp16"
        with self.assertRaises(ValueError):
            configuration(bad_embed, quantized=True)

        bad_scope = sample_config(quantized=True)
        bad_scope["quantization_config"]["sign_scope"] = "layerwise"
        with self.assertRaises(ValueError):
            configuration(bad_scope, quantized=True)


if __name__ == "__main__":
    unittest.main()
