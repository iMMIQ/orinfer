"""CPU unit tests for DSv4.1 DeepSeek-opt bit-exact plan rewrites."""

import unittest

from orinfer_build.models.deepseek_v41.deepseek_opt import rewrite_model

TEST_ENVIRONMENT = "cpu"


def _k(manifest: str, buffers: list[str], row_expression=None) -> dict:
    step = dict(op="kernel", manifest=manifest, buffers=buffers)
    if row_expression is not None:
        step["row_expression"] = row_expression
    return step


class TestDeepSeekOptRewrite(unittest.TestCase):
    def _build_fixture(self):
        specs = {
            "m_engram_cast": dict(
                op="engram.cast_fp32",
                parameters=dict(rows=4096, width=5120, _row_capacity=4096),
                operands=[
                    dict(name="hidden", access="read"),
                    dict(name="original", access="write"),
                ],
            ),
            "m_engram_gate": dict(
                op="engram.gate",
                parameters=dict(rows=4096, width=5120, _row_capacity=4096),
                operands=[
                    dict(name="hidden", access="read"),
                    dict(name="original", access="read"),
                    dict(name="key", access="read"),
                    dict(name="value", access="read"),
                    dict(name="channel", access="read"),
                    dict(name="mask", access="read"),
                    dict(name="out", access="write"),
                ],
            ),
            "m_mhc_reduce": dict(
                op="vector.mhc_prenorm_reduce",
                parameters=dict(rows=32, width=5120, splits=8, _row_capacity=32),
                operands=[
                    dict(name="partials", access="read"),
                    dict(name="out", access="write"),
                ],
            ),
            "m_mhc_split": dict(
                op="vector.mhc_split_sinkhorn",
                parameters=dict(rows=32, iterations=20, eps=1e-6, _row_capacity=32),
                operands=[
                    dict(name="mixes", access="read"),
                    dict(name="scale", access="read"),
                    dict(name="base", access="read"),
                    dict(name="pre", access="write"),
                    dict(name="post", access="write"),
                    dict(name="comb", access="write"),
                ],
            ),
            "m_norm128": dict(
                op="model_ops.norm",
                parameters=dict(rows=4096, width=128, _row_capacity=4096),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="w", access="read"),
                    dict(name="out", access="write"),
                    dict(name="fp32", access="write"),
                ],
            ),
            "m_rope128": dict(
                op="model_ops.partial_rope",
                parameters=dict(
                    rows=4096, heads=1, dimension=128, inverse=False, _row_capacity=4096
                ),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="cos", access="read"),
                    dict(name="sin", access="read"),
                    dict(name="out", access="write"),
                ],
            ),
            "m_q128": dict(
                op="vector.quantize",
                parameters=dict(rows=4096, width=128, fp16_query_scale=False, _row_capacity=4096),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="out", access="write"),
                    dict(name="scale", access="write"),
                ],
            ),
            "m_conv1": dict(
                op="model_ops.convert",
                parameters=dict(
                    rows=4096,
                    width=1,
                    source_dtype="float32",
                    destination_dtype="float16",
                    _row_capacity=4096,
                ),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="out", access="write"),
                ],
            ),
            "m_rope32": dict(
                op="model_ops.partial_rope",
                parameters=dict(
                    rows=4096,
                    heads=32,
                    dimension=128,
                    inverse=False,
                    batch_heads=True,
                    _row_capacity=4096,
                ),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="cos", access="read"),
                    dict(name="sin", access="read"),
                    dict(name="out", access="write"),
                ],
            ),
            "m_q32": dict(
                op="vector.quantize",
                parameters=dict(
                    rows=131072, width=128, fp16_query_scale=True, tile_rows=32, _row_capacity=4096
                ),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="out", access="write"),
                    dict(name="scale", access="write"),
                ],
            ),
            "m_weights_proj": dict(
                op="dense.projection",
                parameters=dict(rows=4096, output=32, reduction=5120, _row_capacity=4096),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="out", access="write"),
                ],
            ),
            "m_part_i8_r0": dict(
                op="memory.partition_rows",
                parameters=dict(
                    rows=4096,
                    count=512,
                    width=4096,
                    first=0,
                    stride=8,
                    dtype="int8",
                    dynamic_count=True,
                    _row_capacity=4096,
                ),
                operands=[
                    dict(name="src", access="read"),
                    dict(name="dst", access="write"),
                ],
            ),
            "m_part_f16_r0": dict(
                op="memory.partition_rows",
                parameters=dict(
                    rows=4096,
                    count=512,
                    width=32,
                    first=0,
                    stride=8,
                    dtype="float16",
                    dynamic_count=True,
                    _row_capacity=4096,
                ),
                operands=[
                    dict(name="src", access="read"),
                    dict(name="dst", access="write"),
                ],
            ),
            "m_norm5120": dict(
                op="model_ops.norm",
                parameters=dict(rows=4096, width=5120, _row_capacity=4096),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="w", access="read"),
                    dict(name="out", access="write"),
                    dict(name="fp32", access="write"),
                ],
            ),
            "m_q5120": dict(
                op="vector.quantize",
                parameters=dict(rows=4096, width=5120, fp16_query_scale=False, _row_capacity=4096),
                operands=[
                    dict(name="x", access="read"),
                    dict(name="out", access="write"),
                    dict(name="scale", access="write"),
                ],
            ),
            "m_sinkhorn_s20": dict(
                op="vector.mhc_normalized_sinkhorn",
                parameters=dict(
                    rows=4096,
                    width=5120,
                    iterations=20,
                    eps=1e-6,
                    tile_rows=32,
                    splits=20,
                    _row_capacity=4096,
                ),
                operands=[
                    dict(name="mixes", access="read"),
                    dict(name="scale", access="read"),
                    dict(name="base", access="read"),
                    dict(name="pre", access="write"),
                    dict(name="post", access="write"),
                    dict(name="comb", access="write"),
                ],
            ),
            "m_post_pre": dict(
                op="vector.mhc_post_pre",
                parameters=dict(
                    rows=4096, width=5120, tile=5120, reuse_residual=True, _row_capacity=4096
                ),
                operands=[
                    dict(name="layer", access="read"),
                    dict(name="residual", access="read"),
                    dict(name="post", access="read"),
                    dict(name="comb", access="read"),
                    dict(name="out", access="write"),
                    dict(name="mix", access="read"),
                    dict(name="collapsed", access="write"),
                ],
            ),
        }
        buf_names = [
            "res_a",
            "orig",
            "ekey",
            "eval",
            "ech",
            "emask",
            "res_b",
            "hc_p",
            "hc_m",
            "hc_s",
            "hc_b",
            "pre",
            "post",
            "comb",
            "k_in",
            "k_w",
            "k_norm",
            "k_norm_f",
            "cos",
            "sin",
            "k_rope",
            "k_i8",
            "k_sf32",
            "k_sf16",
            "iq_in",
            "iq_rope",
            "iq8",
            "iqs",
            "iq8_part",
            "iqs_part",
            "norm_attn",
            "norm_attn_f",
            "iw",
            "col",
            "w5120",
            "q5120",
            "s5120",
            "layer_out",
        ]
        model = dict(
            batch=dict(inputs=[], outputs=[], columns=[]),
            ranks=[
                dict(
                    rank=0,
                    buffers=[dict(name=b, bytes=4096) for b in buf_names],
                    packets=[
                        dict(
                            role="target",
                            batch_decode=True,
                            min_rows=1,
                            max_rows=None,
                            head=[],
                            body=[
                                _k("m_mhc_reduce", ["hc_p", "hc_m"]),
                                _k("m_mhc_split", ["hc_m", "hc_s", "hc_b", "pre", "post", "comb"]),
                            ],
                        ),
                        dict(
                            role="target",
                            batch_decode=False,
                            min_rows=1,
                            max_rows=12,
                            head=[],
                            body=[
                                _k("m_engram_cast", ["res_a", "orig"]),
                                _k(
                                    "m_engram_gate",
                                    ["res_a", "orig", "ekey", "eval", "ech", "emask", "res_b"],
                                ),
                                _k("m_norm128", ["k_in", "k_w", "k_norm", "k_norm_f"]),
                                _k("m_rope128", ["k_norm", "cos", "sin", "k_rope"]),
                                _k("m_q128", ["k_rope", "k_i8", "k_sf32"]),
                                _k("m_conv1", ["k_sf32", "k_sf16"]),
                                _k("m_norm5120", ["col", "w5120", "norm_attn", "norm_attn_f"]),
                                _k("m_q5120", ["norm_attn", "q5120", "s5120"]),
                                _k("m_rope32", ["iq_in", "cos", "sin", "iq_rope"]),
                                _k("m_q32", ["iq_rope", "iq8", "iqs"]),
                                _k("m_weights_proj", ["norm_attn", "iw"]),
                                _k("m_part_i8_r0", ["iq8", "iq8_part"]),
                                _k("m_part_f16_r0", ["iqs", "iqs_part"]),
                                _k(
                                    "m_sinkhorn_s20",
                                    ["hc_p", "hc_s", "hc_b", "pre", "post", "comb"],
                                ),
                                _k(
                                    "m_post_pre",
                                    ["layer_out", "res_a", "post", "comb", "res_b", "pre", "col"],
                                ),
                            ],
                        ),
                        dict(
                            role="target",
                            batch_decode=False,
                            min_rows=13,
                            max_rows=127,
                            head=[],
                            body=[
                                _k(
                                    "m_sinkhorn_s20",
                                    ["hc_p", "hc_s", "hc_b", "pre", "post", "comb"],
                                ),
                                _k(
                                    "m_post_pre",
                                    ["layer_out", "res_a", "post", "comb", "res_b", "pre", "col"],
                                ),
                            ],
                        ),
                    ],
                )
            ],
        )
        return model, lambda st: specs[st["manifest"]]

    def test_all_fusions_and_packet_scoping(self):
        model, describe = self._build_fixture()
        tasks, stats = rewrite_model(model, describe, pkt2_sinkhorn_tile=2)
        self.assertEqual(stats["engram_fused"], 1)
        self.assertEqual(stats["pkt0_mhc_fused"], 1)
        self.assertEqual(stats["indexer_key_fused"], 1)
        self.assertEqual(stats["indexer_query_part_fused"], 1)
        self.assertEqual(stats["norm_quant_dual_fused"], 1)
        self.assertEqual(stats["mhc_sinkhorn_upgraded"], 2)
        # mhc_post_pre must ONLY be upgraded in Packet 1 (rows<=12), NOT Packet 2 (13..127).
        self.assertEqual(stats["mhc_post_pre_upgraded"], 1)
        pkt1_body = model["ranks"][0]["packets"][1]["body"]
        # 15 steps -> 7 steps (engram 2->1, key 4->1, norm_quant 2->1, iq+part 4->1, weights_proj, sinkhorn, post_pre)
        self.assertEqual(len(pkt1_body), 7)
        # weights_proj preserved cleanly right after fused partial_rope_quant_partition
        self.assertEqual(pkt1_body[4]["manifest"], "m_weights_proj")
        # Packet 2 mhc_post_pre left untouched
        pkt2_body = model["ranks"][0]["packets"][2]["body"]
        self.assertEqual(pkt2_body[1]["manifest"], "m_post_pre")
        # Verify task operators
        ops = {t["operator"] for t in tasks.values()}
        self.assertTrue(
            {
                "engram.gate_bf16",
                "model_ops.norm_rope_quant_f16",
                "model_ops.partial_rope_quant_partition",
                "model_ops.norm_quant_dual",
                "vector.mhc_normalized_sinkhorn",
                "vector.mhc_post_pre",
            }
            <= ops
        )


if __name__ == "__main__":
    unittest.main()
