"""Arithmetic, vision, and readout contract for Qwen3.5 d3-code-readout-v1 models."""

import copy
import math

ROTATED_W8_LAYERS: list[int] = []

TEXT_VARIANTS = {
    2048: dict(
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        tie_word_embeddings=True,
    ),
    2560: dict(
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        tie_word_embeddings=True,
    ),
    4096: dict(
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        tie_word_embeddings=False,
    ),
}


def configuration(config, decision_config=None, *, quantized=False):
    if config.get("model_type") != "qwen3_5":
        raise ValueError("Expected Qwen3.5 decision checkpoint")
    if bool(config.get("quantization_config")) != quantized:
        raise ValueError(
            "Expected completed E8P checkpoint" if quantized else "Expected original BF16"
        )
    t = config.get("text_config", {})
    hidden = t.get("hidden_size")
    if hidden not in TEXT_VARIANTS:
        raise ValueError(f"Unsupported Qwen3.5 decision hidden_size={hidden}")
    expected = dict(
        TEXT_VARIANTS[hidden],
        vocab_size=248320,
        head_dim=256,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attn_output_gate=True,
        attention_bias=False,
    )
    layers = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(expected["num_hidden_layers"])
    ]
    for key, value in expected.items():
        if t.get(key) != value or type(t.get(key)) is not type(value):
            raise ValueError(f"Unsupported Qwen3.5 decision text_config.{key}")
    if t.get("layer_types") != layers:
        raise ValueError("Unsupported Qwen3.5 decision layer_types")
    rope = t.get("rope_parameters", {})
    expected_rope = dict(
        rope_type="default",
        rope_theta=10000000,
        partial_rotary_factor=0.25,
        mrope_section=[11, 11, 10],
        mrope_interleaved=True,
    )
    for key, value in expected_rope.items():
        if rope.get(key) != value:
            raise ValueError(f"Unsupported Qwen3.5 decision rope_parameters.{key}")
    v = config.get("vision_config", {})
    from orinfer_build.contracts.vision import validate_vision

    validate_vision(v, hidden)
    for key in ("image_token_id", "vision_start_token_id", "vision_end_token_id"):
        if type(config.get(key)) is not int or not 0 <= config[key] < expected["vocab_size"]:
            raise ValueError(f"Unsupported Qwen3.5 decision {key}")
    if quantized:
        q = config["quantization_config"]
        for key, value in dict(
            quant_method="orinfer_e8p_q4_int8",
            version=1,
            rotation="signed-block128",
            scale="fp16-output-row",
            compute_dtype="int8_quality",
            coefficients=[4, 1],
            basis_tensor="orinfer.e8p_q4.basis",
            layout="u32-low-coarse-high-residual",
            embedding="e8p_q4",
            vision="e8p_q4",
            decision="d3-code-readout-v1-fp32",
        ).items():
            if q.get(key) != value:
                raise ValueError(f"Unsupported Qwen3.5 decision quantization_config.{key}")
    if decision_config is not None:
        validate_decision_config(decision_config)
    return t


def validate_decision_config(dc):
    if dc.get("format_id") != "d3-code-readout-v1":
        raise ValueError(f"Unsupported decision format_id: {dc.get('format_id')}")
    if dc.get("prompt") != "d3":
        raise ValueError(f"Unsupported decision prompt family: {dc.get('prompt')}")
    if dc.get("attention_mode") not in ("causal", "noncausal_full_attention"):
        raise ValueError(f"Unsupported decision attention_mode: {dc.get('attention_mode')}")
    if dc.get("pooling") != "last":
        raise ValueError(f"Unsupported decision pooling: {dc.get('pooling')}")
    codes = dc.get("codes")
    if (
        not isinstance(codes, list)
        or not 2 <= len(codes) <= 255
        or any(not isinstance(c, str) or not c for c in codes)
        or len(set(codes)) != len(codes)
    ):
        raise ValueError("Invalid decision answer codes")
    temp = dc.get("temperature", 1.0)
    if not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp <= 0:
        raise ValueError("Invalid decision temperature")
    return dc


def signature(config):
    """Pin arithmetic and vision config fields (excluding quantization_config)."""
    return copy.deepcopy({k: v for k, v in config.items() if k != "quantization_config"})
