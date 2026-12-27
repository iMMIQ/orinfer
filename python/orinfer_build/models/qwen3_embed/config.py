"""Fixed arithmetic and embedding contract for CLM-v0.1-8B (Qwen3-8B last-token encoder)."""

import copy

EXPECTED = dict(
    model_type="qwen3",
    architectures=["Qwen3ForCausalLM"],
    hidden_size=4096,
    intermediate_size=12288,
    num_hidden_layers=36,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=151936,
    rms_norm_eps=1e-6,
    hidden_act="silu",
    attention_bias=False,
    tie_word_embeddings=False,
    rope_theta=1000000,
    rope_scaling=None,
    sliding_window=None,
    use_sliding_window=False,
)


def configuration(config, *, quantized=False):
    for key, value in EXPECTED.items():
        if config.get(key) != value or type(config.get(key)) is not type(value):
            raise ValueError(f"Unsupported Qwen3-8B CLM embedder {key}")
    if bool(config.get("quantization_config")) != quantized:
        raise ValueError(
            "Expected completed E8P-HQ v3 checkpoint" if quantized else "Expected original BF16"
        )
    if quantized:
        q = config["quantization_config"]
        if q.get("policy") != "clm-qwen3-8b-e8p-hq-v3":
            raise ValueError("Unsupported CLM Qwen3-8B precision policy")
        if q.get("embedding") not in ("w8", "e8p_q4"):
            raise ValueError("Unsupported CLM embedding precision")
        if q.get("o_proj", "w8") not in ("w8", "w8_rotated"):
            raise ValueError("Unsupported CLM o_proj precision")
        if q.get("sign_scope", "global") not in ("global", "per_layer"):
            raise ValueError("Unsupported CLM sign_scope")
        if q.get("q2_mlp_layers") or q.get("q2_attn_layers"):
            raise ValueError("Mixed Q2 layers require a dedicated Q2 builder path")
        layers = q.get("rotated_w8_layers", [])
        if not isinstance(layers, list) or any(
            type(x) is not int or not 0 <= x < 36 for x in layers
        ):
            raise ValueError("Invalid rotated_w8_layers")
        a16_down = q.get("a16_down_layers", [])
        if not isinstance(a16_down, list) or any(
            type(x) is not int or not 0 <= x < 36 for x in a16_down
        ):
            raise ValueError("Invalid a16_down_layers")
    return config


def signature(config):
    return copy.deepcopy({k: v for k, v in config.items() if k != "quantization_config"})
