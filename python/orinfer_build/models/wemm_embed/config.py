"""Fixed arithmetic, vision, and S3 E8P Q4A8 quantization contract for WeMM-Embedding-2B."""

import copy

from orinfer_build.contracts.vision import validate_vision

POLICY = "wemm-embed-e8p-q4a8-s3-v1"
ROTATED_W8_LAYERS = [0, 5, 19, 23]
SPECIAL_FP16_TOKENS = [
    "<embedding>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
]
MATRYOSHKA_DIMENSIONS = [64, 128, 256, 512, 1024, 2048]

TEXT = dict(
    model_type="qwen3_5_text",
    hidden_size=2048,
    intermediate_size=6144,
    num_hidden_layers=24,
    num_attention_heads=8,
    num_key_value_heads=2,
    head_dim=256,
    linear_num_key_heads=16,
    linear_num_value_heads=16,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    vocab_size=248078,
    rms_norm_eps=1e-6,
    hidden_act="silu",
    attn_output_gate=True,
    attention_bias=False,
    partial_rotary_factor=0.25,
)

ROPE = dict(
    rope_type="default",
    rope_theta=10000000,
    partial_rotary_factor=0.25,
    mrope_section=[11, 11, 10],
    mrope_interleaved=True,
)

VISION = dict(
    depth=24,
    hidden_size=1024,
    intermediate_size=4096,
    num_heads=16,
    in_channels=3,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
    num_position_embeddings=2304,
    out_hidden_size=2048,
    hidden_act="gelu_pytorch_tanh",
    deepstack_visual_indexes=[],
)

TOKEN_IDS = dict(
    image_token_id=248056,
    vision_start_token_id=248053,
    vision_end_token_id=248054,
    video_token_id=248057,
)


def s3_policy(name, info):
    """Measured S3 precision policy for WeMM-Embedding-2B (~5.20 bpw active)."""
    if name == "lm_head.weight":
        return "skip"
    shape = info["shape"]
    if (
        info["dtype"] != "BF16"
        or len(shape) != 2
        or shape[-1] % 128
        or min(shape) < 128
        or name == "model.visual.pos_embed.weight"
        or "norm" in name
    ):
        return "original"
    if name.startswith(("model.visual.blocks.", "model.visual.merger.")):
        return "w8-rotated"
    if name.endswith(
        (
            "linear_attn.out_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
        )
    ):
        return "w8-rotated"
    if any(name.startswith(f"model.language_model.layers.{layer}.") for layer in ROTATED_W8_LAYERS):
        return "w8-rotated"
    return "e8p-q4"


def configuration(config, *, quantized=False):
    if config.get("model_type") != "qwen3_5" or config.get("architectures") != [
        "Qwen3_5ForConditionalGeneration"
    ]:
        raise ValueError("Expected WeMM-Embedding-2B Qwen3_5ForConditionalGeneration checkpoint")
    if bool(config.get("quantization_config")) != quantized:
        raise ValueError(
            "Expected completed E8P checkpoint" if quantized else "Expected original BF16"
        )
    t = config.get("text_config", {})
    for key, value in TEXT.items():
        if t.get(key) != value or type(t.get(key)) is not type(value):
            raise ValueError(f"Unsupported WeMM text_config.{key}")
    expected_layers = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(TEXT["num_hidden_layers"])
    ]
    if t.get("layer_types") != expected_layers:
        raise ValueError("Unsupported WeMM layer_types")
    rope = t.get("rope_parameters", {})
    for key, value in ROPE.items():
        if rope.get(key) != value:
            raise ValueError(f"Unsupported WeMM rope_parameters.{key}")
    v = config.get("vision_config", {})
    validate_vision(v, TEXT["hidden_size"])
    for key, value in VISION.items():
        if v.get(key) != value:
            raise ValueError(f"Unsupported WeMM vision_config.{key}")
    for key, value in TOKEN_IDS.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported WeMM {key}")
    if config.get("matryoshka_dimensions") != MATRYOSHKA_DIMENSIONS:
        raise ValueError("Unsupported WeMM matryoshka_dimensions")
    if quantized:
        q = config["quantization_config"]
        for key, value in dict(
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
            rotated_w8_layers=ROTATED_W8_LAYERS,
        ).items():
            if q.get(key) != value:
                raise ValueError(f"Unsupported WeMM quantization_config.{key}")
        special = q.get("special_fp16_token_ids")
        if (
            not isinstance(special, list)
            or len(special) != len(SPECIAL_FP16_TOKENS)
            or any(type(i) is not int or not 0 <= i < TEXT["vocab_size"] for i in special)
            or len(set(special)) != len(special)
        ):
            raise ValueError("Unsupported WeMM special_fp16_token_ids")
    return t


def signature(config):
    """Pin every model arithmetic and multimodal field, excluding quantization metadata."""
    return copy.deepcopy({k: v for k, v in config.items() if k != "quantization_config"})
