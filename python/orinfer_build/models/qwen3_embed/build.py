"""Build a complete-sequence causal Qwen3-8B E8P-HQ v3 last-token embedding SM87 execution package."""

from orinfer_build.compiler.compile import primitive
from orinfer_build.models.encoder import Projections, encoder_parser
from orinfer_build.models.qwen3_embed.config import configuration, signature
from orinfer_build.packaging.publication import atomic_model


class Builder(Projections):
    kernel_prefix = "qwen3_embed"
    norm_epsilon = 1e-6

    def __init__(self, args, root):
        self.init_encoder(
            args,
            root,
            validate_config=configuration,
            capacity=args.context,
            patches=0,
            identity_key="embed_capacity",
            identity_value=args.context,
            sign_widths=(4096, 12288),
        )
        self.qcfg = self.config["quantization_config"]
        self.o_rotated = self.qcfg.get("o_proj", "w8") == "w8_rotated"
        self.embed_w8 = self.qcfg.get("embedding", "w8") == "w8"
        self.a16_down_layers = {int(x) for x in self.qcfg.get("a16_down_layers", [])}
        self.sign_scope = self.qcfg.get("sign_scope", "global")
        self.layer_signs_4096 = {}
        self.layer_signs_12288 = {}
        if self.sign_scope == "per_layer":
            for layer in range(36):
                k4 = f"orinfer.rotation.layer_{layer:02d}.k4096.signs"
                k12 = f"orinfer.rotation.layer_{layer:02d}.k12288.signs"
                self.layer_signs_4096[layer] = (
                    self.w.immutable(k4) if k4 in self.w.index["weight_map"] else self.signs[4096]
                )
                self.layer_signs_12288[layer] = (
                    self.w.immutable(k12)
                    if k12 in self.w.index["weight_map"]
                    else self.signs[12288]
                )
        self.row_workspace()
        self.workspace()
        self.text()

    def workspace(self):
        for name, dtype, shape in [
            ("Input", "i32", [self.capacity]),
            ("Length", "i32", [1]),
            ("Control", "i32", [1]),
            ("Embedding", "f32", [128, 4096]),
            ("THidden", "f16", [self.capacity, 4096]),
            ("TNorm", "f16", [self.capacity, 4096]),
            ("TQKV", "f16", [self.capacity, 6144]),
            ("TQ", "f16", [self.capacity, 4096]),
            ("TK", "f16", [self.capacity, 1024]),
            ("TValue", "f16", [self.capacity, 1024]),
            ("TAttention", "f16", [self.capacity, 4096]),
            ("TProduct", "f16", [self.capacity, 4096]),
            ("TGateUp", "f16", [self.capacity, 24576]),
            ("TFFN", "f16", [self.capacity, 12288]),
            ("A8", "i8", [self.capacity * 12288]),
            ("AS", "f16", [self.capacity]),
        ]:
            self.w.fixed(name, dtype, shape)
        import torch
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        cfg = Qwen3Config(**{k: v for k, v in self.config.items() if k != "quantization_config"})
        cos, sin = Qwen3RotaryEmbedding(cfg)(
            torch.empty(1, dtype=torch.float16), torch.arange(self.capacity).reshape(1, -1)
        )
        for name, data in [("TextCos", cos), ("TextSin", sin)]:
            self.w.constant(name, data[0].numpy())

    def _act_input(self, name, source, k, *, signs_buf=None):
        from kernels.cuda.model.embedding import quantize
        from kernels.cuda.model.rotation_a8 import rotate_activation_a8

        compressed = signs_buf is not None
        self.emit(
            name,
            f"a8-{k}-{compressed}-registers",
            lambda: (
                primitive(rotate_activation_a8, self.capacity, k, dynamic_rows=True, registers=True)
                if compressed
                else primitive(quantize, self.capacity, k)
            ),
            dict(X=source, Q="A8", S="AS", **(dict(Signs=signs_buf) if compressed else {})),
        )

    def text(self):
        from kernels.cuda.model import e8p_q4, embedding as e, qwen3_embed as qe

        if self.embed_w8:
            self.emit(
                "embedding",
                "w8-embedding",
                lambda: primitive(qe.w8_embedding, self.capacity, 151936, 4096),
                dict(
                    IDs="Input",
                    Weight=self.w.immutable("model.embed_tokens.weight.int8"),
                    Scale=self.w.immutable("model.embed_tokens.weight.scale"),
                    Output="THidden",
                ),
            )
        else:
            self.emit(
                "embedding",
                "e8p-embedding",
                lambda: primitive(e8p_q4.embedding, self.capacity, 151936, 4096),
                dict(
                    IDs="Input",
                    Weight=self.w.immutable("model.embed_tokens.weight.packed"),
                    Scale=self.w.immutable("model.embed_tokens.weight.scale"),
                    Signs=self.signs[4096],
                    Book=self.book,
                    Output="THidden",
                ),
            )

        for layer in range(36):
            base = f"layer{layer}"
            root = f"model.layers.{layer}."
            attn = root + "self_attn."
            mlp = root + "mlp."
            s4096 = self.layer_signs_4096.get(layer, self.signs[4096])
            s12288 = self.layer_signs_12288.get(layer, self.signs[12288])

            self.norm(base + "/norm1", "THidden", "TNorm", root + "input_layernorm.weight", 4096)
            self._act_input(base + "/rotate_qkv", "TNorm", 4096, signs_buf=s4096)
            fused_qkv = self.w.combined_projection(
                attn + "qkv_proj.weight", [attn + role + "_proj.weight" for role in ("q", "k", "v")]
            )
            self.projection(base + "/qkv", fused_qkv, 6144, 4096, "TQKV")
            self.emit(
                base + "/qk_rope",
                "qk-rope-heads32",
                lambda: primitive(qe.qk_rope_8b, self.capacity, head_group=16),
                dict(
                    X="TQKV",
                    Ranges="RowRanges",
                    QNorm=self.w.immutable(attn + "q_norm.weight", cast="float16"),
                    KNorm=self.w.immutable(attn + "k_norm.weight", cast="float16"),
                    Cos="TextCos",
                    Sin="TextSin",
                    Q="TQ",
                    K="TK",
                    V="TValue",
                ),
            )
            self.attention(
                base + "/attention",
                4096,
                32,
                8,
                dict(Q="TQ", K="TK", V="TValue", Length="RowRanges", Y="TAttention"),
                causal=True,
            )
            self._act_input(
                base + "/quantize_o",
                "TAttention",
                4096,
                signs_buf=(s4096 if self.o_rotated else None),
            )
            self.projection(base + "/o", attn + "o_proj.weight", 4096, 4096, "TProduct")
            self.emit(
                base + "/add1",
                "add-4096-tile1024",
                lambda: primitive(e.add, self.capacity, 4096, block_size=1024),
                dict(X="TProduct", Residual="THidden", Y="THidden"),
            )
            self.norm(
                base + "/norm2", "THidden", "TNorm", root + "post_attention_layernorm.weight", 4096
            )
            self._act_input(base + "/rotate_gateup", "TNorm", 4096, signs_buf=s4096)
            fused_gu = self.w.combined_projection(
                mlp + "gate_up_proj.weight",
                [mlp + role + "_proj.weight" for role in ("gate", "up")],
            )
            self.projection(base + "/gate_up", fused_gu, 24576, 4096, "TGateUp")
            self.emit(
                base + "/swiglu",
                "swiglu-12288-tile1024",
                lambda: primitive(e.activation, self.capacity, 12288, block_size=1024),
                dict(X="TGateUp", Y="TFFN"),
            )
            if layer in self.a16_down_layers:
                self.emit(
                    base + "/down",
                    "w8a16-down-4096-12288-v2",
                    lambda: primitive(qe.w8a16_linear, self.capacity, 4096, 12288),
                    dict(
                        A="TFFN",
                        Weight=self.w.immutable(mlp + "down_proj.weight.int8"),
                        WeightScale=self.w.immutable(mlp + "down_proj.weight.scale"),
                        Output="TProduct",
                    ),
                )
            else:
                self._act_input(base + "/rotate_down", "TFFN", 12288, signs_buf=s12288)
                self.projection(base + "/down", mlp + "down_proj.weight", 4096, 12288, "TProduct")
            self.emit(
                base + "/add2",
                "add-4096-tile1024",
                lambda: primitive(e.add, self.capacity, 4096, block_size=1024),
                dict(X="TProduct", Residual="THidden", Y="THidden"),
            )

        self.norm("final_norm", "THidden", "TNorm", "model.norm.weight", 4096)
        self.emit(
            "last_token_normalize",
            "last-token-norm-4096",
            lambda: primitive(qe.last_token_normalize, 4096, 128),
            dict(
                X="TNorm",
                Segments="Segments",
                Count="SequenceCount",
                Output="Embedding",
            ),
        )

    def publish(self):
        self.publish_encoder(
            architecture="qwen3_embed",
            model_name="CLM-v0.1-8B-Orinfer-E8P-HQ-v3",
            vocab=151936,
            logits="Embedding",
            weight_scope="E8P-HQ v3 two-stage E8P-Q4A8 + Act-Order Hessian-GPTQ W8 on o_proj/protected layers/embed_tokens; FP16 norms; unused lm_head omitted; fused last-token L2 pooling",
            config_signature=signature(self.config),
            copy_files=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "generation_config.json",
                "vocab.json",
                "merges.txt",
                "source.json",
                "recipe.json",
                "LICENSE",
            ],
            frontend_files=[
                "tokenizer.json",
                "tokenizer_config.json",
            ],
            spec_key="embedding",
            spec=dict(
                rows=self.row_spec(),
                dimension=4096,
                output="Embedding",
                program="embed",
                length="Length",
                feature_index="",
                vision_program="",
                pixels="",
                grid="",
                vision_length="",
                vision_output="",
                features="",
                image_token_id=0,
                max_patches=0,
                patch_size=1,
                merge_size=1,
            ),
        )


def main():
    p = encoder_parser(__doc__, "qwen3-embed")
    p.set_defaults(context=4096)
    args = p.parse_args()
    if not 512 <= args.context <= 32768 or args.context % 32:
        p.error("Context must be a multiple of 32 in 512..32768")
    args.engine = args.engine.resolve(strict=True)
    with atomic_model(args.model_output, engine=args.engine) as root:
        Builder(args, root).publish()


if __name__ == "__main__":
    main()
