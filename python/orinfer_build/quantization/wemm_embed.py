"""Encode WeMM-Embedding-2B with the measured S3 E8P Q4A8 precision policy.

Drops the unused lm_head.weight (508M dead params), encodes the vision tower,
rotated output projections, full-attention K/V projections, and sensitive text
layers [0, 5, 19, 23] in rotated per-row W8, encodes remaining dense text
projections and embed_tokens in two-stage E8P Q4 ([4,1] beam8), and preserves
exact FP16 embedding rows for <embedding> and boundary special tokens.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from orinfer_build.common.files import file_hash, write_json
from orinfer_build.models.wemm_embed.config import (
    POLICY,
    ROTATED_W8_LAYERS,
    SPECIAL_FP16_TOKENS,
    configuration,
    s3_policy,
)
from orinfer_build.quantization.qwen_e8p import encode
from orinfer_build.weights.safetensors_source import local_header


def _read_bf16_rows(source_dir: Path, tensor_name: str, row_ids: list[int]) -> np.ndarray:
    index_path = source_dir / "model.safetensors.index.json"
    if index_path.is_file():
        from orinfer_build.weights.safetensors_source import Source

        source = Source(index_path, directory=source_dir)
        _, _, info = source.tensor(tensor_name)
        if info["dtype"] != "BF16" or len(info["shape"]) != 2:
            raise ValueError(f"Special embedding source must be BF16 2D: {tensor_name}")
        rows = []
        for token in row_ids:
            raw = source.rows(tensor_name, token, 1)
            row = (
                (np.frombuffer(raw, "<u2").astype(np.uint32) << 16)
                .view(np.float32)
                .astype(np.float16)
            )
            if not np.isfinite(row).all():
                raise ValueError(f"Special embedding FP16 overflow for token {token}")
            rows.append(row)
        return np.stack(rows)

    shard = source_dir / "model.safetensors"
    begin, header = local_header(shard)
    info = header[tensor_name]
    if info["dtype"] != "BF16" or len(info["shape"]) != 2:
        raise ValueError(f"Special embedding source must be BF16 2D: {tensor_name}")
    _, width = info["shape"]
    row_bytes = width * 2
    base = begin + info["data_offsets"][0]
    rows = []
    with shard.open("rb") as stream:
        for token in row_ids:
            stream.seek(base + token * row_bytes)
            raw = stream.read(row_bytes)
            if len(raw) != row_bytes:
                raise EOFError(f"Truncated embedding row {token}")
            row = (
                (np.frombuffer(raw, "<u2").astype(np.uint32) << 16)
                .view(np.float32)
                .astype(np.float16)
            )
            if not np.isfinite(row).all():
                raise ValueError(f"Special embedding FP16 overflow for token {token}")
            rows.append(row)
    return np.stack(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shard")
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--gpu-lock", type=Path, default=Path("artifacts/gpu-experiment.lock"))
    args = p.parse_args()
    if not 1 <= args.rows <= 1024:
        p.error("Row block must be in 1..1024")

    source_dir = args.source_dir.resolve()
    config = json.loads((source_dir / "config.json").read_text())
    configuration(config, quantized=False)

    encode(
        args,
        policy_fn=s3_policy,
        policy_name=POLICY,
        protected_layers_override=ROTATED_W8_LAYERS,
        quant_config_overrides=dict(
            embedding="e8p_q4_special_fp16",
            vision="w8-rotated",
            out_proj="w8-rotated",
            kv_proj="w8-rotated",
            lm_head="dropped",
        ),
        extra_copy_files=("embedding_chat_template.jinja",),
    )

    out = args.output.resolve()
    progress = out / "progress.json"
    state = json.loads(progress.read_text())
    if not state.get("complete"):
        return

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(source_dir / "tokenizer.json"))
    ids = [tokenizer.token_to_id(t) for t in SPECIAL_FP16_TOKENS]
    if any(i is None for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(
            f"Missing WeMM special token IDs: {dict(zip(SPECIAL_FP16_TOKENS, ids, strict=True))}"
        )

    embed_name = "model.language_model.embed_tokens.weight"
    special_rows = _read_bf16_rows(source_dir, embed_name, ids)
    ids_arr = np.asarray(ids, dtype=np.int32)

    special_path = out / "special_embeddings.safetensors"
    key_ids = "orinfer.wemm.special_token_ids"
    key_weight = "orinfer.wemm.special_embeddings.weight"
    save_file(
        {key_ids: ids_arr, key_weight: np.ascontiguousarray(special_rows, dtype=np.float16)},
        str(special_path),
        metadata={
            f"orin.layout.{key_ids}": "native_contiguous",
            f"orin.layout.{key_weight}": "native_contiguous",
        },
    )

    index = json.loads((out / "model.safetensors.index.json").read_text())
    index["weight_map"][key_ids] = special_path.name
    index["weight_map"][key_weight] = special_path.name
    index["metadata"]["orinfer.sha256"][special_path.name] = file_hash(special_path)
    index["metadata"]["total_size"] += ids_arr.nbytes + special_rows.nbytes
    write_json(out / "model.safetensors.index.json", index)

    out_cfg = json.loads((out / "config.json").read_text())
    out_cfg["quantization_config"]["special_fp16_token_ids"] = ids
    configuration(out_cfg, quantized=True)
    write_json(out / "config.json", out_cfg)

    state["weight_bytes"] = index["metadata"]["total_size"]
    write_json(progress, state)
    print(
        "WEMM_S3_SPECIAL_EMBED",
        ids,
        special_rows.shape,
        "COMPLETE",
        state["weight_bytes"],
        flush=True,
    )


if __name__ == "__main__":
    main()
