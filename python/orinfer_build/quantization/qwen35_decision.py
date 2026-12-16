"""Encode Qwen3.5 d3-code-readout-v1 decision checkpoints with E8P Q4A8 + exact FP32 readout."""

import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from safetensors.numpy import load_file, save_file

from orinfer_build.common.files import file_hash, write_json
from orinfer_build.models.qwen35_decision.config import configuration, validate_decision_config
from orinfer_build.quantization.qwen_e8p import encode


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

    src_cfg = json.loads((args.source_dir / "config.json").read_text())
    dc = validate_decision_config(
        json.loads((args.source_dir / "decision_config.json").read_text())
    )
    text = configuration(src_cfg, dc, quantized=False)

    encode(args)
    progress = args.output / "progress.json"
    state = json.loads(progress.read_text())
    if not state.get("complete"):
        return

    readout_src = args.source_dir / "readout.safetensors"
    try:
        tensors = load_file(str(readout_src))
        if "weight" not in tensors:
            raise ValueError("Missing 'weight' tensor in readout.safetensors") from None
        weight = np.asarray(tensors["weight"], dtype=np.float32)
    except TypeError:
        from safetensors.torch import load_file as load_torch_file

        tensors = load_torch_file(str(readout_src))
        if "weight" not in tensors:
            raise ValueError("Missing 'weight' tensor in readout.safetensors") from None
        weight = tensors["weight"].float().numpy()
    expected_shape = (len(dc["codes"]), text["hidden_size"])
    if weight.shape != expected_shape or not np.isfinite(weight).all():
        raise ValueError(f"Invalid readout weight shape {weight.shape}, expected {expected_shape}")

    out_readout = args.output / "readout.safetensors"
    key = "orinfer.decision.readout.weight"
    save_file(
        {key: np.ascontiguousarray(weight, dtype=np.float32)},
        str(out_readout),
        metadata={f"orin.layout.{key}": "native_contiguous"},
    )
    shutil.copyfile(args.source_dir / "decision_config.json", args.output / "decision_config.json")

    index = json.loads((args.output / "model.safetensors.index.json").read_text())
    index["weight_map"][key] = out_readout.name
    index["metadata"]["orinfer.sha256"][out_readout.name] = file_hash(out_readout)
    index["metadata"]["total_size"] += weight.nbytes
    write_json(args.output / "model.safetensors.index.json", index)

    cfg = json.loads((args.output / "config.json").read_text())
    cfg["quantization_config"]["decision"] = "d3-code-readout-v1-fp32"
    cfg["quantization_config"]["decision_attention_mode"] = dc["attention_mode"]
    cfg["quantization_config"]["decision_codes"] = len(dc["codes"])
    write_json(args.output / "config.json", cfg)

    state["weight_bytes"] = index["metadata"]["total_size"]
    write_json(progress, state)
    print(
        "DECISION_READOUT",
        expected_shape,
        dc["attention_mode"],
        "COMPLETE",
        state["weight_bytes"],
        flush=True,
    )


if __name__ == "__main__":
    main()
