"""Qwen4 storage helpers: K128 E8P repacking, +1 norm weights, and zero-copy PLE manifest."""

import re
import numpy as np

from orinfer_build.common.files import file_hash, write_json
from orinfer_build.models.qwen35.storage import Weights as BaseWeights
from orinfer_build.packaging.publication import link_or_copy, source_path
from orinfer_build.weights.safetensors_source import local_header


class Weights(BaseWeights):
    def plus_one_f32(self, name):
        """Materialize FP32 (1.0 + weight) for kernels expecting pre-shifted zero-centered gamma."""
        target = f"Runtime.{name}.plus1_f32"
        if target in self.buffers:
            return target
        data = (1.0 + self.array(name).astype(np.float32)).astype(np.float32)
        if not np.isfinite(data).all():
            raise ValueError(f"Nonfinite +1 norm weight: {name}")
        return self.constant(target, data)

    def write_ple_manifest(self, config):
        """Link PLE safetensors shards into cache/cpu/ and emit cache/cpu/inputs.json."""
        cpu_dir = self.root / "cache/cpu"
        cpu_dir.mkdir(parents=True, exist_ok=True)
        text = config["text_config"]

        # Read PLE n-gram metadata + basis + Walsh-128 signs
        def read_i64(name):
            raw, info = self.raw(name)
            if info["dtype"] != "I64":
                raise ValueError(f"Expected I64 for {name}, got {info['dtype']}")
            return np.frombuffer(raw, dtype="<i8").reshape(info["shape"]).tolist()

        ple_base = "model.language_model.layers.1.ple.ple_embedding"
        multipliers = read_i64(f"{ple_base}.layer_multipliers")
        sizes = read_i64(f"{ple_base}.ngram_heads_vocab_sizes")
        offsets = read_i64(f"{ple_base}.ngram_heads_offsets")
        basis = self.array("orinfer.e8p_q4.basis").astype(np.int8).reshape(-1).tolist()
        signs = self.array(f"{ple_base}.ngram_embedding.signs").astype(np.int8).reshape(-1).tolist()

        # Find all 128 shard_<i>.weight.rows tensors in numeric shard order
        pat = re.compile(
            r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight\.rows$"
        )
        shard_tensors = []
        for name in self.index["weight_map"]:
            m = pat.match(name)
            if m:
                shard_tensors.append((int(m.group(1)), name))
        shard_tensors.sort()
        if len(shard_tensors) != text["split_ngram_parts"]:
            raise ValueError(
                f"Expected {text['split_ngram_parts']} PLE shards, found {len(shard_tensors)}"
            )

        linked_files = {}
        file_headers = {}
        shards = []
        cursor = 0
        for idx, tname in shard_tensors:
            if idx != len(shards):
                raise ValueError(f"Non-contiguous PLE shard index {idx}")
            fname = self.index["weight_map"][tname]
            if fname not in linked_files:
                src = source_path(self.source, fname)
                dst = cpu_dir / fname
                link_or_copy(src, dst)
                sha = self.index["metadata"]["orinfer.sha256"][fname]
                linked_files[fname] = sha
                file_headers[fname] = local_header(dst)
            begin, header = file_headers[fname]
            info = header[tname]
            if info["dtype"] != "U8" or len(info["shape"]) != 2 or info["shape"][1] != 66:
                raise ValueError(f"Unexpected PLE shard shape/dtype for {tname}: {info}")
            first_byte, last_byte = info["data_offsets"]
            rows = int(info["shape"][0])
            if last_byte - first_byte != rows * 66:
                raise ValueError(f"PLE byte length mismatch for {tname}")
            shards.append(
                dict(
                    file=f"cache/cpu/{fname}",
                    sha256=linked_files[fname],
                    offset=int(begin + first_byte),
                    first=cursor,
                    rows=rows,
                )
            )
            cursor += rows

        manifest = dict(
            version=1,
            vocab=int(text["vocab_size"]),
            eos=int(text["eos_token_id"]),
            multipliers=multipliers,
            sizes=sizes,
            offsets=offsets,
            basis=basis,
            signs=signs,
            shards=shards,
        )
        out_path = cpu_dir / "inputs.json"
        write_json(out_path, manifest)
        return dict(file="cache/cpu/inputs.json", sha256=file_hash(out_path))
