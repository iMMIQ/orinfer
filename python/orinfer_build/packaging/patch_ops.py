"""Shared CUDA Schema-3 execution package patching, buffer management, and weight conversion helpers."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

DTYPE_BYTES = {
    "i8": 1,
    "u8": 1,
    "f16": 2,
    "bf16": 2,
    "u16": 2,
    "i16": 2,
    "f32": 4,
    "i32": 4,
    "u32": 4,
    "u64": 8,
}


def tensor_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def buffer_bytes(buf: dict) -> int:
    return math.prod(buf["shape"]) * DTYPE_BYTES[buf["dtype"]]


class PackagePatcher:
    """Transactional editor for CUDA execution packages, dynamic launches, buffers, and plans."""

    def __init__(self, data: dict, package: dict, compiler, work: Path | None = None):
        self.data = data
        self.package = package
        self.compiler = compiler
        self.work = work
        self.kernels = {k["name"]: k for k in package["kernels"]}
        self.launches = {d["name"]: d for d in package["dynamic_batch_kernels"]}
        self.contracts = set(package.get("plan_kernel_contracts", []))
        self.added: dict[str, dict] = {}
        self.retired: set[str] = set()

    def ensure_workspace(self, name: str, dtype: str, shape: list[int]) -> dict:
        scopes = self.data["buffer_scopes"]
        desc = dict(
            name=name,
            dtype=dtype,
            shape=list(shape),
            alignment=256,
            layout="native_contiguous",
            access="read_write",
        )
        if name in self.compiler.buffers:
            existing = self.compiler.buffers[name]
            if existing.get("dtype") != dtype or scopes.get(name) != "workspace":
                raise ValueError(f"Incompatible workspace buffer {name}: {existing}")
            self.resize_buffer(name, shape)
        else:
            self.data["metadata"]["buffers"].append(dict(desc, data=None))
            scopes[name] = "workspace"
            self.package["buffer_contracts"].append(desc)
            self.compiler.buffers[name] = desc
        return dict(kind="buffer", name=name)

    def resize_buffer(self, name: str, shape: list[int]) -> None:
        shape = list(shape)
        if name in self.compiler.buffers:
            self.compiler.buffers[name]["shape"] = shape
        for collection in (self.data["metadata"]["buffers"], self.package["buffer_contracts"]):
            for buf in collection:
                if buf["name"] == name:
                    buf["shape"] = shape

    def retire_children(self, base: str, kinds: tuple[str, ...] = ("/rows/", "/skip/", "/choice/")):
        for kind in kinds:
            prefix = base + kind
            for kname in list(self.kernels) + list(self.added):
                if kname.startswith(prefix):
                    self.retired.add(kname)
                    self.kernels.pop(kname, None)
                    self.added.pop(kname, None)
                    self.launches.pop(kname, None)
                    self.contracts.discard(kname)

    def retire_overlap(self, base: str, lo: int, hi: int) -> None:
        for kind in ("/rows/", "/skip/", "/choice/"):
            prefix = base + kind
            for kname in list(self.kernels) + list(self.added):
                if not kname.startswith(prefix):
                    continue
                rng = kname[len(prefix) :].split("/", 1)[0]
                a, b = map(int, rng.split("-"))
                if a <= hi and b >= lo:
                    self.retired.add(kname)
                    self.added.pop(kname, None)
                    if kname not in self.kernels:
                        self.launches.pop(kname, None)
                    self.contracts.discard(kname)

    def emit_cached(
        self,
        old: dict,
        name: str,
        bindings,
        cap: int,
        *,
        build,
        key: str,
        symbolic: bool = True,
        multiplier: int = 1,
        constants=None,
        pass_configs=None,
    ):
        if self.work is not None:
            folder = self.work / "aot" / key
            if (
                (folder / "kernel.cubin").exists()
                and (folder / "host.txt").exists()
                and (folder / "kernel.cu").exists()
            ):
                return self.compiler.emit(
                    old,
                    name,
                    bindings,
                    cap,
                    key=key,
                    symbolic=symbolic,
                    multiplier=multiplier,
                    artifact=folder,
                )
        return self.compiler.emit(
            old,
            name,
            bindings,
            cap,
            build=build,
            key=key,
            symbolic=symbolic,
            multiplier=multiplier,
            constants=constants,
            pass_configs=pass_configs,
        )

    def add_variant(
        self,
        old: dict,
        suffix: str,
        build,
        key: str,
        *,
        kind: str = "rows",
        pointers=None,
        rows: int | None = None,
        symbolic: bool = True,
        multiplier: int = 1,
        constants=None,
        pass_configs=None,
        retire_range: tuple[int, int] | None = None,
    ) -> str:
        base = old["name"]
        if retire_range is not None:
            self.retire_overlap(base, retire_range[0], retire_range[1])
        name = f"{base}/{kind}/{suffix}" if kind else f"{base}/{suffix}"
        cap = self.launches[base]["capacity"] if base in self.launches else (rows or 1)
        bindings = self.compiler.pointers(old) if pointers is None else pointers
        item, launch = self.emit_cached(
            old,
            name,
            bindings,
            cap if rows is None else rows,
            build=build,
            key=key,
            symbolic=symbolic,
            multiplier=multiplier,
            constants=constants,
            pass_configs=pass_configs,
        )
        if not symbolic and launch is not None:
            launch["capacity"] = cap
        self.added[name] = item
        if launch is not None:
            self.launches[name] = launch
        self.contracts.add(name)
        return name

    def replace_base(self, old: dict, bindings, cap: int, *, build, key: str, **kwargs):
        name = old["name"]
        item, launch = self.emit_cached(old, name, bindings, cap, build=build, key=key, **kwargs)
        self.kernels[name] = item
        if launch is not None:
            self.launches[name] = launch
        self.contracts.add(name)
        return item, launch

    def replace_weight_shards(self, weights_dir: Path, by_shard: dict, transform_entry) -> dict:
        """Apply a per-entry tensor transformation shard-by-shard and update weight accounting."""
        from safetensors import safe_open
        from safetensors.torch import save_file

        index_path = weights_dir / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        wmap = index["weight_map"]
        retired_buffers: set[str] = set()
        new_buffers: list[dict] = []
        new_contracts: list[dict] = []

        for shard, entries in sorted(by_shard.items()):
            shard_path = weights_dir / shard
            tensors = {}
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                meta = dict(sf.metadata() or {})
                for k in sf.keys():
                    tensors[k] = sf.get_tensor(k)
            for entry in entries:
                retired, added_bufs, added_tensors = transform_entry(
                    entry, tensors, meta, wmap, shard
                )
                retired_buffers.update(retired)
                for buf in added_bufs:
                    new_buffers.append(buf)
                    new_contracts.append({k: v for k, v in buf.items() if k != "data"})
                    self.compiler.buffers[buf["name"]] = dict(buf)
                    self.data["buffer_scopes"][buf["name"]] = "weights"
                tensors.update(added_tensors)
            save_file(tensors, str(shard_path), metadata=meta)

        self.data["metadata"]["buffers"] = [
            b for b in self.data["metadata"]["buffers"] if b["name"] not in retired_buffers
        ] + new_buffers
        self.package["buffer_contracts"] = [
            b for b in self.package["buffer_contracts"] if b["name"] not in retired_buffers
        ] + new_contracts
        for name in retired_buffers:
            self.data["buffer_scopes"].pop(name, None)
            self.compiler.buffers.pop(name, None)

        self.data["metadata"]["weight_bytes"] = sum(
            buffer_bytes(b) for b in self.data["metadata"]["buffers"] if b["access"] == "read"
        )
        index_path.write_text(json.dumps(index, indent=2) + "\n")
        return dict(retired=len(retired_buffers), added=len(new_buffers))

    def finalize(self) -> list[str]:
        from orinfer_build.contracts.plan import refresh_row_variants

        merged = {k: v for k, v in self.kernels.items() if k not in self.retired}
        merged.update(self.added)
        self.package["kernels"] = list(merged.values())
        self.package["dynamic_batch_kernels"] = [v for k, v in self.launches.items() if k in merged]
        self.package["plan_kernel_contracts"] = sorted(
            (self.contracts - self.retired) | set(self.added)
        )
        if self.package.get("plan"):
            refresh_row_variants(self.package["plan"], self.package["kernels"])
        return sorted(self.added)
