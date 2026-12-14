"""Offline Schema-3 UnifiedPlan builders, v1/v2 normalizers, and contract checks."""

from __future__ import annotations

import json
from pathlib import Path

from orinfer_build.common.paths import ROOT

UNIFIED_PLAN_SCHEMA_VERSION = 3
SCHEMA_PATH = ROOT / "configs" / "unified-plan-schema.json"

_TARGETS = {
    "sm_87": {"host_arch": "aarch64", "backend": "cuda", "device_arch": "sm_87"},
    "ascend910b": {"host_arch": "aarch64", "backend": "ascend", "device_arch": "ascend910b"},
    "ascend910b-x86_64": {
        "host_arch": "x86_64",
        "backend": "ascend",
        "device_arch": "ascend910b",
    },
}

_COLLECTIVES = {"all_reduce", "all_gather", "reduce_scatter", "all_to_all_v"}
_BRANCH_ACTIONS = {"fork", "switch", "join"}
_STATE_KINDS = {"growable_shared", "fixed_snapshot", "host_indexed"}


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    return json.loads(Path(path).read_text())


def _normalize_cuda_op(op: dict) -> dict:
    kind = op.get("kind")
    if kind == "kernel":
        return {"kind": "kernel", "name": op["name"]}
    if kind == "copy":
        return {
            "kind": "copy",
            "source": op["source"],
            "destination": op["destination"],
            "bytes": int(op["bytes"]),
        }
    if kind == "zero":
        return {
            "kind": "zero",
            "destination": op["destination"],
            "bytes": int(op["bytes"]),
        }
    raise ValueError(f"Unsupported CUDA operation kind: {kind!r}")


def _buffer_bytes(buffer: dict) -> int:
    dtype_bytes = {
        "f32": 4,
        "f16": 2,
        "bf16": 2,
        "i8": 1,
        "u8": 1,
        "i16": 2,
        "u16": 2,
        "i32": 4,
        "u32": 4,
        "i64": 8,
        "u64": 8,
    }
    dtype = buffer["dtype"]
    if dtype not in dtype_bytes:
        raise ValueError(f"Unsupported buffer dtype: {dtype!r}")
    total = dtype_bytes[dtype]
    for dim in buffer["shape"]:
        total *= int(dim)
    return total


def from_cuda_manifest(
    manifest: dict,
    *,
    architecture: str,
    compute_policy: str,
) -> dict:
    """Normalize a CUDA Schema-2 manifest dictionary into a Schema-3 UnifiedPlan."""
    target_key = manifest["target"]
    if target_key not in _TARGETS or _TARGETS[target_key]["backend"] != "cuda":
        raise ValueError(f"Unsupported CUDA target: {target_key!r}")

    kv = manifest.get("kv_cache") or {}
    kv_buffers = kv.get("buffers") or {}
    divisors = kv.get("prefix_divisors") or {}
    reset_set = set(manifest.get("reset_buffers") or [])
    packet_table = manifest.get("packet_table")
    table_columns = (
        {name: idx for idx, name in enumerate(packet_table["columns"])} if packet_table else {}
    )
    has_mtp = manifest.get("mtp") is not None

    states: list[dict] = []
    seen: set[str] = set()
    for buf in manifest.get("buffers") or []:
        if buf.get("data") is not None:
            continue
        name = buf["name"]
        nbytes = _buffer_bytes(buf)
        if name in kv_buffers:
            desc = {
                "buffer": name,
                "kind": "growable_shared",
                "bytes": nbytes,
                "row_bytes": int(kv_buffers[name]),
                "tokens_per_row": max(1, int(divisors.get(name, 1))),
                "circular": False,
                "rollback_supported": has_mtp,
            }
            if name in table_columns:
                desc["address_table_column"] = table_columns[name]
            seen.add(name)
            states.append(desc)
        elif name in reset_set or name in table_columns:
            if name in seen:
                continue
            desc = {
                "buffer": name,
                "kind": "fixed_snapshot",
                "bytes": nbytes,
                "circular": False,
                "rollback_supported": has_mtp,
            }
            if name in table_columns:
                desc["address_table_column"] = table_columns[name]
            seen.add(name)
            states.append(desc)

    host_tables: list[dict] = []
    if manifest.get("input_assets") is not None:
        asset = manifest["input_assets"]
        host_tables.append({"name": "input_assets", "asset": asset})
        states.append(
            {
                "buffer": asset["file"],
                "kind": "host_indexed",
                "bytes": 0,
                "circular": False,
                "rollback_supported": False,
            }
        )

    programs = {
        name: [_normalize_cuda_op(op) for op in ops]
        for name, ops in (manifest.get("programs") or {}).items()
    }
    plan = {
        "schema_version": UNIFIED_PLAN_SCHEMA_VERSION,
        "target": dict(_TARGETS[target_key]),
        "architecture": architecture,
        "compute_policy": compute_policy,
        "topology": {"ranks": 1, "rank_ids": [0]},
        "max_context": int(manifest["max_context"]),
        "vocab": int(manifest["vocab"]),
        "states": states,
        "programs": programs,
    }
    if host_tables:
        plan["host_tables"] = host_tables
    if packet_table is not None:
        plan["packet_table"] = packet_table
    if manifest.get("row_execution") is not None:
        plan["row_execution"] = manifest["row_execution"]
    validate_unified_plan(plan)
    return plan


def from_ascend_plan(
    *,
    target: str,
    architecture: str,
    compute_policy: str,
    rank_ids: list[int],
    max_context: int,
    vocab: int,
    states: list[dict],
    programs: dict[str, list[dict]],
    host_tables: list[dict] | None = None,
) -> dict:
    """Build and validate a Schema-3 UnifiedPlan from Ascend Schema-1 metadata."""
    if target not in _TARGETS or _TARGETS[target]["backend"] != "ascend":
        raise ValueError(f"Unsupported Ascend target: {target!r}")
    plan = {
        "schema_version": UNIFIED_PLAN_SCHEMA_VERSION,
        "target": dict(_TARGETS[target]),
        "architecture": architecture,
        "compute_policy": compute_policy,
        "topology": {"ranks": len(rank_ids), "rank_ids": list(rank_ids)},
        "max_context": int(max_context),
        "vocab": int(vocab),
        "states": list(states),
        "programs": dict(programs),
    }
    if host_tables:
        plan["host_tables"] = list(host_tables)
    validate_unified_plan(plan)
    return plan


def validate_unified_plan(plan: dict) -> None:
    """Validate a Schema-3 UnifiedPlan against Rust/JSON contract invariants."""
    schema = load_schema()
    allowed_keys = set(schema["properties"].keys())
    required_keys = set(schema["required"])
    actual_keys = set(plan.keys())
    missing = required_keys - actual_keys
    extra = actual_keys - allowed_keys
    if missing or extra:
        raise ValueError(
            f"Unified plan keys mismatch: missing={sorted(missing)} extra={sorted(extra)}"
        )
    if plan["schema_version"] != UNIFIED_PLAN_SCHEMA_VERSION:
        raise ValueError(f"Invalid schema_version: {plan['schema_version']}")

    target = plan["target"]
    if target not in _TARGETS.values():
        raise ValueError(f"Unsupported target: {target!r}")
    topology = plan["topology"]
    ranks = topology["ranks"]
    rank_ids = topology["rank_ids"]
    if ranks <= 0 or len(rank_ids) != ranks or len(set(rank_ids)) != ranks:
        raise ValueError("Invalid topology ranks/rank_ids")
    if plan["max_context"] <= 0 or plan["vocab"] <= 0:
        raise ValueError("max_context and vocab must be positive")
    if not plan["architecture"] or not plan["compute_policy"]:
        raise ValueError("architecture and compute_policy must be non-empty")

    seen_states: set[str] = set()
    for state in plan["states"]:
        buf = state["buffer"]
        kind = state["kind"]
        if not buf or buf in seen_states or kind not in _STATE_KINDS:
            raise ValueError(f"Invalid or duplicate state descriptor: {state!r}")
        seen_states.add(buf)
        if kind == "growable_shared":
            if (
                state["bytes"] <= 0
                or state.get("row_bytes", 0) <= 0
                or state.get("tokens_per_row", 0) <= 0
                or state.get("circular", False)
            ):
                raise ValueError(f"Invalid growable_shared state: {buf}")
        elif kind == "fixed_snapshot" and state["bytes"] <= 0:
            raise ValueError(f"Invalid fixed_snapshot state: {buf}")

    programs = plan["programs"]
    if not programs:
        raise ValueError("Unified plan requires at least one program")
    for prog_name, ops in programs.items():
        if not ops:
            raise ValueError(f"Program {prog_name!r} is empty")
        stack: list[bool] = []
        for op in ops:
            kind = op.get("kind")
            if kind == "kernel":
                if not op.get("name"):
                    raise ValueError(f"{prog_name}: empty kernel name")
            elif kind == "copy":
                if not op.get("source") or not op.get("destination") or op.get("bytes", 0) <= 0:
                    raise ValueError(f"{prog_name}: invalid copy op")
            elif kind == "zero":
                if not op.get("destination") or op.get("bytes", 0) <= 0:
                    raise ValueError(f"{prog_name}: invalid zero op")
            elif kind == "collective":
                if ranks < 2:
                    raise ValueError(f"{prog_name}: collective requires ranks >= 2")
                if False in stack:
                    raise ValueError(f"{prog_name}: collective disallowed on side branch")
                if (
                    op.get("collective") not in _COLLECTIVES
                    or not op.get("input")
                    or not op.get("output")
                    or op.get("count", 0) <= 0
                    or not op.get("dtype")
                ):
                    raise ValueError(f"{prog_name}: invalid collective op")
            elif kind == "vendor_op":
                if not op.get("op") or not op.get("inputs") or not op.get("outputs"):
                    raise ValueError(f"{prog_name}: invalid vendor op")
            elif kind == "branch":
                action = op.get("action")
                if action not in _BRANCH_ACTIONS:
                    raise ValueError(f"{prog_name}: invalid branch action")
                if action == "fork":
                    if len(stack) == 8:
                        raise ValueError(f"{prog_name}: branch nesting exceeds 8")
                    stack.append(False)
                elif action == "switch":
                    if not stack or stack[-1]:
                        raise ValueError(f"{prog_name}: branch switch without open fork")
                    stack[-1] = True
                elif action == "join":
                    if not stack or not stack.pop():
                        raise ValueError(f"{prog_name}: branch join without switch")
            else:
                raise ValueError(f"{prog_name}: unknown op kind {kind!r}")
        if stack:
            raise ValueError(f"{prog_name}: unjoined branch")
