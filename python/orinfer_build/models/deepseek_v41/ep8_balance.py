"""Deterministic lossless EP8 expert placement solver for DSv4.1 MoE layers.

Produces per-layer permutations `perm[new_slot] = orig_expert_id` matching the
contract in `crates/orinfer-ascend/src/models/deepseek_v41/load.rs` so routed
experts can be load-balanced across 8 EP ranks offline (zero online cost).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from orinfer_build.common.files import atomic_json


def validate_ep8_placement(
    perms: dict[int, list[int]],
    *,
    expected_layers: int | None = None,
    total_experts: int = 384,
    num_ranks: int = 8,
) -> None:
    """Validate that every layer permutation is a bijection over 0..total_experts."""
    if total_experts < 1 or total_experts % num_ranks:
        raise ValueError("total_experts must be a positive multiple of num_ranks")
    if expected_layers is not None and len(perms) != expected_layers:
        raise ValueError(f"Expected {expected_layers} placement layers, got {len(perms)}")
    expected = set(range(total_experts))
    for layer, perm in perms.items():
        if len(perm) != total_experts or set(perm) != expected:
            raise ValueError(f"Layer {layer} placement is not a bijection over 0..{total_experts}")


def rank_imbalance(counts: np.ndarray, perm: list[int], num_ranks: int = 8) -> float:
    """Return max_rank_load / mean_rank_load for a layer placement (1.0 is perfectly balanced)."""
    ordered = np.asarray(counts, dtype=np.float64)[np.asarray(perm, dtype=np.int64)]
    loads = ordered.reshape(num_ranks, -1).sum(axis=1)
    mean = float(loads.mean())
    if mean <= 0.0:
        return 1.0
    return float(loads.max() / mean)


def solve_layer_placement(counts: np.ndarray, num_ranks: int = 8) -> list[int]:
    """Balance `counts` across `num_ranks` equal-capacity bins via LPT + 2-opt swaps."""
    c = np.asarray(counts, dtype=np.float64)
    if c.ndim != 1 or len(c) == 0 or len(c) % num_ranks:
        raise ValueError("Layer routing counts must be 1D and divisible by num_ranks")
    if np.any(~np.isfinite(c)) or np.any(c < 0):
        raise ValueError("Layer routing counts must be finite and non-negative")
    total = len(c)
    cap = total // num_ranks
    if float(c.sum()) <= 0.0:
        return list(range(total))

    # Stage 1: Constrained Longest-Processing-Time-first greedy assignment.
    order = sorted(range(total), key=lambda e: (-c[e], e))
    bins: list[list[int]] = [[] for _ in range(num_ranks)]
    loads = np.zeros(num_ranks, dtype=np.float64)
    for expert in order:
        best_r = min(
            (r for r in range(num_ranks) if len(bins[r]) < cap),
            key=lambda r: (loads[r], len(bins[r]), r),
        )
        bins[best_r].append(expert)
        loads[best_r] += c[expert]

    # Stage 2: Deterministic pairwise 2-opt swaps strictly reducing load variance / spread.
    for _ in range(64):
        improved = False
        r_hi = int(np.argmax(loads))
        r_lo = int(np.argmin(loads))
        gap = loads[r_hi] - loads[r_lo]
        if gap <= 1e-9:
            break
        best_swap = None
        best_delta = 0.0
        for i, ei in enumerate(bins[r_hi]):
            ci = c[ei]
            for j, ej in enumerate(bins[r_lo]):
                diff = ci - c[ej]
                if 0.0 < diff < gap:
                    # Variance reduction is proportional to diff * (gap - diff)
                    gain = diff * (gap - diff)
                    if gain > best_delta + 1e-12:
                        best_delta = gain
                        best_swap = (r_hi, i, r_lo, j, diff)
        if best_swap is None:
            # Fallback scan across all rank pairs to escape local plateau on max/min pair
            for a in range(num_ranks):
                for b in range(a + 1, num_ranks):
                    hi, lo = (a, b) if loads[a] >= loads[b] else (b, a)
                    g = loads[hi] - loads[lo]
                    if g <= 1e-9:
                        continue
                    for i, ei in enumerate(bins[hi]):
                        ci = c[ei]
                        for j, ej in enumerate(bins[lo]):
                            diff = ci - c[ej]
                            if 0.0 < diff < g:
                                gain = diff * (g - diff)
                                if gain > best_delta + 1e-12:
                                    best_delta = gain
                                    best_swap = (hi, i, lo, j, diff)
        if best_swap is not None:
            hi, i, lo, j, diff = best_swap
            bins[hi][i], bins[lo][j] = bins[lo][j], bins[hi][i]
            loads[hi] -= diff
            loads[lo] += diff
            improved = True
        if not improved:
            break

    perm: list[int] = []
    for r in range(num_ranks):
        perm.extend(sorted(bins[r]))
    return perm


def solve_ep8_placement(
    routing_counts: np.ndarray, *, num_ranks: int = 8
) -> tuple[dict[int, list[int]], dict]:
    """Solve balanced EP8 placement across all layers and return `(perms, summary)`."""
    counts = np.asarray(routing_counts, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError("routing_counts must be 2D [num_layers, num_experts]")
    n_layers, n_experts = counts.shape
    perms: dict[int, list[int]] = {}
    before, after = [], []
    identity = list(range(n_experts))
    for layer in range(n_layers):
        perm = solve_layer_placement(counts[layer], num_ranks=num_ranks)
        perms[layer] = perm
        before.append(rank_imbalance(counts[layer], identity, num_ranks=num_ranks))
        after.append(rank_imbalance(counts[layer], perm, num_ranks=num_ranks))
    validate_ep8_placement(
        perms, expected_layers=n_layers, total_experts=n_experts, num_ranks=num_ranks
    )
    summary = dict(
        layers=n_layers,
        experts=n_experts,
        ranks=num_ranks,
        mean_imbalance_before=round(float(np.mean(before)), 5),
        max_imbalance_before=round(float(np.max(before)), 5),
        mean_imbalance_after=round(float(np.mean(after)), 5),
        max_imbalance_after=round(float(np.max(after)), 5),
    )
    return perms, summary


def load_ep8_placement(
    path: Path, *, total_experts: int = 384, num_ranks: int = 8
) -> dict[int, list[int]]:
    """Load an EP8 placement JSON file (either raw `{layer: perm}` or `{perms: ...}`)."""
    raw = json.loads(Path(path).read_text())
    mapping = raw["perms"] if isinstance(raw, dict) and "perms" in raw else raw
    perms = {int(k): [int(x) for x in v] for k, v in mapping.items()}
    validate_ep8_placement(perms, total_experts=total_experts, num_ranks=num_ranks)
    return perms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing-counts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=8)
    args = parser.parse_args()
    data = json.loads(args.routing_counts.read_text())
    counts = np.asarray(data["counts"] if isinstance(data, dict) else data, dtype=np.float64)
    perms, summary = solve_ep8_placement(counts, num_ranks=args.ranks)
    atomic_json(
        args.output,
        dict(
            schema_version=1,
            summary=summary,
            perms={str(k): v for k, v in sorted(perms.items())},
        ),
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
