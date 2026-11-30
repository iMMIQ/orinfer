"""CPU verification for DeepSelect single-pass streaming QSA selection."""

import ast
import math
import struct
import unittest

import numpy as np

from orinfer_build.common.paths import ROOT

TEST_ENVIRONMENT = "cpu"


def _fp32_to_i32(values: np.ndarray) -> np.ndarray:
    """Reinterpret nonnegative FP32 scores as signed int32 bits."""
    return values.astype(np.float32, copy=False).view(np.int32)


def _reference_local_top512(keys: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact local top-512 with lower-ID tie-breaking (matching qsa_selection.select)."""
    full = len(keys)
    if full <= 512:
        out_k = np.full(512, -1, dtype=np.int32)
        out_id = np.full(512, -1, dtype=np.int32)
        out_k[:full] = keys
        out_id[:full] = np.arange(start, start + full, dtype=np.int32)
        return out_k, out_id
    ids = np.arange(start, start + full, dtype=np.int32)
    # Sort descending by key, ascending by id.
    order = np.lexsort((ids, -keys.astype(np.int64)))[:512]
    return keys[order], ids[order]


def _simulate_select_streaming(
    keys: np.ndarray, start: int, tile: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Exact step-by-step CPU mirror of qsa_selection.select_streaming."""
    full = len(keys)
    if full <= 512:
        out_k = np.full(512, -1, dtype=np.int32)
        out_id = np.full(512, -1, dtype=np.int32)
        out_k[:full] = keys
        out_id[:full] = np.arange(start, start + full, dtype=np.int32)
        return out_k, out_id

    cand_val = np.zeros(1024, dtype=np.int32)
    cand_id = np.zeros(1024, dtype=np.int32)
    count = 0
    threshold = -1

    def smem_compact():
        nonlocal count, threshold
        prefix = 0
        need = 512
        for digit in range(4):
            hist = np.zeros(256, dtype=np.int32)
            shift_hi = 32 - digit * 8
            shift_lo = 24 - digit * 8
            for i in range(count):
                k = int(cand_val[i])
                if digit == 0 or (k >> shift_hi) == (prefix >> shift_hi):
                    hist[(k >> shift_lo) & 255] += 1
            cumulative = np.cumsum(hist[::-1])
            for idx in range(256):
                before = int(cumulative[idx] - hist[255 - idx])
                if before < need <= int(cumulative[idx]):
                    prefix |= (255 - idx) << shift_lo
                    need -= before
                    break
        # Order-preserving compaction: keep all > prefix and first `need` == prefix.
        eq_seen = 0
        dst = 0
        tmp_val = np.zeros(512, dtype=np.int32)
        tmp_id = np.zeros(512, dtype=np.int32)
        for i in range(count):
            v = int(cand_val[i])
            if v > prefix:
                tmp_val[dst] = v
                tmp_id[dst] = cand_id[i]
                dst += 1
            elif v == prefix and eq_seen < need:
                eq_seen += 1
                tmp_val[dst] = v
                tmp_id[dst] = cand_id[i]
                dst += 1
        assert dst == 512
        cand_val[:512] = tmp_val
        cand_id[:512] = tmp_id
        count = 512
        threshold = prefix

    tiles = math.ceil(full / tile)
    for block in range(tiles):
        lo = block * tile
        hi = min(full, lo + tile)
        for offset in range(hi - lo):
            k = int(keys[lo + offset])
            if k > threshold:
                cand_val[count] = k
                cand_id[count] = start + lo + offset
                count += 1
        assert count <= 1024, f"pool overflow: {count}"
        if count > 512:
            smem_compact()

    assert count == 512
    return cand_val[:512].copy(), cand_id[:512].copy()


class TestQsaStreamingSelection(unittest.TestCase):
    def test_kernel_module_defines_select_streaming(self):
        source = (ROOT / "kernels/cuda/model/qsa_selection.py").read_text()
        tree = ast.parse(source)
        funcs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertIn("select", funcs)
        self.assertIn("select_streaming", funcs)
        self.assertIn("merge", funcs)

    def test_exact_equivalence_and_tie_breaking(self):
        rng = np.random.default_rng(20261002)
        cases = [
            ("empty", np.array([], dtype=np.float32), 0),
            ("single", np.array([1.25], dtype=np.float32), 17),
            ("exact_512", rng.random(512, dtype=np.float32), 0),
            ("just_over_512", rng.random(513, dtype=np.float32), 64),
            ("exact_1024", rng.random(1024, dtype=np.float32), 128),
            ("monotonic_inc", np.linspace(0.0, 10.0, 2048, dtype=np.float32), 0),
            ("monotonic_dec", np.linspace(10.0, 0.0, 2048, dtype=np.float32), 512),
            ("all_zeros", np.zeros(1600, dtype=np.float32), 256),
            ("heavy_ties", rng.integers(0, 8, size=4096).astype(np.float32), 1024),
        ]
        # Realistic LLM distribution: high sink + high recency + sparse spikes.
        llm = rng.exponential(scale=0.3, size=8192).astype(np.float32)
        llm[:64] += 6.0
        llm[-128:] += 5.0
        llm[2048:2064] += 5.5
        cases.append(("llm_realistic_8k", llm, 0))
        # Boundary IEEE754 positive subnormal / +0.0 / +inf nonnegative bit patterns.
        special = np.array(
            [0.0, struct.unpack("<f", struct.pack("<I", 1))[0], 1.0, float("inf")] * 300,
            dtype=np.float32,
        )
        cases.append(("special_nonneg_bits", special, 3))

        for name, scores, start in cases:
            with self.subTest(case=name):
                keys = _fp32_to_i32(scores)
                ref_k, ref_id = _reference_local_top512(keys, start)
                got_k, got_id = _simulate_select_streaming(keys, start)
                # Compare canonical sorted (key desc, id asc) winner sets.
                ref_pairs = sorted(
                    zip(ref_k.tolist(), ref_id.tolist(), strict=True), key=lambda p: (-p[0], p[1])
                )
                got_pairs = sorted(
                    zip(got_k.tolist(), got_id.tolist(), strict=True), key=lambda p: (-p[0], p[1])
                )
                self.assertEqual(got_pairs, ref_pairs)
                # For full > 512, streaming compaction must preserve strictly ascending IDs.
                if len(keys) > 512:
                    self.assertTrue(np.all(np.diff(got_id) > 0))


if __name__ == "__main__":
    unittest.main()
