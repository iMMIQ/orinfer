"""Unit tests for DSv4.1 full-refresh 1214 export, FRACTAL_NZ W8, Engram C11, EP8, and corpus."""

from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import struct
import tarfile
import tempfile
import unittest

import numpy as np

from orinfer_build.common.files import atomic_json, file_hash
from orinfer_build.common.shared_json import decode as decode_shared_json
from orinfer_build.common.shared_json import encode as encode_shared_json
from orinfer_build.models.deepseek_v41.build_calib_corpus import (
    build_corpus,
    collect_eval_fingerprints,
    is_disjoint,
)
from orinfer_build.models.deepseek_v41.calibrate_norot import select_sensitive_layers
from orinfer_build.models.deepseek_v41.colab_stream_quantize import (
    _merge_safetensors_files,
    gptq_quantize_torch,
    ssz_w4_torch,
    verify_model_contract,
    write_safetensors_shard,
)
from orinfer_build.models.deepseek_v41.ep8_balance import (
    rank_imbalance,
    solve_ep8_placement,
    validate_ep8_placement,
)
from orinfer_build.models.deepseek_v41.export_release import verify_release
from orinfer_build.models.deepseek_v41.official import FP8_VALUES, decode_scale
from orinfer_build.models.deepseek_v41.quantize_norot import GPTQQuantizer, SSZQuantizer
from orinfer_build.models.deepseek_v41.refresh_release import (
    EngramQuantizer,
    FullRefreshRelease,
    engram_stream_chunks,
    is_allowed_constant_tensor,
    repack_compact_execution_package,
    rewrite_target_w8_layers,
)
from orinfer_build.models.deepseek_v41.weight_layout import (
    int8_nz_from_kn,
    int8_transposed_nz_from_kn,
    restore_int8_nz,
    restore_int8_transposed_nz,
)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {}
    offset = 0
    ordered = []
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = dict(
            dtype=dtype, shape=list(arr.shape), data_offsets=[offset, offset + len(raw)]
        )
        offset += len(raw)
        ordered.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode()
    hdr_bytes += b" " * ((-len(hdr_bytes)) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for raw in ordered:
            f.write(raw)


class RefreshReleaseTests(unittest.TestCase):
    def test_int8_fractal_nz_and_transposed_nz_exact_roundtrip(self):
        rng = np.random.default_rng(20261214)
        e, k, n = 3, 64, 96
        w_kn = rng.integers(-127, 128, size=(e, k, n), dtype=np.int8)

        nz = int8_nz_from_kn(w_kn)
        self.assertEqual(nz.shape, (e, n // 32, k // 16, 16, 32))
        self.assertEqual(nz.dtype, np.int8)
        # Spot-check exact element addressing: [e, n//32, k//16, k%16, n%32] == w_kn[e, k, n]
        for ei in range(e):
            for ki in (0, 15, 16, 47, 63):
                for ni in (0, 31, 32, 63, 95):
                    self.assertEqual(
                        int(nz[ei, ni // 32, ki // 16, ki % 16, ni % 32]),
                        int(w_kn[ei, ki, ni]),
                    )
        np.testing.assert_array_equal(restore_int8_nz(nz), w_kn)

        tnz = int8_transposed_nz_from_kn(w_kn)
        self.assertEqual(tnz.shape, (e, k // 32, n // 16, 16, 32))
        self.assertEqual(tnz.dtype, np.int8)
        # Spot-check transposed addressing: [e, k//32, n//16, n%16, k%32] == w_kn[e, k, n]
        for ei in range(e):
            for ki in (0, 15, 31, 32, 63):
                for ni in (0, 15, 16, 79, 95):
                    self.assertEqual(
                        int(tnz[ei, ki // 32, ni // 16, ni % 16, ki % 32]),
                        int(w_kn[ei, ki, ni]),
                    )
        np.testing.assert_array_equal(restore_int8_transposed_nz(tnz), w_kn)

    def test_engram_c11_stream_quantizer_beats_or_matches_minmax_and_packs_288b(self):
        rng = np.random.default_rng(20261214)
        rows, width = 200, 256
        groups = width // 32
        # Valid non-NaN F8_E4M3 codes (avoid 127 and 255)
        valid_codes = np.array([i for i in range(256) if i not in (127, 255)], dtype=np.uint8)
        w_fp8 = rng.choice(valid_codes, size=(rows, width))
        s_ue8m0 = rng.integers(120, 132, size=(rows, groups), dtype=np.uint8)
        # Inject an all-zero row and an exponent-zero row to test edge safety
        w_fp8[0, :] = 0
        w_fp8[1, :32] = 0

        w_ref = FP8_VALUES[w_fp8] * np.repeat(decode_scale(s_ue8m0), 32, axis=1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            quant = EngramQuantizer(tmp_path / "cache", n_threads=2)
            st_path = tmp_path / "engram.safetensors"
            _write_safetensors(
                st_path,
                {
                    "layers.1.engram.embed.weight": ("F8_E4M3", w_fp8),
                    "layers.1.engram.embed.scale": ("F8_E8M0", s_ue8m0),
                },
            )
            hlen = struct.unpack("<Q", st_path.read_bytes()[:8])[0]
            hdr = json.loads(st_path.read_bytes()[8 : 8 + hlen].decode())
            base = 8 + hlen
            stats = dict(err=0.0, energy=0.0)
            payload = b"".join(
                engram_stream_chunks(
                    quantizer=quant,
                    w_file=str(st_path),
                    w_offset=base + hdr["layers.1.engram.embed.weight"]["data_offsets"][0],
                    s_file=str(st_path),
                    s_offset=base + hdr["layers.1.engram.embed.scale"]["data_offsets"][0],
                    rows=rows,
                    width=width,
                    block_rows=64,
                    n_threads=2,
                    stats_acc=stats,
                )
            )
            self.assertEqual(len(payload), rows * 288)
            recs = np.frombuffer(payload, dtype=np.uint8).reshape(rows, 288)
            q_out = recs[:, :256].view(np.int8)
            s_out = np.frombuffer(recs[:, 256:].tobytes(), dtype="<f4").reshape(rows, 8)
            self.assertTrue(np.all(q_out[0] == 0))
            self.assertTrue(np.isfinite(s_out).all())
            self.assertTrue(np.all(s_out > 0.0))

            recon = q_out.reshape(rows, 8, 32).astype(np.float32) * s_out[:, :, None]
            rel_l2 = float(
                np.linalg.norm(recon.reshape(rows, width) - w_ref) / np.linalg.norm(w_ref)
            )
            self.assertLess(rel_l2, 0.01)
            # Compare against plain symmetric minmax [-127, 127]
            wg = w_ref.reshape(rows, 8, 32)
            mm_s = np.maximum(np.abs(wg).max(axis=2) / 127.0, 1e-30).astype(np.float32)
            mm_q = np.rint(wg / mm_s[:, :, None]).clip(-127, 127).astype(np.int8)
            mm_l2 = float(
                np.linalg.norm((mm_q * mm_s[:, :, None]).reshape(rows, width) - w_ref)
                / np.linalg.norm(w_ref)
            )
            self.assertLessEqual(rel_l2, mm_l2 + 1e-6)
            self.assertAlmostEqual((stats["err"] / stats["energy"]) ** 0.5, rel_l2, places=4)

    def test_ep8_balance_reduces_heavy_skew_deterministically(self):
        rng = np.random.default_rng(20261214)
        counts = np.zeros((40, 384), dtype=np.float64)
        for layer in range(40):
            # Heavy hotspot on rank 0 experts (0..47)
            c = rng.exponential(scale=10.0, size=384)
            c[:48] *= 8.0
            counts[layer] = np.round(c)
        counts[39] = 0.0  # All-zero edge case -> identity

        perms1, summary1 = solve_ep8_placement(counts, num_ranks=8)
        perms2, _ = solve_ep8_placement(counts, num_ranks=8)
        self.assertEqual(perms1, perms2)
        validate_ep8_placement(perms1, expected_layers=40, total_experts=384, num_ranks=8)
        self.assertEqual(perms1[39], list(range(384)))
        self.assertGreater(summary1["mean_imbalance_before"], 3.0)
        self.assertLess(summary1["max_imbalance_after"], 1.02)
        self.assertLess(rank_imbalance(counts[0], perms1[0], num_ranks=8), 1.01)

    def test_select_sensitive_layers_ranks_by_residual_impact(self):
        records = [
            dict(layer=i, residual_impact=0.001 * (i + 1), ffn_rel_err=0.01) for i in range(40)
        ]
        records[15]["residual_impact"] = 0.50
        records[7]["residual_impact"] = 0.30
        records[39]["residual_impact"] = 0.20
        rec = select_sensitive_layers(records, w8_budget=2, cd_budget=8)
        self.assertEqual(rec["w8_layers_top_impact"], [7, 15])
        self.assertEqual(rec["w8_layers_with_tail_39"], [15, 39])
        self.assertEqual(len(rec["cd_layers"]), 8)
        self.assertNotIn(7, rec["cd_layers"])
        self.assertNotIn(15, rec["cd_layers"])
        self.assertIn(39, rec["cd_layers"])

    def test_rewrite_target_w8_layers_switches_bidirectionally_across_w4_and_w4a4_packets(self):
        def make_w4_block(layer: int, split_a4: bool):
            up_op = "w4_a4" if split_a4 else "w4"
            return [
                dict(
                    op="kernel",
                    manifest="gather_a4.json" if split_a4 else "gather_a8.json",
                    buffers=["in", f"L{layer}.counts", "out_a"],
                ),
                dict(
                    op=up_op,
                    name=f"p.L{layer}.up",
                    experts=48,
                    input=5120,
                    output=4608,
                    groups=f"L{layer}.split_counts" if split_a4 else f"L{layer}.counts",
                    expected_expert_rows=16,
                    weight_layout="transposed_nz",
                    buffers=[
                        "out_a",
                        f"w.L{layer}.['w1', 'w3'].packed",
                        f"w.L{layer}.['w1', 'w3'].scale",
                        f"w.L{layer}.['w1', 'w3'].assist",
                        "tok_s",
                        "up_out",
                    ],
                ),
                dict(
                    op="kernel",
                    manifest="finish_a4.json" if split_a4 else "swiglu_a8.json",
                    buffers=[
                        "up_out",
                        f"w.L{layer}.['w1', 'w3'].assist",
                        f"L{layer}.counts",
                        "dn_in",
                    ],
                ),
                dict(
                    op="w4",
                    name=f"p.L{layer}.down",
                    experts=48,
                    input=2304,
                    output=5120,
                    groups=f"L{layer}.counts",
                    expected_expert_rows=16,
                    weight_layout="transposed_nz",
                    buffers=[
                        "dn_in",
                        f"w.L{layer}.['w2'].packed",
                        f"w.L{layer}.['w2'].scale",
                        f"w.L{layer}.['w2'].assist",
                        "dn_s",
                        "dn_out",
                    ],
                ),
            ]

        def make_w8_block(layer: int):
            return [
                dict(
                    op="kernel",
                    manifest="gather_a8.json",
                    buffers=["in", f"L{layer}.counts", "out_a8"],
                ),
                dict(
                    op="w8",
                    name=f"p.L{layer}.up",
                    experts=48,
                    input=5120,
                    output=4608,
                    groups=f"L{layer}.counts",
                    weight_layout="nz",
                    buffers=[
                        "out_a8",
                        f"w.L{layer}.['w1', 'w3'].packed",
                        f"w.L{layer}.['w1', 'w3'].scale",
                        f"w.L{layer}.['w1', 'w3'].assist",
                        "tok_s",
                        "up_out_a8",
                    ],
                ),
                dict(op="kernel", manifest="swiglu_a8.json", buffers=["up_out_a8", "dn_in_a8"]),
                dict(
                    op="w8",
                    name=f"p.L{layer}.down",
                    experts=48,
                    input=2304,
                    output=5120,
                    groups=f"L{layer}.counts",
                    weight_layout="nz",
                    buffers=[
                        "dn_in_a8",
                        f"w.L{layer}.['w2'].packed",
                        f"w.L{layer}.['w2'].scale",
                        f"w.L{layer}.['w2'].assist",
                        "dn_s",
                        "dn_out",
                    ],
                ),
            ]

        layers = [0, 7, 15, 39]
        p0_body = [
            s
            for layer in layers
            for s in (make_w8_block(layer) if layer in (15, 39) else make_w4_block(layer, False))
        ]
        p2_body = [
            s
            for layer in layers
            for s in (make_w8_block(layer) if layer in (15, 39) else make_w4_block(layer, True))
        ]
        draft_body = [
            dict(op="w8", name="d.L40.up", weight_layout="nd"),
            dict(op="w8", name="d.L40.down", weight_layout="nd"),
        ]
        model = dict(
            ranks=[
                dict(
                    rank=0,
                    packets=[
                        dict(role="target", body=p0_body, head=[]),
                        dict(role="target", body=p2_body, head=[]),
                        dict(role="draft", body=draft_body, head=[]),
                    ],
                )
            ]
        )

        summary = rewrite_target_w8_layers(
            model, target_w8_layers=[7, 39], w8_layout="nz", draft_w8_layout="transposed_nz"
        )
        self.assertEqual(summary["base_w8_layers"], [15, 39])
        self.assertEqual(summary["switched_to_w8"], [7])
        self.assertEqual(summary["switched_to_w4"], [15])

        # Verify P2 switched L7 -> w8(nz) and L15 -> w4_a4(transposed_nz) with exact L-refs
        p2_ops = {s["name"]: s for s in model["ranks"][0]["packets"][1]["body"] if "name" in s}
        self.assertEqual(p2_ops["p.L7.up"]["op"], "w8")
        self.assertEqual(p2_ops["p.L7.up"]["weight_layout"], "nz")
        self.assertNotIn("expected_expert_rows", p2_ops["p.L7.up"])
        self.assertEqual(p2_ops["p.L7.up"]["buffers"][1], "w.L7.['w1', 'w3'].packed")
        self.assertEqual(p2_ops["p.L15.up"]["op"], "w4_a4")
        self.assertEqual(p2_ops["p.L15.up"]["weight_layout"], "transposed_nz")
        self.assertEqual(p2_ops["p.L15.up"]["expected_expert_rows"], 16)
        self.assertEqual(p2_ops["p.L15.up"]["groups"], "L15.split_counts")
        self.assertEqual(p2_ops["p.L15.down"]["op"], "w4")
        self.assertEqual(p2_ops["p.L15.down"]["buffers"][1], "w.L15.['w2'].packed")
        self.assertEqual(
            model["ranks"][0]["packets"][2]["body"][0]["weight_layout"], "transposed_nz"
        )

    def test_full_refresh_coverage_guard_rejects_unoverwritten_legacy_weights(self):
        self.assertTrue(is_allowed_constant_tensor("native.00014.batch.decode.ones1"))
        self.assertTrue(is_allowed_constant_tensor("native.norot.ones1280"))
        self.assertTrue(is_allowed_constant_tensor("dspark.00002.dspark.warm_decode.ones32"))
        self.assertFalse(
            is_allowed_constant_tensor(
                "native.00013.w.layers.0.attn.wo_a.weight.0-1024.0-4096.bf16"
            )
        )
        self.assertFalse(is_allowed_constant_tensor("layers.1.engram.embed.records.part0000"))

        rel = FullRefreshRelease.__new__(FullRefreshRelease)
        rel.index = dict(weight_map={})
        rel.payloads = {}
        rel.payload_dtypes = {}
        rel.override_groups = {}
        rel.file_replacements = {}
        rel.stream_replacements = {}
        rel.replaced_tensors = set()
        rel.refresh_summary = {}
        rel.groups = defaultdict(list)
        rel.rewrite_groups = set()

        entry = dict(dtype="F32", shape=[8], bytes=32, source=dict(file="/fake", offset=0))
        rel._iter_old_tensors = lambda: [
            (
                "weights/shared/model-common.safetensors",
                Path("/fake"),
                {},
                "native.00014.batch.decode.ones1",
                entry,
            ),
            (
                "weights/gpu/rank-00/layers-00-03.safetensors",
                Path("/fake"),
                {},
                "native.00013.w.layers.0.attn.wo_a.weight.0-1024.0-4096.bf16",
                entry,
            ),
        ]
        with self.assertRaisesRegex(RuntimeError, "Full-refresh coverage check failed"):
            rel._assemble_and_verify_full_coverage()

        # Once the model weight tensor is overwritten, only the allowlisted constant remains.
        rel.overwrite_named_tensor(
            "native.00013.w.layers.0.attn.wo_a.weight.0-1024.0-4096.bf16",
            np.ones(8, dtype=np.float32),
            dtype="F32",
            group="weights/gpu/rank-00/layers-00-03.safetensors",
        )
        rel._assemble_and_verify_full_coverage()
        self.assertEqual(
            rel.refresh_summary["preserved_constants"], ["native.00014.batch.decode.ones1"]
        )

    def test_verify_release_accepts_root_vision_shard_and_shared_json_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "model"
            exec_cache = root / "exec"
            w_arr = np.arange(16, dtype=np.int8).reshape(4, 4)
            v_arr = np.ones((4,), dtype=np.uint16)
            _write_safetensors(out / "weights/shared/common.safetensors", {"t0": ("I8", w_arr)})
            _write_safetensors(out / "vision.safetensors", {"image_start": ("BF16", v_arr)})

            index = dict(
                weight_map={
                    "t0": "weights/shared/common.safetensors",
                    "image_start": "vision.safetensors",
                },
                row_shards={},
            )
            atomic_json(out / "model.safetensors.index.json", index)
            manifest = dict(
                files={
                    "weights/shared/common.safetensors": dict(
                        bytes=(out / "weights/shared/common.safetensors").stat().st_size,
                        sha256=file_hash(out / "weights/shared/common.safetensors"),
                        tensors={"t0": "unused"},
                    ),
                    "vision.safetensors": dict(
                        bytes=(out / "vision.safetensors").stat().st_size,
                        sha256=file_hash(out / "vision.safetensors"),
                        tensors={"image_start": "unused"},
                    ),
                },
                logical_shapes={},
            )
            atomic_json(out / "release-manifest.json", manifest)

            plan = dict(
                index=dict(
                    file="model.safetensors.index.json",
                    sha256=file_hash(out / "model.safetensors.index.json"),
                ),
                ranks=[
                    dict(
                        rank=0,
                        buffers=[
                            dict(
                                name="b0",
                                bytes=16,
                                prepared_tensor=dict(name="t0", dtype="I8", shape=[4, 4]),
                            )
                        ],
                    )
                ],
            )
            pkg = exec_cache / "deadbeef"
            pkg.mkdir(parents=True)
            atomic_json(pkg / "model.json", encode_shared_json(plan))
            (out / "cache").mkdir()
            atomic_json(out / "cache/model.json", dict(execution_package="deadbeef"))

            proof = verify_release(out, workers=2, execution_output=exec_cache)
            self.assertEqual(proof["files"], 2)
            self.assertEqual(proof["prepared_bindings"], 1)

    def test_build_calib_corpus_packs_disjoint_sequences(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        vocab = {
            "<｜begin▁of▁sentence｜>": 0,
            "<｜end▁of▁sentence｜>": 1,
            "alpha": 2,
            "beta": 3,
            "gamma": 4,
            "delta": 5,
            "epsilon": 6,
            "zeta": 7,
        }
        tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<｜end▁of▁sentence｜>"))
        tok.pre_tokenizer = Whitespace()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tok_path = tmp_path / "tokenizer.json"
            tok.save(str(tok_path))

            src_a = tmp_path / "a.txt"
            src_b = tmp_path / "b.jsonl"
            # Generate distinct docs per domain
            src_a.write_text(" ".join(["alpha beta gamma delta"] * 80))
            fps = collect_eval_fingerprints()
            self.assertTrue(fps)
            sorted_fps = sorted(fps)
            leak_sample = sorted_fps[0]
            for fp in sorted_fps[:50]:
                self.assertFalse(is_disjoint(fp, fps))
            # Shifted and whitespace-perturbed match must also be rejected.
            perturbed = f"prefix\n  {leak_sample[:17]}   \t{leak_sample[17:]}  suffix"
            self.assertFalse(is_disjoint(perturbed, fps))
            src_b.write_text(
                "\n".join(
                    [
                        json.dumps({"text": leak_sample}),
                        json.dumps({"text": " ".join(["epsilon zeta alpha beta"] * 80)}),
                    ]
                )
            )
            out = tmp_path / "corpus.json"
            summary = build_corpus(
                tokenizer_path=tok_path,
                output_path=out,
                num_seqs=4,
                seq_len=32,
                seed=42,
                local_sources={"dom_a": src_a, "dom_b": src_b},
            )
            self.assertEqual(summary["num_seqs"], 4)
            self.assertEqual(summary["seq_len"], 32)
            self.assertEqual(summary["total_tokens"], 128)
            data = json.loads(out.read_text())
            self.assertEqual(len(data["sequences"]), 4)
            for s in data["sequences"]:
                self.assertEqual(len(s["tokens"]), 32)

    def test_rewrite_target_w8_layers_switches_join_and_moe_combine_spans(self):
        def make_block(layer: int, is_w8: bool, extra_joins: int):
            if is_w8:
                return (
                    [
                        dict(op="kernel", manifest="gather_a8.json", buffers=[f"L{layer}.counts"]),
                        dict(
                            op="w8",
                            name=f"m2048.L{layer}.up",
                            weight_layout="nz",
                            buffers=["in", f"w.L{layer}.['w1', 'w3'].packed"],
                        ),
                        dict(op="kernel", manifest="swiglu_a8.json", buffers=["u", "a"]),
                        dict(
                            op="w8",
                            name=f"m2048.L{layer}.down",
                            weight_layout="nz",
                            buffers=["a", f"w.L{layer}.['w2'].packed"],
                        ),
                    ]
                    + [dict(op="join") for _ in range(extra_joins)]
                    + [
                        dict(
                            op="kernel",
                            manifest="moe_combine.json",
                            buffers=["expert.output", "expert.local"],
                        )
                    ]
                )
            return (
                [
                    dict(op="kernel", manifest="gather_a4.json", buffers=[f"L{layer}.counts"]),
                    dict(
                        op="w4_a4",
                        name=f"m2048.L{layer}.up",
                        expected_expert_rows=16,
                        weight_layout="transposed_nz",
                        buffers=["in", f"w.L{layer}.['w1', 'w3'].packed"],
                    ),
                    dict(
                        op="kernel",
                        manifest="finish_a4.json",
                        buffers=[f"w.L{layer}.['w1', 'w3'].assist", f"L{layer}.counts"],
                    ),
                    dict(
                        op="w4_a4",
                        name=f"m2048.L{layer}.down",
                        expected_expert_rows=16,
                        weight_layout="transposed_nz",
                        buffers=["a", f"w.L{layer}.['w2'].packed"],
                    ),
                ]
                + [dict(op="join") for _ in range(extra_joins)]
                + [
                    dict(
                        op="kernel",
                        manifest="moe_combine_a4.json",
                        buffers=["down.partial", f"w.L{layer}.['w2'].assist", "expert.local"],
                    )
                ]
            )

        p2_body = make_block(7, False, 1) + make_block(15, True, 1)
        p3_body = make_block(7, False, 2) + make_block(15, True, 2)
        model = dict(
            ranks=[
                dict(
                    rank=0,
                    packets=[
                        dict(role="target", body=p2_body, head=[]),
                        dict(role="target", body=p3_body, head=[]),
                    ],
                )
            ]
        )
        rewrite_target_w8_layers(model, target_w8_layers=[7], w8_layout="nz")
        # Both P2 (1 join) and P3 (2 joins) must swap moe.combine <-> moe.combine_a4 cleanly!
        for pi, span in ((0, 6), (1, 7)):
            b = model["ranks"][0]["packets"][pi]["body"]
            self.assertEqual(len(b), 2 * span)
            self.assertEqual(b[1]["op"], "w8")
            self.assertEqual(b[span - 1]["manifest"], "moe_combine.json")
            self.assertEqual(b[span + 1]["op"], "w4_a4")
            self.assertEqual(b[2 * span - 1]["manifest"], "moe_combine_a4.json")
            self.assertIn("w.L15.['w2'].assist", b[2 * span - 1]["buffers"])

    def test_repack_compact_execution_package_updates_plan_and_draft_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src_pkg"
            (src / "data").mkdir(parents=True)
            (src / "generated").mkdir(parents=True)
            (src / "licenses").mkdir(parents=True)

            old_gate = bytes([1, 2, 3, 4])
            (src / "data/draft_bf16_mtp0_ffn_gate.bin").write_bytes(old_gate)
            (src / "generated/base_cos.xor.xz").write_bytes(b"fake-xz")
            rope_out = dict(file="rope-524288/data/base_cos.bin", sha256="aa" * 32)
            plan = dict(
                index=dict(file="model.safetensors.index.json", sha256="00" * 32),
                rope=dict(base_cos=rope_out),
                ranks=[
                    dict(
                        rank=0,
                        buffers=[
                            dict(
                                name="bf16.dspark.draft.w.mtp.0.ffn.gate.weight",
                                bytes=4,
                                data=dict(
                                    file="data/draft_bf16_mtp0_ffn_gate.bin",
                                    sha256=file_hash(src / "data/draft_bf16_mtp0_ffn_gate.bin"),
                                ),
                            )
                        ],
                        packets=[],
                    )
                ],
            )
            atomic_json(src / "model.json", encode_shared_json(plan), compact=True)
            pkg = dict(
                schema_version=1,
                backend="ascend",
                plan=dict(file="model.json", sha256=file_hash(src / "model.json")),
                generated_assets=[
                    dict(
                        output=rope_out,
                        recipe=dict(
                            kind="rope_f32_v1",
                            corrections=dict(
                                file="generated/base_cos.xor.xz",
                                sha256=file_hash(src / "generated/base_cos.xor.xz"),
                            ),
                        ),
                    )
                ],
            )
            atomic_json(src / "package.json", pkg, compact=True)
            old_digest = file_hash(src / "package.json")

            updated = json.loads(json.dumps(plan))
            updated["index"]["sha256"] = "11" * 32
            new_gate = bytes([9, 8, 7, 6])
            archive = root / "out.tar.xz"
            new_digest, out_dir = repack_compact_execution_package(
                src,
                updated,
                root / "cache",
                data_overrides={"data/draft_bf16_mtp0_ffn_gate.bin": new_gate},
                archive_path=archive,
            )
            self.assertNotEqual(new_digest, old_digest)
            self.assertEqual((out_dir / "data/draft_bf16_mtp0_ffn_gate.bin").read_bytes(), new_gate)
            decoded = decode_shared_json(json.loads((out_dir / "model.json").read_text()))
            self.assertEqual(decoded["index"]["sha256"], "11" * 32)
            self.assertEqual(
                decoded["ranks"][0]["buffers"][0]["data"]["sha256"],
                file_hash(out_dir / "data/draft_bf16_mtp0_ffn_gate.bin"),
            )
            with tarfile.open(archive, "r:xz") as tar:
                names = set(tar.getnames())
            self.assertIn(f"{new_digest}/package.json", names)
            self.assertIn(f"{new_digest}/generated/base_cos.xor.xz", names)

    def test_write_and_merge_safetensors_and_contract_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = np.arange(12, dtype=np.int8).reshape(3, 4)
            b = np.linspace(1.0, 4.0, 4, dtype="<f4")
            p1 = root / "p1.safetensors"
            p2 = root / "p2.safetensors"
            write_safetensors_shard(p1, [("t_a", "I8", [3, 4], a)])
            write_safetensors_shard(p2, [("t_b", "F32", [4], b)])
            merged = root / "merged.safetensors"
            rec, metas = _merge_safetensors_files([p1, p2], merged)
            self.assertEqual(set(rec["tensors"].keys()), {"t_a", "t_b"})
            self.assertEqual(len(metas), 2)

            # Build minimal valid contract
            manifest_files = {
                "weights/shared/model-common.safetensors": rec,
                "weights/shared/embedding.safetensors": dict(
                    bytes=8, sha256="a" * 64, tensors={"embed.weight": "b" * 64}
                ),
                "weights/dspark/embedding.safetensors": dict(
                    bytes=8, sha256="c" * 64, tensors={"mtp.0.embed.weight": "d" * 64}
                ),
                "vision.safetensors": dict(
                    bytes=309 * 4,
                    sha256="e" * 64,
                    tensors={f"v.{i}": "f" * 64 for i in range(309)},
                ),
            }
            for i in range(96):
                manifest_files[f"weights/host/s{i:02d}.safetensors"] = dict(
                    bytes=288, sha256="1" * 64, tensors={f"eng.{i:02d}": "2" * 64}
                )
            weight_map = {t: f for f, r in manifest_files.items() for t in r["tensors"]}
            tensor_meta = {
                "t_a": dict(dtype="I8", shape=[3, 4], bytes=12),
                "t_b": dict(dtype="F32", shape=[4], bytes=16),
            }
            model = dict(
                ranks=[
                    dict(
                        rank=0,
                        buffers=[
                            dict(
                                name="ba",
                                bytes=12,
                                prepared_tensor=dict(name="t_a", dtype="I8", shape=[3, 4]),
                            ),
                            dict(
                                name="bb",
                                bytes=16,
                                prepared_tensor=dict(name="t_b", dtype="F32", shape=[4]),
                            ),
                        ],
                    )
                ]
            )
            proof = verify_model_contract(model, weight_map, manifest_files, tensor_meta, set())
            self.assertEqual(proof["checked_bindings"], 2)
            # Reject illegal non-constant in constants_set
            with self.assertRaisesRegex(RuntimeError, "Non-constant legacy tensors leaked"):
                verify_model_contract(model, weight_map, manifest_files, tensor_meta, {"t_a"})

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires torch")
    def test_torch_gptq_and_ssz_match_c11_reference(self):
        import torch

        rng = np.random.default_rng(20261214)
        n, k = 48, 256
        w_np = rng.normal(0.0, 0.25, size=(n, k)).astype(np.float32)
        w_np[0, :] = 0.0  # All-zero row edge case
        x_act = rng.normal(0.0, 1.0, size=(512, k)).astype(np.float32)
        x_act[:, 17] = 0.0  # Dead column edge case
        h_np = (x_act.T @ x_act).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            ssz_c11 = SSZQuantizer(cache)
            gptq_c11 = GPTQQuantizer(cache, n_threads=2)

            q_ssz_c, s_ssz_c, nm_ssz_c = ssz_c11(w_np)
            q_ssz_t, s_ssz_t, nm_ssz_t = ssz_w4_torch(torch.from_numpy(w_np))
            self.assertAlmostEqual(nm_ssz_t, nm_ssz_c, delta=1e-4)
            self.assertTrue(np.all(q_ssz_t.numpy()[0] == 0))

            q_c0, s_c0, nm_c0 = gptq_c11.quantize_cpu(
                w_np, h_np, damp_frac=0.05, block_size=64, cd_iters=0
            )
            q_t0, s_t0, nm_t0 = gptq_quantize_torch(
                torch.from_numpy(w_np),
                torch.from_numpy(h_np),
                damp_frac=0.05,
                block_size=64,
                cd_iters=0,
            )
            self.assertAlmostEqual(nm_t0, nm_c0, delta=2e-4)
            self.assertEqual(q_t0.shape, (n, k))
            self.assertEqual(s_t0.shape, (n,))

            q_c1, s_c1, nm_c1 = gptq_c11.quantize_cpu(
                w_np, h_np, damp_frac=0.05, block_size=64, cd_iters=1
            )
            q_t1_c, _, nm_t1_c = gptq_quantize_torch(
                torch.from_numpy(w_np),
                torch.from_numpy(h_np),
                damp_frac=0.05,
                block_size=64,
                cd_pass_fn=gptq_c11.cd_pass,
                cd_iters=1,
                cd_threads=2,
            )
            q_t1_p, _, nm_t1_p = gptq_quantize_torch(
                torch.from_numpy(w_np),
                torch.from_numpy(h_np),
                damp_frac=0.05,
                block_size=64,
                cd_pass_fn=None,
                cd_iters=1,
            )
            self.assertLessEqual(nm_t1_c, nm_t0 + 1e-6)
            self.assertLessEqual(nm_t1_p, nm_t0 + 1e-6)
            self.assertAlmostEqual(nm_t1_c, nm_c1, delta=2e-4)
            self.assertAlmostEqual(nm_t1_p, nm_c1, delta=2e-4)


if __name__ == "__main__":
    unittest.main()
