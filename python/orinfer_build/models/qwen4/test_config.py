"""CPU unit tests for Qwen4-35B-A3B architecture contract and MTP/GDN invariants."""

from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[4]


class Qwen4ContractTests(unittest.TestCase):
    def test_architecture_contract_declares_qwen4_35b_a3b(self):
        contract = json.loads((ROOT / "configs" / "architecture-contract.json").read_text())
        qwen4 = contract["families"]["qwen4"]
        text = qwen4["supported_text"]
        self.assertEqual(text["model_type"], "qwen4_moe_text")
        self.assertEqual(text["hidden_size"], 2048)
        self.assertEqual(text["num_hidden_layers"], 40)
        self.assertEqual(len(text["layer_types"]), 40)
        self.assertEqual(text["layer_types"].count("linear_attention"), 30)
        self.assertEqual(text["layer_types"].count("full_attention"), 10)
        self.assertEqual(text["num_experts"], 256)
        self.assertEqual(text["num_experts_per_tok"], 8)
        self.assertEqual(text["hc_count"], 4)
        self.assertEqual(text["hc_lowrank"], 256)
        self.assertEqual(text["ple_layer_ids"], [2])
        self.assertIn("qwen4-35b-a3b", qwen4["release_variants"])

    def test_qwen4_mtp_and_verify_capacities(self):
        from orinfer_build.models.qwen4 import mtp, optimize

        self.assertEqual(mtp.WARM, 4096)
        self.assertEqual(mtp.VERIFY, 24)
        self.assertEqual(mtp.RING, 4096)
        self.assertEqual(optimize.CAPACITY, 4096)
        self.assertEqual(optimize.EXPANDED_CAPACITY, 12288)


if __name__ == "__main__":
    unittest.main()
