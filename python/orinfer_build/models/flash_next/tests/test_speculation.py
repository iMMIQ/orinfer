import unittest
from orinfer_build.models.flash_next.roles import role
from orinfer_build.quantization.flash_next_aux import tasks, policy
from orinfer_build.models.flash_next.weights import coverage


class SpeculationTests(unittest.TestCase):
    def test_mtp_roles_and_separate_conversion_coverage(self):
        self.assertEqual(role("mtp.layers.0.self_attn.q_proj.weight"), "blk.48.attn_q.weight")
        self.assertEqual(role("mtp.pre_fc_norm_hidden.weight"), "pre_fc_norm_hidden.weight")
        with self.assertRaises(ValueError):
            role("mtp.layers.1.self_attn.q_proj.weight")

        class Source:
            def __init__(self):
                self.weight_map = {
                    "mtp.fc_hidden.weight": "x",
                    "model.language_model.norm.weight": "x",
                    "lm_head.weight": "x",
                }

            def tensor(self, name):
                return "x", 0, {"shape": [128, 128], "dtype": "BF16"}

        source = Source()
        selected = tasks(source, component="mtp")
        self.assertEqual([t["tensor"] for t in selected], ["mtp.fc_hidden.weight"])
        self.assertEqual(policy("mtp.fc_hidden.weight", {"shape": [128, 128]}), "original")
        records = [
            {
                "tensor": "mtp.fc_hidden.weight",
                "first": 0,
                "count": 128,
                "kind": "original",
                "group": "aux",
                "source_shape": [128, 128],
                "dtype": "BF16",
            }
        ]
        self.assertTrue(coverage(source, records, component="mtp")["complete"])
        with self.assertRaises(ValueError):
            coverage(source, records)


if __name__ == "__main__":
    unittest.main()
