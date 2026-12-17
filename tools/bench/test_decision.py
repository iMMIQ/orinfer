"""Unit tests for the /v1/systemone decision benchmark harness."""

import copy
import unittest

from tools.bench.decision import (
    _mutate_fresh_images,
    compare,
    compare_answers,
    generate_workload,
    validate_response,
)


class DecisionBenchTests(unittest.TestCase):
    def test_validate_response_checks_schema_and_probabilities(self):
        req = {
            "state": "test",
            "questions": {
                "route": {"type": "choice", "criteria": {"a": None, "b": None}},
                "safe": {"type": "noul"},
                "urg": {"type": "score", "criteria": ["low", "high"]},
            },
        }
        good = {
            "usage": {"input_tokens": 120, "output_tokens": 0},
            "answers": {
                "route": {"type": "choice", "choice": "a", "probabilities": {"a": 0.7, "b": 0.3}},
                "safe": {"type": "noul", "noul": 0.9},
                "urg": {"type": "score", "score": 0.25, "probabilities": {"0": 0.75, "1": 0.25}},
            },
        }
        tokens, answers = validate_response(req, good)
        self.assertEqual(tokens, 120)
        self.assertEqual(set(answers.keys()), {"route", "safe", "urg"})

        bad_sum = copy.deepcopy(good)
        bad_sum["answers"]["route"]["probabilities"]["a"] = 0.9
        with self.assertRaises(ValueError):
            validate_response(req, bad_sum)

        bad_tok = copy.deepcopy(good)
        bad_tok["usage"]["input_tokens"] = 0
        with self.assertRaises(ValueError):
            validate_response(req, bad_tok)

    def test_compare_rejects_token_or_workload_mismatch_and_reports_parity(self):
        ans = {
            "route": {"type": "choice", "choice": "a", "probabilities": {"a": 0.85, "b": 0.15}},
            "safe": {"type": "noul", "noul": 0.92},
        }
        baseline = {
            "task": "decision",
            "requests_sha256": "abc",
            "identity": {"backend": "vllm"},
            "cases": [
                {
                    "id": "T-1Q",
                    "questions": 2,
                    "input_tokens": 330,
                    "median_s": 0.15,
                    "tokens_per_s": 2200.0,
                    "answers": ans,
                }
            ],
            "concurrency": [
                {
                    "case_id": "T-1Q",
                    "concurrency": 8,
                    "req_per_s": 10.0,
                    "p99_ms": 800.0,
                    "tokens_per_s": 3300.0,
                    "errors": 0,
                }
            ],
        }
        candidate = copy.deepcopy(baseline)
        candidate["cases"][0]["median_s"] = 0.06
        candidate["cases"][0]["tokens_per_s"] = 5500.0
        candidate["cases"][0]["answers"]["safe"]["noul"] = 0.91
        candidate["concurrency"][0]["req_per_s"] = 25.0
        result = compare(baseline, candidate)
        self.assertAlmostEqual(result["geometric_mean_speedup"], 2.5)
        self.assertEqual(result["quality_summary"]["decision_matches"], 2)
        self.assertAlmostEqual(result["quality_summary"]["max_prob_diff"], 0.01)
        self.assertAlmostEqual(result["concurrency"][0]["qps_speedup"], 2.5)

        bad_tok = copy.deepcopy(candidate)
        bad_tok["cases"][0]["input_tokens"] = 329
        with self.assertRaisesRegex(ValueError, "Input token count differs"):
            compare(baseline, bad_tok)

        bad_hash = copy.deepcopy(candidate)
        bad_hash["requests_sha256"] = "def"
        with self.assertRaises(ValueError):
            compare(baseline, bad_hash)

    def test_compare_answers_tracks_non_tie_disagreement(self):
        ref = {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}}}
        got = {"q": {"type": "choice", "choice": "b", "probabilities": {"a": 0.4, "b": 0.6}}}
        q = compare_answers(ref, got)
        self.assertEqual(q["decision_matches"], 0)
        self.assertEqual(q["non_tie_matches"], 0)
        self.assertEqual(q["non_tie_total"], 1)

    def test_workload_generation_and_fresh_image_mutation(self):
        w = generate_workload(seed=20261002)
        ids = [c["id"] for c in w["cases"]]
        self.assertIn("T-1Q-short", ids)
        self.assertIn("T-16Q-ticket", ids)
        self.assertIn("MM-1.6MP-8Q", ids)
        mm_case = next(c for c in w["cases"] if c["id"] == "MM-0.5MP-2Q")
        mut1 = _mutate_fresh_images(mm_case["request"], 1)
        mut2 = _mutate_fresh_images(mm_case["request"], 2)
        self.assertNotEqual(mut1["images"][0], mut2["images"][0])


if __name__ == "__main__":
    unittest.main()
