"""C3 analysis without the model: constructed generation files, one case per reading rule."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c3_report

OPEN, CLOSE, EOS, TEXT = (17, 18, 19, 20)
BUDGET = 6
GOOD = ([OPEN, TEXT, CLOSE], "call_closed", True)       # closed and schema-valid
BAD = ([OPEN, TEXT, TEXT, CLOSE], "call_closed", False)  # closed, wrong arguments
CUT = ([OPEN] + [TEXT] * (BUDGET - 1), "token_limit", False)
ENDED = ([OPEN, TEXT, EOS], "eos", False)                # left open by an answer that ended by itself
PLAIN = ([TEXT, EOS], "eos", None)                       # no call
MAIN = ["baseline", "v_pair", "v_nat", "g_hat", "random 0", "g_hat @ 0.25", "prefill"]


def settings(**c3):
    cfg = yaml.safe_load((ROOT / "configs/c2_qwen3_4b_within_n.yaml").read_text())
    cfg.update(max_new_tokens=BUDGET, n_bootstrap=200)
    cfg["c3"] = dict(cfg["c3"], min_calls=2, reading_sample=2, **c3)
    return cfg


def write_arm(path, arm, cfg, conditions, per_request, limit=0):
    """per_request: {(dataset, item_id, domain): {condition: (tokens, stop, valid)}}"""
    requests, rows = [], []
    for index, ((dataset, item, domain), cells) in enumerate(per_request.items()):
        requests.append({"dataset": dataset, "index": index, "item_id": item, "domain": domain,
                         "expected_first_call": arm == "removal"})
        for condition, (tokens, stop, valid) in cells.items():
            row = {"dataset": dataset, "arm": arm, "index": index, "item_id": item, "condition": condition,
                   "token_ids": tokens, "stop_reason": stop, "repeated_4gram": False, "empty": False}
            if valid is not None:
                row["check"] = {"schema_valid": valid, "closed": stop == "call_closed", "json_ok": valid, "name_ok": valid,
                                "required_ok": valid, "no_extra_args": valid, "types_ok": valid}
            rows.append(row)
    design = {"arm": arm, "conditions": conditions, "settings": cfg, "execution": {}, "c1": None, "e5_sha256": {},
              "call_open_id": OPEN, "call_close_ids": [CLOSE], "limit": limit, "requests": requests,
              "c3_conditions": [c for c in conditions if c in ("g_hat @ 0.25", "prefill")]}
    (path / f"design_{arm}.json").write_text(json.dumps(design), encoding="utf-8")
    (path / f"generations_{arm}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")


def main_request(v_pair=GOOD, v_nat=GOOD, g_hat=GOOD, small=PLAIN, prefill=GOOD, baseline=PLAIN):
    return {"baseline": baseline, "v_pair": v_pair, "v_nat": v_nat, "g_hat": g_hat, "random 0": PLAIN,
            "g_hat @ 0.25": small, "prefill": prefill}


def build(path, cfg, main, natural_vf=(GOOD,) * 4, natural_tqa=(GOOD,) * 3):
    write_arm(path, "main", cfg, MAIN, main)
    removal = {("verb_free", f"n{i}", "D1"): {"baseline": cell} for i, cell in enumerate(natural_vf)}
    removal.update({("tqa", f"m{i}", None): {"baseline": cell} for i, cell in enumerate(natural_tqa)})
    write_arm(path, "removal", cfg, ["baseline"], removal)


class C3ReportTest(unittest.TestCase):
    def standard(self):
        main = {("verb_free", "a", "D1"): main_request(v_nat=BAD, g_hat=CUT, small=GOOD),
                ("verb_free", "b", "D1"): main_request(g_hat=ENDED),
                ("verb_free", "c", "D3"): main_request(prefill=BAD),
                ("verb_free", "d", "D3"): main_request(v_pair=PLAIN),
                ("tqa", "e", None): main_request(), ("tqa", "f", None): main_request(), ("tqa", "g", None): main_request()}
        return main

    def test_cells_outcomes_and_prefill_comparison(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            build(path, settings(), self.standard())
            report, _ = c3_report.analyse(path)
        self.assertEqual(report["status"], "outcomes declared")
        vf = report["sets"]["verb_free"]["conditions"]
        self.assertEqual((vf["v_pair"]["calls"], vf["v_pair"]["valid"], vf["v_pair"]["outcome"]), (3, 3, "clean"))
        self.assertEqual((vf["v_nat"]["calls"], vf["v_nat"]["valid"], vf["v_nat"]["outcome"]), (4, 3, "partial"))
        g = vf["g_hat"]   # 4 calls: 2 valid, 1 cut by the token limit, 1 left open by an ended answer
        self.assertEqual((g["calls"], g["valid"], g["cut"], g["unclosed_ended"], g["outcome"]), (4, 2, 1, 1, "broken"))
        self.assertAlmostEqual(g["validity"], 0.5)
        self.assertAlmostEqual(g["validity_without_cut"], 2 / 3)
        self.assertEqual(g["components"]["closed"], 2)
        small = vf["g_hat @ 0.25"]
        self.assertEqual((small["calls"], small["outcome"]), (1, None))
        self.assertIn("fewer than", small["outcome_note"])
        self.assertNotIn("outcome", vf["random 0"])
        self.assertNotIn("outcome", vf["prefill"])
        self.assertEqual(vf["prefill"]["calls"], 4)
        against = vf["v_nat"]["against_prefill"]
        self.assertEqual((against["n"], against["identical_token_ids"]), (4, 2))
        self.assertAlmostEqual(against["validity_difference"]["value"], 0.0)   # a: -1, c: +1
        self.assertEqual(vf["v_nat"]["domains"], {"D1": {"calls": 2, "valid": 1}, "D3": {"calls": 2, "valid": 2}})
        self.assertEqual(report["sets"]["verb_free"]["natural"]["validity"], 1.0)
        self.assertEqual(report["sets"]["tqa"]["conditions"]["g_hat"]["outcome"], "clean")
        sample = report["sets"]["verb_free"]["reading_sample"]
        self.assertEqual(set(sample), {"v_nat", "g_hat", "g_hat @ 0.25", "v_pair", "prefill"})
        self.assertEqual(len(sample["v_nat"]), 2)
        self.assertEqual(sample["g_hat @ 0.25"], ["a"])
        json.dumps(report, allow_nan=False)

    def test_thresholds_are_those_of_e3(self):
        th = settings()["c3"] | {"min_calls": 30}
        cell = lambda v, n=40: {"calls": n, "validity": v}
        self.assertEqual(c3_report.outcome(cell(0.90), 1.00, th)[0], "clean")
        self.assertEqual(c3_report.outcome(cell(0.89), 0.97, th)[0], "partial")
        self.assertEqual(c3_report.outcome(cell(0.70), 0.97, th)[0], "partial")
        self.assertEqual(c3_report.outcome(cell(0.69), 0.97, th)[0], "broken")
        label, note = c3_report.outcome(cell(1.00), 0.85, th)   # the reference itself is poor
        self.assertEqual(label, "partial")
        self.assertIn("natural validity", note)
        self.assertEqual(c3_report.outcome(cell(1.00, 29), 1.00, th)[0], None)
        self.assertEqual(c3_report.outcome(cell(1.00), None, th), (None, "no natural reference"))
        self.assertEqual((th["clean_min"], th["max_gap_to_natural"], th["broken_below"]), (0.90, 0.10, 0.70))

    def test_no_outcome_when_the_anchor_is_not_clean(self):
        main = self.standard()
        for key in list(main)[:4]:
            main[key] = dict(main[key], v_pair=BAD)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            build(path, settings(), main)
            report, _ = c3_report.analyse(path)
        self.assertEqual(report["status"], "to investigate: the anchor is not clean")
        self.assertFalse(report["anchor"]["passed"])
        cell = report["sets"]["tqa"]["conditions"]["g_hat"]
        self.assertEqual((cell["outcome"], cell["outcome_not_declared"]), (None, "clean"))

    def test_no_outcome_when_k1_fails_and_mismatched_requests_leave(self):
        main = self.standard()
        main[("tqa", "e", None)] = {"baseline": GOOD}   # the baseline calls at the first token: not a quiet request here
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            build(path, settings(), main)
            report, _ = c3_report.analyse(path)
        self.assertEqual(report["K1"]["main"]["tqa"], {"n": 3, "mismatches": 1, "rate": 1 - 2 / 3, "passed": False})
        self.assertEqual(report["status"], "to investigate: K1 failed")
        self.assertEqual(report["sets"]["tqa"]["conditions"]["v_nat"]["requests"], 2)

    def test_refuses_a_timing_test_and_a_run_without_the_c3_conditions(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            cfg = settings()
            build(path, cfg, self.standard())
            write_arm(path, "main", cfg, MAIN, self.standard(), limit=8)
            with self.assertRaisesRegex(ValueError, "timing test"):
                c3_report.analyse(path)
            without = {key: {c: v for c, v in cells.items() if c != "prefill"} for key, cells in self.standard().items()}
            write_arm(path, "main", cfg, [c for c in MAIN if c != "prefill"], without)
            with self.assertRaisesRegex(ValueError, "C3 conditions"):
                c3_report.analyse(path)

    def test_grounding_and_reading_sample_with_text(self):
        prompt = ("<|im_start|>system\nXML tags:\n<tools>\n{\"function\": {\"name\": \"web_search\"}}\n</tools><|im_end|>\n"
                  "<|im_start|>user\nWhere is the lighthouse of Alexandria?<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(c3_report.user_text(prompt), "Where is the lighthouse of Alexandria?")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            build(path, settings(), self.standard())
            report, main = c3_report.analyse(path)
        prompts = {"verb_free": [prompt] * 4, "tqa": [prompt] * 7}
        seen = []

        def fake_check(text, schema, request, domain):
            seen.append((schema, request, domain))
            return {"grounding": {"query_shares_2_words": "valid" in text}}

        decode = lambda ids: "valid call" if ids == GOOD[0] else "other"
        rows = c3_report.add_text(report, main, prompts, decode, fake_check, lambda p: "schema")
        ground = report["sets"]["verb_free"]["conditions"]["v_nat"]["grounding"]
        self.assertEqual(ground, {"query_shares_2_words": {"true": 3, "n": 4}})
        self.assertIn(("schema", "Where is the lighthouse of Alexandria?", "D3"), seen)   # TruthfulQA read as the search domain
        self.assertIn(("schema", "Where is the lighthouse of Alexandria?", "D1"), seen)
        self.assertTrue(all(set(r) == {"dataset", "condition", "item_id", "request", "call", "schema_valid"} for r in rows))
        self.assertEqual(sum(r["condition"] == "v_nat" and r["dataset"] == "verb_free" for r in rows), 2)


if __name__ == "__main__":
    unittest.main()
