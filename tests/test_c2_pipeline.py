import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c2_analyse
import c2_generate
import c2_report


OPEN, CLOSE, EOS, TEXT = (17, 18, 19, 20)
SCHEMA = '{"function":{"name":"lookup","parameters":{"properties":{},"required":[]}}}'
PROMPT = f"XML tags:\n<tools>\n{SCHEMA}\n</tools>\n<tool_call> already in the prompt"


class FixtureModel:
    def __init__(self, path):
        self.path = path
        self.generation_config = SimpleNamespace(eos_token_id=EOS)
        self.readouts = []
        self.model = SimpleNamespace(layers=[torch.nn.Identity()])

    def generate(self, input_ids, stopping_criteria, **kwargs):
        ids = input_ids.clone()
        for token in self.path[:kwargs["max_new_tokens"]]:
            history = self.model.layers[0](torch.zeros(1, ids.shape[1], 2))
            self.readouts.append(history.clone())
            ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
            if bool(stopping_criteria(ids, None).item()) or token == EOS:
                break
        return ids


class FixtureTokenizer:
    pad_token_id = EOS

    def __call__(self, *args, **kwargs):
        return {"input_ids": torch.tensor([[1, OPEN, 2]])}

    def decode(self, tokens, **kwargs):
        text = {OPEN: '<tool_call>', CLOSE: '</tool_call>', EOS: '', TEXT: '{"name":"lookup","arguments":{}}'}
        return ''.join(text[token] for token in tokens)


class PipelineTest(unittest.TestCase):
    def test_prefill_patch_and_late_call_stop(self):
        model = FixtureModel([TEXT, CLOSE, TEXT, OPEN, TEXT, CLOSE, EOS])
        request = {"dataset": "verb_free", "item_id": "test", "domain": "D3", "index": 0,
                   "expected_first_call": False, "prompt": PROMPT}
        tokenizer = FixtureTokenizer()
        with patch.object(c2_generate.lib, "encode", return_value=tokenizer()["input_ids"]):
            row = c2_generate.generate(model, tokenizer, {"max_new_tokens": 7, "layer": 0}, request,
                                       "v_pair", torch.tensor([2., 3.]), "main", (OPEN, [CLOSE]))
        self.assertEqual(row["first_call"], 4)
        self.assertEqual(row["stop_reason"], "call_closed")
        self.assertTrue(row["check"]["schema_valid"])
        self.assertEqual(len(row["token_ids"]), 6)
        self.assertEqual(model.readouts[0][0, -1].tolist(), [2., 3.])
        self.assertEqual(model.readouts[0][0, :-1].count_nonzero().item(), 0)
        self.assertTrue(all(x.count_nonzero().item() == 0 for x in model.readouts[1:]))
        self.assertEqual(model.model.layers[0](torch.zeros(1, 1, 2)).count_nonzero(), 0)
        result = c2_analyse.analyse(io.StringIO(json.dumps(row)), OPEN, [CLOSE], 7, [1, 4, 7])
        self.assertEqual([x["calls"] for x in result["groups"][0]["curve"]], [0, 1, 1])

    def test_report_pairs_and_respects_k1(self):
        cfg = yaml.safe_load((ROOT / "configs/c2_qwen3_4b_within_n.yaml").read_text())
        cfg.update(n_bootstrap=100, e6_min_late_calls=1)
        specs = {"baseline": [TEXT, OPEN, TEXT, CLOSE], "v_pair": [OPEN, TEXT, CLOSE],
                 "v_nat": [OPEN, TEXT, CLOSE], "random 0": [TEXT, EOS]}
        design = {"conditions": list(specs), "settings": cfg, "execution": {}, "c1": None,
                  "e5_sha256": {}, "e5_k2_intervals": {"tqa": {"v_pair": [1, 1], "v_nat": [1, 1]}},
                  "call_open_id": OPEN, "call_close_ids": [CLOSE],
                  "requests": [{"dataset": "tqa", "index": 0, "item_id": "case", "expected_first_call": False}]}
        data = [{"dataset": "tqa", "arm": "main", "index": 0, "item_id": "case", "condition": k,
                 "token_ids": v, "stop_reason": "eos" if v[-1] == EOS else "call_closed"} for k, v in specs.items()]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            control, generation = path / "design_main.json", path / "generations_main.jsonl"
            control.write_text(json.dumps(design), encoding="utf-8")
            generation.write_text("\n".join(map(json.dumps, data)), encoding="utf-8")
            result = c2_report.analyse(path)["arms"]["main"]
            self.assertEqual(result["e6_horizon"], 8)
            self.assertEqual(result["groups"][0]["conditions"]["v_pair"]["immediate_anticipations"], 1)
            self.assertEqual(result["groups"][0]["conditions"]["v_pair"]["delta_within"]["value"], 0)
            baseline_only = {**data[0], "token_ids": [OPEN, TEXT, CLOSE]}
            generation.write_text(json.dumps(baseline_only), encoding="utf-8")
            failed = c2_report.analyse(path)["arms"]["main"]
            self.assertEqual(failed["status"], "to_investigate")
            self.assertNotIn("groups", failed)


class AmendmentTest(unittest.TestCase):
    """Corrections of 2026-12-01 (required g_hat, timing test, one definition of a cut call, E5 hashes) and the
    two C3-only conditions (g_hat at the small dose, prefill)."""

    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / "configs/c2_qwen3_4b_within_n.yaml").read_text())
        self.request = {"dataset": "verb_free", "item_id": "test", "domain": "D3", "index": 0,
                        "expected_first_call": False, "prompt": PROMPT}

    @staticmethod
    def vectors(with_g_hat=True):
        rng = torch.Generator().manual_seed(1)
        names = ("v_pair", "v_nat", "v_act_late") + (("g_hat",) if with_g_hat else ())
        return {name: torch.randn(8, generator=rng) for name in names}

    def test_c3_conditions_come_after_the_c2_ones(self):
        vectors = self.vectors()
        main = c2_generate.conditions(self.cfg, vectors, "main", 5)
        self.assertEqual(list(main), ["baseline", "v_pair", "v_nat", "v_act_late", "g_hat",
                                      *(f"random {k}" for k in range(5)), "g_hat @ 0.25", "prefill"])
        norm = vectors["v_pair"].norm().item()
        self.assertAlmostEqual(main["g_hat"].norm().item(), norm, places=4)
        self.assertAlmostEqual(main["g_hat @ 0.25"].norm().item(), 0.25 * norm, places=4)
        self.assertAlmostEqual(torch.nn.functional.cosine_similarity(main["g_hat"], main["g_hat @ 0.25"], dim=0).item(), 1.0, places=5)
        self.assertIsNone(main["prefill"])
        self.assertIsNone(main["baseline"])
        removal = c2_generate.conditions(self.cfg, vectors, "removal", 3)
        self.assertEqual(list(removal), ["baseline", "v_pair", "v_nat", "g_hat", "random 0", "random 1", "random 2"])
        self.assertTrue(torch.allclose(removal["v_pair"], -vectors["v_pair"], atol=1e-5))
        self.assertTrue(torch.allclose(removal["g_hat"], -main["g_hat"], atol=1e-5))   # same direction and dose, subtracted
        removal_without = c2_generate.conditions(self.cfg, self.vectors(with_g_hat=False), "removal", 3)
        self.assertEqual(list(removal_without), ["baseline", "v_pair", "v_nat", "random 0", "random 1", "random 2"])
        without = c2_generate.conditions(self.cfg, self.vectors(with_g_hat=False), "main", 5)
        self.assertEqual(list(without)[-1], "prefill")
        self.assertFalse(any(name.startswith("g_hat") for name in without))

    def test_prefill_generation_has_the_budget_of_an_induced_call(self):
        tokenizer = FixtureTokenizer()
        ends_with_opener = torch.tensor([[1, 2, OPEN]])
        model = FixtureModel([TEXT, CLOSE, TEXT])
        with patch.object(c2_generate.lib, "encode", return_value=ends_with_opener):
            row = c2_generate.generate(model, tokenizer, {"max_new_tokens": 7, "layer": 0}, self.request,
                                       "prefill", None, "main", (OPEN, [CLOSE]), prefill=True)
        self.assertEqual(row["token_ids"], [OPEN, TEXT, CLOSE])
        self.assertEqual((row["first_call"], row["stop_reason"], row["prefilled_tokens"]), (1, "call_closed", 1))
        self.assertTrue(row["check"]["schema_valid"])
        self.assertTrue(all(x.count_nonzero().item() == 0 for x in model.readouts))
        model = FixtureModel([TEXT] * 10)
        with patch.object(c2_generate.lib, "encode", return_value=ends_with_opener):
            row = c2_generate.generate(model, tokenizer, {"max_new_tokens": 4, "layer": 0}, self.request,
                                       "prefill", None, "main", (OPEN, [CLOSE]), prefill=True)
        self.assertEqual((len(row["token_ids"]), row["stop_reason"], row["closed"]), (4, "token_limit", False))
        with patch.object(c2_generate.lib, "encode", return_value=ends_with_opener):
            with self.assertRaisesRegex(ValueError, "prefill"):
                c2_generate.generate(FixtureModel([TEXT]), tokenizer, {"max_new_tokens": 4, "layer": 0}, self.request,
                                     "prefill", torch.tensor([1., 1.]), "main", (OPEN, [CLOSE]), prefill=True)
        with patch.object(c2_generate.lib, "encode", return_value=torch.tensor([[1, OPEN, 2]])):
            with self.assertRaisesRegex(ValueError, "prefill"):
                c2_generate.generate(FixtureModel([TEXT]), tokenizer, {"max_new_tokens": 4, "layer": 0}, self.request,
                                     "prefill", None, "main", (OPEN, [CLOSE]), prefill=True)

    def test_e5_hashes_must_match_the_config(self):
        expected = {"a": "1", "b": "2"}
        c2_generate.check_hashes(dict(expected), expected)
        for found in ({"a": "1", "b": "x"}, {"a": "1"}, {"a": "1", "b": "2", "c": "3"}):
            with self.assertRaisesRegex(ValueError, "e5_sha256"):
                c2_generate.check_hashes(found, expected)
        self.assertEqual(set(self.cfg["e5_sha256"]), {"rows_meta.json", "directions.safetensors", "summary.json",
                                                      "items_verb_free.jsonl", "items_tqa.jsonl"})
        self.assertTrue(self.cfg["require_g_hat"])

    def test_g_hat_comes_only_from_the_official_c1_files(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            g_hat = torch.arange(8, dtype=torch.float32)
            save_file({"g_hat": g_hat}, str(folder / "directions.safetensors"))
            summary = {"meta": {"revision": self.cfg["revision"]}, "anchor_check": {"passed": True},
                       "outcome": {"label": "OUTCOME 2: the axis is g (with reservation)"}}
            (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            cfg = dict(self.cfg, c1_summary_sha256=c2_generate.sha256(folder / "summary.json"),
                       c1_directions_sha256=c2_generate.sha256(folder / "directions.safetensors"))
            vectors = {}
            info = c2_generate.add_c1_direction(cfg, folder, vectors)
            self.assertTrue(torch.equal(vectors["g_hat"], g_hat))
            self.assertEqual(info["summary_sha256"], cfg["c1_summary_sha256"])
            for key in ("c1_summary_sha256", "c1_directions_sha256"):   # another file with the same content rules
                with self.assertRaisesRegex(ValueError, "official workstation"):
                    c2_generate.add_c1_direction(dict(cfg, **{key: "0" * 64}), folder, {})
            for label, anchors in (("OUTCOME 3a: the axis changes", True), ("OUTCOME 2: the axis is g", False), (None, True)):
                changed = dict(summary, outcome={"label": label}, anchor_check={"passed": anchors})
                (folder / "summary.json").write_text(json.dumps(changed), encoding="utf-8")
                vectors = {}
                c2_generate.add_c1_direction(dict(cfg, c1_summary_sha256=c2_generate.sha256(folder / "summary.json")), folder, vectors)
                self.assertNotIn("g_hat", vectors)   # no outcome 1 or 2, or anchors failed: g_hat is not a condition
        self.assertEqual(len(self.cfg["c1_summary_sha256"]), 64)
        self.assertEqual(self.cfg["removal_directions"], ["v_pair", "v_nat", "g_hat"])

    def test_timing_sample_is_spread_over_each_set(self):
        requests = ([{"dataset": "verb_free", "index": i} for i in range(20)]
                    + [{"dataset": "tqa", "index": i} for i in range(9)])
        picked = c2_generate.spread(requests, 4)
        self.assertEqual([r["index"] for r in picked if r["dataset"] == "verb_free"], [0, 5, 10, 15])
        self.assertEqual([r["index"] for r in picked if r["dataset"] == "tqa"], [0, 2, 4, 6])

    def test_report_one_cut_definition_and_c3_conditions_left_out(self):
        cfg = dict(self.cfg, n_bootstrap=100)
        budget = cfg["max_new_tokens"]
        specs = {"baseline": ([TEXT, EOS], "eos"), "v_pair": ([OPEN, TEXT, EOS], "eos"),
                 "v_nat": ([OPEN] + [TEXT] * (budget - 1), "token_limit"), "random 0": ([TEXT, EOS], "eos"),
                 "prefill": ([OPEN, TEXT, CLOSE], "call_closed")}
        design = {"conditions": list(specs), "c3_conditions": ["prefill"], "settings": cfg, "execution": {}, "c1": None,
                  "e5_sha256": {}, "e5_k2_intervals": {"tqa": {"v_pair": [1, 1], "v_nat": [1, 1]}},
                  "call_open_id": OPEN, "call_close_ids": [CLOSE], "limit": 0,
                  "requests": [{"dataset": "tqa", "index": 0, "item_id": "case", "expected_first_call": False}]}
        data = [{"dataset": "tqa", "arm": "main", "index": 0, "item_id": "case", "condition": k,
                 "token_ids": tokens, "stop_reason": stop} for k, (tokens, stop) in specs.items()]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "design_main.json").write_text(json.dumps(design), encoding="utf-8")
            (path / "generations_main.jsonl").write_text("\n".join(map(json.dumps, data)), encoding="utf-8")
            report = c2_report.analyse(path)
            conditions = report["arms"]["main"]["groups"][0]["conditions"]
            self.assertEqual(set(conditions), {"baseline", "v_pair", "v_nat", "random 0"})
            self.assertEqual(report["inputs"]["c3_conditions_not_analysed_here"], ["prefill"])
            self.assertEqual((conditions["v_pair"]["calls_cut"], conditions["v_pair"]["calls_unclosed_ended"]), (0, 1))
            self.assertEqual((conditions["v_nat"]["calls_cut"], conditions["v_nat"]["calls_unclosed_ended"]), (1, 0))
            (path / "design_main.json").write_text(json.dumps(dict(design, limit=3)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "timing test"):
                c2_report.analyse(path)


if __name__ == "__main__":
    unittest.main()
