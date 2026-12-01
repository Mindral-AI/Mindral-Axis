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


if __name__ == "__main__":
    unittest.main()
