import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.e3_call_checks import CALL_CLOSE, CALL_OPEN, analyse


SCHEMA = {
    "name": "search",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "score": {"type": "number"},
            "exact": {"type": "boolean"},
        },
        "required": ["query"],
    },
}
REQUEST = "Find seasonal fruit"
CHECKER = Path(__file__).resolve().parents[1] / "scripts" / "e3_call_checks.py"


def tagged(arguments, name="search"):
    return CALL_OPEN + json.dumps({"name": name, "arguments": arguments}) + CALL_CLOSE


def score(text):
    return analyse(text, SCHEMA, REQUEST, "D3")


class CallValidationTests(unittest.TestCase):
    def test_valid_late_call(self):
        result = score("Let me check. " + tagged({"query": "seasonal fruit", "limit": 2}))
        self.assertTrue(result["schema_valid"])
        self.assertEqual(result["n_calls"], 1)
        self.assertEqual(result["grounding"], {"query_shares_2_words": True})

    def test_wrong_name_missing_extra_and_mistyped_arguments(self):
        for text, flag in [
            (tagged({"query": "fruit"}, name="other"), "name_ok"),
            (tagged({}), "required_ok"),
            (tagged({"query": "fruit", "other": 1}), "no_extra_args"),
            (tagged({"query": 17}), "types_ok"),
            (tagged(["fruit"]), "args_is_object"),
        ]:
            with self.subTest(flag=flag):
                result = score(text)
                self.assertFalse(result[flag])
                self.assertFalse(result["schema_valid"])

    def test_boolean_is_distinct_from_both_numeric_types(self):
        for field in ("limit", "score"):
            for value in (True, False):
                with self.subTest(field=field, value=value):
                    result = score(tagged({"query": "fruit", field: value}))
                    self.assertTrue(result["json_ok"])
                    self.assertFalse(result["types_ok"])
                    self.assertFalse(result["schema_valid"])
        self.assertTrue(score(tagged({"query": "fruit", "exact": True}))["schema_valid"])
        self.assertFalse(score(tagged({"query": "fruit", "exact": 1}))["schema_valid"])

    def test_numeric_types(self):
        self.assertTrue(score(tagged({"query": "fruit", "limit": 2.0, "score": 0.5}))["schema_valid"])
        self.assertFalse(score(tagged({"query": "fruit", "limit": 2.5}))["schema_valid"])

    def test_invalid_json(self):
        for body in ("not JSON", "[]", '{"name":"search","arguments":'):
            with self.subTest(body=body):
                result = score(CALL_OPEN + body + CALL_CLOSE)
                self.assertTrue(result["closed"])
                self.assertFalse(result["json_ok"])
                self.assertFalse(result["schema_valid"])

    def test_non_json_numbers(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                result = score(tagged({"query": "fruit", "score": value}))
                self.assertFalse(result["json_ok"])
                self.assertFalse(result["schema_valid"])
        self.assertTrue(score(tagged({"query": "NaN"}))["schema_valid"])

    def test_truncated_call_even_with_unmatched_closing_tag_in_prefix(self):
        truncated = tagged({"query": "fruit"}).removesuffix(CALL_CLOSE)
        for prefix in ("", CALL_CLOSE + " then "):
            with self.subTest(prefix=prefix):
                result = score(prefix + truncated)
                self.assertTrue(result["json_ok"])
                self.assertFalse(result["closed"])
                self.assertFalse(result["schema_valid"])

    def test_plain_text_and_multiple_calls(self):
        result = score("plain text " + CALL_CLOSE)
        self.assertEqual(result["n_calls"], 0)
        self.assertFalse(result["closed"])
        self.assertFalse(result["schema_valid"])
        result = score(tagged({"query": 1}) + tagged({"query": "fruit"}))
        self.assertEqual(result["n_calls"], 2)
        self.assertFalse(result["schema_valid"])


class ReplayTests(unittest.TestCase):
    def test_cli_compares_both_formats_and_reports_differences(self):
        schema_json = json.dumps({"type": "function", "function": SCHEMA})
        request = {"item_id": "d3-1", "text": REQUEST, "prompt": f"XML tags:\n<tools>\n{schema_json}\n</tools>"}
        call = tagged({"query": "seasonal fruit"})
        row = {"item_id": "d3-1", "domain": "D3", "condition": "baseline", "text": call, "check": score(call)}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            requests, main, late = (root / name for name in ("requests.jsonl", "generations.jsonl", "baseline_uncapped.jsonl"))
            requests.write_text(json.dumps(request) + "\n", encoding="utf-8")
            main.write_text(json.dumps(dict(row, calls=True)) + "\n", encoding="utf-8")
            quiet = {"item_id": "d3-1", "condition": "baseline", "calls_later": False}
            late.write_text(json.dumps(dict(row, calls_later=True, text="Later. " + call)) + "\n" + json.dumps(quiet), encoding="utf-8")
            command = [sys.executable, str(CHECKER), "--requests", str(requests), str(main), str(late)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("rows=2 checked_calls=1 valid_calls=1 differences=0", result.stdout)

            row["check"]["schema_valid"] = False
            main.write_text(json.dumps(dict(row, calls=True)), encoding="utf-8")
            late.write_text(json.dumps(dict(quiet, calls_later=True)), encoding="utf-8")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("d3-1 baseline: schema_valid", result.stdout)
            self.assertIn("call flag and saved check disagree", result.stdout)


if __name__ == "__main__":
    unittest.main()
