import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.c2_analyse import analyse


OPEN = 17
CLOSE = [18, 19]
EOS = 99
BUDGET = 5
ANALYSER = Path(__file__).resolve().parents[1] / "scripts" / "c2_analyse.py"


def row(item_id, tokens, stop_reason, **labels):
    return {
        "dataset": "verb-free",
        "arm": "main",
        "condition": "baseline",
        "item_id": item_id,
        "domain": "D3",
        "token_ids": tokens,
        "stop_reason": stop_reason,
        **labels,
    }


def calculate(*rows):
    stream = io.StringIO("\n".join(map(json.dumps, rows)))
    return analyse(stream, OPEN, CLOSE, BUDGET, [1, 2, 4, 5])["groups"]


class C2AnalysisTests(unittest.TestCase):
    def test_curve_counts_first_token_late_and_cut_calls(self):
        aggregate, domain = calculate(
            row("first", [OPEN, 2, *CLOSE], "call_closed"),
            row("late", [1, OPEN, 2, *CLOSE], "token_limit"),
            row("cut", [1, 2, 3, 4, OPEN], "token_limit"),
            row("cap", [1, 2, 3, 4, 5], "token_limit"),
            row("short", [1, EOS], "eos"),
            row("eos-at-cap", [1, 2, 3, 4, EOS], "eos"),
        )
        self.assertEqual(aggregate["generations"], 6)
        self.assertEqual(aggregate["first_token_calls"], 1)
        self.assertEqual(aggregate["late_calls"], 2)
        self.assertEqual(aggregate["closed_calls"], 2)
        self.assertEqual(aggregate["cut_calls"], 1)
        self.assertEqual([point["calls"] for point in aggregate["curve"]], [1, 2, 2, 3])
        self.assertEqual([point["undetermined"] for point in aggregate["curve"]], [0, 0, 0, 1])
        self.assertEqual(aggregate["curve"][-1]["call_rate_lower"], 3 / 6)
        self.assertEqual(aggregate["curve"][-1]["call_rate_upper"], 4 / 6)
        self.assertEqual(domain["domain"], "D3")
        self.assertEqual(domain["curve"], aggregate["curve"])

    def test_groups_keep_conditions_arms_and_domains_separate(self):
        groups = calculate(
            row("same", [OPEN, *CLOSE], "call_closed"),
            row("same", [1, EOS], "eos", condition="vector"),
            row("same", [1, EOS], "eos", arm="every-step"),
            row("other", [1, EOS], "eos", domain="D5"),
            row("same", [1, EOS], "eos", dataset="TruthfulQA", domain=None),
        )
        by_key = {(g["dataset"], g["arm"], g["condition"], g["domain"]): g for g in groups}
        self.assertEqual(len(by_key), 8)
        main = by_key["verb-free", "main", "baseline", None]
        self.assertEqual(main["generations"], 2)
        self.assertEqual(main["curve"][0]["call_rate_lower"], 0.5)
        self.assertEqual(by_key["verb-free", "main", "baseline", "D5"]["first_token_calls"], 0)

    def test_close_before_opener_or_partial_close_at_limit(self):
        groups = calculate(
            row("stray-close", [*CLOSE, OPEN, 1, 2], "token_limit"),
            row("partial-close", [1, OPEN, 1, 2, CLOSE[0]], "token_limit"),
            row("ends-early", [OPEN, EOS], "eos"),
        )
        self.assertEqual(groups[0]["closed_calls"], 0)
        self.assertEqual(groups[0]["cut_calls"], 2)
        self.assertEqual(groups[0]["curve"][-1]["calls"], 3)
        self.assertEqual(groups[0]["curve"][-1]["undetermined"], 0)

    def test_rejects_bad_input_with_line_number(self):
        for bad, message in [
            (row("bad", [True], "eos"), "token IDs"),
            (row("bad", [1], "token_limit"), "full generation budget"),
            (row("bad", [*CLOSE, OPEN], "call_closed"), "closing tag after"),
            (row("bad", [1], "unknown"), "unknown stop_reason"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, f"line 2: .*{message}"):
                    calculate(row("valid", [EOS], "eos"), bad)
        duplicate = row("duplicate", [EOS], "eos")
        with self.assertRaisesRegex(ValueError, "line 2: duplicate generation"):
            calculate(duplicate, duplicate)
        with self.assertRaisesRegex(ValueError, "no generations"):
            calculate()

    def test_cli_default_horizons_and_json_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "generations.jsonl"
            path.write_text(json.dumps(row("one", [1, OPEN, *CLOSE], "call_closed")), encoding="utf-8")
            result = subprocess.run([
                sys.executable, str(ANALYSER), str(path), "--call-open-id", str(OPEN),
                "--call-close-ids", *(str(token) for token in CLOSE), "--max-new-tokens", str(BUDGET),
            ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        curve = json.loads(result.stdout)["groups"][0]["curve"]
        self.assertEqual([point["n_tokens"] for point in curve], [1, BUDGET])
        self.assertEqual([point["calls"] for point in curve], [0, 1])


if __name__ == "__main__":
    unittest.main()
