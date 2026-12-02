import json
from pathlib import Path

from granite_probe import GraniteProbe, make_pairs
from granite_transfer import transfer_pairs


def main():
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    analysis = json.loads((root / "results/results.json").read_text())
    probe = GraniteProbe(checkpoint["path"])
    index = analysis["selected_global"]
    fit_rows = make_pairs("fit")
    fit_hidden = {side: probe.forward(probe.render(fit_rows, side), capture=True)["hidden"][:, index]
                  for side in ("call", "answer")}
    direction = (fit_hidden["call"] - fit_hidden["answer"]).mean(dim=0)
    cohorts = {"primary": make_pairs("test")[::6], "transfer": transfer_pairs()[::4]}
    outputs = {}
    for cohort, rows in cohorts.items():
        outputs[cohort] = {
            "baseline_answer": probe.completions(rows, "answer"),
            "add_axis_to_answer": probe.completions(rows, "answer", index, direction),
            "baseline_call": probe.completions(rows, "call"),
            "subtract_axis_from_call": probe.completions(rows, "call", index, -direction),
        }
    summary = {
        group: {case: {key: sum(row[key] for row in rows) for key in ("first_token", "closed", "valid")} | {"n": len(rows)}
                for case, rows in tests.items()}
        for group, tests in outputs.items()
    }
    result = {"block_zero_based": index, "summary": summary, "generations": outputs}
    (root / "results/last_block_generation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()

