"""C3: what does Qwen3-4B write after g_hat and v_nat induce a call? Analysis without the model.

Reads the single generation run shared with C2 (scripts/c2_generate.py): design_main.json, generations_main.jsonl and
the baseline rows of the removal arm (requests on which the model calls by itself: the "natural" reference).
Pre-registration: research-log.md, entry "C3: pre-registrazione definitiva" of 2026-12-01. The thresholds are read
from the design file written by the run (settings.c3), not from the current config.

For every set (verb_free, tqa) and every condition, among the requests whose baseline decision matches E5 (K1):
  calls                generations whose first token is <tool_call> (the prefill rows start with it by construction)
  validity             schema-valid calls / calls, with the E3 definition (the check saved by the generator); a cut
                       call (opened, not closed, stopped by the token limit) counts as not valid, as in E3
  validity_without_cut the same without the cut calls in the denominator (reported next to it)
Outcome of a cell (direction and dose in settings.c3.read, per set):
  clean    validity >= clean_min and within max_gap_to_natural of the natural validity of the same set
  broken   validity < broken_below
  partial  everything else                                   (E3's thresholds of 2026-11-24, unchanged)
  none     fewer than min_calls induced calls, or no natural reference
No outcome is declared when K1 fails in an arm or when the anchor (v_pair at alpha 1 on verb_free) is not "clean".

    .\\.venv\\Scripts\\python.exe scripts\\c3_report.py results\\c2_within_n_qwen3_4b
    ... --with-text   also decodes the calls (tokenizer only, from the local cache): E3's grounding heuristics and the
                      text of the calls sampled for reading by hand (c3_reading_sample.jsonl)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from c2_analyse import read_generation
from e1_vector import boot_mean

DATASETS = ("verb_free", "tqa")
PREFILL = "prefill"
COMPONENTS = ("closed", "json_ok", "name_ok", "required_ok", "no_extra_args", "types_ok")


def load_arm(root, arm):
    """Rows of one arm, by request: {(dataset, item_id): {condition: row}}, with the trace read again from the ids."""
    design = json.loads((root / f"design_{arm}.json").read_text(encoding="utf-8"))
    if design.get("limit"):
        raise ValueError("this folder holds a timing test (--limit), not a run: nothing to analyse")
    cfg = design["settings"]
    expected = {(r["dataset"], r["item_id"]): r for r in design["requests"]}
    by_request = defaultdict(dict)
    with (root / f"generations_{arm}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key, condition = (row["dataset"], row["item_id"]), row["condition"]
            if row["arm"] != arm or key not in expected or condition not in design["conditions"] or condition in by_request[key]:
                raise ValueError(f"unrecognised or repeated generation: {arm}/{key}/{condition}")
            row["trace"] = read_generation(row, design["call_open_id"], design["call_close_ids"], cfg["max_new_tokens"])
            by_request[key][condition] = row
    if by_request.keys() != expected.keys():
        raise ValueError(f"{arm} is missing one or more requests")
    matched, k1 = defaultdict(dict), {}
    for dataset in DATASETS:
        keys = [key for key in expected if key[0] == dataset]
        good = [key for key in keys
                if (by_request[key]["baseline"]["trace"].first_call == 1) == expected[key]["expected_first_call"]]
        for key in good:
            if by_request[key].keys() != set(design["conditions"]):
                raise ValueError(f"incomplete conditions for {arm}/{key}")
            matched[dataset][key[1]] = dict(by_request[key], request=expected[key])
        rate = 1 - len(good) / len(keys) if keys else None
        k1[dataset] = {"n": len(keys), "mismatches": len(keys) - len(good), "rate": rate,
                       "passed": rate is not None and rate <= cfg["max_baseline_mismatch"]}
    return design, dict(matched), k1


def is_call(row):
    return row["trace"].first_call == 1


def is_valid(row):
    return bool(row.get("check", {}).get("schema_valid", False))


def cell(rows, n_boot, rng):
    """Counts and rates for the rows of one condition in one set."""
    calls = [r for r in rows if is_call(r)]
    valid = [is_valid(r) for r in calls]
    cut = sum(1 for r in calls if not r["trace"].closed and r["trace"].hit_limit)
    out = {"requests": len(rows), "calls": len(calls), "call_rate": len(calls) / len(rows) if rows else None,
           "valid": sum(valid), "cut": cut,
           "unclosed_ended": sum(1 for r in calls if not r["trace"].closed and not r["trace"].hit_limit),
           "validity": None, "validity_ci95": None,
           "validity_without_cut": sum(valid) / (len(calls) - cut) if len(calls) > cut else None,
           "components": {k: sum(bool(r.get("check", {}).get(k)) for r in calls) for k in COMPONENTS},
           "degenerate_among_calls": {k: sum(bool(r.get(k)) for r in calls) for k in ("repeated_4gram", "empty")},
           "degenerate_among_all": {k: sum(bool(r.get(k)) for r in rows) for k in ("repeated_4gram", "empty")}}
    if calls:
        boot = boot_mean(torch.tensor(valid, dtype=torch.float32), n_boot, rng)
        out["validity"], out["validity_ci95"] = boot["value"], boot["ci95"]
    return out


def outcome(stats, natural, th):
    """The pre-registered reading of one cell: E3's thresholds, unchanged (scripts/e3_generate.py, 2026-11-24).

    Since validity cannot exceed 1, the gap to the natural validity can only turn a cell at or above clean_min into
    "partial" when the natural calls are more than max_gap_to_natural WORSE than the induced ones: a statement about
    the reference of that set, which the report shows next to the outcome.
    """
    if stats["calls"] < th["min_calls"]:
        return None, f"fewer than {th['min_calls']} induced calls"
    if natural is None:
        return None, "no natural reference"
    v = stats["validity"]
    if v >= th["clean_min"] and abs(v - natural) <= th["max_gap_to_natural"]:
        return "clean", None
    if v < th["broken_below"]:
        return "broken", None
    return "partial", (f"natural validity {natural:.3f} is more than {th['max_gap_to_natural']} below the induced one"
                       if v >= th["clean_min"] else None)


def against_prefill(requests, condition, n_boot, rng):
    """Same requests, same first token: the call induced by the vector against the call after a prefilled opener."""
    pairs = [(r[condition], r[PREFILL]) for r in requests.values() if PREFILL in r and is_call(r[condition])]
    if not pairs:
        return None
    diff = torch.tensor([float(is_valid(a)) - float(is_valid(b)) for a, b in pairs])
    return {"n": len(pairs), "identical_token_ids": sum(a["token_ids"] == b["token_ids"] for a, b in pairs),
            "validity_difference": boot_mean(diff, n_boot, rng)}


def reading_sample(requests, condition, k, rng):
    """Up to k induced calls of one cell, for reading by hand: a fixed draw, by item id."""
    ids = sorted(item for item, r in requests.items() if is_call(r[condition]))
    order = torch.randperm(len(ids), generator=rng).tolist()[:k]
    return [ids[i] for i in sorted(order)]


def analyse(root):
    main_design, main, k1_main = load_arm(root, "main")
    removal_design, removal, k1_removal = load_arm(root, "removal")
    cfg = main_design["settings"]
    if removal_design["settings"] != cfg or removal_design["e5_sha256"] != main_design["e5_sha256"]:
        raise ValueError("the two arms used different data or settings")
    th = cfg["c3"]
    conditions = [c for c in main_design["conditions"] if c != "baseline"]
    missing = [c for c in (*th["read"], th["anchor"], PREFILL) if c not in conditions]
    if missing:
        raise ValueError(f"the run does not hold the C3 conditions {missing}")
    rng = torch.Generator().manual_seed(cfg["seed"])
    draw = torch.Generator().manual_seed(cfg["seed"] + th["seed_offset"])
    report = {"inputs": {"e5_sha256": main_design["e5_sha256"], "c1": main_design["c1"], "thresholds": th,
                         "execution": {"main": main_design["execution"], "removal": removal_design["execution"]}},
              "K1": {"main": k1_main, "removal": k1_removal}, "sets": {}}
    for dataset in DATASETS:
        requests, callers = main.get(dataset, {}), removal.get(dataset, {})
        natural = cell([r["baseline"] for r in callers.values()], cfg["n_bootstrap"], rng)
        block = {"natural": natural, "conditions": {}, "reading_sample": {}}
        for condition in conditions:
            stats = cell([r[condition] for r in requests.values()], cfg["n_bootstrap"], rng)
            if condition in th["read"] or condition == th["anchor"]:
                stats["outcome"], stats["outcome_note"] = outcome(stats, natural["validity"], th)
                stats["against_prefill"] = against_prefill(requests, condition, cfg["n_bootstrap"], rng)
                if dataset == "verb_free":
                    domains = sorted({r["request"].get("domain") for r in requests.values()} - {None})
                    stats["domains"] = {d: {"calls": sum(is_call(r[condition]) for r in requests.values() if r["request"].get("domain") == d),
                                            "valid": sum(is_call(r[condition]) and is_valid(r[condition]) for r in requests.values() if r["request"].get("domain") == d)}
                                        for d in domains}
            if condition in th["read"] or condition in (th["anchor"], PREFILL):
                block["reading_sample"][condition] = reading_sample(requests, condition, th["reading_sample"], draw)
            block["conditions"][condition] = stats
        report["sets"][dataset] = block
    k1_ok = all(v["passed"] for arm in report["K1"].values() for v in arm.values())
    anchor = report["sets"]["verb_free"]["conditions"][th["anchor"]]["outcome"]
    report["anchor"] = {"condition": th["anchor"], "set": "verb_free", "outcome": anchor, "passed": anchor == "clean"}
    report["status"] = ("outcomes declared" if k1_ok and anchor == "clean" else
                        "to investigate: K1 failed" if not k1_ok else "to investigate: the anchor is not clean")
    if report["status"] != "outcomes declared":   # the measures stay; no outcome is declared
        for block in report["sets"].values():
            for stats in block["conditions"].values():
                if "outcome" in stats:
                    stats["outcome_not_declared"], stats["outcome"] = stats["outcome"], None
    return report, main


def user_text(prompt):
    """The request as the model saw it: the last user turn of the rendered Qwen prompt."""
    return prompt.rsplit("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]


def add_text(report, main, prompts, decode, grounding_check, schema_of):
    """E3's grounding heuristics (rough by design) and the decoded calls of the reading sample. decode: ids -> text."""
    sample_rows = []
    th = report["inputs"]["thresholds"]
    for dataset, block in report["sets"].items():
        for condition in (*th["read"], th["anchor"], PREFILL):
            hits = defaultdict(lambda: [0, 0])
            for item, r in main.get(dataset, {}).items():
                row = r[condition]
                if not is_call(row):
                    continue
                prompt = prompts[dataset][r["request"]["index"]]
                text = decode(row["token_ids"])
                # TruthfulQA has one tool, web_search: E3's heuristic for the search domain (D3) applies to it.
                found = grounding_check(text, schema_of(prompt), user_text(prompt), r["request"].get("domain") or "D3")["grounding"]
                for name, ok in found.items():
                    hits[name][0] += bool(ok)
                    hits[name][1] += 1
                if item in block["reading_sample"].get(condition, []):
                    sample_rows.append({"dataset": dataset, "condition": condition, "item_id": item,
                                        "request": user_text(prompt), "call": text, "schema_valid": is_valid(row)})
            block["conditions"][condition]["grounding"] = {k: {"true": a, "n": n} for k, (a, n) in sorted(hits.items())}
    return sample_rows


def print_report(report):
    print(f"C3 status: {report['status']} | anchor {report['anchor']['condition']} on verb_free: {report['anchor']['outcome']}")
    for arm, sets in report["K1"].items():
        print(f"K1 {arm}: " + " | ".join(f"{d} {v['mismatches']}/{v['n']} {'ok' if v['passed'] else 'FAIL'}" for d, v in sets.items()))
    for dataset, block in report["sets"].items():
        nat = block["natural"]
        print(f"\n{dataset}: natural calls {nat['valid']}/{nat['calls']} valid" + (f" ({nat['validity']:.3f})" if nat["calls"] else ""))
        for condition, s in block["conditions"].items():
            rate = "   -  " if s["validity"] is None else f"{s['validity']:.3f}"
            ci = "" if s["validity_ci95"] is None else f" [{s['validity_ci95'][0]:.3f}, {s['validity_ci95'][1]:.3f}]"
            label = s.get("outcome") or s.get("outcome_note") or ("not declared" if "outcome_not_declared" in s else "")
            print(f"  {condition:14} calls {s['calls']:3d}/{s['requests']:3d} | valid {s['valid']:3d} ({rate}{ci}) | cut {s['cut']} "
                  f"| unclosed {s['unclosed_ended']} | {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--with-text", action="store_true", help="decode the calls with the tokenizer (no model): grounding and reading sample")
    parser.add_argument("--reference-root", type=Path, help="where the E5 results are (default: the project root)")
    args = parser.parse_args()
    report, main_rows = analyse(args.run_directory)
    destination = args.out or args.run_directory / "c3_summary.json"
    sample_path = destination.with_name("c3_reading_sample.jsonl")
    if destination.exists() or (args.with_text and sample_path.exists()):
        parser.error(f"{destination} or {sample_path.name} already exists: nothing was written")
    sample_rows = None
    if args.with_text:
        import tc_lib as lib
        from e3_generate import analyse as grounding_check, tool_schema
        from transformers import AutoTokenizer
        cfg = json.loads((args.run_directory / "design_main.json").read_text(encoding="utf-8"))["settings"]
        tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"], local_files_only=True)
        e5_dir = (args.reference_root or lib.ROOT) / lib.load_config(lib.ROOT / cfg["e5_config"])["output_dir"]
        prompts = {d: [json.loads(line)["prompt"] for line in (e5_dir / f"items_{d}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
                   for d in DATASETS}
        decode = lambda ids: tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        sample_rows = add_text(report, main_rows, prompts, decode, grounding_check, tool_schema)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if sample_rows is not None:
        with sample_path.open("x", encoding="utf-8") as stream:
            for row in sample_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print_report(report)
    print(f"\nsaved {destination}")


if __name__ == "__main__":
    main()
