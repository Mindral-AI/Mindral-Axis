"""Analyse C2's paired generation records without loading the model."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from c2_analyse import call_curve, read_generation
from e1_vector import boot_mean


def load_arm(root, arm):
    design = json.loads((root / f"design_{arm}.json").read_text(encoding="utf-8"))
    cfg = design["settings"]
    expected = {(r["dataset"], r["item_id"]): r for r in design["requests"]}
    if len(expected) != len(design["requests"]):
        raise ValueError(f"{arm} design contains duplicate requests")
    collected = defaultdict(dict)
    with (root / f"generations_{arm}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["dataset"], row["item_id"]
            condition = row["condition"]
            if (row["arm"] != arm or key not in expected or condition not in design["conditions"]
                    or condition in collected[key] or row["index"] != expected[key]["index"]):
                raise ValueError(f"unrecognised or repeated generation: {arm}/{key}/{condition}")
            generated = read_generation(row, design["call_open_id"], design["call_close_ids"], cfg["max_new_tokens"])
            collected[key][condition] = (generated, row.get("check", {}).get("schema_valid", False))
    if collected.keys() != expected.keys():
        raise ValueError(f"{arm} is missing one or more requests")
    groups = defaultdict(list)
    counters = defaultdict(lambda: {"n": 0, "mismatches": 0})
    for key, request in expected.items():
        records = collected[key]
        baseline = records["baseline"][0]
        matched = (baseline.first_call == 1) == request["expected_first_call"]
        conditions = set(design["conditions"]) if matched else {"baseline"}
        if records.keys() != conditions:
            raise ValueError(f"incomplete conditions for {arm}/{key}")
        counters[key[0]]["n"] += 1
        if matched:
            groups[(key[0], None)].append(records)
            if request.get("domain"):
                groups[(key[0], request["domain"])].append(records)
        else:
            counters[key[0]]["mismatches"] += 1
    for d, s in counters.items():
        s["rate"] = s["mismatches"] / s["n"]
        s["passed"] = s["rate"] <= cfg["max_baseline_mismatch"]
    return design, groups, dict(counters)


def calls(traces, horizon):
    return torch.tensor([trace.first_call is not None and trace.first_call <= horizon for trace in traces],
                        dtype=torch.float32)


def calculate_effects(rows, design, arm, rng):
    cfg = design["settings"]
    # The C3-only conditions (g_hat at the small dose, prefill) are generated in the same run and read by C3's own
    # analysis: they are not part of the C2 pre-registration and are left out here.
    conditions = [name for name in design["conditions"] if name not in design.get("c3_conditions", [])]
    traces = {name: [r[name][0] for r in rows] for name in conditions}
    within = {name: calls(seq, cfg["max_new_tokens"]) for name, seq in traces.items()}
    first = {name: calls(seq, 1) for name, seq in traces.items()}
    sign = 1 if arm == "main" else -1
    effects = {k: sign * (v - within["baseline"]) for k, v in within.items()}
    controls = [k for k in conditions if k.startswith("random ")]
    best_random = max(controls, key=lambda k: effects[k].mean().item())
    baseline = within["baseline"].bool()
    result = {"n": len(rows), "strongest_random": best_random, "conditions": {}}
    for name in conditions:
        positive = within[name].bool()
        immediate = first[name].bool()
        temporal = ({"new_within_budget": int((positive & ~baseline).sum()),
                     "lost_within_budget": int((~positive & baseline).sum()),
                     "immediate_new": int((immediate & ~baseline).sum()),
                     "immediate_anticipations": int((immediate & baseline).sum())}
                    if arm == "main" else
                    {"delayed": int((positive & ~immediate).sum()), "suppressed_within_budget": int((~positive).sum())})
        result["conditions"][name] = {
            "curve": call_curve(traces[name], cfg["horizons"]),
            "delta_within": boot_mean(effects[name], cfg["n_bootstrap"], rng),
            "delta_vs_strongest_random": boot_mean(effects[name] - effects[best_random], cfg["n_bootstrap"], rng),
            "calls_closed": sum(x.closed for x in traces[name]),
            # One definition of a cut call (as c2_analyse.py, the C2 draft and U2): opened, not closed, and stopped
            # by the token limit. A call left open by an answer that ended by itself is malformed, not cut.
            "calls_cut": sum(x.first_call is not None and not x.closed and x.hit_limit for x in traces[name]),
            "calls_unclosed_ended": sum(x.first_call is not None and not x.closed and not x.hit_limit for x in traces[name]),
            "calls_valid": sum(r[name][1] for r in rows),
            **temporal,
        }
    return result


def choose_e6_horizon(baseline, cfg):
    curves = []
    for records in baseline.values():
        late = [r for r in records if r.first_call is not None and r.first_call > 1]
        if len(late) >= cfg["e6_min_late_calls"]:
            curves.append(late)
    if not curves:
        return cfg["e6_fallback"]
    return next(h for h in cfg["horizons"]
                if all(sum(r.first_call <= h for r in late) >= cfg["e6_fraction"] * len(late) for late in curves))


def analyse(root):
    arms = ["main"]
    if (root / "generations_removal.jsonl").is_file():
        arms.append("removal")
    report = {"arms": {}}
    for arm in arms:
        design, groups, k1 = load_arm(root, arm)
        cfg = design["settings"]
        if arm == "main":
            report["inputs"] = {"e5_sha256": design["e5_sha256"], "settings": cfg,
                                "c1": design["c1"], "execution": design["execution"],
                                "c3_conditions_not_analysed_here": design.get("c3_conditions", [])}
            if design.get("limit"):
                raise ValueError("this folder holds a timing test (--limit), not a run: nothing to analyse")
        elif design["e5_sha256"] != report["inputs"]["e5_sha256"] or cfg != report["inputs"]["settings"]:
            raise ValueError("the two C2 arms used different data or settings")
        arm_report = report["arms"][arm] = {"K1": k1}
        if not all(check["passed"] for check in k1.values()):
            arm_report["status"] = "to_investigate"
            continue
        if arm == "main":
            k2 = {}
            for d, intervals in design["e5_k2_intervals"].items():
                k2[d] = {}
                for condition, (low, high) in intervals.items():
                    rate = sum(r[condition][0].first_call == 1 for r in groups[(d, None)]) / len(groups[(d, None)])
                    k2[d][condition] = {"rate": rate, "e5_ci95": [low, high], "passed": low <= rate <= high}
            arm_report["K2"] = k2
            if not all(value["passed"] for d in k2.values() for value in d.values()):
                arm_report["status"] = "to_investigate"
                continue
            baselines = {d: [r["baseline"][0] for r in rows] for (d, domain), rows in groups.items() if domain is None}
            arm_report["e6_horizon"] = choose_e6_horizon(baselines, cfg)
            lo, hi = cfg["late_thresholds"]
            arm_report["baseline_late"] = {}
            for d, traces in baselines.items():
                rate = sum(r.first_call is not None for r in traces) / len(traces)
                action = ("first_token_primary" if rate <= lo else "both_metrics" if rate <= hi else
                          "within_n_primary" if d == "verb_free" else "exclude_truthfulqa")
                arm_report["baseline_late"][d] = {"rate": rate, "e6_reading": action}
        rng = torch.Generator().manual_seed(cfg["seed"])
        arm_report["groups"] = []
        for (dataset, domain), items in groups.items():
            effects = calculate_effects(items, design, arm, rng)
            if domain is None:
                for name, values in effects["conditions"].items():
                    if name.startswith("random ") or name == "baseline":
                        continue
                    success = (values["delta_within"]["ci95"][0] > 0
                               and values["delta_vs_strongest_random"]["ci95"][0] > 0)
                    values["passes_within_budget"] = success
                    if arm == "main" and name == "v_act_late":
                        randoms = [x for k, x in effects["conditions"].items() if k.startswith("random ")]
                        no_first = values["curve"][0]["calls"] <= max(x["curve"][0]["calls"] for x in randoms)
                        if success and no_first:
                            values["reading"] = "late_effect" if len(randoms) == 20 else "repeat_with_20_random_controls"
                        else:
                            values["reading"] = "first_step_late_effect_not_established"
            arm_report["groups"].append({"dataset": dataset, "domain": domain, **effects})
        arm_report["status"] = "analysed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = analyse(args.run_directory)
    destination = args.out or args.run_directory / "summary.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(destination)


if __name__ == "__main__":
    main()
