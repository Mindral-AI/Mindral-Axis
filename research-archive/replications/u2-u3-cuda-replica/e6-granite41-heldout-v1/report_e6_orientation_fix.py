from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from run_e6 import ROOT, U3, read, sha, sources, u3, write_json
from safetensors.torch import load_file


def coefficient(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 2 or not (np.ptp(x) and np.ptp(y)):
        return None
    return float(np.corrcoef(x, y)[0, 1])


def interval(values, confidence):
    q = (1 - confidence) / 2
    return np.quantile(values, [q, 1-q], axis=0).tolist()


def dose_stats(records, keys, dose, cfg, randomizer):
    count = len(records)
    selected = [{r["axis"]: r for r in request["observations"] if r["dose"] == dose} for request in records]
    metrics = np.array([[r[k]["delta_oriented"] for k in keys] for r in selected], dtype=np.float64)
    means = metrics.mean(axis=0)
    flips = np.array([[r[k]["flip"] for k in keys] for r in selected], dtype=bool).sum(axis=0)
    names = {name: i for i, name in enumerate(keys)}
    idx_gh = names["g_hat"]
    idx_native = [names[k] for k in ("v_pair", "v_nat")]
    idx_random = [names[k] for k in keys if k.startswith("random_")]

    total = cfg["bootstrap"]["n"]
    draws = np.empty((total, len(keys)), dtype=np.float64)
    for i in range(0, total, 200):
        take = min(200, total - i)
        ids = randomizer.integers(0, count, size=(take, count))
        draws[i:i+take] = metrics[ids].mean(axis=1)
    confidence = cfg["bootstrap"]["interval"]
    low, high = map(np.array, interval(draws, confidence))
    by_condition = {}
    for j, k in enumerate(keys):
        values = [r[k] for r in selected]
        # Run rows store predictions for raw after-minus-baseline. Align them with the
        # oriented response used by this report. The induction arm has sign +1.
        orientation = -1 if records[0]["original_call"] else 1
        pred = {label: float(orientation * np.mean([o["predicted"][label] for o in values]))
                for label in ("global", "set", "prompt")}
        by_condition[k] = {"margin_gain": float(means[j]), "ci95": [float(low[j]), float(high[j])],
                           "flips": int(flips[j]), "flip_rate": float(flips[j] / count), "prediction": pred}

    comparisons = {}
    for label, indices in (("strongest_random", idx_random), ("strongest_native", idx_native)):
        ref = indices[np.argmax(means[indices])]
        differences = draws[:, idx_gh] - draws[:, indices].max(axis=1)
        comparisons[label] = {"axis": keys[ref], "delta": float(means[idx_gh] - means[ref]),
                              "ci95": interval(differences, confidence)}
    decompositions = {}
    if dose == "primary":
        for key in ("v_pair", "v_nat"):
            whole_ix = names[key]
            whole = float(means[whole_ix])
            cell = {"whole": whole, "whole_ci95": [float(low[whole_ix]), float(high[whole_ix])]}
            for suffix in ("parallel", "residual"):
                part = names[f"{key}_{suffix}"]
                stable_denom = low[whole_ix] > 0 or high[whole_ix] < 0
                ratio = float(means[part] / whole) if stable_denom else None
                limits = interval(draws[:, part] / draws[:, whole_ix], confidence) if stable_denom else None
                cell[suffix] = {"mean_gain": float(means[part]), "share_of_whole": ratio, "share_ci95": limits}
            decompositions[key] = cell
    return {"n": count, "inferential": count >= cfg["min_inferential_per_set_and_arm"],
            "conditions": by_condition, "g_hat_minus": comparisons, "decomposition": decompositions}


def prediction_stats(tables, cfg):
    included = {name: stats["primary"]["conditions"] for name, stats in tables.items()
                if "primary" in stats and stats["primary"]["inferential"]}
    entries = {}
    for kind in ("global", "set", "prompt"):
        pred, observed, per_set = [], [], {}
        for name, conditions in included.items():
            axes = [row for axis, row in conditions.items() if not axis.startswith("g_hat")
                    and not axis.endswith(("_parallel", "_residual"))]
            px = [r["prediction"][kind] for r in axes]
            py = [r["margin_gain"] for r in axes]
            pred.extend(px)
            observed.extend(py)
            per_set[name] = coefficient(px, py)
        values = [v for v in per_set.values() if v is not None]
        entries[kind] = {"cells": len(pred), "pooled_pearson": coefficient(pred, observed),
                         "pearson_by_set": per_set,
                         "mean_pearson_by_set": float(np.mean(values)) if values and len(values)==len(per_set) else None}
    g = entries["global"]
    entries["global_passed"] = (g["pooled_pearson"] is not None and g["mean_pearson_by_set"] is not None
                                 and g["pooled_pearson"] >= cfg["global_model_min_pearson"]
                                 and g["mean_pearson_by_set"] >= cfg["global_model_min_mean_within_set_pearson"])
    return entries


def main():
    before = time.monotonic()
    cfg, _ = sources()
    design = read("prepared.json")
    out = ROOT / "e6_summary_oriented.json"
    assert not out.exists()
    summary = {"protocol_sha256": sha(ROOT / "PROTOCOL.md"), "config_sha256": sha(ROOT / "e6_config.json"),
               "pair_gate": design["pair_gate"], "population_gates": design["populations"],
               "technical_gates_passed": design["ready"],
               "correction": "Orient raw predicted change in the removal arm. Primary induction, raw traces, outcomes, and all measured values are unchanged.", "excluded_duplicate_content": design["excluded_duplicate_content"]}
    if not design["ready"]:
        summary["outcome"] = "technical_gate_failed"
        write_json(out, summary)
        print(summary)
        return
    metadata = read("measured.json")
    rows = []
    digest = hashlib.sha256()
    observed_files = sorted((ROOT / "rows").glob("*.json"))
    for path in observed_files:
        row = read(path)
        rows.append(row)
        digest.update(path.read_bytes())
    assert len(rows) == metadata["requests"] and len({r["id"] for r in rows}) == len(rows)
    assert [r["id"] for r in rows] == [r["id"] for r in design["usable"]]
    groups = defaultdict(list)
    for row in rows:
        direction = "removal" if row["original_call"] else "induction"
        groups[row["set"], direction].append(row)

    condition_names = defaultdict(list)
    for dose, axis in metadata["condition_names"]:
        condition_names[dose].append(axis)

    report, test_coherence = {}, {}
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    for name in cfg["sets"]:
        report[name], test_coherence[name] = {}, {}
        for arm in ("induction", "removal"):
            cohort = groups[name, arm]
            if not cohort:
                report[name][arm] = {"n": 0}
                continue
            d = {dose: dose_stats(cohort, axes, dose, cfg, rng) for dose, axes in condition_names.items()}
            report[name][arm] = d
            gradients = u3.unit(torch.tensor([r["gradient"] for r in cohort], dtype=torch.float32))
            band = {"n": len(cohort), "resultant": gradients.mean(0).norm().item()}
            if len(cohort) >= 2:
                band["split_half"] = u3.reliability([gradients], cfg["bootstrap"]["seed"])
            test_coherence[name][arm] = band

    pred = prediction_stats({name: row["induction"] for name, row in report.items()}, cfg)
    induction = {name: by_arm["induction"]["primary"] for name, by_arm in report.items()
                 if by_arm["induction"].get("primary", {}).get("inferential")}
    positive = {
        name: {label: comp["ci95"][0] > 0 for label, comp in stats["g_hat_minus"].items()}
        for name, stats in induction.items()
    }
    effect_pass = bool(positive) and all(all(x.values()) for x in positive.values())
    axes = load_file(str(U3 / "directions_fit_only.safetensors"))
    shared = {name: u3.cosine(axes["g_hat"], axes[name]) ** 2 for name in ("v_pair", "v_nat")}
    summary.update({
        "measurement": metadata, "raw_rows_sha256": digest.hexdigest(), "effects": report, "prediction": pred,
        "test_gradient_coherence": test_coherence,
        "fit_gradient_coherence": json.loads((U3 / "u3_summary.json").read_text())["coherence"],
        "projection_squared_norm_fraction": shared,
        "primary_induction_margin_comparisons_passed": positive,
        "cross_family_criterion_passed": pred["global_passed"] and effect_pass,
        "outcome": "supports_frozen_cross_family_criterion" if pred["global_passed"] and effect_pass else "mixed_or_unmet_cross_family_criterion",
        "analysis_seconds": time.monotonic() - before,
    })
    write_json(out, summary)
    print("Outcome:", summary["outcome"])
    print("Prediction:", pred)
    for name, arms in report.items():
        for arm, doses in arms.items():
            if "primary" not in doses:
                continue
            a = doses["primary"]
            print(name, arm, a["n"], "g_hat", a["conditions"]["g_hat"], "comparisons", a["g_hat_minus"])


if __name__ == "__main__":
    main()
