from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import re
import sys
import tarfile
import zipfile

import numpy as np


VIS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
EVIDENCE = OUT / "evidence"
C2 = VIS / "c2/replica-runpod-full-pro4500-9a2c40c/export/replica"
U2 = VIS / "u2-u3-cuda-replica/granite41-plan-b-final/granite41-plan-b"
U3 = VIS / "u2-u3-cuda-replica/u3-plan-b-calibration-v1"
E6 = VIS / "u2-u3-cuda-replica/e6-granite41-heldout-v1"
HANDOFF = Path(sys.argv[3])
C1_SHA = "9b37932456bdd8810215499432e2d7d699cf0a5e4bb57ced6dc38ea1a5e7d255"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def summarize_c1():
    p = EVIDENCE / "c1_workstation_summary.json"
    assert sha(p) == C1_SHA
    c = read(p)
    points = []
    for cohort, estimates in c["predictions"]["global"]["0.25"].items():
        measured = c["e5_margin_shift"]["0.25"][cohort]
        for k, pred in estimates.items():
            points.append({"set": cohort, "direction": k, "global": pred, "actual": measured[k]})
    r = np.corrcoef([x["global"] for x in points], [x["actual"] for x in points])[0, 1]
    assert len(points) == 35 and abs(r - .9118807121988801) < 1e-10
    paired = [val for set_ in c["bootstrap_decisions"]["steepest"].values() for val in set_.values()]
    assert len(paired) == 35
    d = c["decomposition"]["directions"]
    result = {
        "n": sum(x["used"] for x in c["n_requests"].values()),
        "by_set": c["n_requests"],
        "global_r": r,
        "pairwise_min_lower95": min(x["ci95"][0] for x in paired),
        "projection": {k: {"fraction": z["energy_along"], "mean_shares": z.get("means"),
                           "source_aggregate": {l: value for l, value in z.items() if not isinstance(value, dict)}}
                       for k, z in d.items()},
        "outcome": c["outcome"], "coherence": c["coherence"],
        "split_half": c["geometry"]["split_half_reliability_median"],
        "low_dose_cells": points,
    }
    return result


def c2_c3():
    handoff = read(EVIDENCE / "runpod_c2c3_manifest.json")
    for name, info in handoff["source_files"].items():
        f = C2 / name
        assert sha(f) == info["sha256"] and f.stat().st_size == info["bytes"], name
    raw = {}
    report = read(EVIDENCE / "c3_runpod_summary.json")
    out = {}
    for arm, expected in (("main", 4693), ("removal", 966)):
        p = C2 / f"generations_{arm}.jsonl"
        checks = list((C2 / f"checkpoints_{arm}").glob("*.json"))
        assert len(checks) == (392 if arm == "main" else 138)
        captured = rows(p)
        assert len(captured) == expected
        grouped = defaultdict(dict)
        for row in captured:
            k = row["dataset"], row["item_id"]
            assert row["condition"] not in grouped[k]
            grouped[k][row["condition"]] = row
        raw[arm] = grouped

    for dataset in ("verb_free", "tqa"):
        main = {item: cell for (d, item),cell in raw["main"].items() if d == dataset and "g_hat" in cell}
        removal = {item: cell for (d, item),cell in raw["removal"].items() if d == dataset and "g_hat" in cell}
        assert len(main) == (204 if dataset == "verb_free" else 187)
        assert len(removal) == (83 if dataset == "verb_free" else 55)
        assert all(cell["baseline"]["first_call"] != 1 for cell in main.values())
        assert all(cell["baseline"]["first_call"] == 1 for cell in removal.values())
        curve = {}
        for arm, dat in (("main", main), ("removal", removal)):
            values = {}
            for cond in ("baseline", "g_hat"):
                values[cond] = {str(n): sum(c[cond]["first_call"] is not None and c[cond]["first_call"] <= n
                                           for c in dat.values()) for n in (1, 8, 16, 32, 64, 128, 256, 400)}
            curve[arm] = values
        comparisons = {}
        for cond in ("g_hat", "g_hat @ 0.25", "v_pair", "v_nat"):
            induced = [c for c in main.values() if c[cond]["first_call"] == 1]
            call_count = len(induced)
            valid = sum(c[cond]["check"]["schema_valid"] for c in induced)
            identical = sum(c[cond]["token_ids"] == c["prefill"]["token_ids"] for c in induced)
            paired_validity_disagreements = sum(c[cond]["check"]["schema_valid"] != c["prefill"]["check"]["schema_valid"]
                                                for c in induced)
            reference = report["sets"][dataset]["conditions"][cond]
            assert (call_count, valid, identical) == (reference["calls"], reference["valid"],
                                                       reference["against_prefill"]["identical_token_ids"])
            comparisons[cond] = {"open": call_count, "valid": valid, "identical_to_prefill": identical,
                                 "paired_validity_disagreements": paired_validity_disagreements,
                                 "per_eligible": valid / len(main), "per_opened": valid / call_count}
        out[dataset] = {"main_n": len(main), "removal_n": len(removal), "first_opener_by_token": curve, "prefill": comparisons}
    sample = rows(C2 / "c3_reading_sample.jsonl")
    cell_sizes = Counter((x["dataset"], x["condition"]) for x in sample)
    assert len(sample) == 200 and len(cell_sizes) == 10 and set(cell_sizes.values()) == {20}
    return {"sets": out, "rows": {"main": 4693, "removal": 966},
            "sample_records": len(sample), "sample_unique_requests": len({(r["dataset"],r["item_id"]) for r in sample})}


def correlation(points):
    x = np.array([v["global"] for v in points])
    y = np.array([v["actual"] for v in points])
    if len(x) < 2:
        return {"n": len(x)}
    return {"n": len(x), "r": float(np.corrcoef(x, y)[0,1]), "mae": float(abs(x-y).mean()),
            "rmse": float(np.sqrt(np.mean((x-y)**2))),
            "through_origin_slope": float((x @ y)/(x @ x))}


def e6():
    official = read(E6 / "e6_summary.json")
    summary = read(E6 / "e6_summary_oriented.json")
    for key in ("outcome", "prediction", "raw_rows_sha256", "cross_family_criterion_passed", "measurement"):
        assert official[key] == summary[key], key
    assert summary["outcome"] == "supports_frozen_cross_family_criterion"
    assert sha(E6 / "e6-raw.tar.gz") == (E6 / "SHA256_RAW.txt").read_text().split()[0]
    assert sha(E6 / "PROTOCOL.md") == summary["protocol_sha256"]
    assert sha(E6 / "e6_config.json") == summary["config_sha256"]
    raw_hash = hashlib.sha256()
    values = defaultdict(list)
    unique_ids = set()
    with tarfile.open(E6 / "e6-raw.tar.gz","r:gz") as archive:
        entries = sorted((m for m in archive if m.isfile() and re.fullmatch(r"rows/\d+\.json",m.name)),
                         key=lambda m: m.name)
        columns = [tuple(x) for x in summary["measurement"]["condition_names"]]
        for member in entries:
            with archive.extractfile(member) as f:
                raw = f.read()
            raw_hash.update(raw)
            row = json.loads(raw)
            assert row["id"] not in unique_ids and row["stable"]
            unique_ids.add(row["id"])
            arm = "removal" if row["original_call"] else "induction"
            assert [(d["dose"],d["axis"]) for d in row["observations"]] == columns
            assert all(d["flip"] == ((d["base"]>0) != (d["after"]>0)) for d in row["observations"])
            assert all(d["delta_oriented"] == (d["after"]-d["base"])*(-1 if row["original_call"] else 1)
                       for d in row["observations"])
            values[row["set"], arm].append(row)
    assert (len(entries), len(columns), len(unique_ids)) == (873,73,873)
    assert raw_hash.hexdigest() == summary["raw_rows_sha256"]

    # Verify the full report including the orientation correction; then run post hoc sensitivities.
    points, low_dose, basemargin, controls = [], {}, {}, {}
    threshold_q = .05 / (2 * 4)
    gen = np.random.default_rng(20261202)
    for (name,arm), cohort in values.items():
        for dose,variant in summary["effects"][name][arm].items():
            records = [{r["axis"]:r for r in line["observations"] if r["dose"] == dose} for line in cohort]
            assert all(len(k) == len(variant["conditions"]) for k in records)
            for cond, result in variant["conditions"].items():
                n = len(cohort)
                d = [line[cond] for line in records]
                if not n:
                    continue
                sign = -1 if arm=="removal" else 1
                assert np.isclose(np.mean([x["delta_oriented"] for x in d]),result["margin_gain"],atol=1e-10)
                assert sum(x["flip"] for x in d) == result["flips"]
                for predictor, reported in result["prediction"].items():
                    assert np.isclose(sign*np.mean([x["predicted"][predictor] for x in d]), reported,atol=1e-10)
                if arm=="induction" and dose=="primary" and name!="tqa" and not cond.endswith(("_parallel","_residual")) and cond!="g_hat":
                    points.append({"dataset": name,"direction": cond,"actual":result["margin_gain"],**result["prediction"]})
            if dose != "primary":
                continue
            margin_summary = []
            for lo,hi in ((0.,1.),(1.,3.),(3.,6.),(6.,float("inf"))):
                index = [i for i,r in enumerate(cohort) if lo <= abs(r["batch_margin"]) < hi]
                counts = {k: sum(records[i][k]["flip"] for i in index) for k in ("g_hat","v_pair","v_nat")}
                margin_summary.append({"lower":lo,"upper":hi if np.isfinite(hi) else None,"n":len(index),"flips":counts})
            basemargin[f"{name}/{arm}"] = margin_summary
            if arm!="induction" or name=="tqa":
                continue
            names = ["g_hat","v_pair","v_nat",*(f"random_{i:02}" for i in range(20))]
            matrix = np.array([[r[k]["delta_oriented"] for k in names] for r in records])
            boot = []
            remaining = 20000
            while remaining:
                n = min(remaining,200)
                ix = gen.integers(0,len(cohort),size=(n,len(cohort)))
                means = matrix[ix].mean(axis=1)
                boot.append(np.stack((means[:,0]-means[:,1:3].max(axis=1),
                                      means[:,0]-means[:,3:].max(axis=1)),axis=1))
                remaining -= n
            repeated = np.concatenate(boot)
            limits = np.quantile(repeated,[threshold_q,1-threshold_q],axis=0).T.tolist()
            controls[name] = dict(zip(("best_native","best_random"),limits))
            low_dose[name] = {
                "cohort_n":len(cohort),
                "gain_global":variant["conditions"]["g_hat"]["margin_gain"],
                "gain_reported_ci95":variant["conditions"]["g_hat"]["ci95"],
            }

    assert len(points) == 44
    assert abs(correlation(points)["r"]-summary["prediction"]["global"]["pooled_pearson"]) < 1e-10
    groups = {"full":correlation(points), "random_only":correlation([r for r in points if r["direction"].startswith("random_")]),
              "native_only":correlation([r for r in points if not r["direction"].startswith("random_")])}
    by_set = {n: correlation([r for r in points if r["dataset"]==n]) for n in ("pairs","verb_free")}
    groups["within_set_random_only"] = {
        n: correlation([r for r in points if r["dataset"]==n and r["direction"].startswith("random_")])
        for n in ("pairs","verb_free")}
    return {"n":len(entries),"n_conditions":len(columns),"n_observations":len(entries)*len(columns),
            "corrected_reporting":summary["correction"],"prediction_cells":points,
            "sensitivity_prediction":groups,"by_set":by_set, "low_dose":low_dose,
            "bootstrap_bonferroni98_75":controls,"baseline_margin_strata":basemargin,
            "outcome":summary["outcome"],"pair_gate":summary["pair_gate"]}


def pair_content_audit():
    def first_free(row, side):
        user = row[side]["messages"][0]["content"].strip()
        simplified = re.sub(r"^[A-Za-z]+", "", user, count=1)
        return re.sub(r"\s+", " ", simplified).strip().lower()

    train, test = rows(U3 / "pairs_fit.jsonl"), rows(E6 / "pairs_test.jsonl")
    out = {}
    for side in ("clean","corrupt"):
        f = {first_free(row,side) for row in train}
        h = [first_free(row,side) for row in test]
        out[side] = {"train":len(f),"heldout":len(h),"heldout_distinct":len(set(h)),
                     "heldout_overlapping_fit_after_leading_word":sum(x in f for x in h)}
    return out


def early_records():
    take = [
        "e1_gate_qwen3_1p7b/summary.json","e1_gate_qwen3_4b/summary.json","e1_vector_qwen3_4b/summary.json",
        "e2_verb_free_qwen3_4b/summary.json","e3_generation_qwen3_4b/summary.json",
        "e3_generation_qwen3_4b/baseline_uncapped_summary.json","e4_directions_qwen3_4b/summary.json",
        "e5_unification_qwen3_4b/summary.json"
    ]
    catalogue = {}
    old = EVIDENCE / "workstation_r4"
    old.mkdir(exist_ok=True)
    with zipfile.ZipFile(HANDOFF) as z:
        for relative in take:
            member = "mindral/results/_workstation_ref/" + relative
            contents = z.read(member)
            info = z.getinfo(member)
            data = json.loads(contents)
            local = old / relative.replace("/", "__")
            local.write_bytes(contents)
            catalogue[relative] = {"archive_member":member, "sha256":sha(local),
                                   "crc32":f"{info.CRC:08x}", "top_level":list(data)}
    return catalogue


audit = {"c1":summarize_c1(), "c2_c3":c2_c3(), "e6":e6(), "pair_content_audit":pair_content_audit(),
         "earlier_workstation":early_records()}
(EVIDENCE / "independent_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n", encoding="utf-8")
for k, n in audit["e6"]["sensitivity_prediction"].items():
    print(k,n)
print("Bonferroni sensitivity", audit["e6"]["bootstrap_bonferroni98_75"])
print("Leading-verb-stripped overlap", audit["pair_content_audit"])
print("C3 unique texts sampled",audit["c2_c3"]["sample_unique_requests"])
print("All raw and source checks completed.")
