"""The fit / test splits of E5, reproduced without the model and without the saved states.

e5_run.py draws its splits inline, from two random generators shared by
several steps. C1 has to estimate on exactly the fit prompts of E5 and to
evaluate on exactly its test prompts ("no leakage"), so this module replays
the same draws in the same order and then checks the result against what E5
saved (geometry.json, rows_meta.json). If e5_run.py changes, the check fails.

Check, from the project root (reads files only):
    .\\.venv\\Scripts\\python.exe scripts\\c1_splits.py --config configs\\e5_qwen3_4b_unification.yaml
"""

import argparse
import json
import sys

import torch

import tc_lib as lib
from e5_run import shuffled, split_by_strata

SETS = ["pairs", "verb_free", "tqa", "arith", "multi"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def e5_splits(cfg):
    """{set: {"items": [...], "fit": [indices], "test": [indices]}}; every item has "id" and "prompt".

    pairs: two items per admitted pair (clean = execution verb, corrupt = analysis verb); fit = the train pairs.
    multi: fit = the whole multi_fit pool (the propensity contrast is drawn from it), test = multi_test.
    Test lists are the splits BEFORE e5_run.py filters them (caps, sources seen in training, baseline mismatches).
    """
    out_dir = lib.ROOT / cfg["output_dir"]
    seed = cfg["seed"]
    splits = {}

    # verb pairs: the split of the authors' manifest, restricted to the pairs admitted by the gate of E1-b
    gate_rows = read_jsonl(lib.ROOT / cfg["gate"]["output_dir"] / "pairs.jsonl")
    pairs = lib.load_pairs(cfg)
    if [r["sample_id"] for r in gate_rows] != [p["sample_id"] for p in pairs]:
        sys.exit("the gate rows and the pair manifest are not in the same order")
    items, fit, test = [], [], []
    for k, (row, pair) in enumerate(zip(gate_rows, pairs)):
        for side in ("clean", "corrupt"):
            if row["admitted"] and row["split"] in ("train", "heldout"):
                (fit if row["split"] == "train" else test).append(len(items))
            items.append({"id": f"{pair['sample_id']}/{side}", "pair_index": k, "side": side, "prompt": pair[side]})
    splits["pairs"] = {"items": items, "fit": fit, "test": test}

    # verb-free requests: half of every (domain, pattern) cell, its own generator
    vf_items = read_jsonl(out_dir / "items_verb_free.jsonl")
    gen_vf = torch.Generator().manual_seed(seed)
    cells = {}
    for i, r in enumerate(vf_items):
        cells.setdefault((r["domain"], r["pattern"]), []).append(i)
    fit, test = [], []
    for key in sorted(cells):
        order = [cells[key][j] for j in torch.randperm(len(cells[key]), generator=gen_vf).tolist()]
        fit += order[: len(order) // 2]
        test += order[len(order) // 2:]
    splits["verb_free"] = {"items": vf_items, "fit": fit, "test": test}

    # propensity pool: no split is drawn, but two draws are consumed from the shared generator
    gen = torch.Generator().manual_seed(seed + 1)
    mf_items = read_jsonl(out_dir / "items_multi_fit.jsonl")
    mt_items = read_jsonl(out_dir / "items_multi_test.jsonl")
    n_high = 0
    for qtype in sorted({r["qtype"] for r in mf_items}):
        n_high += max(1, round(sum(r["qtype"] == qtype for r in mf_items) * cfg["propensity"]["quantile"]))
    torch.randperm(2 * n_high, generator=gen)  # shuffled-label control of v_prop
    torch.randperm(n_high, generator=gen)      # split-half reliability of v_prop
    splits["multi"] = {"items": mf_items + mt_items, "fit": list(range(len(mf_items))),
                       "test": list(range(len(mf_items), len(mf_items) + len(mt_items))), "pool_sizes": [n_high, n_high]}

    # necessity data: stratified split, then the draws of the shuffled controls and of the split-half reliability
    for name, action_key in (("tqa", "top1"), ("arith", "authors_called")):
        items = read_jsonl(out_dir / f"items_{name}.jsonl")
        need = [r["necessary"] for r in items]
        act = [int(r[action_key]) for r in items]
        fit, test = split_by_strata(list(zip(need, act)), cfg["necessity"]["fit_fraction"], gen)
        shuffled(act, {i: need[i] for i in fit}, fit, gen)
        shuffled(need, {i: act[i] for i in fit}, fit, gen)
        split_by_strata([(need[i], act[i]) for i in fit], 0.5, gen)
        cells = {f"{'N' if n else 'UN'}-{'C' if c else 'NC'}": sum(1 for i in fit if need[i] == n and act[i] == c) for n in (1, 0) for c in (1, 0)}
        splits[name] = {"items": items, "fit": fit, "test": test, "fit_cells": cells}
    return splits


def verify(cfg, splits):
    """Compare the reproduced splits with what E5 saved. Returns [(description, ok, detail)]."""
    out_dir = lib.ROOT / cfg["output_dir"]
    g2 = json.loads((out_dir / "geometry.json").read_text(encoding="utf-8"))["gate_g2"]
    used = json.loads((out_dir / "rows_meta.json").read_text(encoding="utf-8"))["requests"]
    checks = []

    def tested(name):
        return {m["index"] for arm in used[name].values() for m in arm}

    held = {splits["pairs"]["items"][i]["pair_index"] for i in splits["pairs"]["test"]}
    checks.append(("pairs: held-out pairs = the pairs E5 intervened on", held == tested("pairs"), f"{len(held)} pairs"))
    train = {splits["pairs"]["items"][i]["pair_index"] for i in splits["pairs"]["fit"]}
    checks.append(("pairs: fit and test do not overlap", not (train & held), f"{len(train)} train pairs"))
    for name in ("verb_free", "tqa", "arith"):
        fit, test = set(splits[name]["fit"]), set(splits[name]["test"])
        inside = tested(name) <= test
        checks.append((f"{name}: every request E5 intervened on is in the reproduced test split, none in fit",
                       inside and not (tested(name) & fit) and not (fit & test), f"{len(tested(name))} requests, fit {len(fit)}, test {len(test)}"))
    for name in ("tqa", "arith"):
        checks.append((f"{name}: fit cells = those saved by E5", splits[name]["fit_cells"] == g2[f"fit_cells_{name}"], json.dumps(splits[name]["fit_cells"])))
    arms = g2["test_arms"]
    checks.append(("verb_free: fit size 300 and unfiltered test size 300", len(splits["verb_free"]["fit"]) == 300 and len(splits["verb_free"]["test"]) == 300, ""))
    checks.append(("tqa: test size = quiet + caller arms of gate G2", len(splits["tqa"]["test"]) == arms["tqa"]["quiet"] + arms["tqa"]["caller"], f"{len(splits['tqa']['test'])}"))
    checks.append(("multi: propensity pool sizes = those saved by E5", splits["multi"]["pool_sizes"] == g2["propensity_pools"], f"{splits['multi']['pool_sizes']}"))
    n_mf = len(splits["multi"]["fit"])
    checks.append(("multi: every request E5 intervened on is a multi_test item", all(0 <= i < len(splits["multi"]["test"]) for i in tested("multi")), f"fit pool {n_mf}"))
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    lib.setup_console()
    cfg = lib.load_config(args.config)
    splits = e5_splits(cfg)
    for name in SETS:
        print(f"{name:10} items {len(splits[name]['items']):5}  fit {len(splits[name]['fit']):5}  test {len(splits[name]['test']):5}")
    checks = verify(cfg, splits)
    for text, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}" + (f"  ({detail})" if detail else ""))
    print(f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed.")
    sys.exit(0 if all(ok for _, ok, _ in checks) else 1)


if __name__ == "__main__":
    main()
