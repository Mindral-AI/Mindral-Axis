from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from safetensors.torch import save_file

import plan_b_gate as plan

ROOT = Path(__file__).resolve().parent
gate = plan.gate
lib = gate.lib
SETS = ("verb_free", "tqa")
NAT_DOMAINS = ("D3", "D4", "D5")
EXPECTED_BALANCED = {"D3": 34, "D4": 17, "D5": 21}
NORMS = (1.0, 2.0, 5.0)


def unit(x):
    norm = x.norm(dim=-1, keepdim=True)
    assert bool(torch.isfinite(norm).all() and (norm > 0).all())
    return x / norm


def cosine(a, b):
    return float(unit(a) @ unit(b))


def reliability(tables, seed):
    generator = torch.Generator().manual_seed(seed)
    similarities = []
    for _ in range(100):
        splits = [torch.randperm(len(t), generator=generator).chunk(2) for t in tables]
        left, right = [
            torch.stack([table[parts[j]].mean(0) for table, parts in zip(tables, splits)]).mean(0)
            for j in (0, 1)
        ]
        similarities.append(cosine(left, right))
    values = torch.tensor(similarities)
    return {"draws": 100, "median": values.median().item(), "p05": values.quantile(.05).item()}


def capture(model, ids, block):
    _, captured = lib.forward_last(model, ids, capture_layers=(block,))
    return captured[block][0]


def margin_gradient(model, ids, block, call):
    state = None

    def add_leaf(_module, args):
        nonlocal state
        x = args[0]
        state = x[:, -1, :].detach().float().clone().requires_grad_(True)
        x_patched = torch.cat((x[:, :-1, :], state.to(x.dtype).unsqueeze(1)), dim=1)
        return x_patched, *args[1:]

    handle = model.model.layers[block].register_forward_pre_hook(add_leaf)
    try:
        # Full forward keeps Granite's checkpoint-specific output scaling in the graph.
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        margin = lib.scores(logits, call)["margin"]
        grad, = torch.autograd.grad(margin.sum(), state)
        return state[0].detach().cpu(), grad[0].detach().float().cpu(), float(margin[0].detach())
    finally:
        handle.remove()


def stats(rows):
    x = torch.tensor([r["predicted"] for r in rows], dtype=torch.float64)
    y = torch.tensor([r["measured"] for r in rows], dtype=torch.float64)
    informative = x.abs() >= .5
    return {
        "n": len(rows),
        "n_eligible": int(informative.sum()),
        "pearson": torch.corrcoef(torch.stack((x, y)))[0, 1].item(),
        "median_ratio": (y[informative] / x[informative]).median().item() if informative.any() else None,
        "sign_agreement": ((x[informative] * y[informative]) > 0).double().mean().item() if informative.any() else None,
    }


def validation(model, records, global_axis, pair_axis, block, call):
    rows = []
    while_started = time.monotonic()
    for index, (set_name, id_, ids, state, gradient, _) in enumerate(records, 1):
        ids = ids.to("cuda:0")
        directions = {"own": unit(gradient), "g_hat": global_axis, "v_pair": unit(pair_axis)}
        checks = [(block, state)]
        for direction in directions.values():
            for e in NORMS:
                checks.extend([(block, state + e * direction), (block, state - e * direction)])
        values = lib.run_interventions(model, ids, checks, call, max_tokens=4000)["margin"]
        i = 1
        for name, direction in directions.items():
            for e in NORMS:
                rows.append({
                    "id": id_, "set": set_name, "axis": name, "norm": e,
                    "predicted": e * (gradient.double() @ direction.double()).item(),
                    "measured": ((values[i] - values[i + 1]) / 2).item(),
                })
                i += 2
        if index % 10 == 0:
            print(f"validation {index}/{len(records)} | {time.monotonic() - while_started:.1f}s")

    pooled = {str(e): stats([row for row in rows if row["norm"] == e]) for e in NORMS}
    primary = pooled["5.0"]
    passed = (primary["pearson"] >= .90 and primary["median_ratio"] is not None
              and .8 <= primary["median_ratio"] <= 1.25 and primary["sign_agreement"] >= .95)
    return {"passed": passed, "by_norm": pooled, "requests": len(records)}, rows


def main():
    lib.setup_console()
    cfg = plan.config()
    call = cfg["call_token_id"]
    started = time.monotonic()
    result_file = ROOT / "u3_summary.json"
    assert not result_file.exists()
    # Read only U2's fit rows when defining a cohort or capturing states.
    split = json.loads((plan.OUT / "splits.json").read_text())
    u2 = json.loads((plan.OUT / "report.json").read_text())
    assert u2["outcome"] == "PASSA"
    fit_ids = set().union(*(set(split[s]["fit"]) for s in SETS))
    test_ids = set().union(*(set(split[s]["test"]) for s in SETS))
    assert len(fit_ids) == 871 and fit_ids.isdisjoint(test_ids)
    baselines = {r["id"]: r for r in gate.read_jsonl(plan.OUT / "m1.jsonl") if r["id"] in fit_ids}
    assert set(baselines) == fit_ids
    items = {it["id"]: it for it in gate.load_requests(cfg) if it["id"] in fit_ids}
    assert set(items) == fit_ids

    layer = json.loads((ROOT / "layer_scan.json").read_text())
    block = layer["selected_block"]
    assert layer["method"] == "first_input_block_at_90_percent_patched", layer
    seen = {r["id"] for r in gate.read_jsonl(ROOT / "pair_screen.jsonl") if r["admitted"]}
    pairs = [r for r in gate.read_jsonl(ROOT / "pairs_fit.jsonl") if r["id"] in seen]
    assert len(pairs) == len(seen) and len(pairs) >= 100

    print(f"Building directions at block input {block}, zero-based, on fit cohorts only.")
    tok, model = plan.load_model(cfg)
    model.requires_grad_(False)
    pair_diffs = []
    for index, row in enumerate(pairs, 1):
        clean, corrupt = [
            capture(model, lib.encode(tok, gate.render(tok, cfg, row[side])), block)
            for side in ("clean", "corrupt")
        ]
        pair_diffs.append(clean - corrupt)
        if index % 50 == 0 or index == len(pairs):
            print(f"v_pair {index}/{len(pairs)} | {time.monotonic()-started:.1f}s")
    pair_table = torch.stack(pair_diffs)
    v_pair = pair_table.mean(0).float()

    rng = random.Random(0)
    natural_tables = []
    natural_ids = {}
    for domain in NAT_DOMAINS:
        cohorts = [[i for i in split["verb_free"]["fit"] if baselines[i]["domain"] == domain
                    and baselines[i]["top1"] == action] for action in (True, False)]
        n = min(map(len, cohorts))
        assert n == EXPECTED_BALANCED[domain], (domain, n)
        balanced = [rng.sample(cohort, n) for cohort in cohorts]
        states = [torch.stack([capture(model, gate.ids_of(tok, cfg, items[i]), block) for i in side]) for side in balanced]
        natural_tables.append(states[0] - states[1])
        natural_ids[domain] = {"call": balanced[0], "no_call": balanced[1]}
        print(f"v_nat {domain} {n}+{n} | {time.monotonic()-started:.1f}s")
    v_nat = torch.stack([table.mean(0) for table in natural_tables]).mean(0).float()

    gradient_cohorts = {}
    gradients = defaultdict(list)
    checked = 0
    mismatches = []
    rng = random.Random(0)
    for name in SETS:
        quiet = [i for i in split[name]["fit"] if not baselines[i]["top1"]]
        n = 100 if name == "verb_free" else 43
        assert len(quiet) >= n
        selected = rng.sample(quiet, n)
        gradient_cohorts[name] = selected
        for index, id_ in enumerate(selected, 1):
            ids = gate.ids_of(tok, cfg, items[id_])
            state, grad, margin = margin_gradient(model, ids, block, call)
            if (margin > 0) != baselines[id_]["top1"]:
                mismatches.append(id_)
            gradients[name].append((name, id_, ids.detach().cpu(), state, grad, margin))
            checked += 1
            if index % 20 == 0 or index == n:
                print(f"gradients {checked}/143 | {time.monotonic()-started:.1f}s")
    assert not mismatches, mismatches
    grad_tables = {s: torch.stack([record[4] for record in gradients[s]]) for s in SETS}
    unit_grad_tables = {s: unit(table) for s, table in grad_tables.items()}
    means = {s: table.mean(0) for s, table in unit_grad_tables.items()}
    g_hat = unit(torch.stack(list(means.values())).mean(0))

    output = {"v_pair": v_pair, "v_nat": v_nat, "g_hat": g_hat}
    for s, table in grad_tables.items():
        output[f"grad_margin_{s}_fit"] = table
    for s, mean in means.items():
        output[f"mean_unit_gradient_{s}"] = mean
    direction_file = ROOT / "directions_fit_only.safetensors"
    assert not direction_file.exists()
    save_file({name: t.contiguous() for name, t in output.items()}, str(direction_file))

    randomizer = random.Random(10)
    representative = [r for name in SETS for r in randomizer.sample(gradients[name], 25)]
    report, values = validation(model, representative, g_hat, v_pair, block, call)
    with (ROOT / "finite_difference_rows.jsonl").open("x", encoding="utf-8") as file:
        for value in values:
            file.write(json.dumps(value) + "\n")
    summary = {
        "model": plan.MODEL, "revision": plan.REVISION, "precision": "bfloat16 CUDA all parameters and buffers",
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "status": "fit-only technical calibration complete", "selected_block_zero_based": block,
        "pair_fit_admitted": len(pairs), "natural_fit_per_arm": EXPECTED_BALANCED,
        "gradient_fit_counts": {s: len(gradients[s]) for s in SETS},
        "gradient_baseline_mismatches": mismatches, "E6_test_state_captures": 0,
        "norms": {n: t.norm().item() for n, t in output.items() if n in ("v_pair", "v_nat", "g_hat")},
        "cosines": {"pair_vs_gradient": cosine(v_pair, g_hat), "natural_vs_gradient": cosine(v_nat, g_hat),
                    "pair_vs_natural": cosine(v_pair, v_nat), "gradient_across_sets": cosine(*means.values())},
        "coherence": {s: mean.norm().item() for s, mean in means.items()},
        "split_half": {"v_pair": reliability([pair_table], 0), "v_nat": reliability(natural_tables, 1),
                       "g_hat": reliability(list(unit_grad_tables.values()), 2)},
        "validation": report,
        "directions_sha256": hashlib.sha256(direction_file.read_bytes()).hexdigest(),
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        "seconds": time.monotonic() - started,
    }
    design = {"pair_fit_ids": [p["id"] for p in pairs], "natural_fit_ids": natural_ids,
              "gradient_fit_ids": gradient_cohorts, "validation_ids": [r[1] for r in representative]}
    (ROOT / "fit_only_design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    result_file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
