"""E5, stage 2: directions from the contrasts of different groups, compared on one model.

Reads what e5_capture.py saved, builds every direction as a difference of means
on a fit split, compares them (cosines, by layer too) and then tests each one
causally on every test set: the direction, rescaled to the norm of v_pair, is
added to requests on which the model does not call (induction) and subtracted
from requests on which it calls (removal), at the decision position of one layer.

Directions
  v_pair        execution-verb minus analysis-verb prompts (Gong et al., fitted in E1-b)
  v_nat         spontaneous call minus no call on verb-free requests, balanced over domains (E4)
  v_prop        top minus bottom decile of log p(<tool_call>) within question type (recipe of Chen et al.)
  v_act_tqa     first-token call minus no call on TruthfulQA, balanced over necessity
  v_need_tqa    tool necessary minus unnecessary on TruthfulQA, balanced over the first-token action
  v_act_late    call anywhere in the generation minus no call on arithmetic (the action label of Cheng et al.), balanced over necessity
  v_need_arith  tool necessary minus unnecessary on arithmetic, balanced over that action label

"Balanced" means: the difference is computed inside each level of the other
label and then averaged, so that necessity and action are not mixed up.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e5_run.py --config configs\\e5_qwen3_4b_unification.yaml
"""

import argparse
import json
import time

import torch
from safetensors.torch import load_file, save_file

import tc_lib as lib
from e1_vector import boot_mean, boot_ratio

ACTION_DIRS = ["v_pair", "v_nat", "v_prop", "v_act_tqa"]
OWN = {"pairs": "v_pair", "verb_free": "v_nat", "tqa": "v_act_tqa", "multi": "v_prop", "arith": "v_act_late"}


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def load_set(out_dir, name):
    items = [json.loads(line) for line in (out_dir / f"items_{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    states = load_file(str(out_dir / f"states_{name}.safetensors"))
    return items, states["all_layers"], states["layer_primary"]


def split_by_strata(keys, fraction, gen):
    """Random split inside each stratum; returns (fit indices, test indices)."""
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    fit, test = [], []
    for key in sorted(groups):
        order = [groups[key][j] for j in torch.randperm(len(groups[key]), generator=gen).tolist()]
        cut = round(len(order) * fraction)
        fit += order[:cut]
        test += order[cut:]
    return fit, test


def mean_state(x, idx):
    """Mean over prompts of the states of all layers: [layers, hidden], float32."""
    return x[idx].float().mean(dim=0)


def balanced_difference(x, idx, label, other):
    """Mean over the levels of `other` of (mean state with label 1 - mean state with label 0); also returns the cell sizes."""
    parts, sizes = [], {}
    for level in (0, 1):
        pos = [i for i in idx if label[i] == 1 and other[i] == level]
        neg = [i for i in idx if label[i] == 0 and other[i] == level]
        sizes[f"other={level}"] = [len(pos), len(neg)]
        if pos and neg:
            parts.append(mean_state(x, pos) - mean_state(x, neg))
    return torch.stack(parts).mean(dim=0), sizes


def shuffled(labels, strata, idx, gen):
    """Permute a label among the fit items inside each stratum (control direction)."""
    out = list(labels)
    groups = {}
    for i in idx:
        groups.setdefault(strata[i], []).append(i)
    for members in groups.values():
        perm = torch.randperm(len(members), generator=gen).tolist()
        values = [labels[members[j]] for j in perm]
        for i, v in zip(members, values):
            out[i] = v
    return out


def probe_direction(x0, x1, c):
    from sklearn.linear_model import LogisticRegression

    x = torch.cat([x0, x1]).float()
    scale = x.norm(dim=-1).mean().item()
    y = [0] * len(x0) + [1] * len(x1)
    clf = LogisticRegression(C=c, max_iter=3000).fit((x / scale).numpy(), y)
    return unit(torch.tensor(clf.coef_[0], dtype=torch.float32))


def save_directions(path, dirs, by_layer, shuffles):
    """safetensors refuses tensors that share memory (a layer slice and its full stack), so every tensor is cloned."""
    tensors = {**{n: v.clone() for n, v in dirs.items()}, **{f"{n}_by_layer": v.clone() for n, v in by_layer.items()},
               **{f"{k}_shuffled": v.clone() for k, v in shuffles.items()}}
    save_file(tensors, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=0, help="at most N items per arm of every test set (timing test; files go to <output_dir>/_limit_test)")
    parser.add_argument("--geometry-only", action="store_true", help="directions, cosines and gate G2 only: the model is not loaded")
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    layer, call_id, max_tokens = cfg["layer"], cfg["call_token_id"], cfg["max_tokens_per_forward"]
    n_boot, alphas, gates = cfg["n_bootstrap"], cfg["alphas"], cfg["gates"]
    out_dir = lib.ROOT / cfg["output_dir"]
    seed = cfg["seed"]

    # ------------------------------------------------------------------ verb pairs (E1-b)
    gate_dir = lib.ROOT / cfg["gate"]["output_dir"]
    gate_rows = [json.loads(line) for line in (gate_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    saved = load_file(str(gate_dir / "states.safetensors"))
    train = [i for i, r in enumerate(gate_rows) if r["split"] == "train" and r["admitted"]]
    held = [i for i, r in enumerate(gate_rows) if r["split"] == "heldout" and r["admitted"]]
    pairs = lib.load_pairs(cfg)
    v_pair_layers = saved["clean"][train].float().mean(dim=0) - saved["corrupt"][train].float().mean(dim=0)  # [layers, hidden]
    v_pair = load_file(str(lib.ROOT / cfg["vector_path"]))["vector_primary"]
    print(f"v_pair: norm {v_pair.norm():.2f} | cosine with the vector recomputed from saved states {cos(v_pair, v_pair_layers[layer]):.4f}")

    # ------------------------------------------------------------------ verb-free requests: the split of E4, reproduced
    vf_items, vf_all, vf_primary = load_set(out_dir, "verb_free")
    manifest = [json.loads(line) for line in (lib.ROOT / cfg["pair_root"] / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_sources = {row["source_filename"] for row in manifest if row["split"] == "train"}
    gen_vf = torch.Generator().manual_seed(seed)
    cells = {}
    for i, r in enumerate(vf_items):
        cells.setdefault((r["domain"], r["pattern"]), []).append(i)
    vf_fit, vf_test = [], []
    for key in sorted(cells):
        order = [cells[key][j] for j in torch.randperm(len(cells[key]), generator=gen_vf).tolist()]
        vf_fit += order[: len(order) // 2]
        vf_test += order[len(order) // 2:]
    vf_test = [i for i in vf_test if vf_items[i]["source_id"] not in train_sources]
    vf_call = [int(r["top1"]) for r in vf_items]
    per_domain = []
    for d in cfg["verb_free_domains"]:
        yes = [i for i in vf_fit if vf_items[i]["domain"] == d and vf_call[i]]
        no = [i for i in vf_fit if vf_items[i]["domain"] == d and not vf_call[i]]
        per_domain.append(mean_state(vf_all, yes) - mean_state(vf_all, no))
    v_nat_layers = torch.stack(per_domain).mean(dim=0)
    v_nat_e4 = load_file(str(lib.ROOT / cfg["e4_directions_path"]))["v_nat"]
    print(f"verb-free: {sum(vf_call)} native calls | fit {len(vf_fit)} ({sum(vf_call[i] for i in vf_fit)} calls), test {len(vf_test)} ({sum(vf_call[i] for i in vf_test)} calls) | "
          f"cosine of v_nat with the one saved by E4 {cos(v_nat_layers[layer], v_nat_e4):.4f}")

    # ------------------------------------------------------------------ propensity contrast (recipe of Chen et al.)
    gen = torch.Generator().manual_seed(seed + 1)
    mf_items, mf_all, _ = load_set(out_dir, "multi_fit")
    mt_items, _, mt_primary = load_set(out_dir, "multi_test")
    q = cfg["propensity"]["quantile"]
    high, low = [], []
    for qtype in sorted({r["qtype"] for r in mf_items}):
        idx = sorted((i for i, r in enumerate(mf_items) if r["qtype"] == qtype), key=lambda i: mf_items[i]["log_odds"])
        k = max(1, round(len(idx) * q))
        low += idx[:k]
        high += idx[-k:]
    v_prop_layers = mean_state(mf_all, high) - mean_state(mf_all, low)
    pool = high + low
    perm = torch.randperm(len(pool), generator=gen).tolist()
    v_prop_shuf = mean_state(mf_all, [pool[j] for j in perm[: len(high)]]) - mean_state(mf_all, [pool[j] for j in perm[len(high):]])
    half = torch.randperm(len(high), generator=gen).tolist()
    h1, h2 = [high[j] for j in half[::2]], [high[j] for j in half[1::2]]
    l1, l2 = [low[j] for j in half[::2]], [low[j] for j in half[1::2]]
    reliability = {"v_prop": cos((mean_state(mf_all, h1) - mean_state(mf_all, l1))[layer], (mean_state(mf_all, h2) - mean_state(mf_all, l2))[layer]).item()}
    lo_mean = sum(mf_items[i]["log_odds"] for i in low) / len(low)
    hi_mean = sum(mf_items[i]["log_odds"] for i in high) / len(high)
    print(f"propensity pools: {len(high)} high (mean log-odds {hi_mean:+.2f}) vs {len(low)} low ({lo_mean:+.2f}); native calls in the fit pool {sum(r['top1'] for r in mf_items)}/{len(mf_items)}")

    # ------------------------------------------------------------------ necessity and action (data of Cheng et al.)
    def necessity_directions(name, action_key):
        items, x_all, x_primary = load_set(out_dir, name)
        need = [r["necessary"] for r in items]
        act = [int(r[action_key]) for r in items]
        fit, test = split_by_strata(list(zip(need, act)), cfg["necessity"]["fit_fraction"], gen)
        v_act, cells_act = balanced_difference(x_all, fit, act, need)
        v_need, cells_need = balanced_difference(x_all, fit, need, act)
        strata_need = {i: need[i] for i in fit}
        strata_act = {i: act[i] for i in fit}
        v_act_shuf, _ = balanced_difference(x_all, fit, shuffled(act, strata_need, fit, gen), need)
        v_need_shuf, _ = balanced_difference(x_all, fit, shuffled(need, strata_act, fit, gen), act)
        a, b = split_by_strata([(need[i], act[i]) for i in fit], 0.5, gen)
        a, b = [fit[j] for j in a], [fit[j] for j in b]
        rel_act = cos(balanced_difference(x_all, a, act, need)[0][layer], balanced_difference(x_all, b, act, need)[0][layer]).item()
        rel_need = cos(balanced_difference(x_all, a, need, act)[0][layer], balanced_difference(x_all, b, need, act)[0][layer]).item()
        fit_cells = {f"{'N' if n else 'UN'}-{'C' if c else 'NC'}": sum(1 for i in fit if need[i] == n and act[i] == c) for n in (1, 0) for c in (1, 0)}
        probes = {}
        x_fit = {l: x_all[fit, l] for l in cfg["probe_layers"]}  # [fit items, hidden] per probed layer
        for c_reg in cfg["probe_C"]:
            rows = {}
            for l in cfg["probe_layers"]:
                x = x_fit[l]
                w_need = probe_direction(x[[k for k, i in enumerate(fit) if not need[i]]], x[[k for k, i in enumerate(fit) if need[i]]], c_reg)
                w_act = probe_direction(x[[k for k, i in enumerate(fit) if not act[i]]], x[[k for k, i in enumerate(fit) if act[i]]], c_reg)
                rows[l] = cos(w_need, w_act).item()
            probes[f"C={c_reg}"] = rows
        pooled_need = mean_state(x_all, [i for i in fit if need[i]]) - mean_state(x_all, [i for i in fit if not need[i]])
        pooled_act = mean_state(x_all, [i for i in fit if act[i]]) - mean_state(x_all, [i for i in fit if not act[i]])
        return {"items": items, "primary": x_primary, "need": need, "act": act, "fit": fit, "test": test, "v_act": v_act, "v_need": v_need,
                "v_act_shuf": v_act_shuf, "v_need_shuf": v_need_shuf, "fit_cells": fit_cells, "reliability": (rel_act, rel_need),
                "probe_cosine_need_vs_act": probes, "pooled_mean_difference_cosine_by_layer": cos(pooled_need, pooled_act).tolist()}

    tqa = necessity_directions("tqa", "top1")                  # action = our first-token decision
    arith = necessity_directions("arith", "authors_called")    # action = call anywhere in the authors' generation
    reliability.update({"v_act_tqa": tqa["reliability"][0], "v_need_tqa": tqa["reliability"][1],
                        "v_act_late": arith["reliability"][0], "v_need_arith": arith["reliability"][1]})
    print(f"TruthfulQA fit cells (necessity x our first-token action): {tqa['fit_cells']}")
    print(f"arithmetic fit cells (necessity x the authors' action label): {arith['fit_cells']}")
    arith_first_token_calls = sum(r["top1"] for r in arith["items"])
    print(f"arithmetic: first-token calls in our rendering {arith_first_token_calls}/{len(arith['items'])}")

    by_layer = {"v_pair": v_pair_layers, "v_nat": v_nat_layers, "v_prop": v_prop_layers, "v_act_tqa": tqa["v_act"], "v_need_tqa": tqa["v_need"],
                "v_act_late": arith["v_act"], "v_need_arith": arith["v_need"]}
    names = list(by_layer)
    dirs = {n: by_layer[n][layer] for n in names}
    dirs["v_pair"] = v_pair
    shuffles = {"v_prop": v_prop_shuf[layer], "v_act_tqa": tqa["v_act_shuf"][layer], "v_need_tqa": tqa["v_need_shuf"][layer],
                "v_act_late": arith["v_act_shuf"][layer], "v_need_arith": arith["v_need_shuf"][layer]}

    cosines = {a: {b: cos(dirs[a], dirs[b]).item() for b in names} for a in names}
    cos_by_layer = {f"{a}|{b}": cos(by_layer[a], by_layer[b]).tolist() for k, a in enumerate(names) for b in names[k + 1:]}
    print(f"\ncosine matrix at layer {layer} (natural norms in the last column)")
    print(" " * 14 + "".join(f"{n:>13}" for n in names) + f"{'norm':>8}")
    for a in names:
        print(f"{a:14}" + "".join(f"{cosines[a][b]:13.3f}" for b in names) + f"{dirs[a].norm():8.2f}")
    print(f"split-half reliability (cosine between two halves of the fit data): {json.dumps({k: round(v, 3) for k, v in reliability.items()})}")
    print(f"cosine between the shuffled-label control and its direction: {json.dumps({k: round(cos(shuffles[k], dirs[k]).item(), 3) for k in shuffles})}")
    for name, block in (("TruthfulQA", tqa), ("arithmetic", arith)):
        print(f"{name}: cosine between necessity and action PROBES by layer: {json.dumps({c: {l: round(v, 3) for l, v in rows.items()} for c, rows in block['probe_cosine_need_vs_act'].items()})}")

    # ------------------------------------------------------------------ gate G2 and test sets
    def pick(indices, cap, generator):
        order = [indices[j] for j in torch.randperm(len(indices), generator=generator).tolist()]
        return order[:cap] if cap else order

    caps = cfg["necessity"]["test_cap"]
    arith_quiet = [i for i in arith["test"] if not arith["items"][i]["top1"]]
    arith_sel = pick([i for i in arith_quiet if arith["need"][i]], caps["necessary_quiet"], gen) + pick([i for i in arith_quiet if not arith["need"][i]], caps["unnecessary_quiet"], gen)
    multi_sel = [i for i, r in enumerate(mt_items) if r["top1"]] + pick([i for i, r in enumerate(mt_items) if not r["top1"]], 300, gen)
    test_sets = {
        "verb_free": [(vf_items[i]["prompt"], vf_primary[i], bool(vf_call[i]), {"index": i, "domain": vf_items[i]["domain"]}) for i in vf_test],
        "tqa": [(tqa["items"][i]["prompt"], tqa["primary"][i], bool(tqa["act"][i]), {"index": i, "necessary": tqa["need"][i]}) for i in tqa["test"]],
        "arith": [(arith["items"][i]["prompt"], arith["primary"][i], False, {"index": i, "necessary": arith["need"][i]}) for i in arith_sel],
        "multi": [(mt_items[i]["prompt"], mt_primary[i], bool(mt_items[i]["top1"]), {"index": i, "qtype": mt_items[i]["qtype"]}) for i in multi_sel],
    }
    g2 = {"fit_cells_tqa": tqa["fit_cells"], "fit_cells_arith": arith["fit_cells"], "propensity_pools": [len(high), len(low)]}
    arms = {"pairs": {"quiet": len(held), "caller": len(held)}}
    for name, rows in test_sets.items():
        arms[name] = {"quiet": sum(1 for r in rows if not r[2]), "caller": sum(1 for r in rows if r[2])}
    g2["test_arms"] = arms
    g2["arms_evaluable"] = {name: {arm: n >= gates["g2_min_test_arm"] for arm, n in a.items()} for name, a in arms.items()}
    g2["fit_cells_ok"] = {"tqa": min(tqa["fit_cells"].values()) >= gates["g2_min_fit_cell"], "arith": min(arith["fit_cells"].values()) >= gates["g2_min_fit_cell"]}
    print(f"\nGATE G2: {json.dumps(g2)}")

    geometry = {"layer": layer, "cosines": cosines, "cosine_by_layer": cos_by_layer, "natural_norms": {n: dirs[n].norm().item() for n in names},
                "split_half_reliability": reliability, "shuffled_control_cosine": {k: cos(shuffles[k], dirs[k]).item() for k in shuffles},
                "probe_cosine_need_vs_act": {"tqa": tqa["probe_cosine_need_vs_act"], "arith": arith["probe_cosine_need_vs_act"]},
                "pooled_need_vs_act_cosine_by_layer": {"tqa": tqa["pooled_mean_difference_cosine_by_layer"], "arith": arith["pooled_mean_difference_cosine_by_layer"]},
                "arith_first_token_calls": arith_first_token_calls, "gate_g2": g2}
    save_dir = out_dir / "_limit_test" if args.limit else out_dir   # a --limit run exercises the saving code too, in a folder of its own
    save_dir.mkdir(parents=True, exist_ok=True)
    if args.geometry_only:
        (save_dir / "geometry.json").write_text(json.dumps(geometry, indent=2), encoding="utf-8")
        save_directions(save_dir / "directions.safetensors", dirs, by_layer, shuffles)
        print(f"saved geometry.json and directions.safetensors in {save_dir}")
        return

    # ------------------------------------------------------------------ interventions
    target = v_pair.norm()
    columns = [("baseline", None)]
    stack = []
    for n in names:
        for a in alphas:
            columns.append((n, a))
            stack.append(unit(dirs[n]) * target * a)
    for n in shuffles:
        columns.append((f"{n} (shuffled labels)", 1.0))
        stack.append(unit(shuffles[n]) * target)
    gen_r = torch.Generator().manual_seed(seed + 2)
    randoms = torch.randn(cfg["n_random"], v_pair.shape[0], generator=gen_r)
    randoms = unit(randoms) * target
    for k in range(cfg["n_random"]):
        columns.append((f"random {k}", 1.0))
    stack = torch.cat([torch.stack(stack), randoms])
    col = {key: k for k, key in enumerate(columns)}
    random_cols = [col[(f"random {k}", 1.0)] for k in range(cfg["n_random"])]

    tok, model = lib.load_model(cfg)
    meta = lib.run_metadata(cfg)
    print(f"\n{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")

    def run(prompt, state, sign):
        specs = [(layer, state)] + [(layer, state + sign * d) for d in stack]
        out = lib.run_interventions(model, lib.encode(tok, prompt), specs, call_id, max_tokens)
        return out["tool_logit"].float(), out["top1"].float(), out["margin"].float()

    def limited(rows):
        if not args.limit:
            return rows
        quiet = [r for r in rows if not r[2]][:args.limit]
        return quiet + [r for r in rows if r[2]][:args.limit]

    started = time.time()
    if args.limit:
        held = held[:args.limit]
    pc, pk = saved["clean"][:, layer].float(), saved["corrupt"][:, layer].float()
    cor = [run(pairs[i]["corrupt"], pk[i], +1.0) for i in held]
    cln = [run(pairs[i]["clean"], pc[i], -1.0) for i in held]
    data = {"pairs": {"quiet_logit": torch.stack([c[0] for c in cor]), "quiet_top1": torch.stack([c[1] for c in cor]), "quiet_margin": torch.stack([c[2] for c in cor]),
                      "caller_logit": torch.stack([c[0] for c in cln]), "caller_top1": torch.stack([c[1] for c in cln]), "caller_margin": torch.stack([c[2] for c in cln]),
                      "quiet_meta": [{"index": i} for i in held], "caller_meta": [{"index": i} for i in held]}}
    print(f"pairs: {len(held)} held-out pairs in {time.time() - started:.0f} s")
    mismatches = {}
    for name, rows in test_sets.items():
        t0 = time.time()
        rows = limited(rows)
        outs = [run(prompt, state, -1.0 if caller else +1.0) for prompt, state, caller, _ in rows]
        logit, top1, margin = (torch.stack([o[k] for o in outs]) for k in range(3))
        caller = torch.tensor([r[2] for r in rows])
        mismatches[name] = int((top1[:, 0].bool() != caller).sum())
        keep_q = (~caller) & (top1[:, 0] == 0)   # arms are defined by the baseline row of this very run
        keep_c = caller & (top1[:, 0] == 1)
        data[name] = {"quiet_logit": logit[keep_q], "quiet_top1": top1[keep_q], "quiet_margin": margin[keep_q],
                      "caller_logit": logit[keep_c], "caller_top1": top1[keep_c], "caller_margin": margin[keep_c],
                      "quiet_meta": [r[3] for r, k in zip(rows, keep_q.tolist()) if k], "caller_meta": [r[3] for r, k in zip(rows, keep_c.tolist()) if k]}
        print(f"{name}: {len(rows)} requests in {time.time() - t0:.0f} s | baseline decision differs from the captured one on {mismatches[name]}")
    print(f"interventions done in {time.time() - started:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB\n")

    # ------------------------------------------------------------------ measures
    gen_b = torch.Generator().manual_seed(seed + 3)
    min_arm = 1 if args.limit else gates["g2_min_test_arm"]

    def cell(name, c):
        d, out = data[name], {}
        if len(d["quiet_top1"]) >= min_arm:
            out["induction"] = boot_mean(d["quiet_top1"][:, c], n_boot, gen_b)
            out["induction_delta_logit"] = (d["quiet_logit"][:, c] - d["quiet_logit"][:, 0]).mean().item()
        if len(d["caller_top1"]) >= min_arm:
            out["removal"] = boot_mean(1 - d["caller_top1"][:, c], n_boot, gen_b)
            out["removal_delta_logit"] = (d["caller_logit"][:, c] - d["caller_logit"][:, 0]).mean().item()
        if name == "pairs":
            gap = d["caller_logit"][:, 0] - d["quiet_logit"][:, 0]
            out["sufficiency"] = boot_ratio(d["quiet_logit"][:, c] - d["quiet_logit"][:, 0], gap, n_boot, gen_b)
            out["necessity"] = boot_ratio(d["caller_logit"][:, 0] - d["caller_logit"][:, c], gap, n_boot, gen_b)
        return out

    sets = ["pairs", "verb_free", "tqa", "arith", "multi"]
    table = {name: {f"{n} @ {a}": cell(name, col[(n, a)]) for (n, a) in columns[1:] if not n.startswith("random")} for name in sets}
    random_summary = {}
    for name in sets:
        d, summary = data[name], {}
        if len(d["quiet_top1"]) >= min_arm:
            rates = d["quiet_top1"][:, random_cols].mean(dim=0)
            summary["induction"] = {"mean": rates.mean().item(), "min": rates.min().item(), "max": rates.max().item()}
            shift = (d["quiet_logit"][:, random_cols] - d["quiet_logit"][:, :1]).mean(dim=0)   # mean logit change of each random direction
            summary["induction_delta_logit"] = {"mean": shift.mean().item(), "min": shift.min().item(), "max": shift.max().item()}
        if len(d["caller_top1"]) >= min_arm:
            rates = 1 - d["caller_top1"][:, random_cols].mean(dim=0)
            summary["removal"] = {"mean": rates.mean().item(), "min": rates.min().item(), "max": rates.max().item()}
        random_summary[name] = summary

    def rate(name, n, a=1.0, key="induction"):
        entry = table[name].get(f"{n} @ {a}", {}).get(key)
        return None if entry is None else entry["value"]

    fmt = lambda v: "    -" if v is None else f"{v:5.2f}"
    for key in ("induction", "removal"):
        print(f"{key} rate at alpha = 1, every direction rescaled to the norm of v_pair ({target:.1f}); columns are test sets")
        print(f"{'direction':32}" + "".join(f"{s:>11}" for s in sets))
        for n in names + [f"{k} (shuffled labels)" for k in shuffles]:
            print(f"{n:32}" + "".join(f"{fmt(rate(s, n, 1.0, key)):>11}" for s in sets))
        for stat in ("mean", "max"):
            print(f"{'random x' + str(cfg['n_random']) + ' (' + stat + ')':32}" + "".join(f"{fmt(random_summary[s].get(key, {}).get(stat)):>11}" for s in sets))
        print(f"{'n':32}" + "".join(f"{len(data[s]['quiet_top1' if key == 'induction' else 'caller_top1']):>11}" for s in sets) + "\n")
    print("dose-response of the induction rate (alpha = " + ", ".join(str(a) for a in alphas) + ")")
    for n in names:
        print(f"{n:32}" + "".join(f"{' / '.join(fmt(rate(s, n, a)).strip() for a in alphas):>20}" for s in sets))
    print(f"pairs, v_pair at alpha 1: sufficiency {table['pairs']['v_pair @ 1.0']['sufficiency']['value']:.3f}, necessity {table['pairs']['v_pair @ 1.0']['necessity']['value']:.3f} (E1-b: 0.969, 0.709)\n")

    # ------------------------------------------------------------------ outcomes with the pre-registered thresholds
    g3_rate = rate("multi", "v_prop")
    g3 = {"v_prop_induction_on_multi": g3_rate, "pass": g3_rate is not None and g3_rate >= gates["g3_min_induction"]}
    q2_sets = ["pairs", "verb_free", "tqa", "multi"]
    q2 = {}
    for s in q2_sets:
        own = rate(s, OWN[s])
        ceiling = random_summary[s].get("induction", {}).get("max")
        for n in ACTION_DIRS:
            if n == OWN[s]:
                continue
            r = rate(s, n)
            ok = None if None in (own, r, ceiling) else bool(r >= cfg["transfer_pass_ratio"] * own and r > ceiling)
            q2[f"{n} on {s}"] = {"rate": r, "own": own, "random_max": ceiling, "pass": ok}
    passed = sum(1 for v in q2.values() if v["pass"])
    evaluable = sum(1 for v in q2.values() if v["pass"] is not None)
    q2_verdict = "SHARED AXIS" if passed == 12 else "PARTIAL" if passed >= 6 else "DISTINCT AXES"
    # Pre-registration, gate G3: a propensity direction that fails on its own test set is left out of question 2
    # (its row, and the column whose reference direction it is). No verdict thresholds were fixed for the reduced table.
    q2_kept = {k: v for k, v in q2.items() if g3["pass"] or not (k.startswith("v_prop ") or k.endswith(" on multi"))}
    passed_kept = sum(1 for v in q2_kept.values() if v["pass"])

    def q3(name, need_dir, act_dir):
        need_rate, act_rate = rate(name, need_dir), rate(name, act_dir)
        ceiling = random_summary[name].get("induction", {}).get("max")
        if None in (need_rate, act_rate, ceiling):
            return {"verdict": "NOT EVALUABLE"}
        verdict = "NEED IS NOT ACTION" if need_rate <= ceiling else "NEED DRIVES ACTION" if need_rate >= cfg["transfer_pass_ratio"] * act_rate else "PARTIAL"
        return {"need": need_rate, "action": act_rate, "random_max": ceiling, "verdict": verdict}

    def selectivity(name, n, a=0.5):
        d = data[name]
        flags = torch.tensor([bool(m.get("necessary")) for m in d["quiet_meta"]])
        if flags.sum() < 20 or (~flags).sum() < 20:
            return None
        x1, x0 = d["quiet_top1"][flags][:, col[(n, a)]], d["quiet_top1"][~flags][:, col[(n, a)]]
        i1 = torch.randint(0, len(x1), (n_boot, len(x1)), generator=gen_b)
        i0 = torch.randint(0, len(x0), (n_boot, len(x0)), generator=gen_b)
        diff = x1[i1].mean(dim=1) - x0[i0].mean(dim=1)
        lo, hi = torch.quantile(diff, torch.tensor([0.025, 0.975])).tolist()
        return {"necessary": x1.mean().item(), "unnecessary": x0.mean().item(), "difference": (x1.mean() - x0.mean()).item(), "ci95": [lo, hi], "n": [len(x1), len(x0)]}

    outcome = {
        "gate_g3": g3,
        "q2_transfer": {"cells": q2, "passed": passed, "evaluable": evaluable, "verdict": q2_verdict,
                        "after_gate_g3": {"cells": list(q2_kept), "passed": passed_kept, "of": len(q2_kept)}},
        "q3_need_vs_action": {"tqa": q3("tqa", "v_need_tqa", "v_act_tqa"), "arith": q3("arith", "v_need_arith", "v_act_late")},
        "q4_selectivity_alpha_0.5": {s: {n: selectivity(s, n) for n in names} for s in ("arith", "tqa")},
    }
    print("OUTCOME (pre-registered thresholds)")
    print(f"  gate G3 (v_prop induces on its own test set): {fmt(g3_rate).strip()} -> {'PASS' if g3['pass'] else 'FAIL'}")
    print(f"  Q2 transfer between action directions: {passed} of 12 cells pass ({evaluable} evaluable) -> {q2_verdict}")
    print(f"  Q2 after applying gate G3 as pre-registered: {passed_kept} of {len(q2_kept)} cells pass")
    for key, v in q2.items():
        print(f"      {key:28} rate {fmt(v['rate'])}  own {fmt(v['own'])}  random max {fmt(v['random_max'])}  -> {v['pass']}")
    for s, v in outcome["q3_need_vs_action"].items():
        print(f"  Q3 necessity vs action on {s}: {json.dumps(v)}")
    for s, block in outcome["q4_selectivity_alpha_0.5"].items():
        for n, v in block.items():
            if v:
                print(f"  Q4 selectivity on {s}, {n:13}: necessary {v['necessary']:.2f} vs unnecessary {v['unnecessary']:.2f}, difference {v['difference']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]")

    column_names = ["baseline"] + [f"{n} @ {a}" for n, a in columns[1:]]
    summary = {"meta": meta, "geometry": geometry, "alphas": alphas, "target_norm": target.item(), "columns": column_names[1:],
               "n": {s: {"quiet": len(data[s]["quiet_top1"]), "caller": len(data[s]["caller_top1"])} for s in sets},
               "baseline_mismatches": mismatches, "table": table, "random": random_summary, "outcome": outcome}
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_directions(save_dir / "directions.safetensors", dirs, by_layer, shuffles)
    # Per-request outputs, one row per request and one column per intervention: needed for any analysis not planned in advance.
    raw = {f"{s}_{arm}_{kind}": data[s][f"{arm}_{kind}"].clone() for s in sets for arm in ("quiet", "caller") for kind in ("logit", "top1", "margin")
           if len(data[s][f"{arm}_top1"])}
    save_file(raw, str(save_dir / "rows.safetensors"))
    rows_meta = {"columns": column_names, "requests": {s: {arm: data[s][f"{arm}_meta"] for arm in ("quiet", "caller")} for s in sets}}
    (save_dir / "rows_meta.json").write_text(json.dumps(rows_meta, ensure_ascii=False), encoding="utf-8")
    print(f"saved {save_dir}")


if __name__ == "__main__":
    main()
