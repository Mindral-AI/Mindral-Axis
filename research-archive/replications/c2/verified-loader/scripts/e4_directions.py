"""E4 (reduced T1): are call directions extracted in different ways the same direction?

Four directions, all on the block input of one layer at the decision position:
  v_pair        mean difference on verb pairs (Gong et al.), fitted in E1-b
  v_nat         mean difference between verb-free requests the model calls on
                and those it does not, within each domain, averaged over domains
  w_probe_pair  weight direction of a linear probe (logistic regression) trained
                to tell clean from corrupt verb-pair states
  w_probe_nat   same probe trained on calls vs non-calls of verb-free requests

Three questions: (a) how similar are they (cosine)? (b) does each one move the
decision on the OTHER dataset? (c) if a vector is split into the part parallel
to another direction and the orthogonal rest, which part carries the effect?

A probe direction says where the two classes can be told apart; a mean
difference says how the average state moves. They need not coincide, and only
an intervention tells which one the model actually uses.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e4_directions.py --config configs\\e4_qwen3_4b_directions.yaml
"""

import argparse
import json
import time

import torch
from safetensors.torch import load_file, save_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import tc_lib as lib
from e1_vector import boot_mean, boot_ratio


def unit(x):
    return x / x.norm()


def fit_probe(x0, x1, scale, c):
    """Logistic regression between two sets of states; returns the unit weight direction (pointing to class 1)."""
    x = torch.cat([x0, x1]).numpy() / scale
    y = [0] * len(x0) + [1] * len(x1)
    clf = LogisticRegression(C=c, max_iter=5000).fit(x, y)
    return clf, unit(torch.tensor(clf.coef_[0], dtype=torch.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=0, help="evaluate on N held-out pairs and N test requests per domain (timing test, nothing is saved)")
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    call_id, layer, max_tokens = cfg["call_token_id"], cfg["layer"], cfg["max_tokens_per_forward"]
    gen = torch.Generator().manual_seed(cfg["seed"])
    n_boot = cfg["n_bootstrap"]

    # ---------------------------------------------------------------- verb pairs (states saved by e1_gate.py)
    gate_dir = lib.ROOT / cfg["gate"]["output_dir"]
    gate_rows = [json.loads(line) for line in (gate_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    saved = load_file(str(gate_dir / "states.safetensors"))
    pc, pk = saved["clean"][:, layer], saved["corrupt"][:, layer]  # [pairs, hidden]
    pairs = lib.load_pairs(cfg)
    train = [i for i, r in enumerate(gate_rows) if r["split"] == "train" and r["admitted"]]
    held = [i for i, r in enumerate(gate_rows) if r["split"] == "heldout" and r["admitted"]]

    # ---------------------------------------------------------------- verb-free requests: split, then capture states
    requests = [json.loads(line) for line in (lib.ROOT / cfg["requests_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    train_sources = {gate_row_src for gate_row_src in (
        json.loads(line)["source_filename"]
        for line in (lib.ROOT / cfg["pair_root"] / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["split"] == "train")}
    cells = {}
    for i, r in enumerate(requests):
        cells.setdefault((r["domain"], r["pattern"]), []).append(i)
    fit_idx, test_idx = [], []
    for key in sorted(cells):
        order = [cells[key][j] for j in torch.randperm(len(cells[key]), generator=gen).tolist()]
        fit_idx += order[: len(order) // 2]
        test_idx += order[len(order) // 2:]
    test_idx = [i for i in test_idx if requests[i]["source_id"] not in train_sources]

    tok, model = lib.load_model(cfg)
    meta = lib.run_metadata(cfg)
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")

    started = time.time()
    vf_state = torch.empty(len(requests), pc.shape[1])
    vf_call = torch.zeros(len(requests), dtype=torch.bool)
    for i, r in enumerate(requests):
        logits, st = lib.forward_last(model, lib.encode(tok, r["prompt"]), capture_layers=[layer])
        vf_state[i] = st[layer][0]
        vf_call[i] = lib.scores(logits, call_id)["top1"][0]
    print(f"captured {len(requests)} verb-free states in {time.time() - started:.0f} s | native calls {int(vf_call.sum())} | "
          f"fit {len(fit_idx)} ({int(vf_call[fit_idx].sum())} calls), test {len(test_idx)} ({int(vf_call[test_idx].sum())} calls)")

    # ---------------------------------------------------------------- directions
    v_pair = load_file(str(lib.ROOT / cfg["vector_path"]))["vector_primary"]
    recomputed = (pc[train] - pk[train]).mean(dim=0)
    print(f"v_pair: norm {v_pair.norm():.2f} | cosine with the vector recomputed from saved states {torch.dot(unit(v_pair), unit(recomputed)):.4f}")

    domain = [r["domain"] for r in requests]
    per_domain = []
    for d in sorted(cfg["domains"]):
        idx = [i for i in fit_idx if domain[i] == d]
        yes = [i for i in idx if vf_call[i]]
        no = [i for i in idx if not vf_call[i]]
        per_domain.append(vf_state[yes].mean(dim=0) - vf_state[no].mean(dim=0))
        print(f"  v_nat, domain {d}: {len(yes)} calls vs {len(no)} non-calls, |diff| = {per_domain[-1].norm():.2f}, cosine with v_pair {torch.dot(unit(per_domain[-1]), unit(v_pair)):+.3f}")
    v_nat = torch.stack(per_domain).mean(dim=0)
    fit_yes = [i for i in fit_idx if vf_call[i]]
    fit_no = [i for i in fit_idx if not vf_call[i]]
    v_nat_pooled = vf_state[fit_yes].mean(dim=0) - vf_state[fit_no].mean(dim=0)

    scale = pc[train].norm(dim=-1).mean().item()
    clf_pair, w_pair = fit_probe(pk[train], pc[train], scale, cfg["probe_C"])
    clf_nat, w_nat = fit_probe(vf_state[fit_no], vf_state[fit_yes], scale, cfg["probe_C"])
    probe_pair_nat = torch.dot(recomputed, w_pair) * w_pair   # natural scale: class-mean gap along the probe
    probe_nat_nat = torch.dot(v_nat, w_nat) * w_nat
    x_held = torch.cat([pk[held], pc[held]]).numpy() / scale
    y_held = [0] * len(held) + [1] * len(held)
    x_test = vf_state[test_idx].numpy() / scale
    y_test = vf_call[test_idx].int().tolist()
    probes = {
        "probe_pair": {"heldout_pairs_accuracy": clf_pair.score(x_held, y_held),
                       "verb_free_test_auroc": roc_auc_score(y_test, clf_pair.decision_function(x_test)),
                       "verb_free_test_accuracy": clf_pair.score(x_test, y_test)},
        "probe_nat": {"verb_free_test_accuracy": clf_nat.score(x_test, y_test),
                      "verb_free_test_auroc": roc_auc_score(y_test, clf_nat.decision_function(x_test)),
                      "heldout_pairs_accuracy": clf_nat.score(x_held, y_held)},
    }
    print(f"probes: {json.dumps(probes)}")

    main_dirs = {"v_pair": v_pair, "v_nat": v_nat, "w_probe_pair": w_pair, "w_probe_nat": w_nat}
    names = list(main_dirs)
    cosines = {a: {b: torch.dot(unit(main_dirs[a]), unit(main_dirs[b])).item() for b in names} for a in names}
    print("\ncosine matrix")
    print(" " * 14 + "".join(f"{n:>14}" for n in names))
    for a in names:
        print(f"{a:14}" + "".join(f"{cosines[a][b]:14.3f}" for b in names))
    print(f"v_nat domain-balanced vs pooled: cosine {torch.dot(unit(v_nat), unit(v_nat_pooled)):.3f} | |v_nat| = {v_nat.norm():.2f}, |v_nat pooled| = {v_nat_pooled.norm():.2f}\n")

    target = v_pair.norm()
    u_pair, u_nat = unit(v_pair), unit(v_nat)
    randoms = torch.randn(cfg["n_random"], v_pair.shape[0], generator=gen)
    randoms = randoms / randoms.norm(dim=1, keepdim=True) * target
    tested = {
        "v_pair": v_pair,
        "v_nat (natural norm)": v_nat,
        "v_nat (norm of v_pair)": u_nat * target,
        "w_probe_pair (natural)": probe_pair_nat,
        "w_probe_pair (norm of v_pair)": w_pair * target,
        "w_probe_nat (natural)": probe_nat_nat,
        "w_probe_nat (norm of v_pair)": w_nat * target,
        "v_pair, part parallel to v_nat": torch.dot(v_pair, u_nat) * u_nat,
        "v_pair, rest orthogonal to v_nat": v_pair - torch.dot(v_pair, u_nat) * u_nat,
        "v_nat, part parallel to v_pair": torch.dot(v_nat, u_pair) * u_pair,
        "v_nat, rest orthogonal to v_pair": v_nat - torch.dot(v_nat, u_pair) * u_pair,
    }
    labels = list(tested)
    stack = torch.cat([torch.stack([tested[k] for k in labels]), randoms])  # [directions, hidden]
    n_named = len(labels)

    # ---------------------------------------------------------------- interventions
    if args.limit:
        held = held[:args.limit]
        seen, kept = {}, []
        for i in test_idx:
            seen[domain[i]] = seen.get(domain[i], 0) + 1
            if seen[domain[i]] <= args.limit:
                kept.append(i)
        test_idx = kept
    started = time.time()
    cor, cln = [], []
    for i in held:
        specs = [(layer, pk[i])] + [(layer, pk[i] + d) for d in stack]
        cor.append(lib.run_interventions(model, lib.encode(tok, pairs[i]["corrupt"]), specs, call_id, max_tokens))
        specs = [(layer, pc[i])] + [(layer, pc[i] - d) for d in stack]
        cln.append(lib.run_interventions(model, lib.encode(tok, pairs[i]["clean"]), specs, call_id, max_tokens))
    cor = {k: torch.stack([c[k] for c in cor]).float() for k in ("tool_logit", "top1")}
    cln = {k: torch.stack([c[k] for c in cln]).float() for k in ("tool_logit", "top1")}
    vf = []
    for i in test_idx:
        sign = -1.0 if vf_call[i] else 1.0
        specs = [(layer, vf_state[i])] + [(layer, vf_state[i] + sign * d) for d in stack]
        vf.append(lib.run_interventions(model, lib.encode(tok, requests[i]["prompt"]), specs, call_id, max_tokens))
    vf = {k: torch.stack([c[k] for c in vf]).float() for k in ("tool_logit", "top1")}
    print(f"interventions: {len(held)} held-out pairs and {len(test_idx)} verb-free test requests in {time.time() - started:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB\n")

    caller = vf_call[test_idx]
    quiet = ~caller
    if caller.sum() == 0 or quiet.sum() == 0:
        raise SystemExit("the verb-free test sample has an empty arm: use a larger --limit")
    gap = cln["tool_logit"][:, 0] - cor["tool_logit"][:, 0]

    def measure(col):
        return {
            "pairs_sufficiency": boot_ratio(cor["tool_logit"][:, col] - cor["tool_logit"][:, 0], gap, n_boot, gen),
            "pairs_necessity": boot_ratio(cln["tool_logit"][:, 0] - cln["tool_logit"][:, col], gap, n_boot, gen),
            "pairs_add_top1": cor["top1"][:, col].mean().item(),
            "pairs_remove_top1": cln["top1"][:, col].mean().item(),
            "pairs_add_delta_logit": (cor["tool_logit"][:, col] - cor["tool_logit"][:, 0]).mean().item(),
            "vf_induction_rate": boot_mean(vf["top1"][quiet][:, col], n_boot, gen),
            "vf_induction_delta_logit": boot_mean(vf["tool_logit"][quiet][:, col] - vf["tool_logit"][quiet][:, 0], n_boot, gen),
            "vf_removal_rate": boot_mean(1 - vf["top1"][caller][:, col], n_boot, gen),
            "vf_removal_delta_logit": boot_mean(vf["tool_logit"][caller][:, col] - vf["tool_logit"][caller][:, 0], n_boot, gen),
        }

    results = {}
    print(f"{'direction':34} {'norm':>6} {'cos v_pair':>10} {'cos v_nat':>9} | {'suff':>6} {'necc':>6} {'add':>5} {'rem':>5} | {'induce':>6} {'dlogit':>7} {'remove':>6} {'dlogit':>7}")
    for k, name in enumerate(labels):
        m = measure(1 + k)
        d = tested[name]
        m.update({"norm": d.norm().item(), "cos_v_pair": torch.dot(unit(d), u_pair).item(), "cos_v_nat": torch.dot(unit(d), u_nat).item()})
        results[name] = m
        print(f"{name:34} {m['norm']:6.1f} {m['cos_v_pair']:10.3f} {m['cos_v_nat']:9.3f} | {m['pairs_sufficiency']['value']:6.3f} {m['pairs_necessity']['value']:6.3f} "
              f"{m['pairs_add_top1']:5.2f} {m['pairs_remove_top1']:5.2f} | {m['vf_induction_rate']['value']:6.3f} {m['vf_induction_delta_logit']['value']:+7.2f} "
              f"{m['vf_removal_rate']['value']:6.3f} {m['vf_removal_delta_logit']['value']:+7.2f}")
    rnd = [measure(1 + n_named + k) for k in range(cfg["n_random"])]

    def spread(key, sub=None):
        vals = [(r[key]["value"] if isinstance(r[key], dict) else r[key]) for r in rnd]
        return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}

    results["random (norm of v_pair)"] = {key: spread(key) for key in ("pairs_sufficiency", "pairs_necessity", "pairs_add_top1", "pairs_remove_top1",
                                                                         "vf_induction_rate", "vf_induction_delta_logit", "vf_removal_rate", "vf_removal_delta_logit")}
    r = results["random (norm of v_pair)"]
    print(f"{'random x' + str(cfg['n_random']) + ' (mean)':34} {target:6.1f} {'':>10} {'':>9} | {r['pairs_sufficiency']['mean']:6.3f} {r['pairs_necessity']['mean']:6.3f} "
          f"{r['pairs_add_top1']['mean']:5.2f} {r['pairs_remove_top1']['mean']:5.2f} | {r['vf_induction_rate']['mean']:6.3f} {r['vf_induction_delta_logit']['mean']:+7.2f} "
          f"{r['vf_removal_rate']['mean']:6.3f} {r['vf_removal_delta_logit']['mean']:+7.2f}")
    print(f"{'random (max of each column)':34} {'':>6} {'':>10} {'':>9} | {r['pairs_sufficiency']['max']:6.3f} {r['pairs_necessity']['max']:6.3f} "
          f"{r['pairs_add_top1']['max']:5.2f} {'':>5} | {r['vf_induction_rate']['max']:6.3f} {r['vf_induction_delta_logit']['max']:+7.2f} {r['vf_removal_rate']['max']:6.3f}")

    # ---------------------------------------------------------------- outcomes with the pre-registered thresholds
    suff_pair = results["v_pair"]["pairs_sufficiency"]["value"]
    suff_nat_matched = results["v_nat (norm of v_pair)"]["pairs_sufficiency"]["value"]
    ind_pair = results["v_pair"]["vf_induction_rate"]["value"]
    ind_nat_matched = results["v_nat (norm of v_pair)"]["vf_induction_rate"]["value"]
    interchangeable = suff_nat_matched >= 0.5 * suff_pair and ind_pair >= 0.5 * ind_nat_matched

    def decomposition(full, par, orth, key):
        base = results[full][key]["value"] if isinstance(results[full][key], dict) else results[full][key]
        get = lambda n: (results[n][key]["value"] if isinstance(results[n][key], dict) else results[n][key])
        share_par, share_orth = get(par) / base, get(orth) / base
        verdict = "shared axis" if share_par >= 0.6 and share_orth <= 0.3 else "distinct axes" if share_orth >= 0.6 else "mixed"
        return {"share_parallel": share_par, "share_orthogonal": share_orth, "verdict": verdict}

    outcome = {
        "interchangeable": bool(interchangeable),
        "inputs": {"suff_v_pair": suff_pair, "suff_v_nat_matched": suff_nat_matched, "induction_v_pair": ind_pair, "induction_v_nat_matched": ind_nat_matched},
        "decomposition_v_pair_on_pairs": decomposition("v_pair", "v_pair, part parallel to v_nat", "v_pair, rest orthogonal to v_nat", "pairs_add_delta_logit"),
        "decomposition_v_nat_on_verb_free": decomposition("v_nat (natural norm)", "v_nat, part parallel to v_pair", "v_nat, rest orthogonal to v_pair", "vf_induction_delta_logit"),
    }
    print(f"\nOUTCOME (pre-registered thresholds)")
    print(f"  interchangeable: {str(interchangeable).upper()} (v_nat at the norm of v_pair on pairs: {suff_nat_matched:.3f} vs {suff_pair:.3f}; v_pair on verb-free: {ind_pair:.3f} vs {ind_nat_matched:.3f})")
    for key in ("decomposition_v_pair_on_pairs", "decomposition_v_nat_on_verb_free"):
        o = outcome[key]
        print(f"  {key}: parallel part {o['share_parallel']:.2f} of the full effect, orthogonal rest {o['share_orthogonal']:.2f} -> {o['verdict'].upper()}")

    if args.limit:
        print("--limit run: nothing saved")
        return
    out_dir = lib.ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"meta": meta, "layer": layer, "n_heldout_pairs": len(held), "n_verb_free_fit": len(fit_idx), "n_verb_free_test": len(test_idx),
               "n_test_callers": int(caller.sum()), "n_test_quiet": int(quiet.sum()), "cosines": cosines, "probes": probes,
               "v_nat_balanced_vs_pooled_cosine": torch.dot(unit(v_nat), unit(v_nat_pooled)).item(), "directions": results, "outcome": outcome}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_file({"v_pair": v_pair, "v_nat": v_nat, "v_nat_pooled": v_nat_pooled, "w_probe_pair": w_pair, "w_probe_nat": w_nat,
               "verb_free_states": vf_state, "verb_free_native_call": vf_call.to(torch.uint8)}, str(out_dir / "directions_and_states.safetensors"))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
