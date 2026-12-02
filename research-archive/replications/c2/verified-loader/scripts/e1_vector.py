"""E1, step 2: the tool-call vector and its causal tests.

Method of Gong et al. (arXiv 2610.09624), re-implemented:
- vector  = mean over training pairs of (clean state - corrupt state), taken at
            the decision position, on the block input of one layer;
- sufficiency: ADD the vector to "corrupt" prompts (which do not call);
- necessity:   SUBTRACT it from "clean" prompts (which do call).
Both are reported as the change of the call-token logit divided by the
clean-minus-corrupt gap: 1.0 means "the whole gap", 0 means "no effect".

Controls: random directions of equal norm, a label-shuffled vector of equal
norm, a no-op patch (alpha = 0) and a dose-response curve.

Needs the output of e1_gate.py. Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e1_vector.py --config configs\\e1_qwen3_4b.yaml
"""

import argparse
import json
import sys
import time

import torch
from safetensors.torch import load_file, save_file

import tc_lib as lib


def boot_ratio(num, den, n_boot, gen):
    """Point estimate and 95% bootstrap interval of mean(num) / mean(den), resampling pairs."""
    n = num.shape[0]
    idx = torch.randint(0, n, (n_boot, n), generator=gen)
    ratios = num[idx].mean(dim=1) / den[idx].mean(dim=1)
    lo, hi = torch.quantile(ratios, torch.tensor([0.025, 0.975])).tolist()
    return {"value": (num.mean() / den.mean()).item(), "ci95": [lo, hi]}


def boot_mean(values, n_boot, gen):
    values = values.float()
    n = values.shape[0]
    idx = torch.randint(0, n, (n_boot, n), generator=gen)
    means = values[idx].mean(dim=1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975])).tolist()
    return {"value": values.mean().item(), "ci95": [lo, hi]}


def nnsight_cross_check(model, tok, pairs, states, indices, layer, vector, call_id):
    """Second, independent implementation of the 'add' intervention, with nnsight.

    The block input of layer L is the output of layer L-1, so we overwrite that.
    """
    from nnsight import NNsight

    nn = NNsight(model)
    diffs = []
    for i in indices:
        ids = lib.encode(tok, pairs[i]["corrupt"])
        new_state = states["corrupt"][i, layer] + vector
        ours = lib.run_interventions(model, ids, [(layer, new_state)], call_id)["tool_logit"][0].item()
        with torch.inference_mode(), nn.trace(ids):
            out = nn.model.layers[layer - 1].output
            hidden = (out[0] if isinstance(out, (tuple, list)) else out).clone()
            hidden[:, -1, :] = new_state.to(device=hidden.device, dtype=hidden.dtype)
            nn.model.layers[layer - 1].output = (hidden,) + tuple(out[1:]) if isinstance(out, (tuple, list)) else hidden
            logits = nn.lm_head.output.save()
        theirs = logits[0, -1].float()[call_id].item()
        diffs.append(abs(ours - theirs))
    return diffs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--exploratory", action="store_true", help="run even if the behavioural gate failed; outputs are labelled exploratory")
    parser.add_argument("--limit", type=int, default=0, help="use only N validation and N held-out pairs (timing test, nothing is saved)")
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    vec = cfg["vector"]
    call_id = cfg["call_token_id"]
    gate_dir = lib.ROOT / cfg["gate"]["output_dir"]
    gate_summary = json.loads((gate_dir / "summary.json").read_text(encoding="utf-8"))
    if not gate_summary["gate_passed"] and not args.exploratory:
        sys.exit("The behavioural gate failed for this model: no confirmatory analysis (see research-log.md).")

    rows = [json.loads(line) for line in (gate_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    states = load_file(str(gate_dir / "states.safetensors"))  # clean / corrupt: [pairs, layers, hidden], float32
    pairs = lib.load_pairs(cfg)
    if [p["sample_id"] for p in pairs] != [r["sample_id"] for r in rows]:
        sys.exit("gate output and dataset are not aligned")

    tok, model = lib.load_model(cfg)
    meta = lib.run_metadata(cfg)
    meta["analysis"] = "exploratory (gate failed)" if not gate_summary["gate_passed"] else "confirmatory"
    n_layers = model.config.num_hidden_layers
    layers = list(range(n_layers))
    max_tokens = vec["max_tokens_per_forward"]
    gen = torch.Generator().manual_seed(cfg["seed"])
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']} | {meta['analysis']}")

    train = [i for i, r in enumerate(rows) if r["split"] == "train" and r["admitted"]]
    held = [i for i, r in enumerate(rows) if r["split"] == "heldout" and r["admitted"]]
    order = torch.randperm(len(train), generator=gen).tolist()
    n_fit = round(len(train) * vec["fit_fraction"])
    fit = [train[j] for j in order[:n_fit]]
    val = [train[j] for j in order[n_fit:]]
    if args.limit:
        val, held = val[:args.limit], held[:args.limit]
    print(f"admitted pairs: train {len(train)} (fit {len(fit)}, validation {len(val)}), held-out {len(held)}\n")

    diff = states["clean"] - states["corrupt"]  # [pairs, layers, hidden]

    # ---------------------------------------------------------------- layer sweep (train only)
    v_fit = diff[fit].mean(dim=0)  # [layers, hidden]
    started = time.time()
    base_cor, base_cln, add, rem = [], [], [], []
    add_top1, rem_top1, patch_top1 = [], [], []
    for i in val:
        ids = lib.encode(tok, pairs[i]["corrupt"])
        specs = [(0, states["corrupt"][i, 0])]                                  # no-op row = baseline
        specs += [(L, states["corrupt"][i, L] + v_fit[L]) for L in layers]      # add the vector
        specs += [(L, states["clean"][i, L]) for L in layers]                   # patch in the clean state
        s = lib.run_interventions(model, ids, specs, call_id, max_tokens)
        base_cor.append(s["tool_logit"][0])
        add.append(s["tool_logit"][1:1 + n_layers])
        add_top1.append(s["top1"][1:1 + n_layers])
        patch_top1.append(s["top1"][1 + n_layers:])

        ids = lib.encode(tok, pairs[i]["clean"])
        specs = [(0, states["clean"][i, 0])]
        specs += [(L, states["clean"][i, L] - v_fit[L]) for L in layers]        # remove the vector
        s = lib.run_interventions(model, ids, specs, call_id, max_tokens)
        base_cln.append(s["tool_logit"][0])
        rem.append(s["tool_logit"][1:])
        rem_top1.append(s["top1"][1:])
    base_cor, base_cln = torch.stack(base_cor), torch.stack(base_cln)
    add, rem = torch.stack(add), torch.stack(rem)
    gap = (base_cln - base_cor).mean()
    suff = (add - base_cor[:, None]).mean(dim=0) / gap
    necc = (base_cln[:, None] - rem).mean(dim=0) / gap
    add_rate = torch.stack(add_top1).float().mean(dim=0)
    rem_rate = torch.stack(rem_top1).float().mean(dim=0)
    patch_rate = torch.stack(patch_top1).float().mean(dim=0)
    both = torch.minimum(suff, necc)
    selected = int(both.argmax())
    print(f"layer sweep on {len(val)} validation pairs ({time.time() - started:.0f} s), logit gap {gap:.2f}")
    print(f"{'layer':>5} {'suff':>7} {'necc':>7} {'add top1':>9} {'remove top1':>12} {'patch top1':>11} {'|v|':>8}")
    sweep = []
    for L in layers:
        sweep.append({
            "layer": L, "suff": suff[L].item(), "necc": necc[L].item(),
            "add_top1": add_rate[L].item(), "remove_top1": rem_rate[L].item(), "patch_top1": patch_rate[L].item(),
            "vector_norm": v_fit[L].norm().item(),
            "mean_state_norm": states["clean"][fit, L].norm(dim=-1).mean().item(),
        })
        print(f"{L:5d} {suff[L]:7.3f} {necc[L]:7.3f} {add_rate[L]:9.3f} {rem_rate[L]:12.3f} {patch_rate[L]:11.3f} {v_fit[L].norm():8.2f}"
              + ("   <- selected" if L == selected else ""))
    primary = vec.get("locked_layer", selected)
    print(f"\nselected on validation: layer {selected} (min(suff, necc) = {both[selected]:.3f}) | primary layer: {primary}"
          + (" (locked, from the authors)" if "locked_layer" in vec else ""))

    # ---------------------------------------------------------------- held-out evaluation at the primary layer
    v = diff[train][:, primary].mean(dim=0)
    norm = v.norm()
    randoms = torch.randn(vec["n_random"], v.shape[0], generator=gen)
    randoms = randoms / randoms.norm(dim=1, keepdim=True) * norm
    signs = (torch.randint(0, 2, (len(train),), generator=gen) * 2 - 1).float()
    shuffled_raw = (signs[:, None] * diff[train][:, primary]).mean(dim=0)
    shuffled = shuffled_raw / shuffled_raw.norm() * norm
    alphas = vec["alphas"]
    n_a, n_r = len(alphas), vec["n_random"]

    started = time.time()
    cor, cln = [], []
    for i in held:
        x = states["corrupt"][i, primary]
        specs = [(primary, x + a * v) for a in alphas]
        specs += [(primary, states["clean"][i, primary])]
        specs += [(primary, x + r) for r in randoms]
        specs += [(primary, x + shuffled)]
        cor.append(lib.run_interventions(model, lib.encode(tok, pairs[i]["corrupt"]), specs, call_id, max_tokens))

        x = states["clean"][i, primary]
        specs = [(primary, x - a * v) for a in alphas]
        specs += [(primary, x - r) for r in randoms]
        specs += [(primary, x - shuffled)]
        cln.append(lib.run_interventions(model, lib.encode(tok, pairs[i]["clean"]), specs, call_id, max_tokens))
    cor = {k: torch.stack([c[k] for c in cor]).float() for k in ("tool_logit", "log_odds", "top1")}  # [pairs, rows]
    cln = {k: torch.stack([c[k] for c in cln]).float() for k in ("tool_logit", "log_odds", "top1")}
    print(f"\nheld-out evaluation on {len(held)} pairs at layer {primary} ({time.time() - started:.0f} s), |v| = {norm:.2f}")

    a0, a1 = alphas.index(0.0), alphas.index(1.0)
    i_patch, i_rand_cor, i_shuf_cor = n_a, n_a + 1, n_a + 1 + n_r
    i_rand_cln, i_shuf_cln = n_a, n_a + n_r
    b_cor, b_cln = cor["tool_logit"][:, a0], cln["tool_logit"][:, a0]
    gap_i = b_cln - b_cor
    n_boot = vec["n_bootstrap"]

    # No-op check: alpha = 0 rewrites a state with itself; compare with the gate's unbatched run.
    gate_cor = torch.tensor([rows[i]["corrupt"]["tool_logit"] for i in held])
    gate_cln = torch.tensor([rows[i]["clean"]["tool_logit"] for i in held])
    noop = max((b_cor - gate_cor).abs().max().item(), (b_cln - gate_cln).abs().max().item())

    result = {
        "layer": primary,
        "n_heldout": len(held),
        "vector_norm": norm.item(),
        "mean_state_norm": states["clean"][held, primary].norm(dim=-1).mean().item(),
        "logit_gap": gap_i.mean().item(),
        "noop_max_abs_logit_diff_vs_gate": noop,
        "baseline_top1": {"clean": cln["top1"][:, a0].mean().item(), "corrupt": cor["top1"][:, a0].mean().item()},
        "sufficiency": boot_ratio(cor["tool_logit"][:, a1] - b_cor, gap_i, n_boot, gen),
        "necessity": boot_ratio(b_cln - cln["tool_logit"][:, a1], gap_i, n_boot, gen),
        "add_top1": boot_mean(cor["top1"][:, a1], n_boot, gen),
        "remove_top1": boot_mean(cln["top1"][:, a1], n_boot, gen),
        "patch_top1": boot_mean(cor["top1"][:, i_patch], n_boot, gen),
        "add_delta_log_odds": boot_mean(cor["log_odds"][:, a1] - cor["log_odds"][:, a0], n_boot, gen),
        "remove_delta_log_odds": boot_mean(cln["log_odds"][:, a1] - cln["log_odds"][:, a0], n_boot, gen),
        "shuffled": {
            "cosine_with_vector": torch.nn.functional.cosine_similarity(shuffled_raw, v, dim=0).item(),
            "norm_before_rescaling": shuffled_raw.norm().item(),
            "sufficiency": ((cor["tool_logit"][:, i_shuf_cor] - b_cor).mean() / gap_i.mean()).item(),
            "necessity": ((b_cln - cln["tool_logit"][:, i_shuf_cln]).mean() / gap_i.mean()).item(),
            "add_top1": cor["top1"][:, i_shuf_cor].mean().item(),
            "remove_top1": cln["top1"][:, i_shuf_cln].mean().item(),
        },
    }
    rand_suff = (cor["tool_logit"][:, i_rand_cor:i_rand_cor + n_r] - b_cor[:, None]).mean(dim=0) / gap_i.mean()
    rand_necc = (b_cln[:, None] - cln["tool_logit"][:, i_rand_cln:i_rand_cln + n_r]).mean(dim=0) / gap_i.mean()
    result["random"] = {
        "n_directions": n_r,
        "sufficiency": {"mean": rand_suff.mean().item(), "min": rand_suff.min().item(), "max": rand_suff.max().item(), "values": rand_suff.tolist()},
        "necessity": {"mean": rand_necc.mean().item(), "min": rand_necc.min().item(), "max": rand_necc.max().item(), "values": rand_necc.tolist()},
        "add_top1_max": cor["top1"][:, i_rand_cor:i_rand_cor + n_r].mean(dim=0).max().item(),
        "remove_top1_min": cln["top1"][:, i_rand_cln:i_rand_cln + n_r].mean(dim=0).min().item(),
    }
    result["dose_response"] = [
        {
            "alpha": a,
            "sufficiency": ((cor["tool_logit"][:, k] - b_cor).mean() / gap_i.mean()).item(),
            "necessity": ((b_cln - cln["tool_logit"][:, k]).mean() / gap_i.mean()).item(),
            "add_top1": cor["top1"][:, k].mean().item(),
            "remove_top1": cln["top1"][:, k].mean().item(),
            "corrupt_log_odds": cor["log_odds"][:, k].mean().item(),
            "clean_log_odds": cln["log_odds"][:, k].mean().item(),
        }
        for k, a in enumerate(alphas)
    ]

    # Outcome, with the thresholds fixed in the pre-registration.
    s, n = result["sufficiency"], result["necessity"]
    beats_random = s["ci95"][0] > result["random"]["sufficiency"]["max"] and n["ci95"][0] > result["random"]["necessity"]["max"]
    if s["value"] >= 0.5 and n["value"] >= 0.5 and beats_random and result["add_top1"]["value"] > 0.5 and result["remove_top1"]["value"] < 0.5:
        outcome = "replicated"
    elif both.max().item() < 0.25 or not beats_random:
        outcome = "clear negative"
    else:
        outcome = "partial"
    result["outcome"] = outcome

    def show(name, d, fmt="{:.3f}"):
        print(f"  {name:28} {fmt.format(d['value'])}   95% CI [{fmt.format(d['ci95'][0])}, {fmt.format(d['ci95'][1])}]")

    print(f"  baseline top-1: clean {result['baseline_top1']['clean']:.3f}, corrupt {result['baseline_top1']['corrupt']:.3f} | logit gap {result['logit_gap']:.2f}")
    print(f"  no-op check: max |logit - gate logit| = {noop:.3f} (numerical noise of batching in bf16)")
    show("sufficiency (add)", s)
    show("necessity (remove)", n)
    show("corrupt top-1 after add", result["add_top1"])
    show("clean top-1 after remove", result["remove_top1"])
    show("corrupt top-1 after patch", result["patch_top1"])
    show("delta log-odds, add", result["add_delta_log_odds"], "{:+.2f}")
    show("delta log-odds, remove", result["remove_delta_log_odds"], "{:+.2f}")
    r = result["random"]
    print(f"  random directions (n={n_r}): suff mean {r['sufficiency']['mean']:+.3f} [min {r['sufficiency']['min']:+.3f}, max {r['sufficiency']['max']:+.3f}] | "
          f"necc mean {r['necessity']['mean']:+.3f} [min {r['necessity']['min']:+.3f}, max {r['necessity']['max']:+.3f}]")
    print(f"     max corrupt top-1 after a random add: {r['add_top1_max']:.3f} | min clean top-1 after a random remove: {r['remove_top1_min']:.3f}")
    sh = result["shuffled"]
    print(f"  label-shuffled vector: suff {sh['sufficiency']:+.3f}, necc {sh['necessity']:+.3f}, cosine with the vector {sh['cosine_with_vector']:+.3f}, "
          f"norm before rescaling {sh['norm_before_rescaling']:.2f}")
    print("  dose-response (alpha: suff / necc / corrupt top-1 after add / clean top-1 after remove):")
    for d in result["dose_response"]:
        print(f"     {d['alpha']:4.2f}: {d['sufficiency']:+.3f} / {d['necessity']:+.3f} / {d['add_top1']:.3f} / {d['remove_top1']:.3f}")
    print(f"\nOUTCOME (pre-registered thresholds): {outcome.upper()}")

    # Independent re-implementation with nnsight on a few pairs.
    try:
        diffs = nnsight_cross_check(model, tok, pairs, states, held[:3], primary, v, call_id)
        result["nnsight_cross_check_max_abs_logit_diff"] = max(diffs)
        print(f"nnsight cross-check on 3 pairs: max |logit difference| = {max(diffs):.3f}")
    except Exception as error:
        result["nnsight_cross_check_error"] = f"{type(error).__name__}: {str(error)[:300]}"
        print(f"nnsight cross-check ERROR (not a pass): {type(error).__name__}: {str(error)[:300]}")

    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    if args.limit:
        print("--limit run: nothing saved")
        return
    out_dir = lib.ROOT / vec["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "meta": meta,
        "n_train_admitted": len(train), "n_fit": len(fit), "n_validation": len(val),
        "selected_layer_on_validation": selected,
        "primary_layer_is_locked": "locked_layer" in vec,
        "validation_logit_gap": gap.item(),
        "layer_sweep": sweep,
        "heldout": result,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_file({"vector_primary": v, "vector_by_layer_all_train": diff[train].mean(dim=0)}, str(out_dir / "directions.safetensors"))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
