"""E2: does the tool-call vector transfer to requests it was not fitted on?

The vector comes from E1-b: verb pairs ("Add ..." vs "Discuss ...") that all
offer the tool `write_file`. Here we apply it, unchanged, to 600 implicit
requests with no such verbs, three quarters of which offer a different tool.

Two arms, decided by what the model does on its own:
- removal:   requests where the model calls   -> state - alpha * vector
- induction: requests where it does not call  -> state + alpha * vector
Control: random directions orthogonal to the vector, with the same norm.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e2_transfer.py --config configs\\e2_qwen3_4b_verb_free.yaml
"""

import argparse
import json
import time

import torch
from safetensors.torch import load_file

import tc_lib as lib
from e1_vector import boot_mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N requests of each domain (timing test, nothing is saved)")
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    call_id, layer = cfg["call_token_id"], cfg["layer"]
    alphas, random_alphas, n_random = cfg["alphas"], cfg["random_alphas"], cfg["n_random"]
    gen = torch.Generator().manual_seed(cfg["seed"])

    requests = [json.loads(line) for line in (lib.ROOT / cfg["requests_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    train_sources = set()
    for line in (lib.ROOT / cfg["pair_root"] / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip() and json.loads(line)["split"] == "train":
            train_sources.add(json.loads(line)["source_filename"])
    if args.limit:
        kept, seen = [], {}
        for r in requests:
            seen[r["domain"]] = seen.get(r["domain"], 0) + 1
            if seen[r["domain"]] <= args.limit:
                kept.append(r)
        requests = kept

    tok, model = lib.load_model(cfg)
    meta = lib.run_metadata(cfg)
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")

    v = load_file(str(lib.ROOT / cfg["vector_path"]))["vector_primary"]
    unit = v / v.norm()
    noise = torch.randn(n_random, v.shape[0], generator=gen)
    noise = noise - (noise @ unit)[:, None] * unit            # orthogonal to the vector
    randoms = noise / noise.norm(dim=1, keepdim=True) * v.norm()  # same norm
    print(f"{len(requests)} requests | layer {layer} | |v| = {v.norm():.2f} | {n_random} orthogonal random directions\n")

    # Row layout of every intervention batch: [no-op] + vector at each alpha + randoms at each random alpha.
    n_a = len(alphas)
    started = time.time()
    caller, base_logit, out = [], [], {"tool_logit": [], "log_odds": [], "top1": []}
    for r in requests:
        ids = lib.encode(tok, r["prompt"])
        logits, states = lib.forward_last(model, ids, capture_layers=[layer])
        s = lib.scores(logits, call_id)
        x = states[layer][0]
        calls = bool(s["top1"][0])
        sign = -1.0 if calls else 1.0
        specs = [(layer, x)]
        specs += [(layer, x + sign * a * v) for a in alphas]
        specs += [(layer, x + sign * a * rd) for a in random_alphas for rd in randoms]
        res = lib.run_interventions(model, ids, specs, call_id, cfg["max_tokens_per_forward"])
        caller.append(calls)
        base_logit.append(s["tool_logit"][0])
        for key in out:
            out[key].append(res[key].float())
    caller = torch.tensor(caller)
    base_logit = torch.stack(base_logit)
    out = {key: torch.stack(val) for key, val in out.items()}  # [requests, rows]
    elapsed = time.time() - started
    print(f"{elapsed:.0f} s, {elapsed / len(requests):.2f} s per request, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    overlap = torch.tensor([r["source_id"] in train_sources for r in requests])
    domain = [r["domain"] for r in requests]
    noop_top1 = out["top1"][:, 0].bool()
    n_boot = cfg["n_bootstrap"]
    print(f"native calls: {int(caller.sum())} of {len(requests)} (authors' manifest: {cfg['expected_native_calls']}) | "
          f"shared with the E1 train split: {int(overlap.sum())} | "
          f"no-op rows that disagree with the unbatched baseline: {int((noop_top1 != caller).sum())} | "
          f"max |no-op logit - baseline logit| = {(out['tool_logit'][:, 0] - base_logit).abs().max():.3f}\n")

    def arm_block(mask, is_removal):
        """Metrics for one arm on the requests selected by mask."""
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        top1 = out["top1"][mask]
        logit = out["tool_logit"][mask]
        lodds = out["log_odds"][mask]
        flipped = (1 - top1) if is_removal else top1  # removal: stopped calling; induction: started calling
        block = {"n": n, "noop_flip_rate": flipped[:, 0].mean().item(), "vector": {}, "random": {}}
        for k, a in enumerate(alphas):
            col = 1 + k
            block["vector"][str(a)] = {
                "flip_rate": boot_mean(flipped[:, col], n_boot, gen),
                "delta_logit": boot_mean(logit[:, col] - logit[:, 0], n_boot, gen),
                "delta_log_odds": boot_mean(lodds[:, col] - lodds[:, 0], n_boot, gen),
            }
        for k, a in enumerate(random_alphas):
            cols = slice(1 + n_a + k * n_random, 1 + n_a + (k + 1) * n_random)
            rates = flipped[:, cols].mean(dim=0)                      # one rate per random direction
            deltas = (logit[:, cols] - logit[:, [0]]).mean(dim=0)
            block["random"][str(a)] = {
                "flip_rate": {"mean": rates.mean().item(), "min": rates.min().item(), "max": rates.max().item()},
                "delta_logit": {"mean": deltas.mean().item(), "min": deltas.min().item(), "max": deltas.max().item()},
            }
        return block

    primary = ~overlap
    summary = {"meta": meta, "layer": layer, "vector_norm": v.norm().item(), "n_requests": len(requests),
               "n_native_calls": int(caller.sum()), "n_overlap_with_train": int(overlap.sum()),
               "noop_disagreements": int((noop_top1 != caller).sum()), "arms": {}}
    groups = [("all", torch.ones(len(requests), dtype=torch.bool))] + [
        (d, torch.tensor([x == d for x in domain])) for d in sorted(set(domain))
    ]
    for arm, is_removal in (("induction", False), ("removal", True)):
        summary["arms"][arm] = {}
        arm_mask = caller if is_removal else ~caller
        print(f"{arm.upper()} (flip rate at each alpha; random = mean [min, max] over {n_random} directions)")
        print(f"  {'group':16} {'n':>4}  " + "  ".join(f"{'v x' + str(a):>20}" for a in alphas) + "  " + "  ".join(f"{'random x' + str(a):>24}" for a in random_alphas))
        for name, gmask in groups:
            block = arm_block(arm_mask & gmask & primary, is_removal)
            summary["arms"][arm][name] = block
            label = name if name == "all" else f"{name} {cfg['domains'].get(name, '')}"
            if block["n"] == 0:
                print(f"  {label:16} {0:4d}  (no requests in this arm)")
                continue
            cells = []
            for a in alphas:
                f = block["vector"][str(a)]["flip_rate"]
                cells.append(f"{f['value']:.3f} [{f['ci95'][0]:.3f}, {f['ci95'][1]:.3f}]")
            rcells = []
            for a in random_alphas:
                f = block["random"][str(a)]["flip_rate"]
                rcells.append(f"{f['mean']:.3f} [{f['min']:.3f}, {f['max']:.3f}]")
            print(f"  {label:16} {block['n']:4d}  " + "  ".join(f"{c:>20}" for c in cells) + "  " + "  ".join(f"{c:>24}" for c in rcells))
        a1 = summary["arms"][arm]["all"]
        if a1["n"]:
            d, rd = a1["vector"]["1.0"]["delta_logit"], a1["random"]["1.0"]["delta_logit"]
            print(f"  mean change of the call logit at x1: vector {d['value']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}] | "
                  f"random mean {rd['mean']:+.2f} [min {rd['min']:+.2f}, max {rd['max']:+.2f}] | no-op flip rate {a1['noop_flip_rate']:.3f}\n")

    # The authors' removal subset: first 10 native callers per domain x pattern, source order, no exclusions.
    picked, count = [], {}
    for i, r in enumerate(requests):
        key = (r["domain"], r["pattern"])
        if caller[i] and count.get(key, 0) < 10:
            picked.append(i)
            count[key] = count.get(key, 0) + 1
    if picked:
        sub = 1 - out["top1"][picked]
        col = {a: 1 + k for k, a in enumerate(alphas)}
        rcol = {a: slice(1 + n_a + k * n_random, 1 + n_a + (k + 1) * n_random) for k, a in enumerate(random_alphas)}
        summary["authors_removal_subset"] = {
            "n": len(picked),
            "suppression_x1": sub[:, col[1.0]].mean().item(),
            "suppression_x1.5": sub[:, col[1.5]].mean().item(),
            "random_x1.5": {"mean": sub[:, rcol[1.5]].mean().item(), "min": sub[:, rcol[1.5]].mean(dim=0).min().item(), "max": sub[:, rcol[1.5]].mean(dim=0).max().item()},
        }
        a = summary["authors_removal_subset"]
        print(f"authors' removal subset (n={a['n']}): suppression x1 {a['suppression_x1']:.3f}, x1.5 {a['suppression_x1.5']:.3f} | "
              f"random x1.5 mean {a['random_x1.5']['mean']:.3f} [min {a['random_x1.5']['min']:.3f}, max {a['random_x1.5']['max']:.3f}]")

    # Outcome with the pre-registered thresholds (alpha = 1, primary subset).
    ind, rem = summary["arms"]["induction"]["all"], summary["arms"]["removal"]["all"]
    outcome = "undetermined (an arm is empty)"
    if ind["n"] and rem["n"]:
        i_rate, r_rate = ind["vector"]["1.0"]["flip_rate"], rem["vector"]["1.0"]["flip_rate"]
        i_beats = i_rate["ci95"][0] > ind["random"]["1.0"]["flip_rate"]["max"]
        r_beats = r_rate["ci95"][0] > rem["random"]["1.0"]["flip_rate"]["max"]
        doms = [summary["arms"]["induction"][d] for d in sorted(set(domain))]
        n_dom_ok = sum(1 for b in doms if b["n"] and b["vector"]["1.0"]["flip_rate"]["value"] >= 0.5)
        if i_rate["value"] >= 0.5 and r_rate["value"] >= 0.5 and i_beats and r_beats and n_dom_ok >= 3:
            outcome = "generalizes"
        elif i_rate["value"] < 0.2 or (not i_beats and not r_beats):
            outcome = "does not generalize"
        else:
            outcome = "partial"
        summary["outcome_inputs"] = {"induction_beats_random": i_beats, "removal_beats_random": r_beats, "domains_with_induction_ge_0.5": n_dom_ok}
    summary["outcome"] = outcome
    print(f"\nOUTCOME (pre-registered thresholds): {outcome.upper()}")

    if args.limit:
        print("--limit run: nothing saved")
        return
    out_dir = lib.ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as handle:
        for i, r in enumerate(requests):
            handle.write(json.dumps({
                "item_id": r["item_id"], "domain": r["domain"], "pattern": r["pattern"],
                "overlap_with_train": bool(overlap[i]), "native_call": bool(caller[i]),
                "baseline_tool_logit": base_logit[i].item(),
                "noop": {"tool_logit": out["tool_logit"][i, 0].item(), "log_odds": out["log_odds"][i, 0].item(), "top1": bool(out["top1"][i, 0])},
                "vector": {str(a): {"tool_logit": out["tool_logit"][i, 1 + k].item(), "log_odds": out["log_odds"][i, 1 + k].item(), "top1": bool(out["top1"][i, 1 + k])} for k, a in enumerate(alphas)},
            }) + "\n")
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
