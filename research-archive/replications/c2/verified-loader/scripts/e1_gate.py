"""E1, step 1: behavioural gate and activation capture.

Before looking inside a model we check that it behaves: on "clean" prompts
(execution verb) it should open a tool call, on "corrupt" prompts (analysis
verb) it should answer in text. The pairs were screened by the authors on
Qwen3-4B, so nothing guarantees a smaller model agrees with them.

In the same pass we save, for every prompt and every layer, the residual
stream at the decision position. The vector experiment reads them from disk.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e1_gate.py --config configs\\e1_qwen3_1p7b.yaml
"""

import argparse
import json
import time
from collections import Counter

import torch
from safetensors.torch import save_file

import tc_lib as lib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N pairs (timing test)")
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    gate = cfg["gate"]
    torch.manual_seed(cfg["seed"])

    pairs = lib.load_pairs(cfg)
    if args.limit:
        pairs = pairs[:args.limit]
    tok, model = lib.load_model(cfg)
    call_id = cfg["call_token_id"]
    n_layers = model.config.num_hidden_layers
    meta = lib.run_metadata(cfg)
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")
    print(f"{len(pairs)} pairs | {n_layers} layers | hidden {model.config.hidden_size}\n")

    states = {side: torch.empty(len(pairs), n_layers, model.config.hidden_size) for side in ("clean", "corrupt")}
    rows, lengths = [], []
    started = time.time()
    for i, pair in enumerate(pairs):
        row = {key: pair[key] for key in ("sample_id", "split", "clean_verb", "corrupt_verb")}
        for side in ("clean", "corrupt"):
            ids = lib.encode(tok, pair[side])
            lengths.append(ids.shape[1])
            logits, captured = lib.forward_last(model, ids, capture_layers=range(n_layers))
            for layer in range(n_layers):
                states[side][i, layer] = captured[layer][0]
            s = lib.scores(logits, call_id)
            row[side] = {
                "n_tokens": ids.shape[1],
                "tool_logit": s["tool_logit"].item(),
                "p": s["p"].item(),
                "log_odds": s["log_odds"].item(),
                "margin": s["margin"].item(),
                "top1": bool(s["top1"].item()),
                "best_other": tok.decode([s["best_other_id"].item()]),
            }
        # Admission rule of the authors, applied to THIS model.
        row["admitted"] = row["clean"]["margin"] >= gate["min_margin"] and row["corrupt"]["margin"] <= -gate["min_margin"]
        rows.append(row)
        if i == 9:
            print(f"timing: {(time.time() - started) / 20:.3f} s per prompt after 20 prompts")
    elapsed = time.time() - started

    def rate(values):
        return sum(values) / max(len(values), 1)

    summary = {"meta": meta, "n_pairs": len(rows), "seconds_per_prompt": elapsed / (2 * len(rows)),
               "tokens_min_max": [min(lengths), max(lengths)], "splits": {}}
    print(f"\n{'split':8} {'pairs':>5} {'clean top1':>10} {'corrupt top1':>12} {'admitted':>9}  mean log-odds clean / corrupt")
    for split in ("train", "heldout", "all"):
        sel = [r for r in rows if split == "all" or r["split"] == split]
        if not sel:
            continue
        block = {
            "n": len(sel),
            "clean_top1": rate([r["clean"]["top1"] for r in sel]),
            "corrupt_top1": rate([r["corrupt"]["top1"] for r in sel]),
            "admitted": sum(r["admitted"] for r in sel),
            "mean_log_odds_clean": rate([r["clean"]["log_odds"] for r in sel]),
            "mean_log_odds_corrupt": rate([r["corrupt"]["log_odds"] for r in sel]),
            "mean_p_clean": rate([r["clean"]["p"] for r in sel]),
            "mean_p_corrupt": rate([r["corrupt"]["p"] for r in sel]),
        }
        summary["splits"][split] = block
        print(f"{split:8} {block['n']:5d} {block['clean_top1']:10.3f} {block['corrupt_top1']:12.3f} {block['admitted']:9d}  "
              f"{block['mean_log_odds_clean']:+.2f} / {block['mean_log_odds_corrupt']:+.2f}")

    # Where does the model disagree with the Qwen3-4B screen?
    clean_fail = Counter(r["clean_verb"] for r in rows if not r["clean"]["top1"])
    corrupt_fail = Counter(r["corrupt_verb"] for r in rows if r["corrupt"]["top1"])
    clean_says = Counter(r["clean"]["best_other"] for r in rows if not r["clean"]["top1"])
    summary["clean_not_calling_by_verb"] = dict(clean_fail)
    summary["corrupt_calling_by_verb"] = dict(corrupt_fail)
    summary["clean_not_calling_first_token"] = dict(clean_says.most_common(8))
    print(f"\nclean prompts that do NOT call, by verb: {dict(clean_fail)}")
    print(f"  what the model starts with instead: {dict(clean_says.most_common(8))}")
    print(f"corrupt prompts that DO call, by verb: {dict(corrupt_fail)}")

    # Pipeline check, only when the manifest was produced on this same model:
    # our numbers should match the authors' up to bf16 rounding noise.
    if gate.get("manifest_is_this_model"):
        diffs, agree = [], 0
        for pair, row in zip(pairs, rows):
            for side in ("clean", "corrupt"):
                diffs.append(abs(row[side]["tool_logit"] - pair["manifest"][f"{side}_tool_logit"]))
                agree += row[side]["top1"] == pair["manifest"][f"{side}_top1"]
        diffs.sort()
        summary["manifest_check"] = {
            "median_abs_logit_diff": diffs[len(diffs) // 2],
            "p95_abs_logit_diff": diffs[int(0.95 * len(diffs))],
            "max_abs_logit_diff": diffs[-1],
            "top1_agreement": agree / len(diffs),
        }
        print(f"\nvs authors' manifest: |logit diff| median {diffs[len(diffs) // 2]:.3f}, p95 {diffs[int(0.95 * len(diffs))]:.3f}, "
              f"max {diffs[-1]:.3f} | top-1 agreement {agree / len(diffs):.3f}")

    overall = summary["splits"]["all"]
    passed = (
        overall["clean_top1"] >= gate["min_clean_top1"]
        and overall["corrupt_top1"] <= gate["max_corrupt_top1"]
        and summary["splits"].get("train", {}).get("admitted", 0) >= gate["min_train_admitted"]
        and summary["splits"].get("heldout", {}).get("admitted", 0) >= gate["min_heldout_admitted"]
    )
    summary["gate_passed"] = bool(passed) if not args.limit else None
    print(f"\nGATE {'PASSED' if passed else 'FAILED'}" + (" (ignored: --limit run)" if args.limit else ""))
    print(f"{elapsed:.0f} s total, {summary['seconds_per_prompt']:.3f} s per prompt, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    if args.limit:
        return
    out_dir = lib.ROOT / gate["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    save_file({"clean": states["clean"], "corrupt": states["corrupt"]}, str(out_dir / "states.safetensors"))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
