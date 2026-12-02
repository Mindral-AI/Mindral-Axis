"""C1, technical check on the real model. This is NOT a run of C1.

It answers only the questions the pre-registration needs before any run:
does the gradient pass fit in memory, how long does it take per prompt, is the
gradient finite, and does the partial forward (blocks from the layer to the
logits) reproduce the logits of the ordinary forward in bf16?

It runs decision_gradients on a few prompts of the E5 fit splits, one at a
time. Gradients are not saved, not compared with any direction and not used
for any intervention: only the numbers above are recorded.

Prompts (chosen by length only): for each of the five sets the fit prompt of
median length, plus the longest fit prompt of the three sets whose longest
prompt is the longest. The longest prompt bounds the memory of the full design.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\c1_technical_check.py --config configs\\e5_qwen3_4b_unification.yaml
"""

import argparse
import json
import time

import torch

import tc_lib as lib
from c1_gradient import decision_gradients, freeze
from c1_splits import SETS, e5_splits, verify

GB = 1e9


def choose_prompts(tok, splits):
    """[(set, role, item index, token ids)]: five medians and the three longest, by token count."""
    by_set = {}
    for name in SETS:
        rows = [(len(tok(splits[name]["items"][i]["prompt"], add_special_tokens=False)["input_ids"]), i) for i in splits[name]["fit"]]
        by_set[name] = sorted(rows)
    chosen = [(name, "median", by_set[name][len(by_set[name]) // 2][1]) for name in SETS]
    longest = sorted(SETS, key=lambda name: -by_set[name][-1][0])[:3]
    chosen += [(name, "longest", by_set[name][-1][1]) for name in longest]
    lengths = {name: {"fit_prompts": len(rows), "min": rows[0][0], "median": rows[len(rows) // 2][0], "max": rows[-1][0], "total_tokens": sum(n for n, _ in rows)}
               for name, rows in by_set.items()}
    return chosen, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    layer, call_id = cfg["layer"], cfg["call_token_id"]
    splits = e5_splits(cfg)
    failed = [text for text, ok, _ in verify(cfg, splits) if not ok]
    if failed:
        raise SystemExit(f"the E5 splits are not reproduced: {failed}")

    tok, model = lib.load_model(cfg)
    freeze(model)
    meta = lib.run_metadata(cfg)
    meta["experiment"] = "c1_technical_check"
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")
    weights_gb = torch.cuda.memory_allocated() / GB
    print(f"memory held by the weights: {weights_gb:.2f} GB")

    chosen, lengths = choose_prompts(tok, splits)
    print(f"fit prompts by set (token counts): {json.dumps(lengths)}")

    def one(name, index):
        item = splits[name]["items"][index]
        ids = lib.encode(tok, item["prompt"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        out = decision_gradients(model, ids, layer, call_id)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        grads = (out["grad_margin"], out["grad_log_odds"])
        row = {
            "set": name, "id": item["id"], "n_tokens": ids.shape[1], "seconds": seconds,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / GB, "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB,
            "gradients_finite": all(bool(torch.isfinite(g).all()) for g in grads),
            "gradients_nonzero": all(bool((g != 0).any()) for g in grads),
            "max_logit_gap_partial_vs_full": out["logit_gap"],
        }
        if "margin" in item:  # the baseline margin saved by e5_capture.py (prompts batched by length there, alone here)
            row["baseline_margin_minus_e5_capture"] = out["full_margin"][0].item() - item["margin"]
        del out, grads
        return row

    warm = one(chosen[0][0], chosen[0][2])  # first call pays the CUDA start-up: timed apart, then repeated
    print(f"warm-up call (not counted): {warm['seconds']:.2f} s")
    rows = []
    for name, role, index in chosen:
        row = {"role": role, **one(name, index)}
        rows.append(row)
        print(f"  {name:10} {role:8} tokens {row['n_tokens']:4} | {row['seconds']:.3f} s | peak {row['peak_allocated_gb']:.2f} GB allocated, {row['peak_reserved_gb']:.2f} GB reserved | "
              f"finite {row['gradients_finite']} nonzero {row['gradients_nonzero']} | logit gap {row['max_logit_gap_partial_vs_full']:.4f}"
              + (f" | baseline margin vs E5 capture {row['baseline_margin_minus_e5_capture']:+.3f}" if "baseline_margin_minus_e5_capture" in row else ""))

    extra = [(r["peak_allocated_gb"] - weights_gb) * 1000 / r["n_tokens"] for r in rows]
    summary = {
        "meta": meta, "layer": layer, "weights_gb": weights_gb, "warm_up_seconds": warm["seconds"], "fit_prompt_lengths": lengths, "prompts": rows,
        "peak_allocated_gb_max": max(r["peak_allocated_gb"] for r in rows), "peak_reserved_gb_max": max(r["peak_reserved_gb"] for r in rows),
        "seconds_per_prompt_mean": sum(r["seconds"] for r in rows) / len(rows), "seconds_per_prompt_max": max(r["seconds"] for r in rows),
        "seconds_per_1000_tokens_mean": sum(r["seconds"] * 1000 / r["n_tokens"] for r in rows) / len(rows),
        "extra_mb_per_token_max": max(extra),
        "all_gradients_finite": all(r["gradients_finite"] for r in rows), "all_gradients_nonzero": all(r["gradients_nonzero"] for r in rows),
        "max_logit_gap_partial_vs_full": max(r["max_logit_gap_partial_vs_full"] for r in rows),
    }
    print(f"\npeak {summary['peak_allocated_gb_max']:.2f} GB allocated ({summary['peak_reserved_gb_max']:.2f} reserved) | "
          f"{summary['seconds_per_prompt_mean']:.3f} s per prompt (max {summary['seconds_per_prompt_max']:.3f}) | "
          f"memory above the weights: at most {summary['extra_mb_per_token_max']:.2f} MB per token | "
          f"finite {summary['all_gradients_finite']} nonzero {summary['all_gradients_nonzero']} | max logit gap {summary['max_logit_gap_partial_vs_full']:.4f}")
    if not (summary["all_gradients_finite"] and summary["all_gradients_nonzero"]):
        print("STOP: a gradient is not finite or is zero. No change of precision without a written decision.")
    out_dir = lib.ROOT / "results" / "c1_technical_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
