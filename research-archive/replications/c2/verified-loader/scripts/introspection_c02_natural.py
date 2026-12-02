"""C02 recovery pilot: replace unedited suffix tokens with a natural donor state."""

import argparse
import statistics
import subprocess
from collections import Counter
from pathlib import Path

import torch
import yaml

from introspection_c01 import single_token_ids, unit_rows
from introspection_c02 import (
    SOURCE, capture, decisions, distances, material, median_delta, render, semantic_values, summarize,
)
from latent_state_access import LARGER_REVISION, choose_device, execution_metadata, load_checkpoint
from jspace_restore import write_report


def read_options(tokenizer, model, n):
    options = "ABCDE"[:n]
    spaced = single_token_ids(tokenizer, tuple(" " + label for label in options))
    bare = single_token_ids(tokenizer, tuple(options))
    return torch.tensor(list(zip(spaced, bare, strict=True)), device=model.device), dict(
        zip((*spaced, *bare), list(range(n)) * 2, strict=True))


def format_gate(model, tokenizer, config, concepts, families, variants, native):
    settings = config["natural"]
    output = {}
    for prefix in settings["source_prefills"]:
        answers = {"A": [], "B": []}
        for i in settings["format_concept_indices"]:
            word = concepts[i]
            rows = material(10, settings["format_seed"] + i, word, families[i // 4])
            for arm in answers:
                encoded = render(tokenizer, rows, word, arm, task="source", source_prefill=prefix)
                answers[arm].extend(decisions(model, tokenizer, encoded, config, variants, native))
        summary = {}
        for arm, rows in answers.items():
            summary[arm] = {"n": len(rows), "valid": sum(r["native"] is not None for r in rows),
                            "native_correct": sum(r["native"] == SOURCE[arm] for r in rows),
                            "forced_correct": sum(r["forced"] == SOURCE[arm] for r in rows),
                            "native_tokens": dict(Counter(tokenizer.decode([r["argmax_token"]]) for r in rows))}
        output[prefix] = summary

    def rank(prefix):
        entries = list(output[prefix].values())
        return min(v["native_correct"] / v["n"] for v in entries), sum(v["valid"] for v in entries)

    best = max(output, key=rank)
    return {"best": best, "passed": rank(best)[0] >= settings["format_accuracy_floor"], "variants": output}


def natural_edits(model, tokenizer, rows, concept, config, seed):
    neutral = render(tokenizer, rows, concept, "A", task="semantic")
    text = render(tokenizer, rows, concept, "B", task="semantic")
    window, layer = config["window"], config["layer"]
    for a, b in zip(neutral, text, strict=True):
        end = a["positions"][a["position"]] + 1
        if len(a["ids"]) != len(b["ids"]) or a["ids"][end-window:end] != b["ids"][end-window:end]:
            raise ValueError("the donor may only change the object before the patched suffix")
        if sum(x != y for x, y in zip(a["ids"], b["ids"], strict=True)) != 1:
            raise ValueError("natural donor must differ in exactly one object token")
    start = capture(model, tokenizer, neutral, layer, window)
    end = capture(model, tokenizer, text, layer, window)
    delta = end.float() - start.float()
    norm = start.float().norm(dim=-1, keepdim=True)
    vector = delta / norm
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(delta.shape, generator=rng).to(model.device)
    unit = unit_rows(delta)
    noise = unit_rows(noise - (noise * unit).sum(dim=-1, keepdim=True) * unit)
    noise = noise * vector.norm(dim=-1, keepdim=True)
    return vector, noise, torch.cat((start, end))


def run_word(model, tokenizer, config, word, family, idx, style, option_sets):
    settings = config["natural"]
    seed = settings["seed"] + idx * 100
    development = material(settings["calibration_sets"], seed, word, family)
    holdout = material(settings["test_sets"], seed + 1, word, family)
    token, = single_token_ids(tokenizer, (" " + word,))
    semantic = dict(task="semantic")
    dev_edit, _, refs = natural_edits(model, tokenizer, development, word, config, seed)
    dev_base = render(tokenizer, development, word, "A", **semantic)
    native = semantic_values(model, tokenizer, dev_base, token, config)
    d_gain = median_delta(semantic_values(model, tokenizer, dev_base, token, config, dev_edit, 1.0), native)
    gains = []
    for clue, _ in config["concepts"][word]:
        text = render(tokenizer, development, word, "C", clue=clue, **semantic)
        gains.append(median_delta(semantic_values(model, tokenizer, text, token, config), native))
    idx = min(range(len(gains)), key=lambda i: abs(gains[i] - d_gain))
    clue = config["concepts"][word][idx][1]

    edit, noise, _ = natural_edits(model, tokenizer, holdout, word, config, seed + 1)
    perturb = {"D": edit, "E": noise}
    enc = {k: render(tokenizer, holdout, word, k, task="semantic", clue=clue) for k in SOURCE}
    values = {k: semantic_values(model, tokenizer, rows, token, config, perturb.get(k), 1.0)
              for k, rows in enc.items()}
    test_gains = {k: median_delta(v, values["A"]) for k, v in values.items()}
    dist = distances(model, tokenizer, enc, refs, edit, noise, 1.0, config)
    results = {}
    for k in SOURCE:
        source = render(tokenizer, holdout, word, k, task="source", clue=clue, source_prefill=style)
        content = render(tokenizer, holdout, word, k, task="content", clue=clue)
        results[k] = {
            "source": decisions(model, tokenizer, source, config, *option_sets[3], perturb.get(k), 1.0),
            "content": decisions(model, tokenizer, content, config, *option_sets[5], perturb.get(k), 1.0),
        }
    match = all(min(x, y) >= config["semantic_min_gain"] and abs(x - y) <= config["match_max_gap"]
                for x, y in ((gains[idx], d_gain), (test_gains["C"], test_gains["D"])))
    gap = abs(statistics.median(dist["C"]) - statistics.median(dist["D"]))
    return {"choices": results, "dev_gains": {"C": gains[idx], "D": d_gain}, "test_gains": test_gains,
            "clue": idx, "distances": dist, "distance_gap": gap, "semantic_match": match,
            "balanced": match and gap <= config["anomaly_max_median_gap"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/introspection_c02.yaml"))
    args = parser.parse_args()
    if args.out.exists() or args.model_dir.name != LARGER_REVISION:
        parser.error("use a new output path and the pinned Qwen3-1.7B snapshot")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    _, tokenizer, model = load_checkpoint(args.model_dir, choose_device("cuda"))
    concepts = list(config["concepts"])
    families = [concepts[i:i + 4] for i in range(0, len(concepts), 4)]
    options = {n: read_options(tokenizer, model, n) for n in (3, 5)}
    gate = format_gate(model, tokenizer, config, concepts, families, *options[3])
    print(f"Source format: {gate['best']}, passed {gate['passed']}", flush=True)
    result = {}
    if gate["passed"]:
        for i, word in enumerate(concepts):
            result[word] = run_word(model, tokenizer, config, word, families[i // 4], i, gate["best"], options)
            info = result[word]
            print(f'{word}: {info["test_gains"]["C"]:.2f}/{info["test_gains"]["D"]:.2f}, '
                  f'distance gap {info["distance_gap"]:.2f}', flush=True)
    matched = {w: v for w, v in result.items() if v["balanced"]}
    write_report(args.out, {"model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION, **execution_metadata(model),
                            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                            "config": config, "format_gate": gate, "concepts": result, "summary": summarize(result),
                            "balanced": list(matched), "balanced_summary": summarize(matched)})


if __name__ == "__main__":
    main()
