"""Isolate where the cue K/V effect is written by the selected attention block."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

import torch

from axis_cglm_r33 import load_frozen_model
from jspace_pilot import single_token_ids
from jspace_role_bridge import FIRST, LAST, ZONES, batch_regions, eligible, forward, modules, summarize
from jspace_role_transfer import LABELS, batches, native_counts, read
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


@torch.inference_mode()
def measure(model, tokenizer, prior):
    cfg = prior["config"]
    rows = prior["test"]
    chosen = prior["selected_kv_layer"]
    attention = (chosen, "attn")
    layers = modules(model)
    layers[attention] = model.model.layers[chosen].self_attn
    labels = list(single_token_ids(tokenizer, LABELS))
    results = {key: [] for key in ("native", "cue_14", "blocked", *ZONES, "all", "query_noise")}
    relayed = {key: [] for key in (*ZONES, "all", "query_noise")}
    capture = ((FIRST, "resid"), (chosen, "k"), (chosen, "v"))
    endpoint = ((LAST, "resid"),)
    for j, (batch, args, indices) in enumerate(batches(model, tokenizer, rows, cfg["batch_size"])):
        masks = batch_regions(batch, args, indices)
        logits, native = forward(model, args, layers, masks, capture=capture)
        mirror = torch.arange(len(batch), device=model.device) ^ 1
        inject = ((FIRST, "resid"), "cue", native[FIRST, "resid"][mirror], "replace")
        shifted, edited = forward(model, args, layers, masks, edits=[inject], capture=(attention, *endpoint))
        blocking = [((chosen, x), "cue", native[chosen, x], "replace") for x in ("k", "v")]
        stopped, blocked = forward(model, args, layers, masks, edits=[inject, *blocking], capture=endpoint)
        zmask = masks["last"]
        target = edited[endpoint[0]][zmask].float() - blocked[endpoint[0]][zmask].float()
        denom = target.square().sum(dim=-1).clamp_min(1e-8)
        results["native"].extend(read(logits, labels, batch))
        results["cue_14"].extend(read(shifted, labels, batch))
        results["blocked"].extend(read(stopped, labels, batch))
        for zone in (*ZONES, "all", "query_noise"):
            location = "query" if zone == "query_noise" else zone
            operation = "noise" if zone == "query_noise" else "replace"
            patch = (attention, location, edited[attention], operation)
            out, downstream = forward(model, args, layers, masks, edits=[inject, *blocking, patch],
                                      capture=endpoint, seed=cfg["seed"] + j)
            recovered = downstream[endpoint[0]][zmask].float() - blocked[endpoint[0]][zmask].float()
            relayed[zone].extend(((recovered * target).sum(dim=-1)/denom).tolist())
            results[zone].extend(read(out, labels, batch))
    if results["all"] != results["cue_14"]:
        raise ValueError("restoring the entire attention output did not reproduce the transplant")
    if results["native"] != prior["branches"]["native"] or results["blocked"] != prior["branches"][f"kv_{chosen}"]:
        raise ValueError("the two reference branches did not reproduce the previous run")
    inds = eligible(rows, results)
    stats, _ = summarize(rows, results, (), cfg)
    return {"baseline": native_counts(rows, results["native"]), "reader_summary": stats, "branches": results,
            "fraction_recovered_of_21_direction": {k: statistics.mean(v[i] for i in inds) for k,v in relayed.items()},
            "per_item_fraction": relayed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=Path("results/jspace-role-bridge.json"))
    args = p.parse_args()
    prior = json.loads(args.prior.read_text(encoding="utf-8"))
    if args.out.exists() or args.model_dir.name != LARGER_REVISION or prior["revision"] != LARGER_REVISION:
        p.error("use the pinned checkpoint, completed bridge report and a new output file")
    torch.set_num_threads(2)
    tokenizer, model = load_frozen_model(args.model_dir)
    metrics = measure(model, tokenizer, prior)
    write_report(args.out, {"model": prior["model"], "revision": LARGER_REVISION, **execution_metadata(model),
                            "git_commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                            "selected_kv_layer": prior["selected_kv_layer"], **metrics})


if __name__ == "__main__":
    main()
