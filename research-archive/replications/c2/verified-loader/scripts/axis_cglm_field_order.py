"""Confirm whether the R33 title-slot effect follows semantic roles across field orders."""

import argparse
import json
import random
import statistics
import subprocess
from pathlib import Path

import torch
import yaml

from axis_cglm_r33 import block_modules, form, load_frozen_model, split
from axis_cglm_readout import score_study
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


def reordered(tokenizer, rows, signoff, sender_first):
    cases = [form(tokenizer, r["sender"], r["recipient"], r["body"], signoff,
                  field_order=("sender", "recipient") if sender_first else ("recipient", "sender"))
             for r in rows]
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        allowed = set(sum(a["title"], []))
        if a["title"] != b["title"] or any(x != y and i not in allowed for i, (x, y) in
                                        enumerate(zip(a["ids"], b["ids"], strict=True))):
            raise ValueError("swapped surnames must be aligned in both field orders")
    return cases


def paired_mean_ci(rows, value, seed):
    paired = [statistics.mean(value(r) for r in rows[i:i+2]) for i in range(0, len(rows), 2)]
    rng = random.Random(seed)
    draws = sorted(statistics.mean(rng.choices(paired, k=len(paired))) for _ in range(10000))
    return [statistics.mean(paired), draws[249], draws[9749]]


@torch.inference_mode()
def measure(tokenizer, model, config, prior):
    profiles = {}
    for group in ("calibration", "confirmation"):
        profiles.update({r["sender"]: r for r in prior["data"][group]})
    fresh = set(config["confirmation"]["surnames"])
    if fresh.intersection(profiles) or set(config["confirmation"]["bodies"]) & {r["body"] for r in profiles.values()}:
        raise ValueError("the new confirmation cannot reuse names or bodies from the first run")
    source = split(tokenizer, config, "confirmation", config["pairs"], config["seed"])
    module = prior["chosen"]["mlp"]
    if module[1:] != ["mlp", "title"]:
        raise ValueError("this assay reuses the frozen title MLP")
    sites = {name: (module[0], "mlp", name) for name in ("sender_slot", "recipient_slot")}
    reports = {}
    for tag in ("sender_first", "recipient_first"):
        cases = reordered(tokenizer, source, config["signoff"], tag == "sender_first")
        result = score_study(model, tokenizer, cases, block_modules(model), config, sites, distance=0)
        baselines = result["rows"]["native"]
        for arm, rs in result["rows"].items():
            result["summary"][arm]["margin_ci95_by_pair"] = paired_mean_ci(rs, lambda r: r["full_margin"], config["seed"])
            assert len(rs) == len(baselines)
            if arm.endswith(":sham") and rs != baselines:
                raise ValueError("same-activation patch did not reproduce baseline")
        reports[tag] = {**result, "cases": cases}
        print(tag, result["summary"]["native"]["full_margin"], flush=True)

    a, b = (reports[x]["rows"]["native"] for x in ("sender_first", "recipient_first"))
    return {"layouts": reports, "sites": sites, "mean_order_difference_ci95_by_pair": paired_mean_ci(
        [{"delta": x["full_margin"] - y["full_margin"]} for x, y in zip(a, b, strict=True)],
        lambda r: r["delta"], config["seed"]),
        "all_four_worlds_correct": sum(all(r["full_margin"] > 0 for r in a[i:i+2]+b[i:i+2])
                                       for i in range(0, len(a), 2))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/axis_cglm_field_order.yaml"))
    args = parser.parse_args()
    prior = json.loads(args.prior.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.out.exists() or args.model_dir.name != LARGER_REVISION or prior["revision"] != LARGER_REVISION:
        parser.error("use the pinned snapshot, matching prior and a new result path")
    tokenizer, model = load_frozen_model(args.model_dir)
    result = measure(tokenizer, model, cfg, prior)
    write_report(args.out, {"model": prior["model"], "revision": LARGER_REVISION, **execution_metadata(model),
                            "config": cfg, "calibration_commit": prior["git_commit"],
                            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                            **result})


if __name__ == "__main__":
    main()
