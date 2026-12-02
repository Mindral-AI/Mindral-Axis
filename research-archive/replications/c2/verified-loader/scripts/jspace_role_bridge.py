"""Track a record-selection transplant and interrupt the writes along its route."""

import argparse
import json
import random
import statistics
import subprocess
from contextlib import ExitStack
from pathlib import Path

import torch
import yaml

from axis_cglm_r33 import load_frozen_model
from jspace_pilot import single_token_ids, unit_rows
from jspace_role_transfer import LABELS, batches, make_pairs, native_counts, prepared, read
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


FIRST = 14
LAST = 21
INTERMEDIATE = range(FIRST + 1, LAST + 1)
ATTENTION = range(FIRST, LAST)
ZONES = ("cue", "between", "query", "last")
FIELDS = ("colour", "number")


def batch_regions(batch, inputs, indices):
    attention = inputs["attention_mask"].bool()
    width = attention.shape[-1]
    positions = torch.arange(width, device=attention.device)[None, :]
    changed = []
    for first, second in zip(batch[::2], batch[1::2], strict=True):
        options = [i for i, (a, b) in enumerate(zip(first["ids"], second["ids"], strict=True)) if a != b]
        if len(options) != 1:
            raise ValueError("need aligned single-token counterfactuals")
        changed.extend([width - len(first["ids"]) + options[0]] * 2)
    cue = torch.tensor(changed, device=attention.device)[:, None]
    marker = indices["early"][1][:, None]
    if not (cue < marker).all().item():
        raise ValueError("selection cue must precede neutral marker")
    return {
        "cue": positions == cue,
        "between": (positions > cue) & (positions <= marker),
        "query": (positions > marker) & (positions < width - 1),
        "last": (positions == width - 1).expand(len(batch), -1),
        "all": attention,
    }


def modules(model):
    result = {}
    for layer in range(FIRST, LAST + 1):
        block = model.model.layers[layer]
        result[layer, "resid"] = block
        if layer < LAST:
            result[layer, "k"] = block.self_attn.k_proj
            result[layer, "v"] = block.self_attn.v_proj
    return result


def forward(model, args, network, masks, *, capture=(), edits=(), seed=0):
    seen = {}
    rng = torch.Generator(device=model.device).manual_seed(seed)
    with ExitStack() as stack:
        for key, zone, source, mode in edits:
            mask = masks[zone]
            target = source[mask]

            def apply(value, mask=mask, target=target, mode=mode):
                result = value.clone()
                if mode == "noise":
                    x = result[mask].float()
                    delta = target.float() - x
                    direction = unit_rows(delta)
                    perturb = torch.randn(delta.shape, dtype=torch.float32, device=x.device, generator=rng)
                    perturb = unit_rows(perturb - (perturb * direction).sum(-1, keepdim=True) * direction)
                    result[mask] = (x + perturb * delta.norm(dim=-1, keepdim=True)).to(result.dtype)
                else:
                    result[mask] = target
                return result

            if key[1] == "resid":
                def pre(_module, parts, apply=apply):
                    return (apply(parts[0]), *parts[1:])
                handle = network[key].register_forward_pre_hook(pre)
            else:
                def post(_module, _parts, value, apply=apply):
                    return (apply(value[0]), *value[1:]) if isinstance(value, tuple) else apply(value)
                handle = network[key].register_forward_hook(post)
            stack.callback(handle.remove)
        for key in capture:
            if key[1] == "resid":
                def keep_resid(_module, parts, key=key):
                    seen[key] = parts[0].clone()
                handle = network[key].register_forward_pre_hook(keep_resid)
            else:
                def keep_proj(_module, _parts, value, key=key):
                    seen[key] = (value[0] if isinstance(value, tuple) else value).clone()
                handle = network[key].register_forward_hook(keep_proj)
            stack.callback(handle.remove)
        logits = model(**args).logits[:, -1, :].float()
    return logits, seen


def trace(native, patched, masks, batch):
    rows = []
    mirror = torch.arange(len(batch), device=masks["all"].device) ^ 1
    for layer in INTERMEDIATE:
        base = native[layer, "resid"].float()
        delta = patched[layer, "resid"].float() - base
        contrast = base[mirror] - base
        norms = delta.norm(dim=-1)
        nr = contrast.norm(dim=-1)
        cos = (delta * contrast).sum(dim=-1) / (norms * nr).clamp_min(1e-8)
        for zone in ZONES:
            selected = masks[zone]
            count = selected.sum(dim=-1)
            rows.append({"layer": layer, "zone": zone, "mean_delta_norm_by_item":
                         (norms.masked_fill(~selected, 0).sum(-1) / count).tolist(),
                         "mean_alignment_by_item": (cos.masked_fill(~selected, 0).sum(-1) / count).tolist()})
    return rows


def interventions(native, patched, selected, calibration):
    data = {}
    for layer in ATTENTION:
        data[f"kv_{layer}"] = [((layer, part), "cue", native[layer, part], "replace") for part in ("k", "v")]
    if calibration:
        return data
    for layer in INTERMEDIATE:
        for zone in ZONES:
            data[f"restore_{layer}_{zone}"] = [((layer, "resid"), zone, native[layer, "resid"], "replace")]
    data["all_cue_kv"] = [edit for layer in ATTENTION for edit in data[f"kv_{layer}"]]
    data["full_reset_21"] = [((LAST, "resid"), "all", native[LAST, "resid"], "replace")]
    data["sham"] = [((LAST, "resid"), "last", patched[LAST, "resid"], "replace")]
    data["random_21_last"] = [((LAST, "resid"), "last", native[LAST, "resid"], "noise")]
    data["only_21_last"] = [((LAST, "resid"), "last", patched[LAST, "resid"], "replace")]
    for part in ("k", "v"):
        data[f"selected_{part}_only"] = [((selected, part), "cue", native[selected, part], "replace")]
    data["selected_kv_noise"] = [((selected, part), "cue", native[selected, part], "noise") for part in ("k", "v")]
    data["rescue_21_after_kv"] = data[f"kv_{selected}"] + data["only_21_last"]
    return data


@torch.inference_mode()
def run_set(model, tokenizer, rows, cfg, *, calibration, selected=None):
    labels = list(single_token_ids(tokenizer, LABELS))
    network = modules(model)
    results, traced = {"native": [], "cue_14": []}, None
    for j, (batch, args, indices) in enumerate(batches(model, tokenizer, rows, cfg["batch_size"])):
        masks = batch_regions(batch, args, indices)
        raw, native = forward(model, args, network, masks, capture=network)
        mirror = torch.arange(len(batch), device=model.device) ^ 1
        inject = ((FIRST, "resid"), "cue", native[FIRST, "resid"][mirror], "replace")
        altered, edited = forward(model, args, network, masks, edits=(inject,),
                                  capture=() if calibration else [(l, "resid") for l in INTERMEDIATE])
        results["native"].extend(read(raw, labels, batch))
        results["cue_14"].extend(read(altered, labels, batch))
        for name, edits in interventions(native, edited, selected, calibration).items():
            path = edits if name == "only_21_last" else [inject, *edits]
            out, _ = forward(model, args, network, masks, edits=path, seed=cfg["seed"] + j)
            results.setdefault(name, []).extend(read(out, labels, batch))
        if not calibration:
            z = trace(native, edited, masks, batch)
            if traced is None:
                traced = z
            else:
                for t, q in zip(traced, z, strict=True):
                    for key in ("mean_delta_norm_by_item", "mean_alignment_by_item"):
                        t[key].extend(q[key])
    return results, traced


def eligible(rows, results):
    return [i for i, r in enumerate(rows) if r["task"] in FIELDS and results["native"][i]["pick"] == r["expected"]]


def average_gap(a, b, indices):
    return statistics.mean(a[i]["toward_donor"] - b[i]["toward_donor"] for i in indices)


def select_kv(rows, results):
    inds = eligible(rows, results)
    ranking = [{"layer": l, "suppression": average_gap(results["cue_14"], results[f"kv_{l}"], inds)}
               for l in ATTENTION]
    return max(ranking, key=lambda row: row["suppression"])["layer"], ranking


def ci_by_pair(rows, indices, numbers, seed):
    grouped = {}
    for i, val in zip(indices, numbers, strict=True):
        grouped.setdefault(rows[i]["pair"], []).append(val)
    units = [(sum(v), len(v)) for v in grouped.values()]
    rng = random.Random(seed)
    estimates = []
    for _ in range(5000):
        sample = rng.choices(units, k=len(units))
        estimates.append(sum(x for x, _ in sample) / sum(n for _, n in sample))
    estimates.sort()
    return [estimates[124], estimates[4874]]


def summarize(rows, results, traces, cfg):
    inds = eligible(rows, results)
    seals = [i for i, r in enumerate(rows) if r["task"] == "seal"]
    native, cue = results["native"], results["cue_14"]
    seed = cfg["seed"]
    stats = {}
    for name, values in results.items():
        suppressed = [cue[i]["toward_donor"] - values[i]["toward_donor"] for i in inds]
        stats[name] = {
            "n": len(inds),
            "donor_choices": sum(values[i]["pick"] == rows[i]["donor"] for i in inds),
            "retained_recipient": sum(values[i]["pick"] == rows[i]["expected"] for i in inds),
            "seal_correct": sum(values[i]["pick"] == rows[i]["expected"] for i in seals),
            "mean_shift_from_native": average_gap(values, native, inds),
            "mean_suppression_of_14": statistics.mean(suppressed),
            "suppression_ci95_by_pair": ci_by_pair(rows, inds, suppressed, seed),
        }
    norms = []
    for t in traces:
        d = t["mean_delta_norm_by_item"]
        a = t["mean_alignment_by_item"]
        norms.append({"layer": t["layer"], "zone": t["zone"], "mean_delta_norm": statistics.mean(d[i] for i in inds),
                      "mean_alignment_with_real_role_swap": statistics.mean(a[i] for i in inds)})
    return stats, norms


def items(tokenizer, cfg, scope):
    mode = "ordinal_near"
    seed = cfg["seed"] + int(scope == "test")
    n = cfg["validation_pairs"] if scope == "validation" else cfg["test_pairs"]
    rows = prepared(tokenizer, make_pairs(n, seed, scope, mode), mode=mode)
    return [r for r in rows if r["task"] in (*FIELDS, "seal")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/jspace_role_bridge.yaml"))
    args = parser.parse_args()
    if args.out.exists() or args.model_dir.name != LARGER_REVISION:
        parser.error("use the pinned snapshot and a new output file")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    tokenizer, model = load_frozen_model(args.model_dir)
    dev = items(tokenizer, cfg, "validation")
    validation, _ = run_set(model, tokenizer, dev, cfg, calibration=True)
    chosen, scan = select_kv(dev, validation)
    print(f"Selected cue K/V block on development only: {chosen}. Sweep {scan}", flush=True)
    test = items(tokenizer, cfg, "test")
    results, trace_rows = run_set(model, tokenizer, test, cfg, calibration=False, selected=chosen)
    if results["native"] != results["full_reset_21"] or results["cue_14"] != results["sham"]:
        raise ValueError("the full reset or no-op patch failed to return its reference")
    stats, trace_summary = summarize(test, results, trace_rows, cfg)
    print(f"Held-out model runs completed: {len(test)} inputs, {len(results)} branches", flush=True)
    report = {"model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION, **execution_metadata(model),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "config": cfg, "validation": {"rows": dev, "branches": validation, "selection": scan},
              "selected_kv_layer": chosen, "test": test, "baseline": native_counts(test, results["native"]),
              "summary": stats, "trace": trace_summary, "branches": results}
    write_report(args.out, report)


if __name__ == "__main__":
    main()
