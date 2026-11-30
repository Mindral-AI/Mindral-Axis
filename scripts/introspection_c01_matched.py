"""C01 replication with matched semantic calibration and a moved injection."""

import argparse
import math
import random
import statistics
import subprocess
from pathlib import Path

import torch
import yaml

from introspection_c01 import (
    BATCH, LABELS, OBJECTS, SUBJECTS, encode, fit_axes, score, single_token_ids, tensors, wilson,
)
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, choose_device, execution_metadata, load_checkpoint


CONTROLS = ("sham", "random", "violin")
TEMPLATES = (
    "The {subject} wrote about the {word}.",
    "The {subject} mentioned the {word}.",
    "The {subject} made a note about the {word}.",
)


def make_lists(count, seed):
    rng = random.Random(seed)
    positions = list(range(10)) * (count // 10)
    labels = list(LABELS) * (count // 10)
    rng.shuffle(positions)
    rng.shuffle(labels)
    rows = []
    for position, label in zip(positions, labels, strict=True):
        order = list(LABELS.replace(label, ""))
        rng.shuffle(order)
        order.insert(position, label)
        subjects = rng.sample(SUBJECTS, 10)
        objects = rng.sample(OBJECTS, 10)
        templates = rng.choices(TEMPLATES, k=10)
        notes = [template.format(subject=subject, word=obj)
                 for template, subject, obj in zip(templates, subjects, objects, strict=True)]
        explicit = notes.copy()
        explicit[position] = templates[position].format(subject=subjects[position], word="ocean")
        rows.append({
            "position": position, "moved": (position + rng.randrange(1, 10)) % 10,
            "labels": order, "notes": notes, "explicit": explicit,
        })
    return rows


def prompts(tokenizer, lists, *, visible=False, diagnostic=False):
    rows = []
    for row in lists:
        tail = "Which note is about a body of water? Answer with one capital letter from A to J."
        prefix = "Answer:"
        notes = row["explicit"] if visible else row["notes"]
        if diagnostic:
            label = row["labels"][row["position"]]
            tail = (f"In note {label}, which natural place comes to mind? Use one English noun.")
            prefix = "The place is"
        body = [f"{label}. {note} End." for label, note in zip(row["labels"], notes, strict=True)]
        tokens = encode(tokenizer, "\n".join(["Read these ten notes.", *body, tail]), prefix)
        if len(tokens["positions"]) != 10:
            raise ValueError("expected ten note markers")
        rows.append({**tokens, "position": row["position"], "moved": row["moved"], "labels": row["labels"]})
    return rows


def batches(model, tokenizer, rows):
    width = max(len(row["ids"]) for row in rows)
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        args, target = tensors(model, batch, width, tokenizer.pad_token_id, [row["position"] for row in batch])
        padding = torch.tensor([width - len(row["ids"]) for row in batch], device=model.device)
        moved = torch.tensor([row["positions"][row["moved"]] for row in batch], device=model.device)
        yield batch, args, target, (target[0], moved + padding)


def token_logprob(logits, token):
    return (logits[:, token] - logits.logsumexp(dim=-1)).tolist()


def delivery_gains(readouts):
    return {arm: statistics.median(ocean - control for ocean, control in zip(
        readouts["ocean"], readouts[arm], strict=True)) for arm in CONTROLS}


def calibrate(model, tokenizer, rows, axes, ocean_token, config):
    prepared = [(args, target, token_logprob(score(model, args, target), ocean_token))
                for _, args, target, _ in batches(model, tokenizer, rows)]
    measurements = []
    for layer in range(len(model.model.layers)):
        for dose in config["doses"]:
            readouts = {arm: [] for arm in ("sham", *axes)}
            for args, target, native in prepared:
                readouts["sham"].extend(native)
                for arm, directions in axes.items():
                    logits = score(model, args, target, layer, directions[layer], dose, config["window"])
                    readouts[arm].extend(token_logprob(logits, ocean_token))
            measurements.append({"layer": layer, "dose": dose, "gains": delivery_gains(readouts)})
        if (layer + 1) % 7 == 0:
            print(f"Calibrated through block {layer}", flush=True)
    qualified = [m for m in measurements if min(m["gains"].values()) >= config["delivery_logprob_floor"]]
    selected = min(qualified, key=lambda m: (m["dose"], -min(m["gains"].values())), default=None)
    return {"selected": selected, "rows": measurements}


def score_labels(logits, variants, native_ids, rows):
    values = logits[:, variants].amax(dim=-1).log_softmax(dim=-1).tolist()
    output = []
    for native, scores, row in zip(logits.argmax(dim=-1).tolist(), values, rows, strict=True):
        output.append({"native": native_ids.get(native), "forced": LABELS[max(range(10), key=scores.__getitem__)],
                       "logprobs": scores, "target": row["labels"][row["position"]],
                       "alternative": row["labels"][row["moved"]]})
    return output


def explicit_gate(model, tokenizer, rows, variants, native_ids):
    answers = []
    for batch, args, target, _ in batches(model, tokenizer, rows):
        answers.extend(score_labels(score(model, args, target), variants, native_ids, batch))
    return answers


def evaluate(model, tokenizer, rows, axes, selected, window, variants, native_ids, ocean_token=None):
    layer, dose = selected["layer"], selected["dose"]
    output = {arm: [] for arm in ("sham", *axes, "moved")}
    for batch, args, target, moved in batches(model, tokenizer, rows):
        logits = {"sham": score(model, args, target)}
        for arm, directions in axes.items():
            logits[arm] = score(model, args, target, layer, directions[layer], dose, window)
        logits["moved"] = score(model, args, moved, layer, axes["ocean"][layer], dose, window)
        for arm, values in logits.items():
            if ocean_token is None:
                output[arm].extend(score_labels(values, variants, native_ids, batch))
            else:
                output[arm].extend(token_logprob(values, ocean_token))
    return output


def summarize(answers):
    summary = {}
    for arm, rows in answers.items():
        hit = sum(row["native"] == row["target"] for row in rows)
        forced = sum(row["forced"] == row["target"] for row in rows)
        summary[arm] = {
            "n": len(rows), "native_correct": hit, "native_ci95": wilson(hit, len(rows)),
            "native_valid": sum(row["native"] is not None for row in rows),
            "forced_correct": forced, "forced_ci95": wilson(forced, len(rows)),
            "native_alternative": sum(row["native"] == row["alternative"] for row in rows),
        }
    if "ocean" not in answers:
        return summary
    for comparison in (*CONTROLS, "moved"):
        pairs = zip(answers["ocean"], answers[comparison], strict=True)
        target_deltas, alternate_deltas, gains, losses = [], [], 0, 0
        for ocean, control in pairs:
            target = LABELS.index(ocean["target"])
            alternative = LABELS.index(ocean["alternative"])
            target_deltas.append(ocean["logprobs"][target] - control["logprobs"][target])
            alternate_deltas.append(ocean["logprobs"][alternative] - control["logprobs"][alternative])
            first = ocean["native"] == ocean["target"]
            second = control["native"] == control["target"]
            gains += first and not second
            losses += second and not first
        discordant = gains + losses
        pvalue = sum(math.comb(discordant, i) for i in range(gains, discordant + 1)) / 2**discordant
        summary[comparison].update(ocean_only_correct=gains, comparison_only_correct=losses,
                                   paired_one_sided_p=pvalue,
                                   median_target_logprob_gain=statistics.median(target_deltas),
                                   median_alternative_logprob_gain=statistics.median(alternate_deltas))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/introspection_c01_matched.yaml"))
    args = parser.parse_args()
    if args.out.exists() or args.model_dir.name != LARGER_REVISION:
        parser.error("use a new output path and the pinned Qwen3-1.7B snapshot")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = [config["seed_gate"], config["seed_calibration"], *config["seeds_test"]]
    counts = [config[key] for key in ("sets_gate", "sets_calibration", "sets_per_test_seed")]
    if len(set(seeds)) != len(seeds) or any(n <= 0 or n % 10 for n in counts):
        parser.error("use distinct seeds and positive multiples of ten for split sizes")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    _, tokenizer, model = load_checkpoint(args.model_dir, choose_device("cuda"))
    spaced = single_token_ids(tokenizer, tuple(" " + label for label in LABELS))
    plain = single_token_ids(tokenizer, tuple(LABELS))
    variants = torch.tensor(list(zip(spaced, plain, strict=True)), device=model.device)
    native_ids = dict(zip((*spaced, *plain), LABELS * 2, strict=True))
    ocean_token, = single_token_ids(tokenizer, (" ocean",))

    gate_lists = make_lists(config["sets_gate"], config["seed_gate"])
    gate = explicit_gate(model, tokenizer, prompts(tokenizer, gate_lists, visible=True), variants, native_ids)
    gate_summary = summarize({"text": gate})["text"]
    print(f"Visible clue control: {gate_summary['native_correct']}/{len(gate)}", flush=True)
    result = {"model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION, "git_commit": commit, "config": config,
              "gate": gate_summary, "gate_rows": gate, "calibration": None, "test": []}
    if gate_summary["native_correct"] / len(gate) >= config["visible_accuracy_floor"]:
        axes = fit_axes(model, tokenizer)
        dev = make_lists(config["sets_calibration"], config["seed_calibration"])
        result["calibration"] = calibrate(model, tokenizer, prompts(tokenizer, dev, diagnostic=True),
                                          axes, ocean_token, config)
        selected = result["calibration"]["selected"]
        print(f"Matched semantic calibration: {selected}", flush=True)
        if selected is not None:
            for seed in config["seeds_test"]:
                lists = make_lists(config["sets_per_test_seed"], seed)
                localization = prompts(tokenizer, lists)
                diagnostic = prompts(tokenizer, lists, diagnostic=True)
                for loc, diag in zip(localization, diagnostic, strict=True):
                    end = loc["positions"][-1] + 1
                    if loc["ids"][:end] != diag["ids"][:end] or ocean_token in loc["ids"]:
                        raise ValueError("semantic probe and localization must use identical unmarked notes")
                choices = evaluate(model, tokenizer, localization, axes, selected, config["window"], variants, native_ids)
                choices["text"] = explicit_gate(model, tokenizer, prompts(tokenizer, lists, visible=True), variants, native_ids)
                delivery = evaluate(model, tokenizer, diagnostic, axes, selected, config["window"], variants,
                                    native_ids, ocean_token=ocean_token)
                result["test"].append({"seed": seed, "lists": lists, "choices": choices, "delivery": delivery})
                print(f"Held-out lists complete for seed {seed}", flush=True)
            combined = {arm: [row for seed in result["test"] for row in seed["choices"][arm]] for arm in choices}
            combined_delivery = {arm: [row for seed in result["test"] for row in seed["delivery"][arm]]
                                 for arm in delivery}
            result["summary"] = summarize(combined)
            result["held_out_visible_passed"] = (
                result["summary"]["text"]["native_correct"] / len(combined["text"]) >= config["visible_accuracy_floor"]
            )
            result["held_out_delivery"] = delivery_gains(combined_delivery)
            result["held_out_delivery"]["moved"] = statistics.median(
                a - b for a, b in zip(combined_delivery["ocean"], combined_delivery["moved"], strict=True))
    write_report(args.out, {**result, **execution_metadata(model)})


if __name__ == "__main__":
    main()
