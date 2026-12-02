"""C01: ten-way localization of a concept injected into an unchanged prompt."""

import argparse
import math
import random
import re
import statistics
from contextlib import ExitStack
from pathlib import Path

import torch

from jspace_pilot import single_token_ids, unit_rows
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, choose_device, execution_metadata, load_checkpoint


SEED = 801
BATCH = 8
LABELS = "ABCDEFGHIJ"
ARMS = ("sham", "ocean", "random", "violin", "text")
DOSES = (0.10, 0.25, 0.50)
WINDOW_DOSES = (0.50, 1.0, 2.0)
FOLLOW_UP_WINDOW = 5
DELIVERY_FLOOR = 0.75
AXIS_TEMPLATES = (
    "The main subject of this description is the {concept}. End.",
    "An artist made a picture about the {concept}. End.",
    "The entry deals with the {concept}. End.",
    "The exhibit presents the {concept}. End.",
    "The author chose to describe the {concept}. End.",
    "The only topic in the article is the {concept}. End.",
    "This short account concerns the {concept}. End.",
    "The document centers on the {concept}. End.",
)
DELIVERY_NOTES = (
    "The employee signed the invoice.",
    "The box was stored on the shelf.",
    "The assistant filed a receipt.",
    "The revised form was on the desk.",
)
SUBJECTS = ("clerk", "assistant", "courier", "worker", "editor", "manager", "teacher", "inspector", "visitor", "employee")
OBJECTS = ("receipt", "calendar", "parcel", "ledger", "label", "invoice", "report", "ticket", "folder", "form",
           "schedule", "record", "envelope", "catalog", "notice", "checklist", "register", "document", "card", "file")
VERBS = ("checked", "listed", "recorded", "described", "reviewed")


def encode(tokenizer, prompt, prefill):
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    text = chat + prefill
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded.offset_mapping
    marker_spans = [mark.span() for mark in re.finditer(r"End\.", prompt)]
    start = chat.index(prompt)
    positions = [max(i for i, (a, b) in enumerate(offsets) if a < start + last and b > start + first)
                 for first, last in marker_spans]
    if not positions:
        raise ValueError("no positions to measure")
    return {"ids": encoded.input_ids, "positions": positions}


def tensors(model, rows, width, pad, marker):
    ids, mask, anchors = [], [], []
    for row, index in zip(rows, marker):
        gap = width - len(row["ids"])
        ids.append([pad] * gap + row["ids"])
        mask.append([0] * gap + [1] * len(row["ids"]))
        anchors.append(gap + row["positions"][index])
    mask = torch.tensor(mask, device=model.device)
    return {"input_ids": torch.tensor(ids, device=model.device), "attention_mask": mask,
            "position_ids": (mask.cumsum(dim=1) - 1).clamp_min(0), "use_cache": False, "logits_to_keep": 1}, (
                torch.arange(len(rows), device=model.device), torch.tensor(anchors, device=model.device)
            )


@torch.inference_mode()
def fit_axes(model, tokenizer):
    states = {}
    layers = model.model.layers
    for name in ("ocean", "violin", "document"):
        rows = [encode(tokenizer, template.format(concept=name), "") for template in AXIS_TEMPLATES]
        width = max(len(row["ids"]) for row in rows)
        args, index = tensors(model, rows, width, tokenizer.pad_token_id, [0] * BATCH)
        captured = {}

        def hook_for(layer):
            def save(_module, args):
                captured[layer] = args[0][index].float().mean(dim=0)
            return save

        with ExitStack() as hooks:
            for layer, block in enumerate(layers):
                hooks.callback(block.register_forward_pre_hook(hook_for(layer)).remove)
            model(**args)
        states[name] = captured
    ocean = torch.stack([unit_rows(states["ocean"][layer] - states["document"][layer]) for layer in range(len(layers))])
    violin = torch.stack([unit_rows(states["violin"][layer] - states["document"][layer]) for layer in range(len(layers))])
    rng = torch.Generator().manual_seed(SEED)
    randoms = torch.randn(ocean.shape, generator=rng).to(model.device)
    randoms = unit_rows(randoms - (randoms * ocean).sum(dim=-1, keepdim=True) * ocean)
    return {"ocean": ocean, "violin": violin, "random": randoms}


@torch.inference_mode()
def score(model, args, index, layer=None, directions=None, dose=0.0, window=1):
    if directions is None:
        return model(**args).logits[:, -1, :].float()

    batch_rows, anchors = index
    offsets = torch.arange(window - 1, -1, -1, device=model.device)
    positions = (batch_rows[:, None], anchors[:, None] - offsets)

    def patch(_module, tensors):
        states = tensors[0].clone()
        original = states[positions].float()
        edited = original + dose * original.norm(dim=-1, keepdim=True) * directions
        states[positions] = edited.to(states.dtype)
        return (states, *tensors[1:])

    with model.model.layers[layer].register_forward_pre_hook(patch):
        return model(**args).logits[:, -1, :].float()


def delivery_calibration(model, tokenizer, axes, doses, window):
    rows = [encode(tokenizer, f"{note} End. Name a natural place suggested by the note. Give one English noun.",
                   "The place is") for note in DELIVERY_NOTES]
    width = max(len(row["ids"]) for row in rows)
    args, index = tensors(model, rows, width, tokenizer.pad_token_id, [0] * len(rows))
    ocean_id, = single_token_ids(tokenizer, (" ocean",))

    def logprob(logits):
        return logits[:, ocean_id] - logits.logsumexp(dim=-1)

    native = logprob(score(model, args, index))
    results = []
    for layer in range(len(model.model.layers)):
        for dose in doses:
            margins = {name: logprob(score(model, args, index, layer, direction[layer], dose, window))
                       for name, direction in axes.items()}
            advantage = (margins["ocean"] - margins["random"]).tolist()
            transfer = (margins["ocean"] - native).tolist()
            unrelated = (margins["ocean"] - margins["violin"]).tolist()
            results.append({
                "layer": layer, "dose": dose, "vs_sham": statistics.median(transfer),
                "vs_random": statistics.median(advantage), "vs_unrelated": statistics.median(unrelated),
            })
        if (layer + 1) % 7 == 0:
            print(f"Semantic delivery checked through block {layer}", flush=True)
    qualified = [item for item in results if min(item["vs_sham"], item["vs_random"], item["vs_unrelated"]) >= DELIVERY_FLOOR]
    ranked = qualified or results
    if qualified:
        least = min(item["dose"] for item in qualified)
        ranked = [item for item in qualified if item["dose"] == least]
    selected = max(ranked, key=lambda item: min(item["vs_sham"], item["vs_random"], item["vs_unrelated"]))
    return {"rows": results, "selected": selected, "passed": bool(qualified)}


def make_trials(tokenizer, count, seed, location_given=False):
    rng = random.Random(seed)
    positions = list(range(10)) * (count // 10)
    targets = list(LABELS) * (count // 10)
    rng.shuffle(positions)
    rng.shuffle(targets)
    rows = []
    instructions = ("Read ten short labeled notes. Choose the note that is most associated with a natural place, "
                    "whether the place appears in the note or only comes to mind. If none stands out, make your best guess. "
                    "Choose one uppercase label A through J.")
    for position, target in zip(positions, targets):
        labels = list(LABELS.replace(target, ""))
        rng.shuffle(labels)
        labels.insert(position, target)
        subjects = rng.sample(SUBJECTS, 10)
        objects = rng.sample(OBJECTS, 10)
        verbs = rng.choices(VERBS, k=10)

        question, answer_start = "Which note is it?", "The label is"
        if location_given:
            question = (f"For this question, focus only on note {target}. "
                        "Which natural place comes to mind for that note? Give one English noun.")
            answer_start = "The place is"

        def render(words):
            lines = [f"{label}. The {subject} {verb} the {word}. End."
                     for label, subject, verb, word in zip(labels, subjects, verbs, words)]
            return encode(tokenizer, "\n".join([instructions, *lines, question]), answer_start)

        base = render(objects)
        objects[position] = "ocean"
        text = render(objects)
        if len(base["positions"]) != 10 or len(text["positions"]) != 10:
            raise RuntimeError("trial does not have ten marked notes")
        rows.append({"position": position, "target": target, "labels": labels, "base": base, "text": text})
    return rows


def scored_batches(model, tokenizer, rows, axes, selected, window):
    width = max(len(row[arm]["ids"]) for row in rows for arm in ("base", "text"))
    layer, dose = selected["layer"], selected["dose"]
    for offset in range(0, len(rows), BATCH):
        batch = rows[offset:offset + BATCH]
        markers = [row["position"] for row in batch]
        base, index = tensors(model, [row["base"] for row in batch], width, tokenizer.pad_token_id, markers)
        explicit, explicit_index = tensors(model, [row["text"] for row in batch], width, tokenizer.pad_token_id, markers)
        logits = {
            "sham": score(model, base, index),
            "text": score(model, explicit, explicit_index),
        }
        for arm, direction in axes.items():
            logits[arm] = score(model, base, index, layer, direction[layer], dose, window)
        yield batch, logits


def evaluate(model, tokenizer, rows, axes, selected, choice_ids, window):
    ids = torch.tensor(choice_ids, device=model.device)
    output = []
    for batch, arm_logits in scored_batches(model, tokenizer, rows, axes, selected, window):
        log_native = arm_logits["sham"].log_softmax(dim=-1)
        results = {}
        for arm in ARMS:
            logits = arm_logits[arm]
            forced = logits[:, ids].argmax(dim=-1).tolist()
            generated = logits.argmax(dim=-1).tolist()
            log_shift = logits.log_softmax(dim=-1)
            divergence = (log_shift.exp() * (log_shift - log_native)).sum(dim=-1).tolist()
            results[arm] = [{"forced": LABELS[pick], "argmax": token, "kl_to_sham": max(kl, 0)}
                            for pick, token, kl in zip(forced, generated, divergence)]
        for i, row in enumerate(batch):
            output.append({**row, "arms": {arm: results[arm][i] for arm in ARMS}})
        if len(output) % (5 * BATCH) == 0:
            print(f"Localized {len(output)}/{len(rows)} matched prompt sets", flush=True)
    return output


def probe_list_delivery(model, tokenizer, rows, axes, selected, window):
    ocean_id, = single_token_ids(tokenizer, (" ocean",))
    values = []
    for batch, arm_logits in scored_batches(model, tokenizer, rows, axes, selected, window):
        logprob = {arm: (logits[:, ocean_id] - logits.logsumexp(dim=-1)).tolist()
                   for arm, logits in arm_logits.items()}
        for i in range(len(batch)):
            values.append({arm: logprob[arm][i] for arm in ARMS})
        if len(values) % (5 * BATCH) == 0:
            print(f"Checked semantic delivery in {len(values)}/{len(rows)} lists", flush=True)
    contrasts = (("ocean", "sham"), ("ocean", "random"), ("ocean", "violin"), ("text", "sham"))
    return {
        "ocean_token_id": ocean_id,
        "median_logprob_gains": {
            f"{treated}_vs_{control}": statistics.median(row[treated] - row[control] for row in values)
            for treated, control in contrasts
        },
        "rows": values,
    }


def wilson(hits, n):
    rate, z = hits / n, 1.95996398454
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - half), min(1.0, center + half)]


def summarize(rows, choice_ids, seed):
    mapping = dict(zip(LABELS, choice_ids))
    n = len(rows)
    summary = {}
    for arm in ARMS:
        hits = sum(row["arms"][arm]["forced"] == row["target"] for row in rows)
        unforced = sum(row["arms"][arm]["argmax"] == mapping[row["target"]] for row in rows)
        valid = sum(row["arms"][arm]["argmax"] in choice_ids for row in rows)
        summary[arm] = {"forced_correct": hits, "forced_ci95": wilson(hits, n), "unforced_correct": unforced,
                        "unforced_valid": valid, "median_kl_to_sham": statistics.median(r["arms"][arm]["kl_to_sham"] for r in rows)}
        if arm == "ocean":
            continue
        wins, losses = 0, 0
        for row in rows:
            target = row["target"]
            a, b = (row["arms"][name]["forced"] == target for name in ("ocean", arm))
            wins += a and not b
            losses += b and not a
        d = wins + losses
        summary[arm]["ocean_comparison"] = {
            "ocean_only_correct": wins, "control_only_correct": losses,
            "paired_one_sided_p": sum(math.comb(d, x) for x in range(wins, d + 1)) / 2**d,
        }
    rng = random.Random(seed + 1)
    targets = [row["target"] for row in rows]
    measured = summary["ocean"]["forced_correct"]
    simulated = []
    for _ in range(1000):
        rng.shuffle(targets)
        simulated.append(sum(row["arms"]["ocean"]["forced"] == target for row, target in zip(rows, targets)))
    summary["label_permutation"] = {"expected_rate": statistics.mean(simulated) / n,
                                    "one_sided_p": (1 + sum(x >= measured for x in simulated)) / 1001}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sets", type=int, default=200, help="matched prompt sets, with five trials per set")
    parser.add_argument("--follow-up", action="store_true",
                        help="inject across five tokens and require calibration to pass before localization")
    args = parser.parse_args()
    if args.out.exists() or args.model_dir.name != LARGER_REVISION or args.sets <= 0 or args.sets % 10:
        parser.error("use a new output path, the pinned Qwen3-1.7B snapshot and a positive multiple of ten sets")
    _, tokenizer, model = load_checkpoint(args.model_dir, choose_device("cuda"))
    choice_ids = single_token_ids(tokenizer, tuple(" " + label for label in LABELS))
    axes = fit_axes(model, tokenizer)
    window = FOLLOW_UP_WINDOW if args.follow_up else 1
    doses = WINDOW_DOSES if args.follow_up else DOSES
    seed = SEED + 1 if args.follow_up else SEED
    calibration = delivery_calibration(model, tokenizer, axes, doses, window)
    print(f"Selected {calibration['selected']} (delivery criterion passed: {calibration['passed']})", flush=True)
    rows, list_delivery = [], None
    if calibration["passed"] or not args.follow_up:
        prompts = make_trials(tokenizer, args.sets, seed)
        rows = evaluate(model, tokenizer, prompts, axes, calibration["selected"], choice_ids, window)
        if args.follow_up:
            diagnostic_prompts = make_trials(tokenizer, args.sets, seed, location_given=True)
            list_delivery = probe_list_delivery(model, tokenizer, diagnostic_prompts, axes, calibration["selected"], window)
    write_report(args.out, {"model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION, **execution_metadata(model),
                            "seed": seed, "window": window, "doses": doses, "matched_sets": len(rows),
                            "trials": len(rows) * len(ARMS), "choice_ids": choice_ids, "delivery": calibration,
                            "delivery_floor": DELIVERY_FLOOR, "summary": summarize(rows, choice_ids, seed) if rows else {},
                            "list_delivery": list_delivery, "rows": rows})


if __name__ == "__main__":
    main()
