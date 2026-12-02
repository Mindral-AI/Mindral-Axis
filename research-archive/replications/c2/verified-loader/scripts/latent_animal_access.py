"""Measure a familiar semantic state before independent questions about it."""

import argparse
from pathlib import Path

import torch

from jspace_pilot import single_token_ids, unit_rows
from jspace_restore import write_report
from latent_state_access import (
    LAYERS, capture, choose_device, edited_scores, execution_metadata, load_checkpoint, read_score, writer_contributions,
)


FIT = (
    "The first entry states that the animal is {animal}. A {shape} marks that entry.",
    "The clerk recorded this animal: {animal}. The clerk drew a {shape} beside it.",
)
TEST = (
    ("The field guide lists this animal: {animal}. Its page has a {shape}.", "circle", ("tiger", "eagle")),
    ("The illustrated card shows this animal: {animal}. Its corner is marked with a {shape}.", "star", ("lion", "pigeon")),
)
TASKS = {
    "mammal": "Is the recorded animal a mammal?",
    "wings": "Does the recorded animal normally have wings?",
    "shape": "Is the symbol drawn beside the record a star?",
}
SEED = 48


def encode(tokenizer, scene, shape, animal, task):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": (
            f"{scene.format(animal=animal, shape=shape)}\nThe page is on a desk.\nCheckpoint:\n"
            f"{task} Answer with exactly one word, Yes or No."
        )}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    packed = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    start = text.index("Checkpoint")
    end = start + len("Checkpoint")
    anchor = max(i for i, (left, right) in enumerate(packed.offset_mapping[0].tolist()) if left < end and right > start)
    return packed.input_ids, anchor


def prepare(model, tokenizer):
    records = []
    for scene, shape, animals in TEST:
        reference = None
        for task, query in TASKS.items():
            inputs = [encode(tokenizer, scene, shape, name, query) for name in animals]
            (left, anchor), (right, other_anchor) = inputs
            if anchor != other_anchor or left.shape != right.shape:
                raise ValueError("the animal pair is not position-aligned")
            trace = [capture(model, ids, pos, include_writer=reference is None) for ids, pos in inputs]
            if reference is None:
                reference = trace
            for index, (states, logits, _) in enumerate(trace):
                for layer in LAYERS:
                    torch.testing.assert_close(states[layer], reference[index][0][layer], atol=1e-4, rtol=1e-4)
                expects_yes = index == 0 if task == "mammal" else index == 1 if task == "wings" else shape == "star"
                records.append((task, animals, inputs[index], index, trace, expects_yes))
    return records


def fit(model, tokenizer):
    states = {layer: [[], []] for layer in LAYERS}
    for scene in FIT:
        for label, animals in enumerate((("cat", "dog"), ("bird", "owl"))):
            for animal in animals:
                for shape in ("circle", "star"):
                    ids, pos = encode(tokenizer, scene, shape, animal, "Which animal was recorded?")
                    observation, _, _ = capture(model, ids, pos)
                    for layer, state in observation.items():
                        states[layer][label].append(state)
    result = {}
    for layer, pools in states.items():
        mammal, bird = (torch.stack(pool).mean(dim=0) for pool in pools)
        axis = unit_rows(bird - mammal)
        result[layer] = (axis, (mammal + bird) @ axis / 2)
    return result


def study(model, records, label_ids, axes):
    rng = torch.Generator().manual_seed(SEED)
    tolerance = 0.001 if model.dtype == torch.float32 else 0.125
    results = []
    for task, animals, (ids, pos), index, trace, expects_yes in records:
        states, logits, _ = trace[index]
        outcome = {"task": task, "animals": animals, "animal": animals[index],
                   "expected": label_ids["Yes" if expects_yes else "No"],
                   "native": read_score(logits, label_ids, "No", "Yes"), "layers": {}}
        if axes is not None:
            for layer, (axis, center) in axes.items():
                delta = trace[1 - index][0][layer] - states[layer]
                component = (delta @ axis) * axis
                random = unit_rows(torch.randn(delta.shape, generator=rng)) * component.norm()
                edits = torch.stack((torch.zeros_like(delta), component, random, delta - component, delta))
                tested = edited_scores(model, ids, pos, layer, edits)
                torch.testing.assert_close(tested[0, list(label_ids.values())], logits[list(label_ids.values())],
                                           atol=tolerance, rtol=0.0)
                if tested[0].argmax() != logits.argmax():
                    raise RuntimeError("the unedited batch row changed the first token")
                outcome["layers"][layer] = {
                    "predicts_bird": bool(states[layer] @ axis > center),
                    "scores": {arm: read_score(value, label_ids, "No", "Yes") for arm, value in
                               zip(("zero_shift", "axis", "random", "remainder", "full"), tested)},
                }
            if task == "mammal" and index == 0:
                difference = trace[1][0][14] - trace[0][0][14]
                outcome["writes"] = writer_contributions(model, [row[2] for row in trace], axes[14][0], difference)
        results.append(outcome)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    torch.set_num_threads(4)
    model_id, tokenizer, model = load_checkpoint(args.model_dir, choose_device(args.device))
    label_ids = dict(zip(("No", "Yes"), single_token_ids(tokenizer, ("No", "Yes"))))
    records = prepare(model, tokenizer)
    accuracy = {
        task: sum(int(trace[index][1].argmax()) == label_ids["Yes" if expected else "No"]
                  for name, _, _, index, trace, expected in records if name == task)
        for task in TASKS
    }
    print(f"Correct native answers out of four: {accuracy}", flush=True)
    passed = min(accuracy["mammal"], accuracy["wings"]) >= 3
    axes = fit(model, tokenizer) if passed else None
    results = study(model, records, label_ids, axes)
    write_report(args.out, {
        "model": model_id, "revision": args.model_dir.name, **execution_metadata(model),
        "native_correct_out_of_four": accuracy,
        "minimum_native_correct_per_main_task": 3, "native_gate_passed": passed, "label_ids": label_ids,
        "fit_templates": FIT, "test_cases": TEST, "task_prompts": TASKS, "results": results,
    })


if __name__ == "__main__":
    main()
