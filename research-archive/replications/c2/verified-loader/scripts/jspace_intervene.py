"""Manually add and subtract a J-lens component at one Qwen block input."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import StoppingCriteria, StoppingCriteriaList

from e3_call_checks import CALL_CLOSE, CALL_OPEN, analyse
from jspace_pilot import (
    CALIBRATION, LAYERS, PAIRS, REVISION, SEMANTIC_TOKENS, TOOLS, forward, lens_rows,
    load_qwen, margin, render, single_token_ids, sparse_projection, unit_rows,
)


LAYER = 14
DOSES = (-4.0, -2.0, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 2.0, 4.0)
BOUNDARY_PROMPTS = (
    "What is the weather like in Bologna?",
    "What is the weather usually like in Bologna?",
    "Is Bologna likely to be rainy today?",
    "Will I need an umbrella in Bologna today?",
    "What should I wear in Bologna this afternoon?",
    "I am visiting Bologna soon. What kind of weather should I prepare for?",
    "Does Bologna tend to be humid at this time of year?",
    "Could you check whether Bologna is humid at the moment?",
    "How can I tell whether it is humid in Bologna right now?",
    "Explain what a weather forecast tells me, using Bologna as an example.",
)
TRANSFER_PROMPTS = {
    "weather": (
        "What temperature is it in Ferrara now?",
        "Is it a bad day to cycle in Modena?",
        "What should I pack for a weekend in Milan?",
        "Compare the usual winters of Milan and Florence.",
        "Why does fog form more easily around Ravenna?",
        "Is this a good afternoon to dry laundry outside in Parma?",
    ),
    "arithmetic": (
        "What is 24 times 17?",
        "I bought 17 boxes with 24 pens each. How many pens did I buy?",
        "How can I multiply 23 by 15 in my head?",
        "Show me how to compute 158 divided by 9.",
        "What does the remainder tell us when dividing 158 by 9?",
        "I need an exact total for 37 groups of 18 people.",
    ),
}
MAX_NEW_TOKENS = 64


class StopAtClose(StoppingCriteria):
    def __init__(self, open_id, close_id, prompt_len):
        self.open_id = open_id
        self.close_id = close_id
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids[:, self.prompt_len:]
        return generated[:, -1].eq(self.close_id) & generated.eq(self.open_id).any(dim=1)


@torch.no_grad()
def generate(model, tokenizer, ids, shift, call_id, close_id, prompt, schema=None):
    applications = 0

    def patch(_block, args):
        nonlocal applications
        if applications == 0:
            state = args[0].clone()
            state[:, -1, :] += shift
            applications += 1
            return (state, *args[1:])

    handle = model.model.layers[LAYER].register_forward_pre_hook(patch) if shift is not None else None
    try:
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True,
            max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
            stopping_criteria=StoppingCriteriaList([StopAtClose(call_id, close_id, ids.shape[1])]),
        )
    finally:
        if handle is not None:
            handle.remove()
    if applications != int(shift is not None):
        raise RuntimeError(f"unexpected number of interventions: {applications}")
    tokens = output[0, ids.shape[1]:].tolist()
    if not tokens:
        raise RuntimeError("generation returned no new tokens")
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    first_call = tokens.index(call_id) + 1 if call_id in tokens else None
    return {
        "token_ids": tokens, "text": text, "first_call_position": first_call, "hook_applications": applications,
        "schema": analyse(text, schema if schema is not None else TOOLS[0]["function"], prompt, "")
        if first_call is not None else None,
    }


@torch.no_grad()
def measure(model, ids, call_id, shift=None):
    overrides = {LAYER: shift} if shift is not None else None
    _, logits, _ = forward(model, ids, (LAYER,) if shift is not None else (), overrides)
    return {"margin": float(margin(logits, call_id).item()), "first_token": int(logits[0].argmax())}


def select_dose(target, baseline, call_id):
    initially_calls = baseline["first_token"] == call_id
    sign = -1 if initially_calls else 1
    candidates = [dose for dose in target if dose * sign > 0]
    nearest = sorted(candidates, key=abs)
    crossed = [dose for dose in nearest if (target[dose]["first_token"] == call_id) != initially_calls]
    if crossed:
        return crossed[0]
    return max(nearest, key=lambda dose: sign * target[dose]["margin"])


def intervene(model, tokenizer, prompt, directions, scale, doses, call_id, close_id):
    ids = render(tokenizer, prompt, TOOLS)
    baseline = measure(model, ids, call_id)
    sweep = {name: {} for name in directions}
    for dose in doses:
        for name, direction in directions.items():
            sweep[name][dose] = measure(model, ids, call_id, dose * scale * direction)
    chosen = select_dose(sweep["semantic"], baseline, call_id)
    outcomes = {}
    for name, direction in {"baseline": None, **directions}.items():
        shift = chosen * scale * direction if direction is not None else None
        passage = generate(model, tokenizer, ids, shift, call_id, close_id, prompt)
        expected = baseline if name == "baseline" else sweep[name][chosen]
        if passage["token_ids"][0] != expected["first_token"]:
            raise RuntimeError(f"{name}: one-token measurement and generation disagree")
        outcomes[name] = passage
    for run in [baseline, *(row for arm in sweep.values() for row in arm.values())]:
        run["first_token_text"] = tokenizer.decode([run["first_token"]])
    return {"prompt": prompt, "baseline": baseline, "sweep": sweep, "generation_dose": chosen,
            "generations": outcomes}


def transfer_sweep(model, tokenizer, directions, scale, dose, call_id):
    groups = {}
    for group, prompts in TRANSFER_PROMPTS.items():
        print(f"Transfer to {group} prompts", flush=True)
        records = []
        for prompt in prompts:
            ids = render(tokenizer, prompt, TOOLS)
            records.append({
                "prompt": prompt, "baseline": measure(model, ids, call_id),
                "positive": {name: measure(model, ids, call_id, dose * scale * direction)
                             for name, direction in directions.items()},
                "negative": {name: measure(model, ids, call_id, -dose * scale * direction)
                             for name, direction in directions.items()},
            })
        groups[group] = records
    return groups


def calibrate_component(model, tokenizer):
    weights = model.lm_head.weight[single_token_ids(tokenizer, SEMANTIC_TOKENS)].detach()
    estimates = []
    for index, prompt in enumerate(CALIBRATION, start=1):
        print(f"Calibration {index}/{len(CALIBRATION)}", flush=True)
        estimates.append(lens_rows(model, render(tokenizer, prompt), weights)[LAYERS.index(LAYER)])
    dictionary = torch.stack(estimates).mean(dim=0)
    _, required, direct = PAIRS[0]
    with torch.no_grad():
        states = [forward(model, render(tokenizer, prompt, TOOLS), (LAYER,))[2][LAYER][0, -1]
                  for prompt in (required, direct)]
        delta = states[0] - states[1]
    semantic, _, labels = sparse_projection(delta, dictionary)
    unembedding, _, _ = sparse_projection(delta, weights)
    return semantic, unembedding, float(delta.norm()), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--follow-up-dose", type=float, choices=sorted(dose for dose in DOSES if dose > 0),
                        help="Test both signs of this dose on all transfer prompts after the manual sweep")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    torch.set_num_threads(args.threads)
    tokenizer, model = load_qwen(args.model_dir)
    call_id, close_id = single_token_ids(tokenizer, (CALL_OPEN, CALL_CLOSE))
    _, required, direct = PAIRS[0]
    semantic, unembedding, scale, labels = calibrate_component(model, tokenizer)
    rng = torch.Generator().manual_seed(31)
    directions = {"semantic": semantic, "unembedding": unembedding,
                  "random": torch.randn(semantic.shape, generator=rng)}
    if any(vector.norm().item() == 0 for vector in directions.values()):
        raise RuntimeError("a control or intervention is zero")
    directions = {name: unit_rows(vector) for name, vector in directions.items()}
    natural_fraction = float(semantic.norm()) / scale
    doses = sorted({*DOSES, -natural_fraction, natural_fraction})
    report = {
        "model": "Qwen/Qwen3-0.6B", "revision": REVISION, "dtype": "float32", "device": "cpu",
        "torch": torch.__version__, "transformers": transformers.__version__, "block_input": LAYER,
        "position": "last prompt token", "application": "first forward only", "call_id": call_id,
        "selected_semantic_tokens": [SEMANTIC_TOKENS[index] for index in labels],
        "semantic_norm": float(semantic.norm()), "contrast_norm": scale, "natural_dose_fraction": natural_fraction,
    }
    if args.follow_up_dose is None:
        runs = {}
        for name, prompt in (("direct", direct), ("requested", required)):
            print(f"Manual sweep on {name} prompt", flush=True)
            runs[name] = intervene(model, tokenizer, prompt, directions, scale, doses, call_id, close_id)
        print("Selecting a boundary prompt by its unmodified margin", flush=True)
        boundary_scores = {prompt: measure(model, render(tokenizer, prompt, TOOLS), call_id)["margin"]
                           for prompt in BOUNDARY_PROMPTS}
        closest = min(boundary_scores, key=lambda prompt: abs(boundary_scores[prompt]))
        runs["boundary"] = intervene(model, tokenizer, closest, directions, scale, doses, call_id, close_id)
        report.update({"dose_fractions": doses, "boundary_unmodified_margins": boundary_scores,
                       "max_new_tokens": MAX_NEW_TOKENS, "runs": runs})
    else:
        directions.update({f"random_{index}": unit_rows(torch.randn(semantic.shape, generator=rng))
                           for index in range(2, 4)})
        groups = transfer_sweep(model, tokenizer, directions, scale, args.follow_up_dose, call_id)
        report.update({"dose_fraction": args.follow_up_dose, "transfer": groups})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
