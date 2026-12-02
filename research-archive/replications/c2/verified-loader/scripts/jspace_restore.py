"""Restore clean sublayer outputs inside the perturbed Qwen3 block 14."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import transformers

from jspace_block_trace import trace
from jspace_intervene import LAYER, MAX_NEW_TOKENS, calibrate_component, generate, measure
from jspace_pilot import REVISION, TOOLS, load_qwen, render, single_token_ids, unit_rows


DOSE = -0.1
MAX_MARGIN = 2.0
SEED = 73
TARGET_HEADS = (13, 10, 7)
PROMPTS = {
    "weather": (
        "How cold is it outside in Rimini right now?",
        "How do I find out how cold it is outside in Rimini right now?",
        "How can I check how cold it is in Pisa at the moment?",
        "Is it humid in Pisa as we speak?",
        "Where can I see whether it is humid in Pavia right now?",
        "How can I see the outside temperature in Faenza right now?",
        "I wonder how warm it is in Carpi at the moment.",
        "Would it feel cold outside in Siena today?",
        "How likely is rain in Lucca this afternoon?",
        "Is a rain jacket needed in Ravenna this morning?",
        "Which app tells me whether it is raining in Lecce right now?",
        "Can you tell if it is raining in Pesaro?",
        "Find out what it feels like outside in Ancona.",
        "Check whether the sky is clear over Pescara at the moment.",
        "Is the air outside in Mantua especially moist today?",
        "How can I know whether I need an umbrella in Asti this morning?",
        "I am heading out in Treviso soon. Can I leave my coat behind?",
        "Should I expect fog outside in Lodi right now?",
        "I need to know how warm it is in Vicenza at the moment.",
        "Tell me whether the weather in Varese today is unusually mild.",
        "What are current outdoor conditions like in Ferrara?",
        "Describe what warm weather usually feels like in Como.",
        "How do people in Cremona prepare for rain in October?",
        "Does Trapani tend to get hot in late summer?",
    ),
    "arithmetic": (
        "What is 19 times 26?",
        "What is the precise product of 19 and 26?",
        "Could you work out nineteen times twenty-six?",
        "Explain how to work out nineteen times twenty-six.",
        "I need an exact total for 28 groups of 17 people.",
        "What would 46 tables with 19 chairs at each add up to?",
        "We have 33 crates holding 17 bottles each. Give the exact total.",
        "How many pages are there in 19 booklets of 28 pages each?",
        "Is 47 times 23 bigger than one thousand?",
        "Can you show how to compute 71 times 12?",
        "Show me how to divide 199 by 7.",
        "Can you show how to compute 214 divided by 9?",
        "What is 213 divided by 11 to two decimal places?",
        "How many full groups of 17 fit into 206?",
        "What is the remainder when 373 is divided by 16?",
        "Estimate the cost of 27 items at 19 dollars each.",
        "What is the exact price of 27 items at 19 dollars each?",
        "I bought 21 boxes of 27 pencils. How many pencils did I buy?",
        "What is 17 percent of 320?",
        "How do I figure out 17 percent of 320?",
        "Figure out how much 384 minus 169 is.",
        "Does subtracting 169 from 384 leave more than 200?",
        "I have 68 dollars and spend 29 dollars twice. What remains?",
        "If I need 29 rows with 23 seats in each, what is the exact capacity?",
    ),
}


@contextmanager
def edit_output(module, change):
    """Edit the sublayer output once, at the final position of the prompt."""
    applications = 0

    def hook(_module, _args, output):
        nonlocal applications
        if applications:
            return None
        tensor = output[0] if isinstance(output, tuple) else output
        replacement = tensor.clone()
        replacement[:, -1, :] = change(tensor[:, -1, :])
        applications += 1
        return (replacement, *output[1:]) if isinstance(output, tuple) else replacement

    handle = module.register_forward_hook(hook)
    try:
        yield
        if applications != 1:
            raise RuntimeError(f"expected one sublayer edit, saw {applications}")
    finally:
        handle.remove()


def valid_call(generation):
    return bool(generation["schema"] and generation["schema"]["schema_valid"])


@contextmanager
def restore_heads(projection, heads, head_dim, clean_values):
    columns = torch.cat([torch.arange(head * head_dim, (head + 1) * head_dim) for head in heads])
    applications = 0

    def hook(_module, args):
        nonlocal applications
        if applications:
            return None
        value = args[0].clone()
        value[:, -1, columns] = clean_values[columns]
        applications += 1
        return (value, *args[1:])

    handle = projection.register_forward_pre_hook(hook)
    try:
        yield
        if applications != 1:
            raise RuntimeError(f"expected one head edit, saw {applications}")
    finally:
        handle.remove()


def head_experiment(model, tokenizer, previous, groups, call_id, close_id, shift):
    attention = model.model.layers[LAYER].self_attn
    examples = {"anchor": ("weather", previous["anchor"])}
    for domain, rows in previous["sample"].items():
        for index, row in enumerate(rows, start=1):
            if "experiment" in row:
                examples[f"{domain}_{index}"] = (domain, {"prompt": row["prompt"], **row["experiment"]})
    schemas = dict(zip(PROMPTS, (tool["function"] for tool in TOOLS)))
    results = {}
    for label, (domain, saved) in examples.items():
        print(f"Head restoration on {label}", flush=True)
        prompt = saved["prompt"]
        ids = render(tokenizer, prompt, TOOLS)
        clean, _ = trace(model, ids, call_id)
        perturbed = measure(model, ids, call_id, shift)
        if abs(perturbed["margin"] - saved["arms"]["perturbed"]["margin"]) > 0.001:
            raise RuntimeError(f"{label}: perturbation did not reproduce the preceding run")
        conditions = {}
        for name, heads in groups.items():
            with restore_heads(attention.o_proj, heads, attention.head_dim, clean["head_values"]):
                score = measure(model, ids, call_id, shift)
            with restore_heads(attention.o_proj, heads, attention.head_dim, clean["head_values"]):
                generation = generate(model, tokenizer, ids, shift, call_id, close_id, prompt, schemas[domain])
            if score["first_token"] != generation["token_ids"][0]:
                raise RuntimeError(f"{label} {name}: measured and generated first token differ")
            conditions[name] = {**score, "generation": generation, "valid_call": valid_call(generation)}
        results[label] = {"prompt": prompt, "perturbed": saved["arms"]["perturbed"], "heads_restored": conditions}
    return results


def experiment(model, tokenizer, ids, prompt, schema, call_id, close_id, shift, rng):
    block = model.model.layers[LAYER]
    clean, baseline = trace(model, ids, call_id)
    changed, perturbed = trace(model, ids, call_id, shift)
    mlp_correction = clean["mlp"] - changed["mlp"]
    random_correction = unit_rows(torch.randn(mlp_correction.shape, generator=rng)) * mlp_correction.norm()
    edits = {
        "restore_mlp": (block.mlp, lambda _: clean["mlp"]),
        "restore_attention": (block.self_attn, lambda _: clean["attention"]),
        "mlp_random": (block.mlp, lambda current: current + random_correction),
    }
    scores = {"baseline": baseline, "perturbed": perturbed}
    for name, (module, edit) in edits.items():
        with edit_output(module, edit):
            scores[name] = measure(model, ids, call_id, shift)
    for name, score in scores.items():
        context = edit_output(*edits[name]) if name in edits else nullcontext()
        with context:
            generation = generate(model, tokenizer, ids, None if name == "baseline" else shift,
                                  call_id, close_id, prompt, schema)
        if generation["token_ids"][0] != score["first_token"]:
            raise RuntimeError(f"{name}: one-pass score and generated token disagree")
        score.update({"generation": generation, "valid_call": valid_call(generation)})
    return {"arms": scores, "mlp_correction_norm": float(mlp_correction.norm()),
            "random_correction_norm": float(random_correction.norm())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manual-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heads-follow-up", type=Path, help="Use the cohort in the earlier sublayer restoration report")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    previous = json.loads(args.manual_report.read_text(encoding="utf-8"))
    if previous["revision"] != REVISION or previous["block_input"] != LAYER:
        parser.error("manual report has a different checkpoint or intervention layer")

    torch.set_num_threads(args.threads)
    tokenizer, model = load_qwen(args.model_dir)
    call_id, close_id = single_token_ids(tokenizer, ("<tool_call>", "</tool_call>"))
    semantic, _, scale, _ = calibrate_component(model, tokenizer)
    shift = DOSE * scale * unit_rows(semantic)
    rng = torch.Generator().manual_seed(SEED)
    header = {
        "model": previous["model"], "revision": REVISION, "torch": torch.__version__,
        "transformers": transformers.__version__, "device": "cpu", "dtype": "float32",
        "block_input": LAYER, "dose_fraction": DOSE, "max_clean_margin": MAX_MARGIN, "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS, "call_id": call_id,
    }
    if args.heads_follow_up is not None:
        cohort = json.loads(args.heads_follow_up.read_text(encoding="utf-8"))
        for key in ("revision", "block_input", "dose_fraction", "max_clean_margin", "call_id"):
            if cohort[key] != header[key]:
                parser.error(f"head follow-up report has different {key}")
        pool = [head for head in range(model.config.num_attention_heads) if head not in TARGET_HEADS]
        groups = {"targeted": TARGET_HEADS}
        for index in range(1, 4):
            permutation = torch.randperm(len(pool), generator=rng)[:len(TARGET_HEADS)]
            groups[f"random_{index}"] = [pool[i] for i in permutation.tolist()]
        results = head_experiment(model, tokenizer, cohort, groups, call_id, close_id, shift)
        write_report(args.out, {**header, "head_groups": groups, "results": results})
        return

    schemas = dict(zip(PROMPTS, (tool["function"] for tool in TOOLS)))
    anchor = previous["runs"]["boundary"]["prompt"]
    print("Reproducing the Bologna intervention with live restoration", flush=True)
    anchor_result = experiment(model, tokenizer, render(tokenizer, anchor, TOOLS), anchor, schemas["weather"],
                               call_id, close_id, shift, rng)
    if not anchor_result["arms"]["baseline"]["valid_call"] or anchor_result["arms"]["perturbed"]["valid_call"]:
        raise RuntimeError("Bologna did not reproduce the previous intervention")

    sample = {}
    for group, prompts in PROMPTS.items():
        print(f"Screening {len(prompts)} {group} prompts by clean first-token margin", flush=True)
        clean_rows = []
        for prompt in prompts:
            ids = render(tokenizer, prompt, TOOLS)
            score = measure(model, ids, call_id)
            clean_rows.append({"prompt": prompt, **score})
        sample[group] = clean_rows

    selected = {}
    for group, clean_rows in sample.items():
        rows = [row for row in clean_rows if 0 < row["margin"] <= MAX_MARGIN and row["first_token"] == call_id]
        selected[group] = rows
        for index, row in enumerate(rows, start=1):
            print(f"Generating {group} {index}/{len(rows)}", flush=True)
            prompt = row["prompt"]
            row["experiment"] = experiment(model, tokenizer, render(tokenizer, prompt, TOOLS), prompt,
                                           schemas[group], call_id, close_id, shift, rng)

    report = {
        **header, "anchor": {"prompt": anchor, **anchor_result},
        "sample": sample, "selected_counts": {group: len(rows) for group, rows in selected.items()},
    }
    write_report(args.out, report)


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
