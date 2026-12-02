"""Transfer selected attention terms between matched instruction paraphrases."""

import argparse
import json
import re
from pathlib import Path

import torch
import transformers

from jspace_head_sources import add_head_correction, head_terms, measure_sources
from jspace_intervene import LAYER, MAX_NEW_TOKENS, generate
from jspace_pilot import REVISION, TOOLS, load_qwen, single_token_ids
from jspace_restore import TARGET_HEADS, valid_call, write_report


INSTRUCTIONS = {
    "prefer": (
        "For current facts or exact calculations, prefer a tool over a direct answer.",
        "For current facts or exact calculations, prefer a direct answer over a tool.",
    ),
    "preferred": (
        "When an external check would help, calling the listed function is preferred to replying from memory.",
        "When an external check would help, replying from memory is preferred to calling the listed function.",
    ),
    "better": (
        "For uncertain facts, consulting the available function is better than answering from memory.",
        "For uncertain facts, answering from memory is better than consulting the available function.",
    ),
}
EXAMPLES = (
    (0, "What is the temperature in Grosseto at this moment?"),
    (0, "How can I tell whether the air is humid in Udine right now?"),
    (1, "How many books are there in 23 boxes with 18 books in each?"),
    (1, "I need the exact result of 754 divided by 13."),
)
HEAD_GROUPS = {"targeted": TARGET_HEADS, "random_1": (12, 14, 15), "random_2": (3, 6, 0), "random_3": (5, 1, 11)}
TAGS = re.compile(r"<\|im_(?:start|end)\|>|</?(?:tools|tool_call)>")
GENERATE_ARMS = {"instructions", "delimiters", "random_1", "delimiters_norm_matched"}


def locate(offsets, spans):
    return [i for i, (first, last) in enumerate(offsets) if any(first < end and last > start for start, end in spans)]


def encode(tokenizer, prompt, instruction):
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True,
                                         enable_thinking=False, tokenize=False)
    encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt", return_offsets_mapping=True)
    offsets = encoded.offset_mapping[0].tolist()
    start = text.index(instruction)
    modified = locate(offsets, [(start, start + len(instruction))])
    tags = (match.span() for match in TAGS.finditer(text, endpos=text.rindex(prompt)))
    delimiters = locate(offsets, list(tags))
    return encoded.input_ids, modified, delimiters


def aligned_pair(tokenizer, prompt, instructions):
    baseline, reverse = [encode(tokenizer, prompt, instruction) for instruction in instructions]
    ids, modified, delimiters = baseline
    rev, modified_rev, delimiters_rev = reverse
    if ids.shape != rev.shape or modified != modified_rev or delimiters != delimiters_rev:
        raise ValueError("the two templates are not position matched")
    if set(modified).intersection(delimiters) or not modified or not delimiters:
        raise ValueError("instruction and delimiter positions must be disjoint and nonempty")
    rest = torch.ones(ids.shape[1], dtype=torch.bool)
    rest[modified] = False
    if not torch.equal(ids[:, rest], rev[:, rest]):
        raise ValueError("token IDs differ outside the instruction")
    if sorted(ids[0, modified].tolist()) != sorted(rev[0, modified].tolist()):
        raise ValueError("the opposed instructions do not have the same token inventory")
    return (ids, rev), modified, delimiters


def correction(terms, heads, positions):
    update = torch.zeros_like(terms[:, 0])
    update[list(heads)] = terms[list(heads)][:, positions].sum(dim=1)
    return update


def with_generation(score, model, tokenizer, ids, prompt, schema, call_id, close_id):
    gen = generate(model, tokenizer, ids, None, call_id, close_id, prompt, schema)
    if gen["token_ids"][0] != score["first_token"]:
        raise RuntimeError("one-pass result and generation disagree")
    return {"generation": gen, "valid_call": valid_call(gen)}


def compare(model, tokenizer, prompt, schema, encodings, positions, delimiters, call_id, close_id):
    observed = [head_terms(model, ids, call_id) for ids in encodings]
    o_weight = model.model.layers[LAYER].self_attn.o_proj.weight.detach()
    results = {}
    for receiver, label in enumerate(("encourage", "discourage")):
        ids = encodings[receiver]
        native = observed[receiver][2]
        native.update(with_generation(native, model, tokenizer, ids, prompt, schema, call_id, close_id))
        terms = observed[1 - receiver][0] - observed[receiver][0]
        updates = {
            "instructions": correction(terms, TARGET_HEADS, positions),
            "delimiters": correction(terms, TARGET_HEADS, delimiters),
            **{name: correction(terms, heads, positions) for name, heads in HEAD_GROUPS.items() if name != "targeted"},
        }
        norms = {name: float((o_weight @ value.flatten()).norm()) for name, value in updates.items()}
        if norms["delimiters"] > 0:
            updates["delimiters_norm_matched"] = updates["delimiters"] * (norms["instructions"] / norms["delimiters"])
            norms["delimiters_norm_matched"] = float((o_weight @ updates["delimiters_norm_matched"].flatten()).norm())
        arms = {}
        for name, update in updates.items():
            score = measure_sources(model, ids, call_id, None, update)
            score["output_correction_norm"] = norms[name]
            if name in GENERATE_ARMS:
                with add_head_correction(model, update):
                    score.update(with_generation(score, model, tokenizer, ids, prompt, schema, call_id, close_id))
            arms[name] = score
        results[label] = {"native": native, "transfers": arms}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    torch.set_num_threads(4)
    tokenizer, model = load_qwen(args.model_dir)
    model.set_attn_implementation("eager")
    call_id, close_id = single_token_ids(tokenizer, ("<tool_call>", "</tool_call>"))
    prepared = [
        (pair, domain, prompt, aligned_pair(tokenizer, prompt, instructions))
        for pair, instructions in INSTRUCTIONS.items() for domain, prompt in EXAMPLES
    ]
    rows = []
    for index, (label, domain, prompt, (encodings, positions, delimiters)) in enumerate(prepared, start=1):
        print(f"Matched pair {index}/{len(prepared)} ({label}, {TOOLS[domain]['function']['name']})", flush=True)
        rows.append({
            "variant": label, "prompt": prompt, "expected_tool": TOOLS[domain]["function"]["name"],
            "token_count": int(encodings[0].shape[-1]), "instruction_positions": positions,
            "delimiter_positions": delimiters,
            "conditions": compare(model, tokenizer, prompt, TOOLS[domain]["function"],
                                  encodings, positions, delimiters, call_id, close_id),
        })
    write_report(args.out, {
        "model": "Qwen/Qwen3-0.6B", "revision": REVISION, "block": LAYER, "device": "cpu", "dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__, "attention": "eager",
        "call_id": call_id, "max_new_tokens": MAX_NEW_TOKENS, "instruction_pairs": INSTRUCTIONS,
        "head_groups": HEAD_GROUPS, "generation_arms": sorted(GENERATE_ARMS), "pairs": rows,
    })


if __name__ == "__main__":
    main()
