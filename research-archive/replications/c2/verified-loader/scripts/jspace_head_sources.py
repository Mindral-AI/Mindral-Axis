"""Localize which prompt positions contribute to the block 14 head response."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from jspace_intervene import LAYER, calibrate_component, measure
from jspace_pilot import REVISION, TOOLS, load_qwen, single_token_ids, unit_rows
from jspace_restore import TARGET_HEADS, write_report


def input_positions(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tools=TOOLS, add_generation_prompt=True,
        enable_thinking=False, tokenize=False,
    )
    start = text.rindex(prompt)
    end = start + len(prompt)
    encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt", return_offsets_mapping=True)
    groups = ["before_user" if last <= start else "after_user" if first >= end else "user_text"
              for first, last in encoded.offset_mapping[0].tolist()]
    return encoded.input_ids, groups


def head_terms(model, ids, call_id, shift=None):
    attention = model.model.layers[LAYER].self_attn
    saved = {}

    def values(_module, _args, output):
        saved["values"] = output[0].reshape(ids.shape[1], model.config.num_key_value_heads, attention.head_dim)

    def probabilities(_module, _args, output):
        saved["probabilities"] = output[1][0, :, -1]

    def projection_input(_module, args):
        saved["projection_input"] = args[0][0, -1]

    with ExitStack() as cleanup:
        cleanup.callback(attention.v_proj.register_forward_hook(values).remove)
        cleanup.callback(attention.register_forward_hook(probabilities).remove)
        cleanup.callback(attention.o_proj.register_forward_pre_hook(projection_input).remove)
        score = measure(model, ids, call_id, shift)
    repeated_values = saved["values"].transpose(0, 1).repeat_interleave(attention.num_key_value_groups, dim=0)
    terms = saved["probabilities"].unsqueeze(-1) * repeated_values
    torch.testing.assert_close(terms.sum(dim=1).flatten(), saved["projection_input"], atol=1e-5, rtol=1e-5)
    return terms, saved["probabilities"], score


@contextmanager
def add_head_correction(model, correction):
    applications = 0

    def patch(_module, args):
        nonlocal applications
        if applications:
            return None
        state = args[0].clone()
        state[:, -1, :] += correction.flatten()
        applications += 1
        return (state, *args[1:])

    handle = model.model.layers[LAYER].self_attn.o_proj.register_forward_pre_hook(patch)
    try:
        yield
        if applications != 1:
            raise RuntimeError(f"expected one attention correction, saw {applications}")
    finally:
        handle.remove()


def measure_sources(model, ids, call_id, shift, correction):
    with add_head_correction(model, correction):
        return measure(model, ids, call_id, shift)


def inspect_prompt(model, tokenizer, saved, call_id, shift):
    ids, groups = input_positions(tokenizer, saved["prompt"])
    clean, clean_weights, _ = head_terms(model, ids, call_id)
    changed, new_weights, score = head_terms(model, ids, call_id, shift)
    if abs(score["margin"] - saved["perturbed"]["margin"]) > 0.001:
        raise RuntimeError("the eager attention implementation did not reproduce the perturbation")

    deltas = torch.zeros_like(clean)
    deltas[list(TARGET_HEADS)] = (clean - changed)[list(TARGET_HEADS)]
    patched = {group: measure_sources(model, ids, call_id, shift, deltas[:, [g == group for g in groups]].sum(dim=1))
               for group in ("before_user", "user_text", "after_user")}
    patched["all"] = measure_sources(model, ids, call_id, shift, deltas.sum(dim=1))
    expected = saved["heads_restored"]["targeted"]
    if abs(patched["all"]["margin"] - expected["margin"]) > 0.001 or patched["all"]["first_token"] != expected["first_token"]:
        raise RuntimeError("summed source terms did not reproduce the targeted head restoration")

    attention = model.model.layers[LAYER].self_attn
    projection = attention.o_proj.weight.detach().view(-1, model.config.num_attention_heads, attention.head_dim)
    strongest = {}
    for head in TARGET_HEADS:
        magnitude = (deltas[head] @ projection[:, head].T).norm(dim=1)
        strongest[head] = [
            {"position": pos, "token": tokenizer.decode([int(ids[0, pos])]), "region": groups[pos],
             "write_change_norm": float(magnitude[pos]), "clean_attention": float(clean_weights[head, pos]),
             "perturbed_attention": float(new_weights[head, pos])}
            for pos in magnitude.topk(5).indices.tolist()
        ]
    return {"prompt": saved["prompt"], "perturbed": score, "source_restoration": patched,
            "strongest_write_changes": strongest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--head-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    prior = json.loads(args.head_report.read_text(encoding="utf-8"))
    if prior["revision"] != REVISION or prior["block_input"] != LAYER or tuple(prior["head_groups"]["targeted"]) != TARGET_HEADS:
        parser.error("head report has a different model, layer or targeted group")
    torch.set_num_threads(4)
    tokenizer, model = load_qwen(args.model_dir)
    call_id, = single_token_ids(tokenizer, ("<tool_call>",))
    semantic, _, scale, _ = calibrate_component(model, tokenizer)
    shift = prior["dose_fraction"] * scale * unit_rows(semantic)
    model.set_attn_implementation("eager")
    results = {}
    for label, saved in prior["results"].items():
        print(f"Tracing source positions on {label}", flush=True)
        results[label] = inspect_prompt(model, tokenizer, saved, call_id, shift)
    write_report(args.out, {"model": prior["model"], "revision": REVISION, "block_input": LAYER,
                            "dose_fraction": prior["dose_fraction"], "target_heads": TARGET_HEADS, "results": results})


if __name__ == "__main__":
    main()
