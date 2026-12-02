"""Read the vocabulary at block 14 with the Qwen final RMSNorm and output head."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers

from jspace_intervene import LAYER, calibrate_component
from jspace_pilot import REVISION, TOOLS, forward, load_qwen, render, single_token_ids, unit_rows
from jspace_restore import write_report


CASES = {
    "weather": "How can I tell whether it is humid in Bologna right now?",
    "arithmetic": "How do I figure out 17 percent of 320?",
}
DOSE = -0.1


def read_logits(logits, tokenizer, call_id):
    top = logits.topk(5)
    call_score = logits[call_id]
    competitors = logits.clone()
    competitors[call_id] = -torch.inf
    return {
        "top": [{"token_id": token, "text": tokenizer.decode([token]), "logit": float(value)}
                for token, value in zip(top.indices.tolist(), top.values.tolist())],
        "call_rank": 1 + int((logits > call_score).sum()),
        "call_margin": float(call_score - competitors.max()),
    }


@torch.no_grad()
def read_block(model, tokenizer, ids, call_id, shift=None):
    saved = {}
    block = model.model.layers[LAYER]

    def last_input(_module, args):
        saved["input"] = args[0][0, -1]
        if shift is not None:
            state = args[0].clone()
            state[:, -1, :] += shift
            saved["input"] = state[0, -1]
            return (state, *args[1:])

    def residual_after_attention(_module, args):
        saved["after_attention"] = args[0][0, -1]

    def block_output(_module, _args, value):
        saved["output"] = value[0, -1]

    with ExitStack() as cleanup:
        cleanup.callback(block.register_forward_pre_hook(last_input).remove)
        cleanup.callback(block.post_attention_layernorm.register_forward_pre_hook(residual_after_attention).remove)
        cleanup.callback(block.register_forward_hook(block_output).remove)
        _, final, _ = forward(model, ids, ())

    values = model.lm_head(model.model.norm(torch.stack(list(saved.values()))))
    report = {name: read_logits(logits, tokenizer, call_id) for name, logits in zip(saved, values)}
    report["final"] = read_logits(final[0], tokenizer, call_id)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    torch.set_num_threads(4)
    tokenizer, model = load_qwen(args.model_dir)
    call_id, = single_token_ids(tokenizer, ("<tool_call>",))
    semantic, _, scale, _ = calibrate_component(model, tokenizer)
    shift = DOSE * scale * unit_rows(semantic)
    results = {}
    for name, prompt in CASES.items():
        ids = render(tokenizer, prompt, TOOLS)
        results[name] = {"prompt": prompt, "baseline": read_block(model, tokenizer, ids, call_id),
                         "perturbed": read_block(model, tokenizer, ids, call_id, shift)}
    write_report(args.out, {"model": "Qwen/Qwen3-0.6B", "revision": REVISION, "block": LAYER,
                            "method": "final RMSNorm then lm_head on each residual",
                            "torch": torch.__version__, "transformers": transformers.__version__,
                            "device": "cpu", "dtype": "float32", "call_id": call_id,
                            "dose_fraction": DOSE, "results": results})


if __name__ == "__main__":
    main()
