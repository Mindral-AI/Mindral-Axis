"""Trace the response to the verified intervention inside Qwen3 block 14."""

import argparse
import json
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import torch
import transformers

from jspace_intervene import LAYER, calibrate_component, measure
from jspace_pilot import REVISION, TOOLS, forward, load_qwen, render, single_token_ids, unit_rows


BRANCHES = ("residual", "attention", "mlp")
TOLERANCE = 0.001


@torch.no_grad()
def trace(model, ids, call_id, shift=None):
    block = model.model.layers[LAYER]
    values = {}

    def edit_input(_module, args):
        hidden = args[0]
        if shift is not None:
            hidden = hidden.clone()
            hidden[:, -1, :] += shift
        values["residual"] = hidden[0, -1]
        if shift is not None:
            return (hidden, *args[1:])

    def capture(name):
        def hook(_module, _args, output):
            tensor = output[0] if isinstance(output, (list, tuple)) else output
            values[name] = tensor[0, -1]
        return hook

    def capture_input(name):
        def hook(_module, args):
            values[name] = args[0][0, -1]
        return hook

    with ExitStack() as cleanup:
        cleanup.callback(block.register_forward_pre_hook(edit_input).remove)
        for name, module in (("attention", block.self_attn), ("mlp", block.mlp), ("output", block)):
            cleanup.callback(module.register_forward_hook(capture(name)).remove)
        for name, module in (("head_values", block.self_attn.o_proj), ("mlp_channels", block.mlp.down_proj)):
            cleanup.callback(module.register_forward_pre_hook(capture_input(name)).remove)
        measured = measure(model, ids, call_id)
    return values, measured


@torch.no_grad()
def replay(model, ids, call_id, shift):
    _, logits, _ = forward(model, ids, (LAYER + 1,), {LAYER + 1: shift})
    first = int(logits[0].argmax())
    competitors = logits[0].clone()
    competitors[call_id] = -torch.inf
    other = int(competitors.argmax())
    return {"margin": float(logits[0, call_id] - logits[0, other]),
            "call_logit": float(logits[0, call_id]), "other_logit": float(logits[0, other]),
            "other_token": other, "first_token": first}


def require_close(actual, expected, label):
    error = float((actual - expected).abs().max())
    if error > TOLERANCE:
        raise RuntimeError(f"{label} failed to reconstruct within tolerance: {error}")
    return error


def trace_replays(model, ids, call_id, clean, changed):
    deltas = {name: changed[name] - clean[name] for name in BRANCHES}
    total = sum(deltas.values())
    checks = {"residual_sum_max_error": require_close(total, changed["output"] - clean["output"], "block output")}

    replays = {}
    for count in range(len(BRANCHES) + 1):
        for names in combinations(BRANCHES, count):
            shift = sum((deltas[name] for name in names), torch.zeros_like(total))
            replays["+".join(names) or "none"] = replay(model, ids, call_id, shift)

    block = model.model.layers[LAYER]
    attn_projection = block.self_attn.o_proj.weight.detach()
    head_delta = (changed["head_values"] - clean["head_values"]).view(-1, block.self_attn.head_dim)
    head_weights = attn_projection.reshape(attn_projection.shape[0], *head_delta.shape)
    head_writes = torch.einsum("hd,mhd->hm", head_delta, head_weights)
    checks["attention_heads_max_error"] = require_close(head_writes.sum(dim=0), deltas["attention"], "head writes")
    head_replays = [
        {"head": index, "write_norm": float(head.norm()), **replay(model, ids, call_id, head)}
        for index, head in enumerate(head_writes)
    ]

    down = block.mlp.down_proj.weight.detach()
    act_delta = changed["mlp_channels"] - clean["mlp_channels"]
    checks["mlp_channels_max_error"] = require_close(down @ act_delta, deltas["mlp"], "MLP channel writes")
    largest = (down.norm(dim=0) * act_delta.abs()).topk(16).indices
    large_writes = down[:, largest] @ act_delta[largest]
    mlp_split = {
        "selected_channels": largest.tolist(),
        "selected": replay(model, ids, call_id, large_writes),
        "remaining": replay(model, ids, call_id, deltas["mlp"] - large_writes),
        "criterion": "largest norm of the change in a channel's output write for this prompt",
    }
    return {"branch_delta_norms": {name: float(delta.norm()) for name, delta in deltas.items()},
            "replays": replays, "head_replays": head_replays, "mlp_split": mlp_split, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manual-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    previous = json.loads(args.manual_report.read_text(encoding="utf-8"))
    if previous["revision"] != REVISION or previous["block_input"] != LAYER:
        parser.error("manual report has a different checkpoint or intervention layer")
    boundary = previous["runs"]["boundary"]
    dose = boundary["generation_dose"]
    torch.set_num_threads(args.threads)
    tokenizer, model = load_qwen(args.model_dir)
    call_id, = single_token_ids(tokenizer, ("<tool_call>",))
    semantic, _, scale, _ = calibrate_component(model, tokenizer)
    ids = render(tokenizer, boundary["prompt"], TOOLS)
    clean, base = trace(model, ids, call_id)
    changed, steered = trace(model, ids, call_id, dose * scale * unit_rows(semantic))
    result = trace_replays(model, ids, call_id, clean, changed)
    for label, measured, replayed, prior in (
        ("baseline", base, result["replays"]["none"], boundary["baseline"]),
        ("steered", steered, result["replays"]["residual+attention+mlp"], boundary["sweep"]["semantic"][str(dose)]),
    ):
        if abs(replayed["margin"] - measured["margin"]) > TOLERANCE or abs(prior["margin"] - measured["margin"]) > TOLERANCE:
            raise RuntimeError(f"{label} margin did not reproduce the direct measurement")
        if replayed["first_token"] != measured["first_token"] or prior["first_token"] != measured["first_token"]:
            raise RuntimeError(f"{label} first token did not reproduce the direct measurement")

    report = {
        "model": previous["model"], "revision": REVISION, "torch": torch.__version__,
        "transformers": transformers.__version__, "dtype": "float32", "device": "cpu",
        "block_input": LAYER, "block_replay_input": LAYER + 1,
        "prompt": boundary["prompt"], "dose_fraction": dose, "call_id": call_id,
        "baseline": base, "steered": steered, **result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
