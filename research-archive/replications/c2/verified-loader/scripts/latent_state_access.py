"""Test an abstract latent variable before downstream tasks are specified."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from jspace_pilot import REVISION, load_qwen, single_token_ids, unit_rows
from jspace_restore import write_report


LAYERS = (7, 14, 21, 27)
WRITER = 13
MARKER = "Checkpoint"
CALIBRATION = (
    "The desk note records digit {digit}. The attached seal has a {shape}.",
    "Remember the library ticket number {digit}. Its symbol is a {shape}.",
    "The archive labels this packet with digit {digit} and a {shape}.",
    "The logbook states that the recorded digit is {digit}. It also shows a {shape}.",
)
EVALUATION = (
    ("In the museum inventory, the recorded digit is {digit}. A {shape} is drawn beside it.", "circle"),
    ("A test card gives the recorded digit as {digit}. The figure next to the digit is a {shape}.", "star"),
)
FIT_DIGITS = (1, 2, 7, 8)
TEST_PAIRS = ((3, 6), (4, 5))
QUERIES = {
    "threshold": "If the recorded digit is below 5, reply {left}. If it is 5 or above, reply {right}.",
    "lookup": "Look up the recorded digit. List [0, 1, 2, 3, 4] maps to {left}. "
              "List [5, 6, 7, 8, 9] maps to {right}.",
    "shape": "Look at the recorded figure. A circle maps to {left}. A star maps to {right}.",
}
SEED = 48
LARGER_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def choose_device(requested):
    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError(f"CUDA was requested but is unavailable in PyTorch {torch.__version__}")
    return "cuda" if requested == "cuda" or (requested == "auto" and available) else "cpu"


def load_checkpoint(path, device):
    choices = {
        REVISION: ("Qwen/Qwen3-0.6B", "model.safetensors"),
        LARGER_REVISION: ("Qwen/Qwen3-1.7B", "model.safetensors.index.json"),
    }
    checkpoint = choices.get(path.name)
    if checkpoint is None or not (path / checkpoint[1]).is_file():
        raise ValueError("expected a complete, pinned Qwen3-0.6B or Qwen3-1.7B snapshot")
    model_id, _ = checkpoint
    if path.name == REVISION and device == "cpu":
        tokenizer, model = load_qwen(path)
        return model_id, tokenizer, model
    if device == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("this CUDA device does not support bfloat16")
        torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.bfloat16,
        **({"device_map": {"": "cuda:0"}} if device == "cuda" else {}),
    ).requires_grad_(False).eval()
    return model_id, tokenizer, model


def execution_metadata(model):
    info = {"device": str(model.device), "dtype": str(model.dtype).removeprefix("torch."),
            "torch": torch.__version__, "transformers": transformers.__version__}
    if model.device.type == "cuda":
        info.update(gpu=torch.cuda.get_device_name(model.device),
                    peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(model.device))
    return info


def encode(tokenizer, scene, shape, digit, query):
    prefix = scene.format(digit=digit, shape=shape)
    prompt = f"{prefix}\nA clock is on the wall. The window is open.\n{MARKER}:\n{query}\nReply with only the letter."
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    start = rendered.index(MARKER)
    end = start + len(MARKER)
    positions = [index for index, (left, right) in enumerate(encoded.offset_mapping[0].tolist())
                 if left < end and right > start]
    if not positions:
        raise RuntimeError("could not find the checkpoint")
    return encoded.input_ids, positions[-1]


@torch.no_grad()
def capture(model, ids, position, include_writer=False):
    states = {}
    writes = {}

    def keep(target, key):
        def hook(_module, args):
            target[key] = args[0][0, position].detach().to(device="cpu", dtype=torch.float32)
        return hook

    with ExitStack() as cleanup:
        for layer in LAYERS:
            cleanup.callback(model.model.layers[layer].register_forward_pre_hook(keep(states, layer)).remove)
        if include_writer:
            writer = model.model.layers[WRITER]
            for key, module in (("incoming", writer), ("attention", writer.self_attn.o_proj),
                                ("mlp", writer.mlp.down_proj)):
                cleanup.callback(module.register_forward_pre_hook(keep(writes, key)).remove)
        scores = model(input_ids=ids.to(model.device), use_cache=False, logits_to_keep=1).logits[:, -1, :]
    return states, scores[0].to(device="cpu", dtype=torch.float32), writes


def fit_axes(model, tokenizer):
    grouped = {layer: [[], []] for layer in LAYERS}
    for scene in CALIBRATION:
        for digit in FIT_DIGITS:
            for shape in ("circle", "star"):
                ids, checkpoint = encode(tokenizer, scene, shape, digit, "What was the recorded digit?")
                states, _, _ = capture(model, ids, checkpoint)
                for layer, state in states.items():
                    grouped[layer][int(digit >= 5)].append(state)
    axes = {}
    for layer, groups in grouped.items():
        low, high = (torch.stack(values).mean(dim=0) for values in groups)
        axis = unit_rows(high - low)
        axes[layer] = axis, (high + low) @ axis / 2
    return axes


@torch.no_grad()
def edited_scores(model, ids, position, layer, shifts):
    ids = ids.to(model.device)
    shifts = shifts.to(model.device)

    def forward_with_edits(edits):
        def patch(_module, args):
            edited = args[0].clone()
            edited[:, position, :] = edited[:, position, :].float() + edits
            return (edited, *args[1:])

        batch = ids.expand(edits.shape[0], -1)
        with model.model.layers[layer].register_forward_pre_hook(patch):
            return model(input_ids=batch, use_cache=False, logits_to_keep=1).logits[:, -1, :]

    # Batch-size changes alter CUDA BF16 rounding on this checkpoint. Match
    # the batch size of each intervention to that of the native measurement.
    if model.device.type == "cuda":
        logits = torch.cat([forward_with_edits(edit) for edit in shifts.split(1)])
    else:
        logits = forward_with_edits(shifts)
    return logits.to(device="cpu", dtype=torch.float32)


def read_score(scores, label_ids, left, right):
    return {"margin_right_minus_left": float(scores[label_ids[right]] - scores[label_ids[left]]),
            "argmax": int(scores.argmax())}


def writer_contributions(model, writes, axis, high_low):
    writer = model.model.layers[WRITER]
    device_axis = axis.to(model.device)
    projected_head_columns = (writer.self_attn.o_proj.weight.detach().float().T @ device_axis).cpu()
    head_terms = ((writes[1]["attention"] - writes[0]["attention"]) * projected_head_columns).view(
        model.config.num_attention_heads, writer.self_attn.head_dim).sum(dim=1)
    projected_mlp_columns = (writer.mlp.down_proj.weight.detach().float().T @ device_axis).cpu()
    mlp_terms = (writes[1]["mlp"] - writes[0]["mlp"]) * projected_mlp_columns
    incoming = (writes[1]["incoming"] - writes[0]["incoming"]) @ axis
    error = float((incoming + head_terms.sum() + mlp_terms.sum() - high_low @ axis).abs())
    tolerance = 0.001 if writer.mlp.down_proj.weight.dtype == torch.float32 else 0.05
    if error > tolerance:
        raise RuntimeError(f"the layer 13 writer decomposition had residual error {error}")
    return {"residual_in": float(incoming), "attention_heads": head_terms.tolist(),
            "mlp_channels": mlp_terms.tolist(), "reconstruction_error": error}


def study_pair(model, tokenizer, scene, shape, digits, axes, label_ids, rng):
    reference = None
    cases = []
    tolerance = 0.001 if model.dtype == torch.float32 else 0.125
    for task, spec in QUERIES.items():
        for left, right in (("A", "B"), ("B", "A")):
            query = spec.format(left=left, right=right)
            encodings = [encode(tokenizer, scene, shape, digit, query) for digit in digits]
            (low_ids, position), (high_ids, high_position) = encodings
            if high_position != position or high_ids.shape != low_ids.shape or int((low_ids != high_ids).sum()) != 1:
                raise RuntimeError("the counterfactual inputs must differ by exactly one digit token")
            trace = [capture(model, ids, pos, include_writer=reference is None) for ids, pos in encodings]
            if reference is None:
                reference = trace
                layer14_diff = trace[1][0][14] - trace[0][0][14]
                writing = writer_contributions(model, [observation[2] for observation in trace], axes[14][0], layer14_diff)
            results = []
            for recipient, (ids, pos) in enumerate(encodings):
                states, native, _ = trace[recipient]
                for layer in LAYERS:
                    torch.testing.assert_close(states[layer], reference[recipient][0][layer], rtol=1e-4, atol=1e-4)
                expected = int(shape == "star") if task == "shape" else recipient
                expected_label = (left, right)[expected]
                row = {"digit": digits[recipient], "expected": label_ids[expected_label], "native": read_score(native, label_ids, left, right),
                       "layers": {}}
                for layer, (axis, center) in axes.items():
                    delta = trace[1 - recipient][0][layer] - states[layer]
                    component = (delta @ axis) * axis
                    random = unit_rows(torch.randn(axis.shape, generator=rng)) * component.norm()
                    edits = torch.stack((torch.zeros_like(delta), component, random, delta - component, delta))
                    scores = edited_scores(model, ids, pos, layer, edits)
                    torch.testing.assert_close(scores[0, list(label_ids.values())], native[list(label_ids.values())],
                                               atol=tolerance, rtol=0.0)
                    if scores[0].argmax() != native.argmax():
                        raise RuntimeError("the unedited batch row changed the first token")
                    row["layers"][layer] = {
                        "probe_predicts_high": bool(states[layer] @ axis > center),
                        "component_norm": float(component.norm()),
                        "scores": {arm: read_score(value, label_ids, left, right) for arm, value in
                                   zip(("zero_shift", "axis", "random", "remainder", "full"), scores)},
                    }
                results.append(row)
            cases.append({"task": task, "left": left, "right": right, "cases": results})
    return {"scene": scene, "shape": shape, "digit_pair": digits, "cases": cases, "layer13_writes": writing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    torch.set_num_threads(4)
    if args.model_dir.name != REVISION:
        parser.error("the digit pilot uses the pinned Qwen3-0.6B checkpoint")
    model_id, tokenizer, model = load_checkpoint(args.model_dir, choose_device(args.device))
    label_ids = dict(zip(("A", "B"), single_token_ids(tokenizer, ("A", "B"))))
    print("Fitting each direction at the checkpoint before the task", flush=True)
    axes = fit_axes(model, tokenizer)
    rng = torch.Generator().manual_seed(SEED)
    results = []
    for index, (scene, shape) in enumerate(EVALUATION, start=1):
        for digits in TEST_PAIRS:
            print(f"Testing scene {index}/{len(EVALUATION)}, digits {digits}", flush=True)
            results.append(study_pair(model, tokenizer, scene, shape, digits, axes, label_ids, rng))
    write_report(args.out, {
        "model": model_id, "revision": REVISION, **execution_metadata(model), "layers": LAYERS,
        "fit_digits": FIT_DIGITS, "fit_scenes": CALIBRATION, "queries": QUERIES, "seed": SEED,
        "label_ids": label_ids, "evaluation": results,
    })


if __name__ == "__main__":
    main()
