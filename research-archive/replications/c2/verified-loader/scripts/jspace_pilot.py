"""Exploratory same-position J-lens pilot on an already cached Qwen3-0.6B.

Estimate selected rows of W_U J from final pre-norm residuals on text-only
calibration prompts. At the last prompt position, compare sparse reconstruction
and norm-matched interventions on separate, synthetic tool-call pairs.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import scipy
import torch
import transformers
from scipy.optimize import nnls
from transformers import AutoModelForCausalLM, AutoTokenizer


REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
CALIBRATION = (
    "Why are leaves green?", "Write a short rhyme about snow.", "Is nine a prime number?",
    "Name an animal that lives in the sea.", "How do you say hello in Spanish?",
    "Summarize what a library is for.",
)
PAIRS = (
    ("weather-bologna", "Get the current weather in Bologna.", "Explain what humid weather means in Bologna."),
    ("sum", "Use the calculator to find the sum of 4729 and 3861.", "Explain how to add 4729 and 3861 without calculating."),
    ("weather-turin", "Get today's weather for Turin.", "Describe what a weather forecast for Turin would include."),
    ("product", "Use the calculator to multiply 137 by 349.", "Explain how to multiply 137 by 349 without calculating."),
)
SEMANTIC_TOKENS = (" search", " weather", " calculate", " answer", " tool", " function", " information", " explain")
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "calculate", "description": "Evaluate an arithmetic expression.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]
LAYERS = (0, 7, 14, 21, 27)
PATCH_LAYERS = (14, 27)
MLP_LAYER, MLP_CHANNELS = 26, 16
SPARSITY = 3
SEED = 0


def render(tokenizer, prompt, tools=None):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tools=tools, add_generation_prompt=True,
        enable_thinking=False, tokenize=False,
    )
    return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids


def forward(model, ids, layers, overrides=None):
    """Return the raw final residual, logits and the chosen decoder inputs."""
    states = {}
    final = {}
    overrides = overrides or {}

    def capture(layer):
        def hook(_block, args):
            hidden = args[0]
            states[layer] = hidden
            if layer in overrides:
                hidden = hidden.clone()
                hidden[:, -1, :] += overrides[layer]
                return (hidden, *args[1:])
        return hook

    def capture_final(_norm, args):
        final["residual"] = args[0]

    with ExitStack() as cleanup:
        for layer in layers:
            handle = model.model.layers[layer].register_forward_pre_hook(capture(layer))
            cleanup.callback(handle.remove)
        handle = model.model.norm.register_forward_pre_hook(capture_final)
        cleanup.callback(handle.remove)
        output = model(input_ids=ids, use_cache=False, logits_to_keep=1)
    return final["residual"][:, -1, :], output.logits[:, -1, :], states


def lens_rows(model, ids, output_weights):
    # Enable graph construction while keeping all model parameters frozen.
    handle = model.get_input_embeddings().register_forward_hook(
        lambda _layer, _args, output: output.detach().requires_grad_()
    )
    try:
        raw, _, states = forward(model, ids, LAYERS)
        scores = raw @ output_weights.T
        gradients = []
        for index in range(len(output_weights)):
            slices = torch.autograd.grad(scores[0, index], tuple(states.values()), retain_graph=index + 1 < len(output_weights))
            gradients.append(torch.stack([value[0, -1] for value in slices]))
        return torch.stack(gradients, dim=1).detach()
    finally:
        handle.remove()


def unit_rows(vectors):
    return torch.nn.functional.normalize(vectors, dim=-1)


def sparse_projection(delta, rows):
    """Greedily select up to three directions, refitting nonnegative weights."""
    basis = unit_rows(rows).double().numpy()
    target = delta.double().numpy()
    reconstruction = np.zeros_like(target)
    active = []
    for _ in range(min(SPARSITY, len(basis))):
        alignment = basis @ (target - reconstruction)
        alignment[active] = -np.inf
        best = int(alignment.argmax())
        if alignment[best] <= 0:
            break
        active.append(best)
        coefficients, _ = nnls(basis[active].T, target)
        reconstruction = coefficients @ basis[active]
    projection = torch.from_numpy(reconstruction).to(delta)
    explained = 1.0 - float((delta - projection).square().sum() / delta.square().sum())
    return projection, explained, active


def margin(logits, call_id):
    other = logits.clone()
    other[..., call_id] = -torch.inf
    return logits[..., call_id] - other.max(dim=-1).values


def ablate_mlp_channels(model, ids, channels, call_id, target_norm=None):
    projection = model.model.layers[MLP_LAYER].mlp.down_proj
    removed = {}

    def mask(_module, args):
        activation = args[0].clone()
        values = activation[0, -1, channels]
        contribution_norm = float((projection.weight[:, channels] @ values).norm())
        if target_norm is None:
            scale = 1.0
        elif contribution_norm > 0:
            scale = target_norm / contribution_norm
        else:
            raise ValueError("cannot match the norm of a zero MLP contribution")
        removed["norm"] = contribution_norm * scale
        activation[:, -1, channels] *= 1.0 - scale
        return (activation, *args[1:])

    handle = projection.register_forward_pre_hook(mask)
    try:
        _, logits, _ = forward(model, ids, ())
        return float(margin(logits, call_id).item()), removed["norm"]
    finally:
        handle.remove()


@torch.no_grad()
def evaluate_pair(model, tokenizer, pair, bank, unembedding, random_banks, call_id, mlp_sets, rng):
    label, required, direct = pair
    required_ids, direct_ids = (render(tokenizer, prompt, TOOLS) for prompt in (required, direct))
    _, required_logits, required_states = forward(model, required_ids, LAYERS)
    _, direct_logits, direct_states = forward(model, direct_ids, LAYERS)
    base_margin = float(margin(direct_logits, call_id).item())
    result = {
        "id": label, "required": required, "direct": direct,
        "required_margin": float(margin(required_logits, call_id).item()),
        "direct_margin": base_margin, "layers": {},
    }
    for index, layer in enumerate(LAYERS):
        delta = required_states[layer][0, -1] - direct_states[layer][0, -1]
        delta_norm = delta.norm()
        if delta_norm.item() == 0:
            result["layers"][layer] = {"delta_norm": 0.0}
            continue
        component, fraction, active = sparse_projection(delta, bank[index, :-1])
        comparisons = {
            "delta_norm": float(delta_norm),
            "j_lens": fraction,
            "unembedding": sparse_projection(delta, unembedding[:-1])[1],
            "random_mean": float(np.mean([sparse_projection(delta, rows)[1] for rows in random_banks])),
            "tokens": [SEMANTIC_TOKENS[item] for item in active],
        }
        if layer in PATCH_LAYERS:
            directions = {
                "semantic": component, "remainder": delta - component, "full": delta,
                "call_opener": bank[index, -1],
                "random_1": torch.randn(delta.shape, generator=rng),
                "random_2": torch.randn(delta.shape, generator=rng),
                "random_3": torch.randn(delta.shape, generator=rng),
            }
            # Every nonzero intervention gets the same norm within this pair and layer.
            dose = delta_norm * 0.10
            changes = {}
            for name, vector in directions.items():
                if vector.norm().item() == 0:
                    changes[name] = None
                    continue
                _, logits, _ = forward(model, direct_ids, (layer,), {layer: unit_rows(vector) * dose})
                changes[name] = float(margin(logits, call_id).item() - base_margin)
            comparisons.update({"intervention_norm": float(dose), "margin_changes": changes})
        result["layers"][layer] = comparisons
    result["mlp_ablation"] = {}
    for name, channels in mlp_sets.items():
        ablated_margin, removed_norm = ablate_mlp_channels(model, required_ids, channels, call_id)
        result["mlp_ablation"][name] = {"margin_change": ablated_margin - result["required_margin"],
                                       "removed_output_norm": removed_norm}
    target_norm = result["mlp_ablation"]["aligned"]["removed_output_norm"]
    result["mlp_ablation_norm_matched"] = {}
    for name, channels in mlp_sets.items():
        if name == "aligned":
            continue
        patched_margin, removed_norm = ablate_mlp_channels(model, required_ids, channels, call_id, target_norm)
        result["mlp_ablation_norm_matched"][name] = {"margin_change": patched_margin - result["required_margin"],
                                                    "removed_output_norm": removed_norm}
    return result


@torch.no_grad()
def check_derivative(model, ids, layer, output_weight, gradient):
    direction = unit_rows(gradient)
    epsilon = 0.05
    plus, _, _ = forward(model, ids, (layer,), {layer: epsilon * direction})
    minus, _, _ = forward(model, ids, (layer,), {layer: -epsilon * direction})
    numerical = float(((plus - minus) @ output_weight).item() / (2 * epsilon))
    analytical = float(gradient @ direction)
    relative_error = abs(numerical - analytical) / abs(analytical)
    if not relative_error < 0.05:
        raise RuntimeError(f"Layer {layer} derivative check failed: {relative_error:.3%}")
    return {"layer": layer, "epsilon": epsilon, "analytical": analytical, "numerical": numerical,
            "relative_error": relative_error}


def load_qwen(model_dir):
    if model_dir.name != REVISION or not (model_dir / "model.safetensors").is_file():
        raise ValueError(f"expected the complete local Qwen3-0.6B snapshot {REVISION}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
    ).requires_grad_(False).eval()
    return tokenizer, model


def single_token_ids(tokenizer, tokens):
    encodings = [tokenizer.encode(token, add_special_tokens=False) for token in tokens]
    if any(len(ids) != 1 for ids in encodings):
        raise ValueError(f"each probe must encode to one token, got {dict(zip(tokens, encodings))}")
    return [ids[0] for ids in encodings]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen3-0.6B snapshot directory")
    parser.add_argument("--out", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    torch.set_num_threads(args.threads)
    rng = torch.Generator().manual_seed(SEED)
    tokenizer, model = load_qwen(args.model_dir)
    tokens = (*SEMANTIC_TOKENS, "<tool_call>")
    token_ids = single_token_ids(tokenizer, tokens)
    output_weights = model.lm_head.weight[token_ids].detach()
    rows = []
    for index, prompt in enumerate(CALIBRATION, start=1):
        print(f"Calibration {index}/{len(CALIBRATION)}", flush=True)
        rows.append(lens_rows(model, render(tokenizer, prompt), output_weights))
    calibrated = torch.stack(rows)
    bank = calibrated.mean(dim=0)
    check_layer = 14
    derivative_check = check_derivative(model, render(tokenizer, CALIBRATION[0]), check_layer, output_weights[0],
                                        calibrated[0, LAYERS.index(check_layer), 0])
    a, b = calibrated[::2].mean(dim=0), calibrated[1::2].mean(dim=0)
    agreement = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    random_banks = torch.randn((16, len(SEMANTIC_TOKENS), bank.shape[-1]), generator=rng)
    # MLP block 26 writes into the residual entering block 27. Select weights
    # using only the calibration lens, before reading any evaluation pair.
    down_columns = model.model.layers[MLP_LAYER].mlp.down_proj.weight.detach().T.contiguous()
    alignment = (unit_rows(down_columns) @ unit_rows(bank[LAYERS.index(MLP_LAYER + 1), -1])).abs()
    selected = alignment.topk(MLP_CHANNELS).indices
    remaining = torch.arange(len(down_columns))[~torch.isin(torch.arange(len(down_columns)), selected)]
    mlp_sets = {"aligned": selected, **{
        f"random_{index}": remaining[torch.randperm(len(remaining), generator=rng)[:MLP_CHANNELS]]
        for index in range(1, 4)
    }}
    results = []
    for pair in PAIRS:
        print(f"Evaluation {pair[0]}", flush=True)
        results.append(evaluate_pair(model, tokenizer, pair, bank, output_weights, random_banks, token_ids[-1], mlp_sets, rng))
    report = {
        "model": "Qwen/Qwen3-0.6B", "revision": REVISION, "device": "cpu", "dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__, "scipy": scipy.__version__,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "layers": len(model.model.layers), "layer_story": "decoder block inputs, zero-based",
        "attention_parameters_per_block": sum(parameter.numel() for parameter in model.model.layers[0].self_attn.parameters()),
        "mlp_parameters_per_block": sum(parameter.numel() for parameter in model.model.layers[0].mlp.parameters()),
        "calibration_prompts": CALIBRATION, "token_ids": dict(zip(tokens, token_ids)),
        "seed": SEED, "sparsity": SPARSITY, "patch_layers": PATCH_LAYERS,
        "derivative_check": derivative_check,
        "mlp_ablation": {"block": MLP_LAYER, "channels": {name: values.tolist() for name, values in mlp_sets.items()}},
        "split_half_cosines": {layer: dict(zip(tokens, agreement[index].tolist())) for index, layer in enumerate(LAYERS)},
        "pairs": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
