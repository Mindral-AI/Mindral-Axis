"""Smoke test for the interpretability stack. Downloads nothing.

It builds two tiny models with random weights (a plain transformer in the
Qwen3 style and a hybrid linear-attention model in the Qwen3.5 style) and
checks that the four basic operations of the project work on this machine:
reading activations, ablating a sublayer, activation patching and steering.

Random weights mean the numbers have no scientific meaning: this only tests
that torch, transformers and nnsight work together here (and on the GPU).

Run:  .\\.venv\\Scripts\\python.exe smoke_test_hooks.py   (Windows)
      .venv/bin/python scripts/smoke_test_hooks.py      (macOS)

Device: cuda if available, then mps (Apple GPU), then cpu.
"""

import logging
import sys
import warnings

import torch
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

import nnsight
from nnsight import NNsight

warnings.simplefilter("ignore")
transformers.logging.set_verbosity_error()
logging.getLogger("nnsight").setLevel(logging.ERROR)

SEED = 0
VOCAB = 512
HIDDEN = 64
N_LAYERS = 8
SEQ_LEN = 20
TOL = 1e-4

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def first(x):
    """Module outputs are sometimes a tensor and sometimes a tuple."""
    return x[0] if isinstance(x, (tuple, list)) else x


def replace_first(old, new):
    """Return `new` in the same container shape as `old`."""
    return (new,) + tuple(old[1:]) if isinstance(old, (tuple, list)) else new


def build_models():
    torch.manual_seed(SEED)
    plain_cfg = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=2 * HIDDEN, num_hidden_layers=N_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    hybrid_cfg = Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=2 * HIDDEN, num_hidden_layers=N_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=4, linear_num_value_heads=4,
    )
    return {
        "plain transformer (Qwen3 style)": (Qwen3ForCausalLM(plain_cfg), None),
        "hybrid linear + full attention (Qwen3.5 style)": (Qwen3_5ForCausalLM(hybrid_cfg), hybrid_cfg.layer_types),
    }


def mixer_name(layer):
    """Name of the token-mixing sublayer: `linear_attn` (Gated DeltaNet) or `self_attn`."""
    children = dict(layer.named_children())
    return "linear_attn" if "linear_attn" in children else "self_attn"


def run_checks(title, model, layer_types, device):
    print(f"\n{title}")
    if layer_types:
        print(f"  layer types: {layer_types}")
    model = model.to(device).eval()
    nn = NNsight(model)
    layers = model.model.layers
    names = [mixer_name(layer) for layer in layers]
    targets = sorted({names.index(n) for n in set(names)})  # one layer per mixer type

    gen = torch.Generator().manual_seed(SEED)
    clean = torch.randint(0, VOCAB, (1, SEQ_LEN), generator=gen).to(device)
    corrupt = clean.clone()
    corrupt[0, 5:10] = torch.randint(0, VOCAB, (5,), generator=gen).to(device)
    mid = N_LAYERS // 2

    # 1) Read activations. Two nnsight rules found while testing this script:
    #    - inside a trace, modules must be accessed in forward order (layer 0 before layer 3);
    #    - no comprehensions inside a trace: the result silently stays unassigned. Use a plain loop.
    saved = {}
    with torch.inference_mode(), nn.trace(clean):
        for i in targets:
            saved[i] = getattr(nn.model.layers[i], names[i]).output.save()
        mlp_out = nn.model.layers[mid].mlp.output.save()
        resid_clean = nn.model.layers[mid].output.save()
        clean_logits = nn.lm_head.output.save()
    shapes_ok = all(first(saved[i]).shape == (1, SEQ_LEN, HIDDEN) for i in targets)
    shapes_ok = shapes_ok and first(mlp_out).shape == (1, SEQ_LEN, HIDDEN) and first(resid_clean).shape == (1, SEQ_LEN, HIDDEN)
    report("read sublayer, MLP and residual activations", shapes_ok, ", ".join(f"layer {i}: {names[i]}" for i in targets))

    # 2) Zero-ablate one sublayer per mixer type: the logits must change.
    for i in targets:
        with torch.inference_mode(), nn.trace(clean):
            module = getattr(nn.model.layers[i], names[i])
            out = module.output
            module.output = replace_first(out, torch.zeros_like(first(out)))
            ablated = nn.lm_head.output.save()
        delta = (ablated - clean_logits).abs().max().item()
        report(f"ablate layer {i} {names[i]}", delta > TOL, f"max logit change {delta:.3f}")

    # 3) Activation patching with a known answer: copying the whole residual stream
    #    of the clean run into the corrupted run must give back the clean logits.
    with torch.inference_mode(), nn.trace(corrupt):
        corrupt_logits = nn.lm_head.output.save()
    with torch.inference_mode(), nn.trace(corrupt):
        out = nn.model.layers[mid].output
        nn.model.layers[mid].output = replace_first(out, first(resid_clean))
        patched = nn.lm_head.output.save()
    before = (corrupt_logits - clean_logits).abs().max().item()
    after = (patched - clean_logits).abs().max().item()
    report("activation patching restores the clean run", before > TOL and after < TOL, f"distance before {before:.3f}, after {after:.6f}")

    # 4) Steering: a vector added at the last position must change only that position.
    vector = torch.randn(HIDDEN, generator=gen).to(device) * 0.5
    with torch.inference_mode(), nn.trace(clean):
        out = nn.model.layers[mid].output
        hidden = first(out).clone()
        hidden[:, -1, :] += vector
        nn.model.layers[mid].output = replace_first(out, hidden)
        steered = nn.lm_head.output.save()
    last = (steered[0, -1] - clean_logits[0, -1]).abs().max().item()
    others = (steered[0, :-1] - clean_logits[0, :-1]).abs().max().item()
    report("steering acts only on the chosen position", last > TOL and others < TOL, f"last position {last:.3f}, other positions {others:.6f}")


def main():
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | transformers {transformers.__version__} | nnsight {nnsight.__version__}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda} | bf16 {torch.cuda.is_bf16_supported()} | free VRAM {free / 1e9:.1f} of {total / 1e9:.1f} GB")
        device = "cuda"
    elif torch.backends.mps.is_available():
        # Apple GPU through Metal: memory is shared with the CPU, so there is no separate VRAM figure.
        try:
            torch.ones(2, 2, dtype=torch.bfloat16, device="mps").sum().item()
            bf16 = True
        except Exception:
            bf16 = False
        print(f"GPU: Apple MPS | bf16 {bf16} | recommended max GPU memory {torch.mps.recommended_max_memory() / 1e9:.2f} GB (unified memory)")
        device = "mps"
    else:
        print("GPU: NOT AVAILABLE. Running on CPU. On the project workstation this means torch is a CPU-only build: reinstall it with the CUDA backend.")
        device = "cpu"

    for title, (model, layer_types) in build_models().items():
        try:
            run_checks(title, model, layer_types, device)
        except Exception as error:  # report and continue with the next model
            report(f"{title}: unexpected error", False, f"{type(error).__name__}: {str(error)[:200]}")

    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} checks passed on {device}.")
    if device == "cpu":
        print("Note: the GPU was not tested.")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
