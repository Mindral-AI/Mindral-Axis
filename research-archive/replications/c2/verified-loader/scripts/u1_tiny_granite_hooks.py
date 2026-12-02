"""U1: hook test on a tiny Granite 4.0 with random weights (no download, no real model).

Builds a 4-layer GraniteMoeHybrid with only attention layers and the same multipliers
as granite-4.0-micro (embedding 12, residual 0.22, logits scaling 10), then checks that
the tc_lib hooks behave on this architecture as they do on Qwen3:

  1. forward_last captures the block input of every layer, shape [rows, hidden];
  2. logits_to_keep=1 gives the same last-position logits as a full forward;
  3. the returned logits are already divided by logits_scaling
     (lm_head(final state) / 10), so thresholds apply to the returned values;
  4. overwriting a block input with itself leaves the logits unchanged (no-op);
  5. adding a vector to a block input changes the logits.

First run (inline, 26/11/2026): 2 and 4 gave max |diff| 0.0. Committed as a script on 27/11/2026.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/u1_tiny_granite_hooks.py
"""

import sys

import torch
from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

import tc_lib as lib


def main():
    lib.setup_console()
    torch.manual_seed(0)
    device = lib.pick_device()
    n_layers, vocab, hidden = 4, 512, 64
    cfg = GraniteMoeHybridConfig(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=128, shared_intermediate_size=128,
        num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
        layer_types=["attention"] * n_layers, num_local_experts=0, num_experts_per_tok=0,
        logits_scaling=10, residual_multiplier=0.22, embedding_multiplier=12, attention_multiplier=0.015625,
        position_embedding_type="rope", tie_word_embeddings=True)
    model = GraniteMoeHybridForCausalLM(cfg).to(torch.bfloat16).to(device).eval()
    print(f"device {lib.device_name()} | bf16 | layer 0 children: {[n for n, _ in model.model.layers[0].named_children()]}")

    ids = torch.randint(0, vocab, (1, 20)).to(device)
    results = {}

    logits, states = lib.forward_last(model, ids, capture_layers=range(n_layers))
    results["1 capture: every layer, shape [1, hidden]"] = (
        sorted(states) == list(range(n_layers)) and all(tuple(s.shape) == (1, hidden) for s in states.values()))

    with torch.inference_mode():
        full = model(input_ids=ids, use_cache=False).logits[:, -1].float().cpu()
        final = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        manual = (model.lm_head(final) / cfg.logits_scaling).float().cpu()
    d_keep = (logits - full).abs().max().item()
    d_scale = (logits - manual).abs().max().item()
    results[f"2 logits_to_keep=1 vs full forward, max |diff| {d_keep}"] = d_keep == 0.0
    results[f"3 returned logits = lm_head(state) / {cfg.logits_scaling}, max |diff| {d_scale}"] = d_scale == 0.0

    rows = torch.tensor([0], device=device)
    noop, _ = lib.forward_last(model, ids, replace={2: (rows, states[2])})
    d_noop = (noop - logits).abs().max().item()
    results[f"4 no-op replace at layer 2, max |diff| {d_noop}"] = d_noop == 0.0

    steer, _ = lib.forward_last(model, ids, replace={2: (rows, states[2] + 5 * torch.randn(1, hidden))})
    d_steer = (steer - logits).abs().max().item()
    results[f"5 adding a vector at layer 2 changes the logits, max |diff| {d_steer:.4f}"] = d_steer > 0

    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    passed = sum(results.values())
    print(f"{passed}/{len(results)} passed")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
