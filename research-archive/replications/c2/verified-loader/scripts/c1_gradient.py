"""C1: gradient of the tool-call decision with respect to the residual state.

Vocabulary used in the comments (see also tc_lib.py):
- gradient: for a number that depends on a vector h (here the margin, or the
  log-odds of <tool_call>), the vector of its partial derivatives with respect
  to every coordinate of h. It points where a small push on h raises that
  number fastest, and (gradient . push) predicts the change for a small push.
- autograd: the PyTorch machinery that records the operations of a forward
  pass and then walks them backwards ("backward pass") to get a gradient.
- leaf tensor: the tensor we take the gradient with respect to. We cut h out
  of the forward pass ("detach"), mark it with requires_grad and feed it back.
- finite differences: the slow, assumption-free estimate of a derivative,
  (f(h + eps*e) - f(h - eps*e)) / (2*eps). It is the reference the gradient is
  tested against.

What `decision_gradients` does, for prompts of equal length:
1. one ordinary forward pass, without gradients, that records what every block
   from `layer` to the last one receives;
2. the state h = block input of `layer` at the last token becomes a leaf;
3. the blocks from `layer` to the last, the final norm and the output head are
   run again on that state ("partial forward"), with gradients on;
4. two backward passes give d margin / d h and d log-odds / d h.
The model parameters never receive a gradient. tc_lib.forward_last cannot be
used for this: it runs inside torch.inference_mode(), which forbids autograd.

Self-test on a tiny random model (downloads nothing), run from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\c1_gradient.py --self-test
"""

import argparse
import sys

import torch

import tc_lib as lib

CACHE_ARGUMENTS = ("cache", "past_key_values")


def freeze(model):
    """Switch off gradients for every parameter: we only ever differentiate with respect to a state."""
    model.requires_grad_(False)
    return model.eval()


def _first(x):
    """Module outputs are sometimes a tensor and sometimes a tuple."""
    return x[0] if isinstance(x, (tuple, list)) else x


def _replay_arguments(kwargs):
    """Keyword arguments of a block call, with any key/value cache switched off."""
    out = dict(kwargs)
    for name in CACHE_ARGUMENTS:
        if name in out:
            out[name] = None
    if "use_cache" in out:
        out["use_cache"] = False
    return out


def decision_gradients(model, ids, layer, call_id):
    """Gradients of the first-token decision with respect to the state at `layer`.

    ids: [rows, tokens], all rows the same length (no padding anywhere).
    The state h is the block input of `layer` at the last position, the same
    quantity that tc_lib.forward_last captures and overwrites.

    Returns a dict of CPU float32 tensors (and one float):
      state           [rows, hidden]  h
      grad_margin     [rows, hidden]  d margin / d h
      grad_log_odds   [rows, hidden]  d log-odds(<tool_call>) / d h
      margin, log_odds, tool_logit, best_other_id   [rows], from the partial forward
      full_margin     [rows]          margin of the ordinary forward pass
      logit_gap       float           largest |partial logit - full logit| over rows and vocabulary

    The margin is tool_logit minus the best other token, so its gradient is the
    gradient of a difference of two logits; which token is "the best other" is
    read at h itself (the margin has a kink where that token changes).
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("decision_gradients cannot run inside torch.inference_mode(): autograd is disabled there")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("the model has trainable parameters: call freeze(model) first")
    blocks = model.model.layers
    calls = {}

    def make_hook(index):
        def hook(_module, args, kwargs):
            if not args or not torch.is_tensor(args[0]) or args[0].ndim != 3:
                raise TypeError("decoder layer did not receive [rows, tokens, hidden] as its first argument")
            calls[index] = (args, kwargs)
        return hook

    handles = [blocks[i].register_forward_pre_hook(make_hook(i), with_kwargs=True) for i in range(layer, len(blocks))]
    try:
        with torch.no_grad():
            full = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    finally:
        for handle in handles:
            handle.remove()

    hidden = calls[layer][0][0]  # [rows, tokens, hidden], block input of `layer`
    h = hidden[:, -1, :].detach().float().clone().requires_grad_(True)  # the leaf: float32 whatever the model precision
    with torch.enable_grad():
        x = torch.cat([hidden[:, :-1, :], h.to(hidden.dtype).unsqueeze(1)], dim=1)
        for i in range(layer, len(blocks)):
            args, kwargs = calls[i]
            x = _first(blocks[i](x, *args[1:], **_replay_arguments(kwargs)))
        partial = model.lm_head(model.model.norm(x[:, -1:, :]))[:, -1, :]
        sc = lib.scores(partial, call_id)  # the same definitions of margin and log-odds as in E1-E5
        grad_margin, = torch.autograd.grad(sc["margin"].sum(), h, retain_graph=True)
        grad_log_odds, = torch.autograd.grad(sc["log_odds"].sum(), h)

    full_sc = lib.scores(full, call_id)
    return {
        "state": h.detach().cpu(),
        "grad_margin": grad_margin.float().cpu(),
        "grad_log_odds": grad_log_odds.float().cpu(),
        "margin": sc["margin"].detach().cpu(),
        "log_odds": sc["log_odds"].detach().cpu(),
        "tool_logit": sc["tool_logit"].detach().cpu(),
        "best_other_id": sc["best_other_id"].cpu(),
        "full_margin": full_sc["margin"].cpu(),
        "logit_gap": (partial.detach().float() - full.float()).abs().max().item(),
    }


# ---------------------------------------------------------------------------------------------- self-test
SEED = 0
VOCAB = 512
HIDDEN = 64
N_LAYERS = 8
LAYER = 5           # blocks 5-7 are replayed, like blocks 26-35 of the 36 of Qwen3-4B
SEQ_LEN = 20
N_PROMPTS = 8
CALL_ID = 7
WEIGHT_SCALE = 4.0  # the default random init is almost linear; larger weights make the test bite
EPS = 0.05          # finite-difference step (the states have a norm of a few units)

# Why float32 and no tighter float64 check: Qwen3RMSNorm and the attention softmax compute in float32
# whatever the model precision, so a float64 model still carries float32 rounding noise.


def build_tiny():
    """Same class as Qwen3-4B (Qwen3ForCausalLM), random weights, float32, nothing downloaded."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(SEED)
    config = Qwen3Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=2 * HIDDEN, num_hidden_layers=N_LAYERS,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    model = Qwen3ForCausalLM(config)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                p.mul_(WEIGHT_SCALE)
    return freeze(model.float())


def compare(gradient, fd):
    """(largest absolute error / largest gradient coordinate, cosine)."""
    gradient, fd = gradient.double(), fd.double()
    return ((gradient - fd).abs().max() / gradient.abs().max()).item(), torch.nn.functional.cosine_similarity(gradient, fd, dim=0).item()


def self_test(device):
    results = []

    def report(name, ok, detail=""):
        results.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    print(f"tiny random Qwen3 model, float32 on {device}: {N_LAYERS} blocks, hidden {HIDDEN}, state at block {LAYER}, last of {SEQ_LEN} tokens")
    model = build_tiny().to(device)
    ids = torch.randint(0, VOCAB, (N_PROMPTS, SEQ_LEN), generator=torch.Generator().manual_seed(SEED + 1)).to(device)

    out = decision_gradients(model, ids, LAYER, CALL_ID)
    ref_logits, ref_states = lib.forward_last(model, ids, capture_layers=[LAYER])
    ref = lib.scores(ref_logits, CALL_ID)
    state_gap = (out["state"] - ref_states[LAYER]).abs().max().item()
    report("the state is the one tc_lib.forward_last captures", state_gap < 1e-6, f"max difference {state_gap:.1e}, mean state norm {out['state'].norm(dim=-1).mean().item():.2f}")
    report("partial forward gives the logits of the full forward", out["logit_gap"] < 1e-4, f"max logit difference {out['logit_gap']:.1e}")
    score_gap = max((out[k] - ref[k]).abs().max().item() for k in ("margin", "log_odds", "tool_logit"))
    report("margin, log-odds and tool logit equal those of tc_lib", score_gap < 1e-4, f"max difference {score_gap:.1e}")
    report("no parameter received a gradient", all(p.grad is None and not p.requires_grad for p in model.parameters()))
    report("gradients are finite and not zero", all(torch.isfinite(out[k]).all() and (out[k].norm(dim=-1) > 0).all() for k in ("grad_margin", "grad_log_odds")))

    # The margin has a kink where the best other token changes. Finite differences are valid only away from it,
    # so the test prompt is the one whose best other token leads the runner-up by the most.
    others = ref_logits.clone()
    others[:, CALL_ID] = float("-inf")
    top2 = others.topk(2, dim=-1).values
    row = int((top2[:, 0] - top2[:, 1]).argmax())
    h0 = out["state"][row]

    def through_tc_lib(states):
        """The code path of every intervention in E1-E5: full forward with the state overwritten."""
        return lib.run_interventions(model, ids[row:row + 1], [(LAYER, s) for s in states], CALL_ID)

    eye = torch.eye(HIDDEN)
    plus, minus = through_tc_lib(h0 + EPS * eye), through_tc_lib(h0 - EPS * eye)
    stable = bool((torch.cat([plus["best_other_id"], minus["best_other_id"]]) == out["best_other_id"][row]).all())
    report("the best other token does not change inside the finite-difference step", stable,
           f"prompt {row}, lead over the runner-up {(top2[row, 0] - top2[row, 1]).item():.3f}")
    for key in ("margin", "log_odds"):
        fd = (plus[key] - minus[key]) / (2 * EPS)
        err, cosine = compare(out[f"grad_{key}"][row], fd)
        report(f"gradient of the {key} = finite differences through tc_lib", err < 1e-2 and cosine > 0.9999,
               f"relative error {err:.1e}, cosine {cosine:.6f}, gradient norm {out[f'grad_{key}'][row].norm().item():.3f}")

    # The test must be able to fail: far from h the decision is NOT the straight line the gradient describes.
    g = out["grad_log_odds"][row]
    push = 0.5 * h0.norm() * g / g.norm()
    measured = (through_tc_lib(torch.stack([h0 + push]))["log_odds"][0] - out["log_odds"][row]).item()
    predicted = (g @ push).item()
    report("the tiny model is not linear (a large push departs from the gradient's prediction)", abs(measured - predicted) > 0.02 * abs(predicted),
           f"push of half the state norm on the log-odds: predicted {predicted:+.3f}, measured {measured:+.3f}")

    alone = decision_gradients(model, ids[row:row + 1], LAYER, CALL_ID)
    gap = max((alone[k][0] - out[k][row]).abs().max().item() for k in ("grad_margin", "grad_log_odds"))
    report("rows of a batch are independent (one prompt alone = the same prompt in the batch)", gap < 1e-5, f"max difference {gap:.1e}")

    model.model.layers[0].mlp.gate_proj.weight.requires_grad_(True)
    try:
        decision_gradients(model, ids[:1], LAYER, CALL_ID)
        refused = False
    except RuntimeError:
        refused = True
    model.requires_grad_(False)
    report("a model with trainable parameters is refused", refused)

    print(f"\n{sum(results)}/{len(results)} checks passed.")
    return all(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="check the gradient on a tiny random model (downloads nothing)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    lib.setup_console()
    if not args.self_test:
        parser.error("this file is a library: the only command is --self-test")
    print(f"torch {torch.__version__}")
    sys.exit(0 if self_test(args.device) else 1)


if __name__ == "__main__":
    main()
