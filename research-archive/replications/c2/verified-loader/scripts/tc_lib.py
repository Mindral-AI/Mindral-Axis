"""Shared helpers for the tool-call vector experiments (E1).

Vocabulary used in the comments:
- residual stream: the running vector each token carries through the network;
  every layer reads it and adds its own contribution to it.
- block input of layer L: the residual stream just before layer L runs.
- hook: a small function PyTorch calls when a module runs, which lets us read
  (capture) or overwrite (intervene on) what flows through that module.
- decision position: the last token of the prompt, where the model must choose
  between opening a tool call and answering in plain text.
"""

import os
import sys

# Must be set before transformers / huggingface_hub are imported.
# Windows (the workstation): default to its cache D:\hf, unchanged. Any other machine: HF_HOME must be set in the
# environment (path in machine.md); without it the model would be downloaded to a wrong folder, so stop here.
if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\hf")
elif not os.environ.get("HF_HOME"):
    sys.exit("HF_HOME is not set. On this machine set it before running any script (path in machine.md), "
             "e.g. export HF_HOME=~/hf")

import hashlib
import json
import subprocess
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]

_DEVICE = None


def pick_device():
    """Device for the model: cuda if available, then mps (Apple GPU), then cpu.

    CPU only with MINDRAL_ALLOW_CPU=1: without it the script stops, so a CPU-only
    torch build on the workstation still fails loudly instead of running slowly.
    No PYTORCH_ENABLE_MPS_FALLBACK: an op missing on MPS must raise, not fall back to CPU.
    """
    global _DEVICE
    if _DEVICE is None:
        if torch.cuda.is_available():
            _DEVICE = "cuda"
        elif torch.backends.mps.is_available():
            _DEVICE = "mps"
        elif os.environ.get("MINDRAL_ALLOW_CPU") == "1":
            _DEVICE = "cpu"
        else:
            sys.exit("CUDA is not available: torch was probably replaced by a CPU-only build. Stop and check. "
                     "(No MPS either. To run on CPU on purpose, set MINDRAL_ALLOW_CPU=1.)")
    return _DEVICE


def device_name():
    device = pick_device()
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    if device == "mps":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            chip = "unknown chip"
        return f"mps ({chip or 'unknown chip'})"
    return "cpu"


def setup_console():
    """The Windows console is often cp1252: never crash on a token it cannot print."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else "no-commit-yet"
    except Exception:
        return "git-unavailable"


def git_dirty():
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return bool(out.stdout.strip())
    except Exception:
        return None


def run_metadata(cfg):
    import transformers

    return {
        "experiment": cfg["experiment"],
        "model_id": cfg["model_id"],
        "revision": cfg["revision"],
        "dtype": cfg["dtype"],
        "device": device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "seed": cfg["seed"],
        "dataset_revision": cfg["dataset_revision"],
    }


def load_model(cfg):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    transformers.logging.disable_progress_bar()  # keep saved logs readable
    device = pick_device()  # stops here, as before, if there is no GPU and no explicit CPU opt-in
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    dtype = getattr(torch, cfg["dtype"])
    if device == "mps":
        # Unified memory: load the weights straight onto the GPU, avoiding a second full copy in RAM.
        model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"], dtype=dtype, device_map={"": "mps"})
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"], dtype=dtype)
        model = model.to(device)
    model = model.eval()

    call_id = tok.convert_tokens_to_ids(cfg["call_token"])
    if tok.encode(cfg["call_token"], add_special_tokens=False) != [call_id] or call_id != cfg["call_token_id"]:
        sys.exit(f"{cfg['call_token']!r} is not the single token {cfg['call_token_id']} for this tokenizer (got {call_id}).")
    return tok, model


def load_pairs(cfg):
    """Read the frozen prompt pairs and check every file against the manifest hash."""
    root = ROOT / cfg["pair_root"]
    pairs = []
    for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        item = {
            "sample_id": row["sample_id"],
            "split": row["split"],
            "clean_verb": row["clean_candidate"],
            "corrupt_verb": row["corrupt_candidate"],
            # Screening values recorded by the authors on THEIR target model.
            "manifest": {
                "clean_tool_logit": row["clean_tool_logit"],
                "corrupt_tool_logit": row["corrupt_tool_logit"],
                "clean_top1": row["clean_is_tool_top1"],
                "corrupt_top1": row["corrupt_is_tool_top1"],
            },
        }
        for side in ("clean", "corrupt"):
            raw = (root / row[f"{side}_relpath"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row[f"{side}_prompt_sha256"]:
                sys.exit(f"hash mismatch for {row['sample_id']} ({side}): the dataset files changed.")
            item[side] = raw.decode("utf-8")
        pairs.append(item)
    return pairs


def encode(tok, text):
    """The prompts are already rendered with the chat template: add no special tokens."""
    return tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(pick_device())


def scores(last_logits, call_id):
    """Decision metrics from next-token logits of shape [rows, vocab].

    - tool_logit: raw score of the call token (the authors' metric).
    - log_odds:   log p - log(1 - p) for the call token (the project metric).
    - margin:     tool_logit minus the best other token; top1 means margin > 0.
    """
    logits = last_logits.float()
    tool = logits[:, call_id]
    other = logits.clone()
    other[:, call_id] = float("-inf")
    best_other, best_other_id = other.max(dim=-1)
    log_p = tool - torch.logsumexp(logits, dim=-1)
    log_not_p = torch.logsumexp(other, dim=-1) - torch.logsumexp(logits, dim=-1)
    margin = tool - best_other
    return {
        "tool_logit": tool,
        "p": log_p.exp(),
        "log_odds": log_p - log_not_p,
        "margin": margin,
        "top1": margin > 0,  # an exact tie (possible in bf16) does not count as a call
        "best_other_id": best_other_id,
    }


@torch.inference_mode()
def forward_last(model, ids, capture_layers=(), replace=None):
    """One forward pass; returns next-token logits [rows, vocab] and captured states.

    ids:            [rows, tokens], all rows the same length (no padding anywhere).
    capture_layers: layers whose block input at the last position is returned
                    as states[L], float32 on CPU, shape [rows, hidden].
    replace:        {L: (row_indices, values[n, hidden])}; the block input of
                    layer L at the last position is overwritten for those rows.
                    This is the authors' "pre" hook convention.
    """
    layers = model.model.layers
    handles, states = [], {}

    def check(args):
        if not args or not torch.is_tensor(args[0]) or args[0].ndim != 3:
            raise TypeError("decoder layer did not receive [rows, tokens, hidden] as its first argument")
        return args[0]

    def make_capture(layer):
        def hook(_module, args):
            states[layer] = check(args)[:, -1, :].detach().float().cpu()
        return hook

    def make_replace(rows, values):
        def hook(_module, args):
            hidden = check(args).clone()
            hidden[rows, -1, :] = values.to(device=hidden.device, dtype=hidden.dtype)
            return (hidden, *args[1:])
        return hook

    for layer in capture_layers:
        handles.append(layers[layer].register_forward_pre_hook(make_capture(layer)))
    for layer, (rows, values) in (replace or {}).items():
        handles.append(layers[layer].register_forward_pre_hook(make_replace(rows, values)))
    try:
        out = model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return out.logits[:, -1, :].float().cpu(), states


def run_interventions(model, ids, specs, call_id, max_tokens=12000):
    """Score many interventions on ONE prompt by repeating it as rows of a batch.

    ids:   [1, tokens].
    specs: list of (layer, new_state[hidden]); row i runs the prompt with the
           block input of that layer, at the last position, set to new_state.
    Repeating the same prompt keeps every row the same length, so there is no
    padding and each row is exactly the single-prompt computation.
    """
    n_tokens = ids.shape[1]
    chunk = max(1, max_tokens // n_tokens)
    parts = []
    for start in range(0, len(specs), chunk):
        block = specs[start:start + chunk]
        by_layer = {}
        for row, (layer, value) in enumerate(block):
            by_layer.setdefault(layer, ([], []))
            by_layer[layer][0].append(row)
            by_layer[layer][1].append(value)
        replace = {
            layer: (torch.tensor(rows, device=ids.device), torch.stack(values))
            for layer, (rows, values) in by_layer.items()
        }
        logits, _ = forward_last(model, ids.expand(len(block), -1), replace=replace)
        parts.append(scores(logits, call_id))
    return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
