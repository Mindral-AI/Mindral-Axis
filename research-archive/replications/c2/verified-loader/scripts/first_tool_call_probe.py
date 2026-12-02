"""Phase 0, step 9: does Qwen3-1.7B want to call a tool?

For each prompt we render the official chat template with one example tool and
thinking disabled, run a single forward pass, and read the probability that the
very next token is `<tool_call>`. That position is the "decision position":
the model has read everything and must either open a tool call or start a
plain-text answer.

Metric (CLAUDE.md): log-odds of the call token, log p - log(1 - p).
Positive means "more likely to call than not", negative the opposite.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\first_tool_call_probe.py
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

import json
import math
import subprocess
import time
from pathlib import Path

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "first_tool_call_probe.yaml"

# The Windows console is often cp1252: never crash on a token it cannot print.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() if out.returncode == 0 else "no-commit-yet"
    except Exception:
        return "git-unavailable"


def main():
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    torch.manual_seed(cfg["seed"])

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available: torch was probably replaced by a CPU-only build. Stop and check.")
    device = "cuda"
    dtype = getattr(torch, cfg["dtype"])

    free_before, total = torch.cuda.mem_get_info()
    print(f"model {cfg['model_id']} @ {cfg['revision'][:12]} | dtype {cfg['dtype']} | device {device}")
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | git {git_commit()}")
    print(f"free VRAM before loading: {free_before / 1e9:.1f} of {total / 1e9:.1f} GB\n")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"], dtype=dtype)
    model = model.to(device).eval()
    print(f"loaded in {time.time() - t0:.1f} s | {model.config.num_hidden_layers} layers, hidden size {model.config.hidden_size}")

    # The decision token must be ONE token, otherwise the metric is meaningless.
    call_token = cfg["call_token"]
    call_id = tok.convert_tokens_to_ids(call_token)
    encoded = tok.encode(call_token, add_special_tokens=False)
    if encoded != [call_id]:
        sys.exit(f"{call_token!r} is not a single token for this tokenizer: {encoded}")
    print(f"decision token {call_token!r} -> id {call_id}\n")

    rows = []
    for i, item in enumerate(cfg["prompts"]):
        messages = [{"role": "user", "content": item["text"]}]
        text = tok.apply_chat_template(
            messages,
            tools=cfg["tools"],
            add_generation_prompt=True,
            enable_thinking=cfg["enable_thinking"],  # always explicit: Qwen3 thinks by default
            tokenize=False,
        )
        if i == 0:
            print("===== rendered prompt (first example) =====")
            print(text)
            print("===== end of rendered prompt =====\n")

        # The template already contains every special token: do not add more.
        inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits[0, -1]  # next-token scores at the decision position
        probs = torch.softmax(logits.float(), dim=-1)  # float32: bf16 is too coarse for small probabilities
        p = probs[call_id].item()
        p_clipped = min(max(p, 1e-12), 1 - 1e-12)
        log_odds = math.log(p_clipped) - math.log(1 - p_clipped)
        top = torch.topk(probs, 5)
        top_tokens = [(tok.decode([j]), round(v, 4)) for v, j in zip(top.values.tolist(), top.indices.tolist())]

        rows.append({
            "prompt": item["text"],
            "expect_call": item["expect_call"],
            "n_tokens": inputs["input_ids"].shape[1],
            "p_call": p,
            "log_odds": log_odds,
            "top5": top_tokens,
        })
        print(f"[{'CALL   ' if item['expect_call'] else 'NO CALL'}] p({call_token}) = {p:.4f} | log-odds = {log_odds:+.2f} | {item['text']}")
        print(f"          top-5 next tokens: {top_tokens}")

    peak = torch.cuda.max_memory_allocated() / 1e9
    free_after, _ = torch.cuda.mem_get_info()
    print(f"\npeak VRAM allocated by torch: {peak:.2f} GB | free VRAM now: {free_after / 1e9:.1f} of {total / 1e9:.1f} GB")

    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps({
        "model_id": cfg["model_id"],
        "revision": cfg["revision"],
        "dtype": cfg["dtype"],
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "git_commit": git_commit(),
        "seed": cfg["seed"],
        "enable_thinking": cfg["enable_thinking"],
        "call_token": call_token,
        "call_token_id": call_id,
        "peak_vram_gb": peak,
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
