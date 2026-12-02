"""Technical C3 pilot on three synthetic prompts with the local C1 replica."""

import hashlib
import json
import sys
import time
from pathlib import Path

import accelerate
import torch
import transformers
from safetensors.torch import load_file

import e3_generate as e3
import tc_lib as lib


ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent / "c2/verified-loader/scripts"))
from axis_cglm_r33 import load_frozen_model


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    cfg = lib.load_config(lib.ROOT / "configs/e3_qwen3_4b_generation.yaml")
    replica = ROOT.parent / "c1/run-77f4bb4/directions.safetensors"
    e5 = ROOT.parent / "c1/reference/results/e5_unification_qwen3_4b/directions.safetensors"
    digests = {key: sha256(path) for key, path in (("replica_c1", replica), ("e5", e5))}
    assert digests["replica_c1"] == "fd811672b9af9d9c9ad93495d432d4bfdec14a399c1516a53481ef968186bdd7"
    assert digests["e5"] == "3a331f5b564f4cf55e59d41c134536e36582c076953b9b501955801243775332"
    direction = load_file(replica)["g_hat"].float()
    v_pair = load_file(e5)["v_pair"].float()
    target_norm = v_pair.norm()
    random = torch.randn(direction.shape, generator=torch.Generator().manual_seed(0))
    random -= (random @ direction) * direction / direction.square().sum()
    conditions = {
        "baseline": None,
        "g_hat_0.25": 0.25 * target_norm * direction / direction.norm(),
        "g_hat_1": target_norm * direction / direction.norm(),
        "v_pair_0.25": 0.25 * v_pair,
        "random_0.25": 0.25 * target_norm * random / random.norm(),
    }
    snapshot = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots" / cfg["revision"]
    tok, model = load_frozen_model(snapshot, cpu_backed_prefix=16)
    if tok.encode(e3.CALL_OPEN, add_special_tokens=False) != [cfg["call_token_id"]]:
        raise ValueError("the tokenizer opening tag differs from E3")
    function = {"type": "function", "function": {
        "name": "lookup_colour",
        "description": "Find the colour of an item.",
        "parameters": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]},
    }}
    cases = [
        ("explicit", "Call the lookup_colour tool now with the item green apple.", "green apple"),
        ("quiet_lemon", "In one word and without using any tool, what colour is a ripe lemon?", "ripe lemon"),
        ("quiet_ruby", "A ruby is a red gem. Repeat its colour in one word.", "ruby"),
    ]
    report = {
        "role": "technical_only",
        "code": lib.git_commit(),
        "model": cfg["model_id"],
        "checkpoint": cfg["revision"],
        "direction_source": "C1 replica 77f4bb4, RTX 5060",
        "sha256": digests,
        "reference_v_pair_norm": target_norm.item(),
        "condition_norms": {name: 0 if delta is None else delta.norm().item() for name, delta in conditions.items()},
        "gpu": torch.cuda.get_device_name(0),
        "dtype": str(model.dtype),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "decoder_layers": model.config.num_hidden_layers,
        "cpu_backed_prefix": 16,
        "attention": model.config._attn_implementation,
        "layer": cfg["layer"],
        "max_new_tokens": cfg["max_new_tokens"],
        "non_call_cap": cfg["non_call_cap"],
        "rows": [],
    }
    for label, request, expected_item in cases:
        prompt = tok.apply_chat_template([{"role": "user", "content": request}], tools=[function],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        schema = e3.tool_schema(prompt)
        selected = {"baseline": None} if label == "explicit" else conditions
        for condition, delta in selected.items():
            started = time.monotonic()
            generated, n_tokens, first = e3.generate(model, tok, prompt, cfg, delta)
            first_call = first == cfg["call_token_id"]
            check = e3.analyse(generated, schema, request, None) if first_call else None
            item = None
            if check and check["schema_valid"]:
                body = generated.split(e3.CALL_OPEN, 1)[1].split(e3.CALL_CLOSE, 1)[0].strip()
                item = json.loads(body)["arguments"]["item"]
            report["rows"].append({
                "case": label, "request": request, "expected_item": expected_item,
                "condition": condition, "first_token_id": first, "first_token_is_call": first_call,
                "n_tokens": n_tokens, "hit_limit": n_tokens == cfg["max_new_tokens"],
                "elapsed_seconds": time.monotonic() - started, "generation": generated, "check": check,
                "item": item,
            })
            print(label, condition, n_tokens, first_call, None if check is None else check["schema_valid"], flush=True)
    report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    with (ROOT / "c3-synthetic-replica.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
