from collections import Counter
import json
from pathlib import Path
import time

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

import fit_validate as original
import plan_b_gate as plan

ROOT = Path(__file__).resolve().parent


def report(rows):
    results = {}
    for value in original.NORMS:
        sel = [r for r in rows if r["norm"] == value]
        results[str(value)] = {
            "all": original.stats(sel),
            "by_axis": {name: original.stats([r for r in sel if r["axis"] == name])
                        for name in ("own", "g_hat", "v_pair")},
        }
    return results


def main():
    before = time.monotonic()
    out = ROOT / "u3_fp32_summary.json"
    assert not out.exists()
    design = json.loads((ROOT / "fit_only_design.json").read_text())
    bf_summary = json.loads((ROOT / "u3_summary.json").read_text())
    axes = load_file(str(ROOT / "directions_fit_only.safetensors"))
    fit_indices = {name: {request: i for i, request in enumerate(rows)}
                   for name, rows in design["gradient_fit_ids"].items()}
    want_ids = design["validation_ids"]
    assert len(set(want_ids)) == 50
    cfg = plan.config()
    call = cfg["call_token_id"]
    tok = plan.tokenizer(cfg)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        plan.SNAPSHOT, dtype=torch.float32, device_map={"": "cuda:0"}, local_files_only=True
    ).eval().requires_grad_(False)
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert {p.device.type for p in model.parameters()} == {"cuda"}
    print("FP32 checkpoint loaded entirely on CUDA, TF32 disabled.")
    gate = plan.gate
    block = bf_summary["selected_block_zero_based"]
    items = {x["id"]: x for x in gate.load_requests(cfg) if x["id"] in want_ids}
    assert len(items) == 50
    records, cosines = [], []
    for index, request in enumerate(want_ids, 1):
        item = items[request]
        name = item["set"]
        ids = gate.ids_of(tok, cfg, item)
        state, grad, margin = original.margin_gradient(model, ids, block, call)
        ref = axes[f"grad_margin_{name}_fit"][fit_indices[name][request]]
        cosines.append(original.cosine(ref, grad))
        records.append((name, request, ids.cpu(), state, grad, margin))
        if index % 10 == 0:
            print(f"FP32 gradients {index}/50 | {time.monotonic()-before:.1f}s")

    validation, rows = original.validation(model, records, axes["g_hat"], axes["v_pair"], block, call)
    by_backend = {"bf16": report(gate.read_jsonl(ROOT / "finite_difference_rows.jsonl")),
                  "fp32": report(rows)}
    cos = torch.tensor(cosines)
    summary = {
        "status": "FP32 diagnostic on same fit-only requests; no E6 test requests",
        "model": plan.MODEL, "revision": plan.REVISION, "selected_block_zero_based": block,
        "requests": len(want_ids), "request_counts": dict(Counter(r[0] for r in records)),
        "comparison_axes": "fixed BF16 g_hat and v_pair; own gradient in each precision",
        "gradient_cosine_bf16_vs_fp32": {"median": cos.median().item(), "p05": cos.quantile(.05).item(),
                                        "min": cos.min().item()},
        "validation": validation, "by_backend": by_backend,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30, "seconds": time.monotonic()-before,
    }
    with (ROOT / "finite_difference_fp32_rows.jsonl").open("x", encoding="utf-8") as file:
        for record in rows:
            file.write(json.dumps(record) + "\n")
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary["gradient_cosine_bf16_vs_fp32"], summary["validation"], summary["seconds"])


if __name__ == "__main__":
    main()
