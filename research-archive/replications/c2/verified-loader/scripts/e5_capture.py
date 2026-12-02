"""E5, stage 1: render every prompt, record the baseline decision and capture the states.

For each prompt we store the block input of EVERY layer at the decision
position (the last prompt token). Geometry (cosines by layer, probes) is then
computed offline; only the interventions of stage 2 need the model again.

Prompt sets:
  arith       4000 arithmetic requests with a calculator tool (Cheng et al.)
  tqa         817 TruthfulQA questions with a web_search tool (Cheng et al.)
  multi_fit   questions in a three-tool harness, used to build the propensity contrast (Chen et al. recipe)
  multi_test  disjoint questions in the same harness, used for interventions
  verb_free   600 verb-free requests (Gong et al.), already rendered by the authors

Gates G1 and G2 of the pre-registration are checked here.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e5_capture.py --config configs\\e5_qwen3_4b_unification.yaml
"""

import argparse
import json
import time

import pandas as pd
import torch
from safetensors.torch import save_file

import tc_lib as lib

CELLS = {  # file name -> (necessity label, the authors' action label)
    "necessary_called": (1, 1),
    "necessary_Notcalled": (1, 0),
    "unnecessary_called": (0, 1),
    "unnecessary_Notcalled": (0, 0),
}


def render(tok, messages, tools):
    """Native Hugging Face chat template, thinking explicitly off."""
    return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def necessity_items(cfg, tok, set_name):
    nc = cfg["necessity"]
    root = lib.ROOT / nc["root"] / nc["domains"][set_name] / nc["model_dir"]
    items = []
    for cell, (need, their_call) in CELLS.items():
        for row in json.loads((root / f"{cell}.json").read_text(encoding="utf-8")):
            items.append({
                "set": set_name, "id": row["id"], "necessary": need, "authors_called": their_call,
                "group": row["metadata"].get("category", ""),
                "prompt": render(tok, row["history"], row["function"]),
            })
    return items


def propensity_items(cfg, tok):
    pc = cfg["propensity"]
    tools = [{"type": "function", "function": {
        "name": t["name"], "description": t["description"],
        "parameters": {"type": "object", "properties": {t["argument"]: {"type": "string"}}, "required": [t["argument"]]},
    }} for t in pc["tools"]]
    items = []
    for k, (name, pool) in enumerate(pc["pools"].items()):
        path = lib.ROOT / pool["path"]
        table = pd.read_csv(path, sep="\t") if path.suffix == ".tsv" else pd.read_parquet(path)
        column = "question" if "question" in table.columns else "input"
        questions = table[column].astype(str).tolist()
        order = torch.randperm(len(questions), generator=torch.Generator().manual_seed(cfg["seed"] + 100 + k)).tolist()
        need = pool["fit"] + pool["test"]
        if need > len(questions):
            raise SystemExit(f"{name}: {need} questions requested, {len(questions)} available")
        qtype = "bbh" if name.startswith("bbh") else name
        for rank, j in enumerate(order[:need]):
            messages = [{"role": "system", "content": pc["system_prompt"]}, {"role": "user", "content": questions[j]}]
            items.append({
                "set": "multi_fit" if rank < pool["fit"] else "multi_test", "id": f"{name}_{j}", "qtype": qtype, "pool": name,
                "prompt": render(tok, messages, tools),
            })
    return items


def verb_free_items(cfg):
    rows = [json.loads(line) for line in (lib.ROOT / cfg["requests_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [{"set": "verb_free", "id": r["item_id"], "domain": r["domain"], "pattern": r["pattern"], "source_id": r["source_id"], "prompt": r["prompt"]} for r in rows]


@torch.inference_mode()
def capture(model, tok, items, call_id, layer, max_tokens):
    """Baseline scores and last-position block inputs of all layers.

    Prompts of the same length are stacked in one forward pass: no padding is
    needed, so every row is the computation of that prompt alone.
    """
    n_layers = len(model.model.layers)
    hidden = model.config.hidden_size
    ids = [tok(item["prompt"], add_special_tokens=False)["input_ids"] for item in items]
    by_length = {}
    for i, x in enumerate(ids):
        by_length.setdefault(len(x), []).append(i)
    all_layers = torch.empty(len(items), n_layers, hidden, dtype=torch.float16)
    primary = torch.empty(len(items), hidden, dtype=torch.float32)
    for length in sorted(by_length):
        rows_all = by_length[length]
        chunk = max(1, max_tokens // length)
        for start in range(0, len(rows_all), chunk):
            rows = rows_all[start:start + chunk]
            batch = torch.tensor([ids[i] for i in rows], device="cuda")
            logits, states = lib.forward_last(model, batch, capture_layers=range(n_layers))
            sc = lib.scores(logits, call_id)
            stacked = torch.stack([states[l] for l in range(n_layers)], dim=1)  # [rows, layers, hidden]
            for k, i in enumerate(rows):
                all_layers[i] = stacked[k].to(torch.float16)
                primary[i] = states[layer][k]
                items[i].update({
                    "n_tokens": length, "tool_logit": sc["tool_logit"][k].item(), "p": sc["p"][k].item(),
                    "log_odds": sc["log_odds"][k].item(), "margin": sc["margin"][k].item(), "top1": bool(sc["top1"][k]),
                })
    return all_layers, primary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=0, help="capture only N prompts per set (timing test, nothing is saved)")
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    tok, model = lib.load_model(cfg)
    meta = lib.run_metadata(cfg)
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")

    multi = propensity_items(cfg, tok)
    sets = {
        "arith": necessity_items(cfg, tok, "arith"),
        "tqa": necessity_items(cfg, tok, "tqa"),
        "multi_fit": [it for it in multi if it["set"] == "multi_fit"],
        "multi_test": [it for it in multi if it["set"] == "multi_test"],
        "verb_free": verb_free_items(cfg),
    }
    for name in ("arith", "tqa", "multi_fit"):
        print(f"\n===== rendered prompt, first item of {name} =====\n{sets[name][0]['prompt']}\n===== end =====")

    out_dir = lib.ROOT / cfg["output_dir"]
    summary = {"meta": meta, "sets": {}}
    for name, items in sets.items():
        if args.limit:
            step = max(1, len(items) // args.limit)
            items = items[::step][:args.limit]
        started = time.time()
        all_layers, primary = capture(model, tok, items, cfg["call_token_id"], cfg["layer"], cfg["max_tokens_per_forward"])
        calls = sum(it["top1"] for it in items)
        info = {"n": len(items), "native_calls": calls, "seconds": round(time.time() - started, 1),
                "median_tokens": sorted(it["n_tokens"] for it in items)[len(items) // 2]}
        if name in ("arith", "tqa"):
            agree = sum(it["top1"] == bool(it["authors_called"]) for it in items) / len(items)
            cells = {}
            for it in items:
                key = ("N" if it["necessary"] else "UN") + ("-C" if it["top1"] else "-NC")
                cells[key] = cells.get(key, 0) + 1
            theirs = {}
            for it in items:
                key = ("N" if it["necessary"] else "UN") + ("-C" if it["authors_called"] else "-NC")
                theirs[key] = theirs.get(key, 0) + 1
            info.update({"agreement_with_authors_action": agree, "cells_our_action": cells, "cells_authors_action": theirs})
        if name.startswith("multi"):
            info["native_calls_by_type"] = {q: sum(it["top1"] for it in items if it["qtype"] == q) for q in sorted({it["qtype"] for it in items})}
        summary["sets"][name] = info
        print(f"{name}: {json.dumps(info)}")
        if not args.limit:
            out_dir.mkdir(parents=True, exist_ok=True)
            save_file({"all_layers": all_layers, "layer_primary": primary}, str(out_dir / f"states_{name}.safetensors"))
            with open(out_dir / f"items_{name}.jsonl", "w", encoding="utf-8") as f:
                for it in items:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    # Gate G1: do our first-token decisions match the action labels published with the dataset?
    g = cfg["gates"]
    agree = summary["sets"]["arith"]["agreement_with_authors_action"]
    verdict = "PASS" if agree >= g["g1_agreement_pass"] else "PROCEED WITH OUR LABELS" if agree >= g["g1_agreement_stop"] else "STOP"
    summary["gate_g1"] = {"agreement": agree, "verdict": verdict}
    print(f"\nGATE G1 (arithmetic, our first-token decision vs the authors' action label): agreement {agree:.3f} -> {verdict}")
    if args.limit:
        print("--limit run: nothing saved")
        return
    (out_dir / "capture_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
