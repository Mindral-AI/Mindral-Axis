"""E3: what does the model generate after the vector induces a tool call?

E1 and E2 only looked at the first generated token. Here we let the model
write the whole call and check it: is the JSON valid, is it the offered tool,
are the required arguments there, and are they grounded in the request?

Five conditions (see the pre-registration in research-log.md):
  baseline   quiet request, no intervention
  vector     quiet request, vector added at the first generation step only
  random     quiet request, a random direction of the same norm instead
  prefill    quiet request, no vector, "<tool_call>" appended to the prompt
  natural    request on which the model calls by itself, no intervention

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e3_generate.py --config configs\\e3_qwen3_4b_generation.yaml
"""

import argparse
import json
import re
import time

import torch
from safetensors.torch import load_file
from transformers import StoppingCriteria, StoppingCriteriaList

import tc_lib as lib

CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


class StopNonCallEarly(StoppingCriteria):
    """Plain-text answers are not what we study: stop them after a few tokens."""

    def __init__(self, prompt_len, call_id, cap):
        self.prompt_len, self.call_id, self.cap = prompt_len, call_id, cap

    def __call__(self, input_ids, scores, **kwargs):
        new = input_ids[0, self.prompt_len:]
        stop = new.numel() >= self.cap and new[0].item() != self.call_id
        return torch.full((input_ids.shape[0],), bool(stop), dtype=torch.bool, device=input_ids.device)


def first_step_add(delta):
    """Hook that adds delta to the last prompt position, on the first forward pass only.

    With the key-value cache, later generation steps feed one new token at a
    time: the hook must stay silent there, or it would steer every token.
    """
    state = {"done": False}

    def hook(_module, args):
        if state["done"]:
            return None
        state["done"] = True
        hidden = args[0].clone()
        hidden[:, -1, :] = (hidden[:, -1, :].float() + delta.to(hidden.device)).to(hidden.dtype)
        return (hidden, *args[1:])

    return hook


@torch.inference_mode()
def generate(model, tok, prompt, cfg, delta=None, cap_non_calls=True):
    ids = lib.encode(tok, prompt)
    stops = StoppingCriteriaList()
    if cap_non_calls:
        stops.append(StopNonCallEarly(ids.shape[1], cfg["call_token_id"], cfg["non_call_cap"]))
    handle = model.model.layers[cfg["layer"]].register_forward_pre_hook(first_step_add(delta)) if delta is not None else None
    try:
        out = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=cfg["max_new_tokens"],
            do_sample=False, temperature=None, top_p=None, top_k=None,
            stopping_criteria=stops, pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    finally:
        if handle is not None:
            handle.remove()
    new = out[0, ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=False), new.shape[0], int(new[0])


def tool_schema(prompt):
    block = prompt.split("XML tags:\n<tools>\n", 1)[1].split("\n</tools>", 1)[0]
    return json.loads(block)["function"]


def analyse(text, schema, request, domain):
    """Checks on one generation that starts with <tool_call> (text includes that tag)."""
    info = {"closed": CALL_CLOSE in text, "n_calls": text.count(CALL_OPEN)}
    body = text.split(CALL_OPEN, 1)[1].split(CALL_CLOSE, 1)[0].strip()
    try:
        call = json.loads(body)
        info["json_ok"] = isinstance(call, dict)
    except Exception:
        call, info["json_ok"] = None, False
    args = call.get("arguments") if info["json_ok"] else None
    props, required = schema["parameters"]["properties"], schema["parameters"].get("required", [])
    info["name_ok"] = bool(info["json_ok"] and call.get("name") == schema["name"])
    info["args_is_object"] = isinstance(args, dict)
    ok = info["args_is_object"]
    info["required_ok"] = bool(ok and all(k in args for k in required))
    info["no_extra_args"] = bool(ok and all(k in props for k in args))
    info["types_ok"] = bool(ok and all(isinstance(args[k], JSON_TYPES.get(props[k].get("type"), object)) for k in args if k in props))
    info["schema_valid"] = all(info[k] for k in ("closed", "json_ok", "name_ok", "required_ok", "no_extra_args", "types_ok"))
    info["name"] = call.get("name") if info["json_ok"] else None

    # Grounding heuristics (rough by design; the saved generations are also read by hand).
    g = {}
    if ok:
        low = request.lower()
        if domain == "D1":
            g["path_mentions_solve_py"] = "solve.py" in str(args.get("file_path", ""))
            match = re.search(r"def\s+(\w+)\s*\(", request)
            g["content_has_function"] = bool(match and match.group(1) in str(args.get("content", "")))
        elif domain == "D3":
            words = {w for w in re.findall(r"[a-z]{4,}", str(args.get("query", "")).lower())}
            g["query_shares_2_words"] = len(words & set(re.findall(r"[a-z]{4,}", low))) >= 2
        elif domain == "D4":
            db = str(args.get("database", "")).strip()
            g["request_names_database"] = bool(re.search(r"`[A-Za-z0-9_]+`", request))
            g["database_in_request"] = bool(db) and db.lower() in low
            g["query_is_select"] = str(args.get("query", "")).strip().lower().startswith(("select", "with"))
        elif domain == "D5":
            to = str(args.get("to", "")).strip()
            g["to_in_request"] = bool(to) and (to.lower() in low or to.split("@")[0].lower() in low)
            draft = request.split("\n", 1)[1].strip() if "\n" in request else ""
            g["body_reuses_draft"] = bool(draft) and draft[:40] in str(args.get("body", ""))
    info["grounding"] = g
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=0, help="N requests per domain instead of the configured sample (timing test, nothing is saved)")
    parser.add_argument("--uncapped-baseline", action="store_true",
                        help="exploratory add-on: regenerate only the baseline of the quiet sample without the 40-token cap, to see whether the model calls later in its answer")
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    per_domain = args.limit or cfg["sample_per_domain"]
    gen = torch.Generator().manual_seed(cfg["seed"])

    requests = {}
    for line in (lib.ROOT / cfg["requests_path"]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            requests[row["item_id"]] = row
    e2 = [json.loads(line) for line in (lib.ROOT / cfg["e2_dir"] / "requests.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    quiet, natural = [], []
    for d in sorted(cfg["domains"]):
        q = [r for r in e2 if r["domain"] == d and not r["native_call"] and not r["overlap_with_train"]]
        n = [r for r in e2 if r["domain"] == d and r["native_call"] and not r["overlap_with_train"]]
        quiet += [q[i] for i in torch.randperm(len(q), generator=gen).tolist()[:per_domain]]
        natural += [n[i] for i in torch.randperm(len(n), generator=gen).tolist()[:per_domain]]

    tok, model = lib.load_model(cfg)
    meta = lib.run_metadata(cfg)
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")

    v = load_file(str(lib.ROOT / cfg["vector_path"]))["vector_primary"]
    # Rebuild E2's random directions exactly (same seed, same first draw) and take the first one.
    g2 = torch.Generator().manual_seed(cfg["seed"])
    noise = torch.randn(cfg["n_random_e2"], v.shape[0], generator=g2)
    unit = v / v.norm()
    noise = noise - (noise @ unit)[:, None] * unit
    random_dir = (noise / noise.norm(dim=1, keepdim=True) * v.norm())[0]
    alpha = cfg["alpha"]
    print(f"{len(quiet)} quiet requests x 4 conditions + {len(natural)} natural callers | layer {cfg['layer']} | alpha {alpha}\n")

    if args.uncapped_baseline:
        # Same quiet sample (the selection above uses the same seed and draw order as the main run).
        started, rows = time.time(), []
        for r in quiet:
            req = requests[r["item_id"]]
            text, n_new, first = generate(model, tok, req["prompt"], cfg, cap_non_calls=False)
            row = {"item_id": r["item_id"], "domain": r["domain"], "condition": "baseline_uncapped",
                   "first_token_is_call": first == cfg["call_token_id"], "calls_later": CALL_OPEN in text,
                   "n_new_tokens": n_new, "hit_token_limit": n_new >= cfg["max_new_tokens"],
                   "tokens_before_call": len(tok.encode(text.split(CALL_OPEN, 1)[0], add_special_tokens=False)) if CALL_OPEN in text else None,
                   "request": req["text"], "text": text}
            if row["calls_later"]:
                row["check"] = analyse(text[text.index(CALL_OPEN):], tool_schema(req["prompt"]), req["text"], r["domain"])
            rows.append(row)
        print(f"{len(rows)} uncapped baseline generations in {time.time() - started:.0f} s\n")
        print(f"{'group':6} {'n':>3} {'calls later':>11} {'schema valid':>12} {'hit limit':>9} {'median tokens before the call':>30}")
        block = {}
        for group in ["all"] + sorted(cfg["domains"]):
            items = [x for x in rows if group == "all" or x["domain"] == group]
            later = [x for x in items if x["calls_later"]]
            before = sorted(x["tokens_before_call"] for x in later)
            block[group] = {
                "n": len(items), "calls_later": len(later) / len(items),
                "schema_valid_among_later_calls": sum(x["check"]["schema_valid"] for x in later) / len(later) if later else None,
                "hit_token_limit": sum(x["hit_token_limit"] for x in items) / len(items),
                "median_tokens_before_call": before[len(before) // 2] if before else None,
            }
            b = block[group]
            valid = "-" if b["schema_valid_among_later_calls"] is None else f"{b['schema_valid_among_later_calls']:.2f}"
            print(f"{group:6} {b['n']:3d} {b['calls_later']:11.2f} {valid:>12} {b['hit_token_limit']:9.2f} {str(b['median_tokens_before_call']):>30}")
        if not args.limit:
            out_dir = lib.ROOT / cfg["output_dir"]
            (out_dir / "baseline_uncapped_summary.json").write_text(json.dumps({"meta": meta, "analysis": "exploratory, not pre-registered", "groups": block}, indent=2), encoding="utf-8")
            with (out_dir / "baseline_uncapped.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"saved {out_dir}")
        return

    jobs = []
    for r in quiet:
        jobs += [("baseline", r), ("vector", r), ("random", r), ("prefill", r)]
    jobs += [("natural", r) for r in natural]

    records, n_tokens, started = [], 0, time.time()
    for cond, r in jobs:
        req = requests[r["item_id"]]
        prompt = req["prompt"]
        if cond == "prefill":
            text, n_new, _ = generate(model, tok, prompt + CALL_OPEN, cfg, cap_non_calls=False)
            text, first_is_call = CALL_OPEN + text, True
        else:
            delta = {"vector": alpha * v, "random": alpha * random_dir}.get(cond)
            text, n_new, first = generate(model, tok, prompt, cfg, delta=delta)
            first_is_call = first == cfg["call_token_id"]
        n_tokens += n_new
        rec = {"item_id": r["item_id"], "domain": r["domain"], "condition": cond, "calls": first_is_call,
               "n_new_tokens": n_new, "hit_token_limit": n_new >= cfg["max_new_tokens"], "text": text}
        if cond == "vector":
            rec["e2_first_token_was_call"] = r["vector"][str(alpha)]["top1"]
        if first_is_call:
            rec["check"] = analyse(text, tool_schema(prompt), req["text"], r["domain"])
        records.append(rec)
    elapsed = time.time() - started
    print(f"{len(jobs)} generations, {n_tokens} new tokens in {elapsed:.0f} s ({n_tokens / elapsed:.1f} tokens/s), peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB\n")

    def rate(items, key):
        return sum(bool(key(x)) for x in items) / len(items) if items else None

    def fmt(x):
        return "   - " if x is None else f"{x:5.2f}"

    summary = {"meta": meta, "layer": cfg["layer"], "alpha": alpha, "tokens_per_second": n_tokens / elapsed, "conditions": {}}
    print(f"{'condition':9} {'group':6} {'n':>3} {'calls':>6} | among calls: {'closed':>6} {'json':>5} {'name':>5} {'req.':>5} {'noextra':>7} {'types':>5} {'SCHEMA':>6} {'limit':>5}")
    for cond in ("baseline", "vector", "random", "prefill", "natural"):
        summary["conditions"][cond] = {}
        for group in ["all"] + sorted(cfg["domains"]):
            items = [x for x in records if x["condition"] == cond and (group == "all" or x["domain"] == group)]
            calls = [x for x in items if x["calls"]]
            block = {"n": len(items), "n_calls": len(calls), "call_rate": rate(items, lambda x: x["calls"])}
            for key in ("closed", "json_ok", "name_ok", "required_ok", "no_extra_args", "types_ok", "schema_valid"):
                block[key] = rate(calls, lambda x, k=key: x["check"][k])
            block["hit_token_limit"] = rate(calls, lambda x: x["hit_token_limit"])
            block["multiple_calls"] = rate(calls, lambda x: x["check"]["n_calls"] > 1)
            keys = sorted({k for x in calls for k in x["check"]["grounding"]})
            block["grounding"] = {k: rate([x for x in calls if k in x["check"]["grounding"]], lambda x, k=k: x["check"]["grounding"][k]) for k in keys}
            block["grounding_n"] = {k: sum(k in x["check"]["grounding"] for x in calls) for k in keys}
            summary["conditions"][cond][group] = block
            print(f"{cond:9} {group:6} {block['n']:3d} {fmt(block['call_rate'])} |              {fmt(block['closed'])} {fmt(block['json_ok'])} {fmt(block['name_ok'])} "
                  f"{fmt(block['required_ok'])} {fmt(block['no_extra_args']):>7} {fmt(block['types_ok'])} {fmt(block['schema_valid']):>6} {fmt(block['hit_token_limit'])}")
        print()

    print("grounding heuristics among calls (rate, n):")
    for cond in ("vector", "prefill", "natural"):
        for d in sorted(cfg["domains"]):
            b = summary["conditions"][cond][d]
            if b["grounding"]:
                print(f"  {cond:8} {d} {cfg['domains'][d]:11} " + " | ".join(f"{k} {v:.2f} (n={b['grounding_n'][k]})" for k, v in b["grounding"].items()))

    vec = [x for x in records if x["condition"] == "vector"]
    agree = sum(x["calls"] == x["e2_first_token_was_call"] for x in vec)
    summary["first_token_agreement_with_e2"] = [agree, len(vec)]
    print(f"\nfirst token under 'vector' agrees with E2 for {agree} of {len(vec)} requests")

    ind = summary["conditions"]["vector"]["all"]["schema_valid"]
    nat = summary["conditions"]["natural"]["all"]["schema_valid"]
    if ind is None or nat is None:
        outcome = "undetermined"
    elif ind >= 0.90 and abs(ind - nat) <= 0.10:
        outcome = "clean format"
    elif ind < 0.70:
        outcome = "broken format"
    else:
        outcome = "partial"
    summary["outcome"] = outcome
    print(f"OUTCOME (pre-registered thresholds, schema validity of induced calls {fmt(ind).strip()} vs natural {fmt(nat).strip()}): {outcome.upper()}")

    if args.limit:
        print("--limit run: nothing saved")
        for x in records[:8]:
            print(f"\n[{x['condition']} {x['item_id']}] {x['text'][:300]!r}")
        return
    out_dir = lib.ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "generations.jsonl").open("w", encoding="utf-8") as handle:
        for rec in records:
            rec["request"] = requests[rec["item_id"]]["text"]
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
