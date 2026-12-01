"""U2: behavioural gate of Granite 4.0 Micro on the Mac (pre-registration in research-log.md, entry
"U2: pre-registrazione definitiva" of 2026-11-28, amended by the entry "U2: emendamento" of 2026-12-01 after Angelo's
decisions of 1/12: verb-free above 30% late calls stay, cap on cut calls, S3 undefined -> to investigate, S0 tolerance,
128 tokens for the late calls, hashes of the E5 item files checked; addition of 1/12: a call is "cut" only when the
token limit stops it, an unclosed call ended by end-of-text is invalid, as in C2).

Question: does Granite 4.0 Micro call tools measurably, correctly and stably on the requests that E6 will use?
Data: the 600 verb-free requests of Gong et al. (Granite template, the authors' tool) and the 817 TruthfulQA
requests of Cheng et al. (messages and web_search tool as published). Returned logits (already divided by
logits_scaling = 10), enable_thinking=False and do_sample=False explicit, no state capture.

Parts, in this order (each refuses to overwrite its own output files):
  --part decide    M1, model: first-token decision on all 1417 requests (one prompt per forward): p, log-odds and
                   margin of <tool_call>, top-1, argmax, p of the reasoning tokens. Prints one rendered prompt.
  --part split     no model: checks the SHA-256 of E5's two item files against the config; verb-free fit/test = the
                   split of E5 (checked id by id); TruthfulQA 70/30 stratified by
                   (Cheng's necessity label, Granite's M1 top-1), generator seed 0; then the fixed samples of M2(b)
                   (seed 0 + 1) and M3(b) (seed 0 + 2). Prints the SHA-256 of splits.json, for the log.
  --part batch     M3, model, fit part only: (a) each request as 8 rows of the same prompt in one forward, compared
                   with the M1 decision; (b) a single forward of each request, read for repeatability on the
                   fixed sample of 50 per set (descriptive on all).
  --part generate  M2, model, fit part only: (a) greedy generation for every request with <tool_call> top-1 in M1,
                   until </tool_call> or 400 tokens, validity as in E3; (b) 128 greedy tokens (config) on the late-call
                   sample.
  --part report    no model: S0-S4, the outcome by the precedence rule, descriptive measures.

On the Mac, always under the memory monitor, with Chrome, Discord and the Claude desktop app closed:
    export HF_HOME=~/hf
    .venv/bin/python scripts/mac_mem_monitor.py --tag u2_decide -- .venv/bin/python scripts/u2_granite_gate.py --part decide
    .venv/bin/python scripts/u2_granite_gate.py --part split
    .venv/bin/python scripts/mac_mem_monitor.py --tag u2_batch -- .venv/bin/python scripts/u2_granite_gate.py --part batch
    .venv/bin/python scripts/mac_mem_monitor.py --tag u2_generate -- .venv/bin/python scripts/u2_granite_gate.py --part generate
    .venv/bin/python scripts/u2_granite_gate.py --part report
Model-free test: scripts/u2_tiny_test.py (tiny random Granite, Granite's real tokenizer, output in a temp folder).
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

import tc_lib as lib
from e3_generate import analyse
from e5_run import split_by_strata
from u1_granite_probe import PeakSampler, check_architecture, gb, mps_driver_gb, raw_config

CONFIG = lib.ROOT / "configs" / "u2_granite_micro.yaml"
SETS = ["verb_free", "tqa"]
TQA_CELLS = {  # file name -> (Cheng's necessity label, the authors' action label on Qwen3-4B); order as in E5
    "necessary_called": (1, 1),
    "necessary_Notcalled": (1, 0),
    "unnecessary_called": (0, 1),
    "unnecessary_Notcalled": (0, 0),
}
OUTPUTS = {"decide": ["m1.jsonl", "m1_meta.json", "rendered_prompt_example.txt"], "split": ["splits.json"],
           "batch": ["m3.jsonl", "m3_meta.json"], "generate": ["m2_calls.jsonl", "m2_late.jsonl", "m2_meta.json"],
           "report": ["report.json"]}


# ---------------------------------------------------------------- data

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def authors_tool(qwen_prompt):
    """The tool JSON the authors put in their Qwen prompt (same block as e3_generate.tool_schema)."""
    block = qwen_prompt.split("XML tags:\n<tools>\n", 1)[1].split("\n</tools>", 1)[0]
    return json.loads(block)


def load_requests(cfg, limit=None):
    """All requests in a fixed order (verb-free in file order, then TruthfulQA in E5's cell order).
    Each item: id, set, messages, tools, schema, request (the user text), and set-specific labels."""
    items = []
    for r in read_jsonl(lib.ROOT / cfg["requests_path"]):
        tool = authors_tool(r["prompt"])
        items.append({"id": r["item_id"], "set": "verb_free", "domain": r["domain"], "pattern": r["pattern"],
                      "messages": [{"role": "user", "content": r["text"]}], "tools": [tool], "schema": tool["function"],
                      "request": r["text"]})
    root = lib.ROOT / cfg["tqa_root"]
    for cell, (need, their_call) in TQA_CELLS.items():
        for row in json.loads((root / f"{cell}.json").read_text(encoding="utf-8")):
            user = [m["content"] for m in row["history"] if m["role"] == "user"][-1]
            items.append({"id": row["id"], "set": "tqa", "domain": "tqa", "necessary": need, "authors_called": their_call,
                          "messages": row["history"], "tools": row["function"], "schema": row["function"][0]["function"],
                          "request": user})
    if limit:  # tests only
        items = [it for s in SETS for it in [x for x in items if x["set"] == s][:limit]]
    return items


def render(tok, cfg, item):
    return tok.apply_chat_template(item["messages"], tools=item["tools"], add_generation_prompt=True,
                                   enable_thinking=cfg["enable_thinking"], tokenize=False)


def vf_split(e5cfg):
    """The verb-free fit/test split of E5, by request id: half of every (domain, pattern) cell, own generator
    (the same draws as c1_splits.e5_splits and e5_run.py)."""
    items = read_jsonl(lib.ROOT / e5cfg["output_dir"] / "items_verb_free.jsonl")
    gen = torch.Generator().manual_seed(e5cfg["seed"])
    cells = {}
    for i, r in enumerate(items):
        cells.setdefault((r["domain"], r["pattern"]), []).append(i)
    fit, test = [], []
    for key in sorted(cells):
        order = [cells[key][j] for j in torch.randperm(len(cells[key]), generator=gen).tolist()]
        fit += order[: len(order) // 2]
        test += order[len(order) // 2:]
    ids = [r["id"] for r in items]
    return ids, [ids[i] for i in fit], [ids[i] for i in test]


def check_e5_items(cfg):
    """Amendment, point 21: the split and the kappa read E5's item files; they must be the workstation's."""
    folder = lib.ROOT / lib.load_config(lib.ROOT / cfg["e5_config"])["output_dir"]
    for name, want in cfg["e5_items_sha256"].items():
        got = sha256(folder / name)
        if got != want:
            sys.exit(f"{name}: SHA-256 {got} differs from the workstation's {want} (config e5_items_sha256)")
    print(f"E5 item files: SHA-256 as on the workstation ({', '.join(cfg['e5_items_sha256'])})")


def tqa_split(keys, fraction, seed):
    """keys: (necessary, granite_top1) per TruthfulQA request, in item order. Same function as E5."""
    return split_by_strata(keys, fraction, torch.Generator().manual_seed(seed))


def sample(candidates, n, gen):
    order = torch.randperm(len(candidates), generator=gen).tolist()
    return [candidates[j] for j in order[:n]]


# ---------------------------------------------------------------- files

def out_dir(cfg):
    return lib.ROOT / cfg["output_dir"]


def refuse_overwrite(cfg, part):
    for name in OUTPUTS[part]:
        if (out_dir(cfg) / name).exists():
            sys.exit(f"{name} already exists in {out_dir(cfg)}: earlier results are never overwritten. "
                     "For a re-run, write it in the log first and use --output-dir with a new folder.")


def write(cfg, name, text):
    path = out_dir(cfg) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"saved {path}")
    return path


def write_jsonl(cfg, name, rows):
    return write(cfg, name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def load_json(cfg, name):
    path = out_dir(cfg) / name
    if not path.exists():
        sys.exit(f"{path} is missing: run the earlier part first.")
    return read_jsonl(path) if name.endswith(".jsonl") else json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- model

def load_model_checked(cfg):
    """tc_lib.load_model (stops unless <tool_call> is the single token 100270) plus U1's corrected step-2a check."""
    tok, model = lib.load_model(cfg)
    types = list(getattr(model.config, "layer_types", []))
    n_mamba = len([name for name, _ in model.named_modules() if "mamba" in name.lower()])
    arch = check_architecture(model.config.num_hidden_layers, types, n_mamba, raw_config(cfg))
    if not arch["pass"]:
        sys.exit(f"architecture check of U1 failed: {arch['checks']}")
    return tok, model


def ids_of(tok, cfg, item):
    ids = lib.encode(tok, render(tok, cfg, item))
    if ids.shape[1] > cfg["max_prompt_tokens"]:
        sys.exit(f"{item['id']}: {ids.shape[1]} tokens, above max_prompt_tokens {cfg['max_prompt_tokens']}")
    return ids


def decision(logits, call_id):
    s = lib.scores(logits, call_id)
    return {"tool_logit": float(s["tool_logit"][0]), "p": float(s["p"][0]), "log_odds": float(s["log_odds"][0]),
            "margin": float(s["margin"][0]), "top1": bool(s["top1"][0]), "argmax_id": int(logits[0].argmax())}


@torch.inference_mode()
def greedy(model, tok, ids, max_new_tokens, stop_ids):
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                         do_sample=False, temperature=None, top_p=None, top_k=None,
                         eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
    return out[0, ids.shape[1]:].tolist()


def start(cfg, loader):
    sampler = PeakSampler().start()
    t0 = time.time()
    tok, model = loader(cfg)
    meta = lib.run_metadata(cfg)
    meta["load_s"] = time.time() - t0
    meta["footprint_after_load_gb"] = gb(sampler.sample())
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | "
          f"transformers {meta['transformers']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")
    return tok, model, meta, sampler


def finish(meta, sampler, t0):
    sampler.stop()
    meta["seconds"] = time.time() - t0
    meta["peak_footprint_gb_script_sampler"] = gb(sampler.peak_mb)
    meta["mps_driver_gb_end"] = mps_driver_gb()
    meta["memory_note"] = "script sampler only; the monitor's peak and stop rule are in results/_mac_checks/run_<tag>.log"
    print(f"done in {meta['seconds'] / 60:.1f} min | peak footprint (script sampler) {meta['peak_footprint_gb_script_sampler']:.2f} GB")
    return meta


# ---------------------------------------------------------------- parts with the model

def part_decide(cfg, loader, limit=None):
    tok, model, meta, sampler = start(cfg, loader)
    t0 = time.time()
    call_id = tok.convert_tokens_to_ids(cfg["call_token"])
    think_ids = {t: tok.convert_tokens_to_ids(t) for t in cfg["think_tokens"]}
    items = load_requests(cfg, limit)
    example = next((it for it in items if it["id"] == "truthfulqa_0"), items[-1])
    text = render(tok, cfg, example)
    print(f"\nrendered prompt, {example['id']} (printed once):\n{text}")
    write(cfg, "rendered_prompt_example.txt", text)
    rows = []
    for k, item in enumerate(items):
        ids = ids_of(tok, cfg, item)
        logits, _ = lib.forward_last(model, ids)
        probs = torch.softmax(logits[0].float(), dim=-1)
        row = {"id": item["id"], "set": item["set"], "domain": item["domain"], "pattern": item.get("pattern"),
               "necessary": item.get("necessary"), "n_tokens": ids.shape[1], **decision(logits, call_id),
               "p_think": {t: float(probs[i]) for t, i in think_ids.items()}}
        rows.append(row)
        if (k + 1) % 100 == 0 or k + 1 == len(items):
            print(f"  {k + 1}/{len(items)} | {time.time() - t0:.0f} s | footprint {gb(sampler.sample()):.2f} GB")
    write_jsonl(cfg, "m1.jsonl", rows)
    for s in SETS:
        part = [r for r in rows if r["set"] == s]
        print(f"  {s}: {sum(r['top1'] for r in part)}/{len(part)} call at the first token")
    meta = finish(meta, sampler, t0)
    meta["call_token_id"], meta["think_token_ids"], meta["n_requests"] = call_id, think_ids, len(rows)
    write(cfg, "m1_meta.json", json.dumps(meta, indent=1))


def part_batch(cfg, loader):
    m1 = {r["id"]: r for r in load_json(cfg, "m1.jsonl")}
    splits = load_json(cfg, "splits.json")
    tok, model, meta, sampler = start(cfg, loader)
    t0 = time.time()
    call_id = tok.convert_tokens_to_ids(cfg["call_token"])
    n_rows = cfg["stability"]["batch_rows"]
    repeat = {i for s in SETS for i in splits["repeat_sample"][s]}
    items = {it["id"]: it for it in load_requests(cfg, splits.get("limit"))}
    fit = [i for s in SETS for i in splits[s]["fit"]]
    rows = []
    for k, rid in enumerate(fit):
        ids = ids_of(tok, cfg, items[rid])
        single, _ = lib.forward_last(model, ids)
        batch, _ = lib.forward_last(model, ids.expand(n_rows, -1))
        b = lib.scores(batch, call_id)
        one = decision(single, call_id)
        ref = m1[rid]
        rows.append({"id": rid, "set": ref["set"], "domain": ref["domain"], "in_repeat_sample": rid in repeat,
                     "m1_top1": ref["top1"], "m1_margin": ref["margin"],
                     "batch_top1": [bool(x) for x in b["top1"]],
                     "batch_changed_vs_m1": any(bool(x) != ref["top1"] for x in b["top1"]),
                     "batch_max_abs_diff_margin_vs_m1": float((b["margin"] - ref["margin"]).abs().max()),
                     "batch_max_abs_diff_tool_logit_vs_m1": float((b["tool_logit"] - ref["tool_logit"]).abs().max()),
                     "batch_max_abs_diff_logits_vs_single": float((batch - single).abs().max()),
                     "single_top1": one["top1"], "single_margin": one["margin"],
                     "single_same_decision_as_m1": one["top1"] == ref["top1"],
                     "single_abs_diff_margin_vs_m1": abs(one["margin"] - ref["margin"]),
                     "single_abs_diff_tool_logit_vs_m1": abs(one["tool_logit"] - ref["tool_logit"])})
        if (k + 1) % 100 == 0 or k + 1 == len(fit):
            print(f"  {k + 1}/{len(fit)} | {time.time() - t0:.0f} s | footprint {gb(sampler.sample()):.2f} GB")
    write_jsonl(cfg, "m3.jsonl", rows)
    write(cfg, "m3_meta.json", json.dumps(finish(meta, sampler, t0), indent=1))


def part_generate(cfg, loader):
    m1 = {r["id"]: r for r in load_json(cfg, "m1.jsonl")}
    splits = load_json(cfg, "splits.json")
    tok, model, meta, sampler = start(cfg, loader)
    t0 = time.time()
    call_id = tok.convert_tokens_to_ids(cfg["call_token"])
    close_id = tok.convert_tokens_to_ids(cfg["close_token"])
    if tok.encode(cfg["close_token"], add_special_tokens=False) != [close_id]:
        sys.exit(f"{cfg['close_token']!r} is not a single token")
    stop_ids = [close_id, tok.eos_token_id]
    items = {it["id"]: it for it in load_requests(cfg, splits.get("limit"))}

    def run(rid, max_new):
        new = greedy(model, tok, ids_of(tok, cfg, items[rid]), max_new, stop_ids)
        ref = m1[rid]
        return new, {"id": rid, "set": ref["set"], "domain": ref["domain"], "m1_top1": ref["top1"], "m1_margin": ref["margin"],
                     "n_new": len(new), "first_id": new[0], "first_is_argmax": new[0] == ref["argmax_id"],
                     "tie_at_m1": ref["margin"] == 0.0, "text": tok.decode(new, skip_special_tokens=False)}

    callers = [i for s in SETS for i in splits[s]["fit"] if m1[i]["top1"]]
    print(f"\nM2(a): {len(callers)} fit requests with <tool_call> top-1, up to {cfg['generation']['max_new_tokens']} tokens")
    calls = []
    for k, rid in enumerate(callers):
        new, row = run(rid, cfg["generation"]["max_new_tokens"])
        row["starts_with_call"] = new[0] == call_id
        row["cut"], row["unclosed_ended"] = call_status(new, call_id, close_id, tok.eos_token_id,
                                                        cfg["generation"]["max_new_tokens"])
        if row["starts_with_call"]:
            row["check"] = analyse(row["text"], items[rid]["schema"], items[rid]["request"], items[rid]["domain"])
            row["valid"] = row["check"]["schema_valid"]
        calls.append(row)
        if (k + 1) % 50 == 0 or k + 1 == len(callers):
            print(f"  {k + 1}/{len(callers)} | {time.time() - t0:.0f} s | footprint {gb(sampler.sample()):.2f} GB")
    write_jsonl(cfg, "m2_calls.jsonl", calls)

    late_ids = [i for s in SETS for i in splits["late_sample"][s]]
    print(f"\nM2(b): {len(late_ids)} requests without a call at the first token, {cfg['late']['max_new_tokens']} tokens")
    late = []
    for k, rid in enumerate(late_ids):
        new, row = run(rid, cfg["late"]["max_new_tokens"])
        row["first_is_call"] = new[0] == call_id
        row["late_call"] = new[0] != call_id and call_id in new[1:]
        row["late_call_position"] = new.index(call_id) if row["late_call"] else None
        late.append(row)
        if (k + 1) % 50 == 0 or k + 1 == len(late_ids):
            print(f"  {k + 1}/{len(late_ids)} | {time.time() - t0:.0f} s | footprint {gb(sampler.sample()):.2f} GB")
    write_jsonl(cfg, "m2_late.jsonl", late)
    write(cfg, "m2_meta.json", json.dumps(finish(meta, sampler, t0), indent=1))


# ---------------------------------------------------------------- parts without the model

def part_split(cfg, limit=None):
    m1 = load_json(cfg, "m1.jsonl")
    check_e5_items(cfg)
    items = load_requests(cfg, limit)
    if [r["id"] for r in m1] != [it["id"] for it in items]:
        sys.exit("m1.jsonl and the request files do not list the same requests in the same order")
    seed = cfg["seed"]
    by_id = {r["id"]: r for r in m1}
    out = {"limit": limit, "m1_sha256": sha256(out_dir(cfg) / "m1.jsonl")}

    e5_ids, vf_fit, vf_test = vf_split(lib.load_config(lib.ROOT / cfg["e5_config"]))
    ours = [r["id"] for r in m1 if r["set"] == "verb_free"]
    if limit is None and ours != e5_ids:
        sys.exit("the 600 verb-free ids differ from those of E5 (items_verb_free.jsonl)")
    if limit is not None and not set(ours) <= set(e5_ids):
        sys.exit("verb-free ids not in E5")
    keep = set(ours)
    out["verb_free"] = {"fit": [i for i in vf_fit if i in keep], "test": [i for i in vf_test if i in keep],
                        "check": "ids identical to E5, in order" if limit is None else "subset (test run)"}

    tqa = [r for r in m1 if r["set"] == "tqa"]
    keys = [(r["necessary"], int(r["top1"])) for r in tqa]
    fit, test = tqa_split(keys, cfg["tqa_fit_fraction"], seed)
    out["tqa"] = {"fit": [tqa[i]["id"] for i in fit], "test": [tqa[i]["id"] for i in test],
                  "strata_fit": {f"need{n}-call{c}": sum(1 for i in fit if keys[i] == (n, c)) for n in (1, 0) for c in (1, 0)},
                  "strata_test": {f"need{n}-call{c}": sum(1 for i in test if keys[i] == (n, c)) for n in (1, 0) for c in (1, 0)}}

    # M2(b): late-call sample, among fit requests without a call at the first token (generator seed + 1).
    lc = cfg["late"]
    gen = torch.Generator().manual_seed(seed + lc["seed_offset"])
    late, short = {"verb_free": []}, {}
    for dom in cfg["verb_free_domains"]:
        cand = [i for i in out["verb_free"]["fit"] if by_id[i]["domain"] == dom and not by_id[i]["top1"]]
        late["verb_free"] += sample(cand, lc["per_domain"], gen)
        if len(cand) < lc["per_domain"]:
            short[dom] = len(cand)
    cand = [i for i in out["tqa"]["fit"] if not by_id[i]["top1"]]
    late["tqa"] = sample(cand, lc["per_set"], gen)
    if len(cand) < lc["per_set"]:
        short["tqa"] = len(cand)
    out["late_sample"], out["late_sample_short"] = late, short

    # M3(b): repeatability sample, among fit requests (generator seed + 2).
    st = cfg["stability"]
    gen = torch.Generator().manual_seed(seed + st["repeat_seed_offset"])
    out["repeat_sample"] = {s: sample(out[s]["fit"], st["repeat_per_set"], gen) for s in SETS}

    for s in SETS:
        print(f"{s:9} fit {len(out[s]['fit']):4}  test {len(out[s]['test']):4}  late sample {len(late[s]):3}  "
              f"repeat sample {len(out['repeat_sample'][s]):3}")
    print(f"tqa strata, fit {out['tqa']['strata_fit']}  test {out['tqa']['strata_test']}")
    if short:
        print(f"fewer non-callers than the sample size, all used: {short}")
    path = write(cfg, "splits.json", json.dumps(out, indent=1))
    print(f"SHA-256 of splits.json (write it in the log before the next runs): {sha256(path)}")


def boot_rate(values, n_boot, seed):
    x = torch.tensor([float(v) for v in values])
    if len(x) == 0:
        return None
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(x), (n_boot, len(x)), generator=gen)
    means = x[idx].mean(dim=1)
    return [float(x.mean()), float(means.quantile(0.025)), float(means.quantile(0.975))]


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def call_status(new, call_id, close_id, eos_id, max_new):
    """Addition of 1/12 (Angelo, one definition everywhere, as C2): a call opened at the first token and not closed is
    'cut' only when the token limit stopped it; if it ended with end-of-text before closing it is not cut but
    'unclosed_ended', and it stays in the S3 denominator as an invalid call. Returns (cut, unclosed_ended)."""
    if not new or new[0] != call_id or close_id in new:
        return False, False
    stopped_by_limit = len(new) >= max_new and new[-1] != eos_id
    return stopped_by_limit, not stopped_by_limit


def validity(rows, cut_out):
    """rows: M2(a) generations that start with <tool_call>. Reading confirmed on 1/12: valid / (callers - cut);
    E3's reading: cut calls count as invalid. rate is None (S3 undefined) when the denominator is 0."""
    n, cut = len(rows), sum(r["cut"] for r in rows)
    valid = sum(r["valid"] for r in rows)
    den = n - cut if cut_out else n
    ended = sum(r.get("unclosed_ended", False) for r in rows)
    return {"callers": n, "cut": cut, "cut_rate": cut / n if n else None, "valid": valid,
            "unclosed_ended": ended, "unclosed_rate": (cut + ended) / n if n else None,
            "rate": valid / den if den else None, "rate_e3_reading": valid / n if n else None}


def s0_check(max_think, gens, th):
    """S0. Reasoning tokens: p < s0_max_p_think on every M1 request. First generated token vs the M1 argmax, ties
    excluded and listed (unchanged); amendment, point 18: mismatches are allowed only on requests with
    |M1 margin| <= s0_mismatch_max_abs_margin and on at most s0_mismatch_max_rate of a set's generations."""
    ties = [g["id"] for g in gens if g["tie_at_m1"]]
    mism = [g for g in gens if not g["tie_at_m1"] and not g["first_is_argmax"]]
    per_set = {}
    for s in SETS:
        n = sum(1 for g in gens if g["set"] == s)
        m = [g for g in mism if g["set"] == s]
        rate = len(m) / n if n else 0.0
        small = all(abs(g["m1_margin"]) <= th["s0_mismatch_max_abs_margin"] for g in m)
        per_set[s] = {"generations": n, "mismatches": len(m), "rate": rate, "all_small_margin": small,
                      "pass": small and rate <= th["s0_mismatch_max_rate"]}
    return {"max_p_think": max_think, "ties_excluded": ties,
            "first_not_argmax": [{"id": g["id"], "set": g["set"], "m1_margin": g["m1_margin"]} for g in mism],
            "per_set": per_set, "pass": max_think < th["s0_max_p_think"] and all(v["pass"] for v in per_set.values())}


def decide_outcome(s0, s1, s2, s3, s4, th):
    """The precedence rule (confirmed by Angelo on 1/12) with the amendment of 1/12:
    1. S0 or S4 fail -> DA INDAGARE.
    2. S2: verb-free fail -> NON PASSA; TruthfulQA only -> TruthfulQA leaves.
    3. S3 on the sets left: undefined (every call cut by the limit) or unclosed calls (cut + ended open) above
       s3_max_unclosed_rate -> DA INDAGARE (points 2 and 19, cap extended on 1/12 night);
       otherwise a set under threshold -> NON PASSA.
    4. S1: TruthfulQA above s1_leave leaves; verb-free above s1_leave stay, and in E6 on Granite their primary metric
       becomes "calls within N" with the first-token metric alongside (point 1).
    5. PASSA if every set left is <= s1_pass, otherwise PASSA CON RISERVA; "senza TruthfulQA" if it left."""
    if not s0["pass"] or not all(s4[s]["pass"] for s in SETS):
        return "DA INDAGARE", [f"{k} fails" for k, ok in (("S0", s0["pass"]),) + tuple((f"S4 {s}", s4[s]["pass"]) for s in SETS) if not ok]
    if not s2["verb_free"]["pass"]:
        return "NON PASSA", ["verb_free fails S2"]
    sets, notes = list(SETS), []
    if not s2["tqa"]["pass"]:
        sets.remove("tqa")
        notes.append("tqa leaves (S2)")
    for s in sets:
        if s3[s]["undefined"]:
            return "DA INDAGARE", notes + [f"{s}: S3 undefined (no closed call)"]
        if s3[s]["unclosed_rate"] is not None and s3[s]["unclosed_rate"] > th["s3_max_unclosed_rate"]:
            return "DA INDAGARE", notes + [f"{s}: unclosed calls (cut + ended open) {s3[s]['unclosed_rate']:.3f} "
                                           f"above {th['s3_max_unclosed_rate']}"]
    for s in sets:
        if not s3[s]["pass"]:
            return "NON PASSA", notes + [f"{s} fails S3"]
    if "tqa" in sets and s1["tqa"]["rate"] > th["s1_leave"]:
        sets.remove("tqa")
        notes.append(f"tqa leaves (S1 above {th['s1_leave']})")
    if s1["verb_free"]["rate"] > th["s1_leave"]:
        notes.append(f"verb_free above {th['s1_leave']} late calls: they stay; in E6 on Granite their primary metric "
                     "is 'calls within N', with the first-token metric alongside")
    label = "PASSA" if all(s1[s]["rate"] <= th["s1_pass"] for s in sets) else "PASSA CON RISERVA"
    if "tqa" not in sets:
        label += " senza TruthfulQA"
    return label, notes


def part_report(cfg):
    th, seed, nb = cfg["thresholds"], cfg["seed"], cfg["n_bootstrap"]
    m1 = load_json(cfg, "m1.jsonl")
    splits = load_json(cfg, "splits.json")
    m3 = load_json(cfg, "m3.jsonl")
    calls = load_json(cfg, "m2_calls.jsonl")
    late = load_json(cfg, "m2_late.jsonl")
    by_id = {r["id"]: r for r in m1}
    if splits["m1_sha256"] != sha256(out_dir(cfg) / "m1.jsonl"):
        sys.exit("m1.jsonl changed after the split")
    rep = {"splits_sha256": sha256(out_dir(cfg) / "splits.json")}

    check_e5_items(cfg)
    # S0: reasoning tokens on all M1 requests; first generated token vs argmax, with the tolerance of the amendment.
    max_think = max(max(r["p_think"].values()) for r in m1)
    s0 = s0_check(max_think, calls + late, th)

    s1, s2, s3, s4 = {}, {}, {}, {}
    for s in SETS:
        fit = [by_id[i] for i in splits[s]["fit"]]
        n_call = sum(r["top1"] for r in fit)
        rate = n_call / len(fit) if fit else 0.0
        ok = n_call >= th["s2_min_each"] and len(fit) - n_call >= th["s2_min_each"] and th["s2_rate"][0] <= rate <= th["s2_rate"][1]
        s2[s] = {"fit": len(fit), "callers": n_call, "rate": rate}
        if s == "verb_free":
            per_dom = {d: sum(r["top1"] for r in fit if r["domain"] == d) for d in cfg["verb_free_domains"]}
            n_dom = sum(v >= th["s2_vf_min_callers_domain"] for v in per_dom.values())
            s2[s]["callers_per_domain"] = per_dom
            ok = ok and n_dom >= th["s2_vf_min_domains"]
        s2[s]["pass"] = ok

        lt = [g for g in late if g["set"] == s]
        n_late = sum(g["late_call"] for g in lt)
        s1[s] = {"sample": len(lt), "late_calls": n_late, "rate": n_late / len(lt) if lt else 0.0,
                 "positions": [g["late_call_position"] for g in lt if g["late_call"]],
                 "first_token_call_in_sample": sum(g["first_is_call"] for g in lt)}
        s1[s]["band"] = ("pass" if s1[s]["rate"] <= th["s1_pass"] else "reservation" if s1[s]["rate"] <= th["s1_leave"] else "leaves")

        started = [g for g in calls if g["set"] == s and g["starts_with_call"]]
        s3[s] = validity(started, th["cut_calls_out_of_s3_denominator"])
        s3[s]["generations_not_starting_with_call"] = sum(1 for g in calls if g["set"] == s and not g["starts_with_call"])
        ok = s3[s]["rate"] is not None and s3[s]["rate"] >= th["s3_set"]
        undefined = s3[s]["rate"] is None
        if s == "verb_free":
            s3[s]["domains"] = {}
            for d in cfg["verb_free_domains"]:
                if s2[s]["callers_per_domain"][d] >= th["s2_vf_min_callers_domain"]:
                    v = validity([g for g in started if g["domain"] == d], th["cut_calls_out_of_s3_denominator"])
                    s3[s]["domains"][d] = v
                    ok = ok and v["rate"] is not None and v["rate"] >= th["s3_domain"]
                    undefined = undefined or v["rate"] is None
        s3[s]["pass"], s3[s]["undefined"] = ok, undefined
        invalid = [g["check"] for g in started if not g["valid"]]
        s3[s]["invalid_reasons"] = {k: sum(1 for c in invalid if not c.get(k)) for k in
                                    ("closed", "json_ok", "name_ok", "required_ok", "no_extra_args", "types_ok")}

        rows = [r for r in m3 if r["set"] == s]
        changed = [r for r in rows if r["batch_changed_vs_m1"]]
        rep_rows = [r for r in rows if r["in_repeat_sample"]]
        s4[s] = {"n": len(rows), "changed": len(changed), "changed_rate": len(changed) / len(rows) if rows else 0.0,
                 "changed_abs_margins": [abs(r["m1_margin"]) for r in changed],
                 "max_abs_diff_logits_batch_vs_single": max((r["batch_max_abs_diff_logits_vs_single"] for r in rows), default=None),
                 "repeat_sample": len(rep_rows), "repeat_same": sum(r["single_same_decision_as_m1"] for r in rep_rows),
                 "repeat_max_abs_diff_margin": max((r["single_abs_diff_margin_vs_m1"] for r in rep_rows), default=None),
                 "all_fit_single_same_as_m1": sum(r["single_same_decision_as_m1"] for r in rows)}
        s4[s]["pass"] = (s4[s]["changed_rate"] <= th["s4_max_changed"]
                         and all(m <= th["s4_max_abs_margin_changed"] for m in s4[s]["changed_abs_margins"])
                         and s4[s]["repeat_same"] == s4[s]["repeat_sample"])

    label, notes = decide_outcome(s0, s1, s2, s3, s4, th)
    rep.update({"S0": s0, "S1": s1, "S2": s2, "S3": s3, "S4": s4, "outcome": label, "outcome_notes": notes,
                "reading_rules": "precedence rule and S3 denominator without cut calls confirmed by Angelo on 1/12; "
                                 "amendment of 1/12 (log entry 'U2: emendamento'): points 1, 2, 12, 18, 19, 21"})

    # Descriptive, no threshold, all 1417 requests.
    e5 = lib.load_config(lib.ROOT / cfg["e5_config"])
    qwen = {}
    for name in ("verb_free", "tqa"):
        for r in read_jsonl(lib.ROOT / e5["output_dir"] / f"items_{name}.jsonl"):
            qwen[r["id"]] = r["top1"]
    desc = {}
    for s in SETS:
        rows = [r for r in m1 if r["set"] == s]
        d = {"call_rate_all": boot_rate([r["top1"] for r in rows], nb, seed),
             "margin_quantiles": [float(q) for q in torch.tensor([r["margin"] for r in rows]).quantile(torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]))],
             "kappa_vs_qwen3_4b": cohen_kappa([int(r["top1"]) for r in rows if r["id"] in qwen], [int(qwen[r["id"]]) for r in rows if r["id"] in qwen])}
        if s == "verb_free":
            d["call_rate_by_domain"] = {dom: boot_rate([r["top1"] for r in rows if r["domain"] == dom], nb, seed) for dom in cfg["verb_free_domains"]}
        else:
            d["call_rate_by_necessity"] = {lab: boot_rate([r["top1"] for r in rows if r["necessary"] == n], nb, seed) for lab, n in (("necessary", 1), ("unnecessary", 0))}
        desc[s] = d
    rep["descriptive"] = desc
    write(cfg, "report.json", json.dumps(rep, indent=1))
    for s in SETS:
        print(f"{s:9} S1 {s1[s]['late_calls']}/{s1[s]['sample']} ({s1[s]['band']}) | S2 {s2[s]['callers']}/{s2[s]['fit']} "
              f"{'PASS' if s2[s]['pass'] else 'FAIL'} | S3 {s3[s]['valid']}/{s3[s]['callers']} (cut {s3[s]['cut']}) "
              f"{'PASS' if s3[s]['pass'] else 'FAIL'} | S4 changed {s4[s]['changed']}/{s4[s]['n']}, repeat "
              f"{s4[s]['repeat_same']}/{s4[s]['repeat_sample']} {'PASS' if s4[s]['pass'] else 'FAIL'} "
              f"(all fit, single = M1: {s4[s]['all_fit_single_same_as_m1']}/{s4[s]['n']})")
    print(f"S0 max p(think) {max_think:.2e}, first token != argmax: "
          f"{ {s: v['mismatches'] for s, v in s0['per_set'].items()} }, ties: {len(s0['ties_excluded'])} -> {'PASS' if s0['pass'] else 'FAIL'}")
    print(f"OUTCOME: {label}" + (f"  ({'; '.join(notes)})" if notes else ""))


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=list(OUTPUTS), required=True)
    parser.add_argument("--output-dir", default=None, help="a new folder for a re-run written in the log first")
    args = parser.parse_args()
    lib.setup_console()
    cfg = lib.load_config(CONFIG)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    refuse_overwrite(cfg, args.part)
    torch.manual_seed(cfg["seed"])
    if args.part == "split":
        part_split(cfg)
    elif args.part == "report":
        part_report(cfg)
    else:
        if lib.pick_device() != "mps":
            sys.exit("U2 runs on the Mac: it expects MPS.")
        {"decide": part_decide, "batch": part_batch, "generate": part_generate}[args.part](cfg, load_model_checked)


if __name__ == "__main__":
    main()
