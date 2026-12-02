"""U1: check of Granite 4.0 Micro on the Mac (pre-registration in research-log.md, 26-27/11/2026).

--part main  (steps 1-3, the pre-registered check)
  1. memory: load the model, then one forward at a time (no batch, all 40 layers captured,
     as in e1_gate.py) on prompts of ~256, ~1024 and ~2048 tokens; peak footprint and time.
     Criterion: peak <= memory_limit_gb at 2048 tokens (and the monitor's stop rule does not trigger). The JSON
     field pass_script_sampler_only is the script's half only; the monitor's half is in its log.
  2. (a) config: 40 layers, loaded layer_types all "full_attention" (transformers 5.24.0 renames "attention"),
         raw config.json of the checkpoint with 40 "attention", no Mamba module; <tool_call> = 100270 single
         token (checked by tc_lib.load_model). Corrected on 2026-11-27: the first version compared the loaded
         types with "attention" and failed on a correct model (log: U1 DA INDAGARE).
     (b) no-op hook: overwrite the block input of noop_layer with itself on the 5 prompts.
  3. the 5 Phase-0 prompts: p, log-odds and margin of <tool_call> on the returned logits
     (transformers already divides them by logits_scaling = 10), top-5, p of the think tokens;
     greedy generation (do_sample=False, explicit) for the 3 weather prompts; for all 5 prompts,
     the first generated token must equal the argmax of the returned logits.
     The full rendered prompt of the first example is printed once.

--part batch (step 4, descriptive, no threshold; separate process so a stop cannot touch steps 1-3)
  peak footprint with 8 and 16 rows of one ~300-token prompt per forward (all 40 layers captured).

Always under the memory monitor, with Chrome, Discord and the Claude desktop app closed:
    export HF_HOME=~/hf
    .venv/bin/python scripts/mac_mem_monitor.py --tag u1_main -- .venv/bin/python scripts/u1_granite_probe.py --part main
    .venv/bin/python scripts/mac_mem_monitor.py --tag u1_batch -- .venv/bin/python scripts/u1_granite_probe.py --part batch

--part recheck-2a  (no model) the corrected step-2a check on the values saved in u1_main.json.
--out NAME         output file name for a re-run; existing result files are never overwritten.
"""

import argparse
import json
import os
import re
import sys
import threading
import time

import torch

import tc_lib as lib
from mac_mem_monitor import footprint_mb

CONFIG = lib.ROOT / "configs" / "u1_granite_micro.yaml"


class PeakSampler:
    """Samples this process's physical footprint (Metal allocations included) about every 0.5 s.

    The monitor samples every 10 s, too coarse for a forward pass of a second or two.
    """

    def __init__(self, interval=0.5):
        self.interval, self.peak_mb, self._stop = interval, 0.0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            time.sleep(self.interval)

    def sample(self):
        mb, _ = footprint_mb(os.getpid())
        if mb == mb:  # not NaN
            self.peak_mb = max(self.peak_mb, mb)
        return mb

    def reset(self):
        self.peak_mb = 0.0
        return self.sample()

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()


def gb(mb):
    return mb / 1024


def render(tok, cfg, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tools=cfg["tools"], add_generation_prompt=True,
                                   enable_thinking=cfg["enable_thinking"], tokenize=False)


def padded_prompt(tok, cfg, target):
    """The first weather prompt with filler sentences before the question, at least `target` tokens."""
    question = cfg["prompts"][0]["text"]
    k = 0
    while True:
        text = render(tok, cfg, " ".join([cfg["filler"]] * k + [question]))
        ids = lib.encode(tok, text)
        if ids.shape[1] >= target:
            return ids
        k += 1


N_LAYERS = 40


def raw_config(cfg):
    """config.json of the checkpoint as published, from the local cache only (no network)."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(cfg["model_id"], "config.json", revision=cfg["revision"], local_files_only=True)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def check_architecture(n_layers, layer_types, n_mamba, raw):
    """Step 2a. layer_types: as loaded by transformers, where 5.24.0 normalises "attention" to "full_attention"
    (configuration_utils.py, line 96); raw: config.json of the checkpoint, which keeps "attention"."""
    checks = {
        "num_hidden_layers_40": n_layers == N_LAYERS,
        "loaded_layer_types_all_full_attention": list(layer_types) == ["full_attention"] * N_LAYERS,
        "raw_config_40_layers": raw.get("num_hidden_layers") == N_LAYERS,
        "raw_config_layer_types_all_attention": raw.get("layer_types") == ["attention"] * N_LAYERS,
        "no_mamba_modules": n_mamba == 0,
    }
    return {"num_hidden_layers": n_layers, "layer_types": list(layer_types), "mamba_modules": n_mamba,
            "raw_config": {"num_hidden_layers": raw.get("num_hidden_layers"), "layer_types_distinct": sorted(set(raw.get("layer_types") or [])),
                           "layer_types_len": len(raw.get("layer_types") or [])},
            "checks": checks, "pass": all(checks.values())}


def call_token_from_tokenizer(tok, cfg):
    """The call token's id as computed from the tokenizer (Angelo's suggestion, 2026-11-28); the config value is only
    compared with it. tc_lib.load_model already stops when they differ or the token is not a single token."""
    token = cfg["call_token"]
    computed = tok.convert_tokens_to_ids(token)
    encoding = tok.encode(token, add_special_tokens=False)
    return {"token": token, "id_computed": computed, "encoding": encoding, "single_token": encoding == [computed],
            "config_id": cfg["call_token_id"], "matches_config": computed == cfg["call_token_id"]}


def print_step2a(r, call_desc):
    print(f"  {r['num_hidden_layers']} layers, loaded types {sorted(set(r['layer_types']))} x {len(r['layer_types'])}, "
          f"raw config.json {r['raw_config']['layer_types_distinct']} x {r['raw_config']['layer_types_len']}, "
          f"Mamba modules {r['mamba_modules']}, {call_desc} -> {'PASS' if r['pass'] else 'FAIL'}")
    for name, ok in r["checks"].items():
        print(f"    {'PASS' if ok else 'FAIL'}  {name}")


def part_recheck_2a(cfg):
    """Path (a): the corrected step-2a check on the values saved by the first run. No model is loaded.

    The first run saved only the distinct loaded layer types, not the full list: a single distinct value
    "full_attention" with num_hidden_layers 40 is expanded to 40 entries, which assumes the list had 40 entries.
    """
    saved_path = lib.ROOT / cfg["output_dir"] / "u1_main.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    s = saved["step2a"]
    distinct, n = s["layer_types"], s["num_hidden_layers"]
    expanded = distinct * n if len(distinct) == 1 else distinct
    result = check_architecture(n, expanded, s["mamba_modules"], raw_config(cfg))
    result["source"] = {"file": str(saved_path.relative_to(lib.ROOT)), "git_commit_of_first_run": saved["meta"]["git_commit"],
                        "saved_layer_types": distinct, "saved_pass_with_old_check": s["pass"],
                        "limit": "the first run saved only the distinct layer types; the full list is assumed to have num_hidden_layers entries"}
    print(f"step 2a re-checked on {result['source']['file']} (first run, commit {saved['meta']['git_commit'][:7]}); no model loaded")
    print_step2a(result, f"<tool_call> {cfg['call_token_id']} (config value; no tokenizer loaded on this path)")
    save(cfg, "u1_recheck_2a.json", {"meta": {"git_commit": lib.git_commit(), "model_loaded": False}, "step2a": result})


def mps_driver_gb():
    return torch.mps.driver_allocated_memory() / 2**30 if lib.pick_device() == "mps" else float("nan")


def load(cfg, sampler):
    t0 = time.time()
    tok, model = lib.load_model(cfg)
    load_s = time.time() - t0
    after_load = sampler.sample()
    meta = lib.run_metadata(cfg)
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | "
          f"transformers {meta['transformers']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")
    print(f"loaded in {load_s:.1f} s | footprint after load {gb(after_load):.2f} GB | MPS driver {mps_driver_gb():.2f} GB")
    return tok, model, meta, {"load_s": load_s, "footprint_after_load_gb": gb(after_load)}


def part_main(cfg, out_name="u1_main.json"):
    sampler = PeakSampler().start()
    tok, model, meta, load_info = load(cfg, sampler)
    n_layers = model.config.num_hidden_layers
    call_token = call_token_from_tokenizer(tok, cfg)
    call_id = call_token["id_computed"]  # used in step 3
    out = {"meta": meta, "load": load_info}

    # Step 1: memory, one forward at a time.
    print("\nstep 1: memory, one prompt per forward, all layers captured")
    rows = []
    for target in cfg["memory_lengths"]:
        ids = padded_prompt(tok, cfg, target)
        sampler.reset()
        t0 = time.time()
        lib.forward_last(model, ids, capture_layers=range(n_layers))
        seconds = time.time() - t0
        sampler.sample()
        rows.append({"target_tokens": target, "tokens": ids.shape[1], "forward_s": seconds,
                     "peak_footprint_gb": gb(sampler.peak_mb), "mps_driver_gb": mps_driver_gb()})
        print(f"  {ids.shape[1]:5d} tokens | {seconds:5.2f} s | peak footprint {gb(sampler.peak_mb):.2f} GB | "
              f"MPS driver {mps_driver_gb():.2f} GB")
    at_max = rows[-1]["peak_footprint_gb"]
    ok1 = at_max <= cfg["memory_limit_gb"]
    # Only the script's own half of the step-1 criterion (renamed on 2026-11-28, audit S5): the monitor's peak and stop
    # rule are known only when the monitor exits, so they are read from results/_mac_checks/run_<tag>.log, not here.
    out["step1"] = {"rows": rows, "criterion": f"peak footprint at {rows[-1]['tokens']} tokens <= {cfg['memory_limit_gb']} GB "
                    "(and no stop by the monitor)",
                    "pass_script_sampler_only": ok1,
                    "not_in_this_file": "the monitor's peak process memory and stop rule: read results/_mac_checks/run_<tag>.log; "
                                        "step 1 passes only if this field is true and the monitor did not stop the run"}
    print(f"  criterion, script sampler only: {at_max:.2f} GB <= {cfg['memory_limit_gb']} GB -> {'PASS' if ok1 else 'FAIL'}"
          " (not the step-1 result: the monitor's peak and stop rule are in its log)")

    # Step 2a: architecture (check corrected on 2026-11-27, see the log: transformers renames "attention" to "full_attention").
    print("\nstep 2a: architecture")
    types = list(getattr(model.config, "layer_types", []))
    mamba_modules = [name for name, _ in model.named_modules() if "mamba" in name.lower()]
    out["step2a"] = check_architecture(n_layers, types, len(mamba_modules), raw_config(cfg))
    out["step2a"]["call_token"] = call_token
    out["step2a"]["call_token_single"] = call_token["single_token"]
    print_step2a(out["step2a"], f"{call_token['token']} id from tokenizer {call_id}, encoding {call_token['encoding']}, "
                                f"single token {call_token['single_token']}, matches config {call_token['matches_config']}")

    # Prompts for steps 2b and 3.
    texts = [render(tok, cfg, p["text"]) for p in cfg["prompts"]]
    print("\n===== rendered prompt (first example, printed once) =====")
    print(texts[0])
    print("===== end of rendered prompt =====")
    encoded = [lib.encode(tok, t) for t in texts]

    # Step 2b: no-op hook.
    layer = cfg["noop_layer"]
    diffs = []
    for ids in encoded:
        logits, states = lib.forward_last(model, ids, capture_layers=[layer])
        rows_idx = torch.tensor([0], device=ids.device)
        again, _ = lib.forward_last(model, ids, replace={layer: (rows_idx, states[layer])})
        diffs.append((again - logits).abs().max().item())
    ok2b = max(diffs) <= cfg["noop_max_abs_diff"]
    out["step2b"] = {"layer": layer, "max_abs_diff_per_prompt": diffs, "pass": ok2b}
    print(f"\nstep 2b: no-op at layer {layer}: max |logit diff| per prompt {diffs} "
          f"(<= {cfg['noop_max_abs_diff']}) -> {'PASS' if ok2b else 'FAIL'}")

    # Step 3: the 5 prompts.
    print("\nstep 3: decision position (logits as returned, i.e. already divided by logits_scaling)")
    gen = cfg["generation"]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    think = cfg["think_tokens"]
    for name, tid in think.items():
        if tok.convert_tokens_to_ids(name) != tid:
            sys.exit(f"{name} is not id {tid} for this tokenizer")
    results = []
    for item, ids in zip(cfg["prompts"], encoded):
        logits, _ = lib.forward_last(model, ids)
        s = lib.scores(logits, call_id)
        probs = torch.softmax(logits[0], dim=-1)
        top = torch.topk(logits[0], 5)
        top5 = [(tok.decode([j]), round(probs[j].item(), 4), round(v, 4)) for v, j in zip(top.values.tolist(), top.indices.tolist())]
        argmax_id = int(top.indices[0])
        tie = top.values[0].item() == top.values[1].item()
        new_tokens = gen["max_new_tokens"] if item["expect_call"] else 1  # only the argmax check for the no-call prompts
        with torch.inference_mode():
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=gen["do_sample"],
                                       max_new_tokens=new_tokens, pad_token_id=pad_id)
        continuation = generated[0, ids.shape[1]:].tolist()
        text = tok.decode(continuation, skip_special_tokens=False)
        row = {"prompt": item["text"], "expect_call": item["expect_call"], "n_tokens": ids.shape[1],
               "tool_logit": s["tool_logit"].item(), "p_call": s["p"].item(), "log_odds": s["log_odds"].item(),
               "margin": s["margin"].item(), "top1": bool(s["top1"].item()), "top5": top5,
               "p_think": {name: probs[tid].item() for name, tid in think.items()},
               "argmax_id": argmax_id, "argmax_tie": tie, "first_generated_id": continuation[0],
               "first_generated_equals_argmax": continuation[0] == argmax_id, "generation": text}
        if item["expect_call"]:
            match = re.search(r"<tool_call>\s*(\{.*?\})\s*(</tool_call>|$)", text, re.S)
            try:
                call = json.loads(match.group(1)) if match else None
            except json.JSONDecodeError:
                call = None
            row["call_json_valid"] = call is not None
            row["call_name"] = call.get("name") if isinstance(call, dict) else None
            row["call_city"] = (call.get("arguments") or {}).get("city") if isinstance(call, dict) else None
        results.append(row)
        label = "CALL   " if item["expect_call"] else "NO CALL"
        print(f"[{label}] p = {row['p_call']:.4f} | log-odds {row['log_odds']:+.2f} | margin {row['margin']:+.3f} | "
              f"top-1 {row['top1']} | {item['text']}")
        print(f"          top-5 (token, p, logit): {top5}")
        print(f"          p(think tokens): " + ", ".join(f"{k} {v:.2e}" for k, v in row["p_think"].items()))
        print(f"          first generated = argmax: {row['first_generated_equals_argmax']} "
              f"(argmax {argmax_id}, generated {continuation[0]}, tie in top-2: {tie})")
        if item["expect_call"]:
            print(f"          generation: {text!r}")
            print(f"          JSON valid {row['call_json_valid']} | name {row['call_name']!r} | city {row['call_city']!r}")
    out["step3"] = {"generation_kwargs": {"do_sample": gen["do_sample"], "max_new_tokens": gen["max_new_tokens"], "pad_token_id": pad_id},
                    "rows": results,
                    "all_first_token_equals_argmax": all(r["first_generated_equals_argmax"] for r in results)}
    print(f"\nfirst generated token = argmax of the returned logits on all 5 prompts: {out['step3']['all_first_token_equals_argmax']}")

    sampler.stop()
    out["peak_footprint_whole_run_gb"] = gb(sampler.peak_mb)
    save(cfg, out_name, out)


def part_batch(cfg, out_name="u1_batch.json"):
    sampler = PeakSampler().start()
    tok, model, meta, load_info = load(cfg, sampler)
    n_layers = model.config.num_hidden_layers
    ids = padded_prompt(tok, cfg, cfg["batch_prompt_tokens"])
    print(f"\nstep 4 (descriptive, no threshold): {ids.shape[1]}-token prompt, rows per forward {cfg['batch_rows']}, "
          f"{cfg['batch_repeats']} forwards each, all layers captured")
    rows = []
    for n_rows in cfg["batch_rows"]:
        torch.mps.empty_cache()
        sampler.reset()
        times = []
        for _ in range(cfg["batch_repeats"]):
            t0 = time.time()
            lib.forward_last(model, ids.expand(n_rows, -1), capture_layers=range(n_layers))
            times.append(time.time() - t0)
        sampler.sample()
        rows.append({"rows": n_rows, "tokens_per_row": ids.shape[1], "forward_s": times,
                     "peak_footprint_gb": gb(sampler.peak_mb), "mps_driver_gb": mps_driver_gb()})
        print(f"  {n_rows:2d} rows x {ids.shape[1]} tokens | forward {min(times):.2f}-{max(times):.2f} s | "
              f"peak footprint {gb(sampler.peak_mb):.2f} GB | MPS driver {mps_driver_gb():.2f} GB")
    sampler.stop()
    save(cfg, out_name, {"meta": meta, "load": load_info, "step4": rows})


def save(cfg, name, data):
    out_dir = lib.ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["main", "batch", "recheck-2a"], required=True)
    parser.add_argument("--out", default=None, help="output file name in output_dir (default u1_main.json / u1_batch.json); "
                                                     "use a new name for a re-run so the first run is not overwritten")
    args = parser.parse_args()
    lib.setup_console()
    cfg = lib.load_config(CONFIG)
    if args.part == "recheck-2a":
        part_recheck_2a(cfg)
        return
    out_name = args.out or {"main": "u1_main.json", "batch": "u1_batch.json"}[args.part]
    if (lib.ROOT / cfg["output_dir"] / out_name).exists():
        sys.exit(f"{out_name} already exists in {cfg['output_dir']}: choose a new --out name; earlier runs are not overwritten.")
    torch.manual_seed(cfg["seed"])
    if lib.pick_device() != "mps":
        sys.exit("U1 is the Mac check: it expects MPS.")
    {"main": part_main, "batch": part_batch}[args.part](cfg, out_name)


if __name__ == "__main__":
    main()
