"""Generate C2 tool-call traces with a single intervention during prefill.

The same run also generates the two C3-only conditions of the main arm (config: c3_g_hat_alphas, c3_prefill):
g_hat at the small dose and the E3 "prefill" condition ("<tool_call>" appended to the prompt, no vector).
c2_report.py ignores them. A prefill row stores the appended opener as the first element of token_ids
(prefilled_tokens: 1) and generates one token less, so that it has the same budget as a call induced at the
first token and the same readers apply.

--limit N is a timing test: N requests per set, spread over the E5 sample, written to <out>/_limit_test.
Its files are not results.
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import StoppingCriteria, StoppingCriteriaList

import tc_lib as lib
from c2_analyse import read_generation
from e3_generate import CALL_CLOSE, CALL_OPEN, analyse as check_call, first_step_add, tool_schema


DATASETS = ("verb_free", "tqa")
PREFILL = "prefill"
E5_COUNTS = {"main": {"verb_free": 204, "tqa": 188}, "removal": {"verb_free": 83, "tqa": 55}}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_hashes(found, expected):
    """The E5 files must be the workstation's: same names, same SHA-256 as the config."""
    wrong = sorted(name for name in set(found) | set(expected) if found.get(name) != expected.get(name))
    if wrong:
        raise ValueError(f"E5 files differ from the config (e5_sha256): {wrong}")


def load_e5(cfg, root):
    e5cfg = lib.load_config(lib.ROOT / cfg["e5_config"])
    for key in ("model_id", "revision", "dataset_revision", "layer", "seed"):
        if cfg[key] != e5cfg[key]:
            raise ValueError(f"{key} must match E5")
    directory = root / e5cfg["output_dir"]
    paths = [directory / name for name in ("rows_meta.json", "directions.safetensors", "summary.json")]
    check_hashes({f.name: sha256(f) for f in paths + [directory / f"items_{d}.jsonl" for d in DATASETS]}, cfg["e5_sha256"])
    meta = read_json(paths[0])
    e5_directions = load_file(str(paths[1]))
    e5_summary = read_json(paths[2])
    if meta["columns"] != ["baseline", *e5_summary["columns"]]:
        raise ValueError("the E5 summary and row metadata have a different column order")
    arms = {"main": [], "removal": []}
    for dataset in DATASETS:
        path = directory / f"items_{dataset}.jsonl"
        paths.append(path)
        items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        seen = set()
        for arm, expected in (("main", False), ("removal", True)):
            indices = [r["index"] for r in meta["requests"][dataset]["caller" if expected else "quiet"]]
            if len(indices) != E5_COUNTS[arm][dataset] or len(set(indices)) != len(indices) or seen.intersection(indices):
                raise ValueError(f"unrecognised E5 sample in {dataset}/{arm}")
            seen.update(indices)
            for index in indices:
                if type(index) is not int or not 0 <= index < len(items):
                    raise ValueError(f"invalid E5 request index for {dataset}: {index}")
                row = items[index]
                if not row["prompt"].endswith("<think>\n\n</think>\n\n"):
                    raise ValueError(f"expected a Qwen prompt with thinking disabled: {dataset}/{index}")
                arms[arm].append({"dataset": dataset, "index": index, "item_id": row["id"],
                                  "domain": row.get("domain"), "prompt": row["prompt"],
                                  "expected_first_call": expected})
    k2 = {d: {name: e5_summary["table"][d][f"{name} @ {cfg['alpha']}"]["induction"]["ci95"]
              for name in ("v_pair", "v_nat")} for d in DATASETS}
    return arms, e5_directions, k2, {f.name: sha256(f) for f in paths}


def add_c1_direction(cfg, folder, vectors):
    if folder is None:
        return None
    result = read_json(folder / "summary.json")
    label = result.get("outcome", {}).get("label")
    if result.get("meta", {}).get("revision") != cfg["revision"]:
        raise ValueError("C1 and C2 must use the same checkpoint revision")
    # The outcome of C1 is read from summary.json, so that file too must be the official one (decision of Angelo,
    # 2026-12-01; it replaces a check on a "result_role" field that c1_run.py never writes).
    summary_digest = sha256(folder / "summary.json")
    if summary_digest != cfg["c1_summary_sha256"]:
        raise ValueError("the C1 summary does not match the official workstation run (c1_summary_sha256)")
    source = folder / "directions.safetensors"
    digest = sha256(source)
    if digest != cfg["c1_directions_sha256"]:
        raise ValueError("the C1 directions do not match the official workstation manifest")
    summary = {"outcome": label, "summary_sha256": summary_digest, "directions_sha256": digest}
    if result.get("anchor_check", {}).get("passed") and label and label.startswith(("OUTCOME 1:", "OUTCOME 2:")):
        vectors["g_hat"] = load_file(str(source))["g_hat"]
    return summary


def conditions(cfg, vectors, arm, n_random):
    # g_hat is a condition only when C1 made it available: appended in the main arm (decision 11), and listed in
    # removal_directions of the config for the removal arm (decision of Angelo on question 8, 2026-12-01).
    names = [name for name in cfg[f"{arm}_directions"] if name != "g_hat" or "g_hat" in vectors]
    if arm == "main" and "g_hat" in vectors and "g_hat" not in names:
        names.append("g_hat")
    norm = vectors["v_pair"].float().norm().item()
    rng = torch.Generator().manual_seed(cfg["seed"] + 2)
    random = torch.randn(20, vectors["v_pair"].numel(), generator=rng)
    selections = {name: vectors[name] for name in names}
    selections.update((f"random {k}", vector) for k, vector in enumerate(random[:n_random]))
    dose = cfg["alpha"] * norm * (-1 if arm == "removal" else 1)
    result = {"baseline": None}
    for name, vector in selections.items():
        if vector.shape != vectors["v_pair"].shape or not torch.isfinite(vector).all() or vector.norm() == 0:
            raise ValueError(f"invalid direction {name}")
        result[name] = (vector.float() / vector.float().norm()) * dose
    for name in c3_conditions(cfg, vectors, arm):   # C3 only, after every C2 condition
        if name == PREFILL:
            result[name] = None
        else:
            unit = vectors["g_hat"].float() / vectors["g_hat"].float().norm()
            result[name] = unit * float(name.split(" @ ")[1]) * norm
    return result


def c3_conditions(cfg, vectors, arm):
    """Names of the C3-only conditions (main arm): g_hat at the extra doses, then the prefill."""
    if arm != "main":
        return []
    names = [f"g_hat @ {a}" for a in cfg.get("c3_g_hat_alphas", [])] if "g_hat" in vectors else []
    return names + ([PREFILL] if cfg.get("c3_prefill") else [])


def spread(requests, limit):
    """Timing test: `limit` requests per set, evenly spaced over the E5 sample (so every domain is touched)."""
    picked = []
    for dataset in DATASETS:
        rows = [r for r in requests if r["dataset"] == dataset]
        picked += rows[::max(1, len(rows) // limit)][:limit]
    return picked


class StopAtFirstClosedCall(StoppingCriteria):
    def __init__(self, prompt_length, call_id, close_ids, open_index=None):
        self.prompt_length = prompt_length
        self.call_id = call_id
        self.close_ids = close_ids
        self.open_index = open_index   # set by the caller when the opener is the last prompt token (prefill)
        self.closed = False

    def __call__(self, input_ids, scores, **kwargs):
        last = input_ids.shape[1] - 1
        if self.open_index is None and last >= self.prompt_length and input_ids[0, last].item() == self.call_id:
            self.open_index = last
        self.closed = (self.open_index is not None and last - self.open_index >= len(self.close_ids)
                       and input_ids[0, -len(self.close_ids):].tolist() == self.close_ids)
        return torch.tensor([self.closed], dtype=torch.bool, device=input_ids.device)


def tag_ids(tokenizer, cfg):
    opening = tokenizer.encode(CALL_OPEN, add_special_tokens=False)
    closing = tokenizer.encode(CALL_CLOSE, add_special_tokens=False)
    if opening != [cfg["call_token_id"]] or not closing or tokenizer.decode(closing) != CALL_CLOSE:
        raise ValueError("the tokenizer does not reproduce the configured call tags")
    return opening[0], closing


@torch.inference_mode()
def generate(model, tok, cfg, request, condition, delta, arm, tags, prefill=False):
    call_id, closing = tags
    ids = lib.encode(tok, request["prompt"] + (CALL_OPEN if prefill else ""))
    if prefill and (delta is not None or ids[0, -1].item() != call_id):
        raise ValueError("prefill: no vector, and the prompt must end with the call opener")
    # Prefill: the opener counts as the first token of the call, so one token less is generated.
    budget = cfg["max_new_tokens"] - (1 if prefill else 0)
    stopper = StopAtFirstClosedCall(ids.shape[1], call_id, closing, ids.shape[1] - 1 if prefill else None)
    handle = None
    started = time.monotonic()
    if delta is not None:
        handle = model.model.layers[cfg["layer"]].register_forward_pre_hook(first_step_add(delta))
    try:
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, do_sample=False,
                             max_new_tokens=budget, stopping_criteria=StoppingCriteriaList([stopper]),
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    finally:
        if handle is not None:
            handle.remove()
    new = ([call_id] if prefill else []) + out[0, ids.shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    stop = "call_closed" if stopper.closed else "eos" if new[-1] in eos else "token_limit"
    row = {k: request[k] for k in ("dataset", "item_id", "domain", "index", "expected_first_call")}
    if row["domain"] is None:
        del row["domain"]
    row.update(arm=arm, condition=condition, token_ids=new, stop_reason=stop, seconds=time.monotonic() - started)
    if prefill:
        row["prefilled_tokens"] = 1
    trace = read_generation(row, call_id, closing, cfg["max_new_tokens"])
    row.update(first_call=trace.first_call, closed=trace.closed,
               repeated_4gram=max(Counter(zip(new, new[1:], new[2:], new[3:])).values(), default=0) >= 5,
               empty=not tok.decode([i for i in new if i not in eos], skip_special_tokens=True).strip())
    if trace.first_call is not None:
        call = tok.decode(new[trace.first_call-1:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        row["check"] = check_call(call, tool_schema(request["prompt"]), "", request.get("domain"))
        row["check"].pop("grounding", None)
    return row


def run_arm(model, tok, cfg, jobs, treatment, arm, out, meta):
    checkpoint_dir = out / f"checkpoints_{arm}"
    checkpoint_dir.mkdir(exist_ok=True)
    manifest_path = out / f"design_{arm}.json"
    tags = tag_ids(tok, cfg)
    manifest = {**meta, "arm": arm, "conditions": list(treatment), "settings": cfg,
                "c3_conditions": [name for name in treatment if name == PREFILL or name.startswith("g_hat @ ")],
                "call_open_id": tags[0], "call_close_ids": tags[1],
                "requests": [{k: v for k, v in job.items() if k != "prompt"} for job in jobs]}
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("cannot reuse checkpoints from a different C2 design")
    if not manifest_path.exists():
        dump_json(manifest_path, manifest)
    result = out / f"generations_{arm}.jsonl"
    if result.exists():
        raise FileExistsError(f"C2 output already exists: {result}")
    rows = []
    for n, job in enumerate(jobs, 1):
        path = checkpoint_dir / f"{job['dataset']}-{job['index']:04d}.json"
        if path.exists():
            saved = read_json(path)
        else:
            baseline = generate(model, tok, cfg, job, "baseline", None, arm, tags)
            saved = [baseline]
            if (baseline["first_call"] == 1) == job["expected_first_call"]:
                saved += [generate(model, tok, cfg, job, name, vector, arm, tags, prefill=name == PREFILL)
                          for name, vector in treatment.items() if name != "baseline"]
            dump_json(path, saved)
        rows.extend(saved)
        if n == 1 or n % 10 == 0 or n == len(jobs):
            print(f"{arm}: {n}/{len(jobs)} requests stored", flush=True)
    temp = result.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(result)
    print(result, flush=True)
    return rows


def print_timing(rows, jobs, all_jobs, arm):
    """Seconds only (no measure of the experiment): what was spent, and the projection to the whole arm."""
    projected = 0.0
    for dataset in DATASETS:
        done = sum(1 for job in jobs if job["dataset"] == dataset)
        total = sum(1 for job in all_jobs if job["dataset"] == dataset)
        subset = [row["seconds"] for row in rows if row["dataset"] == dataset]
        if done:
            projected += sum(subset) / done * total
            print(f"timing {arm}/{dataset}: {done} requests, {len(subset)} generations, {sum(subset):.0f} s, "
                  f"{sum(subset) / done:.1f} s per request; whole sample {total} requests", flush=True)
    print(f"timing {arm}: projected generation time for the whole arm {projected / 3600:.2f} h (model loading excluded)", flush=True)
    if torch.cuda.is_available():
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)


def main(load_model=lib.load_model):
    lib.setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=lib.ROOT / "configs/c2_qwen3_4b_within_n.yaml")
    parser.add_argument("--part", choices=("dry-run", "main", "removal"), default="dry-run")
    parser.add_argument("--reference-root", type=Path, default=lib.ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--c1-run", type=Path, help="official C1 folder (default: c1_run of the config, under --reference-root)")
    parser.add_argument("--random-controls", type=int, choices=(5, 20))
    parser.add_argument("--limit", type=int, default=0,
                        help="timing test: N requests per set, written to <out>/_limit_test; its files are not results")
    args = parser.parse_args()
    cfg = lib.load_config(args.config)
    if args.random_controls and args.part == "removal":
        parser.error("--random-controls applies to the main arm")
    if args.limit < 0:
        parser.error("--limit must be positive")
    jobs, vectors, k2, hashes = load_e5(cfg, args.reference_root)
    c1_folder = args.c1_run or (args.reference_root / cfg["c1_run"] if cfg.get("c1_run") else None)
    c1 = add_c1_direction(cfg, c1_folder, vectors)
    if cfg.get("require_g_hat") and "g_hat" not in vectors:
        parser.error(f"the config requires g_hat, but it could not be taken from {c1_folder} (C1: {c1}). Nothing was started.")
    if args.part == "dry-run":
        for arm, requests in jobs.items():
            n_random = (args.random_controls or cfg["main_random"]) if arm == "main" else cfg["removal_random"]
            print(arm, len(requests), "requests", list(conditions(cfg, vectors, arm, n_random)))
        return
    n_random = (args.random_controls or cfg["main_random"]) if args.part == "main" else cfg["removal_random"]
    treatment = conditions(cfg, vectors, args.part, n_random)
    out = args.out or lib.ROOT / cfg["output_dir"]
    selected = jobs[args.part]
    if args.limit:
        out, selected = out / "_limit_test", spread(selected, args.limit)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"generations_{args.part}.jsonl").exists():
        parser.error(f"{args.part} is already complete in {out}")
    print(f"{args.part}: {len(selected)} requests x {len(treatment)} conditions {list(treatment)}"
          + (f" | LIMIT {args.limit}: not a result" if args.limit else ""), flush=True)
    tok, model = load_model(cfg)
    execution = lib.run_metadata(cfg)
    print(f"{execution['model_id']} @ {execution['revision'][:12]} | {execution['dtype']} | {execution['device']} | "
          f"git {execution['git_commit'][:12]} dirty={execution['git_dirty']}", flush=True)
    metadata = {"execution": execution, "e5_sha256": hashes, "e5_k2_intervals": k2, "c1": c1, "limit": args.limit}
    rows = run_arm(model, tok, cfg, selected, treatment, args.part, out, metadata)
    print_timing(rows, selected, jobs[args.part], args.part)


if __name__ == "__main__":
    main()
