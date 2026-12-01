"""Generate C2 tool-call traces with a single intervention during prefill."""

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


def load_e5(cfg, root):
    e5cfg = lib.load_config(lib.ROOT / cfg["e5_config"])
    for key in ("model_id", "revision", "dataset_revision", "layer", "seed"):
        if cfg[key] != e5cfg[key]:
            raise ValueError(f"{key} must match E5")
    directory = root / e5cfg["output_dir"]
    paths = [directory / name for name in ("rows_meta.json", "directions.safetensors", "summary.json")]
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
    if result.get("meta", {}).get("result_role") == "replica":
        raise ValueError("choose the C1 artifacts from the official workstation")
    source = folder / "directions.safetensors"
    digest = sha256(source)
    if digest != cfg["c1_directions_sha256"]:
        raise ValueError("the C1 directions do not match the official workstation manifest")
    summary = {"outcome": label, "summary_sha256": sha256(folder / "summary.json"), "directions_sha256": digest}
    if result.get("anchor_check", {}).get("passed") and label and label.startswith(("OUTCOME 1:", "OUTCOME 2:")):
        vectors["g_hat"] = load_file(str(source))["g_hat"]
    return summary


def conditions(cfg, vectors, arm, n_random):
    names = list(cfg[f"{arm}_directions"])
    if arm == "main" and "g_hat" in vectors:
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
    return result


class StopAtFirstClosedCall(StoppingCriteria):
    def __init__(self, prompt_length, call_id, close_ids):
        self.prompt_length = prompt_length
        self.call_id = call_id
        self.close_ids = close_ids
        self.open_index = None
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
def generate(model, tok, cfg, request, condition, delta, arm, tags):
    call_id, closing = tags
    ids = lib.encode(tok, request["prompt"])
    budget = cfg["max_new_tokens"]
    stopper = StopAtFirstClosedCall(ids.shape[1], call_id, closing)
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
    new = out[0, ids.shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    stop = "call_closed" if stopper.closed else "eos" if new[-1] in eos else "token_limit"
    row = {k: request[k] for k in ("dataset", "item_id", "domain", "index", "expected_first_call")}
    if row["domain"] is None:
        del row["domain"]
    row.update(arm=arm, condition=condition, token_ids=new, stop_reason=stop, seconds=time.monotonic() - started)
    trace = read_generation(row, call_id, closing, budget)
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
                saved += [generate(model, tok, cfg, job, name, vector, arm, tags)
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


def main(load_model=lib.load_model):
    lib.setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=lib.ROOT / "configs/c2_qwen3_4b_within_n.yaml")
    parser.add_argument("--part", choices=("dry-run", "main", "removal"), default="dry-run")
    parser.add_argument("--reference-root", type=Path, default=lib.ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--c1-run", type=Path)
    parser.add_argument("--random-controls", type=int, choices=(5, 20))
    args = parser.parse_args()
    cfg = lib.load_config(args.config)
    if args.random_controls and args.part == "removal":
        parser.error("--random-controls applies to the main arm")
    jobs, vectors, k2, hashes = load_e5(cfg, args.reference_root)
    c1 = add_c1_direction(cfg, args.c1_run, vectors)
    if args.part == "dry-run":
        for arm, requests in jobs.items():
            n_random = (args.random_controls or cfg["main_random"]) if arm == "main" else cfg["removal_random"]
            print(arm, len(requests), "requests", list(conditions(cfg, vectors, arm, n_random)))
        return
    n_random = (args.random_controls or cfg["main_random"]) if args.part == "main" else cfg["removal_random"]
    treatment = conditions(cfg, vectors, args.part, n_random)
    out = args.out or lib.ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"generations_{args.part}.jsonl").exists():
        parser.error(f"{args.part} is already complete in {out}")
    tok, model = load_model(cfg)
    metadata = {"execution": lib.run_metadata(cfg), "e5_sha256": hashes, "e5_k2_intervals": k2, "c1": c1}
    run_arm(model, tok, cfg, jobs[args.part], treatment, args.part, out, metadata)


if __name__ == "__main__":
    main()
