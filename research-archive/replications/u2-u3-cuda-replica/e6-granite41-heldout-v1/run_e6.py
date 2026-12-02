from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
from safetensors.torch import load_file, save_file

import fit_validate as u3
import plan_b_gate as plan

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
U3 = BASE / "u3-plan-b-calibration-v1"
gate = plan.gate
lib = gate.lib


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def sources():
    cfg = read("e6_config.json")
    assert (cfg["revision"], cfg["model"]) == (plan.REVISION, plan.MODEL)
    assert sha(plan.OUT / "splits.json") == cfg["split_sha256"]
    assert sha(U3 / "directions_fit_only.safetensors") == cfg["vectors_sha256"]
    validation = json.loads((U3 / "u3_summary.json").read_text())
    assert validation["selected_block_zero_based"] == cfg["block"]
    assert validation["natural_fit_per_arm"] == cfg["nat_per_arm"]
    assert validation["E6_test_state_captures"] == 0
    assert json.loads((plan.OUT / "report.json").read_text())["outcome"] == "PASSA"
    return cfg, plan.config()


def load_all():
    cfg, native = sources()
    axes = load_file(str(U3 / "directions_fit_only.safetensors"))
    tok, model = plan.load_model(native)
    model.requires_grad_(False)
    torch.manual_seed(0)
    return cfg, native, axes, tok, model


def pair_ids(tok, native, row, side):
    return lib.encode(tok, gate.render(tok, native, row[side]))


def tok_for(tok, native, condition, inputs):
    if condition["set"] == "pairs":
        row = inputs[condition["pair_id"]]
        return pair_ids(tok, native, row, condition["side"])
    return gate.ids_of(tok, native, inputs[condition["id"]])


def score(logits, call_id):
    logits = logits.float()
    target = logits[:, call_id].clone()
    logits[:, call_id] = -torch.inf
    return (target - logits.max(dim=1).values).cpu()


@torch.inference_mode()
def single(model, ids, call_id):
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    return float(score(logits, call_id)[0])


@torch.inference_mode()
def batch(model, ids, steps, block, call_id):
    steps = steps.to(ids.device)

    def intervene(_module, args):
        x = args[0]
        changed = x.clone()
        changed[:, -1, :] = (x[:, -1, :].float() + steps).to(dtype=x.dtype)
        return changed, *args[1:]

    handle = model.model.layers[block].register_forward_pre_hook(intervene)
    try:
        logits = model(input_ids=ids.expand(len(steps), -1).contiguous(),
                       use_cache=False, logits_to_keep=1).logits[:, -1, :]
        return score(logits, call_id)
    finally:
        handle.remove()


def fingerprint(item):
    return json.dumps([item["messages"], item["tools"]], sort_keys=True, ensure_ascii=False)


def prepare():
    assert not (ROOT / "prepared.json").exists(), "prepare outputs already exist"
    started = time.monotonic()
    cfg, native, axes, tok, model = load_all()
    block, call = cfg["block"], cfg["call_id"]
    split = json.loads((plan.OUT / "splits.json").read_text())
    source_pairs = gate.read_jsonl(ROOT / "pairs_test.jsonl")
    fit_pairs = gate.read_jsonl(U3 / "pairs_fit.jsonl")
    admitted = {r["id"] for r in gate.read_jsonl(U3 / "pair_screen.jsonl") if r["admitted"]}
    assert len(source_pairs) == 200 and not {x["id"] for x in fit_pairs}.intersection(x["id"] for x in source_pairs)
    requests = {r["id"]: r for r in gate.load_requests(native)}
    fit_ids = set().union(*(set(split[name]["fit"]) for name in ("verb_free", "tqa")))
    content = {fingerprint(requests[i]) for i in fit_ids}
    content.update(fingerprint(row[side]) for row in fit_pairs for side in ("clean", "corrupt"))
    pair_duplicates = []
    distinct_pairs = []
    for row in source_pairs:
        keys = [fingerprint(row[side]) for side in ("clean", "corrupt")]
        if any(key in content for key in keys):
            pair_duplicates.append(row["id"])
        else:
            distinct_pairs.append(row)
            content.update(keys)
    pair_gradient_rows = random.Random(cfg["pair_fit_gradient_seed"]).sample(
        [x for x in fit_pairs if x["id"] in admitted], cfg["pair_fit_gradient_n"])
    pair_grads = []
    for row in pair_gradient_rows:
        _, gradient, margin = u3.margin_gradient(model, pair_ids(tok, native, row, "corrupt"), block, call)
        assert margin < 0
        pair_grads.append(gradient)
    pair_grads = torch.stack(pair_grads)
    save_file({"grad_margin_pairs_fit": pair_grads.contiguous()}, str(ROOT / "pairs_fit_gradients.safetensors"))
    write_json(ROOT / "pair_fit_gradient_design.json", {"els": [x["id"] for x in pair_gradient_rows]})
    print(f"Pair calibration gradients {len(pair_grads)} ready | after {time.monotonic() - started:.1f}s")

    policy = cfg["pair_gate"]
    screened, cases = [], []
    for idx, row in enumerate(distinct_pairs, 1):
        margins = {side: single(model, pair_ids(tok, native, row, side), call) for side in ("clean", "corrupt")}
        keep = margins["clean"] >= policy["min_signed_margin"] and margins["corrupt"] <= -policy["min_signed_margin"]
        screened.append({"id": row["id"], "margins": margins, "admitted": keep})
        if keep:
            cases += [
                {"id": f'{row["id"]}:{side}', "set": "pairs", "side": side, "pair_id": row["id"],
                 "baseline_margin": margin, "original_call": margin > 0}
                for side, margin in margins.items()
            ]
        if idx % 50 == 0:
            print(f"Held-out pair gate {idx}/{len(distinct_pairs)} | after {time.monotonic()-started:.1f}s")
    clean, corrupt = (sum(r["margins"][side] > 0 for r in screened) for side in ("clean", "corrupt"))
    pair_gate = {"source_n": len(source_pairs), "excluded_for_duplicate": len(pair_duplicates), "n": len(screened), "clean_top1": clean, "corrupt_top1": corrupt, "admitted": len(cases) // 2}
    pair_gate["passed"] = (clean / len(screened) >= policy["clean_min_top1"] and
                           corrupt / len(screened) <= policy["corrupt_max_top1"] and
                           pair_gate["admitted"] >= policy["min_heldout_admitted"])
    write_json(ROOT / "pair_test_gate.json", {"summary": pair_gate, "rows": screened})
    if not pair_gate["passed"]:
        cases = []
    print("Pair test gate:", pair_gate)

    test_ids = {name: split[name]["test"] for name in ("verb_free", "tqa")}
    assert [len(test_ids[k]) for k in ("verb_free", "tqa")] == [300, 246]
    assert all(not set(split[name]["fit"]).intersection(test_ids[name]) for name in test_ids)
    requested = set().union(*map(set, test_ids.values()))
    known = {r["id"]: r for r in gate.read_jsonl(plan.OUT / "m1.jsonl") if r["id"] in requested}
    tqa_vf_duplicates = []
    pairs = {r["id"]: r for r in source_pairs}
    for name in ("verb_free", "tqa"):
        for id_ in test_ids[name]:
            request = requests[id_]
            key = fingerprint(request)
            if key in content:
                tqa_vf_duplicates.append({"id": id_, "set": name})
                continue
            content.add(key)
            cases.append({"id": id_, "set": name, "original_call": known[id_]["top1"],
                          "domain": request["domain"]})

    e6_inputs = {**requests, **pairs}
    assert len({r["id"] for r in cases}) == len(cases)
    zeros = torch.zeros(cfg["batch"], len(axes["g_hat"]))
    disagreements = []
    for i, record in enumerate(cases, 1):
        ids = tok_for(tok, native, record, e6_inputs)
        if "baseline_margin" not in record:
            record["baseline_margin"] = single(model, ids, call)
        repeats = batch(model, ids, zeros, block, call)
        record["batch_margin"] = float(repeats[0])
        base_call = record["baseline_margin"] > 0
        same_batch = bool(((repeats > 0) == base_call).all())
        record["stable"] = record["original_call"] == base_call and same_batch
        if not record["stable"]:
            disagreements.append({"id": record["id"], "set": record["set"],
                                  "U2_or_pair_call": record["original_call"], "single_call": base_call,
                                  "batch_calls": [bool(x > 0) for x in repeats]})
        if i % 100 == 0 or i == len(cases):
            print(f"Baseline checks {i}/{len(cases)} | {len(disagreements)} discordant | after {time.monotonic()-started:.1f}s")

    populations = {}
    for name in cfg["sets"]:
        selected = [rec for rec in cases if rec["set"] == name]
        counts = Counter(("removal" if r["original_call"] else "induction") for r in selected if r["stable"])
        mismatch = sum(not r["stable"] for r in selected)
        populations[name] = {
            "total": len(selected), "mismatches": mismatch, "stable_counts": dict(counts),
            "passed": bool(selected) and mismatch / len(selected) <= cfg["max_baseline_mismatch"],
        }
    usable = [r for r in cases if r["stable"]]
    report = {"cases": cases, "usable": usable, "pair_gate": pair_gate, "populations": populations,
              "disagreements": disagreements, "excluded_duplicate_content": {"pairs": pair_duplicates, "U2": tqa_vf_duplicates}, "ready": pair_gate["passed"] and all(p["passed"] for p in populations.values()),
              "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30, "seconds": time.monotonic()-started}
    write_json(ROOT / "prepared.json", report)
    print("Baseline gates:", populations, "ready", report["ready"])


def directions(cfg, axes):
    targets = {"v_pair": u3.unit(axes["v_pair"]), "v_nat": u3.unit(axes["v_nat"]),
               "g_hat": u3.unit(axes["g_hat"])}
    gen = torch.Generator(device="cpu").manual_seed(cfg["random_seed"])
    randoms = u3.unit(torch.randn(cfg["random_n"], len(targets["g_hat"]), generator=gen))
    targets.update({f"random_{i:02}": row for i, row in enumerate(randoms)})
    doses = {"primary": cfg["dose_primary"], "small": cfg["dose_small"],
             "quarter": cfg["dose_quarter_of_pair"] * axes["v_pair"].norm().item()}
    specs = []
    for dose_name, e in doses.items():
        specs.extend((dose_name, name, e * unit) for name, unit in targets.items())
    for name in ("v_pair", "v_nat"):
        original = doses["primary"] * targets[name]
        parallel = (original @ targets["g_hat"]) * targets["g_hat"]
        specs.append(("primary", name + "_parallel", parallel))
        specs.append(("primary", name + "_residual", original - parallel))
    return targets, doses, specs


def predict(unit, sign, prompt, pooled, global_reference):
    return {
        "prompt": float(sign * (prompt @ unit)),
        "set": float(sign * (pooled @ unit)),
        "global": float(sign * (pooled @ global_reference) * (global_reference @ unit)),
    }


def measure():
    started = time.monotonic()
    design = read("prepared.json")
    if not design["ready"]:
        print("Run has a failed gate, report the gates only.")
        return
    cfg, native, axes, tok, model = load_all()
    block, call = cfg["block"], cfg["call_id"]
    known = {r["id"]: r for r in gate.load_requests(native)}
    known.update({r["id"]:r for r in gate.read_jsonl(ROOT / "pairs_test.jsonl")})
    axes.update(load_file(str(ROOT / "pairs_fit_gradients.safetensors")))
    targets, doses, specs = directions(cfg, axes)
    means = {s: axes[f"grad_margin_{s}_fit"].mean(0) for s in cfg["sets"]}
    zero = torch.zeros_like(axes["g_hat"])
    results = ROOT / "rows"
    results.mkdir(exist_ok=True)
    total = len(design["usable"])
    meta = {
        "model": plan.MODEL, "revision": plan.REVISION, "block": block, "doses": doses,
        "requests": total, "conditions_per_request": len(specs), "condition_names": [[d, n] for d, n, _ in specs],
        "batch": cfg["batch"], "transformers": __import__("transformers").__version__, "torch": torch.__version__,
        "precision": "BF16, no quantization, all parameters and buffers on CUDA",
        "gpu": torch.cuda.get_device_name(), "design_sha256": sha(ROOT / "prepared.json"),
    }
    meta_path = ROOT / "measurement_design.json"
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == meta
    else:
        write_json(meta_path, meta)
    cap = cfg["batch"] - 1
    print(f"Measuring {total} held-out requests x {len(specs)} interventions, atomic checkpoints.")
    for idx, row in enumerate(design["usable"]):
        output = results / f"{idx:04d}.json"
        if output.exists():
            saved = json.loads(output.read_text())
            assert saved["id"] == row["id"]
            continue
        ids = tok_for(tok, native, row, known)
        _, prompt_gradient, reconstructed = u3.margin_gradient(model, ids, block, call)
        if (reconstructed > 0) != row["original_call"]:
            raise RuntimeError(f'{row["id"]}: native gradient unperturbed decision drifted')
        sign = -1 if row["original_call"] else 1
        observations = []
        for start in range(0, len(specs), cap):
            chunk = specs[start:start+cap]
            shifts = torch.stack([zero, *(sign * delta for _, _, delta in chunk),
                                  *([zero] * (cap - len(chunk)))])
            margins = batch(model, ids, shifts, block, call)
            base = float(margins[0])
            if (base > 0) != row["original_call"]:
                raise RuntimeError(f'{row["id"]}: batched no-op decision drifted')
            for (dose, axis, delta), observed in zip(chunk, margins[1:]):
                post = float(observed)
                observations.append({
                    "dose": dose, "axis": axis, "base": base, "after": post,
                    "delta_oriented": sign * (post - base),
                    "flip": (post > 0) != row["original_call"],
                    "predicted": predict(delta, sign, prompt_gradient, means[row["set"]], targets["g_hat"]),
                })
        # The gradient is archived with each row so a resumed run can recover test coherence exactly.
        write_json(output, {**row, "observations": observations, "gradient": prompt_gradient.tolist()})
        if (idx + 1) % 20 == 0 or idx + 1 == total:
            print(f"interventions {idx + 1}/{total} | {time.monotonic()-started:.1f}s")
    if any(not (results / f"{idx:04d}.json").exists() for idx in range(total)):
        raise RuntimeError("Missing intervention checkpoint")
    write_json(ROOT / "measured.json", {**meta, "seconds": time.monotonic()-started,
               "peak_cuda_gib": torch.cuda.max_memory_allocated()/2**30})
    print("E6 measurement complete.")


if __name__ == "__main__":
    lib.setup_console()
    {"prepare": prepare, "measure": measure}[sys.argv[1]]()
