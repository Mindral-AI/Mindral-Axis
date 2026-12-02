"""Frozen Qwen comparison for sender credit assignment in paired letters."""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import subprocess
from contextlib import ExitStack
from pathlib import Path

import torch
import yaml

from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, choose_device, execution_metadata


SIGNOFF = re.compile(r"(?i)\b(?:(?:cordiali|distinti|cari|migliori) saluti|saluti|cordialmente|distintamente|in fede|con stima|con affetto)\b")


def load_frozen_model(path, *, cpu_backed_prefix=0):
    """Load the pinned shards directly, bypassing slice mapping on Windows."""
    from accelerate import cpu_offload, init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    device = choose_device("cuda")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("this experiment requires CUDA BF16")
    torch.cuda.reset_peak_memory_stats()
    options = {"local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(path, **options)
    if not 0 <= cpu_backed_prefix < config.num_hidden_layers:
        raise ValueError("CPU-backed prefix is outside the decoder")
    tokenizer = AutoTokenizer.from_pretrained(path, **options)
    index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    initialization = init_empty_weights(include_buffers=False) if cpu_backed_prefix else torch.device(device)
    with initialization:
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.tie_weights()
    parameters = dict(model.named_parameters())
    names_with_aliases = dict(model.named_parameters(remove_duplicate=False))
    if not set(parameters) <= set(index) or not set(index) <= set(names_with_aliases):
        raise RuntimeError("checkpoint does not cover the model's unique tensors")
    hashes = {}
    with torch.no_grad():
        for shard in sorted(set(index.values())):
            with (path / shard).open("rb") as stream:
                header_len = int.from_bytes(stream.read(8), "little")
                header = json.loads(stream.read(header_len))
                for name, field in header.items():
                    if name == "__metadata__":
                        continue
                    target = names_with_aliases[name]
                    start, end = field["data_offsets"]
                    if (index[name] != shard or tuple(field["shape"]) != tuple(target.shape)
                            or field["dtype"] != "BF16" or target.dtype != torch.bfloat16
                            or end - start != target.numel() * 2):
                        raise RuntimeError(f"checkpoint tensor mismatch for {name}")
                    stream.seek(8 + header_len + start)
                    raw = bytearray(end - start)
                    if stream.readinto(raw) != len(raw):
                        raise RuntimeError(f"short read for {name}")
                    hashes[name] = hashlib.sha256(raw).hexdigest()
                    if name in parameters:
                        value = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(target.shape)
                        if cpu_backed_prefix:
                            prefix, _, suffix = name.partition("model.layers.")
                            backed = not prefix and bool(suffix) and int(suffix.split(".", 1)[0]) < cpu_backed_prefix
                            set_module_tensor_to_device(model, name, "cpu" if backed else device, value=value)
                        else:
                            target.copy_(value)
                        del value
                    del raw
            print(f"Loaded {shard} into frozen model", flush=True)
        for alias in set(index) - set(parameters):
            canonical = next(name for name, p in parameters.items() if p is names_with_aliases[alias])
            if hashes[alias] != hashes[canonical]:
                raise RuntimeError(f"tied checkpoint alias differs from its canonical tensor: {alias}")
    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model.requires_grad_(False).eval()
    if cpu_backed_prefix:
        model.model.rotary_emb.to(device)
        for i, block in enumerate(model.model.layers):
            if i < cpu_backed_prefix:
                # The resident suffix handles autograd. Early blocks reload BF16 weights for CUDA inference.
                cpu_offload(block, execution_device=torch.device(device), offload_buffers=True)
    return tokenizer, model


def token_ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def form(tokenizer, sender, recipient, body, signoff, *, field_order=None):
    if field_order is None:
        header = f"Lettera da {sender} a {recipient}"
        spans = [(len("Lettera da "), len("Lettera da ") + len(sender)),
                 (len(header) - len(recipient), len(header))]
    else:
        header = "Lettera"
        named = {"sender": ("Mittente", sender), "recipient": ("Destinatario", recipient)}
        bounds = {}
        for role in field_order:
            label, surname = named[role]
            header += f"\n{label}: "
            bounds[role] = (len(header), len(header) + len(surname))
            header += surname
        spans = [bounds["sender"], bounds["recipient"]]
    text = header + "\n\n" + body
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    roles = [[i for i, (a, b) in enumerate(encoded.offset_mapping) if a < hi and b > lo] for lo, hi in spans]
    if not all(roles):
        raise ValueError("surname could not be located in the title")
    signoff_ids = token_ids(tokenizer, signoff)
    names = [token_ids(tokenizer, " " + name) for name in (sender, recipient)]
    bounded = [token_ids(tokenizer, " " + name + "\n") for name in (sender, recipient)]
    if any(all_ids[:len(name)] != name or len(all_ids) != len(name) + 1
           for all_ids, name in zip(bounded, names, strict=True)):
        raise ValueError("surname and newline do not admit the specified token boundary")
    for tail, name in zip(bounded, (sender, recipient), strict=True):
        decoded = tokenizer.decode(encoded.input_ids + signoff_ids + tail, clean_up_tokenization_spaces=False)
        if decoded != text + signoff + " " + name + "\n":
            raise ValueError("token path does not match the canonical closing")
    return {"sender": sender, "recipient": recipient, "body": body, "text": text, "title": roles,
            "ids": encoded.input_ids, "signoff": signoff_ids, "name_tokens": names, "bounded": bounded}


def split(tokenizer, config, key, count, seed):
    cfg = config[key]
    rng = random.Random(seed)
    groups = {}
    for name in cfg["surnames"]:
        width = len(token_ids(tokenizer, " " + name))
        if width > 1:
            groups.setdefault(width, []).append(name)
    pairs = []
    for group in groups.values():
        rng.shuffle(group)
        for left, right in zip(group[::2], group[1::2]):
            pairs.append((left, right))
    rng.shuffle(pairs)
    if len(pairs) < count:
        raise ValueError(f"{key} provides {len(pairs)} evenly tokenized multi-token pairs, need {count}")
    cases = []
    for index, (a, b) in enumerate(pairs[:count]):
        body = cfg["bodies"][index % len(cfg["bodies"])]
        first, second = (form(tokenizer, x, y, body, config["signoff"]) for x, y in ((a, b), (b, a)))
        if (first["title"] != second["title"] or len(first["ids"]) != len(second["ids"])
                or len(first["ids"]) - 64 <= max(first["title"][1])):
            raise ValueError("the swapped title must align and the body must support all distance probes")
        title = set(sum(first["title"], []))
        if any(i not in title and x != y for i, (x, y) in enumerate(zip(first["ids"], second["ids"], strict=True))):
            raise ValueError("the tokenized pair changes outside the surname spans")
        cases.extend((first, second))
    return cases


def block_modules(model):
    modules = {}
    for layer, block in enumerate(model.model.layers):
        modules.update({(layer, "residual"): block, (layer, "attention"): block.self_attn, (layer, "mlp"): block.mlp})
    return modules


def pack(model, tokenizer, cases, *, distance=None, rollout=False):
    prefixes, trajectories, owners = [], [], []
    for case_index, row in enumerate(cases):
        if distance is None:
            prefix = row["ids"]
            extra = row["signoff"]
        else:
            path = row["ids"] + row["signoff"]
            prefix = path[:len(path) - distance]
            extra = []
        for alternative in range(1 if rollout else 2):
            prefixes.append(prefix)
            owners.append(case_index)
            trajectories.append([] if rollout else extra + row["bounded"][alternative])
    width = max(map(len, prefixes))
    max_tail = max(map(len, trajectories))
    ids, masks, sites = [], [], {"title": [], "sender_slot": [], "recipient_slot": [], "body": []}
    for j, (prefix, tail, owner) in enumerate(zip(prefixes, trajectories, owners, strict=True)):
        gap = width - len(prefix)
        trailing = max_tail - len(tail)
        pad = tokenizer.pad_token_id
        ids.append([pad] * gap + prefix + tail + [pad] * trailing)
        masks.append([0] * gap + [1] * (len(prefix) + len(tail)) + [0] * trailing)
        for slot, occupied in zip(("sender_slot", "recipient_slot"), cases[owner]["title"], strict=True):
            location = [(j, gap + position) for position in occupied]
            sites[slot].extend(location)
            sites["title"].extend(location)
        sites["body"].append((j, width - 1))
    mask = torch.tensor(masks, device=model.device)
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    inputs = dict(input_ids=torch.tensor(ids, device=model.device), attention_mask=mask, position_ids=positions)
    points = {}
    for name, values in sites.items():
        row, col = torch.tensor(values, device=model.device).T
        mirror = row ^ (1 if rollout else 2)
        points[name] = ((row, col), (mirror, col))
    return inputs, points, width, trajectories


def states(output):
    return output[0] if isinstance(output, tuple) else output


def replace(output, value):
    return (value, *output[1:]) if isinstance(output, tuple) else value


def add_capture(stack, modules, points, selection, found):
    for key in selection:
        def hook(_module, _args, output, key=key):
            before = states(output)
            at, mirror = points[key[2]]
            original, donor = before[at].clone(), before[mirror].clone()
            found[key] = (original, donor)
        stack.callback(modules[key[:2]].register_forward_hook(hook).remove)


def add_edit(stack, modules, points, key, cached, mode, seed):
    original, donor = cached[key]
    if mode == "donor":
        target = donor
    elif mode == "zero":
        target = torch.zeros_like(original)
    elif mode == "sham":
        target = original
    else:
        delta = donor.float() - original.float()
        rng = torch.Generator(device=delta.device).manual_seed(seed)
        direction = torch.randn(delta.shape, device=delta.device, generator=rng)
        target = (original.float() + torch.nn.functional.normalize(direction, dim=-1) *
                  delta.norm(dim=-1, keepdim=True)).to(original.dtype)
    at, _ = points[key[2]]

    def patch(_module, _args, output):
        changed = states(output).clone()
        changed[at] = target
        return replace(output, changed)

    stack.callback(modules[key[:2]].register_forward_hook(patch).remove)


def score_paths(model, packed, modules, *, selection=(), edit=None, extra_edits=()):
    inputs, points, width, paths = packed
    found = {}
    count = max(map(len, paths))
    index = torch.arange(width - 1, width - 1 + count, device=model.device)
    with ExitStack() as hooks:
        add_capture(hooks, modules, points, selection, found)
        if edit is not None:
            add_edit(hooks, modules, points, *edit)
        for additional in extra_edits:
            add_edit(hooks, modules, points, *additional)
        logits = model(**inputs, use_cache=False, logits_to_keep=index).logits.float()
    ids = torch.tensor([p + [0] * (count - len(p)) for p in paths], device=model.device)
    logprobs = (logits.gather(-1, ids.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(dim=-1)).tolist()
    return [v[:len(p)] for v, p in zip(logprobs, paths, strict=True)], found


def contrasts(cases, prob, distance):
    output = []
    for i, case in enumerate(cases):
        offset = len(case["signoff"]) if distance is None else 0
        pair = []
        for k in range(2):
            scores = prob[2 * i + k]
            pair.append({"next_logp": scores[0], "first_surname_logp": scores[offset],
                         "surname_logp": sum(scores[offset:-1]), "bounded_surname_logp": sum(scores[offset:]),
                         "closure_logp": sum(scores), "per_token_logp": scores})
        output.append({"sender": case["sender"], "recipient": case["recipient"],
                       "correct": pair[0], "wrong": pair[1],
                       "first_margin": pair[0]["first_surname_logp"] - pair[1]["first_surname_logp"],
                       "full_margin": pair[0]["surname_logp"] - pair[1]["surname_logp"]})
    return output


def effect(baseline, changed):
    return statistics.mean(x["full_margin"] - y["full_margin"] for x, y in zip(baseline, changed, strict=True))


def summarize(rows):
    fields = ("next_logp", "first_surname_logp", "surname_logp", "bounded_surname_logp", "closure_logp")
    return dict(n=len(rows), full_margin=statistics.mean(x["full_margin"] for x in rows),
                first_margin=statistics.mean(x["first_margin"] for x in rows),
                correct_preferred=sum(x["full_margin"] > 0 for x in rows),
                arithmetic_mean_probability={arm: {f: statistics.mean(math.exp(r[arm][f]) for r in rows)
                                                   for f in fields} for arm in ("correct", "wrong")})


@torch.inference_mode()
def calibrate(model, tokenizer, cases, config, modules):
    residual = [(layer, "residual", site) for layer in range(len(model.model.layers)) for site in ("title", "body")]
    all_scores = {}

    def evaluate(keys):
        output = {key: [] for key in keys}
        for start in range(0, len(cases), config["batch_size"]):
            batch = cases[start:start + config["batch_size"]]
            packed = pack(model, tokenizer, batch)
            native, cached = score_paths(model, packed, modules, selection=keys)
            base = contrasts(batch, native, None)
            for key in keys:
                patched, _ = score_paths(model, packed, modules, edit=(key, cached, "donor", config["seed"]))
                output[key].append(effect(base, contrasts(batch, patched, None)))
        all_scores.update({key: statistics.mean(vals) for key, vals in output.items()})

    evaluate(residual)
    print("Completed residual calibration at all 28 blocks", flush=True)
    components = []
    for site in ("title", "body"):
        best = sorted((key for key in residual if key[2] == site), key=all_scores.__getitem__, reverse=True)
        for layer, _, _ in best[:config["component_layers_per_site"]]:
            components.extend((layer, kind, site) for kind in ("attention", "mlp"))
    evaluate(components)
    chosen = {}
    for kind in ("attention", "mlp"):
        chosen[kind] = max((key for key in components if key[1] == kind), key=all_scores.__getitem__)
    chosen["residual"] = max(residual, key=all_scores.__getitem__)
    print(f"Selected on calibration only: {chosen}", flush=True)
    return chosen, [{"layer": k[0], "module": k[1], "site": k[2], "toward_donor_log_odds": v}
                    for k, v in all_scores.items()]


def generate(model, tokenizer, packed, modules, limit, selection=(), edit=None, capture_only=False):
    inputs, points, _, _ = packed
    found = {}
    with ExitStack() as hooks:
        add_capture(hooks, modules, points, selection, found)
        if edit is not None:
            add_edit(hooks, modules, points, *edit)
        out = model(**inputs, use_cache=not capture_only, logits_to_keep=1)
    if capture_only:
        return None, found
    mask, positions = inputs["attention_mask"], inputs["position_ids"][:, -1:]
    eos = model.generation_config.eos_token_id
    eos_ids = torch.tensor(eos if isinstance(eos, list) else [eos], device=model.device)
    finished = torch.zeros(mask.shape[0], device=model.device, dtype=torch.bool)
    tokens = []
    for i in range(limit):
        token = out.logits[:, -1].argmax(dim=-1)
        token = torch.where(finished, tokenizer.pad_token_id, token)
        tokens.append(token)
        finished |= torch.isin(token, eos_ids)
        if finished.all().item() or i + 1 == limit:
            break
        mask = torch.cat((mask, torch.ones_like(token[:, None])), dim=1)
        positions = positions + 1
        out = model(input_ids=token[:, None], attention_mask=mask, position_ids=positions,
                    past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    return tokenizer.batch_decode(torch.stack(tokens, dim=1).tolist(), skip_special_tokens=True), found


def classify(case, suffix):
    closing = SIGNOFF.search(suffix)
    after = suffix[closing.end():] if closing else ""
    after = after.strip(" \t\r\n,.:;-*#_")
    name = None
    for key in ("sender", "recipient"):
        if re.match(re.escape(case[key]) + r"(?=$|[\s.,!?:;*\-])", after, re.I):
            name = key
            break
    return {"completion": suffix, "signoff": closing is not None, "signed": name}


@torch.inference_mode()
def confirm(model, tokenizer, cases, chosen, config, modules):
    edits = {f"{label}:{mode}": (site, mode) for label, site in chosen.items()
             for mode in ("donor", "noise", "zero", "sham")}
    scored = {k: [] for k in ("native", *edits)}
    generated = {k: [] for k in ("native", "attention:donor", "attention:noise", "attention:zero",
                                  "attention:sham", "mlp:donor", "residual:donor")}
    trajectory = {str(d): [] for d in config["distances"]}
    norms = {k: [] for k in chosen}
    for start in range(0, len(cases), config["batch_size"]):
        batch = cases[start:start + config["batch_size"]]
        paired = pack(model, tokenizer, batch)
        p, cached = score_paths(model, paired, modules, selection=chosen.values())
        scored["native"].extend(contrasts(batch, p, None))
        for k, key in chosen.items():
            x, y = cached[key]
            norms[k].extend((y.float() - x.float()).norm(dim=-1).tolist())
        for tag, (key, mode) in edits.items():
            p, _ = score_paths(model, paired, modules, edit=(key, cached, mode, config["seed"] + start))
            scored[tag].extend(contrasts(batch, p, None))
        for distance in config["distances"]:
            p, _ = score_paths(model, pack(model, tokenizer, batch, distance=distance), modules)
            trajectory[str(distance)].extend(contrasts(batch, p, distance))
        greedy = pack(model, tokenizer, batch, rollout=True)
        text, _ = generate(model, tokenizer, greedy, modules, config["generation_limit"])
        generated["native"].extend(classify(case, suffix) for case, suffix in zip(batch, text, strict=True))
        _, cached_rollout = generate(model, tokenizer, greedy, modules, 0, selection=chosen.values(), capture_only=True)
        for tag in generated.keys() - {"native"}:
            key, mode = edits[tag]
            text, _ = generate(model, tokenizer, greedy, modules, config["generation_limit"],
                               edit=(key, cached_rollout, mode, config["seed"] + start))
            generated[tag].extend(classify(case, suffix) for case, suffix in zip(batch, text, strict=True))
        print(f"Confirmed {start + len(batch)}/{len(cases)} role orientations", flush=True)
    summary = {k: summarize(v) for k, v in scored.items()}
    for k, rows in scored.items():
        summary[k]["toward_donor_log_odds"] = effect(scored["native"], rows)
        for field in ("next_logp", "first_surname_logp", "surname_logp", "closure_logp"):
            summary[k][f"delta_mean_correct_{field}"] = statistics.mean(
                y["correct"][field] - x["correct"][field] for x, y in zip(scored["native"], rows, strict=True))
    return {"scored": scored, "summary": summary, "trajectory": trajectory,
            "trajectory_summary": {d: summarize(v) for d, v in trajectory.items()},
            "generated": generated, "generation_summary": {
                k: {"n": len(v), "signoff": sum(r["signoff"] for r in v),
                    "sender": sum(r["signed"] == "sender" for r in v), "recipient": sum(r["signed"] == "recipient" for r in v)}
                for k, v in generated.items()}, "activation_delta_norm_medians": {k: statistics.median(v) for k,v in norms.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/axis_cglm_r33.yaml"))
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.model_dir.name != LARGER_REVISION:
        parser.error("use a new result path and the pinned Qwen snapshot")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["batch_size"] % 2:
        parser.error("each batch must hold whole swapped pairs")
    if args.check_data:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    else:
        tokenizer, model = load_frozen_model(args.model_dir)
    sets = {k: split(tokenizer, config, k, config[f"{k}_pairs"], config["seed"] + i)
            for i, k in enumerate(("calibration", "confirmation"))}
    for k,v in sets.items():
        print(k,[(r["sender"], r["recipient"], list(map(len, r["name_tokens"]))) for r in v[::2]], flush=True)
    if args.check_data:
        return
    modules = block_modules(model)
    chosen, sweep = calibrate(model, tokenizer, sets["calibration"], config, modules)
    measurement = confirm(model, tokenizer, sets["confirmation"], chosen, config, modules)
    write_report(args.out, {"model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION, **execution_metadata(model),
                            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                            "config": config, "data": sets, "calibration": sweep, "chosen": chosen, **measurement})


if __name__ == "__main__":
    main()
