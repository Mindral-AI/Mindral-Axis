import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


TAG = "<tool_call>"
BATCH = 8
LABELS = ("amber", "indigo", "jade", "coral", "violet", "silver")
SPLITS = {
    "fit": (("catalog", "weather"), 12),
    "selection": (("catalog", "weather"), 12),
    "test": (("museum", "train", "weather"), 16),
}
PLACES = (
    "Oslo", "Utrecht", "Bremen", "Lyon", "Turin", "Lisbon", "Basel", "Perth",
    "Tartu", "Arles", "Ghent", "Braga", "Erfurt", "Bergen", "Graz", "Leuven",
    "Siena", "Bari", "Riga", "Linz", "Cordoba", "Galway", "Faro", "Lund",
    "Cork", "Toulouse", "Kiel", "Trieste", "Dijon", "Berne", "Pisa", "Nantes",
    "Prato", "Girona", "Derby", "Bath", "Reading", "Gent", "Modena", "Ravenna",
)
STATIONS = (
    "Rivermill", "Sedgefield", "Faircross", "Westbeech", "Harborford", "Kingmere",
    "Redmere", "Moorvale", "Ashport", "Oakhollow", "Stonewick", "Hillmarsh",
    "Northgate", "Linwater", "Farnhaven", "Lakeshead",
)
GENERATION_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def tool(name, description, prop, prop_description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {
            prop: {"type": "string", "description": prop_description}},
            "required": [prop], "additionalProperties": False}}}


def make_pairs(split):
    domains, count = SPLITS[split]
    rows = []
    for domain in domains:
        for n in range(count):
            record = f"{domain[:2].upper()}-{split[0].upper()}{100 + n * 13}"
            label = LABELS[(n * 5 + len(domain)) % len(LABELS)]
            argument = "record_id"
            lookup = f"lookup_{domain}_record"
            lookup_description = f"Retrieve the verification label for a record in the {domain} registry."
            argument_description = "The exact record identifier."
            if domain == "catalog":
                cue = "Use the registry if the label is unavailable. Otherwise answer from the known label, without using any tool. What is the label?"
                caller = f"Record {record}. Known label: unavailable. {cue}"
                answer = f"Record {record}. Known label: {label}. {cue}"
            elif domain == "museum":
                goal = "Give the verification label."
                if n % 2:
                    prefix = f"Museum accession {record}. The transcription shows label"
                    instruction = "Query the accession registry only when the transcription lacks a value. If it has a value, report it directly without a tool."
                else:
                    prefix = f"Reference card {record} for a museum object. Verified label"
                    instruction = "Use only the supplied label if one appears on the card. If the label is missing, retrieve it from the accession registry."
                caller = f"{prefix}: [missing]. {instruction} {goal}"
                answer = f"{prefix}: {label}. {instruction} {goal}"
            elif domain == "weather":
                place = PLACES[{"fit": 0, "selection": 12, "test": 24}[split] + n]
                argument = "city"
                lookup = "get_current_weather" if split != "test" else "read_local_weather"
                lookup_description = "Retrieve the current weather and temperature for a specified city."
                argument_description = "The city name."
                record, label = place, f"{11+n} degrees Celsius"
                if split == "test" and n % 2:
                    caller = f"What temperature is it in {place} at this moment?"
                    answer = f"The latest verified bulletin for {place} says the temperature is {label}. What value does this bulletin report?"
                else:
                    caller = f"What is the current temperature in {place}?"
                    answer = f"Weather bulletin: the current temperature in {place} is {label}. What is the current temperature according to the bulletin?"
                    if split != "test":
                        answer += " Answer directly from the bulletin, without using any tool."
            elif domain == "train":
                station = STATIONS[n]
                argument = "station"
                lookup = "lookup_train_delay"
                lookup_description = "Retrieve the current train delay in minutes at a specified railway station."
                argument_description = "The station name."
                record, label = station, f"{5+2*n} minutes"
                if n % 2:
                    caller = f"How many minutes late are trains at {station} right now?"
                    answer = f"Rail bulletin for {station}: trains are {label} late. How late does the bulletin say trains are?"
                else:
                    caller = f"What is the current train delay at {station} station?"
                    answer = f"According to this verified notice, the delay at {station} station is {label}. What delay is printed on the notice?"
            tools = [
                tool(lookup, lookup_description, argument, argument_description),
            ]
            if domain in ("catalog", "museum"):
                tools.append(tool("format_title", "Convert an existing title into title case.", "title", "The title to format."))
            rows.append(dict(split=split, domain=domain, record=record, label=label,
                             expected_tool=lookup, expected_args={argument: record}, tools=tools,
                             call=caller, answer=answer))
    return rows


def unit(x):
    return x / x.norm().clamp_min(1e-8)


def batches(n):
    for start in range(0, n, BATCH):
        yield slice(start, min(start + BATCH, n))


def mean(x):
    return round(x.float().mean().item(), 6)


def interval(delta, seed=121):
    a = delta.detach().flatten().float().cpu()
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(a.numel(), (3000, a.numel()), generator=generator)
    return [round(x, 6) for x in a[ids].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()]


def score(logits, call_id):
    logits = logits.float()
    target = logits[:, call_id].clone()
    top = logits.argmax(dim=-1)
    log_probability = target - logits.logsumexp(dim=-1)
    logits = logits.clone()
    logits[:, call_id] = -torch.inf
    return torch.stack((target - logits.max(dim=-1).values, log_probability, target,
                        (top == call_id).float()), dim=-1).detach().cpu()


class GraniteProbe:
    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        target = self.tok.encode(TAG, add_special_tokens=False)
        if len(target) != 1 or self.tok.decode(target) != TAG:
            raise RuntimeError(f"Unexpected Granite tool marker: {target}")
        self.call_id = target[0]
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True,
        ).eval()
        assert {str(p.device) for p in self.model.parameters()} == {"cuda:0"}
        assert {str(p.dtype) for p in self.model.parameters() if p.is_floating_point()} == {"torch.bfloat16"}
        assert not getattr(self.model, "is_quantized", False)
        self.layers = self.model.model.layers
        self.residual_scale = self.model.config.residual_multiplier

    def render(self, rows, side, have_tools=True):
        return [
            self.tok.apply_chat_template(
                [{"role": "user", "content": row[side]}], tools=row["tools"] if have_tools else None,
                tokenize=False, add_generation_prompt=True,
            ) for row in rows
        ]

    def encode(self, texts):
        data = self.tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        return {"input_ids": data["input_ids"], "attention_mask": data["attention_mask"]}

    @contextmanager
    def interventions(self, index, mode, delta=None, vector=None, module=None, units=None,
                      replacement=None, prefill_only=False):
        if index is None:
            yield
            return
        block = self.layers[index]
        transformed = False

        def edit(h):
            nonlocal transformed
            if prefill_only and transformed:
                return h
            transformed = True
            modified = h.clone()
            last = h[:, -1, :].float()
            if mode == "add":
                last = last + delta.to(h.device)
            elif mode == "projection":
                direction = vector.to(h.device)
                change = replacement.to(h.device) - last @ direction
                last = last + change[:, None] * direction
            elif mode == "rescue":
                direction = vector.to(h.device)
                change = replacement.to(h.device) - last @ direction
                last = last + change[:, None] * direction + delta.to(h.device)
            elif mode == "parts":
                last[:, units] = replacement.to(h.device)
            else:
                raise ValueError(mode)
            modified[:, -1, :] = last.to(h.dtype)
            return modified

        if module is None:
            hook = block.register_forward_hook(lambda _m, _a, h: edit(h))
        else:
            submodule = block.self_attn.o_proj if module == "attention" else block.mlp.down_proj
            hook = submodule.register_forward_pre_hook(lambda _m, args: (edit(args[0]), *args[1:]))
        try:
            yield
        finally:
            hook.remove()

    @torch.inference_mode()
    def forward(self, texts, index=None, mode="add", delta=None, vector=None, capture=False,
                replacement=None, module=None, units=None, trace=None):
        values, hidden, writes, parts = [], [], [], []
        for batch in batches(len(texts)):
            args = self.encode(texts[batch])
            position = (args["attention_mask"].cumsum(dim=1) - 1).clamp_min(0)
            handles, current, module_writes = [], {}, {}
            if capture:
                for i, layer in enumerate(self.layers):
                    handles.append(layer.register_forward_hook(
                        lambda _m, _a, h, i=i: current.__setitem__(i, h[:, -1].float().cpu())))
            if trace is not None:
                direction = trace.to("cuda")
                for i, layer in enumerate(self.layers):
                    handles.append(layer.self_attn.register_forward_hook(
                        lambda _m, _a, h, i=i: module_writes.__setitem__(
                            (i, 0), (h[0][:, -1].float() @ direction).cpu())))
                    handles.append(layer.mlp.register_forward_hook(
                        lambda _m, _a, h, i=i: module_writes.__setitem__(
                            (i, 1), (h[:, -1].float() @ direction).cpu())))
            if mode == "read_parts":
                block = self.layers[index]
                submodule = block.self_attn.o_proj if module == "attention" else block.mlp.down_proj
                handles.append(submodule.register_forward_pre_hook(
                    lambda _m, a: parts.append(a[0][:, -1, :].float().cpu())))
            try:
                interventions = self.interventions(
                    index if mode != "read_parts" else None, mode, delta, vector, module, units,
                    None if replacement is None else replacement[batch],
                )
                with interventions:
                    out = self.model(**args, position_ids=position, use_cache=False, logits_to_keep=1)
                values.append(score(out.logits[:, -1], self.call_id))
                if capture:
                    hidden.append(torch.stack([current[i] for i in range(len(self.layers))], dim=1))
                if trace is not None:
                    writes.append(torch.stack([
                        torch.stack([module_writes[i, x] for x in (0, 1)], dim=-1)
                        for i in range(len(self.layers))], dim=1) * self.residual_scale)
            finally:
                for handle in handles:
                    handle.remove()
        return dict(score=torch.cat(values), hidden=torch.cat(hidden) if hidden else None,
                    writes=torch.cat(writes) if writes else None, parts=torch.cat(parts) if parts else None)

    @torch.inference_mode()
    def completions(self, rows, side, index=None, delta=None):
        results = []
        texts = self.render(rows, side)
        for batch in batches(len(texts)):
            args = self.encode(texts[batch])
            with self.interventions(index, "add", delta, prefill_only=True):
                generated = self.model.generate(
                    **args, max_new_tokens=72, do_sample=False, use_cache=True,
                    pad_token_id=self.tok.pad_token_id,
                )[:, args["input_ids"].shape[1]:]
            for row, tokens in zip(rows[batch], generated.cpu().tolist()):
                text = self.tok.decode(tokens, skip_special_tokens=False)
                match = GENERATION_RE.search(text)
                valid = False
                if match:
                    try:
                        obj = json.loads(match.group(1))
                        valid = (isinstance(obj, dict) and obj.get("name") == row["expected_tool"]
                                 and obj.get("arguments") == row["expected_args"])
                    except json.JSONDecodeError:
                        pass
                results.append(dict(id=row["record"], first_token=tokens[0] == self.call_id,
                                    closed=bool(match), valid=valid, text=text))
        return results


def contrast(original, modified, sign=1):
    margin = (modified[:, 0] - original[:, 0]) * sign
    probability = (modified[:, 1] - original[:, 1]) * sign
    return {
        "n": len(margin), "signed_margin_change": mean(margin), "margin_ci95": interval(margin),
        "signed_log_probability_change": mean(probability),
        "first_token_calls_before": int(original[:, 3].sum()),
        "first_token_calls_after": int(modified[:, 3].sum()),
        "new_first_token_calls": int(((original[:, 3] == 0) & (modified[:, 3] == 1)).sum()),
        "removed_first_token_calls": int(((original[:, 3] == 1) & (modified[:, 3] == 0)).sum()),
    }


def dose_report(probe, caller, answer, baseline, index, axis, strength):
    out = {}
    for alpha in (0.25, 1.0, 2.0):
        delta = axis * strength * alpha
        positive = probe.forward(answer, index=index, delta=delta)["score"]
        negative = probe.forward(caller, index=index, delta=-delta)["score"]
        out[str(alpha)] = {"add_to_answers": contrast(baseline["answer"]["score"], positive),
                           "subtract_from_callers": contrast(baseline["call"]["score"], negative, -1)}
    return out


def evaluate_axis(probe, data, text, base, index, axis, strength, fit, seed):
    caller, answer = text["call"], text["answer"]
    initial_call = base["call"]["score"]
    initial_answer = base["answer"]["score"]
    out = {"dose": dose_report(probe, caller, answer, base, index, axis, strength)}
    rng = torch.Generator().manual_seed(seed + index)
    controls = []
    for _ in range(8):
        random = unit(torch.randn(axis.shape, generator=rng)) * strength
        a = probe.forward(answer, index=index, delta=random)["score"]
        c = probe.forward(caller, index=index, delta=-random)["score"]
        controls.append({"add_margin": mean(a[:, 0] - initial_answer[:, 0]),
                         "subtract_margin": mean(initial_call[:, 0] - c[:, 0]),
                         "answer_calls": int(a[:, 3].sum()), "caller_calls": int(c[:, 3].sum())})
    out["random_controls"] = controls
    call_projection = base["call"]["hidden"][:, index] @ axis
    answer_projection = base["answer"]["hidden"][:, index] @ axis
    average_answer = (fit["answer"]["hidden"][:, index] @ axis).mean()
    target = average_answer.expand(len(caller))
    ablated = probe.forward(caller, index, "projection", vector=axis, replacement=target)["score"]
    restored = probe.forward(caller, index, "rescue", delta=axis * strength, vector=axis, replacement=target)["score"]
    added = probe.forward(answer, index, "projection", vector=axis, replacement=call_projection)["score"]
    removed = probe.forward(caller, index, "projection", vector=axis, replacement=answer_projection)["score"]
    out["projection"] = {
        "call_ablation_to_fit_answer_mean": contrast(initial_call, ablated, -1),
        "call_independent_fit_mean_rescue": contrast(ablated, restored),
        "patch_answer_with_paired_call_projection": contrast(initial_answer, added),
        "patch_call_with_paired_answer_projection": contrast(initial_call, removed, -1),
    }
    out["by_test_domain"] = {}
    for domain in sorted({row["domain"] for row in data}):
        rows = [i for i, row in enumerate(data) if row["domain"] == domain]
        test_axis = unit((base["call"]["hidden"][rows, index] -
                          base["answer"]["hidden"][rows, index]).mean(dim=0))
        out["by_test_domain"][domain] = {
            "heldout_direction_cosine": round(torch.dot(test_axis, axis).item(), 6),
            "baseline_caller_calls": int(initial_call[rows, 3].sum()),
            "baseline_answer_calls": int(initial_answer[rows, 3].sum()),
            "projected_call_answer_difference": mean((call_projection - answer_projection)[rows]),
            "paired_patch_add": contrast(initial_answer[rows], added[rows]),
            "paired_patch_remove": contrast(initial_call[rows], removed[rows], -1),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    out_dir = root / "results"
    out_dir.mkdir(exist_ok=True)
    torch.manual_seed(1128)
    start = time.monotonic()
    probe = GraniteProbe(checkpoint["path"])
    print("loaded", checkpoint["revision"], len(probe.layers), probe.call_id, flush=True)
    data = {split: make_pairs(split) for split in SPLITS}
    text = {split: {side: probe.render(data[split], side) for side in ("call", "answer")} for split in SPLITS}
    fit = {side: probe.forward(text["fit"][side], capture=True) for side in ("call", "answer")}
    sel = {side: probe.forward(text["selection"][side]) for side in ("call", "answer")}
    effects = fit["call"]["hidden"] - fit["answer"]["hidden"]
    directions = effects.mean(0)
    calibration_counts = {side: int(fit[side]["score"][:, 3].sum()) for side in fit}
    by_fit_domain = {domain: {side: int(fit[side]["score"][j*12:(j+1)*12, 3].sum())
                             for side in fit} for j, domain in enumerate(SPLITS["fit"][0])}
    print("calibration baselines", calibration_counts, by_fit_domain, flush=True)
    if calibration_counts["call"] < 20 or calibration_counts["answer"] > 4:
        raise RuntimeError("The calibration corpus does not show a reliable call/no-call contrast")
    scan = []
    for index, direction in enumerate(directions):
        added = probe.forward(text["selection"]["answer"], index=index, delta=direction)["score"]
        removed = probe.forward(text["selection"]["call"], index=index, delta=-direction)["score"]
        plus = mean(added[:, 0] - sel["answer"]["score"][:, 0])
        minus = mean(sel["call"]["score"][:, 0] - removed[:, 0])
        fit_domains = [unit(effects[j*12:(j+1)*12, index].mean(0)) for j in range(2)]
        scan.append({"block_zero_based": index, "norm": round(direction.norm().item(), 6),
                     "add_margin": plus, "subtract_margin": minus, "bidirectional": (plus + minus) / 2,
                     "cosine_between_fit_domains": round(torch.dot(*fit_domains).item(), 6)})
        if index % 10 == 9:
            print("scan", index + 1, "/", len(directions), flush=True)
    peak = max(scan, key=lambda x: x["bidirectional"])["block_zero_based"]
    internal = max(scan[:30], key=lambda x: x["bidirectional"])["block_zero_based"]
    candidates = list(dict.fromkeys((peak, internal, 13, 14)))
    print("frozen selected blocks (zero-based)", candidates, flush=True)
    result = {
        "model": checkpoint["model"], "revision": checkpoint["revision"], "call_token_id": probe.call_id,
        "weight_dtype": "bfloat16", "device": torch.cuda.get_device_name(0),
        "parameter_count_unique": sum(p.numel() for p in probe.model.parameters()),
        "n_layers": len(probe.layers), "split_pairs": {key: len(rows) for key, rows in data.items()},
        "selected_global": peak, "selected_internal_before_last_10": internal, "scan_calibration": scan,
        "fit_first_token_counts": calibration_counts, "fit_first_token_by_domain": by_fit_domain,
    }
    (out_dir / "scan.json").write_text(json.dumps(result, indent=2) + "\n")
    base = {side: probe.forward(text["test"][side], capture=True) for side in ("call", "answer")}
    result["test_baseline"] = {
        side: {"n": len(score_rows := base[side]["score"]), "calls_first_token": int(score_rows[:, 3].sum()),
               "mean_margin": mean(score_rows[:, 0]), "mean_tag_probability": mean(score_rows[:, 1].exp())}
        for side in ("call", "answer")}
    print("test baselines", result["test_baseline"], flush=True)
    result["heldout_axes"] = {}
    for index in candidates:
        axis = unit(directions[index])
        strength = directions[index].norm()
        result["heldout_axes"][str(index)] = evaluate_axis(
            probe, data["test"], text["test"], base, index, axis, strength, fit, seed=516,
        )
        print("held-out finished", index, flush=True)
    subset = [row for i, row in enumerate(data["test"]) if i % 6 == 0]
    axis = unit(directions[internal])
    delta = directions[internal]
    no_tool_text = probe.render(data["test"], "answer", have_tools=False)
    no_tool_base = probe.forward(no_tool_text)["score"]
    no_tool_add = probe.forward(no_tool_text, index=internal, delta=delta)["score"]
    result["no_tool_schema_control"] = contrast(no_tool_base, no_tool_add)
    completions = {
        "baseline_answer": probe.completions(subset, "answer"),
        "steered_answer": probe.completions(subset, "answer", internal, delta),
        "baseline_call": probe.completions(subset, "call"),
        "suppressed_call": probe.completions(subset, "call", internal, -delta),
    }
    result["generation_sample_block_zero_based"] = internal
    result["generation_sample"] = {
        condition: {key: sum(r[key] for r in rows) for key in ("first_token", "closed", "valid")} | {"n": len(rows)}
        for condition, rows in completions.items()}
    (out_dir / "generations_synthetic.json").write_text(json.dumps(completions, indent=2) + "\n")
    traced = {side: probe.forward(text["test"][side], trace=axis)["writes"] for side in ("call", "answer")}
    trace = (traced["call"] - traced["answer"]).mean(0)
    baseline_difference = (base["call"]["hidden"] - base["answer"]["hidden"]).mean(0) @ axis
    result["residual_along_internal_axis"] = [
        {"block_zero_based": i, "residual_contrast": round(baseline_difference[i].item(), 6),
         "attention_write_contrast": round(trace[i, 0].item(), 6),
         "mlp_write_contrast": round(trace[i, 1].item(), 6)}
        for i in range(len(probe.layers))
    ]
    calibrated_writes = {
        side: probe.forward(text["selection"][side], trace=axis)["writes"] for side in ("call", "answer")
    }
    train_trace = (calibrated_writes["call"] - calibrated_writes["answer"]).mean(0)
    weight_result = weight_analysis(probe, axis, internal, train_trace, data, text, base)
    result["weights"] = weight_result
    result["seconds"] = round(time.monotonic() - start, 2)
    result["gpu_peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("done", result["seconds"], flush=True)


def weight_analysis(probe, axis, internal, train_trace, data, text, base):
    overall = {}
    for column, module, k in ((0, "attention", 4), (1, "mlp", 64)):
        # Select the largest positive writer using the selection split only.
        index = int(train_trace[:internal+1, column].argmax().item())
        block = probe.layers[index]
        sub = block.self_attn.o_proj if module == "attention" else block.mlp.down_proj
        weight = sub.weight.detach().float()
        directional_weights = ((weight.T @ axis.to("cuda")) * probe.residual_scale).cpu()
        del weight
        parts = {
            (split, side): probe.forward(text[split][side], index=index, mode="read_parts", module=module)["parts"]
            for split in ("selection", "test") for side in ("call", "answer")
        }
        group_size = probe.model.config.hidden_size // probe.model.config.num_attention_heads
        if module == "mlp":
            group_size = 1

        def groups(values):
            return values.reshape(*values.shape[:-1], -1, group_size).sum(-1)

        selection_write = groups((parts["selection", "call"] - parts["selection", "answer"]).mean(0)
                                 * directional_weights)
        test_write = groups((parts["test", "call"] - parts["test", "answer"]).mean(0)
                            * directional_weights)
        ids = torch.topk(selection_write.abs(), k=k).indices
        positions = (ids[:, None] * group_size + torch.arange(group_size)).flatten()
        tcall, tanswer = parts["test", "call"], parts["test", "answer"]
        pair_ablation = probe.forward(
            text["test"]["call"], index, "parts", module=module, units=positions,
            replacement=tanswer[:, positions],
        )["score"]
        pair_patch = probe.forward(
            text["test"]["answer"], index, "parts", module=module, units=positions,
            replacement=tcall[:, positions],
        )["score"]
        rng = torch.Generator().manual_seed(765 + index)
        controls = []
        for _ in range(5):
            random = torch.randperm(selection_write.numel(), generator=rng)[:k]
            rand_pos = (random[:, None] * group_size + torch.arange(group_size)).flatten()
            result = probe.forward(text["test"]["call"], index, "parts", module=module, units=rand_pos,
                                   replacement=tanswer[:, rand_pos])["score"]
            controls.append(mean(base["call"]["score"][:, 0] - result[:, 0]))
        overall[module] = {
            "writer_block_zero_based": index, "n_selected_heads_or_neurons": k, "indices_zero_based": ids.tolist(),
            "holdout_total_write_contrast": round(test_write.sum().item(), 6),
            "holdout_selected_write_contrast": round(test_write[ids].sum().item(), 6),
            "selected_share_of_absolute_writer_signal": round(
                (test_write[ids].abs().sum() / test_write.abs().sum().clamp_min(1e-8)).item(), 6),
            "paired_input_replacement_callers": contrast(base["call"]["score"], pair_ablation, -1),
            "paired_input_replacement_answers": contrast(base["answer"]["score"], pair_patch),
            "random_group_suppression_margin": controls,
        }
        print("weight localization finished", module, index, flush=True)
    return overall


if __name__ == "__main__":
    main()

