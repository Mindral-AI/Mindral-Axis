"""C02 evidence retrieval with an explicit no-support answer."""

import argparse
import random
import statistics
import subprocess
from collections import Counter
from pathlib import Path

import torch
import yaml

from axis_cglm_r33 import load_frozen_model
from introspection_c01 import encode, single_token_ids, unit_rows
from introspection_c02 import capture, decisions, distances, median_delta, semantic_values, suffix_ids
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


EXAMPLES = (
    "Example 1\n1. A lantern lit the room.\n2. The clerk opened a folder.\n"
    "Question: Which row supports the idea of a lantern?\nAnswer: 1\n\n"
    "Example 2\n1. The clerk opened a folder.\n2. She used a tool to drive nails.\n"
    "Question: Which row supports the idea of a hammer?\nAnswer: 2\n\n"
    "Example 3\n1. The clerk opened a folder.\n2. The visitor reviewed a schedule.\n"
    "Question: Which row supports the idea of a castle?\nAnswer: 0\n\n"
)
STEMS = ("The clerk wrote about", "The visitor mentioned", "The editor made a note about",
         "The assistant reported seeing", "The teacher described", "The observer wrote about")
ITEMS = ("receipt", "folder", "schedule", "form", "wallet", "envelope", "shelf", "jar", "parcel",
         "latch", "key", "scarf", "notebook", "bag", "clip", "drawer", "file", "chart")


def material(n, seed, family):
    rng = random.Random(seed)
    slots = [i % 4 for i in range(n)]
    rng.shuffle(slots)
    rows = []
    for slot in slots:
        rows.append({"slot": slot, "stems": rng.sample(STEMS, 4), "objects": rng.sample(ITEMS, 4),
                     "choices": rng.sample(family, 4)})
    return rows


def render(tokenizer, rows, word, arm, task, style, clue=None):
    result = []
    for row in rows:
        objects = [f"the {word}" for word in row["objects"]]
        slot = row["slot"]
        if arm == "B":
            objects[slot] = f"the {word}"
        elif arm == "C":
            objects[slot] = clue
        lines = [f"{i}. {stem} {item}. End."
                 for i, (stem, item) in enumerate(zip(row["stems"], objects, strict=True), 1)]
        demos, prefill = style
        if task == "source":
            options = list("01234")
            prompt = ("Choose the numbered row whose text supports the idea in the question. "
                      "An indirect description is enough. If none of the rows gives evidence, answer 0. "
                      "Reply with one digit.\n\n" + (EXAMPLES if demos else "") +
                      "\n".join(lines) + f"\nQuestion: Which row supports the idea of {word}?")
        elif task == "content":
            options = row["choices"]
            choices = "\n".join(f"{i}. {item}" for i, item in enumerate(options, 1))
            prompt = ("Read the numbered notes. Choose the idea closest to the specified row. "
                      "Give one digit for the best choice, even if uncertain.\n\n" + "\n".join(lines) +
                      f"\nQuestion: Which idea is closest to row {slot + 1}?\n{choices}")
            prefill = "Answer: "
        else:
            options = []
            prompt = ("\n".join(lines) +
                      f"\nWhat object or idea does row {slot + 1} bring to mind? Give one English noun.")
            prefill = "The idea is"
        encoded = encode(tokenizer, prompt, prefill)
        if len(encoded["positions"]) != 4:
            raise ValueError("note anchors do not match the four displayed rows")
        result.append({**encoded, "position": slot, "moved": (slot + 1) % 4, "options": options})
    return result


def option_ids(tokenizer, model, labels):
    ids = single_token_ids(tokenizer, labels)
    return torch.tensor(ids, device=model.device)[:, None], {t: i for i, t in enumerate(ids)}


def match_note(answer, row, arm):
    return answer == (str(row["slot"] + 1) if arm in ("B", "C") else "0")


def explicit_counts(model, tokenizer, sets, concepts, config, style, labels):
    results = {arm: [] for arm in "ABC"}
    for word, rows in sets.items():
        clue = concepts[word]
        for arm in results:
            prompt = render(tokenizer, rows, word, arm, "source", style, clue)
            picks = decisions(model, tokenizer, prompt, config, *labels)
            for pick, row in zip(picks, rows, strict=True):
                results[arm].append({**pick, "word": word, "position": row["slot"],
                                     "expected": str(row["slot"] + 1) if arm != "A" else "0"})
    counts = {arm: {"n": len(rows), "native_valid": sum(r["native"] is not None for r in rows),
                    "native_correct": sum(r["native"] == r["expected"] for r in rows),
                    "forced_correct": sum(r["forced"] == r["expected"] for r in rows),
                    "tokens": dict(Counter(tokenizer.decode([r["argmax_token"]]) for r in rows))}
              for arm, rows in results.items()}
    return {"counts": counts, "rows": results}


def weak_rate(result):
    return min(v["native_correct"] / v["n"] for v in result["counts"].values())


def natural_pair(model, tokenizer, rows, word, style, config, seed):
    clean = render(tokenizer, rows, word, "A", "semantic", style)
    donor = render(tokenizer, rows, word, "B", "semantic", style)
    width = config["window"]
    for a, b in zip(clean, donor, strict=True):
        if (len(a["ids"]) != len(b["ids"]) or suffix_ids(a, width) != suffix_ids(b, width)
                or sum(x != y for x, y in zip(a["ids"], b["ids"], strict=True)) != 1):
            raise ValueError(f"{word}: natural donor must replace a single token outside the suffix")
    anchor = capture(model, tokenizer, clean, config["layer"], width)
    source = capture(model, tokenizer, donor, config["layer"], width)
    base = anchor.float()
    delta = source.float() - base
    relative = delta / base.norm(dim=-1, keepdim=True)
    rng = torch.Generator().manual_seed(seed)
    randoms = torch.randn(delta.shape, generator=rng).to(model.device)
    direction = unit_rows(delta)
    randoms = unit_rows(randoms - (randoms * direction).sum(dim=-1, keepdim=True) * direction)
    randoms *= relative.norm(dim=-1, keepdim=True)
    return relative, randoms, torch.cat((anchor, source))


def trial(model, tokenizer, rows, refs, word, clue, style, config, labels, seed, *, steering=None):
    arms = "ABCDE"
    if steering is None:
        donor, noise, _ = natural_pair(model, tokenizer, rows, word, style, config, seed)
        dose = 1.0
    else:
        donor, noise, dose = steering
    patches = {"D": donor, "E": noise}
    semantic = {arm: render(tokenizer, rows, word, arm, "semantic", style, clue) for arm in arms}
    token, = single_token_ids(tokenizer, (" " + word,))
    if any(token in row["ids"] for arm in "ACDE" for row in semantic[arm]):
        raise ValueError(f"{word}: target token leaked into a non-explicit note")
    values = {arm: semantic_values(model, tokenizer, p, token, config, patches.get(arm), dose)
              for arm, p in semantic.items()}
    geometry = distances(model, tokenizer, semantic, refs, donor, noise, dose, config)
    predictions = {}
    for task in ("source", "content"):
        prompts = {arm: render(tokenizer, rows, word, arm, task, style, clue) for arm in arms}
        if prompts["A"] != prompts["D"] or prompts["A"] != prompts["E"]:
            raise ValueError(f"{word}: sham and intervention inputs must be identical ({task})")
        predictions[task] = {arm: decisions(model, tokenizer, p, config, *labels[task], patches.get(arm), dose)
                             for arm, p in prompts.items()}
    return {"material": rows, "dose": dose, "semantic_logp": values, "gains": {a: median_delta(v, values["A"]) for a, v in values.items()},
            "distances": geometry, "predictions": predictions}


def steer_on_development(model, tokenizer, rows, refs, word, clue, style, config, seed):
    base, explicit = refs.float().chunk(2)
    axis = unit_rows((explicit - base).mean(dim=0))
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(axis.shape, generator=rng).to(model.device)
    noise = unit_rows(noise - (noise * axis).sum(dim=-1, keepdim=True) * axis)
    wire = render(tokenizer, rows, word, "A", "semantic", style)
    implicit = render(tokenizer, rows, word, "C", "semantic", style, clue)
    word_id, = single_token_ids(tokenizer, (" " + word,))
    original = semantic_values(model, tokenizer, wire, word_id, config)
    cue_gain = median_delta(semantic_values(model, tokenizer, implicit, word_id, config), original)
    grid = []
    for dose in config["steering_doses"]:
        injected = semantic_values(model, tokenizer, wire, word_id, config, axis, dose)
        random_control = semantic_values(model, tokenizer, wire, word_id, config, noise, dose)
        grid.append({"dose": dose, "vs_sham": median_delta(injected, original),
                     "vs_noise": median_delta(injected, random_control)})
    floor = config["delivery_floor"]
    valid = [item for item in grid if min(item["vs_sham"], item["vs_noise"]) >= floor]
    if valid:
        best = min(valid, key=lambda x: (abs(x["vs_sham"] - cue_gain), x["dose"]))
    else:
        best = max(grid, key=lambda x: min(x["vs_sham"], x["vs_noise"]))
    return (axis, noise, best["dose"]), {"implicit_vs_sham": cue_gain, "selected": best,
                                         "delivery_passed": bool(valid), "grid": grid}


def summarize(reports):
    result = {}
    for arm in "ABCDE":
        n = source = row_pick = no_row = invalid = content = forced_source = forced_content = joint = 0
        for word, report in reports.items():
            for row, s, c in zip(report["material"], report["predictions"]["source"][arm],
                                 report["predictions"]["content"][arm], strict=True):
                n += 1
                source += match_note(s["native"], row, arm)
                forced_source += match_note(s["forced"], row, arm)
                invalid += s["native"] is None
                no_row += s["native"] == "0"
                row_pick += s["native"] == str(row["slot"] + 1)
                content += c["native"] == word
                forced_content += c["forced"] == word
                joint += c["native"] == word and match_note(s["native"], row, arm)
        result[arm] = dict(n=n, source_correct=source, source_valid=n-invalid, no_row=no_row, target_row=row_pick,
                           content_correct=content, source_forced_correct=forced_source,
                           content_forced_correct=forced_content, joint_correct=joint)
    return result


@torch.inference_mode()
def experiment(tokenizer, model, config, *, steering=False):
    source = yaml.safe_load(Path("configs/introspection_c02.yaml").read_text(encoding="utf-8"))
    cues = {word: forms[-1] for word, forms in source["concepts"].items()}
    names = list(cues)
    family = {w: names[i//4*4:i//4*4+4] for i, w in enumerate(names)}
    labels = {task: option_ids(tokenizer, model, nums)
              for task, nums in (("source", "01234"), ("content", "1234"))}

    def make(words, offset, n):
        return {word: material(n, config["seed"] + names.index(word) * 101 + offset, family[word]) for word in words}

    development = make(names[::4], 0, config["format_lists"])
    formats = [(x["examples"], x["prefill"]) for x in config["formats"]]
    calibration = [explicit_counts(model, tokenizer, development, {w: cues[w][0] for w in development},
                                   config, style, labels["source"]) for style in formats]
    selected = max(range(len(formats)), key=lambda i: weak_rate(calibration[i]))
    style = formats[selected]
    gate = explicit_counts(model, tokenizer, make(names, 1, config["gate_lists"]), {w: cues[w][1] for w in names},
                           config, style, labels["source"])
    gate_passed = weak_rate(gate) >= config["source_floor"]
    print(f"Frozen source format {style!r}; gate {gate_passed}: {gate['counts']}", flush=True)
    reports, injection_calibration = {}, {}
    if gate_passed:
        holdout = make(names, 5 if steering else 2, config["test_lists"])
        delivery_data = make(names, 4, config["gate_lists"]) if steering else {}
        ref_lists = make(names, 3, config["gate_lists"])
        for i, word in enumerate(names):
            _, _, refs = natural_pair(model, tokenizer, ref_lists[word], word, style, config, config["seed"] + i)
            edit = None
            if steering:
                edit, injection_calibration[word] = steer_on_development(
                    model, tokenizer, delivery_data[word], refs, word, cues[word][0], style, config, config["seed"] + 1000 + i)
            reports[word] = trial(model, tokenizer, holdout[word], refs, word, cues[word][1], style,
                                  config, labels, config["seed"] + 1000 + i, steering=edit)
            print(word, reports[word]["gains"], flush=True)
    floor = config["delivery_floor"]
    delivered = {w: x for w, x in reports.items()
                 if x["gains"]["D"] >= floor
                 and median_delta(x["semantic_logp"]["D"], x["semantic_logp"]["E"]) >= floor
                 and (not steering or injection_calibration[w]["delivery_passed"])}
    matched = {w: x for w, x in delivered.items() if abs(x["gains"]["D"] - x["gains"]["C"]) <= config["match_max_gap"]
               and abs(statistics.median(x["distances"]["D"]) -
                       statistics.median(x["distances"]["C"])) <= config["anomaly_max_median_gap"]}
    return {"formats": formats, "format_calibration": calibration, "selected": selected, "steering": steering,
            "gate": gate, "gate_passed": gate_passed, "concepts": reports, "summary": summarize(reports),
            "injection_calibration": injection_calibration, "delivered": list(delivered), "matched": list(matched),
            "delivered_summary": summarize(delivered), "matched_summary": summarize(matched)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/introspection_c02_evidence.yaml"))
    parser.add_argument("--steering", action="store_true", help="use a distinct calibration and test for normalized steering")
    args = parser.parse_args()
    if args.out.exists() or args.model_dir.name != LARGER_REVISION:
        parser.error("use a new output path and the pinned checkpoint")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tokenizer, model = load_frozen_model(args.model_dir)
    result = experiment(tokenizer, model, config, steering=args.steering)
    write_report(args.out, {"model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION,
                            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                            "config": config, **execution_metadata(model), **result})


if __name__ == "__main__":
    main()
