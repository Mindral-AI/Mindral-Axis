"""Transfer fixed record-routing heads to unrestricted greedy text generation."""

import argparse
import json
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
from transformers import DynamicCache

from axis_cglm_r33 import load_frozen_model
from introspection_c01 import encode
from jspace_role_bridge import FIELDS, LAST, batch_regions, ci_by_pair, items, modules
from jspace_role_heads import Heads, head_patch, kv, refs
from jspace_role_transfer import batches, make_pairs
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


MODE = "ordinal_near"
SEED = 12763
DEV_PAIRS = 12
TEST_PAIRS = 48
HEADS = {14: (1, 0, 10), 15: (14, 9, 15), 17: (8, 9, 12)}
PROJECTION = (LAST, "resid")
MAX_NEW_TOKENS = 12
DIGITS = dict(zip(("seven", "eight", "nine", "ten", "eleven", "twelve"), map(str, range(7, 13)), strict=True))
TRIM = " \t\r\n.\"'`*_!?"


def pairs(count, seed, split="test"):
    return make_pairs(count, seed, split, MODE)


def pair_key(pair):
    return tuple(sorted(tuple(r) for r in pair["records"])), pair["seal"]


def fresh_pairs(count, seed, used):
    chosen = []
    for pair in pairs(count * 2, seed):
        key = pair_key(pair)
        if key in used:
            continue
        used.add(key)
        chosen.append({**pair, "id": len(chosen)})
        if len(chosen) == count:
            return chosen
    raise ValueError("could not construct enough distinct record pairs")


def free_rows(tokenizer, cases):
    rows = []
    for case in cases:
        recs = "\n".join(f"{label} record: animal {a}, colour {c}, number {n}."
                         for label, (a, c, n) in zip(("Top", "Bottom"), case["records"], strict=True))
        data = f"{recs}\nThe shared seal is {case['seal']}."
        for field in (*FIELDS, "seal"):
            question = "What is the shared seal?" if field == "seal" else f"What is the {field} of the active record?"
            prompt = (f"{data}\nSelection: {{rule}}\nThe records are ready. End.\n"
                      f"{question} Reply with just the value.")
            if field == "seal":
                values = [case["seal"]] * 2
            else:
                column = {"colour": 1, "number": 2}[field]
                values = [r[column] for r in case["records"]]
            for role, rule in enumerate(case["rule"]):
                text = prompt.format(rule=rule)
                item = encode(tokenizer, text, "")
                rows.append({**item, "pair": case["id"], "role": role, "task": field, "prompt": text,
                             "expected": values[role], "donor": values[1-role]})
    return rows


def value(text):
    word = text.casefold().strip(TRIM)
    return DIGITS.get(word, word)


def eos_ids(model, tokenizer):
    ids = model.generation_config.eos_token_id or tokenizer.eos_token_id
    return [ids] if isinstance(ids, int) else list(ids)


def greedy_suffix(model, tokenizer, args, cache, scores):
    """Keep the patched prefix in the cache and decode freely with no further hooks."""
    stop = torch.tensor(eos_ids(model, tokenizer), device=model.device)
    mask = args["attention_mask"]
    finished = torch.zeros(mask.size(0), dtype=torch.bool, device=mask.device)
    tokens = []
    for step in range(MAX_NEW_TOKENS):
        chosen = torch.where(finished, stop[0], scores.argmax(dim=-1))
        tokens.append(chosen)
        finished |= torch.isin(chosen, stop)
        if finished.all().item() or step == MAX_NEW_TOKENS - 1:
            break
        position = mask.sum(-1, keepdim=True)
        mask = torch.cat((mask, torch.ones_like(position)), dim=1)
        scores = model(input_ids=chosen[:, None], attention_mask=mask, position_ids=position,
                       past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    return torch.stack(tokens, dim=-1).tolist()


def responses(model, tokenizer, args, cache, scores):
    stop = set(eos_ids(model, tokenizer))
    out = []
    for tokens in greedy_suffix(model, tokenizer, args, cache, scores):
        end = next((i for i, t in enumerate(tokens) if t in stop), len(tokens))
        text = tokenizer.decode(tokens[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        out.append({"text": text, "value": value(text), "ids": tokens[:end + 1], "completed": end < len(tokens)})
    return out


def run_batch(model, tokenizer, probe, net, batch, args, indices, seed, *, calibration, wide):
    regions = batch_regions(batch, args, indices)
    regions["post_marker"] = regions["query"] | regions["last"]
    branches = {}
    layers = tuple(HEADS)
    all_heads = tuple(range(probe.heads))
    selected = {14: regions["query"], 15: regions["post_marker"], 17: regions["last"]}

    def generate(name, *, edits=(), patches=(), get=()):
        cache = DynamicCache(config=model.config)
        logits, states, heads = probe.run({**args, "use_cache": True, "past_key_values": cache}, net, regions,
                                         capture=(PROJECTION,), edits=edits, patches=patches, get=get, seed=seed)
        if cache.get_seq_length() != args["input_ids"].size(-1):
            raise RuntimeError("intervened prefix was not preserved in the generation cache")
        branches[name] = responses(model, tokenizer, args, cache, logits), states[PROJECTION][regions["last"]].float()
        return heads

    if wide:
        broader_test(probe, args, net, regions, batch, generate)
        return endpoint_values(branches)

    _, native, cue, source_cut = refs(probe, args, net, regions, batch, reader=15)
    generate("native")
    if calibration:
        reference = model.generate(input_ids=args["input_ids"], attention_mask=args["attention_mask"],
                                   do_sample=False, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id)
        output = reference[:, args["input_ids"].size(-1):].tolist()
        expected = [r["ids"] for r in branches["native"][0]]
        if any(row[:len(generated)] != generated for row, generated in zip(output, expected, strict=True)):
            raise RuntimeError("native greedy decoding differs from model.generate")
    on = generate("cue_14", edits=cue, get=layers)
    off_edits = [*cue, *source_cut]
    off = generate("cue_kv_off", edits=off_edits, get=layers)
    for layer, where in selected.items():
        generate(f"heads_{layer}_blocked", edits=cue,
                 patches=[head_patch(layer, where, HEADS[layer], off[layer])])
        for mode, name in (("replace", "restored"), ("noise", "noise")):
            generate(f"heads_{layer}_{name}", edits=off_edits,
                     patches=[head_patch(layer, where, HEADS[layer], on[layer], mode)])
    for zone in ("last", "post_marker"):
        generate(f"writer_{zone}_restored", edits=off_edits,
                 patches=[head_patch(14, regions[zone], HEADS[14], on[14])])
    generate("all_writer_restored", edits=off_edits, patches=[head_patch(14, regions["all"], all_heads, on[14])])
    generate("sham", edits=cue, patches=[head_patch(14, regions["all"], all_heads, on[14])])
    reader_edits = [*cue, *kv(native, 15, "query")]
    reader_off = generate("query_kv_15_off", edits=reader_edits, get=(15,))
    generate("reader_15_query_cut_heads_blocked", edits=cue,
             patches=[head_patch(15, selected[15], HEADS[15], reader_off[15])])
    for mode, name in (("replace", "restored"), ("noise", "noise")):
        generate(f"reader_15_query_cut_heads_{name}", edits=reader_edits,
                 patches=[head_patch(15, selected[15], HEADS[15], on[15], mode)])
    rescue = head_patch(15, selected[15], HEADS[15], on[15])
    mid = generate("series_15_restored", edits=off_edits, patches=[rescue], get=(17,))
    generate("series_17_blocked", edits=off_edits,
             patches=[rescue, head_patch(17, selected[17], HEADS[17], off[17])])
    generate("series_17_restored", edits=off_edits,
             patches=[rescue, head_patch(17, selected[17], HEADS[17], mid[17])])
    for a, b in (("sham", "cue_14"), ("series_17_restored", "series_15_restored")):
        if branches[a][0] != branches[b][0] or not torch.equal(branches[a][1], branches[b][1]):
            raise RuntimeError(f"exact-output restoration control failed: {a} versus {b}")
    # The full restoration recovers the first decision while L14's cached keys and values stay blocked.
    restored, shifted = branches["all_writer_restored"], branches["cue_14"]
    if not torch.equal(restored[1], shifted[1]) or any(
            a["ids"][0] != b["ids"][0] for a, b in zip(restored[0], shifted[0], strict=True)):
        raise RuntimeError("full writer restoration did not recover the first decision")
    return endpoint_values(branches)


def broader_test(probe, args, net, regions, batch, generate):
    """Block the fixed groups jointly and test whether the original cue can be read later."""
    _, native, cue, source_cut = refs(probe, args, net, regions, batch)
    later_layers = range(15, LAST)
    taps = [(15, "resid"), *((layer, part) for layer in later_layers for part in ("k", "v"))]
    _, native_later, _ = probe.run(args, net, regions, capture=taps)
    native.update(native_later)
    base = generate("native", get=HEADS)
    on = generate("cue_14", edits=cue, get=HEADS)
    off_edits = [*cue, *source_cut]
    generate("cue_kv_off", edits=off_edits)
    generate("cue_resid_reset_15", edits=[*off_edits, ((15, "resid"), "cue", native[15, "resid"], "replace")])
    generate("cue_kv_off_through_20", edits=[*off_edits, *(e for layer in later_layers for e in kv(native, layer, "cue"))])

    active = regions["cue"] | regions["between"] | regions["post_marker"]
    def fixed(layers, source, mode="replace"):
        return [head_patch(layer, active, HEADS[layer], source[layer], mode) for layer in layers]

    for layer in HEADS:
        generate(f"wide_{layer}_blocked", edits=cue, patches=fixed((layer,), base))
        generate(f"wide_{layer}_restored", patches=fixed((layer,), on))
    generate("wide_joint_blocked", edits=cue, patches=fixed(HEADS, base))
    generate("wide_joint_restored", patches=fixed(HEADS, on))
    generate("wide_joint_noise", patches=fixed(HEADS, on, mode="noise"))


def endpoint_values(branches):
    base = branches["native"][1]
    direction = branches["cue_14"][1] - base
    norm = direction.square().sum(-1).clamp_min(1e-8)
    for name, (answers, state) in branches.items():
        for answer, projection in zip(answers, ((state - base) * direction).sum(-1).div(norm).tolist(), strict=True):
            answer["projection_21"] = projection
    return {name: answers for name, (answers, _) in branches.items()}


def correct(answer, word):
    return answer["completed"] and answer["value"] == value(word)


def summarize(rows, arms, seed, *, wide):
    eligible = [i for i, row in enumerate(rows) if row["task"] in FIELDS
                and correct(arms["native"][i], row["expected"])]
    donor = {name: [int(correct(run[i], rows[i]["donor"])) for i in eligible] for name, run in arms.items()}
    fields = (*FIELDS, "seal")
    stats = {}
    for name, run in arms.items():
        stats[name] = {
            "correct_all": {key: sum(correct(answer, row["expected"])
                                     for answer, row in zip(run, rows, strict=True) if row["task"] == key)
                            for key in fields},
            "donor": sum(donor[name]),
            "retained": sum(correct(run[i], rows[i]["expected"]) for i in eligible),
            "donor_by_field": {key: sum(v for i, v in zip(eligible, donor[name], strict=True) if rows[i]["task"] == key)
                               for key in FIELDS},
            "completed": sum(a["completed"] for a in run),
            "projection_21": statistics.mean(run[i]["projection_21"] for i in eligible) if eligible else None,
        }
    comparisons = [("cue_14", "cue_kv_off")]
    if wide:
        comparisons += [("cue_kv_off", "cue_resid_reset_15"), ("cue_kv_off", "cue_kv_off_through_20"),
                        ("cue_14", "wide_joint_blocked"), ("wide_joint_restored", "wide_joint_noise")]
        for layer in HEADS:
            comparisons.extend((("cue_14", f"wide_{layer}_blocked"), (f"wide_{layer}_restored", "native")))
    else:
        comparisons += [("cue_14", "query_kv_15_off"), ("series_17_restored", "series_17_blocked")]
        for layer in HEADS:
            comparisons.extend((("cue_14", f"heads_{layer}_blocked"),
                                (f"heads_{layer}_restored", "cue_kv_off"),
                                (f"heads_{layer}_restored", f"heads_{layer}_noise")))
        comparisons += [("cue_14", "reader_15_query_cut_heads_blocked"),
                        ("reader_15_query_cut_heads_restored", "query_kv_15_off"),
                        ("reader_15_query_cut_heads_restored", "reader_15_query_cut_heads_noise")]
    effects = {}
    for a, b in comparisons:
        diff = [x - y for x, y in zip(donor[a], donor[b], strict=True)]
        if eligible:
            effects[f"{a} minus {b}"] = {"rate_delta": statistics.mean(diff),
                                         "ci95_by_pair": ci_by_pair(rows, eligible, diff, seed)}
    return {"eligible": len(eligible), "eligible_by_field": {k: sum(rows[i]["task"] == k for i in eligible)
                                                              for k in FIELDS},
            "branches": stats, "contrasts": effects}


@torch.inference_mode()
def evaluate(model, tokenizer, cases, seed, *, step, calibration=False, wide=False):
    rows = free_rows(tokenizer, cases)
    print(f"{len(cases)} pairs, {len(rows)} prompts. First prompt:\n{rows[0]['prompt']}", flush=True)
    probe, net = Heads(model), modules(model)
    results = defaultdict(list)
    for i, (batch, args, indices) in enumerate(batches(model, tokenizer, rows, step)):
        arms = run_batch(model, tokenizer, probe, net, batch, args, indices, seed + i,
                         calibration=calibration and i == 0, wide=wide)
        for name, out in arms.items():
            results[name].extend(out)
        if i % 8 == 0:
            print(f"Processed {min((i + 1) * step, len(rows))}/{len(rows)} prompts", flush=True)
    return {"summary": summarize(rows, results, seed, wide=wide), "items": rows, "generations": dict(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=Path("results/jspace-role-head-bridge.json"))
    parser.add_argument("--writer-prior", type=Path, default=Path("results/jspace-role-heads.json"))
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--split", choices=("development", "confirmation", "diagnostic"), required=True)
    args = parser.parse_args()
    if args.model_dir.name != LARGER_REVISION or args.out.exists() or args.batch_size < 2 or args.batch_size % 2:
        parser.error("provide the pinned checkpoint, a new output file and an even batch size")
    prior = json.loads(args.prior.read_text(encoding="utf-8"))
    writer_prior = json.loads(args.writer_prior.read_text(encoding="utf-8"))
    plan = prior["plan"]
    old_heads = {14: tuple(plan["writer_heads"]), plan["reader"]: tuple(plan["receiving_heads"]),
                 plan["late_layer"]: tuple(plan["late_heads"])}
    if prior["revision"] != LARGER_REVISION or old_heads != HEADS:
        raise ValueError("historical head plan differs from the frozen transfer plan")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    torch.set_num_threads(2)
    tokenizer, model = load_frozen_model(args.model_dir)
    cfg = prior["config"]
    matched = pairs(cfg["test_pairs"], cfg["seed"] + 1)
    numbered = items(tokenizer, cfg, "test")
    if [r["ids"] for r in numbered] != [r["ids"] for r in prior["test"]]:
        raise ValueError("historical numbered prompts do not match the cohort to be replayed")
    prev = writer_prior["config"]
    used = {pair_key(p) for p in matched + pairs(prev["test_pairs"], prev["seed"] + 1)
            + pairs(prev["validation_pairs"], prev["seed"], split="validation")}
    development = fresh_pairs(DEV_PAIRS, SEED, used)
    if args.split == "development":
        scopes = {"development": evaluate(model, tokenizer, development, SEED, step=args.batch_size, calibration=True)}
    else:
        test = fresh_pairs(TEST_PAIRS, SEED + 1, used)
        if args.split == "diagnostic":
            scopes = {"diagnostic": evaluate(model, tokenizer, test, SEED + 1, step=args.batch_size, wide=True)}
        else:
            scopes = {"fresh": evaluate(model, tokenizer, test, SEED + 1, step=args.batch_size),
                      "matched": evaluate(model, tokenizer, matched, SEED + 2, step=args.batch_size)}
    write_report(args.out, {"model": prior["model"], "revision": LARGER_REVISION, **execution_metadata(model),
                           "head_groups": HEADS, "seed": SEED, "max_new_tokens": MAX_NEW_TOKENS,
                           "git_commit": revision, **scopes})


if __name__ == "__main__":
    main()
