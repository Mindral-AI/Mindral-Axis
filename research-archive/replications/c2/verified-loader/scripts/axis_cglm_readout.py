"""Check closing generation and separate title-slot writing from signature-time readout."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

import torch

from axis_cglm_r33 import (
    block_modules, classify, contrasts, effect, generate, load_frozen_model, pack, score_paths, summarize, token_ids,
)
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata

CHAT_REQUEST = ("Concludi la lettera qui sotto. Scrivi soltanto il testo che segue l'ultima frase, "
                "senza ripetere la lettera.\n\n")
EXPLICIT_REQUEST = ("Scrivi solo il saluto di congedo e sulla riga seguente il cognome del mittente indicato "
                    "nel titolo. Non ripetere la lettera.\n\n")


def chat_cases(tokenizer, rows, *, instruction=CHAT_REQUEST):
    result = []
    for case in rows:
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction + case["text"]}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        start = chat.index(case["text"])
        header = case["text"].split("\n\n", 1)[0]
        bounds = [(start + len("Lettera da "), start + len("Lettera da ") + len(case["sender"])),
                  (start + len(header) - len(case["recipient"]), start + len(header))]
        encoded = tokenizer(chat, add_special_tokens=False, return_offsets_mapping=True)
        slots = [[i for i, (a, b) in enumerate(encoded.offset_mapping) if a < right and b > left]
                 for left, right in bounds]
        if not all(slots):
            raise ValueError("chat rendering lost a title slot")
        result.append({**case, "ids": encoded.input_ids, "title": slots,
                       "signoff": token_ids(tokenizer, "Cordiali saluti,")})
    for a, b in zip(result[::2], result[1::2], strict=True):
        if a["title"] != b["title"] or len(a["ids"]) != len(b["ids"]):
            raise ValueError("chat rendering made the swapped title unaligned")
        allowed = set(callback for span in a["title"] for callback in span)
        if any(x != y and i not in allowed for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True))):
            raise ValueError("chat rendering changed tokens outside the title slots")
    return result


def pick_readout(model, tokenizer, calibration, modules, config):
    keys = [(layer, kind, "body") for layer in range(len(model.model.layers)) for kind in ("attention", "mlp")]
    scores = {}
    for start in range(0, len(calibration), config["batch_size"]):
        batch = calibration[start:start + config["batch_size"]]
        packed = pack(model, tokenizer, batch, distance=0)
        p, cached = score_paths(model, packed, modules, selection=keys)
        native = contrasts(batch, p, 0)
        for key in keys:
            p, _ = score_paths(model, packed, modules, edit=(key, cached, "donor", config["seed"]))
            scores.setdefault(key, []).append(effect(native, contrasts(batch, p, 0)))
    means = {key: statistics.mean(values) for key, values in scores.items()}
    chosen = {kind: max((k for k in keys if k[1] == kind), key=means.__getitem__) for kind in ("attention", "mlp")}
    return chosen, [{"layer": k[0], "module": k[1], "toward_donor_log_odds": v} for k, v in means.items()]


def score_study(model, tokenizer, rows, modules, config, sites, *, distance):
    edits = {f"{tag}:{mode}": (key, mode) for tag, key in sites.items() for mode in ("donor", "noise", "zero", "sham")}
    records = {arm: [] for arm in ("native", *edits)}
    for start in range(0, len(rows), config["batch_size"]):
        batch = rows[start:start + config["batch_size"]]
        packed = pack(model, tokenizer, batch, distance=distance)
        p, cached = score_paths(model, packed, modules, selection=sites.values())
        records["native"].extend(contrasts(batch, p, distance))
        for tag, (key, mode) in edits.items():
            p, _ = score_paths(model, packed, modules, edit=(key, cached, mode, config["seed"] + start))
            records[tag].extend(contrasts(batch, p, distance))
    result = {tag: summarize(vals) for tag, vals in records.items()}
    for tag, vals in records.items():
        result[tag]["toward_donor_log_odds"] = effect(records["native"], vals)
    return {"rows": records, "summary": result}


def generation_study(model, tokenizer, rows, modules, config, sites, *, fixed_cue):
    records = {arm: [] for arm in ("native", *sites)}
    for start in range(0, len(rows), config["batch_size"]):
        batch = rows[start:start + config["batch_size"]]
        packed = pack(model, tokenizer, batch, rollout=True)
        keys = set(x[0] for x in sites.values())
        texts, cached = generate(model, tokenizer, packed, modules, config["generation_limit"], selection=keys)
        options = {"native": texts}
        for tag, (key, mode) in sites.items():
            text, _ = generate(model, tokenizer, packed, modules, config["generation_limit"],
                               edit=(key, cached, mode, config["seed"] + start))
            options[tag] = text
        for tag, outputs in options.items():
            for case, text in zip(batch, outputs, strict=True):
                observed = ("Cordiali saluti," + text) if fixed_cue else text
                records[tag].append({**classify(case, observed), "completion": text})
    return {"rows": records, "summary": {
        tag: {key: sum(row["signed"] == key for row in vals) for key in ("sender", "recipient")} |
             {"n": len(vals), "signoff": sum(row["signoff"] for row in vals)}
        for tag, vals in records.items()}}


@torch.inference_mode()
def run(tokenizer, model, prior):
    cfg = prior["config"]
    calibration, rows = (prior["data"][key] for key in ("calibration", "confirmation"))
    modules = block_modules(model)
    chosen = {k: tuple(v) for k, v in prior["chosen"].items()}

    role = {f"{kind}:{slot}": (layer, kind, slot)
            for layer, kind, site in chosen.values() if site == "title" and kind != "residual"
            for slot in ("sender_slot", "recipient_slot")}
    role_result = score_study(model, tokenizer, rows, modules, cfg, role, distance=None)
    print("Compared sender and recipient slots at the frozen title sites", flush=True)
    readout, sweep = pick_readout(model, tokenizer, calibration, modules, cfg)
    print(f"Signature-time sites selected on calibration: {readout}", flush=True)
    late = score_study(model, tokenizer, rows, modules, cfg, readout, distance=0)
    modes = {"attention": ("donor",), "mlp": ("donor", "noise", "zero", "sham"), "residual": ("donor",)}
    variants = {f"{kind}:{mode}": (chosen[kind], mode) for kind, group in modes.items() for mode in group}
    cued = [{**case, "ids": case["ids"] + case["signoff"]} for case in rows]
    after_cue = generation_study(model, tokenizer, cued, modules, cfg, variants, fixed_cue=True)
    print("Completed greedy signatures with only the closing phrase supplied", flush=True)
    chat = chat_cases(tokenizer, rows)
    free = generation_study(model, tokenizer, chat, modules, cfg, variants, fixed_cue=False)
    return {"title_slots": role_result, "signature_calibration": sweep, "signature_sites": readout,
            "signature_time": late, "cued_generation": after_cue,
            "chat_generation": free, "chat_request": CHAT_REQUEST}


@torch.inference_mode()
def explicit_signing(tokenizer, model, prior):
    source = prior["data"]["confirmation"]
    rows = chat_cases(tokenizer, source, instruction=EXPLICIT_REQUEST)
    chosen = {k: tuple(v) for k, v in prior["chosen"].items()}
    sites = {f"mlp:{mode}": (chosen["mlp"], mode) for mode in ("donor", "noise", "sham")}
    return {"chat_request": EXPLICIT_REQUEST,
            "explicit_generation": generation_study(model, tokenizer, rows, block_modules(model),
                                                     prior["config"], sites, fixed_cue=False)}



@torch.inference_mode()
def restoration(tokenizer, model, prior, late_report):
    cfg = prior["config"]
    early = tuple(prior["chosen"]["mlp"])
    late = tuple(late_report["signature_sites"]["attention"])
    if early[0] >= late[0]:
        raise ValueError("signature readout must be downstream of the title intervention")
    cases = prior["data"]["confirmation"]
    modules = block_modules(model)
    records = {k: [] for k in ("native", "title_donor", "restored", "matched_noise")}
    for start in range(0, len(cases), cfg["batch_size"]):
        batch = cases[start:start + cfg["batch_size"]]
        packed = pack(model, tokenizer, batch, distance=0)
        native, cached = score_paths(model, packed, modules, selection=(early, late))
        seed = cfg["seed"] + start
        edit = (early, cached, "donor", seed)
        patched, downstream = score_paths(model, packed, modules, selection=(late,), edit=edit)
        source = {late: (downstream[late][0], cached[late][0])}
        paths = {"native": native, "title_donor": patched}
        for key, mode in (("restored", "donor"), ("matched_noise", "noise")):
            paths[key], _ = score_paths(model, packed, modules, edit=edit,
                                        extra_edits=((late, source, mode, seed),))
        for key, probs in paths.items():
            records[key].extend(contrasts(batch, probs, 0))
    return {"restoration_sites": {"early": early, "late": late}, "restoration_rows": records,
            "restoration_summary": {k: summarize(v) | {"toward_donor_log_odds": effect(records["native"], v)}
                                    for k, v in records.items()}}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--explicit-signing", action="store_true")
    mode.add_argument("--restore-from", type=Path, help="use the calibrated late attention site from a readout report")
    args = parser.parse_args()
    prior = json.loads(args.prior.read_text(encoding="utf-8"))
    if args.out.exists() or args.model_dir.name != LARGER_REVISION or prior["revision"] != LARGER_REVISION:
        parser.error("use the recorded pinned checkpoint and a new output path")
    tokenizer, model = load_frozen_model(args.model_dir)
    if args.restore_from:
        late_report = json.loads(args.restore_from.read_text(encoding="utf-8"))
        if late_report["parent_commit"] != prior["git_commit"] or late_report["revision"] != prior["revision"]:
            parser.error("late readout must derive from the same frozen comparison")
        data = restoration(tokenizer, model, prior, late_report)
    else:
        experiment = explicit_signing if args.explicit_signing else run
        data = experiment(tokenizer, model, prior)
    write_report(args.out, {"model": prior["model"], "revision": LARGER_REVISION,
                            "parent_commit": prior["git_commit"], **execution_metadata(model),
                            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), **data})


if __name__ == "__main__":
    main()
