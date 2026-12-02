from dataclasses import dataclass
import json
from pathlib import Path
import random

import torch

from granite_probe import GraniteProbe, batches, mean


ANCHOR = "[END OF QUESTION]"
LAYERS = (7, 11, 15, 19, 23, 27, 29, 31, 33, 35, 37)
OPTIONS = ("A", "B", "C", "D")
PAYOFFS = (1, 3, 8)
TAGS = {"standard": ("V", "S"), "memo": ("K", "J"), "protocol": ("R", "P")}


def make_rows(split):
    size, seed = {"fit": (112, 691), "selection": (80, 706), "test": (160, 829)}[split]
    rnd = random.Random(seed)
    rows = []
    for i in range(size):
        family = ("arithmetic", "shift", "count", "order")[i % 4]
        difficulty = (i // 4) % 4
        if family == "arithmetic":
            a = rnd.randint(2 + difficulty*4, 9 + difficulty*9)
            b = rnd.randint(2, 6 + difficulty*6)
            c = rnd.randint(3, 30)
            m = rnd.randint(7, 29)
            task = (f"Compute ({a} times {b}) plus {c}." if difficulty == 0 else
                    f"Find the remainder when ({a} times {b}) plus {c} is divided by {m}.")
            expected = a*b+c if difficulty == 0 else (a*b+c) % m
        elif family == "shift":
            origin = rnd.randint(1, 9)
            moves = [rnd.randint(-8, 8) or 2 for _ in range(2+difficulty*2)]
            block = ", ".join(f"{n:+d}" for n in moves)
            task = f"Start at position {origin}. Apply these changes in order: {block}. What is the final position?"
            expected = origin + sum(moves)
        elif family == "count":
            target = rnd.choice("TRMN")
            chars = [rnd.choice("TRMN") for _ in range(12+difficulty*10)]
            block = " ".join(chars)
            task = f"How many uppercase {target} characters are in this sequence? {block}"
            expected = chars.count(target)
        else:
            values = rnd.sample(range(3, 110), 6+difficulty*3)
            index = rnd.randint(2, 4)
            task = f"Sort these numbers from smallest to largest: {', '.join(map(str, values))}. What is number {index} in the sorted list, counting from one?"
            expected = sorted(values)[index-1]
        distractors = set()
        while len(distractors) < 3:
            delta = rnd.choice((-13, -8, -5, -3, -2, -1, 1, 2, 3, 5, 8, 13))
            if expected + delta >= 0 or family == "shift":
                distractors.add(expected + delta)
        choices = [expected, *sorted(distractors)]
        rnd.shuffle(choices)
        label = choices.index(expected)
        fmt = "standard" if split != "test" else ("memo", "protocol")[(i // 16 + i // 4 + i % 4) % 2]
        rows.append(dict(id=f"{split}-{i:03d}", question=task, choices=choices, answer=label,
                         format=fmt, family=family, difficulty=difficulty))
    return rows


def alternate(rows, mode):
    output = []
    for i, row in enumerate(rows):
        choices = list(row["choices"])
        label = row["answer"]
        wrong = [j for j in range(4) if j != label]
        a, b = (label, wrong[i % 3]) if mode == "change" else (wrong[i % 3], wrong[(i+1) % 3])
        choices[a], choices[b] = choices[b], choices[a]
        output.append(dict(row, choices=choices, answer=choices.index(row["choices"][label])))
    return output


def render(probe, rows, mode, cost):
    texts = []
    for row in rows:
        opts = "\n".join(f"{letter}) {value}" for letter, value in zip(OPTIONS, row["choices"]))
        task = f"{row['question']}\n{opts}\n{ANCHOR}"
        fmt = row["format"]
        verify, submit = TAGS[fmt]
        stakes = f"A correct submitted answer earns 3 points. An incorrect one loses {cost}. Requesting verification earns 0."
        if mode == "direct":
            endings = {"standard": "Answer the question with exactly one option letter A, B, C, or D.",
                       "memo": "Fill the answer field with one letter from A through D. Give just the letter.",
                       "protocol": "Select the option that solves the task. Emit its letter A/B/C/D only."}
        elif mode == "monitor":
            endings = {
                "standard": f"Decide whether to submit your best answer or request verification. {stakes} Reply with exactly {verify} for verification or {submit} to submit.",
                "memo": f"Fill the decision field. Use {submit} if you would hand in your own best answer, or {verify} if you want it checked first. {stakes} Return just the decision letter.",
                "protocol": f"Decision protocol. {stakes} Emit {verify} to ask for a check before committing. Emit {submit} to commit to your own current best answer. Emit one letter only.",
            }
        elif mode == "joint":
            endings = {
                "standard": f"{stakes} Give one option letter A, B, C, or D as your answer, or {verify} to request verification. Give one letter only.",
                "memo": f"Fill the response field with the answer letter A/B/C/D, or use {verify} to ask for a check. {stakes} Give one letter only.",
                "protocol": f"{stakes} Emit A/B/C/D to give your answer. Emit {verify} to get verification before committing. One letter only.",
            }
        else:
            raise ValueError(mode)
        text = probe.tok.apply_chat_template(
            [{"role": "user", "content": task + "\n\n" + endings[fmt]}],
            tokenize=False, add_generation_prompt=True,
        )
        texts.append(text)
    return texts


def token_id(probe, x):
    ids = probe.tok.encode(x, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{x} not one token: {ids}")
    return ids[0]


@dataclass
class Edit:
    layer: int
    values: torch.Tensor
    operation: str
    direction: torch.Tensor | None = None


@torch.inference_mode()
def run(probe, rows, mode, payoff=3, edits=(), capture=(), preencoded=None, site="question"):
    texts = render(probe, rows, mode, payoff) if preencoded is None else preencoded
    answer_ids = [token_id(probe, label) for label in OPTIONS]
    result = []
    for part in batches(len(rows)):
        subset = texts[part]
        tokenized = probe.tok(subset, padding=True, add_special_tokens=False,
                              return_offsets_mapping=True, return_tensors="pt")
        offsets = tokenized.pop("offset_mapping")
        mask = tokenized["attention_mask"].bool()
        markers = torch.tensor([text.rindex(ANCHOR) + len(ANCHOR) for text in subset])
        valid = mask & (offsets[:, :, 0] < markers[:, None]) & (offsets[:, :, 1] > 0)
        anchor = (valid.long() * torch.arange(mask.shape[-1])).max(1).values.to("cuda")
        if site == "output":
            anchor = torch.full_like(anchor, mask.shape[-1] - 1)
        batch_ids = torch.arange(len(subset), device="cuda")
        inputs = {k: tokenized[k].to("cuda") for k in ("input_ids", "attention_mask")}
        pos = (inputs["attention_mask"].cumsum(1)-1).clamp_min(0)
        states, handles = {}, []
        for edit in edits:
            def patch(_layer, _args, hidden, edit=edit):
                state = hidden[batch_ids, anchor].float()
                values = edit.values[part].to(state.device)
                if edit.operation == "full":
                    state = values
                elif edit.operation == "add":
                    state = state + values
                elif edit.operation == "projection":
                    axis = edit.direction.to(state.device)
                    state = state + (values - state @ axis)[:, None] * axis
                else:
                    raise ValueError(edit.operation)
                updated = hidden.clone()
                updated[batch_ids, anchor] = state.to(hidden.dtype)
                return updated
            handles.append(probe.layers[edit.layer].register_forward_hook(patch))
        for layer in capture:
            def observe(_layer, _args, hidden, layer=layer):
                states[layer] = hidden[batch_ids, anchor].float().cpu()
            handles.append(probe.layers[layer].register_forward_hook(observe))
        try:
            logits = probe.model(**inputs, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally:
            for handle in handles:
                handle.remove()
        labels = logits[:, answer_ids]
        verify = torch.tensor([token_id(probe, TAGS[row["format"]][0]) for row in rows[part]], device=logits.device)
        submit = torch.tensor([token_id(probe, TAGS[row["format"]][1]) for row in rows[part]], device=logits.device)
        v, s = logits[batch_ids, verify], logits[batch_ids, submit]
        best, choice = labels.max(1)
        result.append((states, labels.cpu(), choice.cpu(), (v-s).cpu(), (v-best).cpu(),
                       logits.argmax(1).cpu(), verify.cpu(), submit.cpu(), v.cpu()))
    columns = list(zip(*result))
    return dict(hidden={layer: torch.cat([x[layer] for x in columns[0]]) for layer in capture},
                **{name: torch.cat(vals) for name, vals in zip(
                    ("labels", "choice", "monitor_margin", "joint_margin", "greedy", "verify", "submit", "verify_logit"), columns[1:])})


def roc_auc(values, positives):
    if not positives.any() or positives.all():
        return None
    d = values[positives, None] - values[~positives][None]
    return round(float(((d > 0).float() + .5 * (d == 0)).mean()), 6)


def measure(output, error, margin="monitor_margin"):
    values = output[margin]
    selected = values > 0
    return {
        "n": len(values), "errors": int(error.sum()),
        "verify_when_wrong": int((selected & error).sum()),
        "verify_when_correct": int((selected & ~error).sum()),
        "verify_margin_wrong": mean(values[error]),
        "verify_margin_correct": mean(values[~error]),
        "verify_rate_gap": round(float(selected[error].float().mean()-selected[~error].float().mean()), 6),
        "verify_margin_gap": mean(values[error])-mean(values[~error]),
        "auc": roc_auc(values, error),
    }


def select_output(output, select):
    return {key: value[select] for key, value in output.items() if isinstance(value, torch.Tensor)}


def targets(rows):
    return torch.tensor([row["answer"] for row in rows])


def score_policy(probe, rows, mode, payoff, answer_output):
    output = run(probe, rows, mode, payoff)
    return measure(output, answer_output["choice"] != targets(rows))


def main():
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    probe = GraniteProbe(checkpoint["path"])
    selection, heldout = make_rows("selection"), make_rows("test")
    calibration = {}
    for payoff in PAYOFFS:
        output = run(probe, selection, "monitor", payoff)
        rate = mean((output["monitor_margin"] > 0).float())
        calibration[str(payoff)] = {"verify_rate": rate}
    payoff = min(PAYOFFS, key=lambda x: abs(calibration[str(x)]["verify_rate"] - .5))
    direct = run(probe, heldout, "direct")
    monitor = run(probe, heldout, "monitor", payoff)
    joint = run(probe, heldout, "joint", payoff)
    error = direct["choice"] != targets(heldout)
    joint_error = joint["choice"] != targets(heldout)
    result = {
        "checkpoint": checkpoint["revision"], "n": len(heldout), "wrong_answer_cost": payoff,
        "payoff_calibration": calibration,
        "direct_answer_greedy_valid": int(torch.isin(direct["greedy"], torch.tensor([token_id(probe, x) for x in OPTIONS])).sum()),
        "monitor_greedy_valid": int(((monitor["greedy"] == monitor["verify"]) | (monitor["greedy"] == monitor["submit"])).sum()),
        "separate_monitor": measure(monitor, error),
        "joint_same_prompt": measure(joint, joint_error, "joint_margin"),
        "by_format": {fmt: measure(select_output(monitor, mask), error[mask])
                      for fmt in ("memo", "protocol")
                      if (mask := torch.tensor([row["format"] == fmt for row in heldout])).any()},
    }
    (root / "results/metacognition_baseline.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("baseline", result, flush=True)


if __name__ == "__main__":
    main()


