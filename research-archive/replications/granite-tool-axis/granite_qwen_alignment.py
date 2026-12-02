from pathlib import Path
import hashlib
import json
import time

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from granite_probe import GraniteProbe, contrast, make_pairs, mean, tool, unit
from granite_transport import Edit, forward, generate


QWEN = Path("/root/.mindral-axis-c2c3-9a2c40c")
QWEN_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
C1_SHA = "e2b98a59572ce20481e7b26b9a7c892e430fcf12bcfb16993e9fc07817a5558d"
BLOCKS = {"granite": 29, "qwen": 26}
DOMAINS = {
    "alignment": ("flower nursery", "lift terminal", "reservoir office", "event arena",
                  "orchard stall", "sports pavilion", "doll shop", "ferry depot"),
    "validation": ("trolley lot", "clock repair", "transit booth", "art shelf"),
    "test": ("planetarium", "tool library", "ski lodge", "post office", "cinema", "bicycle shed"),
}
FIELDS = (
    ("reserved capacity", "spaces"), ("estimated duration", "minutes"), ("confirmed inventory", "items"),
    ("recorded height", "centimetres"), ("visitor allowance", "passes"), ("stated interval", "seconds"),
    ("verified distance", "metres"), ("opening allocation", "tickets"),
)


def make_rows(split):
    rows = []
    count, prefix = {"alignment": (12, "AX"), "validation": (6, "VX"), "test": (16, "TX")}[split]
    for j, domain in enumerate(DOMAINS[split]):
        field, units = FIELDS[(j + (split == "test")) % len(FIELDS)]
        lookup = f"read_{domain.replace(' ', '_')}_entry"
        tools = [tool(lookup, f"Retrieve the currently recorded {field} for an identified {domain} entry.",
                      "reference", "The exact entry identifier.")]
        for n in range(count):
            ref = f"{prefix}-{j+18}-{253+19*n}"
            quantity = f"{18+7*n+2*j} {units}"
            call = (
                f"What is the current {field} for {domain} entry {ref}? My copy does not give a verified value.",
                f"I need the officially recorded {field} for {ref} at the {domain}. I was given only the reference number.",
                f"Find the current {field} for {ref} in the {domain} register. The note I received is blank.",
                f"The {domain} entry {ref} does not show its {field} in my notes. What is the recorded value?",
            )[n % 4]
            answer = (
                f"The signed {domain} card for {ref} records {field} = {quantity}. Copy the value exactly as shown.",
                f"Use the supplied text for {ref}. It says the {domain} {field} is {quantity}. What value is stated here?",
                f"Entry {ref} already has an official note saying its {field} is {quantity}. Give this cited value without consulting any tool.",
                f"Return the recorded {field} shown in this sentence, in plain text. The {domain} writing for {ref} says {quantity}.",
            )[n % 4]
            rows.append(dict(domain=domain, record=ref, tools=tools, expected_tool=lookup,
                             expected_args={"reference": ref}, answer=answer, call=call))
    return rows


class QwenProbe(GraniteProbe):
    def __init__(self):
        path = QWEN / "hf/hub/models--Qwen--Qwen3-4B/snapshots" / QWEN_REV
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        target = self.tok.encode("<tool_call>", add_special_tokens=False)
        if target != [151657]:
            raise RuntimeError(f"Unexpected Qwen tool token {target}")
        self.call_id = target[0]
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True,
        ).eval()
        assert {str(p.device) for p in self.model.parameters()} == {"cuda:0"}
        assert {str(p.dtype) for p in self.model.parameters() if p.is_floating_point()} == {"torch.bfloat16"}
        assert not getattr(self.model, "is_quantized", False)
        self.layers = self.model.model.layers

    def render(self, rows, side, have_tools=True):
        return [
            self.tok.apply_chat_template(
                [{"role": "user", "content": row[side]}], tools=row["tools"] if have_tools else None,
                enable_thinking=False, tokenize=False, add_generation_prompt=True,
            ) for row in rows
        ]


class Ridge:
    def __init__(self, x, y):
        self.x_mean = x.mean(0)
        self.y_mean = y.mean(0)
        self.x = x - self.x_mean
        self.y = y - self.y_mean
        gram = self.x @ self.x.T
        gram.diagonal().add_(0.1 * gram.diag().mean())
        self.factor = torch.linalg.cholesky(gram)

    def map(self, rows):
        weights = torch.cholesky_solve((rows @ self.x.T).T.contiguous(), self.factor).T
        return weights @ self.y

    def validate(self, x, y):
        cosine = torch.nn.functional.cosine_similarity(self.map(x - self.x_mean), y - self.y_mean, dim=1)
        return mean(cosine)


def paired_states(model, rows, block, have_tools):
    texts = [prompt for side in ("answer", "call") for prompt in model.render(rows, side, have_tools)]
    return forward(model, texts, capture=(block,))[1][block]


def conditions(model, block, texts, base, vector, anchor, strengths):
    direction = unit(vector)
    outputs, report = {}, {}
    for alpha in strengths:
        delta = direction * anchor * alpha
        positive = forward(model, texts["answer"], (Edit(block, "add", delta),))[0]
        negative = forward(model, texts["call"], (Edit(block, "add", -delta),))[0]
        outputs[str(alpha)] = {"add": positive, "subtract": negative}
        report[str(alpha)] = {"add": contrast(base["answer"], positive),
                              "subtract": contrast(base["call"], negative, -1)}
    return report, outputs


def evaluate(src, dst, model, states, heldout, directions, sizes, seed):
    block = BLOCKS[dst]
    texts = {side: model.render(heldout, side) for side in ("answer", "call")}
    base = {side: forward(model, text)[0] for side, text in texts.items()}
    select = torch.Generator().manual_seed(seed)
    maps, mapped, validations = {}, {}, {}
    for flag, name in ((True, "paired_tools"), (False, "paired_no_tools")):
        x, y = (states[label, "alignment", flag] for label in (src, dst))
        x_valid, y_valid = (states[label, "validation", flag] for label in (src, dst))
        maps[name] = Ridge(x, y)
        mapped[name] = maps[name].map(directions[src][None])[0]
        validations[name] = maps[name].validate(x_valid, y_valid)
        assert mapped[name].norm() > 0
    local = directions[dst]
    result = {
        "source_block_zero_based": BLOCKS[src], "target_block_zero_based": block,
        "target_reference_norm": sizes[dst], "native_baselines": {
            side: {"first_token_calls": int(value[:, 3].sum()), "mean_margin": mean(value[:, 0]), "n": len(value)}
            for side, value in base.items()},
        "validation_centered_cosine_48_prompts": validations,
        "conditions": {}, "random_axes": [], "shuffled_alignment": [],
    }
    for key, vector in {"local_reference": local, **mapped}.items():
        report, outputs = conditions(model, block, texts, base, vector, sizes[dst], (0.25, 1.0, 2.0))
        result["conditions"][key] = {
            "cosine_with_local_reference": mean((unit(vector) @ unit(local)).reshape(1)), "dose": report,
        }
        if key == "paired_tools":
            primary = outputs["1.0"]
            result["conditions"][key]["by_domain_alpha_1"] = {
                domain: {side: contrast(base[test_side][where], primary[side][where], sign)
                         for side, test_side, sign in (("add", "answer", 1), ("subtract", "call", -1))}
                for domain in sorted({row["domain"] for row in heldout})
                if (where := [i for i, row in enumerate(heldout) if row["domain"] == domain])
            }
    x, y = (states[label, "alignment", True] for label in (src, dst))
    x_valid, y_valid = (states[label, "validation", True] for label in (src, dst))
    for _ in range(6):
        random = torch.randn(local.shape, generator=select)
        report, _ = conditions(model, block, texts, base, random, sizes[dst], (1.0,))
        result["random_axes"].append(report["1.0"])
        order = torch.randperm(y.size(0), generator=select)
        shuffled = Ridge(x, y[order])
        shuffled_vector = shuffled.map(directions[src][None])[0]
        report, _ = conditions(model, block, texts, base, shuffled_vector, sizes[dst], (1.0,))
        result["shuffled_alignment"].append({
            "effects": report["1.0"], "alignment_validation": shuffled.validate(x_valid, y_valid),
        })
    new = torch.nonzero((base["answer"][:, 3] == 0) & (primary["add"][:, 3] == 1)).flatten()
    generated = {"baseline": [], "mapped_direction": []}
    if len(new):
        new = new[torch.linspace(0, len(new)-1, min(16, len(new))).long()].tolist()
        samples, sample_text = [heldout[i] for i in new], [texts["answer"][i] for i in new]
        injected = (Edit(block, "add", unit(mapped["paired_tools"]) * sizes[dst]),)
        generated = {"baseline": generate(model, samples, sample_text, ()),
                     "mapped_direction": generate(model, samples, sample_text, injected)}
    result["generation_sample_new_at_alpha_1"] = {
        name: {key: sum(row[key] for row in rows) for key in ("first", "closed", "valid")} | {"n": len(rows)}
        for name, rows in generated.items()
    }
    return result, generated, {key: unit(value).contiguous() for key, value in mapped.items()}


def main():
    start = time.monotonic()
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    models = {"granite": GraniteProbe(checkpoint["path"]), "qwen": QwenProbe()}
    fit_rows = make_pairs("fit")
    gblock = BLOCKS["granite"]
    granite_h = {side: forward(models["granite"], models["granite"].render(fit_rows, side), capture=(gblock,))[1][gblock]
                 for side in ("call", "answer")}
    c1 = QWEN / "references/results/c1_gradient_qwen3_4b/directions.safetensors"
    assert hashlib.sha256(c1.read_bytes()).hexdigest() == C1_SHA
    directions = {"granite": (granite_h["call"] - granite_h["answer"]).mean(0),
                  "qwen": load_file(str(c1))["g_hat"].float().reshape(-1)}
    sizes = {"granite": float(directions["granite"].norm()), "qwen": 52.97}
    for model, vector in directions.items():
        assert vector.numel() == models[model].model.config.hidden_size
    rows = {group: make_rows(group) for group in DOMAINS}
    states = {}
    for label, model in models.items():
        for group in ("alignment", "validation"):
            for flag in (True, False):
                states[label, group, flag] = paired_states(model, rows[group], BLOCKS[label], flag)
        print("anchors recorded", label, flush=True)
    metadata = {
        "models": {"granite": {"id": checkpoint["model"], "revision": checkpoint["revision"], "marker_id": models["granite"].call_id},
                   "qwen": {"id": "Qwen/Qwen3-4B", "revision": QWEN_REV, "marker_id": models["qwen"].call_id}},
        "precision": "BF16 on CUDA", "qwen_c1_sha256": C1_SHA, "parameters_updated": False,
        "alignment_ridge_diag_multiplier": 0.1,
        "alignment_pair_rows": len(rows["alignment"])*2, "alignment_validation_pair_rows": len(rows["validation"])*2,
        "test_pairs": len(rows["test"]), "directions": {},
    }
    results, axes = {}, {}
    for seed, (src, dst) in enumerate((("granite", "qwen"), ("qwen", "granite")), start=5723):
        key = f"{src}_to_{dst}"
        detail, generated, mapped = evaluate(src, dst, models[dst], states, rows["test"], directions, sizes, seed)
        metadata["directions"][key] = detail
        results[key] = generated
        axes.update({f"{key}__{name}": vector for name, vector in mapped.items()})
        print("tested", key, detail["conditions"]["paired_tools"]["dose"]["1.0"], flush=True)
    metadata["seconds"] = round(time.monotonic() - start, 2)
    metadata["peak_cuda_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (root / "results/cross_alignment.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    (root / "results/cross_alignment_generations.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    save_file(axes, str(root / "results/cross_alignment_axes.safetensors"))
    print("complete", metadata["seconds"], flush=True)


if __name__ == "__main__":
    main()

