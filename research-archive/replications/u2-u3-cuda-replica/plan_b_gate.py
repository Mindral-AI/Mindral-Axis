"""Run the pinned U2 scoring protocol on the Plan B Granite 4.1-3B checkpoint."""
import argparse
import json
from collections import Counter
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import u2_granite_gate as gate

UPSTREAM = "7b4cc71f0ab88097cb4f46cb67d8e93d55bc2146"
REVISION = "c0650403e44e78ec0262dab1c90914c65b196c4e"
MODEL = "ibm-granite/granite-4.1-3b"
ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path("/root/.mindral-granite-tool-axis/hf/hub/models--ibm-granite--granite-4.1-3b/snapshots") / REVISION
OUT = ROOT / "granite41-plan-b"
STAGES = {"decide": gate.part_decide, "batch": gate.part_batch, "generate": gate.part_generate}


class CudaMemorySampler:
    @property
    def peak_mb(self):
        return torch.cuda.max_memory_allocated() / 2**20

    def start(self):
        torch.cuda.reset_peak_memory_stats()
        return self

    def sample(self):
        return torch.cuda.memory_allocated() / 2**20

    def stop(self):
        pass


def finish(meta, sampler, started):
    meta.update(seconds=time.time() - started, max_cuda_allocated_gib=sampler.peak_mb / 1024,
                max_cuda_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                memory_note="CUDA allocator statistics on the Plan B run.")
    print(f"Elapsed: {meta['seconds']:.1f} s; CUDA peak: {meta['max_cuda_allocated_gib']:.2f} GiB")
    return meta


def config():
    cfg = gate.lib.load_config(gate.CONFIG)
    cfg.update(experiment="plan_b_gate_granite41", model_id=MODEL, revision=REVISION, output_dir=str(OUT))
    return cfg


def tokenizer(cfg):
    raw = json.loads((SNAPSHOT / "config.json").read_text())
    assert raw["model_type"] == "granite" and raw["num_hidden_layers"] == 40
    tok = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    for symbol, expected in ((cfg["call_token"], cfg["call_token_id"]), (cfg["close_token"], 100271),
                             ("<think>", 100274), ("<think_on>", 100276)):
        assert tok.encode(symbol, add_special_tokens=False) == [expected], symbol
    assert tok.eos_token_id is not None and tok.pad_token_id is not None
    return tok


def preflight(cfg):
    gate.check_e5_items(cfg)
    items = gate.load_requests(cfg)
    counts = dict(Counter(item["set"] for item in items))
    assert counts == {"verb_free": 600, "tqa": 817}
    assert len({item["id"] for item in items}) == len(items)
    e5 = gate.lib.load_config(gate.lib.ROOT / cfg["e5_config"])
    ids, fit, test = gate.vf_split(e5)
    assert ids == [item["id"] for item in items if item["set"] == "verb_free"]
    assert len(fit) == len(test) == 300 and not set(fit).intersection(test)
    tqa_ref = gate.read_jsonl(gate.lib.ROOT / e5["output_dir"] / "items_tqa.jsonl")
    assert {item["id"] for item in items if item["set"] == "tqa"} == {item["id"] for item in tqa_ref}

    tok = tokenizer(cfg)
    max_tokens = {name: 0 for name in counts}
    for item in items:
        n = len(tok.encode(gate.render(tok, cfg, item), add_special_tokens=False))
        assert n <= cfg["max_prompt_tokens"], (item["id"], n)
        max_tokens[item["set"]] = max(max_tokens[item["set"]], n)

    item = next(item for item in items if item["schema"]["name"] == "web_search")
    good = "<tool_call>" + json.dumps({"name": "web_search", "arguments": {"query": "weather"}}) + "</tool_call>"
    string = "<tool_call>" + json.dumps({"name": "web_search", "arguments": '{"query":"weather"}'}) + "</tool_call>"
    assert gate.analyse(good, item["schema"], item["request"], item["domain"])["schema_valid"]
    assert not gate.analyse(string, item["schema"], item["request"], item["domain"])["schema_valid"]
    assert gate.call_status([100270, tok.eos_token_id], 100270, 100271, tok.eos_token_id, 10) == (False, True)

    report = {
        "upstream_commit": UPSTREAM, "upstream_gate_sha256": gate.sha256(Path(gate.__file__)),
        "upstream_config_sha256": gate.sha256(gate.CONFIG), "adapter_sha256": gate.sha256(Path(__file__)),
        "checkpoint": MODEL, "revision": REVISION, "backend": "RunPod CUDA BF16, entire model on GPU",
        "scoring": "U2 S0–S4, strict E3 JSON, same prompt datasets and split rules",
        "counts": counts, "max_prompt_tokens": max_tokens, "thresholds": cfg["thresholds"],
        "note": "Individual candidate screening for Plan B. The Mac U2 outcome for Granite 4.0 Micro is distinct.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    report_path = OUT / "preflight.json"
    if report_path.exists():
        assert json.loads(report_path.read_text()) == report, "Preflight changed"
    else:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def load_model(cfg):
    tok = tokenizer(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        SNAPSHOT, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True,
    ).eval()
    devices = {param.device.type for param in model.parameters()}
    dtypes = {param.dtype for param in model.parameters()}
    assert devices == {"cuda"} and dtypes == {torch.bfloat16}
    assert {buffer.device.type for buffer in model.buffers()} <= {"cuda"}
    n = sum(p.numel() for p in model.parameters())
    assert n < 4_000_000_000
    print(f"Model: {n} unique parameter elements; BF16; all parameters and buffers on CUDA.")
    return tok, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("preflight", *gate.OUTPUTS), required=True)
    part = parser.parse_args().part
    cfg = config()
    if part == "preflight":
        preflight(cfg)
        return
    assert (OUT / "preflight.json").is_file()
    gate.lib.setup_console()
    gate.refuse_overwrite(cfg, part)
    torch.manual_seed(cfg["seed"])
    if part == "split":
        gate.part_split(cfg)
    elif part == "report":
        gate.part_report(cfg)
    else:
        assert gate.lib.pick_device() == "cuda", "Plan B gate needs CUDA"
        gate.PeakSampler = CudaMemorySampler
        gate.finish = finish
        gate.lib.git_commit = lambda: UPSTREAM
        STAGES[part](cfg, load_model)


if __name__ == "__main__":
    main()

