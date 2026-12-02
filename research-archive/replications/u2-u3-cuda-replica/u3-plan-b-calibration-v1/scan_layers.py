from collections import Counter
import json
from pathlib import Path
import random
import time

import torch

import plan_b_gate as plan

ROOT = Path(__file__).resolve().parent
gate = plan.gate
lib = gate.lib


def main():
    lib.setup_console()
    metrics = json.loads((ROOT / "pair_screen_summary.json").read_text())
    if not metrics["passes_fit_gate"]:
        print("Pair gate failed, scan skipped. Preset diagnostic block: 29.")
        result = {"selected_block": 29, "method": "preset_relative_depth_diagnostic"}
        (ROOT / "layer_scan.json").write_text(json.dumps(result, indent=2) + "\n")
        return

    eligible = {entry["id"] for entry in gate.read_jsonl(ROOT / "pair_screen.jsonl") if entry["admitted"]}
    train_rows = [entry for entry in gate.read_jsonl(ROOT / "pairs_fit.jsonl") if entry["id"] in eligible]
    count = min(64, len(train_rows))
    sample = random.Random(0).sample(train_rows, count)
    cfg = plan.config()
    started = time.monotonic()
    tok, model = plan.load_model(cfg)
    layers = tuple(range(len(model.model.layers)))
    hits = Counter()

    print(f"Layer scan: {count} admitted fit pairs x {len(layers)} input blocks.")
    with (ROOT / "layer_scan_rows.jsonl").open("x", encoding="utf-8") as out:
        for index, pair in enumerate(sample, 1):
            ids_clean, ids_corrupt = (lib.encode(tok, gate.render(tok, cfg, pair[side])) for side in ("clean", "corrupt"))
            _, states = lib.forward_last(model, ids_clean, capture_layers=layers)
            row = []
            for block in layers:
                logits, _ = lib.forward_last(model, ids_corrupt, replace={block: ([0], states[block])})
                margin = lib.scores(logits, cfg["call_token_id"])["margin"].item()
                hits[block] += margin > 0
                row.append(margin)
            out.write(json.dumps({"id": pair["id"], "patched_margins_by_block": row}) + "\n")
            if index % 8 == 0:
                out.flush()
                print(f"scan {index}/{count} | {time.monotonic()-started:.1f}s")

    selected = next((block for block in layers if hits[block] / count >= .90), None)
    if selected is None:
        method = "patching_threshold_unmet_preset_diagnostic"
        selected = 29
    else:
        method = "first_input_block_at_90_percent_patched"
    result = {
        "selected_block": selected,
        "method": method,
        "sample_count": count,
        "with_call_by_block": {block: hits[block] for block in layers},
        "seconds": time.monotonic() - started,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    (ROOT / "layer_scan.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
