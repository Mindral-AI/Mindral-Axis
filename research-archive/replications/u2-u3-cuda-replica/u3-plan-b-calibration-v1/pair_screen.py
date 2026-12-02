import json
from pathlib import Path
import time

import torch

import plan_b_gate as plan

ROOT = Path(__file__).resolve().parent
gate = plan.gate
lib = gate.lib


def main():
    lib.setup_console()
    cfg = plan.config()
    pairs = gate.read_jsonl(ROOT / "pairs_fit.jsonl")
    assert len(pairs) == 300
    with (ROOT / "pair_screen.jsonl").open("x", encoding="utf-8") as out:
        started = time.monotonic()
        tok, model = plan.load_model(cfg)
        clean_count = corrupt_count = admitted = 0
        for index, pair in enumerate(pairs, 1):
            margins = {}
            for side in ("clean", "corrupt"):
                ids = lib.encode(tok, gate.render(tok, cfg, pair[side]))
                logits, _ = lib.forward_last(model, ids)
                score = lib.scores(logits, cfg["call_token_id"])
                margins[side] = score["margin"].item()
            clean_count += margins["clean"] > 0
            corrupt_count += margins["corrupt"] > 0
            include = margins["clean"] >= 1.0 and margins["corrupt"] <= -1.0
            admitted += include
            out.write(json.dumps({"id": pair["id"], "margins": margins, "admitted": include}) + "\n")
            if index % 25 == 0:
                out.flush()
                print(f"pairs {index}/{len(pairs)} | clean={clean_count} corrupt={corrupt_count} admitted={admitted} | {time.monotonic()-started:.1f}s")

    count = len(pairs)
    metrics = {
        "n": count, "clean_top1": clean_count, "corrupt_top1": corrupt_count, "admitted": admitted,
        "passes_fit_gate": clean_count / count >= .80 and corrupt_count / count <= .20 and admitted >= 100,
        "seconds": time.monotonic() - started,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    (ROOT / "pair_screen_summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
