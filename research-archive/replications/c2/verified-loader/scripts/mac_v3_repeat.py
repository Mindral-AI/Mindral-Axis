"""C0 / V3: repeatability on this machine.

Runs exactly the per-prompt computation of `e1_gate.py --limit N` (same tc_lib calls:
encode, forward_last capturing every layer, scores) and saves the per-prompt values,
which e1_gate.py does not save in a --limit run. Run it twice, then compare with
`mac_verify_compare.py v3`.

    .venv/bin/python scripts/mac_v3_repeat.py --config configs/e1_qwen3_4b.yaml --limit 10 --out results/_mac_checks/v3_run1.json
"""

import argparse
import json
import time

import torch
from safetensors.torch import save_file

import tc_lib as lib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    lib.setup_console()
    cfg = lib.load_config(args.config)
    torch.manual_seed(cfg["seed"])
    pairs = lib.load_pairs(cfg)[:args.limit]
    tok, model = lib.load_model(cfg)
    meta = lib.run_metadata(cfg)
    n_layers = model.config.num_hidden_layers
    layer = cfg["vector"]["locked_layer"]
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']}")

    rows, states, started = [], [], time.time()
    for pair in pairs:
        for side in ("clean", "corrupt"):
            ids = lib.encode(tok, pair[side])
            logits, captured = lib.forward_last(model, ids, capture_layers=range(n_layers))
            s = lib.scores(logits, cfg["call_token_id"])
            rows.append({"sample_id": pair["sample_id"], "side": side, "tool_logit": s["tool_logit"].item(),
                         "margin": s["margin"].item(), "top1": bool(s["top1"].item())})
            states.append(captured[layer][0].float().cpu())
    print(f"{len(rows)} prompts in {time.time() - started:.0f} s")
    out = lib.ROOT / args.out
    out.write_text(json.dumps({"meta": meta, "layer": layer, "rows": rows}, indent=1), encoding="utf-8")
    save_file({"states": torch.stack(states)}, str(out.with_suffix(".safetensors")))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
