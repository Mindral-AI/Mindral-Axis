from pathlib import Path
import json

import torch
from safetensors.torch import load_file

from granite_probe import GraniteProbe, make_pairs, mean, unit
from granite_qwen_alignment import BLOCKS, QWEN, QwenProbe, Ridge, conditions, make_rows, paired_states
from granite_transport import forward


def main():
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    original = json.loads((root / "results/cross_alignment.json").read_text())
    models = {"granite": GraniteProbe(checkpoint["path"]), "qwen": QwenProbe()}
    fit_rows, anchor_rows, heldout = make_pairs("fit"), make_rows("alignment"), make_rows("test")
    split = len(anchor_rows)
    fit = [forward(models["granite"], models["granite"].render(fit_rows, side), capture=(29,))[1][29]
           for side in ("call", "answer")]
    c1 = QWEN / "references/results/c1_gradient_qwen3_4b/directions.safetensors"
    source_vectors = {"granite": (fit[0] - fit[1]).mean(0),
                      "qwen": load_file(str(c1))["g_hat"].float().reshape(-1)}
    states = {name: paired_states(model, anchor_rows, BLOCKS[name], True)
              for name, model in models.items()}
    result = {}
    for seed, (src, dst) in enumerate((("granite", "qwen"), ("qwen", "granite")), start=8017):
        model = models[dst]
        d = source_vectors[src]
        category = states[src][split:].mean(0) - states[src][:split].mean(0)
        destination_category = states[dst][split:].mean(0) - states[dst][:split].mean(0)
        rank1 = torch.sign(d @ category) * destination_category
        texts = {side: model.render(heldout, side) for side in ("answer", "call")}
        base = {side: forward(model, text)[0] for side, text in texts.items()}
        sizes = original["directions"][f"{src}_to_{dst}"]["target_reference_norm"]
        effect = conditions(model, BLOCKS[dst], texts, base, rank1, sizes, (1.0,))[0]["1.0"]
        unaligned = None
        if d.numel() == model.model.config.hidden_size:
            unaligned = conditions(model, BLOCKS[dst], texts, base, d, sizes, (1.0,))[0]["1.0"]
        rng = torch.Generator().manual_seed(seed)
        shuffles = []
        for _ in range(4):
            order = torch.cat((torch.randperm(split, generator=rng),
                               split + torch.randperm(split, generator=rng)))
            vec = Ridge(states[src], states[dst][order]).map(d[None])[0]
            impact = conditions(model, BLOCKS[dst], texts, base, vec, sizes, (1.0,))[0]["1.0"]
            shuffles.append(impact)
        result[f"{src}_to_{dst}"] = {
            "source_cosine_with_alignment_category_contrast": mean((unit(d) @ unit(category)).reshape(1)),
            "category_centroids_only": effect, "shuffle_within_category": shuffles, "unaligned_vector": unaligned,
        }
        print("category controls complete", src, dst, flush=True)
    (root / "results/cross_alignment_category_controls.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()


