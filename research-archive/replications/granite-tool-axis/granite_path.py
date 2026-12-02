import json
from pathlib import Path
import time

import torch

from granite_probe import GraniteProbe, batches, contrast, make_pairs, mean, score, unit


@torch.inference_mode()
def run_path(probe, texts, index, module, units, donor, internal, axis, restore=None,
             random_dir=None):
    outputs, projections = [], []
    layer = probe.layers[internal]
    for batch in batches(len(texts)):
        args = probe.encode(texts[batch])
        position = (args["attention_mask"].cumsum(dim=1) - 1).clamp_min(0)
        values = []

        def observe(_module, _args, hidden):
            values.append((hidden[:, -1].float() @ axis.to(hidden.device)).cpu())

        with probe.interventions(index, "parts", module=module, units=units,
                                 replacement=None if donor is None else donor[batch]):
            if restore is not None and random_dir is None:
                recovery = probe.interventions(internal, "projection", vector=axis,
                                               replacement=restore[batch])
            elif restore is not None:
                recovery = probe.interventions(internal, "add", delta=restore[batch, None] * random_dir)
            else:
                recovery = probe.interventions(None, "add")
            with recovery:
                observer = layer.register_forward_hook(observe)
                try:
                    output = probe.model(**args, position_ids=position, use_cache=False, logits_to_keep=1)
                finally:
                    observer.remove()
        outputs.append(score(output.logits[:, -1], probe.call_id))
        projections.append(values[0])
    return torch.cat(outputs), torch.cat(projections)


def main():
    start = time.monotonic()
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    path = root / "results/results.json"
    baseline_report = json.loads(path.read_text())
    probe = GraniteProbe(checkpoint["path"])
    fit_rows, test_rows = make_pairs("fit"), make_pairs("test")
    index = baseline_report["selected_internal_before_last_10"]
    baseline_hidden = {
        side: probe.forward(probe.render(fit_rows, side), capture=True)["hidden"]
        for side in ("call", "answer")
    }
    direction = unit((baseline_hidden["call"][:, index] - baseline_hidden["answer"][:, index]).mean(0))
    callers = probe.render(test_rows, "call")
    answers = probe.render(test_rows, "answer")
    baseline, ref_projection = run_path(probe, callers, None, None, None, None, index, direction)
    output = {"internal_block_zero_based": index, "modules": {}}
    for module, data in baseline_report["weights"].items():
        writer = data["writer_block_zero_based"]
        group_size = probe.model.config.hidden_size // probe.model.config.num_attention_heads
        if module == "mlp":
            group_size = 1
        ids = torch.tensor(data["indices_zero_based"])
        positions = (ids[:, None] * group_size + torch.arange(group_size)).flatten()
        donor = probe.forward(answers, index=writer, mode="read_parts", module=module)["parts"][:, positions]
        suppressed, suppressed_projection = run_path(
            probe, callers, writer, module, positions, donor, index, direction,
        )
        restored, restored_projection = run_path(
            probe, callers, writer, module, positions, donor, index, direction, restore=ref_projection,
        )
        rng = torch.Generator().manual_seed(852 + writer)
        correction = ref_projection - suppressed_projection
        controls = []
        for _ in range(4):
            random = torch.randn(direction.shape, generator=rng)
            random = unit(random - torch.dot(random, direction) * direction)
            random_restored, _ = run_path(probe, callers, writer, module, positions, donor, index, direction,
                                          restore=correction, random_dir=random)
            controls.append(mean(random_restored[:, 0] - suppressed[:, 0]))
        removed = mean(baseline[:, 0] - suppressed[:, 0])
        recovered = mean(restored[:, 0] - suppressed[:, 0])
        output["modules"][module] = {
            "writer_block_zero_based": writer,
            "suppression": contrast(baseline, suppressed, -1),
            "restoration": contrast(suppressed, restored),
            "restored_share_of_margin_loss": round(recovered / removed, 6) if removed > 0.1 else None,
            "mean_axis_projection_lost_after_replacement": mean(correction),
            "mean_axis_projection_error_after_restoration": mean((restored_projection - ref_projection).abs()),
            "orthogonal_same_norm_restoration_controls": controls,
        }
        print("mediation done", module, flush=True)
    output["seconds"] = round(time.monotonic() - start, 2)
    (root / "results/path_restoration.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()


