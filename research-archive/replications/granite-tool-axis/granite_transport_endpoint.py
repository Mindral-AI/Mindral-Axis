import json
from pathlib import Path

import torch

from granite_probe import GraniteProbe, contrast, make_pairs, mean, unit
from granite_transport import Edit, LAYERS, LAST, SOURCE, blockers, forward, heldout_pairs


def main():
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    probe = GraniteProbe(checkpoint["path"])
    fit_rows, calibration, test = make_pairs("fit"), make_pairs("selection"), heldout_pairs()
    fit = {side: forward(probe, probe.render(fit_rows, side), capture=LAYERS)[1] for side in ("call", "answer")}
    natural_fit = {block: fit["call"][block] - fit["answer"][block] for block in LAYERS}
    source = Edit(SOURCE, "add", natural_fit[SOURCE].mean(0))
    calibration_text = probe.render(calibration, "answer")
    cal_base = forward(probe, calibration_text, capture=LAYERS)[1]
    cal_steered = forward(probe, calibration_text, (source,), capture=LAYERS)[1]
    transport = {block: unit((cal_steered[block] - cal_base[block]).mean(0)) for block in LAYERS}
    natural_direction = {block: unit(natural_fit[block].mean(0)) for block in LAYERS}
    answer, caller = (probe.render(test, side) for side in ("answer", "call"))
    base, answer_h = forward(probe, answer, capture=(LAST,))
    steered, _ = forward(probe, answer, (source,))
    native, _ = forward(probe, caller)
    transferred = transport[LAST]
    native_axis = natural_direction[LAST]
    natural_orthogonal = unit(native_axis - (native_axis @ transferred) * transferred)
    native_norm = float(natural_fit[LAST].mean(0).norm())
    compare = {}
    converted = (base[:, 3] == 0) & (steered[:, 3] == 1)
    for name, axis in (("transported", transferred), ("natural_fit", native_axis), ("natural_orthogonal_to_transport", natural_orthogonal)):
        q = axis[:, None]
        clamp = blockers(LAST, q, answer_h[LAST])
        steered_clamped, _ = forward(probe, answer, (source, clamp))
        native_clamped, _ = forward(probe, caller, (clamp,))
        native_fixed_subtraction, _ = forward(probe, caller, (Edit(LAST, "add", -native_norm * axis),))
        compare[name] = {
            "induced_call_clamp": contrast(steered, steered_clamped, -1),
            "calls_remaining_among_converted": int(steered_clamped[converted, 3].sum()),
            "native_call_clamp": contrast(native, native_clamped, -1),
            "native_call_clamp_with_quiet_donor": contrast(native[base[:, 3] == 0], native_clamped[base[:, 3] == 0], -1),
            "native_fixed_equal_norm_subtraction": contrast(native, native_fixed_subtraction, -1),
        }
    alignment = [
        {"block": block + 1, "cosine_with_independent_natural_call_answer_axis": mean((transport[block] @ natural_direction[block]).reshape(1))}
        for block in LAYERS
    ]
    report = {"cosine_by_block": alignment, "comparison_at_block_40": compare,
              "fixed_subtraction_norm": native_norm, "n_heldout": len(test)}
    (root / "results/transport_endpoint.json").write_text(json.dumps(report, indent=2) + "\n")
    print("endpoint complete", alignment[-1], flush=True)


if __name__ == "__main__":
    main()

