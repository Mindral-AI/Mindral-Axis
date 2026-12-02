"""Replay C1 intervention batches from the original layer input with the same shape."""

import argparse
from contextlib import ExitStack

import torch

import tc_lib as lib
from c1_gradient import _first, _replay_arguments, build_tiny, freeze


class C1SuffixReplay:
    """Capture one unmodified forward per batch shape for each request."""

    def __init__(self, model, ids, layer):
        if ids.ndim != 2 or ids.size(0) != 1:
            raise ValueError("replay expects a single unpadded request")
        self.model = model
        self.ids = ids
        self.blocks = model.model.layers[layer:]
        if not self.blocks:
            raise ValueError("replay layer lies outside the decoder")
        self.contexts = {}

    def _capture(self, size):
        pending = []
        with ExitStack() as cleanup:
            for block in self.blocks:
                def save(_module, args, kwargs):
                    if not args or not torch.is_tensor(args[0]) or args[0].ndim != 3:
                        raise TypeError("expected a batch of decoder activations")
                    hidden = args[0] if not pending else None
                    pending.append((hidden, args[1:], _replay_arguments(kwargs)))

                cleanup.callback(block.register_forward_pre_hook(save, with_kwargs=True).remove)
            self.model(input_ids=self.ids.expand(size, -1), use_cache=False, logits_to_keep=1)
        if len(pending) != len(self.blocks):
            raise RuntimeError("decoder did not execute all replay blocks once")
        return pending

    @torch.inference_mode()
    def logits(self, states):
        size = len(states)
        if size not in self.contexts:
            self.contexts[size] = self._capture(size)
        pending = self.contexts[size]
        hidden = pending[0][0].clone()
        hidden[:, -1] = torch.stack(states).to(device=hidden.device, dtype=hidden.dtype)
        for block, (_, args, kwargs) in zip(self.blocks, pending, strict=True):
            hidden = _first(block(hidden, *args, **kwargs))
        normalized = self.model.model.norm(hidden[:, -1:, :])
        return self.model.lm_head(normalized)[:, -1, :].float().cpu()


def replay_interventions(model, ids, specs, call_id, max_tokens):
    """Use the same chunks, position, state values and scores as tc_lib."""
    layer = specs[0][0]
    if any(at != layer for at, _ in specs):
        raise ValueError("all C1 interventions must target the same layer")
    chunk = max(1, max_tokens // ids.size(1))
    if len(specs) <= chunk:
        return lib.run_interventions(model, ids, specs, call_id, max_tokens)
    replay = C1SuffixReplay(model, ids, layer)
    parts = []
    for start in range(0, len(specs), chunk):
        states = [state for _, state in specs[start:start + chunk]]
        parts.append(lib.scores(replay.logits(states), call_id))
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def self_test(device):
    torch.manual_seed(17419)
    torch.set_num_threads(2)
    configs = ((19, 4), (47, 5), (53, 1))
    n_checked = 0
    for dtype in (torch.float32, torch.bfloat16):
        model = freeze(build_tiny().to(device=device, dtype=dtype))
        layer, call_id = 5, 7
        for width, chunk in configs:
            ids = torch.randint(0, model.config.vocab_size, (1, width), device=device)
            _, state = lib.forward_last(model, ids, capture_layers=(layer,))
            replacements = [state[layer][0] + torch.randn_like(state[layer][0]) * scale
                            for scale in (0, 0.1, 0.5, 1, 2, 3, 5, 6, 8, 13, 26, 53)]
            reference = lib.run_interventions(model, ids, [(layer, v) for v in replacements],
                                              call_id, width * chunk)
            result = replay_interventions(model, ids, [(layer, v) for v in replacements],
                                          call_id, width * chunk)
            for key, expected in reference.items():
                torch.testing.assert_close(result[key], expected, rtol=0, atol=0)

            replay = C1SuffixReplay(model, ids, layer)
            for start in range(0, len(replacements), chunk):
                group = replacements[start:start + chunk]
                tokens = ids.expand(len(group), -1)
                expected, _ = lib.forward_last(model, tokens, replace={
                    layer: (torch.arange(len(group), device=device), torch.stack(group))})
                logits = replay.logits(group)
                torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                n_checked += len(group)
    print(f"{n_checked} intervention rows: every logit and derived score matches exactly on {device}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    self_test(parser.parse_args().device)
