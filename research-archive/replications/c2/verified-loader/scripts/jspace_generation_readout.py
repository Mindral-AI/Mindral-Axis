"""Compare block 14 vocabulary readout with every token in a complete generation."""

import argparse
from pathlib import Path

import torch
import transformers

from jspace_intervene import LAYER
from jspace_pilot import REVISION, load_qwen, render
from jspace_restore import write_report


PROMPT = "Perché il cielo è blu? Rispondi in due frasi."


def token_info(tokenizer, token_id):
    return {
        "id": token_id,
        "piece": tokenizer.convert_ids_to_tokens(token_id),
        "text": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
    }


@torch.no_grad()
def trace_generation(model, tokenizer, ids, limit):
    states = []

    def capture(_layer, _args, output):
        tensor = output[0] if isinstance(output, tuple) else output
        states.append(tensor[0, -1].detach().clone())

    with model.model.layers[LAYER].register_forward_hook(capture):
        generated = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True,
            max_new_tokens=limit, do_sample=False, temperature=None, top_p=None, top_k=None,
            return_dict_in_generate=True, output_scores=True,
        )
    tokens = generated.sequences[0, ids.shape[1]:].tolist()
    if not tokens or len(states) != len(tokens) or len(generated.scores) != len(tokens):
        raise RuntimeError("block states, output scores and generated tokens do not line up")
    if any(token != int(scores[0].argmax()) for token, scores in zip(tokens, generated.scores)):
        raise RuntimeError("an emitted token differs from its full-model greedy score")
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    if tokens[-1] not in eos_ids:
        raise RuntimeError(f"generation reached the {limit}-token budget before EOS")
    return tokens, torch.stack(states)


@torch.no_grad()
def vocabulary_readout(model, tokenizer, states, tokens):
    rows = []
    for offset in range(0, len(tokens), 16):
        scores = model.lm_head(model.model.norm(states[offset:offset + 16]))
        top = scores.topk(5, dim=-1)
        for index, logits in enumerate(scores):
            step = offset + index
            token = tokens[step]
            candidates = [
                {**token_info(tokenizer, candidate), "logit": float(value)}
                for candidate, value in zip(top.indices[index].tolist(), top.values[index].tolist())
            ]
            rows.append({
                "step": step + 1, "emitted": token_info(tokenizer, token), "block14_top": candidates,
                "emitted_rank_at_block14": 1 + int((logits > logits[token]).sum()),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    torch.set_num_threads(4)
    tokenizer, model = load_qwen(args.model_dir)
    ids = render(tokenizer, args.prompt)
    tokens, states = trace_generation(model, tokenizer, ids, args.max_new_tokens)
    rows = vocabulary_readout(model, tokenizer, states, tokens)
    lens_ids = [row["block14_top"][0]["id"] for row in rows]
    visible = [row for row in rows if row["emitted"]["id"] not in tokenizer.all_special_ids]
    write_report(args.out, {
        "model": "Qwen/Qwen3-0.6B", "revision": REVISION, "block": LAYER, "block_indexing": "zero-based",
        "device": "cpu", "dtype": "float32", "torch": torch.__version__, "transformers": transformers.__version__,
        "method": "read block output with the model's final RMSNorm and vocabulary head",
        "decoding": "greedy with cache and thinking disabled", "ended_at_eos": True,
        "prompt": args.prompt, "max_new_tokens": args.max_new_tokens,
        "answer": tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        "block14_candidates_on_generated_context": tokenizer.decode(lens_ids, clean_up_tokenization_spaces=False),
        "generated_tokens_excluding_special": len(visible),
        "block14_top1_matches": sum(row["emitted_rank_at_block14"] == 1 for row in visible),
        "block14_top5_matches": sum(row["emitted_rank_at_block14"] <= 5 for row in visible),
        "steps": rows,
    })


if __name__ == "__main__":
    main()
