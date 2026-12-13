"""Render attention heatmaps for every layer and head of a HermitLM prompt."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tokenizers import Tokenizer

from hermitlm.training.model import load_model_from_checkpoint

DEFAULT_PROMPT = "<|im_start|>user\nare you okay crab<|im_end|>\n<|im_start|>assistant\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output", default="assets/attention-all.png")
    parser.add_argument("--max-tokens", type=int, default=24)
    args = parser.parse_args()

    model, _ = load_model_from_checkpoint(args.checkpoint)
    model.eval()
    for block in model.blocks:
        block.attn.record_attention = True

    tokenizer = Tokenizer.from_file(args.tokenizer)
    bos = tokenizer.token_to_id("<|im_start|>")
    eos = tokenizer.token_to_id("<|im_end|>")
    ids = ([bos] + tokenizer.encode(args.prompt).ids + [eos])[: args.max_tokens]

    with torch.no_grad():
        model(torch.tensor([ids], dtype=torch.long))

    weights = [block.attn.attn_weights[0].cpu() for block in model.blocks]
    layers, heads = len(weights), weights[0].size(0)
    fig, axes = plt.subplots(layers, heads, figsize=(2.2 * heads, 2.2 * layers))
    for layer, tensor in enumerate(weights):
        for head in range(heads):
            ax = axes[layer, head]
            ax.imshow(tensor[head].numpy(), cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if layer == 0:
                ax.set_title(f"head {head}", fontsize=8)
            if head == 0:
                ax.set_ylabel(f"layer {layer}", fontsize=8)
    fig.suptitle(f"Attention for: {args.prompt.strip()[:60]}", fontsize=10)
    fig.tight_layout()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Wrote {output} ({layers} layers x {heads} heads, {len(ids)} tokens)")


if __name__ == "__main__":
    main()
