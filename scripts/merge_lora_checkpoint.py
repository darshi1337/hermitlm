"""Merge a LoRA adapter into a copy of its base checkpoint.

The shipped base checkpoint and probes are never modified.
"""

import argparse

import torch

from hermitlm.training.lora import load_adapter, merge_lora
from hermitlm.training.model import load_model_from_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="checkpoints/best_model.pt")
    p.add_argument("--adapter", default="checkpoints/lora_adapter.pt")
    p.add_argument("--out", default="checkpoints/lora_merged_model.pt")
    a = p.parse_args()

    model, _ = load_model_from_checkpoint(a.base)
    payload = torch.load(a.adapter, map_location="cpu", weights_only=True)
    load_adapter(model, a.adapter)
    merge_lora(model)

    torch.save(
        {
            "step": payload.get("step"),
            "model_state_dict": model.state_dict(),
            "config": vars(model.config),
            "eval_loss": payload.get("eval_loss"),
            "base_checkpoint": a.base,
            "adapter": a.adapter,
        },
        a.out,
    )
    print(f"Wrote {a.out} (merged from {a.adapter})")


if __name__ == "__main__":
    main()
