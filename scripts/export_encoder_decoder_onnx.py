"""Export the encoder-decoder checkpoint as two ONNX graphs for the browser."""

import argparse
from pathlib import Path

import torch
from torch import nn

from hermitlm.training.encoder_decoder import (
    causal_mask,
    load_encoder_decoder_checkpoint,
    pad_mask,
)


class EncoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor):
        memory, mask = self.model.encode(input_ids)
        return memory, mask.float()


class DecoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor):
        tgt_mask = causal_mask(input_ids.size(1), input_ids.device) & pad_mask(input_ids, self.model.config.pad_id)
        hidden = self.model._decode(input_ids, memory, tgt_mask, src_mask.bool())
        return self.model.lm_head(hidden)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/encoder_decoder.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--output-dir", default="web")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = load_encoder_decoder_checkpoint(args.checkpoint)
    model.eval()

    src = torch.randint(0, model.config.vocab_size, (1, 12), dtype=torch.long)
    memory, mask = EncoderWrapper(model)(src)
    decoder_args = (
        torch.randint(0, model.config.vocab_size, (1, 5), dtype=torch.long),
        memory,
        mask,
    )

    for name, wrapper, sample in (
        ("model-encoder_decoder-encoder", EncoderWrapper(model), (src,)),
        ("model-encoder_decoder-decoder", DecoderWrapper(model), decoder_args),
    ):
        path = out / f"{name}.onnx"
        is_encoder = name.endswith("-encoder")
        if is_encoder:
            dynamic = {
                "input_ids": {1: "src_len"},
                "memory": {1: "src_len"},
                "src_mask": {3: "src_len"},
            }
        else:
            dynamic = {
                "input_ids": {1: "tgt_len"},
                "memory": {1: "src_len"},
                "src_mask": {3: "src_len"},
                "logits": {1: "tgt_len"},
            }
        torch.onnx.export(
            wrapper,
            sample,
            str(path),
            input_names=("input_ids", "memory", "src_mask")[: len(sample)],
            output_names=("memory", "src_mask") if is_encoder else ("logits",),
            dynamic_axes=dynamic,
            opset_version=args.opset,
            dynamo=False,
        )
        print(f"Exported {path}")


if __name__ == "__main__":
    main()
