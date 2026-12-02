import argparse
import shutil
from pathlib import Path

import torch

from hermitlm.training.model import ChatWithHidden, load_model_from_checkpoint


def export_onnx(checkpoint_path, tokenizer_path, output_dir, opset=17, probe_path="checkpoints/decision_probe.pt", name="model"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_model_from_checkpoint(checkpoint_path)
    config = model.config
    model.eval()

    # Export the hidden layer selected by this variant's probe head.
    probe_path = Path(probe_path)
    layer = None
    if probe_path.exists():
        probe = torch.load(probe_path, map_location="cpu", weights_only=True)
        from hermitlm.tools.decision_model import _resolved_layer

        resolved = _resolved_layer(probe)
        if resolved is not None and resolved >= 0:
            layer = resolved
    wrapper = ChatWithHidden(model, layer=layer)
    dummy = torch.randint(0, config.vocab_size, (1, 8), dtype=torch.long)

    onnx_path = output_dir / f"{name}.onnx"
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits", "last_hidden"],
        dynamic_axes={"input_ids": {1: "seq_len"}, "logits": {1: "seq_len"}},
        opset_version=opset,
        dynamo=False,
    )

    shutil.copy(tokenizer_path, output_dir / "tokenizer.json")

    print(f"Exported model to {onnx_path}")
    print(f"Copied tokenizer to {output_dir / 'tokenizer.json'}")
    print(
        f"Config: pad_id={config.pad_id} bos_id={config.bos_id} eos_id={config.eos_id} "
        f"max_seq_len={config.max_seq_len} vocab_size={config.vocab_size}"
    )


def main():
    p = argparse.ArgumentParser(description="Export HermitLM checkpoint to ONNX for the web UI")
    p.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--output-dir", default="web")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--probe", default="checkpoints/decision_probe.pt")
    p.add_argument("--name", default="model", help="Output base name, e.g. model-legacy")
    args = p.parse_args()

    export_onnx(args.checkpoint, args.tokenizer, args.output_dir, args.opset, args.probe, args.name)


if __name__ == "__main__":
    main()
