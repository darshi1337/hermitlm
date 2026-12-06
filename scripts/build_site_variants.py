"""Export all three browser model variants and their probe artifacts."""

import argparse
import subprocess
import sys
from pathlib import Path

VARIANTS = (
    ("legacy", "checkpoints/legacy_absolute/best_model.pt", "checkpoints/legacy_absolute/decision_probe.pt"),
    ("rope", "checkpoints/best_model.pt", "checkpoints/decision_probe.pt"),
    ("lora", "checkpoints/lora_merged_model.pt", "checkpoints/lora_decision_probe.pt"),
    ("qlora", "checkpoints/qlora_merged_model.pt", "checkpoints/qlora_decision_probe.pt"),
    ("ppo", "checkpoints/ppo_final.pt", "checkpoints/ppo_decision_probe.pt"),
    ("dpo", "checkpoints/dpo_final.pt", "checkpoints/dpo_decision_probe.pt"),
    ("lora_ppo", "checkpoints/lora_ppo_final.pt", "checkpoints/lora_ppo_decision_probe.pt"),
    ("lora_dpo", "checkpoints/lora_dpo_final.pt", "checkpoints/lora_dpo_decision_probe.pt"),
    ("qlora_ppo", "checkpoints/qlora_ppo_final.pt", "checkpoints/qlora_ppo_decision_probe.pt"),
    ("qlora_dpo", "checkpoints/qlora_dpo_final.pt", "checkpoints/qlora_dpo_decision_probe.pt"),
)


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="web")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    run([sys.executable, "scripts/merge_lora_checkpoint.py"])
    run([
        sys.executable, "scripts/merge_lora_checkpoint.py",
        "--adapter", "checkpoints/qlora_adapter.pt",
        "--out", "checkpoints/qlora_merged_model.pt",
    ])

    for name, checkpoint, probe in VARIANTS:
        fp32 = out / f"model-{name}.onnx"
        quant = out / f"model-{name}.quant.onnx"
        run([
            sys.executable, "scripts/export_onnx.py",
            "--checkpoint", checkpoint,
            "--probe", probe,
            "--output-dir", str(out),
            "--name", f"model-{name}",
        ])
        run([
            sys.executable, "scripts/quantize_onnx.py",
            "--input", str(fp32),
            "--output", str(quant),
        ])
        run([
            sys.executable, "scripts/export_probe.py",
            "--probe", probe,
            "--output", str(out / f"probe-{name}.json"),
        ])

    run([
        sys.executable, "scripts/export_encoder_decoder_onnx.py",
        "--checkpoint", "checkpoints/encoder_decoder.pt",
        "--output-dir", str(out),
    ])
    for part in ("encoder", "decoder"):
        run([
            sys.executable, "scripts/quantize_onnx.py",
            "--input", str(out / f"model-encoder_decoder-{part}.onnx"),
            "--output", str(out / f"model-encoder_decoder-{part}.quant.onnx"),
        ])

    run([sys.executable, "scripts/write_asset_manifest.py", "--output-dir", str(out)])
    print("Site variants ready.")


if __name__ == "__main__":
    main()
