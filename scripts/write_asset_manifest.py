"""Write a small asset manifest so the browser cache can be invalidated.

The client-cache key includes the quantized model hash from this file. A new
deploy with new weights therefore never serves stale cached weights paired
with a fresh probe/tokenizer.
"""
import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(output_dir: str = "web") -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = [
        "model.quant.onnx", "probe.json", "tokenizer.json",
        "model-legacy.quant.onnx", "model-rope.quant.onnx", "model-lora.quant.onnx",
        "model-qlora.quant.onnx",
        "model-ppo.quant.onnx", "model-dpo.quant.onnx",
        "model-lora_ppo.quant.onnx", "model-lora_dpo.quant.onnx",
        "model-qlora_ppo.quant.onnx", "model-qlora_dpo.quant.onnx",
        "probe-legacy.json", "probe-rope.json", "probe-lora.json", "probe-qlora.json",
        "probe-ppo.json", "probe-dpo.json", "probe-lora_ppo.json", "probe-lora_dpo.json",
        "probe-qlora_ppo.json", "probe-qlora_dpo.json",
        "model-encoder_decoder-encoder.quant.onnx", "model-encoder_decoder-decoder.quant.onnx",
    ]
    manifest = {
        name: {"sha256": _sha256(out / name), "bytes": (out / name).stat().st_size}
        for name in files
        if (out / name).exists()
    }
    path = out / "asset-manifest.json"
    path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {path} ({len(manifest)} assets)")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="web")
    write_manifest(parser.parse_args().output_dir)
