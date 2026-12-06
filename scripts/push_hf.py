"""Push checkpoint + ONNX + tokenizer to Hugging Face Hub."""
import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

MODEL_CARD = """---
license: mit
language: en
tags:
- tiny-llm
- pytorch
- onnx
- roleplay
base_model: none
---

# hermitlm-8M

A ~8.29M parameter causal transformer that talks like a tiny crab in an aquatic world.

Architecture: 6 layers, hidden dim 320, 8 heads, SwiGLU FFN 800, **RoPE** (rotary Q/K, no learned
position table), LayerNorm, weight-tied LM head. 8,286,726 unique parameters, vocab 3,766 BPE,
max sequence 512. See `config.json`.

Training: SFT for 27,200 steps (of a 32,000-step schedule; stopped after eval plateaued) on
104,200 examples — balanced templates plus ~4,200 hand-written natural paraphrases, with
`[mode crab]` persona-prefixed variants. The shipped checkpoint is the SFT model; PPO/DPO are
optional stages in the repo.

Eval: perplexity 1.931, persona reward ~0.46 (sampling varies). On generated eval rows the
7-way probe scores 0.9988 and the 21-way head 0.9945. On 126 hand-written held-out messages the
7-way probe scores 0.5303 and the 21-way head 0.3939 — the honest generalization gap. The
tool-routing probe scores 0.7500 on 80 hand-authored queries.

Fine-tuning: LoRA (800 steps) and QLoRA (400 steps) each trained 253,440 adapter parameters on top
of the frozen base on the Intel Arc XPU. Eval loss went 0.6608 → 0.6594 (LoRA, step 700) and
0.6610 → 0.6599 (QLoRA, step 300). QLoRA keeps the frozen base in NF4-style 4-bit form (~7.2 MB).
Adapters are separate files; the base checkpoint and probes are unchanged.

## Shipped variants

All ten share the 3,766-token vocabulary. `legacy` uses learned positions; the others use RoPE.
`lora`/`qlora` add adapters, `ppo` uses a reward scorecard, `dpo` uses preference pairs, and the
compound names apply both.

| Variant | Parameters | Eval loss | Files |
|---|---:|---:|---|
| legacy | 8,450,566 | 0.6601 | `legacy/best_model.pt` |
| rope | 8,286,726 | 0.6608 | `best_model.pt` |
| lora | 8,286,726 | 0.6594 | `lora_adapter.pt`, `lora_merged_model.pt` |
| qlora | 8,286,726 | 0.6599 | `qlora_adapter.pt`, `qlora_merged_model.pt` |
| ppo / dpo | 8,286,726 | see benchmark table | `ppo_final.pt`, `dpo_final.pt` |
| lora_ppo / lora_dpo | 8,286,726 | see benchmark table | `lora_ppo_final.pt`, `lora_dpo_final.pt` |
| qlora_ppo / qlora_dpo | 8,286,726 | see benchmark table | `qlora_ppo_final.pt`, `qlora_dpo_final.pt` |
| encoder-decoder | 12,293,768 | see benchmark table | `encoder_decoder.pt`, `model-encoder_decoder-*.quant.onnx` |

## Files

- `best_model.pt`: PyTorch checkpoint (model_state_dict + config)
- `lora_adapter.pt`: LoRA adapter (rank 8, alpha 16) for the frozen base
- `qlora_adapter.pt`: QLoRA adapter (NF4-style 4-bit base, same rank 8)
- `lora_merged_model.pt`, `qlora_merged_model.pt`: adapters folded into copies for export
- `lora_decision_probe.pt`, `qlora_decision_probe.pt`: probes fitted for those variants
- `legacy/`: pre-RoPE checkpoint, config and probes
- `model-legacy.quant.onnx`, `model-lora.quant.onnx`, `model-qlora.quant.onnx`: browser variants
- `probe-legacy.json`, `probe-lora.json`, `probe-qlora.json`: their decision heads
- `config.json`: model and training config
- `tokenizer.json`: byte-level BPE tokenizer
- `model.onnx`: full-precision ONNX export for the browser UI
- `model.quant.onnx`: uint8 quantized ONNX (~9.9 MB)
- `decision_probe.pt`: 7-way intent probe on frozen features
- `decision_tool_probe.pt`: 4-way tool-routing probe (math/web/faq/chat)

## Use

```python
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
import torch
from hermitlm.training.model import HermitLM
from hermitlm.config import HermitConfig

repo = snapshot_download("darshi1337/hermitlm-8M")
ckpt = torch.load(f"{repo}/best_model.pt", map_location="cpu", weights_only=True)
config = HermitConfig(**ckpt["config"])
model = HermitLM(config)
model.load_state_dict(ckpt["model_state_dict"])
tokenizer = Tokenizer.from_file(f"{repo}/tokenizer.json")

# Optional: apply the published LoRA adapter
from hermitlm.training.lora import load_adapter
load_adapter(model, f"{repo}/lora_adapter.pt")
```

Browser chat uses `model.quant.onnx` (RoPE base) by default, or one of the three variant ONNX graphs listed above; the Python adapters are applied through `load_adapter`.
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    p.add_argument("--config", default="checkpoints/config.json")
    p.add_argument("--onnx", default="web/model.onnx")
    p.add_argument("--quant-onnx", default="web/model.quant.onnx")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--probe", default="checkpoints/decision_probe.pt")
    p.add_argument("--tool-probe", default="checkpoints/decision_tool_probe.pt")
    p.add_argument("--adapter", default="checkpoints/lora_adapter.pt")
    p.add_argument("--qlora-adapter", default="checkpoints/qlora_adapter.pt")
    p.add_argument("--lora-probe", default="checkpoints/lora_decision_probe.pt")
    p.add_argument("--lora-tool-probe", default="checkpoints/lora_decision_tool_probe.pt")
    p.add_argument("--qlora-probe", default="checkpoints/qlora_decision_probe.pt")
    p.add_argument("--qlora-tool-probe", default="checkpoints/qlora_decision_tool_probe.pt")
    p.add_argument("--lora-merged", default="checkpoints/lora_merged_model.pt")
    p.add_argument("--qlora-merged", default="checkpoints/qlora_merged_model.pt")
    p.add_argument("--legacy-dir", default="checkpoints/legacy_absolute")
    p.add_argument("--private", action="store_true")
    p.add_argument("--commit-message", default="Upload HermitLM 8M")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    from huggingface_hub import HfApi

    files = {
        a.checkpoint: "best_model.pt",
        a.config: "config.json",
        a.tokenizer: "tokenizer.json",
        a.onnx: "model.onnx",
        a.quant_onnx: "model.quant.onnx",
        a.probe: "decision_probe.pt",
        a.tool_probe: "decision_tool_probe.pt",
        a.adapter: "lora_adapter.pt",
        a.qlora_adapter: "qlora_adapter.pt",
        a.lora_probe: "lora_decision_probe.pt",
        a.lora_tool_probe: "lora_decision_tool_probe.pt",
        a.qlora_probe: "qlora_decision_probe.pt",
        a.qlora_tool_probe: "qlora_decision_tool_probe.pt",
        a.lora_merged: "lora_merged_model.pt",
        a.qlora_merged: "qlora_merged_model.pt",
        os.path.join(a.legacy_dir, "best_model.pt"): "legacy/best_model.pt",
        os.path.join(a.legacy_dir, "config.json"): "legacy/config.json",
        os.path.join(a.legacy_dir, "decision_probe.pt"): "legacy/decision_probe.pt",
        os.path.join(a.legacy_dir, "decision_tool_probe.pt"): "legacy/decision_tool_probe.pt",
        "web/model-legacy.quant.onnx": "model-legacy.quant.onnx",
        "web/model-lora.quant.onnx": "model-lora.quant.onnx",
        "web/model-qlora.quant.onnx": "model-qlora.quant.onnx",
        "web/probe-legacy.json": "probe-legacy.json",
        "web/probe-lora.json": "probe-lora.json",
        "web/probe-qlora.json": "probe-qlora.json",
        "checkpoints/encoder_decoder.pt": "encoder_decoder.pt",
        "web/model-encoder_decoder-encoder.quant.onnx": "model-encoder_decoder-encoder.quant.onnx",
        "web/model-encoder_decoder-decoder.quant.onnx": "model-encoder_decoder-decoder.quant.onnx",
    }
    for variant in ("ppo", "dpo", "lora_ppo", "lora_dpo", "qlora_ppo", "qlora_dpo"):
        files[f"checkpoints/{variant}_final.pt"] = f"{variant}_final.pt"
        files[f"checkpoints/{variant}_decision_probe.pt"] = f"{variant}_decision_probe.pt"
        files[f"checkpoints/{variant}_decision_tool_probe.pt"] = f"{variant}_decision_tool_probe.pt"
        files[f"web/model-{variant}.quant.onnx"] = f"model-{variant}.quant.onnx"
        files[f"web/probe-{variant}.json"] = f"probe-{variant}.json"

    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        print("Missing files:", ", ".join(missing))
        sys.exit(1)

    if a.dry_run:
        print("Dry run OK. Files ready:")
        for src, dest in files.items():
            print(f"  {src} -> {dest} ({os.path.getsize(src)} bytes)")
        print("  <generated> -> README.md (model card)")
        return

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(a.repo, exist_ok=True, private=a.private, repo_type="model")
    for src, dest in files.items():
        api.upload_file(
            path_or_fileobj=src,
            path_in_repo=dest,
            repo_id=a.repo,
            repo_type="model",
            commit_message=a.commit_message,
        )
    api.upload_file(
        path_or_fileobj=MODEL_CARD.encode(),
        path_in_repo="README.md",
        repo_id=a.repo,
        repo_type="model",
        commit_message=a.commit_message,
    )
    print(f"Pushed to {a.repo}")


if __name__ == "__main__":
    main()
