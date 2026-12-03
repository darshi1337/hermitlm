# Hugging Face

Model repo: `darshi1337/hermitlm-8M`. Dataset repo: `darshi1337/hermitlm-100k-generic`.

The model repo holds all four shipped variants: `best_model.pt` (RoPE base), `lora_adapter.pt`,
`qlora_adapter.pt`, `lora_merged_model.pt`, `qlora_merged_model.pt`, the associated intent/tool
probes, `legacy/` (pre-RoPE checkpoint and probes), the browser ONNX variants
(`model-legacy.quant.onnx`, `model-rope.quant.onnx`, `model-lora.quant.onnx`,
`model-qlora.quant.onnx`) and their `probe-*.json` heads, plus `config.json`, `tokenizer.json`,
`model.onnx`, `model.quant.onnx`, `README.md` (model card) and `.gitattributes`. The dataset repo
includes `train.jsonl`, `eval.jsonl`, their OpenAI-format variants, `tool_train.jsonl`,
`tool_eval.jsonl`, `human_eval.jsonl`, and the matching tokenizer.

Download a published repo:

```python
from huggingface_hub import snapshot_download
repo = snapshot_download("darshi1337/hermitlm-8M")
```

Upload a new build (maintainers only; both scripts read `HF_TOKEN` from `.env` or `hf auth login`):

```bash
python scripts/push_hf.py --repo darshi1337/hermitlm-8M --dry-run
python scripts/push_hf.py --repo darshi1337/hermitlm-8M
python scripts/push_hf_dataset.py --repo darshi1337/hermitlm-100k-generic --dry-run
python scripts/push_hf_dataset.py --repo darshi1337/hermitlm-100k-generic
```

Status on 2026-12-03: all four model variants and their probes are synced to both repos. The model
card compares legacy, RoPE, LoRA and QLoRA with parameters, eval loss and artifact names. The
dataset repo still carries the 104k balanced corpus.
