<h1 align="center">HermitLM</h1>

<p align="center">
  <a href="https://huggingface.co/datasets/darshi1337/hermitlm-100k-generic">
    <img alt="Dataset" src="https://img.shields.io/badge/Dataset-hermitlm--100k-4b5563">
  </a>
  <a href="https://huggingface.co/darshi1337/hermitlm-8M">
    <img alt="Model" src="https://img.shields.io/badge/Model-hermitlm--8M-b65f36">
  </a>
  <img alt="License" src="https://img.shields.io/badge/License-MIT-3fa34d">
  <a href="https://hub.xerj.org/contributors/darshi1337">
    <img alt="XERJ Corpus Hub contributor" src="https://hub.xerj.org/contributors/darshi1337/badge.svg">
  </a>
</p>

<p align="center">
  <img alt="HermitLM" src="assets/hermit_1.png">
</p>

<p align="center">
  <a href="assets/video.mp4">
    <img alt="Try Demo" src="https://img.shields.io/badge/TRY%20DEMO-VIDEO-56f5c6">
  </a>
</p>

A ~8.29M parameter causal transformer with RoPE that talks like a tiny crab in an aquatic world, chattable entirely in your browser.

[Model on Hugging Face](https://huggingface.co/darshi1337/hermitlm-8M) · [Training dataset](https://huggingface.co/datasets/darshi1337/hermitlm-100k-generic)

## Shipped models

All four variants share the 3,766-token BPE vocabulary and 512-token window. Eval loss is measured on `data/eval.jsonl` at the checkpoint's own best step.

| Model | Position scheme | Parameters | Eval loss | Artifacts | Where shipped |
|---|---|---:|---:|---|---|
| **Legacy** | Learned `pos_emb` (512×320) | 8,450,566 | 0.6601 | `checkpoints/legacy_absolute/best_model.pt` + probes | Browser option "legacy · absolute positions" |
| **RoPE base** | Rotary Q/K, no learned table | 8,286,726 | 0.6608 | `checkpoints/best_model.pt` + probes | Browser default; Hugging Face |
| **RoPE + LoRA** | RoPE + rank-8 low-rank adapters | 8,286,726 (merged) | 0.6594 | `checkpoints/lora_adapter.pt` (253,440 trainable) + `lora_merged_model.pt` + probes | Browser option; Hugging Face adapter |
| **RoPE + QLoRA** | RoPE + NF4-style 4-bit frozen base | 8,286,726 (merged) | 0.6599 | `checkpoints/qlora_adapter.pt` (253,440 trainable; ~7.2 MB quantized base) + `qlora_merged_model.pt` + probes | Browser option; Hugging Face adapter |

The browser exports a quantized ONNX graph and a separately fitted intent/tool probe for each variant; switching models reloads both. PPO/DPO checkpoints are optional demos and are not shipped.

### Benchmarks

Measured with `lm-evaluation-harness` 0.4.13 through the HermitLM adapter in `scripts/bench_lm_eval.py` (200 samples per task, CPU, `pip install -r requirements-bench.txt`), and with onnxruntime CPU timing in `scripts/bench_speed.py` (11-token prompt, 32 greedy tokens).

| Model | ARC-easy | HellaSwag | PIQA | WinoGrande | Mean | Load | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy | 0.300 | 0.285 | 0.485 | 0.510 | **0.395** | 0.101 s | **595** |
| RoPE base | 0.280 | 0.285 | 0.510 | 0.470 | 0.386 | 0.085 s | 534 |
| RoPE + LoRA | 0.285 | 0.280 | **0.515** | 0.470 | 0.388 | 0.087 s | 454 |
| RoPE + QLoRA | 0.270 | **0.295** | 0.510 | 0.470 | 0.386 | 0.097 s | 530 |

All four are near chance on general tasks — expected for an 8M model trained on narrow crab chat. Standard error is about ±0.03 per task, so the quality differences are within noise; the legacy checkpoint's slightly higher mean is not a reliable win. Speed differences are also small. Raw reports: `eval_out/lm_eval_benchmarks.json` and `eval_out/speed_benchmarks.json`.

## Documentation

The README is an index. Each topic has its own file:

| # | Topic | File |
|---|---|---|
| 01 | Introduction, transcript and how it works | [docs/01-introduction.md](docs/01-introduction.md) |
| 02 | Architecture and parameter count | [docs/02-architecture.md](docs/02-architecture.md) |
| 03 | Features | [docs/03-features.md](docs/03-features.md) |
| 04 | Training (SFT, PPO, DPO) | [docs/04-training.md](docs/04-training.md) |
| 05 | Evaluation | [docs/05-eval.md](docs/05-eval.md) |
| 06 | Tool router | [docs/06-tools.md](docs/06-tools.md) |
| 07 | Decision model and metrics | [docs/07-decision-model.md](docs/07-decision-model.md) |
| 08 | Calibration toolkit | [docs/08-calibration.md](docs/08-calibration.md) |
| 09 | Tool routing details | [docs/09-tool-routing.md](docs/09-tool-routing.md) |
| 10 | Reply quality and analytics | [docs/10-reply-quality.md](docs/10-reply-quality.md) |
| 11 | HTTP API | [docs/11-api.md](docs/11-api.md) |
| 12 | Browser website | [docs/12-website.md](docs/12-website.md) |
| 13 | Hugging Face repos | [docs/13-hugging-face.md](docs/13-hugging-face.md) |
| 14 | Development and tests | [docs/14-development.md](docs/14-development.md) |
| 15 | License | [docs/15-license.md](docs/15-license.md) |

## Quick links

- [22-chapter textbook](chapters/README.md), starting with [the overview](chapters/00_overview.md).
- [Fine-tuning chapters 12–15](chapters/12_what_is_finetuning.md) — LoRA, QLoRA, data prep and DPO.
- [Formula and hyperparameter sheet](chapters/18_glossary_math.md).
- [Calibration work status](docs/calibration-improvements.md).
- [Pre-deploy diagnostics](docs/14-development.md) — `python -m hermitlm.tools.check`.
