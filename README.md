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

All ten variants share the 3,766-token BPE vocabulary and 512-token window. PPO variants used 20 CPU iterations; DPO variants used 200 steps. All have their own fitted intent/tool probes and quantized ONNX graph.

| Model | Family | lm-eval mean | Decode tok/s | Artifact | Where shipped |
|---|---|---:|---:|---|---|
| **Legacy** | learned positions | **0.395** | **652** | `checkpoints/legacy_absolute/best_model.pt` | Browser + HF |
| **RoPE base** | rotary Q/K | 0.386 | 471 | `checkpoints/best_model.pt` | Browser default + HF |
| **RoPE + LoRA** | rank-8 adapter | 0.388 | 500 | `checkpoints/lora_adapter.pt`, `lora_merged_model.pt` | Browser + HF |
| **RoPE + QLoRA** | NF4-style 4-bit base | 0.386 | 489 | `checkpoints/qlora_adapter.pt`, `qlora_merged_model.pt` | Browser + HF |
| **RoPE + PPO** | scorecard preference | 0.391 | 445 | `checkpoints/ppo_final.pt` | Browser + HF |
| **RoPE + DPO** | preference pairs | 0.393 | 501 | `checkpoints/dpo_final.pt` | Browser + HF |
| **LoRA + PPO** | adapter + scorecard | 0.386 | 472 | `checkpoints/lora_ppo_final.pt` | Browser + HF |
| **LoRA + DPO** | adapter + pairs | 0.383 | 208 | `checkpoints/lora_dpo_final.pt` | Browser + HF |
| **QLoRA + PPO** | 4-bit + scorecard | 0.385 | 453 | `checkpoints/qlora_ppo_final.pt` | Browser + HF |
| **QLoRA + DPO** | 4-bit + pairs | 0.389 | 283 | `checkpoints/qlora_dpo_final.pt` | Browser + HF |
| **Encoder-decoder** | paired seq2seq | 0.374 | 200 | `checkpoints/encoder_decoder.pt` | Python only |

A separate `checkpoints/encoder_decoder.pt` (12,293,768 params) is trained for paired source→target tasks; it is not part of the browser switcher. Its eval loss fell 8.2923 → 0.7846 over 2,000 XPU steps.

### Benchmarks

Measured with `lm-evaluation-harness` 0.4.13 through `scripts/bench_lm_eval.py` (ARC-easy, HellaSwag, PIQA, WinoGrande; 200 samples/task; CPU) and onnxruntime CPU timing via `scripts/bench_speed.py` (11-token prompt, 32 greedy tokens). Install the optional dependency with `pip install -r requirements-bench.txt`.

![lm-eval accuracy across all eleven models](assets/benchmark-quality.png)

![ONNX load time and decode throughput](assets/benchmark-speed.png)

All eleven sit near chance on general tasks — expected for an 8M decoder-only model trained on narrow crab chat; the encoder-decoder scores by reading context as its source and continuation as its target. Per-task standard error is about ±0.03, so quality differences are within noise; the legacy checkpoint's slightly higher mean is not a reliable win. Raw reports: `eval_out/lm_eval_benchmarks.json` and `eval_out/speed_benchmarks.json`.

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
| 16 | Encoder-decoder architecture and training | [docs/16-encoder-decoder.md](docs/16-encoder-decoder.md) |

## Quick links

- [23-chapter textbook](chapters/README.md), starting with [the overview](chapters/00_overview.md).
- [Fine-tuning chapters 13–16](chapters/13_what_is_finetuning.md) — LoRA, QLoRA, data prep and DPO.
- [Formula and hyperparameter sheet](chapters/19_glossary_math.md).
- [Encoder-decoder chapter](chapters/08_encoder_decoder.md) — trained checkpoint, benchmark and training command.
- [Calibration work status](docs/calibration-improvements.md).
- [Pre-deploy diagnostics](docs/14-development.md) — `python -m hermitlm.tools.check`.
