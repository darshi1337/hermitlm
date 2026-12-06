# 📖 HermitLM From Scratch

> *A guide to the tiny crab model that lives in this repository. Built from the actual code, with every number traced back to a file.*

This is a chapter set that explains **how HermitLM is built, trained, tuned, exported and evaluated**. It follows the same four-step pattern as [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt):

| Step | Format | Purpose |
|---|---|---|
| 1️⃣ **Analogy** | Plain language | Build a picture before the math |
| 2️⃣ **Worked example** | Real numbers from this repo | See each calculation |
| 3️⃣ **Annotated code** | Short quotes with `file:line` | Read the real implementation |
| 4️⃣ **Diagram** | Mermaid | Watch data move through the system |

Every chapter ends with a **Math and calculations** section. Chapter 19 collects every formula into one sheet. Chapters 13–16 cover fine-tuning: data, LoRA/QLoRA, full training and preference tuning.

For shorter topic summaries, see the split [README index](../README.md) and the files under `docs/`.

---

## Chapters

| Chapter | What it explains |
|---|---|
| **[0: Overview](00_overview.md)** | What HermitLM is, the whole pipeline, the 8.29M parameter model |
| **[1: Setup and repository map](01_setup.md)** | Install, hardware, data files, checkpoints, retrain scripts |
| **[2: Tokenization](02_tokenization.md)** | Byte-level BPE, special tokens, a real prompt turned into IDs |
| **[3: Embeddings and positions](03_embeddings.md)** | Token vectors, weight tying, parameter math |
| **[4: Positional encoding and RoPE](04_positional_encoding.md)** | Rotary Q/K and why attention becomes relative |
| **[5: Attention](05_attention.md)** | Q, K, V, scaling by √40, causal mask, a hand-computed head |
| **[6: The transformer block](06_transformer_block.md)** | Pre-norm LayerNorm, residuals, SwiGLU, dropout |
| **[7: The complete model](07_gpt_model.md)** | The forward pass, logits, loss, and the full parameter count |
| **[8: Encoder-decoder architecture](08_encoder_decoder.md)** | Two stacks, cross-attention, paired data and the training command |
| **[9: Data and training](09_training.md)** | 95,000 rows, masked cross-entropy, AdamW, warmup + cosine, checkpoints |
| **[10: Generation](10_generation.md)** | Temperature, top-k, top-p, stop tokens, best-of-N, streaming |
| **[11: Tools and routing](11_tools.md)** | Function tags, keywords, probe routing, confusion escalation |
| **[12: The decision model](12_decision_model.md)** | Frozen hidden states, linear heads, calibration, metrics, 7 and 21 intents |
| **[13: What is fine-tuning?](13_what_is_finetuning.md)** | Full, LoRA, QLoRA, and prompt vs fine-tune |
| **[14: Data preparation](14_data_preparation.md)** | Chat templates, token IDs, right padding, masked loss |
| **[15: LoRA and QLoRA](15_lora_explained.md)** | Low-rank updates, merge, 4-bit bases, memory math |
| **[16: Full fine-tuning and preference tuning](16_full_finetune.md)** | AdamW, cosine decay, PPO scorecard, DPO loss |
| **[17: Export and the browser](17_export_browser.md)** | ONNX, uint8 quantization, onnxruntime-web, SHA-256 cache keys |
| **[18: Evaluation](18_evaluation.md)** | Perplexity, persona reward, tool triggers, ECE, bootstrap intervals |
| **[19: Glossary and formula sheet](19_glossary_math.md)** | Every formula, hyperparameter, file and caveat in one place |

> Start at chapter 0 and read in order. Each chapter uses the vocabulary of the ones before it.

---

## The one-paragraph version

A user message becomes token IDs (chapter 2). Each ID becomes a 320-number vector (chapter 3); RoPE rotates queries and keys by seat index inside attention (chapter 4). Six blocks of attention and SwiGLU mix those vectors (chapters 5–6). The last position produces 3,766 logits, and sampling picks one token at a time (chapter 10). In parallel, a frozen block-6 hidden state feeds tiny linear heads that classify intent and route tools (chapters 11–12). The whole 8.29M-parameter model is exported to ONNX, quantized from 38.2 MB to 9.9 MB, and runs in the browser (chapter 17). A LoRA fine-tune trains only 253,440 extra numbers on top of the frozen base (chapters 13–16).

---

## Numbers used throughout

| Quantity | Value | Source |
|---|---|---|
| Unique parameters | 8,286,726 | `hermitlm/training/model.py:257-258`, `docs/02-architecture.md:1-38` |
| Transformer blocks | 6 | `checkpoints/config.json:6` |
| Hidden size | 320 | `checkpoints/config.json:5` |
| Attention heads | 8, 40 dimensions each | `checkpoints/config.json:7`, `model.py:13` |
| Feed-forward hidden size | 800 | `checkpoints/config.json:8` |
| Vocabulary | 3,766 tokens | `data/tokenizer.json` |
| Maximum sequence | 512 tokens | `checkpoints/config.json:4` |
| Training rows | 95,000 train / 5,000 eval | `data/train.jsonl`, `data/eval.jsonl` |
| Best checkpoint | step 27,200, eval loss 0.6608 | `checkpoints/best_model.pt` |
| Web artifact | 9.9 MB quantized / 38.2 MB fp32 per variant | `web/model-*.quant.onnx` (ten variants) |
| Fine-tuning finals | 10 shipped variants | `checkpoints/*_final.pt`, adapters, probes |
| LoRA parameters | 253,440 (`r = 8`) | `hermitlm/training/lora.py`, `hermitlm/training/train_lora.py` |
| LoRA adapter | `checkpoints/lora_adapter.pt` | Base checkpoint and probes stay untouched |
| QLoRA adapter | `checkpoints/qlora_adapter.pt` | NF4-style 4-bit base, same 253,440 adapters |
| QLoRA adapter | `checkpoints/qlora_adapter.pt` | NF4-style 4-bit base, same 253,440 adapters |

---

*Nothing in these chapters is hypothetical. When the code and the README disagree, the chapter says so and uses the file on disk.*
