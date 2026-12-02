# Chapter 0 — What Even Is HermitLM?

> *"A tiny crab reads your message, checks what you probably mean, then guesses the next word until it has a reply."*

---

## The 5-year-old analogy

Imagine a crab that has read thousands of conversations about aquariums, sand, kelp and being a crab. You say **"hello crab"**. The crab does three things:

1. It cuts your words into small pieces and turns them into numbers.
2. It reads the numbers over and over, asking each word *"which earlier words matter for the next one?"*
3. It guesses the next word, writes it down, and repeats until it decides to stop.

Sometimes the crab does not know a fact. Then it raises a claw and asks a helper: a math tool, a search tool, or a FAQ table. A tiny second brain — the **decision model** — decides which helper to call.

| Concept | In this repo |
|---|---|
| The crab's memory | 8,286,726 numbers called **parameters** |
| Reading a conversation | **6 transformer blocks** over at most **512 tokens** |
| Words it knows | A **byte-level BPE vocabulary of 3,766 tokens** |
| Asking which words matter | **Attention** with 8 heads of 40 dimensions |
| The tiny second brain | **Probe heads** on a frozen block-6 hidden state |
| The helpers | **FAQ, Wolfram math, and web search** |
| Where it lives | Fully in your browser as a **9.9 MB ONNX file** |

```mermaid
flowchart TD
    A["User: 'hello crab'"] --> B["Tokenizer: IDs 1,81,53,528,170,2,53,1,82,53"]
    B --> C["Token embeddings (320 dims)"]
    C --> D["6 blocks: attention + SwiGLU"]
    D --> E["Final hidden state (320 dims)"]
    D --> F["Logits: 3,766 scores"]
    E --> G["Probe heads: intent + confused + tool"]
    F --> H["Temperature + top-k sample"]
    G --> I["Router: tool or chat"]
    I -->|"tool"| J["FAQ / Wolfram / web search"]
    I -->|"chat"| H
    H --> K["Reply: 'oh. it's you...'"]
```

---

## One token at a time

A language model does not answer in whole sentences. It answers one token at a time. Given a prompt, it predicts the next token. It adds that token to the prompt and predicts again. After 80 steps, a short crab reply appears.

The same rule drives training. During training, the model sees a prompt and the correct next token. The loss measures how much probability it gave that token. During chat, the runtime samples instead of reading a label.

Training and chat share one objective: next-token prediction. They differ in one way. Training knows the answer. Chat must choose one.

---

## What you will build

This textbook follows the code as it exists in the repository today.

| Component | Chapter | What you understand |
|---|---|---|
| Byte-level BPE tokenizer | [2](02_tokenization.md) | How text becomes IDs 0–3,765 |
| Token embeddings | [3](03_embeddings.md) | One 320-vector per token ID |
| Rotary positions and RoPE | [4](04_positional_encoding.md) | Why attention rotates Q and K by seat index |
| Causal self-attention | [5](05_attention.md) | Why the score is divided by √40 |
| Pre-norm block with SwiGLU | [6](06_transformer_block.md) | Why the residual path is a "gradient highway" |
| Full `HermitLM` | [7](07_gpt_model.md) | Where all 8,286,726 parameters live |
| Training loop | [8](08_training.md) | Masked cross-entropy, AdamW, warmup and cosine decay |
| Generation | [9](09_generation.md) | Temperature, top-k, top-p and stop tokens |
| Tool router | [10](10_tools.md) | Tags, keywords, probes and escalation |
| Decision model | [11](11_decision_model.md) | Linear heads, Platt targets, temperature, ECE |
| Fine-tuning basics | [12](12_what_is_finetuning.md) | Full, LoRA and QLoRA compared |
| Fine-tuning data | [13](13_data_preparation.md) | Chat templates, padding and masked loss |
| LoRA internals | [14](14_lora_explained.md) | Low-rank updates, scaling and merge |
| QLoRA | [15](15_qlora_explained.md) | 4-bit bases and memory math |
| Full fine-tuning | [16](16_full_finetune.md) | When to move every parameter |
| PPO and DPO | [17](17_rlhf.md) | Persona reward, clipped objectives, preference pairs |
| DPO | [18](18_dpo_explained.md) | Preference pairs without RL |
| Prompt vs fine-tune | [19](19_prompt_vs_finetune.md) | Choosing the cheapest fix |
| ONNX and quantization | [20](20_export_browser.md) | 38.2 MB → 9.9 MB and browser inference |
| Evaluation | [21](21_evaluation.md) | Perplexity 1.931, reward, calibration metrics |
| Glossary and formulas | [22](22_glossary_math.md) | Every formula in one sheet |

---

## The architecture in one table

From `docs/02-architecture.md:1-37` and `checkpoints/config.json`:

| Field | Value |
|---|---|
| Parameters | **8,286,726** unique (9,491,846 in the raw checkpoint file) |
| Layers | 6 transformer blocks |
| Hidden dim (`d_model`) | 320 |
| Attention heads | 8 (40 dims per head) |
| Feed-forward | 800 hidden, SwiGLU with SiLU |
| Vocabulary | 3,766 byte-level BPE tokens |
| Maximum sequence | 512 tokens |
| Normalization | LayerNorm, pre-norm residual blocks |
| Position | RoPE (rotary Q/K, no learned table) |
| LM head | Weight-tied with the token embedding |
| Dropout | 0.1 during SFT, 0.0 during PPO/DPO |
| Web artifact | uint8 dynamic quantization, 9,882,076 bytes |

### Why the checkpoint has more parameters

`lm_head.weight` is the same tensor as `tok_emb.weight` (`hermitlm/training/model.py:137-140`):

```python
137:        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
138:
139:        # weight tying
140:        self.lm_head.weight = self.tok_emb.weight
```

The raw `state_dict` stores that matrix twice. `param_count()` counts unique tensors, so it reports 8,286,726 and the raw sum is 9,491,846. The difference is exactly `3,766 × 320 = 1,205,120`.

Chapter 7 derives the full count, term by term.

---

## What makes this model "tiny"

A modern 8-billion-parameter model stores about 1,000 times more numbers. HermitLM fits in a browser tab because:

- the hidden size is 320, not 4,096 or more
- there are 6 blocks, not 32 or 80
- the vocabulary is 3,766, not 100,000+
- the published artifact is quantized to 8-bit integers

The same operations run at every scale. That is why this model is a good place to learn them.

---

## Two paths through the model

HermitLM is not only a text generator. It has a second, cheap path:

```mermaid
flowchart LR
    A["Prompt IDs"] --> B["HermitLM forward"]
    B --> C["logits"]
    B --> D["hidden state at last token"]
    C --> E["sample reply"]
    D --> F["head7: 7 intents"]
    D --> G["head_bin: confused?"]
    D --> H["head21: 21 fine intents"]
    D --> I["tool head: math/web/faq/chat"]
    F --> J["persona + clarify gate"]
    G --> K["escalate to web search"]
    I --> L["tool dispatch"]
```

The ONNX export wraps the model so that **one forward pass returns both `logits` and `last_hidden`** (`hermitlm/training/model.py:216-233`). The browser uses the hidden state for classification without downloading a second model.

---

## The shipped data at a glance

| File | Rows | Meaning |
|---|---|---|
| `data/train.jsonl` | 95,000 | crab conversations for SFT |
| `data/eval.jsonl` | 5,000 | held-out conversations |
| `data/human_eval.jsonl` | 126 | 21 fine types × 6 hand-written messages |
| `data/tool_train.jsonl` | 5,038 | tool-routing training data |
| `data/tool_eval.jsonl` | 80 | 20 rows per tool class |

Every SFT row has three keys: `input`, `output`, and `type`. The `type` is one of 21 fine labels such as `greeting`, `food`, `temp_cold`, `breathing`, or `confused`. Chapter 11 maps those 21 labels to 7 coarse intents.

---

## How to read a chapter

When you meet a formula, you will find it in three places:

1. a sentence that says what it is for
2. a worked example with numbers from this repository
3. the exact code lines that implement it

If the math feels heavy, read the worked example first. If the code feels dense, go back to the analogy.

---

**Next:** [Chapter 1 — Setup and Repository Map](01_setup.md)
