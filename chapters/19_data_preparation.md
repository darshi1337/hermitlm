# Chapter 19 — Data Preparation

> *A fine-tune is only as good as the examples you feed it.*

---

## The 5-year-old analogy

If you want a crab to answer like a librarian, you do not show it a pile of random words. You show it many examples of a question followed by a good answer. Each example is one practice sheet.

The practice sheets here are JSON lines in `data/train.jsonl`. A short script turns each sheet into token IDs, pads them into a batch, and hides the padding from the loss.

```mermaid
flowchart LR
    A["JSONL row<br/>input + output"] --> B["format_chat"]
    B --> C["tokenizer.encode"]
    C --> D["truncate to 512"]
    D --> E["x = ids[:-1]<br/>y = ids[1:]"]
    E --> F["right padding in collate_fn"]
    F --> G["masked cross-entropy"]
```

---

## What a row looks like

`format_chat` in `hermitlm/training/dataset.py:8-28` accepts three shapes:

| Row key | Result |
|---|---|
| `text` | Bare text; the loader adds BOS/EOS |
| `input`, `output` | A user turn and an assistant turn |
| `messages` | A full list of role/content turns |

The chat form is:

```text
<|im_start|>user
question<|im_end|>
<|im_start|>assistant
answer<|im_end|>
```

Those markers become the real special token IDs from the tokenizer. Bare `text` rows get a leading BOS and trailing EOS so they are not double-wrapped.

---

## From text to training tensors

`HermitDataset` (`dataset.py:30-77`) does four things:

1. reads each line as JSON;
2. formats the conversation;
3. encodes to a list of token IDs;
4. truncates to `max_seq_len = 512`.

Then each sample is split:

$$ \Large x = \text{ids}[0:-1] $$

$$ \Large y = \text{ids}[1:] $$

The model sees `x` and predicts `y`, one position to the right. That is next-token prediction from chapter 8.

---

## Right padding and the mask

Different conversations have different lengths. `collate_fn` (`dataset.py:79-93`) pads every row **on the right** to the longest in the batch and builds `attention_mask`:

| Tensor | Shape | Contents |
|---|---|---|
| `padded_x` | `(B, T)` | token IDs with `<pad>` at the tail |
| `padded_y` | `(B, T)` | shifted targets, also padded |
| `attention_mask` | `(B, T)` | 1 for real tokens, 0 for padding |

The loss divides by the number of ones:

$$ \Large \mathcal{L} = \frac{\sum_{b,t} m_{bt}\,\text{CE}_{bt}}{\sum_{b,t} m_{bt}} $$

Right padding matters for RoPE. Left padding would shift every real token's rotation angle, and `docs/07-decision-model.md:66` records a 30-point accuracy loss when that happened.

---

## The data used for the shipped model

| Split | Rows | Source |
|---|---:|---|
| Train | 98,990 | `data/train.jsonl`, generated plus natural paraphrases |
| Eval | 5,210 | `data/eval.jsonl` |
| Tool train | 5,038 | `data/tool_train.jsonl` |
| Tool eval | 80 hand-written | `data/tool_eval.jsonl` |
| Human eval | 126 hand-written | `data/human_eval.jsonl` |

Generation is handled by `hermitlm/training/prepare_data.py` and `natural_data.py`; `scripts/build_tool_data.py` and `scripts/build_human_eval.py` build the smaller sets.

At batch size 32:

$$ \Large \text{train batches per epoch} = \frac{98{,}990}{32} = 3{,}093.4 $$

$$ \Large \text{eval tokens} = 5{,}210 \times \text{mean length} $$

---

## Fine-tuning data versus pretraining data

| Property | Pretraining / full SFT | LoRA fine-tune |
|---|---|---|
| Rows | 98,990 | Same corpus, fewer steps |
| Goal | Learn language and persona | Nudge a specific behaviour |
| Epochs | Many steps over full set | Short run, cosine decay |
| Output | New base checkpoint | Small adapter artifact |

For LoRA you do not need a new corpus. `train_lora.py` reuses the same loaders; it simply trains fewer parameters for fewer steps.

---

## Checklist before a fine-tune

1. The tokenizer matches the checkpoint vocabulary (3,766).
2. Special IDs come from the tokenizer, not the stale config default.
3. Rows are right-padded and mask is applied.
4. The eval file was not accidentally included in training.
5. Output path is an adapter, not `best_model.pt`.

---

## Code you should remember

| Lines | What it does |
|---|---|
| `hermitlm/training/dataset.py:8-28` | `format_chat` |
| `hermitlm/training/dataset.py:30-77` | Tokenization, BOS/EOS, truncation, shift |
| `hermitlm/training/dataset.py:79-93` | Right padding and attention mask |
| `hermitlm/training/train.py:84-102` | Tokenizer/vocab synchronisation |

---

**Next:** [Chapter 20 — Full fine-tuning](20_full_finetune.md)
