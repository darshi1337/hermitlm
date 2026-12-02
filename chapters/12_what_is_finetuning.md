# Chapter 12 — What Is Fine-Tuning?

> *Pretraining teaches a crab to speak. Fine-tuning teaches it a job.*

---

## The 5-year-old analogy

Imagine a crab that has learned every word in the ocean but has never worked at a restaurant. It can chat, but it does not know how to take an order. Fine-tuning is the short apprenticeship after school: same crab, new habit.

The pretrained weights are the crab's general knowledge. Fine-tuning nudges those weights — or adds a tiny new set of knobs — so the crab becomes good at one kind of work.

```mermaid
flowchart LR
    A["Pretrained model<br/>RoPE, 8.29M params"] --> B["Fine-tuning data<br/>prompt + expected reply"]
    B --> C["Training loop"]
    C --> D["Adapted model<br/>same architecture, new behaviour"]
```

---

## Three ways to fine-tune

| Method | What changes | Trainable params here | When to use |
|---|---|---:|---|
| Full fine-tune | Every weight | 8,286,726 | You have time, data and one task per model |
| LoRA | Small low-rank add-ons | 253,440 with `r=8` | Many tasks, cheap storage, fast experiments |
| QLoRA | LoRA on a 4-bit frozen base | Same as LoRA plus quantizer | Large models on small GPUs |

HermitLM already has full fine-tuning (`hermitlm/training/train.py`) and DPO/PPO (`dpo.py`, `ppo.py`). Chapter 14 adds LoRA on top of the shipped RoPE checkpoint.

## Why not just prompt?

A prompt is an instruction written at inference time. It costs no training and can be changed instantly. It also consumes context tokens, competes with the conversation, and cannot reliably change deep habits.

Fine-tuning is worth it when:

1. the same behaviour is needed thousands of times;
2. the pattern is hard to describe in words;
3. you need consistent output format or tool routing;
4. you have examples, even a few hundred.

The reference guide calls this the difference between *teaching a trick* and *changing the creature*.

---

## What is actually trained

The model computes logits from a prompt. Fine-tuning changes the weights so the correct next token becomes more likely.

$$ \Large \mathcal{L} = -\sum_{t} \log p(y_t \mid y_{<t}, x) $$

With LoRA, the base weight stays fixed and only a small update is learned:

$$ \Large W' = W + \frac{\alpha}{r}BA $$

Chapter 14 derives this. For now, the important fact is that `W` is frozen and `BA` is small.

### Parameter fraction in this repo

$$ \Large \text{LoRA share} = \frac{253{,}440}{8{,}286{,}726} = 0.03058 = 3.06\% $$

A full fine-tune moves every one of the 8,286,726 numbers. LoRA moves about 3% of them.

---

## The HermitLM fine-tuning map

| File | Role |
|---|---|
| `hermitlm/training/train.py` | Full SFT from scratch; this produced `best_model.pt` |
| `hermitlm/training/dpo.py` | Preference optimisation without an RL loop |
| `hermitlm/training/ppo.py` | Persona reward with a clipped surrogate |
| `hermitlm/training/lora.py` | LoRA layers, injection, merge and adapter I/O |
| `hermitlm/training/train_lora.py` | Short LoRA fine-tune with progress logging |
| `checkpoints/lora_adapter.pt` | Saved adapter; the base checkpoint is untouched |

The shipped artifacts stay valid. The probes are hash-pinned to `best_model.pt`, so a fine-tune does not silently overwrite the browser probe.

---

## Full versus LoRA in one table

| Property | Full | LoRA |
|---|---|---|
| Trainable parameters | 8,286,726 | 253,440 |
| Checkpoint size | 33,174,517 bytes | ~1 MB adapter |
| Switching task | Replace whole model | Swap a small adapter |
| Risk to old probes | High | None when base is frozen |
| Best for | One permanent persona | Many small adaptations |

---

## The shipped LoRA run

`scripts/run_lora_finetune.ps1` trained adapters for 800 steps on the Intel Arc XPU. The best adapter was saved at step 700:

| Quantity | Value |
|---|---:|
| Base eval loss | 0.6608 |
| Best adapter eval loss | 0.6594 |
| Steps run | 800 |
| Wall time | 205 seconds |
| Adapter file | `checkpoints/lora_adapter.pt`, 1,033,209 bytes |
| Progress log | `eval_out/lora_progress.log` |

The base checkpoint, probes and browser artifacts were not touched. The change is small but real; chapter 16 explains why a full fine-tune costs far more for a comparable change.

---

## Math and calculations

$$ \Large \text{full trainable} = 8{,}286{,}726 $$

$$ \Large \text{LoRA trainable} = 253{,}440 $$

$$ \Large \text{adapter overhead} = 8{,}286{,}726 - 253{,}440 = 8{,}033{,}286 \text{ frozen params} $$

---

## Code you should remember

| File | What it does |
|---|---|
| `hermitlm/training/lora.py:18` | `LoRAConfig` with rank, alpha and dropout |
| `hermitlm/training/lora.py:35` | `LoRALinear`, the wrapped layer |
| `hermitlm/training/train_lora.py` | Adapter training entry point |
| `hermitlm/training/train.py:136` | Full fine-tuning loop for comparison |

---

**Next:** [Chapter 13 — Data Preparation](13_data_preparation.md)
