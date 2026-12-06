# Chapter 13 — What Is Fine-Tuning?

> *Pretraining teaches a crab to speak. Fine-tuning teaches it a job.*

---

## The 5-year-old analogy

Imagine a crab that knows every word in the ocean but has never worked at a restaurant. It can chat, but it does not know how to take an order. Fine-tuning is the short apprenticeship after school: same crab, new habit.

A prompt is a note pinned on the tank: "always greet like a crab." It works today, costs nothing, and can be torn off. A fine-tune changes the crab itself. The behaviour is always on.

```mermaid
flowchart TD
    A["Need a behaviour change"] --> B{"Same prompt<br/>every time?"}
    B -->|yes| C["Write a better prompt"]
    B -->|no| D{"Many examples<br/>available?"}
    D -->|few| C
    D -->|many| E["LoRA fine-tune"]
    E --> F{"Permanent<br/>single task?"}
    F -->|yes| G["Full fine-tune or DPO"]
    F -->|no| H["Keep the adapter"]
```

---

## Three ways to fine-tune

| Method | What changes | Trainable params here | When to use |
|---|---|---:|---|
| Full fine-tune | Every weight | 8,286,726 | One permanent task, probe rebuild acceptable |
| LoRA | Small low-rank add-ons | 253,440 with `r=8` | Many tasks, cheap storage, fast experiments |
| QLoRA | LoRA on a 4-bit frozen base | Same as LoRA plus quantizer | Large models on small GPUs |

HermitLM has full SFT (`train.py`), PPO (`ppo.py`), DPO (`dpo.py`) and LoRA (`lora.py`, `train_lora.py`). Chapters 15 and 15 explain the methods.

## Prompt or fine-tune?

| Question | Prompt | LoRA | Full / DPO |
|---|---|---|---|
| Cost to try | Seconds | Minutes | Hours |
| Needs labelled data | No | Yes | Yes |
| Uses context tokens | Yes | No | No |
| Changes base checkpoint | No | No | Yes |
| Rebuild probes | No | No | Yes |
| Many variants at once | Easy | Easy | Expensive |
| Deep style change | Weak | Good | Best |

Fine-tuning is worth it when the behaviour is needed thousands of times, is hard to describe in words, needs a consistent format, or you have examples — even a few hundred.

A prompt competes with the conversation for the 512-token window. Fine-tuning bakes the behaviour into weights and leaves the window free. The best answer is often both: a prompt for the immediate task, a fine-tune for the recurring persona.

---

## What is actually trained

The model computes logits from a prompt. Fine-tuning changes weights so the correct next token becomes more likely.

$$ \Large \mathcal{L} = -\sum_{t} \log p(y_t \mid y_{<t}, x) $$

With LoRA, the base weight stays fixed and only a small update is learned:

$$ \Large W' = W + \frac{\alpha}{r}BA $$

`W` is frozen and `BA` is small. A full fine-tune moves every one of the 8,286,726 numbers; LoRA moves about 3% of them.

$$ \Large \text{LoRA share} = \frac{253{,}440}{8{,}286{,}726} = 3.06\% $$

---

## The HermitLM fine-tuning map

| File | Role |
|---|---|
| `hermitlm/training/train.py` | Full SFT from scratch; this produced `best_model.pt` |
| `hermitlm/training/ppo.py` | Persona reward with a clipped surrogate |
| `hermitlm/training/dpo.py` | Preference optimisation without an RL loop |
| `hermitlm/training/lora.py` | LoRA layers, injection, merge and adapter I/O |
| `hermitlm/training/train_lora.py` | Short LoRA fine-tune with progress logging |
| `checkpoints/lora_adapter.pt` | Saved adapter; the base checkpoint is untouched |

Probes are hash-pinned to `best_model.pt`. A LoRA fine-tune therefore does not silently invalidate the browser probe; a full fine-tune does.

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

The change is small but real; chapter 16 explains why a full fine-tune costs far more for a comparable change.

---

## Math and calculations

$$ \Large \text{full trainable} = 8{,}286{,}726 $$

$$ \Large \text{LoRA trainable} = 253{,}440 $$

$$ \Large \text{adapter bytes} = 253{,}440 \times 4 = 1{,}013{,}760 $$

$$ \Large \text{full checkpoint bytes} = 8{,}286{,}726 \times 4 = 33{,}146{,}904 $$

$$ \Large \text{adapter ratio} = 3.06\% $$

---

## Code you should remember

| File | What it does |
|---|---|
| `hermitlm/training/lora.py:18` | `LoRAConfig` with rank, alpha and dropout |
| `hermitlm/training/train_lora.py` | Adapter training entry point |
| `hermitlm/training/train.py` | Full fine-tuning loop for comparison |
| `runtime/inference.py` | Prompt-side controls at inference time |

---

**Next:** [Chapter 14 — Data Preparation](14_data_preparation.md)
