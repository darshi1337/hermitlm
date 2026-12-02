# Chapter 20 — Full Fine-Tuning

> *Full fine-tuning moves every knob. LoRA moves the ones that matter most.*

---

## The 5-year-old analogy

A full fine-tune is sending the whole crab back to school. Every one of its 8.29 million tiny settings can change. It is powerful, slow, and produces a completely new crab.

`hermitlm/training/train.py` did exactly this to produce the shipped RoPE checkpoint. Chapter 8 walked through the loop; this chapter says when to choose it.

```mermaid
flowchart TD
    A["best_model.pt<br/>8.29M params"] --> B["train.py"]
    B --> C["AdamW updates every parameter"]
    C --> D["best_model.pt overwritten"]
    D --> E["probes must be refitted"]
```

---

## The loop in one paragraph

For each batch, the model predicts the next token, masked cross-entropy measures the mistake, gradients flow through every parameter, AdamW nudges them, and a cosine schedule lowers the learning rate. Every 200 steps the model is evaluated; the best one is saved.

The shipped run used:

| Setting | Value |
|---|---:|
| Batch size | 32 |
| Learning rate | 2e-4 |
| Minimum LR | 2e-5 |
| Warmup | 800 steps |
| Configured max steps | 32,000 |
| Actual best step | 27,200 |
| Weight decay | 0.1 |
| Gradient clip | 1.0 |
| Device | Intel Arc XPU |

The learning rate schedule:

$$ \Large \eta_t = \eta_{\min} + (\eta_0 - \eta_{\min})\cdot\frac{1 + \cos(\pi p)}{2} $$

$$ \Large p = \frac{t - W}{M - W} $$

with `W = 800`, `M = 32,000`.

---

## What changes in the checkpoint

A full fine-tune writes a new `best_model.pt` containing every parameter. That includes:

- token embedding and tied LM head;
- six blocks of attention and SwiGLU;
- the learnable Swish `β` in each FFN;
- RoPE buffers, which are rebuilt from config, not stored.

Because the hidden states change, every downstream artifact must be rebuilt:

1. intent and tool probes;
2. yes/score auxiliary heads;
3. probe priors and conformal thresholds;
4. ONNX, quantized ONNX and `web/probe.json`;
5. documented eval numbers.

That was the whole pipeline in `scripts/rope_retrain.ps1`.

---

## When full fine-tuning is the right call

| Situation | Choose |
|---|---|
| You want one permanent persona | Full |
| You want ten cheap task variants | LoRA |
| You can refit probes and re-export | Full |
| You must keep shipped artifacts valid | LoRA |
| You have plenty of XPU time | Full |
| You want a ~1 MB deliverable | LoRA |

Full fine-tuning is also the only way to change the embedding geometry itself, which LoRA deliberately leaves frozen.

---

## Why not always full?

1. **Cost.** 8,286,726 parameters × 4 bytes = 33 MB per checkpoint, and the optimizer keeps more state.
2. **Forgetting.** Large updates can erase earlier behaviour.
3. **Artifact churn.** Hash-pinned probes break, so the whole pipeline must rerun.
4. **One task per model.** Every variant is another 33 MB model.

LoRA avoids all four by leaving the base untouched.

---

## Math and calculations

$$ \Large \text{optimizer states per parameter} \approx 8 \text{ bytes (AdamW, fp32 moments)} $$

$$ \Large \text{AdamW state for full model} \approx 8{,}286{,}726 \times 8 = 66{,}293{,}808 \text{ bytes} $$

$$ \Large \text{LoRA state} \approx 253{,}440 \times 8 = 2{,}027{,}520 \text{ bytes} $$

$$ \Large \text{saving} \approx 64.3 \text{ MB} $$

---

## Code you should remember

| File | What it does |
|---|---|
| `hermitlm/training/train.py:63-70` | Cosine learning-rate schedule |
| `hermitlm/training/train.py:136` | Full training entry point |
| `hermitlm/training/train.py:288-296` | Best-checkpoint save |
| `scripts/rope_retrain.ps1` | Full downstream rebuild pipeline |

---

**Next:** [Chapter 21 — DPO explained](21_dpo_explained.md)
