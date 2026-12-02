# Chapter 18 — QLoRA Explained

> *QLoRA is LoRA with the big frozen book printed in tiny letters.*

---

## The 5-year-old analogy

LoRA tapes a small strip beside a big book. QLoRA first **shrinks the book** by printing each page in 4-bit instead of 32-bit ink, then tapes the same small strip beside it. The strip still learns; the book never changes.

The shrinking is quantization. The strip is still LoRA.

```mermaid
flowchart LR
    A["fp16 base weights"] --> B["4-bit NF4 quantized base<br/>frozen"]
    C["LoRA A, B<br/>16-bit trainable"] --> D["forward pass"]
    B --> D
    D --> E["logits"]
```

---

## The three ideas

1. **4-bit NF4 storage.** Weights are quantized to a 4-bit normal-format grid. A value is stored as one of 16 symbols instead of a 32-bit float.
2. **Double quantization.** The quantization constants are themselves quantized, saving a little more memory.
3. **Paged optimizers.** Optimizer states can spill from GPU memory to host memory during spikes.

Only the LoRA matrices are trained in higher precision. The base weights stay quantized and frozen.

### Dequantization during the forward pass

A quantized weight is read back as an approximate float:

$$ \Large \hat{w} = q(c) $$

where `c` is a 4-bit code and `q` is the dequantization table. The forward pass is then the same as LoRA:

$$ \Large h = \hat{W}x + \frac{\alpha}{r}BAx $$

Gradients flow to `A` and `B` only.

---

## Memory math

HermitLM is small, so quantization saves little:

$$ \Large \text{fp32 base} = 8{,}286{,}726 \times 4 = 33{,}146{,}904 \text{ bytes} $$

$$ \Large \text{4-bit base} \approx \frac{33{,}146{,}904}{8} \approx 4{,}143{,}363 \text{ bytes} $$

A saving of about 29 MB. LoRA's 253,440 adapter parameters in fp32 add about 1 MB.

For a 7-billion-parameter model the same ratio saves roughly 24 GB — which is why QLoRA matters. For this crab, plain LoRA is simpler.

---

## Why this repo does not run QLoRA today

| Requirement | Status here |
|---|---|
| `bitsandbytes` | Not installed |
| NVIDIA CUDA | Not available |
| Intel Arc XPU support | Limited for 4-bit kernels |
| `peft` | Not installed; LoRA is hand-written |

The hand-written LoRA in chapter 17 needs only PyTorch. QLoRA is documented as a concept so you know where to go when the model grows; it is not wired into `train_lora.py`.

If you later add it, the natural place is a quantizer interface around `LoRALinear.base`, keeping `save_adapter` unchanged — the adapter tensors have the same shapes in both modes.

---

## Full vs LoRA vs QLoRA

| Method | Base precision | Trainable | Memory saving |
|---|---|---:|---|
| Full | fp32 / bf16 | all 8.29M | none |
| LoRA | fp32 / bf16 | 253,440 | optimizer states only |
| QLoRA | 4-bit NF4 | 253,440 | base weights ~8× smaller |

---

## Math and calculations

$$ \Large \text{compression ratio} = \frac{32}{4} = 8 $$

$$ \Large \text{LoRA trainable share} = 3.06\% $$

$$ \Large \text{quantized bytes per parameter} = 0.5 $$

---

## Code you should remember

| File | What it does |
|---|---|
| `hermitlm/training/lora.py:35` | The layer QLoRA would keep in higher precision |
| `hermitlm/training/train_lora.py` | LoRA loop that a QLoRA variant could extend |
| `checkpoints/config.json` | Confirms the 8.29M fp32 base size |

---

**Next:** [Chapter 19 — Data preparation](19_data_preparation.md)
