# Chapter 14 — LoRA and QLoRA

> *A big matrix can often be replaced by two skinny ones. QLoRA shrinks the book as well.*

---

## The 5-year-old analogy

Suppose a crab's "how to reply" muscle is a big sheet of 320 × 960 knobs. Relearning the whole sheet for every new job is slow. LoRA pins the sheet down and tapes a much smaller strip alongside it. Only the strip moves.

QLoRA first **shrinks the book** by printing it in 4-bit instead of 32-bit ink, then tapes the same strip beside it. The strip still learns; the book never changes.

```mermaid
flowchart LR
    A["input x"] --> B["frozen W"]
    A --> C["dropout"]
    C --> D["A: r × in"]
    D --> E["B: out × r"]
    E --> F["scale α/r"]
    B --> G["add"]
    F --> G
    G --> H["output"]
```

---

## The low-rank idea

A full update matrix has `out × in` entries. LoRA writes it as a product:

$$ \Large \Delta W = BA $$

`A` has shape `r × in`, `B` has shape `out × r`, and `r` is tiny compared with both.

For HermitLM's attention QKV projection:

$$ \Large \text{full matrix} = 960 \times 320 = 307{,}200 $$

$$ \Large \text{LoRA with } r=8 = 8(960 + 320) = 10{,}240 $$

That is **3.33%** of the full matrix. A rank-`r` matrix cannot represent every change, but task-specific changes usually live in a much smaller space than the full weight space.

A wrapped linear layer computes:

$$ \Large h = Wx + \frac{\alpha}{r}BAx $$

With `r = 8` and `α = 16`, the scale is `2`. `A` is random (kaiming uniform) and `B` starts at zero, so `BA = 0` at initialisation and the model behaves exactly like the base. `hermitlm/training/lora.py:35-80` implements this.

---

## What HermitLM adapts

`LoRAConfig` targets five linear layers in each transformer block:

| Target | Input → output | Params at `r=8` |
|---|---|---:|
| `attn.qkv` | 320 → 960 | 10,240 |
| `attn.out` | 320 → 320 | 5,120 |
| `ffn.w1` | 320 → 800 | 8,960 |
| `ffn.w2` | 320 → 800 | 8,960 |
| `ffn.w3` | 800 → 320 | 8,960 |

Per block:

$$ \Large 10{,}240 + 5{,}120 + 8{,}960 + 8{,}960 + 8{,}960 = 42{,}240 $$

With six blocks:

$$ \Large 6 \times 42{,}240 = 253{,}440 $$

The token embedding and tied LM head are not adapted; the tokenizer's geometry stays frozen.

### Saving and merging

`apply_lora` wraps the targets and freezes all base parameters. `save_adapter` writes the two tensors per layer plus config and metadata. `load_adapter` rebuilds the wrappers. `merge_lora` folds the update into the base weights and restores plain `Linear` layers:

$$ \Large W_{\text{merged}} = W + \frac{\alpha}{r}BA $$

Merge into a **copy**, never over `best_model.pt`: the probes are hash-pinned to the base checkpoint. Chapter 20 explains the browser export path.

---

## QLoRA: quantization plus LoRA

Three ideas:

1. **4-bit NF4 storage.** Weights are stored as 16 symbols instead of 32-bit floats.
2. **Double quantization.** The quantization constants are themselves quantized.
3. **Paged optimizers.** Optimizer states can spill to host memory.

Only `A` and `B` train in higher precision. A quantized weight is read back approximately:

$$ \Large \hat{w} = q(c) $$

$$ \Large h = \hat{W}x + \frac{\alpha}{r}BAx $$

Gradients still flow only to `A` and `B`.

### Memory math

$$ \Large \text{fp32 base} = 8{,}286{,}726 \times 4 = 33{,}146{,}904 \text{ bytes} $$

$$ \Large \text{4-bit base} \approx \frac{33{,}146{,}904}{8} \approx 4{,}143{,}363 \text{ bytes} $$

That saves about 29 MB here. For a 7-billion-parameter model the same ratio saves roughly 24 GB — which is why QLoRA matters. For this crab, plain LoRA is simpler.

| Requirement | Status here |
|---|---|
| `bitsandbytes` | Not installed |
| NVIDIA CUDA | Not available |
| Intel Arc XPU 4-bit kernels | Limited |
| `peft` | Not installed; LoRA is hand-written |

QLoRA is documented as a concept, not wired into `train_lora.py`.

| Method | Base precision | Trainable | Memory saving |
|---|---|---:|---|
| Full | fp32 / bf16 | all 8.29M | none |
| LoRA | fp32 / bf16 | 253,440 | optimizer states only |
| QLoRA | 4-bit NF4 | 253,440 | base weights ~8× smaller |

---

## Math and calculations

$$ \Large P_{\text{adapter}} = r\sum_{\ell}(in_\ell + out_\ell) = 253{,}440 $$

$$ \Large s = \frac{\alpha}{r} = \frac{16}{8} = 2 $$

$$ \Large \text{compression ratio} = \frac{32}{4} = 8 $$

$$ \Large \frac{253{,}440}{8{,}286{,}726} = 3.06\% $$

---

## Code you should remember

| Lines | What it does |
|---|---|
| `hermitlm/training/lora.py:18-32` | `LoRAConfig` and validation |
| `hermitlm/training/lora.py:35-80` | `LoRALinear.forward`, `merge`, `unmerge` |
| `hermitlm/training/lora.py:99-147` | `apply_lora`, `merge_lora` |
| `hermitlm/training/lora.py:149-190` | `save_adapter` and `load_adapter` |
| `tests/test_lora.py` | Identity, merge equivalence and save/load tests |

---

**Next:** [Chapter 15 — Full Fine-Tuning and Preference Tuning](15_full_finetune.md)
