# Chapter 14 — LoRA Explained

> *A big matrix can often be replaced by two skinny ones. LoRA learns the skinny pair.*

---

## The 5-year-old analogy

Suppose a crab's "how to reply" muscle is a big sheet of 320 × 960 knobs. Relearning the whole sheet for every new job is slow. LoRA pins the sheet down and tapes a much smaller strip alongside it. Only the strip moves.

The strip is a **low-rank** update: instead of learning a full matrix, we learn two thin matrices that multiply together.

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

where `A` has shape `r × in` and `B` has shape `out × r`. The rank `r` is tiny compared with both dimensions.

For HermitLM's attention QKV projection:

$$ \Large \text{full matrix} = 960 \times 320 = 307{,}200 $$

$$ \Large \text{LoRA with } r=8 = 8(960 + 320) = 10{,}240 $$

That is **3.33%** of the full matrix for that layer.

### Why a product works

A rank-`r` matrix cannot represent every possible change, but most task-specific changes live in a much smaller space than the full weight space. Training finds the important directions; the rest of the weight stays exactly as pretrained.

---

## Forward pass

A wrapped linear layer computes the original result plus the adapter update:

$$ \Large h = Wx + \frac{\alpha}{r}BAx $$

`α/r` is a scaling factor. With `r = 8` and `α = 16`, the scale is `2`. It keeps the update size stable when you change the rank.

Initialisation matters:

- `A` is random (kaiming uniform).
- `B` is exactly zero.

So `BA = 0` at the start and the model behaves **identically** to the base model. Training gradually moves `B` away from zero.

`hermitlm/training/lora.py:35-80` implements this:

```python
def forward(self, x):
    out = self.base(x)
    if self.merged:
        return out
    delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
    return out + delta * self.scaling
```

The base layer is frozen; dropout is applied to the input before adapter `A`.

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

The token embedding and tied LM head are **not** adapted. They stay frozen, which preserves the tokenizer's geometry.

---

## Applying, saving and merging

`apply_lora(model, config)` wraps the target layers, freezes all base parameters and leaves only `lora_A` / `lora_B` trainable.

`save_adapter(model, path)` writes a small checkpoint:

```python
{
    "config": {"r": 8, "alpha": 16.0, "dropout": 0.05, "targets": [...]},
    "adapters": {"blocks.0.attn.qkv": {"lora_A": ..., "lora_B": ...}, ...},
    "step": ...,
    "eval_loss": ...,
    "base_checkpoint": "checkpoints/best_model.pt",
}
```

`load_adapter(model, path)` rebuilds the same wrappers and copies the two tensors into each.

`merge_lora(model)` folds `BA` into the base weights and removes the wrappers:

$$ \Large W_{\text{merged}} = W + \frac{\alpha}{r}BA $$

After merging, the model is again a plain `HermitLM` and exports to ONNX normally. Chapter 21 explains why merging should happen in a **copy**, never over `best_model.pt`: the probes are hash-pinned to the base checkpoint.

---

## A tiny worked example

Take `in = 2`, `out = 2`, `r = 1`, `α = 1`.

$$ \Large A = [1,\ 2],\quad B = \begin{bmatrix}3\\4\end{bmatrix} $$

$$ \Large BA = \begin{bmatrix}3 & 6\\4 & 8\end{bmatrix} $$

The update matrix has four entries and LoRA stored `1 × 2 + 2 × 1 = 4` numbers — no saving at all, because this toy is too small. With the real QKV dimensions the saving is large: 10,240 stored instead of 307,200.

---

## Math and calculations

### General adapter parameter count

$$ \Large P_{\text{adapter}} = r\sum_{\ell}(in_\ell + out_\ell) $$

### Scaling

$$ \Large s = \frac{\alpha}{r} = \frac{16}{8} = 2 $$

### Share of the model

$$ \Large \frac{253{,}440}{8{,}286{,}726} = 3.06\% $$

---

## Code you should remember

| Lines | What it does |
|---|---|
| `hermitlm/training/lora.py:18-32` | `LoRAConfig` and validation |
| `hermitlm/training/lora.py:35-80` | `LoRALinear.forward`, `merge`, `unmerge` |
| `hermitlm/training/lora.py:99-120` | `apply_lora` injects adapters and freezes the base |
| `hermitlm/training/lora.py:133-147` | `merge_lora` restores plain linear layers |
| `hermitlm/training/lora.py:149-190` | `save_adapter` and `load_adapter` |
| `tests/test_lora.py` | Identity, merge equivalence and save/load tests |

---

**Next:** [Chapter 15 — QLoRA Explained](15_qlora_explained.md)
