# Chapter 6 — The Transformer Block

> *A block is one thinking unit. It listens (attention), thinks (feed-forward), and keeps a photocopy of the original note.*

---

## The 5-year-old analogy

Imagine you are taking notes while someone talks.

1. You first **normalize** your notes so all the numbers are on the same scale.
2. You **listen again** to what was said and add anything important to your notes (attention + residual).
3. You normalize again.
4. You **think harder** about the note using a small internal checklist (feed-forward + residual).

The photocopy is the **residual connection**: `x = x + something`. It lets information skip the hard parts, so gradients can flow backwards without getting lost.

```mermaid
flowchart TD
    A["x in"] --> B["norm1: LayerNorm"]
    B --> C["attention (chapter 5)"]
    C --> D["x = x + attention(x)"]
    D --> E["norm2: LayerNorm"]
    E --> F["FFN: SwiGLU"]
    F --> G["x = x + FFN(x)"]
    G --> H["x out"]
    D -.->|"residual shortcut"| H
```

---

## Two jobs in one block

Attention mixes information across tokens. It lets one position borrow from another. That operation is a weighted sum, so it is linear in the values.

A feed-forward network works on each token alone. It applies a Swish gate with a learnable sharpness `β`. That non-linearity lets the block represent patterns a weighted sum cannot.

Without the feed-forward network, stacking blocks would only add more weighted sums. With it, each block can change the meaning of a token before passing it on.

## The code

`hermitlm/training/model.py:54-66`:

```python
54: class Block(nn.Module):
55:     def __init__(self, config):
56:         super().__init__()
57:         self.norm1 = nn.LayerNorm(config.d_model)
58:         self.attn = Attention(config)
59:
60:         self.norm2 = nn.LayerNorm(config.d_model)
61:         self.ffn = FFN(config)
62:
63:     def forward(self, x, mask=None):
64:         x = x + self.attn(self.norm1(x), mask)
65:         x = x + self.ffn(self.norm2(x))
66:         return x
```

Two details matter:

- Normalization happens **before** attention and before the FFN. This is **pre-norm**.
- The residual `x + ...` wraps each sublayer, so each one only has to learn a correction.

Post-norm (normalize after adding) was common in early Transformers. Pre-norm is used here because it trains more stably in deep stacks.

---

## The residual, as a slide

A residual adds the input back after a sublayer. Think of a straight pole from the top floor to the ground. The gradient can slide down that pole instead of taking every staircase.

The derivative of `x + f(x)` is `I + ∂f/∂x`. The identity term always passes gradient, even when `f` becomes flat. That is why deep stacks can still train.

## LayerNorm

A LayerNorm over `d_model = 320` computes, for each token independently:

$$ \Large \mu = \frac{1}{d}\sum_{i=1}^{d} x_i $$

$$ \Large \sigma^2 = \frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2 $$

$$ \Large \hat{x}_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\varepsilon}} $$

$$ \Large y_i = \gamma_i \hat{x}_i + \beta_i $$

PyTorch uses `ε = 1e-5` by default. `γ` (weight) and `β` (bias) are learned, one per dimension, so each LayerNorm has `2 × 320 = 640` parameters.

### Worked example with three numbers

Take the toy vector `[1.0, 2.0, 6.0]` (used here with d=3 for readable arithmetic):

$$ \Large \mu = (1 + 2 + 6)/3 = 3 $$

$$ \Large \text{deviations} = [-2, -1, 3] $$

$$ \Large \sigma^2 = (4 + 1 + 9)/3 = 14/3 = 4.6667 $$

$$ \Large \sigma = 2.1602 $$

$$ \Large \hat{x} = [-2/2.1602, -1/2.1602, 3/2.1602] = [-0.9258, -0.4629, 1.3887] $$

With `γ = 1` and `β = 0` (initial values), the output is `x̂`. The mean is now 0 and the variance is 1.

With the real 320-dimensional vectors from chapter 3, the same operation runs 320 elements at a time for every token.

---

## From Swish to SwiGLU, step by step

The feed-forward network uses **SwiGLU**. The name looks scary, but it is built from three simple
ideas stacked on top of each other. This build-up follows
[Carlos Roldán's bottom-up explainer](https://jcarlosroldan.com/post/348).

### Step 1 — Why we need an activation function

One linear layer computes `Wx + b`. Stack two of them and nothing new appears:

$$ \Large \text{linear}(\text{linear}(x)) = W_2(W_1 x + b_1) + b_2 = W_2 W_1 x + W_2 b_1 + b_2 $$

Two matrices multiplied together are still one matrix. Two bias vectors added together are still
one bias vector. So a stack of linear layers collapses into a single linear layer, no matter how
deep it is. We need something **non-linear** between layers to give the network real power.

The classic fix is ReLU:

$$ \Large \text{ReLU}(x) = \max(0, x) $$

It is cheap, but for negative inputs its slope is exactly zero. A neuron stuck there stops
learning — the "dead ReLU" problem. Sigmoid is another option:

$$ \Large \sigma(x) = \frac{1}{1+e^{-x}} $$

Sigmoid squashes any number into `(0, 1)`, which is handy for probabilities. But at very large
positive or negative inputs its curve is almost flat, so its slope is nearly zero and learning
slows down. That is the vanishing-gradient problem.

### Step 2 — Swish

Swish multiplies the input by a sigmoid-shaped gate:

$$ \Large \text{swish}(x) = x\,\sigma(\beta x), \quad \sigma(z) = \frac{1}{1+e^{-z}} $$

Here `β` can be learned. Set it near `0` and the function behaves almost linearly. Make it large
and it resembles ReLU. In between, negative numbers keep a small non-zero slope instead of being
flattened to zero, so gradients can still flow.

The case `β = 1` has its own name, **SiLU** (also called Swish-1):

$$ \Large \text{silu}(x) = x\,\sigma(x) = \frac{x}{1+e^{-x}} $$

HermitLM starts each block's `β` at `1.0` but makes it **learnable**, so the network can adjust
the sharpness during training. At the starting value, `swish_β` is exactly SiLU.

### Step 3 — GLU

GLU stands for **Gated Linear Unit**. It applies two linear transforms and multiplies them:

$$ \Large \text{GLU}(x) = (W x + b) \odot \sigma(V x + c) $$

Think of `(Wx+b)` as the **value** and `σ(Vx+c)` as the **gate**. The gate is a number between 0
and 1 that the network learns. A gate near 0 closes the tap; a gate near 1 lets the value through.
The network learns both what to carry and when to open the tap.

### Step 4 — SwiGLU

SwiGLU is a portmanteau of Swish and GLU: use a Swish gate instead of a sigmoid gate.

$$ \Large \text{SwiGLU}(x) = (W x + b) \odot \text{swish}(V x + c) $$

The gate is no longer limited to `(0, 1)` — it can also carry a small negative signal. That extra
freedom is one reason SwiGLU often learns better than a plain sigmoid-gated GLU. The original
paper jokingly admits there is no clean proof why it works; empirically it just does.

### How HermitLM writes it

`model.py:40-52`:

```python
40: class FFN(nn.Module):
41:     def __init__(self, config):
42:         super().__init__()
43:         hidden = config.ffn_hidden
44:
45:         self.w1 = nn.Linear(config.d_model, hidden, bias=False)
46:         self.w2 = nn.Linear(config.d_model, hidden, bias=False)
47:         self.w3 = nn.Linear(hidden, config.d_model, bias=False)
48:
49:         self.dropout = nn.Dropout(config.dropout)
50:
51:     def forward(self, x):
52:         return self.dropout(self.w3(F.silu(self.w2(x)) * self.w1(x)))
```

$$ \Large \text{swish}_{\beta}(g) = g\,\sigma(\beta g) $$

$$ \Large \text{FFN}(x) = w_3\left(w_1 x \odot \text{swish}_{\beta}(w_2 x)\right) $$

| Symbol | Shape | Role |
|---|---|---|
| `w1(x)` | `(B, T, 800)` | the **value**, `(Wx+b)` in the GLU formula |
| `w2(x)` | `(B, T, 800)` | the gate input, `(Vx+c)` |
| `β` | scalar | learnable sharpness, initialised to `1.0` per block |
| `swish_β(w2 x)` | `(B, T, 800)` | the Swish gate; at `β = 1` this is exactly SiLU |
| `⊙` | element-wise product | open or close each value channel |
| `w3(·)` | `(B, T, 320)` | project back to `d_model` |

The old code used a fixed `F.silu`. Here `β` is a real parameter, so training can reshape the
gate. It starts at `1.0`, which means the migrated checkpoint behaves exactly as before; the
worked examples below still use SiLU arithmetic.

SwiGLU uses **three** matrices where a classic ReLU FFN uses two. That costs 50% more parameters
in the FFN but usually pays off in better gating.

### SiLU worked example

For `z = 0.8`:

$$ \Large \text{silu}(0.8) = \frac{0.8}{1 + e^{-0.8}} = \frac{0.8}{1 + 0.4493} = \frac{0.8}{1.4493} = 0.5521 $$

For `z = -0.5`:

$$ \Large \text{silu}(-0.5) = \frac{-0.5}{1 + e^{0.5}} = \frac{-0.5}{1 + 1.6487} = \frac{-0.5}{2.6487} = -0.1888 $$

SiLU is smooth and lets a small negative value through, unlike ReLU which clamps it to zero.

### A two-dimensional toy FFN

Let the value vector be `w1(x) = [0.5, -1.0]` and the gate input be `w2(x) = [0.8, 0.4]`:

$$ \Large \text{silu}(w_2 x) = [\text{silu}(0.8), \text{silu}(0.4)] = [0.5521, 0.2395] $$

$$ \Large \text{gate product} = [0.5 \times 0.5521, -1.0 \times 0.2395] = [0.2761, -0.2395] $$

The first gate is a little over half open, so it passes about half of `0.5`. The second gate is
only about 24% open, so the value `-1.0` becomes `-0.2395`. With real matrices the same thing
happens across 800 channels.

---

## Parameter count of one block

| Part | Calculation | Parameters |
|---|---|---:|
| `norm1` | 2 × 320 | 640 |
| Attention `qkv` | 320 × 960 + 960 | 308,160 |
| Attention `out` | 320 × 320 + 320 | 102,720 |
| `norm2` | 2 × 320 | 640 |
| FFN `w1` | 320 × 800 | 256,000 |
| FFN `w2` | 320 × 800 | 256,000 |
| FFN `w3` | 800 × 320 | 256,000 |
| FFN `β` | 1 scalar | 1 |
| **One block** | sum | **1,180,161** |
| **Six blocks** | 6 × 1,180,161 | **7,080,966** |

The FFN dominates: 4,608,006 of the 7,080,966 block parameters, or 65%.

---

## Dropout in this block

Dropout appears twice in a block: on the attention weights (`model.py:17,33`) and on the FFN output (`model.py:49`). The embedding dropout from chapter 3 makes a third. Each uses `p = 0.1` during SFT.

All dropout layers are inactive when `model.eval()` is called in `hermitlm/runtime/inference.py:32`.

---

## Pre-norm, post-norm and RMSNorm

HermitLM normalizes before each sublayer and adds a residual after it. This is pre-norm. The residual path stays clean, so gradients do not pass through normalization at every step.

Post-norm normalizes after the addition. It can squash gradients in very deep stacks. Our model has six blocks, but pre-norm still gives a stable path.

RMSNorm drops the mean term and normalizes by the root mean square. Many larger models use it for speed. HermitLM uses LayerNorm, which keeps both mean and variance. Both work at this scale.

## Math and calculations

### Residual gradient flow

If `y = x + f(x)`, then:

$$ \Large \frac{\partial y}{\partial x} = I + \frac{\partial f}{\partial x} $$

The identity matrix `I` gives gradients a direct path backwards, even when `∂f/∂x` is small. This is why residual networks can be much deeper than plain stacks.

### Pre-norm effect

Pre-norm computes `x + f(LayerNorm(x))`. The sublayer always sees standardized inputs, so its gradient scale does not depend on the magnitude of earlier activations. Post-norm computes `LayerNorm(x + f(x))`, which can divide large accumulated residuals by a large standard deviation.

### Multiply-adds in the FFN

For one token, one block:

$$ \Large \text{w1 parameters} = 320 \times 800 = 256{,}000 $$

$$ \Large \text{w2 parameters} = 320 \times 800 = 256{,}000 $$

$$ \Large \text{w3 parameters} = 800 \times 320 = 256{,}000 $$

$$ \Large \text{FFN total} = 3 \times 256{,}000 = 768{,}000 \text{ multiply-adds per token} $$

For a full sequence of 512 tokens and 6 blocks:

$$ \Large 768{,}000 \times 512 \times 6 = 2{,}359{,}296{,}000 \text{ multiply-adds} $$

Counting the multiply-and-add as two floating-point operations gives 4,718,592,000 FLOPs, matching chapter 5's comparison.

### LayerNorm parameters

$$ \Large \text{per LayerNorm} = 320 + 320 = 640 $$

$$ \Large \text{12 block LayerNorms} = 12 \times 640 = 7{,}680 $$

$$ \Large \text{final LayerNorm} = 2 \times 320 = 640 $$

$$ \Large \text{all LayerNorms} = 7{,}680 + 640 = 8{,}320 $$

---

## Code you should remember

| File and lines | What it does |
|---|---|
| `hermitlm/training/model.py:54-66` | Pre-norm block with two residuals |
| `hermitlm/training/model.py:40-52` | Three-matrix SwiGLU FFN |
| `hermitlm/training/model.py:45-47` | Bias-free linear layers |
| `hermitlm/config.py:13` | `ffn_hidden = 800` |

---

**Next:** [Chapter 7 — The complete model](07_gpt_model.md)
