# Chapter 4 — Positional Encoding and RoPE

> *Tokens arrive in a line. Attention does not know the line exists. Position information has to be added somehow.*

---

## The 5-year-old analogy

Imagine a row of chairs.

- The **token embedding** tells you *who* is sitting: a crab, a bubble, a question mark.
- The **position** tells you *which chair* they sit in.

Without the chair number, "crab eats sand" and "sand eats crab" look like the same bag of words. Every token needs a seat label.

There are two broad ways to give that label:

1. **Absolute positions** — label chair 0, chair 1, chair 2, … and add that label to the guest.
2. **Relative positions** — do not label chairs globally; instead teach the model how far apart any two guests are.

HermitLM uses method 2: every attention block applies **RoPE** (Rotary Position Embedding).

---

## The alternative: learned absolute positions

The simplest version of method 1 gives every seat its own learned 320-vector. Before the RoPE retrain, HermitLM stored exactly that table:

$$ \Large \text{position parameters} = 512 \times 320 = 163{,}840 $$

The forward pass added it to the token embedding:

$$ \Large x_i = \text{token embedding}_i + \text{position embedding}_i $$

Position `0` had one learned vector, position `1` another, and so on up to `511`. That works inside a fixed 512-token window, but it has two costs: the table is pure parameter overhead, and the model has no direct rule saying "these two tokens are 3 apart". RoPE removes both.

---

## Before rotation: where Q and K come from

RoPE rotates **queries** and **keys**, so it helps to see how they are built. Chapter 5 walks through attention in full; this is just the part RoPE touches.

Each block receives a tensor `x` of shape `(B, T, 320)`: batch size, sequence length, hidden width. One linear layer produces all three projections at once:

$$ \Large \text{QKV} = x W_{\text{qkv}} + b_{\text{qkv}} $$

`W_qkv` has shape `320 × 960` because it stacks three 320-wide results. The tensor is reshaped into heads:

$$ \Large \text{QKV} \in \mathbb{R}^{B \times T \times 3 \times H \times d_{\text{head}}} $$

with `H = 8` heads and `d_head = 40`. After permuting, the three pieces are:

$$ \Large Q, K, V \in \mathbb{R}^{B \times H \times T \times 40} $$

- `Q` is the **query**: "what am I looking for?"
- `K` is the **key**: "what do I have to offer?"
- `V` is the **value**: "here is my content."

Every token position gets one query, one key and one value in every head. The unrotated attention score is:

$$ \Large \text{score}_{ij} = \frac{Q_i \cdot K_j}{\sqrt{40}} $$

RoPE steps in **just before this dot product**. It replaces `Q` and `K` with rotated versions; `V` is left alone.

### What the projection actually computes

A linear layer is a learned table of numbers. Written separately, the three projections are:

$$ \Large Q = x W_q^{\top} + b_q $$

$$ \Large K = x W_k^{\top} + b_k $$

$$ \Large V = x W_v^{\top} + b_v $$

Each row of `W_q` is one pattern a token can "ask about". Multiplying the token vector `x` by that row produces a single number: how strongly this token matches that pattern. The 320 numbers in `Q` are 320 such matches. After the head split, each head owns 40 of them.

`W_k` is a **different** learned table. That matters: "what I am looking for" and "what I have to offer" are different questions, so queries and keys need separate projections.

In code the three tables are stacked into one `W_qkv` of shape `320 × 960`, so a single matrix multiply produces all three results. They are then cut apart and reshaped:

| Step | Shape | Meaning |
|---|---|---|
| `x` | `(B, T, 320)` | hidden vector for every token |
| `x @ W_qkv.T` | `(B, T, 960)` | three 320-wide results concatenated |
| reshape | `(B, T, 3, 8, 40)` | split into Q/K/V and 8 heads of 40 |
| permute | `(3, B, 8, T, 40)` | head-first layout for attention |

The weights are not handwritten. They start small and random, then gradient descent shapes them into useful pattern detectors during training.

#### A four-dimensional example

Shrink the model to `d_model = 4`, `H = 2`, `d_head = 2`. Take one token:

$$ \Large x = [1, 0, 2, -1] $$

Let the query rows be `[1,0,0,0]`, `[0,1,0,0]`, `[0,0,1,0]`, `[0,0,0,1]` and the key rows be `[0,1,0,0]`, `[1,0,0,0]`, `[0,0,0,1]`, `[0,0,1,0]`.

$$ \Large Q = [1, 0, 2, -1] $$

$$ \Large K = [0, 1, -1, 2] $$

Split into two heads:

$$ \Large \text{head}_0: q = [1, 0], k = [0, 1] $$

$$ \Large \text{head}_1: q = [2, -1], k = [-1, 2] $$

The raw scores are `0` and `−4`; divided by `√2` they become `0` and `−2.83`. The second head sees a strong mismatch for this pair. With real trained weights and 40 dimensions per head, those scores become meaningful match signals.

## The core idea of RoPE

**RoPE** stands for **Rotary Position Embedding**.

Instead of adding a position vector to the token, RoPE **rotates the query and key vectors** by an angle that depends on their position. Values `V` are left alone.

For a query at position `m`:

$$ \Large q'_m = R(m) q_m $$

For a key at position `n`:

$$ \Large k'_n = R(n) k_n $$

Then the attention score is computed with the rotated vectors:

$$ \Large \text{score}(m,n) = (q'_m)^\top k'_n $$

That is the whole trick. Rotation changes the vector, but it preserves its length, so it does not destroy the information the head learned.

---

## The mathematics, step by step

### Step 1 — Split each head into pairs

A head has `d_head = 40` dimensions in HermitLM, i.e. 20 pairs. Take pair `i`, made of dimensions `2i` and `2i + 1`.

Treat the pair as a complex number:

$$ \Large z_i = q_{2i} + i\,q_{2i+1} $$

Here `i` is the imaginary unit, not an index.

### Step 2 — Rotate by an angle proportional to position

Multiply by a complex exponential:

$$ \Large z'_i = z_i\,e^{i m \theta_i} $$

In real coordinates, that is just a 2D rotation:

$$ \Large q'_{2i} = q_{2i}\cos(m\theta_i) - q_{2i+1}\sin(m\theta_i) $$

$$ \Large q'_{2i+1} = q_{2i}\sin(m\theta_i) + q_{2i+1}\cos(m\theta_i) $$

The same formulas apply to `k`.

### Step 3 — Choose per-pair frequencies

Different pairs rotate at different speeds:

$$ \Large \theta_i = 10000^{-2i/d_{\text{head}}} $$

- Early pairs have large `θ` and rotate quickly. They encode fine, local order.
- Late pairs have tiny `θ` and rotate slowly. They encode long-range order.

With `d_head = 40`, there are 20 frequencies. The first is `1` radian per position; the last is about `0.000158` radians per position.

### Step 4 — Watch absolute positions cancel

Rotations compose neatly:

$$ \Large R_m^\top = R_{-m} $$

$$ \Large R_m^\top R_n = R_{n-m} $$

Therefore:

$$ \Large (R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k $$

The attention score depends only on `n - m`, the **distance between the tokens**, not on their absolute chair numbers. That is the famous relative property of RoPE.

### Why rotation is the useful operation

Rotation is not chosen because it looks elegant. It gives four concrete benefits.

**1. It preserves meaning strength.** Rotation is an orthogonal transform, so it never changes a vector's length:

$$ \Large \lVert R_m q \rVert = \lVert q \rVert $$

The query keeps its semantic magnitude; only its direction carries position. Adding a position vector would change both direction and length, mixing position into how strongly a token sticks out.

**2. It matches what attention consumes.** Attention is built from dot products. Because both `Q` and `K` are rotated, their inner product automatically contains the relative offset, as derived above. No extra position bias has to be learned.

**3. Many frequencies give a rich code.** Fast pairs separate nearby tokens; slow pairs separate distant tokens. Together, 20 pairs form a smooth position fingerprint instead of one coarse integer ID.

**4. No learned position table is needed.** RoPE uses sine and cosine, so the 512 × 320 position embedding table disappears.

Think of each query and key as a clock hand. Rotating the hands by position-dependent amounts does not change their lengths. The angle between two hands encodes how far apart the positions are, and the dot product reads that angle.

---

## A tiny worked example

Use a toy head with `d_head = 4`, so two pairs, and frequencies `θ = [1, 0.01]`.

Let both query and key start as `[1, 0, 1, 0]`.

| Query position `m` | Key position `n` | Offset `n - m` | Dot product |
|---:|---:|---:|---:|
| 0 | 3 | 3 | 0.0096 |
| 2 | 5 | 3 | 0.0096 |
| 10 | 13 | 3 | 0.0096 |

Shift both tokens by the same amount and the score stays the same. That is the relative property in action.

For the first row, the rotated key is approximately `[-0.9900, 0.1411, 0.9996, 0.0300]`; dotting with the unrotated query gives `0.0096`.

---

## How it is implemented

Most libraries use the "half-split" form rather than interleaved pairs. Define:

$$ \Large \text{rotate half}(x) = \left[-x_{\text{second half}},\, x_{\text{first half}}\right] $$

Then precompute cosine and sine tables of shape `(max_seq_len, d_head)` and apply:

$$ \Large q' = q \odot \cos + \text{rotate half}(q) \odot \sin $$

$$ \Large k' = k \odot \cos + \text{rotate half}(k) \odot \sin $$

```python
def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len, base=10000.0):
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, q, k):
        # q, k: (batch, heads, seq_len, head_dim)
        seq_len = q.size(-2)
        cos = self.cos_cached[:seq_len].to(q.dtype)
        sin = self.sin_cached[:seq_len].to(q.dtype)
        return (
            q * cos + rotate_half(q) * sin,
            k * cos + rotate_half(k) * sin,
        )
```

This is the real implementation in `hermitlm/training/model.py:9-49`. The cosine and sine tables are registered with `persistent=False`, so they move with the model but are not saved in the checkpoint. They are rebuilt from the config at load time.

Practical details:

- Apply RoPE **after** the `Q` and `K` linear projections and the head reshape.
- Apply it at **every** transformer block, not just once.
- `V` is not rotated.
- There is no `pos_emb` table.
- The 512-token truncation still applies; RoPE does not magically give unlimited context, though its relative structure often extrapolates better than learned absolute positions.

---

## Comparison

| Method | What it does | Strength | Weakness |
|---|---|---|---|
| Learned absolute | Add a learned vector per position | Simple, works well in-window | No explicit relative rule; fixed window |
| Sinusoidal absolute | Add fixed sine/cosine waves | Deterministic, some extrapolation | Less flexible than learned |
| RoPE | Rotate `Q` and `K` by position-dependent angles | Attention depends on relative distance | Needs architectural change and retraining |

---

## Does HermitLM use RoPE?

**Yes.** Every attention block constructs a `RotaryEmbedding` for its 40-dimensional heads and rotates queries and keys after the head reshape (`hermitlm/training/model.py:62` and `72-73`). The learned position table is gone.

That changes the parameter count:

$$ \Large \text{old total} = 8{,}450{,}566 $$

$$ \Large \text{removed table} = 163{,}840 $$

$$ \Large \text{new total} = 8{,}286{,}726 $$

The retrain rebuilt everything that depends on the model's hidden states:

1. SFT weights. The old checkpoint stored a `pos_emb.weight` tensor and cannot load into the RoPE model.
2. Intent probes and the tool-routing probe.
3. Yes-score auxiliary heads, the probe prior and the conformal thresholds.
4. Evaluation reports, ONNX export, quantized weights and `web/probe.json`.

The RoPE model keeps the same 512-token window; the change is how position enters attention, not how much context the model accepts.

---

## Math and calculations

### Parameters removed by RoPE

$$ \Large \text{removed position table} = 512 \times 320 = 163{,}840 $$

$$ \Large \text{trainable RoPE parameters} = 0 $$

### Head pairs in this model

$$ \Large \text{pairs per head} = \frac{d_{\text{head}}}{2} = \frac{40}{2} = 20 $$

### Highest frequency

$$ \Large \theta_0 = 10000^{0} = 1 $$

### Lowest frequency

$$ \Large \theta_{19} = 10000^{-38/40} \approx 0.000158 $$

### Relative score identity

$$ \Large (R_m q)^\top (R_n k) = q^\top R_{n-m} k $$

---

## Code you should remember

- `hermitlm/training/model.py:9-12` — `rotate_half`.
- `hermitlm/training/model.py:15-49` — `RotaryEmbedding` and its cached cosine/sine tables.
- `hermitlm/training/model.py:62` — every attention block owns a rotary module.
- `hermitlm/training/model.py:72-73` — `Q` and `K` are rotated before the score.
- `hermitlm/tools/decision_model.py` — `max_seq_len` truncation on the rendered prompt.
- Chapter 3 — the token embedding table.
- Chapter 5 — attention, where RoPE sits.

---

**Next:** [Chapter 5 — Attention: The Secret Sauce](05_attention.md)
