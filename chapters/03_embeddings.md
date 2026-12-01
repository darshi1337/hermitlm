# Chapter 3 — Embeddings and Positions

> *A token ID is just a number. An embedding turns that number into a place in a 320-dimensional room.*

---

## The 5-year-old analogy

Imagine every Lego brick from chapter 2 gets two stickers:

1. a **meaning sticker**: where this piece belongs in a big room of ideas
2. a **seat sticker**: which position it occupies in the sentence

The model adds the two stickers together. Now the same word in two different seats has two slightly different vectors, so the model can tell "crab" at the start from "crab" at the end.

```mermaid
flowchart LR
    A["token ID 528<br/>'hello'"] --> B["tok_emb lookup<br/>(3,766 × 320)"]
    C["position 3"] --> D["pos_emb lookup<br/>(512 × 320)"]
    B --> E["add: 320 numbers"]
    D --> E
    E --> F["dropout p=0.1"]
    F --> G["first transformer block"]
```

---

## What an embedding is

A token ID is a label. A neural network cannot compare labels in a useful way. ID 528 and ID 170 are not close because they are numbers. Their meanings live in a different space.

An embedding table maps each ID to a 320-number vector. Think of a name tag that also carries a location. Words used in similar situations end up nearby. The model reads vectors, not IDs.

HermitLM has two tables. The token table has 3,766 rows. The position table has 512 rows. Adding them gives each token a meaning vector and a place in the sentence.

## The two embedding tables

`hermitlm/training/model.py:73-76`:

```python
73:        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
74:        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
75:
76:        self.drop = nn.Dropout(config.dropout)
```

With the shipped config:

| Table | Shape | Parameters | Calculation |
|---|---|---:|---|
| `tok_emb` | 3,766 × 320 | 1,205,120 | 3,766 × 320 |
| `pos_emb` | 512 × 320 | 163,840 | 512 × 320 |
| **Both** | — | **1,368,960** | 1,205,120 + 163,840 |

That is 16.2% of all 8,450,566 parameters. Chapter 7 accounts for the other 83.8%.

---

## The forward pass: adding meaning to position

`model.py:110-120`:

```python
110:    def forward(self, idx, targets=None, return_hidden=False):
111:        _B, T = idx.shape
112:
113:        pos = torch.arange(0, T, device=idx.device)
114:
115:        x = self.tok_emb(idx) + self.pos_emb(pos)
116:        x = self.drop(x)
117:
118:        # causal mask
119:        mask = torch.tril(torch.ones(T, T, device=idx.device)).bool()
120:        mask = mask.unsqueeze(0).unsqueeze(0)
```

Using the 10-token prompt from chapter 2:

| Step | Shape | Values |
|---|---|---|
| `idx` | `(1, 10)` | `[1, 81, 53, 528, 170, 2, 53, 1, 82, 53]` |
| `pos` | `(10,)` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` |
| `tok_emb(idx)` | `(1, 10, 320)` | one 320-vector per token ID |
| `pos_emb(pos)` | `(1, 10, 320)` | one 320-vector per seat |
| `x` | `(1, 10, 320)` | element-wise sum |

The addition is broadcast: position 0's vector is added to every batch row at sequence position 0, position 1's vector to position 1, and so on.

### A tiny numeric picture

The real vectors have 320 entries. A three-dimensional toy version shows the idea:

```text
tok_emb("hello") = [0.8, -0.2, 0.5]
pos_emb(3)       = [0.1,  0.4, -0.3]
x(3)             = [0.9,  0.2,  0.2]
```

The same `hello` at position 7 would use `pos_emb(7)` instead, producing a different `x`.

---

## How embeddings learn

Training starts with small random vectors. Each row comes from a normal distribution with standard deviation 0.02. At first, the vectors carry no meaning.

A training row supplies a correct next token. Cross-entropy pushes the matching logit up and the others down. Gradient descent changes the embedding rows that took part in the prediction. Words in similar contexts receive similar nudges.

After many steps, structure emerges. The crab model links `crab`, `sand` and `tank`. It does not learn a clean human map of English. At 8M parameters and crab chat data, that would be too much.

## Initialization: how small are the starting numbers?

`model.py:91-98`:

```python
91:    def _init_weights(self, m):
92:        if isinstance(m, nn.Linear):
93:            nn.init.normal_(m.weight, mean=0.0, std=0.02)
...
97:        elif isinstance(m, nn.Embedding):
98:            nn.init.normal_(m.weight, mean=0.0, std=0.02)
```

Every embedding starts as an independent sample from a normal distribution with:

$$ \Large \text{mean weight} = 0 $$

$$ \Large \text{standard deviation} = \sigma = 0.02 $$

$$ \Large \text{variance} = \sigma^2 = 0.0004 $$

About 68% of starting values land in `[−0.02, 0.02]` and about 95% in `[−0.04, 0.04]`. Training moves them from these small random values to useful directions.

---

## Dropout

`self.drop = nn.Dropout(0.1)` (`model.py:76`) randomly sets each of the 320 numbers in each position to zero with probability 0.1 during training, and scales the survivors by `1/(1−0.1) = 1.111…`.

For a 10-token prompt that is `10 × 320 = 3,200` values, so roughly 320 are zeroed on each forward pass. At evaluation time dropout is off (`model.eval()` in `runtime/inference.py:32`), so all values are used.

PPO and DPO force `dropout = 0.0` so old and new log-probabilities stay comparable. See `hermitlm/training/ppo.py:319` and `hermitlm/training/dpo.py:133`.

---

## Weight tying: one table, two jobs

`model.py:84-87`:

```python
84:        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
85:
86:        # weight tying
87:        self.lm_head.weight = self.tok_emb.weight
```

The same 3,766 × 320 matrix is used:

- by `tok_emb` to turn an ID into a vector
- by `lm_head` to turn the final hidden vector into 3,766 logits

```mermaid
flowchart LR
    A["token IDs"] --> B["tok_emb.weight<br/>3,766 × 320"]
    B --> C["hidden vectors"]
    C --> D["lm_head.weight = same tensor"]
    D --> E["logits: 3,766 scores"]
```

### Why tie?

1. It removes 1,205,120 parameters, about 12.5% of the raw checkpoint.
2. The model must use the same geometry for reading and writing words, which acts as a regularizer.

The cost: `param_count()` must count unique tensors. `model.py:208-209` does exactly that:

```python
208:    def param_count(self):
209:        return sum(p.numel() for p in self.parameters())
```

PyTorch returns the tied weight once, so the answer is 8,450,566, not 9,655,686.

---

## A vocabulary mismatch to know about

`hermitlm/config.py:6` still declares `vocab_size: int = 2833`, and the older web artifacts use 2,831. The shipped tokenizer has 3,766. `hermitlm/training/train.py:63-81` repairs this at startup:

```python
63: def sync_config_with_tokenizer(config, tokenizer_path):
64:     tokenizer = Tokenizer.from_file(tokenizer_path)
65:     vocab_size = tokenizer.get_vocab_size()
66:
67:     if config.vocab_size != vocab_size:
68:         print(
69:             f"Tokenizer vocab size is {vocab_size}; "
70:             f"overriding config vocab_size={config.vocab_size}"
71:         )
72:         config.vocab_size = vocab_size
```

It also overwrites `pad_id`, `bos_id` and `eos_id` from the tokenizer's special tokens. The same override happens in `runtime/inference.py:21-28` and in the probe loader.

---

## Quick mind-test

Take token ID 170 (`Ġcrab`). Its embedding is a 320-number vector. Position ID 3 adds another 320-number vector. What shape reaches the first block?

The answer is `(320,)`. The vectors have the same shape, so addition keeps 320 numbers. The batch dimension makes it `(1, 320)` for one prompt, or `(B, T, 320)` for a batch.

## Math and calculations

### Embedding parameter count

$$ \Large P_{\text{tokens}} = 3{,}766 \times 320 = 1{,}205{,}120 $$

$$ \Large P_{\text{positions}} = 512 \times 320 = 163{,}840 $$

$$ \Large P_{\text{embeddings}} = 1{,}205{,}120 + 163{,}840 = 1{,}368{,}960 $$

### Fraction of the model

$$ \Large \text{embedding share} = \frac{1{,}368{,}960}{8{,}450{,}566} = 0.16200 = 16.2\% $$

### Saved by weight tying

$$ \Large \text{untied parameter count} = 8{,}450{,}566 + 1{,}205{,}120 = 9{,}655{,}686 $$

$$ \Large \text{saved by tying} = \frac{1{,}205{,}120}{9{,}655{,}686} = 12.5\% $$

### Dropout scaling

With keep probability `p_keep = 0.9`, surviving activations are multiplied by:

$$ \Large \text{dropout scale} = \frac{1}{p_{\text{keep}}} = \frac{1}{0.9} = 1.111\ldots $$

This keeps the expected value of the layer unchanged during training.

### Values seen by the model

$$ \Large \text{tokens per batch} = 32 \times 512 = 16{,}384 $$

$$ \Large \text{values per batch} = 16{,}384 \times 320 = 5{,}242{,}880 $$

$$ \Large \text{expected zeros} = 0.1 \times 5{,}242{,}880 = 524{,}288 $$

Real rows are short (about 20 words, well under 512 tokens), so the true number is smaller.

---

## Code you should remember

| File and lines | What it does |
|---|---|
| `hermitlm/training/model.py:73-76` | The two embedding tables and dropout |
| `hermitlm/training/model.py:110-120` | Embedding lookup, addition, causal mask |
| `hermitlm/training/model.py:84-87` | Weight tying |
| `hermitlm/training/model.py:91-98` | Normal initialization with σ = 0.02 |
| `hermitlm/training/train.py:63-81` | Override IDs from the tokenizer |

---

**Next:** [Chapter 4 — Positional encoding and RoPE](04_positional_encoding.md)
