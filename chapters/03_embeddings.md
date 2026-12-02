# Chapter 3 — Embeddings and Positions

> *A token ID is just a number. An embedding turns that number into a place in a 320-dimensional room.*

---

## The 5-year-old analogy

Imagine every Lego brick from chapter 2 gets a **meaning sticker**: where this piece belongs in a big room of ideas. That sticker is the token embedding.

The model does not add a second "seat" sticker. Instead, chapter 4 rotates each token's query and key by an angle that depends on its seat. Position enters the attention math, not the embedding vector.

```mermaid
flowchart LR
    A["token ID 528<br/>'hello'"] --> B["tok_emb lookup<br/>(3,766 × 320)"]
    B --> C["dropout p=0.1"]
    C --> D["first transformer block"]
    D -.-> E["RoPE inside attention<br/>(chapter 4)"]
```

---

## What an embedding is

A token ID is a label. A neural network cannot compare labels in a useful way. ID 528 and ID 170 are not close because they are numbers. Their meanings live in a different space.

An embedding table maps each ID to a 320-number vector. Think of a name tag that also carries a location. Words used in similar situations end up nearby. The model reads vectors, not IDs.

HermitLM has one embedding table. It has 3,766 rows, one per token ID, and turns each ID into a 320-number meaning vector. Positions are handled later, inside attention, by RoPE (chapter 4).

## The token embedding table

`hermitlm/training/model.py:122-129`:

```python
122: class HermitLM(nn.Module):
123:     def __init__(self, config):
124:         super().__init__()
125:         self.config = config
126:
127:         self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
128:
129:         self.drop = nn.Dropout(config.dropout)
```

With the shipped config:

| Table | Shape | Parameters | Calculation |
|---|---|---:|---|
| `tok_emb` | 3,766 × 320 | 1,205,120 | 3,766 × 320 |

That is 14.5% of all 8,286,726 parameters. Chapter 7 accounts for the other 85.5%.

---

## The forward pass: lookup, then dropout

`model.py:163-171`:

```python
163:    def forward(self, idx, targets=None, return_hidden=False):
164:        _B, T = idx.shape
165:
166:        x = self.tok_emb(idx)
167:        x = self.drop(x)
168:
169:        # causal mask
170:        mask = torch.tril(torch.ones(T, T, device=idx.device)).bool()
171:        mask = mask.unsqueeze(0).unsqueeze(0)
```

Using the 10-token prompt from chapter 2:

| Step | Shape | Values |
|---|---|---|
| `idx` | `(1, 10)` | `[1, 81, 53, 528, 170, 2, 53, 1, 82, 53]` |
| `tok_emb(idx)` | `(1, 10, 320)` | one 320-vector per token ID |
| `x` | `(1, 10, 320)` | the same vectors after dropout |

The lookup is a table read. Sequence position does not change the vector: the first `hello` and the second `hello` in a prompt start with the same 320 numbers. Their **seat** is injected later, when attention rotates queries and keys.

### A tiny numeric picture

The real vectors have 320 entries. A three-dimensional toy version shows the idea:

```text
tok_emb("hello") = [0.8, -0.2, 0.5]
tok_emb("crab")  = [0.1,  0.4, -0.3]
```

Every occurrence of `hello` looks up the same row. RoPE makes the two occurrences behave differently inside attention, even though their embedding rows are identical.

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

1. It removes 1,205,120 parameters, about 12.7% of the raw checkpoint.
2. The model must use the same geometry for reading and writing words, which acts as a regularizer.

The cost: `param_count()` must count unique tensors. `model.py:208-209` does exactly that:

```python
208:    def param_count(self):
209:        return sum(p.numel() for p in self.parameters())
```

PyTorch returns the tied weight once, so the answer is 8,286,726, not 9,491,846.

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

Take token ID 170 (`Ġcrab`). Its embedding is a 320-number vector. Position 3 does not add a second vector. What shape reaches the first block?

The answer is `(320,)`. The batch dimension makes it `(1, 320)` for one prompt, or `(B, T, 320)` for a batch. Position enters inside the block when RoPE rotates the query and key.

## Math and calculations

### Embedding parameter count

$$ \Large P_{\text{tokens}} = 3{,}766 \times 320 = 1{,}205{,}120 $$

$$ \Large P_{\text{positions}} = 0 $$

RoPE stores only fixed cosine and sine buffers, so it adds no trainable position table.

### Fraction of the model

$$ \Large \text{embedding share} = \frac{1{,}205{,}120}{8{,}286{,}726} = 0.14543 = 14.5\% $$

### Saved by weight tying

$$ \Large \text{untied parameter count} = 8{,}286{,}726 + 1{,}205{,}120 = 9{,}491{,}846 $$

$$ \Large \text{saved by tying} = \frac{1{,}205{,}120}{9{,}491{,}846} = 12.7\% $$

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
| `hermitlm/training/model.py:122-129` | Token embedding table and dropout |
| `hermitlm/training/model.py:163-171` | Embedding lookup, dropout, causal mask |
| `hermitlm/training/model.py:137-140` | Weight tying |
| `hermitlm/training/model.py:144-151` | Normal initialization with σ = 0.02 |
| `hermitlm/training/train.py:63-81` | Override IDs from the tokenizer |

---

**Next:** [Chapter 4 — Positional Encoding and RoPE](04_positional_encoding.md)
