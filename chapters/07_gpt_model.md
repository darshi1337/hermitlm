# Chapter 7 — The Complete Model

> *Six blocks, two embedding tables, one shared output head. Add them up and you get 8,450,566 numbers.*

---

## The 5-year-old analogy

Think of the model as a sandwich:

1. **Bottom bread**: turn IDs into vectors with meaning and position.
2. **Filling**: six identical blocks of listen-and-think.
3. **Top bread**: one final normalization, then a lookup that produces 3,766 scores.

The score at position `t` is a guess for token `t+1`. The guess is a list of 3,766 numbers, not a word. Chapter 9 turns that list into a word.

```mermaid
flowchart TD
    A["idx: (B, T)"] --> B["tok_emb + pos_emb + dropout"]
    B --> C["Block 1"]
    C --> D["Block 2"]
    D --> E["... Block 6"]
    E --> F["final LayerNorm"]
    F --> G["lm_head: tied to tok_emb"]
    G --> H["logits: (B, T, 3,766)"]
    F --> I["hidden: (B, T, 320) for probes"]
```

---

## The config is the recipe

`HermitConfig` fixes every tensor shape. `d_model=320` sets the width. `n_layers=6` sets the depth. `n_heads=8` splits the width into 40 dimensions per head. `ffn_hidden=800` sets the feed-forward width.

Change one field and the whole model changes. Doubling `d_model` roughly quadruples the attention and feed-forward weights. The parameter section below shows each term.

Training reads the same file and overrides the vocabulary from the tokenizer. That check stops a stale config from building the wrong output head.

## The constructor

`hermitlm/training/model.py:68-99`:

```python
68: class HermitLM(nn.Module):
69:     def __init__(self, config):
70:         super().__init__()
71:         self.config = config
72:
73:         self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
74:         self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
75:
76:         self.drop = nn.Dropout(config.dropout)
77:
78:         self.blocks = nn.ModuleList([
79:             Block(config) for _ in range(config.n_layers)
80:         ])
81:
82:         self.norm = nn.LayerNorm(config.d_model)
83:
84:         self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
85:
86:         # weight tying
87:         self.lm_head.weight = self.tok_emb.weight
88:
89:         self.apply(self._init_weights)
```

Every block is the same class from chapter 6. `n_layers = 6` means six copies with separate weights.

---

## Logits, not probabilities

The last Linear layer returns one score per token ID. These scores are logits. They can be negative, positive or large. They do not sum to one.

Softmax turns logits into probabilities. Temperature divides logits before softmax. A larger temperature flattens the distribution. A smaller one sharpens it.

The output head shares the token embedding matrix. This is weight tying. It saves 1,207,680 parameters and gives the decoder one table to learn.

## The forward pass

`model.py:110-139`:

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
121:
122:        for block in self.blocks:
123:            x = block(x, mask)
124:
125:        x = self.norm(x)
126:        logits = self.lm_head(x)
127:
128:        loss = None
129:        if targets is not None:
130:            loss = F.cross_entropy(
131:                logits.view(-1, self.config.vocab_size),
132:                targets.view(-1),
133:                ignore_index=self.config.pad_id
134:            )
```

For the 10-token prompt from chapter 2 with batch size 1:

| Step | Shape |
|---|---|
| `idx` | `(1, 10)` |
| after embeddings | `(1, 10, 320)` |
| after 6 blocks | `(1, 10, 320)` |
| after final norm | `(1, 10, 320)` |
| `logits` | `(1, 10, 3,766)` |

At position 9 (the last token, `\n` after `assistant`), the 3,766 logits are the model's guess for the first token of the reply.

### A note about the internal loss

Lines 128-134 compute cross-entropy with `ignore_index=pad_id`, but `hermitlm/training/train.py:204` calls `model(x)` **without targets**, so `targets` is `None` and this loss is never used during SFT. The real loss is the masked mean in `train.py:51-61` (chapter 8). The internal path still helps tests and quick experiments.

---

## The parameter count, term by term

Notation: `V = 3,766`, `D = 320`, `L = 6`, `H = 8`, `F = 800`, `P = 512`.

| Component | Calculation | Parameters |
|---|---|---:|
| Token embedding | `V × D = 3,766 × 320` | 1,205,120 |
| Position embedding | `P × D = 512 × 320` | 163,840 |
| 6 × attention QKV | `6 × (D × 3D + 3D) = 6 × 308,160` | 1,848,960 |
| 6 × attention output | `6 × (D × D + D) = 6 × 102,720` | 616,320 |
| 6 × SwiGLU FFN | `6 × (3 × D × F) = 6 × 768,000` | 4,608,006 |
| 6 × learnable `β` | `6 × 1` | 6 |
| 12 block LayerNorms | `12 × (2 × D) = 12 × 640` | 7,680 |
| Final LayerNorm | `2 × D = 640` | 640 |
| LM head | tied to token embedding | 0 |
| **Total unique** | | **8,450,566** |
| Duplicate tied head in `state_dict` | `V × D` | +1,205,120 |
| **Raw checkpoint sum** | | **9,655,686** |

This matches `docs/02-architecture.md:22-37` exactly. If you want to check it yourself:

```python
from hermitlm.config import HermitConfig
from hermitlm.training.model import HermitLM
m = HermitLM(HermitConfig())
print(m.param_count())                       # with default vocab 2,833
print(sum(p.numel() for p in m.parameters()))
```

Set `vocab_size = 3774` first to reproduce the shipped count.

### Percentage breakdown

| Group | Parameters | Share |
|---|---:|---:|
| FFN | 4,608,006 | 54.5% |
| Attention | 2,465,280 | 29.2% |
| Token embedding | 1,205,120 | 14.3% |
| Position embedding | 163,840 | 1.9% |
| LayerNorms | 8,320 | 0.1% |

The FFN holds more than half the model. That is why `ffn_hidden = 800` is the largest single lever on model size.

---

## The ONNX wrapper

`model.py:216-233` exports both outputs in one pass:

```python
216: class ChatWithHidden(nn.Module):
217:     """ONNX export wrapper. Returns chat logits plus the last-token hidden state.
218:
219:     The hidden state feeds the probe decision model, so one shared artifact
220:     serves both chat generation and single-pass intent classification.
221:     """
...
228:     def forward(self, idx):
229:         if self.layer is None:
230:             _logits, _loss, hidden = self.model(idx, return_hidden=True)
231:             return _logits, hidden[:, -1, :]
232:         logits, hidden = self.model.forward_with_hidden_layers(idx)
233:         return logits, hidden[:, -1, self.layer, :]
```

`return_hidden=True` is enabled by the `forward` branch at `model.py:136-137`:

```python
136:        if return_hidden:
137:            return logits, loss, x
```

Here `x` is the output of the final LayerNorm, shape `(B, T, 320)`. Taking `[:, -1, :]` gives one 320-vector for the whole prompt. Chapter 11 fits linear intent heads on exactly that vector.

The shipped probe has no `selection` key, so `layer = None` in `scripts/export_onnx.py:24-31` and the browser gets the **last layer** hidden state.

---

## Generation method inside the model

`model.py:170-206` implements `generate()`. It is a simple loop over `max_new_tokens`; each step runs `forward`, takes the last position's logits, optionally filters by temperature and top-k, samples one ID, and appends it. Chapter 9 walks through it.

The method also restores the caller's training mode in a `finally` block (`model.py:203-204`), so calling `generate()` never leaves the model in eval mode.

---

## What is saved and what is learned

Every `nn.Parameter` enters the checkpoint and updates by the optimizer. Embeddings, attention weights, feed-forward weights, LayerNorm gains and biases belong here.

A buffer is saved but not trained. HermitLM builds its causal mask inside `forward`, so the mask is neither saved nor trained. Plain attributes hold settings such as `max_seq_len`.

The ONNX wrapper returns logits and the final hidden state. The browser uses logits for sampling and the hidden state for the probe head.

## Math and calculations

### General parameter formula

$$ \Large \text{embedding parameters} = V D + P_{\max} D $$

$$ \Large \text{attention per block} = 4D^2 + 4D $$

$$ \Large \text{FFN per block} = 3 D F + 1 $$

$$ \Large \text{LayerNorm per block} = 4D $$

$$ \Large \text{total} = V D + P_{\max} D + L\left(4D^2 + 8D + 3 D F + 1\right) + 2D $$

Here `8D` is the 4D of attention biases plus the 4D of LayerNorm weights and biases in each block.
The extra `1` per block is the learnable Swish `β`.

Substituting `V=3774, D=320, P_max=512, L=6, F=800`:

$$ \Large \text{embedding} = 1{,}205{,}120 + 163{,}840 = 1{,}368{,}960 $$

$$ \Large \text{attention} = 2{,}465{,}280 $$

$$ \Large \text{FFN} = 4{,}608{,}000 $$

$$ \Large \text{LayerNorm} = 8{,}320 $$

$$ \Large \text{total} = 8{,}450{,}566 $$

### With a different FFN size

If `ffn_hidden` changed from 800 to 1,024:

$$ \Large \text{new FFN} = 6 \times 3 \times 320 \times 1{,}024 = 5{,}898{,}240 $$

$$ \Large \text{delta} = 5{,}898{,}240 - 4{,}608{,}000 = +1{,}290{,}240 $$

$$ \Large \text{new total} = 9{,}743{,}360 $$

### Size of one forward pass output

$$ \Large \text{logit values} = 1 \times 512 \times 3{,}766 = 1{,}932{,}288 $$

$$ \Large \text{logit bytes} = 1{,}932{,}288 \times 4 = 7{,}729{,}152 \approx 7.7 \text{ MB} $$

This is why the browser takes only the last position's 3,766 logits for sampling (`web/model.js:218-221`).

---

## Code you should remember

| File and lines | What it does |
|---|---|
| `hermitlm/training/model.py:68-99` | Full model constructor |
| `hermitlm/training/model.py:110-139` | Forward pass and optional internal loss |
| `hermitlm/training/model.py:141-168` | Per-layer hidden states for probe fitting |
| `hermitlm/training/model.py:208-213` | Unique parameter count and summary |
| `hermitlm/training/model.py:216-233` | ONNX wrapper returning logits + hidden state |
| `hermitlm/config.py:4-19` | All model hyperparameters |

---

**Next:** [Chapter 8 — Data and training](08_training.md)
