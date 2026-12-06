# Chapter 7 — The Complete Model

> *Six blocks, one embedding table, one shared output head. Add them up and you get 8,286,726 numbers.*

---

## The 5-year-old analogy

Think of the model as a sandwich:

1. **Bottom bread**: turn IDs into meaning vectors. Position enters later, inside attention.
2. **Filling**: six identical blocks of listen-and-think.
3. **Top bread**: one final normalization, then a lookup that produces 3,766 scores.

The score at position `t` is a guess for token `t+1`. The guess is a list of 3,766 numbers, not a word. Chapter 10 turns that list into a word.

```mermaid
flowchart TD
    A["idx: (B, T)"] --> B["tok_emb + dropout"]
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

`hermitlm/training/model.py:122-142`:

```python
122: class HermitLM(nn.Module):
123:     def __init__(self, config):
124:         super().__init__()
125:         self.config = config
126:
127:         self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
128:
129:         self.drop = nn.Dropout(config.dropout)
130:
131:         self.blocks = nn.ModuleList([
132:             Block(config) for _ in range(config.n_layers)
133:         ])
134:
135:         self.norm = nn.LayerNorm(config.d_model)
136:
137:         self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
138:
139:         # weight tying
140:         self.lm_head.weight = self.tok_emb.weight
141:
142:         self.apply(self._init_weights)
```

Every block is the same class from chapter 6. `n_layers = 6` means six copies with separate weights.

---

## Logits, not probabilities

The last Linear layer returns one score per token ID. These scores are logits. They can be negative, positive or large. They do not sum to one.

Softmax turns logits into probabilities. Temperature divides logits before softmax. A larger temperature flattens the distribution. A smaller one sharpens it.

The output head shares the token embedding matrix. This is weight tying. It saves 1,205,120 parameters and gives the decoder one table to learn.

## The forward pass

`model.py:163-190`:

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
172:
173:        for block in self.blocks:
174:            x = block(x, mask)
175:
176:        x = self.norm(x)
177:        logits = self.lm_head(x)
178:
179:        loss = None
180:        if targets is not None:
181:            loss = F.cross_entropy(
182:                logits.view(-1, self.config.vocab_size),
183:                targets.view(-1),
184:                ignore_index=self.config.pad_id
185:            )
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

Lines 180-185 compute cross-entropy with `ignore_index=pad_id`, but `hermitlm/training/train.py:233` and `243` call `model(x)` **without targets**, so `targets` is `None` and this loss is never used during SFT. The real loss is the masked mean in `train.py:51-61` (chapter 9). The internal path still helps tests and quick experiments.

---

## The parameter count, term by term

Notation: `V = 3,766`, `D = 320`, `L = 6`, `H = 8`, `F = 800`.

| Component | Calculation | Parameters |
|---|---|---:|
| Token embedding | `V × D = 3,766 × 320` | 1,205,120 |
| 6 × attention QKV | `6 × (D × 3D + 3D) = 6 × 308,160` | 1,848,960 |
| 6 × attention output | `6 × (D × D + D) = 6 × 102,720` | 616,320 |
| 6 × SwiGLU FFN | `6 × (3 × D × F) = 6 × 768,000` | 4,608,000 |
| 6 × learnable `β` | `6 × 1` | 6 |
| 12 block LayerNorms | `12 × (2 × D) = 12 × 640` | 7,680 |
| Final LayerNorm | `2 × D = 640` | 640 |
| LM head | tied to token embedding | 0 |
| **Total unique** | | **8,286,726** |
| Duplicate tied head in `state_dict` | `V × D` | +1,205,120 |
| **Raw checkpoint sum** | | **9,491,846** |

This matches `docs/02-architecture.md:22-37` exactly. If you want to check it yourself:

```python
from hermitlm.config import HermitConfig
from hermitlm.training.model import HermitLM
m = HermitLM(HermitConfig())
print(m.param_count())                       # with default vocab 2,833
print(sum(p.numel() for p in m.parameters()))
```

Set `vocab_size = 3766` first to reproduce the shipped count.

### Percentage breakdown

| Group | Parameters | Share |
|---|---:|---:|
| FFN | 4,608,000 | 55.61% |
| Attention | 2,465,280 | 29.75% |
| Token embedding | 1,205,120 | 14.54% |
| LayerNorms + `β` | 8,326 | 0.10% |

The FFN holds more than half the model. That is why `ffn_hidden = 800` is the largest single lever on model size.

---

## The ONNX wrapper

`model.py:265-282` exports both outputs in one pass:

```python
265: class ChatWithHidden(nn.Module):
266:     """ONNX export wrapper. Returns chat logits plus the last-token hidden state.
267:
268:     The hidden state feeds the probe decision model, so one shared artifact
269:     serves both chat generation and single-pass intent classification.
270:     """
...
277:     def forward(self, idx):
278:         if self.layer is None:
279:             _logits, _loss, hidden = self.model(idx, return_hidden=True)
280:             return _logits, hidden[:, -1, :]
281:         logits, hidden = self.model.forward_with_hidden_layers(idx)
282:         return logits, hidden[:, -1, self.layer, :]
```

`return_hidden=True` is enabled by the `forward` branch at `model.py:187-188`:

```python
187:        if return_hidden:
188:            return logits, loss, x
```

Here `x` is the output of the final LayerNorm, shape `(B, T, 320)`. Taking `[:, -1, :]` gives one 320-vector for the whole prompt. Chapter 12 fits linear intent heads on exactly that vector.

The shipped probe records `chosen_layer = 5`, so `scripts/export_onnx.py:24-31` sets `layer = 5` and the browser gets the hidden state after the sixth block (`model.py:281-282`).

---

## Generation method inside the model

`model.py:219-255` implements `generate()`. It is a simple loop over `max_new_tokens`; each step runs `forward`, takes the last position's logits, optionally filters by temperature and top-k, samples one ID, and appends it. Chapter 10 walks through it.

The method also restores the caller's training mode in a `finally` block (`model.py:252-253`), so calling `generate()` never leaves the model in eval mode.

---

## What is saved and what is learned

Every `nn.Parameter` enters the checkpoint and updates by the optimizer. Embeddings, attention weights, feed-forward weights, LayerNorm gains and biases belong here.

A buffer is saved but not trained. HermitLM builds its causal mask inside `forward`, so the mask is neither saved nor trained. Plain attributes hold settings such as `max_seq_len`.

The ONNX wrapper returns logits and the probe's hidden state (currently the output of block 6). The browser uses logits for sampling and that hidden state for the probe head.

## Math and calculations

### General parameter formula

$$ \Large \text{embedding parameters} = V D $$

$$ \Large \text{attention per block} = 4D^2 + 4D $$

$$ \Large \text{FFN per block} = 3 D F + 1 $$

$$ \Large \text{LayerNorm per block} = 4D $$

$$ \Large \text{total} = V D + L\left(4D^2 + 8D + 3 D F + 1\right) + 2D $$

Here `8D` is the 4D of attention biases plus the 4D of LayerNorm weights and biases in each block.
The extra `1` per block is the learnable Swish `β`.

Substituting `V=3766, D=320, L=6, F=800`:

$$ \Large \text{embedding} = 1{,}205{,}120 $$

$$ \Large \text{attention} = 2{,}465{,}280 $$

$$ \Large \text{FFN} = 4{,}608{,}000 $$

$$ \Large \text{LayerNorm} = 8{,}320 $$

$$ \Large \text{total} = 8{,}286{,}726 $$

### With a different FFN size

If `ffn_hidden` changed from 800 to 1,024:

$$ \Large \text{new FFN} = 6 \times 3 \times 320 \times 1{,}024 = 5{,}898{,}240 $$

$$ \Large \text{delta} = 5{,}898{,}240 - 4{,}608{,}000 = +1{,}290{,}240 $$

$$ \Large \text{new total} = 9{,}576{,}966 $$

### Size of one forward pass output

$$ \Large \text{logit values} = 1 \times 512 \times 3{,}766 = 1{,}932{,}288 $$

$$ \Large \text{logit bytes} = 1{,}932{,}288 \times 4 = 7{,}729{,}152 \approx 7.7 \text{ MB} $$

This is why the browser takes only the last position's 3,766 logits for sampling (`web/model.js:218-221`).

---

## Code you should remember

| File and lines | What it does |
|---|---|
| `hermitlm/training/model.py:122-142` | Full model constructor |
| `hermitlm/training/model.py:163-190` | Forward pass and optional internal loss |
| `hermitlm/training/model.py:192-217` | Per-layer hidden states for probe fitting |
| `hermitlm/training/model.py:257-262` | Unique parameter count and summary |
| `hermitlm/training/model.py:265-282` | ONNX wrapper returning logits + hidden state |
| `hermitlm/config.py:4-19` | All model hyperparameters |

---

**Next:** [Chapter 8 — Encoder-Decoder Architecture](08_encoder_decoder.md)
