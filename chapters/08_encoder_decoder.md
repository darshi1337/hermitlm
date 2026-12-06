# Chapter 8 — Encoder-Decoder Architecture

> *A decoder-only model reads its own past. An encoder-decoder model reads a whole source, then writes an answer.*

---

## The 5-year-old analogy

Imagine you ask a crab to translate a note.

A decoder-only crab reads the note and starts guessing the answer. It can look back at the note, word by word, but it never makes a separate plan. It just keeps talking.

An encoder-decoder crab works in two steps. First it reads the whole note and writes a private summary. Then it writes the answer while it keeps glancing at that summary. The summary is the **encoded source**. The glancing is **cross-attention**.

The chat model in chapter 7 is the first kind. This chapter adds the second kind beside it. A checkpoint has been trained and lives at `checkpoints/encoder_decoder.pt`; the chat runtime still uses the decoder-only model.

```mermaid
flowchart LR
A["source IDs"] --> B["token embedding"]
B --> C["4 encoder blocks"]
C --> D["encoded source"]
D --> E["cross-attention"]
F["target IDs so far"] --> G["causal self-attention"]
G --> E
E --> H["FFN"]
H --> I["logits for the next token"]
```

---

## What changes from the chat model

The chat model has one stack of blocks. Every block attends to earlier tokens through a causal mask. The encoder-decoder model has two stacks.

| Part | Sees | Mask | Job |
|---|---|---|---|
| Encoder block | The whole source | Padding only | Build a source summary |
| Decoder self-attention | Earlier target tokens | Causal plus padding | Keep the answer in order |
| Cross-attention | The encoded source | Source padding only | Bring source facts into the answer |
| FFN | One token at a time | None | Add non-linearity |

The encoder can look both left and right inside the source. That makes it good at translation and summarization, where the whole input matters before any output is written.

---

## The config

`hermitlm/config.py:26-47` defines the new recipe:

```python
26: class EncoderDecoderConfig:
33:     vocab_size: int = 3766
34:     max_seq_len: int = 512
36:     d_model: int = 320
37:     n_heads: int = 8
38:     ffn_hidden: int = 800
40:     n_encoder_layers: int = 4
41:     n_decoder_layers: int = 4
43:     dropout: float = 0.1
44:     use_rope: bool = True
45:     tie_embeddings: bool = True
```

The widths match the chat model. Only depth changes. Four encoder blocks and four decoder blocks give the model room to read and then write.

---

## The encoder block

`hermitlm/training/encoder_decoder.py:40-53`:

```python
40: class EncoderBlock(nn.Module):
41:     """Self-attention and FFN with pre-norm residuals. No causal mask."""
43:     def __init__(self, config: EncoderDecoderConfig):
44:         super().__init__()
45:         self.norm1 = nn.LayerNorm(config.d_model)
46:         self.attn = Attention(config)
47:         self.norm2 = nn.LayerNorm(config.d_model)
48:         self.ffn = FFN(config)
50:     def forward(self, x, src_mask):
51:         x = x + self.attn(self.norm1(x), src_mask)
52:         x = x + self.ffn(self.norm2(x))
53:         return x
```

This is the same pre-norm block from chapter 6 with one change. The attention call receives only a padding mask. No lower-triangular mask appears, so token 3 can use token 5.

---

## Cross-attention, line by line

`hermitlm/training/encoder_decoder.py:56-89`:

```python
56: class CrossAttention(nn.Module):
57:     """Q comes from the decoder; K and V come from the encoded source."""
59:     def __init__(self, config: EncoderDecoderConfig):
60:         super().__init__()
61:         self.n_heads = config.n_heads
62:         self.head_dim = config.d_model // config.n_heads
63:         self.q = nn.Linear(config.d_model, config.d_model)
64:         self.kv = nn.Linear(config.d_model, 2 * config.d_model)
65:         self.out = nn.Linear(config.d_model, config.d_model)
66:         self.dropout = nn.Dropout(config.dropout)
68:     def forward(self, x, memory, src_mask=None):
74:         b, t, c = x.shape
75:         s = memory.size(1)
77:         q = self.q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
78:         kv = self.kv(memory).view(b, s, 2, self.n_heads, self.head_dim)
79:         kv = kv.permute(2, 0, 3, 1, 4)
80:         k, v = kv[0], kv[1]
82:         attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
83:         if src_mask is not None:
84:             attn = attn.masked_fill(~src_mask, float("-inf"))
85:         attn = self.dropout(F.softmax(attn, dim=-1))
87:         out = attn @ v
88:         out = out.transpose(1, 2).contiguous().view(b, t, c)
89:         return self.out(out)
```

`q` has length `t`, the number of target tokens so far. `k` and `v` have length `s`, the number of source tokens. The score matrix is therefore `t × s`, not `t × t`.

The two Linear layers make this cheap. One projects the decoder state into queries. The other projects the encoder state into keys and values at the same time.

---

## The decoder block

`hermitlm/training/encoder_decoder.py:92-114`:

```python
 92: class DecoderBlock(nn.Module):
 93:     """Causal self-attention, cross-attention, then FFN."""
 95:     def __init__(self, config: EncoderDecoderConfig):
 96:         super().__init__()
 97:         self.norm1 = nn.LayerNorm(config.d_model)
 98:         self.self_attn = Attention(config)
 99:         self.norm2 = nn.LayerNorm(config.d_model)
100:         self.cross_attn = CrossAttention(config)
101:         self.norm3 = nn.LayerNorm(config.d_model)
102:         self.ffn = FFN(config)
104:     def forward(self, x, memory, tgt_mask, src_mask):
111:         x = x + self.self_attn(self.norm1(x), tgt_mask)
112:         x = x + self.cross_attn(self.norm2(x), memory, src_mask)
113:         x = x + self.ffn(self.norm3(x))
114:         return x
```

Each decoder block does three jobs in order. It reads earlier answer tokens. It reads the source through cross-attention. It thinks in private through the feed-forward network.

---

## Worked example: one source, one target step

Take `source = "hello crab"` and a target prefix of one BOS token.

| Tensor | Shape | Meaning |
|---|---:|---|
| `src_ids` | `(1, 4)` | `[1, 528, 170, 2]` |
| `tgt_ids` | `(1, 1)` | `[1]` |
| Encoder output | `(1, 4, 320)` | One 320-number summary per source token |
| Cross-attention queries | `(1, 8, 1, 40)` | One query per head for the next target token |
| Cross-attention keys | `(1, 8, 4, 40)` | Four source keys per head |
| Score matrix | `(1, 8, 1, 4)` | One weight per source token and head |
| Logits | `(1, 1, 3766)` | One score per target token ID |

The decoder reads four source positions before it writes its first target token. A decoder-only model could only read its own one-token prefix.

---

## The full forward pass

`hermitlm/training/encoder_decoder.py:175-201`:

```python
175:     def forward(self, src_ids, tgt_ids, targets=None, return_hidden=False):
182:         memory, src_mask = self.encode(src_ids)
183:
184:         t = tgt_ids.size(1)
185:         tgt_mask = causal_mask(t, tgt_ids.device) & pad_mask(tgt_ids, self.config.pad_id)
186:         hidden = self._decode(tgt_ids, memory, tgt_mask, src_mask)
187:         logits = self.lm_head(hidden)
188:
189:         loss = None
190:         if targets is not None:
191:             mask = (targets != self.config.pad_id).to(logits.dtype)
192:             per_token = F.cross_entropy(
193:                 logits.view(-1, logits.size(-1)),
194:                 targets.view(-1),
195:                 reduction="none",
196:             )
197:             loss = (per_token * mask.view(-1)).sum() / mask.sum().clamp(min=1.0)
```

The loss masks padding on the target side. Source padding never produces a target token, so it needs no loss mask. It only needs the `src_mask` inside cross-attention.

---

## Math and calculations

### Cross-attention

$$ \Large Q = xW_q,\quad K = mW_k,\quad V = mW_v $$

$$ \Large A = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right),\quad d_k = \frac{320}{8} = 40 $$

$$ \Large \text{out} = AV W_o $$

Here `m` is the encoder output. The score matrix has shape `t × s`, so its size is `1 × 4` in the worked example.

### Parameter count

With tied embeddings and the default 4+4 layers:

$$ \Large P_{\text{token}} = 3{,}766 \times 320 = 1{,}205{,}120 $$

$$ \Large P_{\text{block}} = (320 \times 960 + 960) + (320 \times 320 + 320) + 3 \times 320 \times 800 + 1 + 1{,}280 $$

$$ \Large P_{\text{block}} = 1{,}180{,}161 \text{ for the encoder},\ 1{,}591{,}681 \text{ for the decoder} $$

$$ \Large P_{\text{total}} = 1{,}205{,}120 + 4 \times 1{,}180{,}161 + 4 \times 1{,}591{,}681 + 1{,}280 = 12{,}293{,}768 $$

The decoder block is larger because it adds cross-attention. Each cross-attention layer has 410,880 parameters.

---

## How to train it

Create a parallel corpus. One JSON object per line:

```json
{"source": "hello crab", "target": "oh. it's you..."}
{"source": "what is the tank made of", "target": "glass. most tanks have glass walls."}
```

`hermitlm/training/seq2seq_dataset.py` adds BOS and EOS to both sides and right-pads each batch. The collator shifts the target by one token so position `t` predicts token `t+1`.

Run this when your corpus is ready:

```bash
python scripts/train_encoder_decoder.py \
  --train data/seq2seq_train.jsonl \
  --eval data/seq2seq_eval.jsonl \
  --out checkpoints/encoder_decoder.pt \
  --max-steps 2000 \
  --batch-size 16 \
  --device cpu
```

Use `--device xpu` or `--device cuda` when that backend is available. The script uses warmup plus cosine decay, AdamW with `β=(0.9, 0.95)` and gradient clipping at 1.0. It saves the config with the weights.

Watch `eval_loss`. Lower `--lr` to `1e-4` for a small corpus. `scripts/build_seq2seq_data.py` converts the existing `input`/`output` chat rows into `source`/`target` pairs; the shipped run used 98,990 train and 5,210 eval pairs for 2,000 steps on the Intel Arc XPU (69 minutes), taking eval loss from 8.2923 to 0.7846. Its lm-eval mean is 0.374 with roughly 200 greedy tokens/second on CPU, included in the benchmark charts in the root README.

---

## Limits of the browser build

The Python chat API and probe heads still load the decoder-only `HermitLM`. The browser can run this
model, but through two ONNX graphs (`model-encoder_decoder-encoder.quant.onnx` and
`model-encoder_decoder-decoder.quant.onnx`) rather than the single-graph path used by the other
variants. There is no intent probe for it, so the intent chip is disabled when this model is selected.

A full [topic summary](../docs/16-encoder-decoder.md) stays under `docs/`.

---

**Next:** [Chapter 9 — Data and Training](09_training.md)
