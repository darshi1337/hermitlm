# Encoder-decoder architecture

The full teaching chapter is [Chapter 8](../chapters/08_encoder_decoder.md).

HermitLM ships a decoder-only chat model. This document describes the optional
encoder-decoder model that now lives beside it. A checkpoint has been trained and is stored at
`checkpoints/encoder_decoder.pt`; the Python chat runtime still uses the decoder-only model, but the browser can switch to this variant.

## What it does

An encoder-decoder model reads a source sequence and writes a target sequence.
The encoder reads the whole source at once. It can look both forward and
backward through that source. The decoder writes the target one token at a time.
It sees earlier target tokens through a causal mask and the encoded source
through cross-attention.

The data path is:

```mermaid
flowchart LR
A[source IDs] --> B[token embedding]
B --> C[4 encoder blocks]
C --> D[encoded source]
D --> E[cross-attention in decoder]
F[target IDs so far] --> G[causal self-attention]
G --> E
E --> H[FFN]
H --> I[logits for next target token]
```

## Code map

| Path | Role |
|---|---|
| `hermitlm/config.py` | `EncoderDecoderConfig` with separate encoder and decoder depth |
| `hermitlm/training/encoder_decoder.py` | `EncoderBlock`, `CrossAttention`, `DecoderBlock`, `EncoderDecoderLM` |
| `hermitlm/training/seq2seq_dataset.py` | Paired source/target JSONL reader and collator |
| `scripts/train_encoder_decoder.py` | Training entry point |

The encoder uses the same `Attention` class as the chat model, but without a
causal mask. The decoder uses `Attention` for causal self-attention and the new
`CrossAttention` class to read the encoder output. Both stacks use pre-norm
residuals and the same learnable Swish FFN as the chat model. Cross-attention
does not apply RoPE. Target position enters through the causal mask and the
encoded source.

With the default config (`d_model=320`, 4 encoder layers, 4 decoder layers,
`ffn_hidden=800`, tied embeddings) the model has 12,293,768 parameters.

## Data format

Write one JSON object per line. Use `source` and `target`, or `input` and
`output`:

```json
{"source": "hello crab", "target": "oh. it's you..."}
{"source": "what is the tank made of", "target": "glass. most tanks have glass walls."}
```

The dataset adds BOS and EOS to both sides and right-pads each batch. The
collator returns source IDs, decoder input IDs and labels shifted by one token,
so the model always predicts the next target token.

## Training

Create the paired files from the existing chat data, then train:

```bash
python scripts/build_seq2seq_data.py
python scripts/train_encoder_decoder.py \
  --train data/seq2seq_train.jsonl \
  --eval data/seq2seq_eval.jsonl \
  --out checkpoints/encoder_decoder.pt \
  --max-steps 2000 \
  --batch-size 16 \
  --device xpu
```

`scripts/run_encoder_decoder_train.ps1` runs both commands and writes the full console log to
`eval_out/encoder_decoder_train.log`; `scripts/log_encoder_decoder_progress.ps1` appends one line per
minute to `eval_out/encoder_decoder_progress.log`. The shipped run took 69 minutes on the Intel Arc
XPU: 12,293,768 parameters, eval loss 8.2923 → 0.7846 over 2,000 steps, using 98,990 train pairs and
5,210 eval pairs.

`scripts/bench_lm_eval.py` and `scripts/bench_speed.py` also cover this checkpoint. On the same four
lm-eval tasks it scores 0.265 ARC-easy, 0.280 HellaSwag, 0.505 PIQA and 0.445 WinoGrande (mean
0.374). The adapter treats the task context as the encoder source and the continuation as the decoder
target, so treat the numbers as indicative rather than directly comparable with decoder-only models.
CPU greedy decoding runs at about 200 tokens/second from the 49 MB checkpoint. The script uses the same warmup plus cosine schedule as the chat trainer. It saves
the config and weights together, so this command reloads the model:

```python
from hermitlm.training.encoder_decoder import load_encoder_decoder_checkpoint

model, checkpoint = load_encoder_decoder_checkpoint(
    "checkpoints/encoder_decoder.pt"
)
print(model.param_summary())
```

Fine-tune these settings for your corpus:

- `--max-src-len` and `--max-tgt-len` cap each side. The defaults are 256 and 128.
- `--n-encoder-layers` and `--n-decoder-layers` change capacity. Start with 4 and 4.
- `--lr` defaults to `2e-4`. Lower it to `1e-4` for a small dataset.
- Watch `eval_loss`. Stop when it stops falling.

## Generation

Encode the source once, then decode greedily or with temperature and top-k:

```python
import torch
from tokenizers import Tokenizer
from hermitlm.training.encoder_decoder import load_encoder_decoder_checkpoint

tokenizer = Tokenizer.from_file("data/tokenizer.json")
model, _ = load_encoder_decoder_checkpoint("checkpoints/encoder_decoder.pt")
src = torch.tensor([tokenizer.encode("hello crab").ids])
out = model.generate(src, max_new_tokens=64, temperature=0.7, top_k=20)
print(tokenizer.decode(out[0].tolist()))
```

The source IDs in this example omit BOS and EOS. Add them in your own pipeline
when the training data uses them, so inference matches training.

## What is not included

The Python chat API and probe heads use the decoder-only `HermitLM`. The browser does load this
model through a two-graph ONNX export (`scripts/export_encoder_decoder_onnx.py`), but there is no
intent probe and no multi-turn decoder cache in the Python API.
