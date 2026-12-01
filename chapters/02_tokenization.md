# Chapter 2 — Tokenization: From Words to Numbers

> *A tokenizer is a pair of scissors. It cuts text into pieces that the model has learned to recognize.*

---

## The 5-year-old analogy

A model cannot read letters. It only understands whole numbers. So before any text reaches the crab, a **tokenizer** cuts the text into small pieces and gives each piece a number.

Think of a box of 3,766 labeled Lego bricks. Most bricks are pieces of words (`hell`, `o`, `Ġcrab`). A few are special bricks: `<pad>`, `<|im_start|>` and `<|im_end|>`. The tokenizer finds the shortest description of your message using those bricks.

**Byte-level** means the smallest ingredients are the 256 possible bytes. Any text, even an emoji, can be rebuilt from them.

```mermaid
flowchart LR
    A["'hello crab'"] --> B["Byte-level pre-split"]
    B --> C["Ġ → space marker<br/>'hell' + 'o'<br/>'Ġcra' + 'b'"]
    C --> D["BPE merges by rank"]
    D --> E["IDs [528, 170]"]
```

---

## The vocabulary on disk

`data/tokenizer.json` has:

| Property | Value |
|---|---|
| Model type | BPE |
| Vocabulary size | **3,766** tokens |
| Merge rules | **3,711** |
| Pre-tokenizer | ByteLevel, `add_prefix_space: false` |
| Special tokens | `<pad>` = 0, `<|im_start|>` = 1, `<|im_end|>` = 2 |
| Post-processor | TemplateProcessing (the chat wrappers are added by our code) |
| Truncation / padding | none in the tokenizer itself |

The browser has its own dependency-free implementation in `web/tokenizer.js:42-179`. Its split pattern (`web/tokenizer.js:7-8`) is the GPT-2 rule:

```javascript
 7: const SPLIT_PATTERN =
 8:   /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
```

This keeps contractions together (`'s`, `'t`) and groups letters, numbers and punctuation separately. A leading space stays attached to the following word as the special character `Ġ` (Unicode U+0120).

---

## Why not one ID per word?

A word-level tokenizer gives each word a number. English has hundreds of thousands of words. New words appear after the tokenizer is built. A long word such as `antidisestablishmentarianism` would need its own ID. A made-up word would have none.

Subwords fix both problems. Common pieces such as `hello`, `crab` and `Ġthe` get IDs. Rare words split into pieces the model has seen. Any byte can also be written, so emoji and odd text still work.

HermitLM ships 3,766 pieces. The tokenizer is byte-level BPE. The model never sees a word ID. It sees a short list of piece IDs.

## Byte-level BPE, step by step

`hermitlm/training/prepare_data.py:13-34` trains the tokenizer:

```python
13: def train_tokenizer(texts, save_path, vocab_size=VOCAB_SIZE):
...
16:     tokenizer = Tokenizer(models.BPE())
18:     tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
19:     tokenizer.decoder = decoders.ByteLevel()
21:     trainer = trainers.BpeTrainer(
22:         vocab_size=vocab_size,
23:         special_tokens=SPECIAL_TOKENS,
24:         min_frequency=1,
25:     )
```

Requested size was 4,096. The shipped file has 3,766 tokens because training stopped when no more useful merges existed.

A BPE merge rule is a pair of pieces that may be joined. The pair with the **lowest rank** is joined first. Two real rules from the file:

| Merge | Rank | Resulting token | ID |
|---|---:|---|---:|
| `hell` + `o` | 473 | `hello` | 528 |
| `Ġcra` + `b` | 115 | `Ġcrab` | 170 |
| `Ġ` + `hello` | 1,742 | `Ġhello` | 1,797 |

So `hello crab` becomes `[528, 170]`: the word `hello` and the space-attached word `crab`.

---

## How BPE makes a merge

BPE starts with single bytes. It counts every neighbouring pair. It joins the most frequent pair, then counts again. It repeats until it reaches the requested size or runs out of useful merges.

Our tokenizer requested 4,096 pieces and stopped at 3,766. Three real merges show the idea. Rank 115 joins `Ġcra` and `b` into `Ġcrab`. Rank 473 joins `hell` and `o` into `hello`. Rank 1,742 joins `Ġ` and `hello` into `Ġhello`.

A lower rank merges earlier. The merge table in `data/tokenizer.json` stores all 3,711 learned rules. The chat prompt below uses those rules directly.

## Worked example: a real chat prompt

`hermitlm/runtime/inference.py:118-123` builds the prompt. `escape_delimiters()` stops a user
message from adding a new turn:

```python
118:     def _format_prompt(self, user_input):
119:         return (
120:             "<|im_start|>user\n"
121:             f"{escape_delimiters(user_input)}<|im_end|>\n"
122:             "<|im_start|>assistant\n"
123:         )
```

For `user_input = "hello crab"` the string is:

```text
<|im_start|>user
hello crab<|im_end|>
<|im_start|>assistant
```

Encoding it piece by piece gives **10 token IDs**:

| # | Piece | ID | Why |
|---:|---|---:|---|
| 1 | `<|im_start|>` | 1 | added special token |
| 2 | `user` | 81 | single word token |
| 3 | `\n` | 53 | newline byte |
| 4 | `hello` | 528 | merge of `hell`+`o` |
| 5 | `Ġcrab` | 170 | space + `crab` |
| 6 | `<|im_end|>` | 2 | added special token |
| 7 | `\n` | 53 | newline byte |
| 8 | `<|im_start|>` | 1 | added special token |
| 9 | `assistant` | 82 | single word token |
| 10 | `\n` | 53 | newline byte |

```text
ids = [1, 81, 53, 528, 170, 2, 53, 1, 82, 53]
len(ids) = 10
```

Other verified encodings from the same vocabulary:

| Text | IDs |
|---|---|
| `hello` | `[528]` |
| ` crab` | `[170]` |
| `hello crab` | `[528, 170]` |
| `i am a crab` | `[34, 372, 85, 170]` |
| `the` | `[196]` |

---

## From dataset row to training pair

`hermitlm/training/dataset.py:8-28` formats three accepted row shapes. An `input`/`output` row becomes:

```python
14:    elif "input" in data and "output" in data:
15:        return (
16:            f"<|im_start|>user\n{data['input']}<|im_end|>\n"
17:            f"<|im_start|>assistant\n{data['output']}<|im_end|>"
18:        )
```

For the earlier row `{"input": "hello crab", "output": "oh. it's you...", "type": "greeting"}` the formatted text is:

```text
<|im_start|>user
hello crab<|im_end|>
<|im_start|>assistant
oh. it's you...<|im_end|>
```

`HermitDataset.__init__` (`dataset.py:41-63`) encodes it, wraps bare `text` rows in BOS/EOS, truncates to `max_len = 512`, and keeps rows with at least two IDs.

### The one-token shift

`dataset.py:68-77` creates the training pair:

```python
68:    def __getitem__(self, idx):
69:        ids = self.samples[idx]
70:
71:        x = ids[:-1]
72:        y = ids[1:]
```

For our 10-token prompt example:

| Position | `x[t]` | `y[t]` | Meaning |
|---:|---:|---:|---|
| 0 | 1 | 81 | from `<|im_start|>` predict `user` |
| 1 | 81 | 53 | from `user` predict newline |
| 2 | 53 | 528 | from newline predict `hello` |
| 3 | 528 | 170 | from `hello` predict `Ġcrab` |
| 4 | 170 | 2 | from `Ġcrab` predict `<|im_end|>` |
| 5 | 2 | 53 | from `<|im_end|>` predict newline |
| 6 | 53 | 1 | from newline predict `<|im_start|>` |
| 7 | 1 | 82 | from `<|im_start|>` predict `assistant` |
| 8 | 82 | 53 | from `assistant` predict newline |

The model never sees `y[t]`. It sees `x[0..t]` and must guess `y[t]`. This is the whole training objective.

---

## Padding and the attention mask

`dataset.py:79-93` pads a batch to its longest row and builds a mask:

```python
84:    padded_x = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
86:    attention_mask = torch.zeros((len(xs), max_len), dtype=torch.long)
...
91:        attention_mask[i, :len(x)] = 1
```

| Item | Shape | Meaning |
|---|---|---|
| `padded_x` | `(B, T)` | token IDs with zeros at the end |
| `padded_y` | `(B, T)` | shifted targets with zeros at the end |
| `attention_mask` | `(B, T)` | 1 for real tokens, 0 for padding |

For a batch of two rows of lengths 10 and 7, `T = 10`. The second row has `attention_mask = [1,1,1,1,1,1,1,0,0,0]`. The loss divides by the total number of ones, so padding never changes the answer.

> Padding is **right** padding. `docs/07-decision-model.md:66` records that left padding once cost 30 points of probe accuracy. Position is encoded by seat index — learned vectors then, RoPE angles now — so left padding shifts every real token.

---

## Special tokens and unseen words

Three IDs are reserved before any merge. The pad token is 0, the beginning token is 1 and the end token is 2. The runtime writes `<|im_start|>` and `<|im_end|>` around each turn. Generation stops at EOS or BOS.

Byte fallback is the safety net. If a byte sequence never merged, the tokenizer still writes its bytes. That is why the crab model can encode any text, even text with emoji.

## Math and calculations

### Merit of a merge

BPE greedily joins the most frequent adjacent pair. For a pair `(a,b)` with count `c(a,b)` over all adjacent pairs, the chosen merge is:

$$ \Large \text{chosen merge} = \arg\max_{a,b} \text{count}(a,b) $$

The rank stored in `tokenizer.json` is the order of those choices. At inference, the tokenizer repeatedly picks the allowed merge with the **smallest rank**.

### Vocabulary coverage

$$ \Large \text{vocabulary size} = \text{special tokens} + \text{base bytes} + \text{learned merges} $$

$$ \Large 3{,}766 = 3 + 52 + 3{,}719 $$

The 52 base byte symbols are the single-character tokens visible in `vocab`. The remaining 256 − 52 byte values only appear inside longer tokens, which is why the vocabulary has fewer than `3 + 256 + 3,711` entries.

### Sequence length budget

$$ \Large \text{maximum sequence length} = 512 \text{ tokens} $$

$$ \Large \text{prompt length} = 10 \text{ tokens} $$

$$ \Large \text{reply budget} = 512 - 10 = 502 \text{ tokens} $$

$$ \Large \text{runtime reply limit} = 80 \text{ tokens} $$

`hermitlm/runtime/inference.py:55-56` truncates generation context to the last 512 tokens, so a long chat keeps only its most recent part.

---

## Code you should remember

| File and lines | What it does |
|---|---|
| `web/tokenizer.js:7-8` | The byte-level split pattern |
| `data/tokenizer.json` | 3,766 vocab entries and 3,711 merge rules |
| `hermitlm/runtime/inference.py:81-86` | Chat prompt template |
| `hermitlm/training/dataset.py:8-28` | Three row formats → one chat string |
| `hermitlm/training/dataset.py:68-77` | The `x = ids[:-1]`, `y = ids[1:]` shift |
| `hermitlm/training/dataset.py:79-93` | Right padding and attention mask |
| `hermitlm/training/train.py:63-81` | Sync config IDs from the tokenizer |

---

**Next:** [Chapter 3 — Embeddings and positions](03_embeddings.md)
