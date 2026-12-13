# Chapter 10 — Generation: Turning Scores Into Words

> *The model does not choose a word. It gives every word a score, and a sampler rolls a weighted die.*

---

## The 5-year-old analogy

After reading your prompt, the crab holds a raffle ticket for every word it knows. Popular words get more tickets. It draws one ticket, writes the word, then holds a new raffle using the longer text.

Three knobs change the raffle:

| Knob | Effect |
|---|---|
| **Temperature** | Low: favorite wins almost always. High: long shots get a chance. |
| **top-k** | Only the k highest-scoring words get tickets. |
| **top-p** | Keep the smallest set of words whose total chance reaches p. |

```mermaid
flowchart TD
    A["prompt IDs"] --> B["forward → logits at last position"]
    B --> C["divide by temperature"]
    C --> D["keep top-k"]
    D --> E["softmax → probabilities"]
    E --> F["browser only: top-p nucleus"]
    F --> G["draw one ID"]
    G --> H{"EOS or BOS?"}
    H -->|"yes"| I["stop"]
    H -->|"no"| J["append ID, repeat"]
    J --> B
```

---

## The KV cache idea

A naive generator recomputes the whole prompt at every step. Token 500 has already been processed 499 times. Each pass rebuilds keys and values for tokens that never change.

A KV cache stores rotated keys and values once. The next step computes only the new query and appends its pair. HermitLM now does this through `forward_step(idx, past)`, which returns fresh logits and the new cache. `generate(..., use_cache=True)` primes the cache one prompt token at a time, then feeds only the sampled token on each later step. Passing `use_cache=False` keeps the old full-recompute path for comparison.

Because RoPE rotates keys by absolute position, the cache must remember each key's position. `RotaryEmbedding.forward(q, k, start_pos)` slices cos/sine from `start_pos`, so a cached single-token query at position `t` is rotated correctly against keys stored from positions `0..t-1`. The two paths produce identical logits up to floating-point rounding; `tests/test_kv_cache.py` checks this and checks that cached and uncached generation return the same tokens with a fixed seed.

## The Python sampling loop

`hermitlm/training/model.py:170-206`:

```python
176:            for _ in range(max_new_tokens):
177:                idx_cond = idx[:, -self.config.max_seq_len:]
178:
179:                logits, _ = self(idx_cond)
180:
181:                # Sampling is tiny (one vocab vector per step). Doing it on
182:                # CPU avoids flaky Level Zero errors on Intel XPU and keeps
183:                # generation identical across backends.
184:                sample_logits = logits[:, -1, :].float().cpu() / temperature
185:
186:                if top_k > 0:
187:                    v, _ = torch.topk(sample_logits, min(top_k, sample_logits.size(-1)))
188:                    # torch.where rather than in-place masked assignment.
189:                    sample_logits = torch.where(
190:                        sample_logits < v[:, [-1]],
191:                        torch.full_like(sample_logits, float("-inf")),
192:                        sample_logits,
193:                    )
194:
195:                probs = F.softmax(sample_logits, dim=-1)
196:                next_cpu = torch.multinomial(probs, num_samples=1)
197:                next_id = next_cpu.to(idx.device)
198:
199:                idx = torch.cat([idx, next_id], dim=1)
200:
201:                if next_cpu.numel() == 1 and int(next_cpu.item()) == self.config.eos_id:
202:                    break
```

Steps:

1. Truncate context to the last 512 IDs so positions stay in distribution.
2. Run one forward pass and take only the last position's 3,766 logits.
3. Divide by temperature and move to CPU float32.
4. If `top_k > 0`, set every logit below the k-th largest to `−∞`.
5. Softmax to a probability distribution.
6. Draw one ID with `torch.multinomial`.
7. Stop if the ID is EOS.

### Stop markers in the runtime

`hermitlm/runtime/inference.py:72-78` also stops at BOS, because a well-behaved model ends with `<|im_end|>` but a stray new turn would start with `<|im_start|>`:

```python
72:        # Stop at the first end-of-turn or new-turn marker. decode() strips
73:        # special tokens from the text, so a text-level split can't catch
74:        # them if the model emits a fresh turn instead of hitting eos.
75:        for i, token_id in enumerate(generated_ids):
76:            if token_id in (self.config.eos_id, self.config.bos_id):
77:                generated_ids = generated_ids[:i]
78:                break
```

---

## The sampler family

Greedy sampling always picks the highest logit. It is predictable and repeats itself. Temperature divides all logits by `T`, so the model can be bolder or safer.

Top-k keeps only the k largest logits. Top-p keeps the smallest set whose probability reaches p. Top-p adapts to confidence; top-k always keeps k tokens.

Beam search keeps several candidate replies and extends the best ones. It suits translation more than crab chat. A repetition penalty lowers the score of tokens already used. HermitLM uses temperature, top-k and browser top-p instead.

## Worked example: temperature and top-k

Take five logits `[3, 2, 1, 0, −1]` with `temperature = 0.8` and `top_k = 2`.

### Step 1 — divide by temperature

```
[3/0.8, 2/0.8, 1/0.8, 0/0.8, −1/0.8] = [3.75, 2.50, 1.25, 0, −1.25]
```

### Step 2 — top-k threshold

The second largest value is `v = 2.5`. Everything below becomes `−∞`:

```
[3.75, 2.50, −∞, −∞, −∞]
```

### Step 3 — softmax

$$ \Large e^{3.75} = 42.5211 $$

$$ \Large e^{2.50} = 12.1825 $$

$$ \Large \text{sum} = 42.5211 + 12.1825 = 54.7036 $$

$$ \Large \text{probabilities} = \left[\frac{42.5211}{54.7036}, \frac{12.1825}{54.7036}, 0, 0, 0\right] = [0.7773, 0.2227, 0, 0, 0] $$



The first token wins about 78% of the time and the second about 22%. No other token can ever be drawn.

### Effect of temperature

Using the same raw logits without top-k:

| T | Probabilities for the five logits |
|---|---|
| 0.5 | `[0.8647, 0.1170, 0.0158, 0.0021, 0.0003]` |
| 0.8 | `[0.7149, 0.2048, 0.0587, 0.0168, 0.0048]` |
| 1.0 | `[0.6364, 0.2341, 0.0861, 0.0317, 0.0117]` |
| 2.0 | `[0.4287, 0.2600, 0.1577, 0.0956, 0.0580]` |

Lower temperature sharpens the die. Higher temperature flattens it.

---

## Top-p in the browser

The Python path has temperature and top-k only. The browser adds nucleus sampling in `web/model.js:25-98`, with `topP = 0.95` as a default (`web/model.js:200`).

The rule (`model.js:69-88`):

1. Sort candidate IDs by probability.
2. Accumulate until `cum >= topP`.
3. Keep the smallest set that reached the threshold.
4. Renormalize those probabilities to sum to 1.

### Worked example

Probabilities `[0.40, 0.30, 0.20, 0.10]`:

| topP | Kept tokens | Renormalized |
|---|---|---|
| 0.95 | all 4 (cum 1.00) | `[0.40, 0.30, 0.20, 0.10]` |
| 0.80 | first 3 (cum 0.90) | `[0.4444, 0.3333, 0.2222]` |
| 0.60 | first 2 (cum 0.70) | `[0.5714, 0.4286]` |

For `topP = 0.80`, the kept mass is `0.40 + 0.30 + 0.20 = 0.90`, so each kept probability is divided by 0.9: `0.40/0.9 = 0.4444`, and so on.

The browser draws with inverse CDF (`model.js:92-96`): pick `r = Math.random() × sum`, subtract probabilities in order until `r <= 0`.

---

## Defaults in each path

| Path | max tokens | temperature | top-k | top-p | Source |
|---|---:|---:|---:|---:|---|
| `HermitLM.generate` | 64 | 0.8 | 50 | — | `model.py:171` |
| `HermitInference.chat` | 64 | 0.8 | 40 | — | `runtime/inference.py:36` |
| API and browser defaults | 80 | 0.6 | 20 | 0.95 (browser only) | `settings.py:15-17`, `web/model.js:200` |
| Evaluation generations | 48 | 0.6 | 20 | — | `scripts/eval.py:66` |
| PPO rollouts | 48 | 1.0 | 50 | — | `config.py:57-59` |
| DPO candidate pairs | 48 | 0.8 | 40 | — | `dpo.py:17,26` |

The API enforces bounds: temperature `[0.1, 2.0]`, top_k `[0, 200]`, max_tokens `[1, 256]` (`api.py:55-60`).

---

## Best-of-N reranking

`runtime/inference.py:88-116` generates several replies and keeps the best by the score head's
`expected = sum(level_k * p_k)` when the probe carries `head_score`. The heuristic persona reward is
still computed for every candidate and used as a fallback. A failed probe call also falls back:

```python
 98:        candidates = self.chat_candidates(user_input, n, temperature, top_k, max_tokens)
 99:        scores = [score_response(text) for text in candidates]
100:        if len(candidates) == 1:
101:            return candidates[0], [0.0], None
102:
103:        ranker = None
104:        if getattr(self, "probe", None) is not None:
105:            query = user_input if score_query is None else score_query
106:            try:
107:                ranked = [self.probe.predict_score(query, text) for text in candidates]
108:                if all(value is not None for value in ranked):
109:                    ranker = [value[0] for value in ranked]
110:            except Exception:  # noqa: BLE001 - fall back to the heuristic
111:                ranker = None
112:        if ranker is None:
113:            best = max(range(len(candidates)), key=lambda i: scores[i])
114:            return candidates[best], scores, None
115:        best = max(range(len(candidates)), key=lambda i: ranker[i])
116:        return candidates[best], scores, ranker[best]
```

`BEST_OF = 3` by default (`settings.py:24`). With expected scores `[0.46, 0.18, 0.61]`, the API
returns candidate 3 and logs `0.61` in `intent_log.expected_score`. Setting `HERMIT_BEST_OF=1`
skips the reranker.

---

## Streaming

The browser streams real token IDs: `web/model.js:198-230` is an async generator that yields each sampled ID, and `web/index.html:716-739` decodes and appends it live.

The API's `/chat/stream` is different. It streams **whitespace-split words** after the full reply is ready (`api.py:257-268`):

```python
257:    def _gen():
258:        if tool:
259:            # Tool results are often multi-line. Every line must get its own
260:            # `data:` prefix or the SSE framing is corrupted.
261:            for line in response.splitlines() or [""]:
262:                yield f"data: {line}\n\n"
263:        else:
264:            # Naive word streaming (true token streaming needs generate()
265:            # to yield; the local web UI already streams ONNX tokens).
266:            for w in response.split():
267:                yield f"data: {w} \n\n"
268:        yield "data: [DONE]\n\n"
```

Tool results get one `data:` prefix per line (`api.py:258-262`). The stream ends with `data: [DONE]`.

---

## Beam search

Sampling takes one path through the tree of possible replies. Beam search keeps several paths open. At each step, every active beam is extended by its best `beam_size` next tokens, and the candidate sequences are ranked by cumulative log-probability divided by length:

$$ \Large \text{score}(y) = \frac{\sum_t \log p(y_t \mid y_{<t}, x)}{|y|^{\alpha}} $$

`hermitlm/training/beam_search.py` implements this with `beam_generate(model, idx, max_new_tokens, beam_size, length_penalty, temperature)`. `beam_size = 1` with `temperature = 1.0` matches greedy decoding; larger beams explore alternatives that a single sample would miss. The function stops when the best finished beam outranks every unfinished one.

| Method | Paths kept | Deterministic | Cost |
|---|---:|---|---|
| Greedy / temperature sample | 1 | only with `top_k=0` and a fixed seed | lowest |
| Best-of-N | N full replies | no | N× generation |
| Beam search | `beam_size` partial replies | yes | `beam_size`× forward passes |

Beam search is not exposed in the browser; it is a Python-side experiment. `tests/test_beam_search.py` checks the greedy equivalence and shape.

## Math and calculations

### Temperature scaling

$$ \Large z_v = \frac{\text{logit}_v}{T} $$

- `T < 1` increases the gaps between logits.
- `T = 1` leaves them unchanged.
- `T > 1` shrinks the gaps.

`T = 0` is invalid; the API clamps the minimum to 0.1.

### Top-k threshold

$$ \Large v_k = \text{k-th largest value of } z $$

$$ \Large z'_v = z_v \text{ when } z_v \geq v_k, \quad \text{otherwise } z'_v = -\infty $$

### Softmax after masking

$$ \Large p_v = \frac{\exp(z'_v - m)}{\sum_u \exp(z'_u - m)}, \quad m = \max_u z'_u $$

With `−∞` entries the exponential is exactly 0.

### Nucleus cutoff

$$ \Large \text{cutoff} = \min\left\{k : \sum_{j=1}^{k} p_j \geq p_{\text{top}}\right\} $$

$$ \Large p'_i = \frac{p_i}{\sum_{j=1}^{\text{cutoff}} p_j} $$

### Cost of generation

$$ \Large \text{forward passes} = \text{maximum new tokens} = 80 $$

$$ \Large \text{context length at step } t = \min(\text{prompt length} + t, 512) $$

The browser displays tokens per second from the count and elapsed time (`web/index.html:716-739`).

---

## Code you should remember

| File and lines | What it does |
|---|---|
| `hermitlm/training/model.py:170-206` | Python generation loop |
| `hermitlm/runtime/inference.py:52-86` | Chat call, stop tokens, candidates |
| `hermitlm/runtime/inference.py:88-116` | Best-of-N reranking |
| `web/model.js:25-98` | Temperature, top-k, top-p sampler |
| `web/model.js:198-230` | Browser token stream |
| `hermitlm/runtime/api.py:217-270` | Chat and SSE word stream |
| `hermitlm/settings.py:14-33` | Runtime defaults and legacy thresholds |

---

**Next:** [Chapter 11 — Tools and Routing](11_tools.md)
