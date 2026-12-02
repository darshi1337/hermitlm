# Chapter 21 — Evaluation

> *A model can sound confident and still be wrong. Evaluation measures both the guesses and the confidence.*

---

## The 5-year-old analogy

After training, we give the crab three exams:

1. **Perplexity**: how surprised is it by a held-out conversation?
2. **Persona reward**: does a generated reply sound like a crab?
3. **Tool triggers**: does it call the right helper for obvious questions?

A second evaluator checks the tiny decision brain: accuracy, log loss, calibration error, macro F1, and confidence intervals from resampling.

```mermaid
flowchart TD
    A["checkpoint"] --> B["eval.py"]
    B --> C["perplexity on eval.jsonl<br/>≤50 batches"]
    B --> D["10 generations → persona reward"]
    B --> E["3 fixed queries → tool triggers"]
    A --> F["eval_decision.py"]
    F --> G["7-way / 21-way accuracy"]
    F --> H["NLL + ECE + macro F1"]
    F --> I["bootstrap 95% CIs"]
```

---

## The main dashboard: `scripts/eval.py`

`run_eval()` (`scripts/eval.py:29-80`) computes three numbers.

### 1. Perplexity proxy

`eval.py:38-46`:

```python
38:    tot, n = 0, 0
39:    with torch.no_grad():
40:        for x, y, mask in loader:
41:            logits, _ = model(x)
42:            tot += compute_loss(logits, y, mask).item()
43:            n += 1
44:            if n >= 50:
45:                break
46:    ppl = math.exp(tot / max(1, n))
```

$$ \Large \text{perplexity} = \exp\left(\frac{1}{N}\sum_{b=1}^{N}\text{CE}_b\right), \quad N \leq 50 $$

Lower is better. `eval_out/sft/report.json` records **1.931**. That implies an average per-token loss of:

$$ \Large \text{log perplexity} = \ln(1.931) = 0.6580 $$

The shipped best checkpoint's stored eval loss is 0.6608 → `exp(0.6608) = 1.9364`. The small difference comes from different eval runs and batch counts.

### 2. Persona reward on generations

`eval.py:47-69` deliberately scores **generated** replies, not reference texts, so checkpoints are comparable:

```python
63:        for prompt in prompts:
64:            ids = tokenizer.encode(format_prompt(prompt)).ids[-mc.max_seq_len + 64 :]
65:            idx = torch.tensor([ids], dtype=torch.long)
66:            out = model.generate(idx, max_new_tokens=48, temperature=0.6, top_k=20)
67:            gen = tokenizer.decode(out[0].tolist()[len(ids):]).strip()
68:            rewards.append(score_response(gen))
69:    avg_r = sum(rewards) / max(1, len(rewards))
```

Ten held-out prompts, 48 tokens each, temperature 0.6, top-k 20. Chapter 17 defines `score_response`.

Current `eval_out/sft/report.json`: **0.461**.

### 3. Tool trigger rate

`eval.py:71-73` uses three fixed queries without network access:

```python
71:    checks = ["integrate x^2", "latest AI news", "hello crab"]
72:    tool_ok = sum(1 for q in checks if _offline_tool_trigger(q))
73:    report = {"perplexity_proxy": round(ppl, 3), "avg_persona_reward": round(avg_r, 3), "tool_trigger_rate": f"{tool_ok}/{len(checks)}"}
```

Result: **2/3**. The greeting is expected to stay in chat mode, so 2/3 is the good outcome.

### Report comparison

| Checkpoint | Perplexity | Persona reward | Tool triggers |
|---|---:|---:|---:|
| SFT current (`eval_out/sft/report.json`) | 1.931 | 0.461 | 2/3 |
| SFT in `docs/05-eval.md:19` | 1.931 | 0.461 | — |
| PPO | 1.992 | 0.648 | 2/3 |
| DPO v2 | 1.930 | 0.449 | 2/3 |
| DPO final | 1.929 | 0.487 | 2/3 |

Persona reward varies by about ±0.05 because it is sampled over only 10 generations.

---

## Decision-model evaluation: `scripts/eval_decision.py`

This script has two methods.

### Logit method

Uses the model's own next-token logits at constrained option-token IDs (`decision_model.py:81-95`). It now averages two rotated class-to-letter assignments by default; a temperature is fitted on the calibration split, then applied to the test split.

`eval_out/decision/report.json`:

| Metric | Uncalibrated (T=1) | Calibrated (T=3) |
|---|---:|---:|
| Accuracy | 0.214 | 0.214 |
| NLL | 1.9497 | 1.9455 |
| ECE | 0.0440 | 0.0624 |
| Macro F1 | 0.0847 | — |

Support sums to 1,000: `a=144, b=167, c=100, d=163, e=120, f=100, g=206`.

A newer run is tabulated in the README with a 95% CI for every metric. `eval_decision.py` also
saves `items.npz` next to `report.json`; `--from-npz` recomputes all metrics from it without a
model pass (keep the same `--bootstrap` and `--seed` for identical intervals). Every report now
includes a paired tool-head-vs-keywords diff on the 80 hand-written tool-eval queries.

The ECE calculation: all rows fall in one confidence bin with mean confidence 0.17 and accuracy 0.214, so `ECE = |0.17 − 0.214| = 0.044`. After calibration the mean confidence drops to 0.1516 and ECE rises to 0.0624, even though NLL improves. One metric can improve while another gets worse.

### Probe method

Uses the frozen linear heads (chapter 11). `scripts/eval_decision.py:273-385` applies the shipped
label-free prior (`log p − λ log π`, λ = 0.5), refits temperatures on the calibration half, sweeps
a confused threshold, and reports the disjoint test half.

`eval_out/decision_probe/report.json`:

| Metric | Value |
|---|---:|
| Rows used for fitting | 1,000 (`n_cal`) |
| Test rows | 4,000 |
| Accuracy | 0.9988 |
| NLL | 0.0055 |
| ECE | 0.0007 |
| Macro F1 | 0.9985 |
| Confused threshold | 0.5 |
| Confused precision / recall | 0.0521 / 1.0 |
| Confused support | 207 |
| 21-way accuracy | 0.9945 |
| 21-way macro F1 | 0.9945 |

All 4,000 test rows land in the `(0.90, 1.00]` confidence bin. These numbers come from template-generated data and flatter the model.

### Option-order robustness (zero-shot)

`DecisionModel.predict()` rotates which class each display letter names and averages two evenly
spaced passes. `_order_flip_rate()` (`eval_decision.py:118-156`) re-runs the prediction after
permuting the assignment by three letters and counts how often the predicted class changes.

```bash
python scripts/eval_decision.py --method logit --max-n 400 --cal-n 200 \
  --bootstrap 0 --out-dir eval_out/decision_order
```

| Variant | Order-flip rate |
|---|---:|
| raw (1 pass) | 1.0000 |
| L0 (2 passes) | **0.6025** |

The raw model nearly always picks the first display letter, so a re-labelling flips almost every
prediction. Rotation spreads the letter bias across classes. The probe path uses one fixed prompt
and reports `rotations: 1`.

### Yes/no and score heads

`scripts/eval_aux_heads.py` generates one reply per human-eval message, buckets its weak-supervision
score into the artifact's calibrated levels, and compares NLLs:

```bash
python scripts/eval_aux_heads.py --max-n 126 --train-n 2000 --out-dir eval_out/aux_heads
```

| Predictor | NLL |
|---|---:|
| Score head (`expected = sum(level_k * p_k)`) | **1.2578** |
| Heuristic reward at unit temperature | 1.3780 |
| Yes head | 0.3245 |
| Legacy confused head | 0.2416 |

The score target is `context_score(query, reply)` from `reward.py`, while the baseline only sees
the reply text (`score_response`). Fitting the baseline temperature on the eval target would make
it an oracle, so the script reports the fitted temperature as a diagnostic but compares against
unit temperature. The yes head separates 6 out-of-scope rows from 120 in-scope rows, though the
legacy binary head is still better calibrated on this small natural-language set.

### Human eval

`data/human_eval.jsonl` has 126 hand-written messages: 21 fine types × 6. The command from the README:

```bash
python scripts/eval_decision.py --eval data/human_eval.jsonl --method probe \
  --max-n 126 --cal-n 60 --out-dir eval_out/human
```

Results in the README:

| Metric | Value |
|---|---:|
| 7-way accuracy | 0.5303 |
| 7-way macro F1 | 0.5030 |
| 21-way accuracy | 0.3939 |
| 21-way macro F1 | 0.3819 |

With `n_cal = min(60, 126//2) = 60`, the test set has 66 rows. `0.5303 × 66 ≈ 35` and `0.3939 × 66 ≈ 26`, so the reported accuracies correspond to about 35/66 and 26/66 correct.

---

## How to read perplexity

Perplexity is `exp(loss)`. It acts like the number of equally likely tokens the model chooses between. Lower is better.

A random model over 3,766 tokens starts near 3,766. Once it learns common tokens, the value falls fast. Around 20, text begins to look coherent. Around 10, it reads well. Below 5, quality is high.

HermitLM reports 1.931. That number looks flattering because the data is narrow crab chat with repeated templates. Do not compare it with a general model on open text.

## Metric formulas

All from `hermitlm/tools/metrics.py:26-74` (chapter 11 covered ECE and macro F1 in detail).

### Accuracy

$$ \Large \text{accuracy} = \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\left[\arg\max_c p_{i,c} = y_i\right] $$

### Negative log likelihood

$$ \Large \text{NLL} = -\frac{1}{n}\sum_{i=1}^{n}\log\max\left(p_{i,y_i}, 10^{-12}\right) $$

Clamping avoids infinite loss when the correct class gets probability 0.

### Per-class precision, recall, F1

$$ \Large \text{TP}_c = \sum_{i=1}^{n}\mathbf{1}\left[y_i = c \;\text{and}\; \hat{y}_i = c\right] $$

$$ \Large \text{FP}_c = \sum_{i=1}^{n}\mathbf{1}\left[y_i \neq c \;\text{and}\; \hat{y}_i = c\right] $$

$$ \Large \text{FN}_c = \sum_{i=1}^{n}\mathbf{1}\left[y_i = c \;\text{and}\; \hat{y}_i \neq c\right] $$

$$ \Large P_c = \frac{\text{TP}_c}{\text{TP}_c+\text{FP}_c} $$

If the denominator is zero, `P_c` is set to 0.

$$ \Large R_c = \frac{\text{TP}_c}{\text{TP}_c+\text{FN}_c} $$

$$ \Large F1_c = \frac{2 P_c R_c}{P_c+R_c} $$

$$ \Large \text{macro F1} = \frac{1}{K}\sum_{c=1}^{K}F1_c $$

### Bootstrap interval

Each of the `B` bootstrap samples draws `n` indices with replacement and recomputes the statistic:

$$ \Large \text{statistic}_b = \text{statistic}(\text{sample}_b), \quad b = 1,\ldots,B $$

$$ \Large \text{95\% CI} = \left[\text{2.5th percentile}, \text{97.5th percentile}\right] $$

Defaults: `n_boot = 2000` in `metrics.py:81-83`, 1,000 in the eval script. The paired version computes `stat_calibrated − stat_uncalibrated` on identical draws, giving a tighter interval for the improvement.

### Confusion threshold sweep

`eval_decision.py:332-343` tries `[0.3, 0.5, 0.7, 0.8, 0.9, 0.95]` and keeps the threshold with the best binary F1:

$$ \Large \text{binary F1} = \frac{2\,\text{TP}}{2\,\text{TP}+\text{FP}+\text{FN}} $$

The shipped confused detector selected 0.3 on template data. The runtime now uses the calibrated
yes head with the fitted `escalation_threshold` from the probe artifact (0.5140); this grid only
applies to the legacy `head_bin` fallback. `report.md` also lists empirical coverage and abstention
for both conformal gates.

---

## How to read a loss curve

A good curve falls during warmup and then declines slowly. A flat line often means a learning rate that is too small. Spikes can come from a bad batch or an aggressive step.

A plateau means the model has learned what the data offers. Falling train loss with rising eval loss means memorization. A NaN calls for a lower learning rate and a gradient-norm check.

We keep `best_model.pt` at the lowest eval loss, step 24,200. The last checkpoint from a longer run is not the one the API loads.

## Worked calculation: macro F1 for the zero-shot path

Supports and F1 values inferred from `eval_out/decision/report.json`:

$$ \Large \text{accuracy} = \frac{214}{1{,}000} = 0.214 $$

Only classes `f` and `g` score above zero:

$$ \Large F1_f \approx 0.2095 $$

$$ \Large F1_g \approx 0.3837 $$

$$ \Large \text{macro F1} = \frac{0+0+0+0+0+0.2095+0.3837}{7} = \frac{0.5932}{7} = 0.08474 \approx 0.0847 $$

This matches the report. Macro F1 punishes the five classes the zero-shot prompt never predicts.

---

## Other evaluation scripts

| Script | Purpose |
|---|---|
| `scripts/build_human_eval.py` | Writes 126 hand-written rows from `HUMAN_EVAL` |
| `scripts/build_tool_data.py` | Writes 5,038 tool-train and 80 tool-eval rows; checks train/eval overlap |
| `scripts/eval_decision.py` | Accuracy, NLL, ECE, F1, bins, paired bootstrap, confusion CI, order-flip rate |
| `scripts/eval_aux_heads.py` | Yes/score head NLL vs heuristic score on generated replies |
| `scripts/train_yes_score_heads.py` | Fits both auxiliary heads into the probe artifact |
| `scripts/eval.py` | Perplexity, persona reward, tool triggers |
| `python -m hermitlm.tools.check` | Pre-deploy artifact and token checks |

`build_tool_data.py:400-403` raises `ValueError` if any eval query also appears in training, so the tool probe cannot memorize the test set.

---

## Caveats to remember

1. README numbers and `eval_out/*.json` numbers come from different runs. Prefer the JSON files for exact values.
2. PPO and DPO results predate the current corpus and were not rerun.
3. The probe's near-perfect template scores do not transfer to human phrasing: 0.9988 → 0.5303 on 126 hand-written rows.
4. `eval_out/human/` is not checked in, so the human-eval numbers exist only in the README.
5. `eval_out/decision/report.json` uses an older script format with a `grid` key; current runs report `n = rows − n_cal`.
6. The order-flip report is zero-shot only; the shipped router uses the supervised probe, which does not rotate.
7. Human-eval rows have empty `output`, so score-head evaluation uses replies generated by the model.

---

## Quick mind-test

`eval_out/report.json` gives a mean masked loss of about 0.657. What perplexity does that imply?

Compute `exp(0.658) = 1.931`. The model behaves as if it picks among about 1.9 equally likely tokens at each position. That is a narrow-domain result, not a general-language score.

## Math and calculations

### From loss to perplexity

$$ \Large \text{loss} = 0.6608 $$

$$ \Large \text{PPL} = 1.9364 $$

$$ \Large \text{surprise} = 0.6608 \text{ nats} \approx 0.953 \text{ bits} $$

### Tool probe accuracy from per-class counts

$$ \Large \text{tool accuracy} = \frac{0.85(20)+0.60(20)+0.80(20)+0.75(20)}{80} = \frac{60}{80} = 0.750 $$

### Human eval test size

$$ \Large \text{calibration rows} = \min(60, 126 \div 2) = 60 $$

$$ \Large \text{test rows} = 126 - 60 = 66 $$

---

## Code you should remember

| File and lines | What it does |
|---|---|
| `scripts/eval.py:38-46` | Perplexity proxy |
| `scripts/eval.py:47-73` | Generation reward and offline tool checks |
| `scripts/eval_decision.py:158-200` | Metric summary and bootstrap CIs |
| `scripts/eval_decision.py:273-385` | Probe evaluation path (with prior) |
| `scripts/eval_decision.py:332-343` | Confusion threshold sweep |
| `scripts/eval_decision.py:118-156` | Zero-shot order-flip report |
| `hermitlm/tools/metrics.py:26-120` | All metric implementations |

---

**Next:** [Chapter 22 — Glossary and Formula Sheet](22_glossary_math.md)
