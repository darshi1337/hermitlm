# Chapter 19 — Glossary and Formula Sheet

> *Everything in one place. Use it as a reference while you read the code.*

---

## The 5-year-old analogy

The earlier chapters were a guided tour. This chapter is the **map and the dictionary**. If you forget what `β` means in DPO or how ECE is computed, come back here.

---

## The full path, in one picture

```mermaid
flowchart LR
A[text] --> B[BPE IDs]
B --> C[token embeddings]
C --> D[6 transformer blocks]
D --> E[final norm]
E --> F[logits]
F --> G[temperature + top-k]
G --> H[next token]
D --> I[last hidden state]
I --> J[probe heads]
J --> K[intent, p_yes, score]
```

One forward pass serves two jobs. Logits pick the next token. The hidden state answers questions about intent and reply quality. Both paths use the same six blocks.

---

## 1. Model hyperparameters

From `checkpoints/config.json` and `hermitlm/config.py`:

| Symbol | Name | Value |
|---|---|---:|
| `V` | vocabulary size | 3,766 |
| `D` | `d_model` | 320 |
| `L` | `n_layers` | 6 |
| `H` | `n_heads` | 8 |
| `d_k` | `head_dim = D/H` | 40 |
| `F` | `ffn_hidden` | 800 |
| `P_max` | `max_seq_len` | 512 |
| — | `pad_id` / `bos_id` / `eos_id` | 0 / 1 / 2 |
| — | dropout | 0.1 (SFT), 0.0 (PPO/DPO) |

### Training

| Symbol | Name | Value |
|---|---|---:|
| `B` | `batch_size` | 32 |
| `η` | `learning_rate` | 2e−4 |
| `η_min` | `min_lr` | 2e−5 |
| `W` | `warmup_steps` | 800 |
| `M` | `max_steps` | 32,000 |
| `λ` | `weight_decay` | 0.1 |
| — | `grad_clip` | 1.0 |
| — | `eval_interval` / `save_interval` | 200 / 1,000 |
| — | `seed` | 42 |
| — | `betas` (AdamW) | (0.9, 0.95) |

### Decision and runtime

| Name | Value |
|---|---:|
| Coarse intents | 7 (`a`–`g`) |
| Fine intents | 21 |
| Tool classes | 4 (math, web, faq, chat) |
| `escalation_threshold` (fitted) | 0.5140 |
| `clarify_threshold` (fitted) | 1.0000 |
| conformal target error | 0.1 |
| `TOOL_THRESHOLD` | 0.5 |
| `BEST_OF` | 3 |
| Default temperature / top-k / max tokens | 0.6 / 20 / 80 |
| Browser top-p | 0.95 |
| Calibration `t_range` | [−3, 3] |
| Head selection `t_range` | [−7, 7] |
| ECE bins | 10 |
| Bootstrap resamples | 1,000 (eval), 2,000 (metrics default) |

---

## 2. Every formula, grouped by chapter

### Chapter 2 — Tokenization

$$ \Large \text{chosen merge} = \arg\max_{a,b} \text{count}(a,b) $$

$$ \Large \text{vocabulary size} = 3 + 52 + 3{,}711 = 3{,}766 $$

$$ \Large \text{input tokens} = \text{ids}[0:-1] $$

$$ \Large \text{target tokens} = \text{ids}[1:] $$

### Chapter 3 — Embeddings

$$ \Large h_0 = \text{token embedding} $$

$$ \Large w \sim \mathcal{N}(0, 0.02^2) $$

$$ \Large \text{dropout scale} = \frac{1}{0.9} = 1.111 $$

### Chapter 5 — Attention

$$ \Large d_{\text{head}} = \frac{320}{8} = 40 $$

$$ \Large Q, K, V = \text{split}(x W_{\text{qkv}}) $$

$$ \Large \text{scores} = \frac{Q K^T}{\sqrt{40}} $$

### Chapter 6 — Transformer block

$$ \Large \mu = \text{mean}(x) $$

$$ \Large \sigma^2 = \text{variance}(x) $$

$$ \Large \hat{x} = \frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}} $$

$$ \Large y = \gamma\hat{x} + \beta $$

$$ \Large \text{swish}_\beta(z) = z\,\sigma(\beta z), \quad \beta_{\text{initial}} = 1 $$

$$ \Large \text{FFN}(x) = w_3\left(w_1 x \odot \text{swish}_{\beta}(w_2 x)\right) $$

$$ \Large x \leftarrow x + \text{attention}(\text{norm}_1(x)) $$

$$ \Large x \leftarrow x + \text{FFN}(\text{norm}_2(x)) $$

$$ \Large \frac{\partial}{\partial x}\left(x+f(x)\right) = I + \frac{\partial f}{\partial x} $$

### Chapter 7 — Full model

$$ \Large \text{logits} = \text{output head}\left(\text{final norm}\left(\text{block}_6\left(\ldots \text{block}_1(h_0)\right)\right)\right) $$

$$ \Large P = V D + P_{\max} D + L\left(4D^2 + 8D + 3 D F + 1\right) + 2D $$

Here `8D` is 4D of attention biases plus 4D of LayerNorm weights and biases per block.

$$ \Large \text{unique parameters} = 8{,}450{,}566 $$

$$ \Large \text{raw state dict entries} = 9{,}655{,}686 $$

### Chapter 9 — Training

$$ \Large \text{CE}_{ij} = -\log q_{ij,y_{ij}} $$

$$ \Large L_{\text{SFT}} = \frac{\sum_{ij} m_{ij}\,\text{CE}_{ij}}{\sum_{ij} m_{ij}} $$

$$ \Large \eta_s = \eta\frac{s}{W} \quad \text{when } s < W $$

$$ \Large p = \frac{s-W}{M-W} \quad \text{when } s \geq W $$

$$ \Large c = \frac{1}{2}\left(1+\cos(\pi p)\right) $$

$$ \Large \eta_s = \eta_{\min} + (\eta-\eta_{\min})c $$

AdamW uses these updates:

$$ \Large m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t $$

$$ \Large \beta_1 = 0.9 $$

$$ \Large v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2 $$

$$ \Large \beta_2 = 0.95 $$

$$ \Large \hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t} $$

$$ \Large \theta_t = \theta_{t-1} - \eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon} - \eta\lambda\theta_{t-1} $$

$$ \Large g \leftarrow g \cdot \min\left(1, \frac{1}{\|g\|_2}\right) $$

### Chapter 10 — Generation

$$ \Large z_v = \frac{\text{logit}_v}{T} $$

$$ \Large v_k = \text{k-th largest value of } z $$

$$ \Large z'_v = z_v \text{ when } z_v \geq v_k, \quad \text{otherwise } z'_v = -\infty $$

$$ \Large p_v = \frac{\exp(z'_v-m)}{\sum_u \exp(z'_u-m)}, \quad m = \max_u z'_u $$

$$ \Large \text{cutoff} = \min\left\{k : \sum_{j=1}^{k} p_j \geq p_{\text{top}}\right\} $$

$$ \Large p'_i = \frac{p_i}{\sum_{j=1}^{\text{cutoff}} p_j} $$

$$ \Large \text{next token} \sim \text{multinomial}(p') $$

$$ \Large \text{stop when next token} \in \{\text{eos}, \text{bos}\} $$

### Chapter 11 — Tools

$$ \Large P(\text{check } k \text{ decides}) = \left(\prod_{i=1}^{k-1}(1-p_i)\right)p_k $$

$$ \Large \text{dispatch tool when probe confidence} \geq 0.5 $$

$$ \Large \text{escalate to web when } p_{\text{yes}} \geq 0.5140 $$

$$ \Large \text{ask for clarification when confidence} < 1.0000 \text{ and } p_{\text{yes}} < 0.5140 $$

Split-conformal fitting uses `x_(i)`, the `i`-th sorted calibration score:

$$ \Large q = \alpha \text{ for the lower tail}, \quad q = 1-\alpha \text{ for the upper tail}, \quad \alpha = 0.1 $$

$$ \Large i = \min\left(n, \max\left(1, \lceil(n+1)q\rceil\right)\right) $$

$$ \Large \text{threshold} = x_{(i)}, \quad n = 955 $$

### Chapter 12 — Decision model

$$ \Large x = \frac{h-\mu}{\sigma} $$

$$ \Large s = W x + b $$

$$ \Large \log p = \log\,\text{softmax}\left(\frac{s}{T}\right) $$

Option rotation averages the log-probability of each class under two letter assignments:

$$ \Large \text{score}_s(c) = \log p_s\left(\text{letter}_s(c)\right) $$

$$ \Large \text{score}(c) = \frac{1}{|S|}\sum_{s\in S}\text{score}_s(c), \quad S=\{0,4\} \text{ when } k=7 $$

$$ \Large A = X^T X + \alpha I $$

$$ \Large W^T = A^{-1} X^T (Y-\bar{y}) $$

$$ \Large \text{target}_{\text{own}} = \frac{n_c+1}{n_c+2} $$

$$ \Large \text{target}_{\text{rest}} = \frac{1-\text{target}_{\text{own}}}{K-1} $$

$$ \Large T^* = \exp\left(\arg\min_t \text{NLL}\left(s e^{-t}, \text{targets}\right)\right) $$

`\bar{p}_c` is the pool's mean predicted probability for class `c`:

$$ \Large \pi_c = \frac{\max(\bar{p}_c, 10^{-6})}{\sum_j \max(\bar{p}_j, 10^{-6})} $$

$$ \Large \text{corrected}_c = \log p_c - \lambda\log\pi_c $$

$$ \Large p_c = \text{softmax}(\text{corrected})_c $$

$$ \Large \text{accuracy} = \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\left[\arg\max_c p_{i,c} = y_i\right] $$

$$ \Large \text{NLL} = -\frac{1}{n}\sum_{i=1}^{n}\log\max\left(p_{i,y_i}, 10^{-12}\right) $$

$$ \Large \text{ECE} = \sum_{b=1}^{B}\frac{n_b}{n}\left|\text{confidence}_b - \text{accuracy}_b\right| $$

$$ \Large \text{macro F1} = \frac{1}{K}\sum_{c=1}^{K}\frac{2 P_c R_c}{P_c+R_c} $$

$$ \Large \text{95\% CI} = \left[\text{2.5th percentile}, \text{97.5th percentile}\right] $$

### Chapter 16 — Full and preference tuning

Score-head reranking uses the calibrated levels `level_k` from `web/probe.json`:

$$ \Large \text{expected} = \sum_{k=0}^{4} \text{level}_k\,p_k $$

$$ \Large R = 2\min(\text{overlap}, 0.4) - 1.5\,\text{repetition} - \text{length penalty} - \text{style penalty} - 3\,\text{break-phrase count} $$

### Chapter 17 — Export

$$ \Large \text{scale} = \frac{r_{\max}-r_{\min}}{255} $$

$$ \Large \text{zero point} = \text{round}\left(-\frac{r_{\min}}{\text{scale}}\right) $$

$$ \Large q = \text{clip}\left(\text{round}\left(\frac{r}{\text{scale}}\right)+\text{zero point}, 0, 255\right) $$

### Chapter 18 — Evaluation

$$ \Large \text{PPL} = 1.931 $$

$$ \Large \text{tool-trigger rate} = \frac{2}{3} $$

$$ \Large \text{paired CI} = \text{bootstrap distribution of }(\text{stat}_b-\text{stat}_a) $$

---

### Chapters 13–16 — Fine-tuning

$$ \Large \Delta W = BA $$

$$ \Large h = Wx + \frac{\alpha}{r}BAx $$

$$ \Large P_{\text{LoRA}} = r\sum_{\ell}(in_\ell + out_\ell) = 253{,}440 $$

$$ \Large \text{LoRA share} = \frac{253{,}440}{8{,}286{,}726} = 3.06\% $$

$$ \Large \mathcal{L}_{\text{DPO}} = -\log\sigma\left(\beta\,(r_\pi - r_{\text{ref}})\right) $$

---

## 3. Parameter breakdown

| Component | Calculation | Parameters |
|---|---|---:|
| Token embedding | 3,766 × 320 | 1,205,120 |
| 6 × attention QKV | 6 × (320×960 + 960) | 1,848,960 |
| 6 × attention output | 6 × (320×320 + 320) | 616,320 |
| 6 × SwiGLU FFN | 6 × 3 × 320 × 800 | 4,608,000 |
| 6 × learnable `β` | 6 × 1 | 6 |
| 12 block LayerNorms | 12 × 640 | 7,680 |
| Final LayerNorm | 640 | 640 |
| LM head | tied | 0 |
| **Unique total** | | **8,286,726** |
| Duplicate tied weight | 3,766 × 320 | 1,205,120 |
| **Raw checkpoint** | | **9,491,846** |

---

## 4. File map

| Path | Role |
|---|---|
| `hermitlm/config.py` | Model, training and PPO dataclasses |
| `hermitlm/settings.py` | Environment defaults and thresholds |
| `hermitlm/training/model.py` | All neural network code |
| `hermitlm/training/dataset.py` | Data formatting and batching |
| `hermitlm/training/train.py` | SFT loop |
| `hermitlm/training/generate_data.py` | Template and persona data generation |
| `hermitlm/training/natural_data.py` | Natural paraphrases |
| `hermitlm/training/reward.py` | Persona scorecard |
| `hermitlm/training/ppo.py`, `dpo.py` | Optional preference tuning |
| `hermitlm/runtime/inference.py` | Chat engine |
| `hermitlm/runtime/api.py` | FastAPI endpoints |
| `hermitlm/tools/router.py` | Tool cascade |
| `hermitlm/tools/decision_model.py` | Probe heads and classification |
| `hermitlm/tools/heads.py` | Ridge, LDA, head selection |
| `hermitlm/tools/calibration.py` | Platt targets, temperature search |
| `hermitlm/tools/prior.py` | Batch prior correction |
| `hermitlm/tools/metrics.py` | Accuracy, NLL, ECE, F1, bootstrap |
| `hermitlm/tools/artifacts.py` | SHA-256 pinning |
| `scripts/export_onnx.py`, `quantize_onnx.py` | Browser artifacts |
| `scripts/train_probe.py`, `train_tool_probe.py` | Head fitting |
| `scripts/fit_probe_prior.py` | Label-free prior fitting into a probe artifact |
| `scripts/train_yes_score_heads.py` | Yes/no and score head fitting |
| `scripts/eval_aux_heads.py` | Score-head vs heuristic NLL report |
| `scripts/eval.py`, `eval_decision.py` | Evaluation |
| `scripts/retrain_all.sh`, `retrain_resume.ps1` | Pipeline runners |
| `web/` | Browser UI and ONNX artifacts |
| `.github/workflows/deploy.yml` | Pages deployment |

---

## 5. Glossary

| Term | Meaning |
|---|---|
| **BPE** | Byte pair encoding. A tokenizer that joins frequent pieces. |
| **Byte-level** | The smallest pieces are bytes, so any text can be encoded. |
| **Logit** | An unnormalized score before softmax. |
| **Softmax** | Turns scores into probabilities that sum to 1. |
| **Attention** | A weighted look-back over previous tokens. |
| **Causal mask** | Blocks attention to future positions. |
| **Pre-norm** | Normalize before a sublayer, then add a residual. |
| **SwiGLU** | Gated feed-forward network using a learnable Swish gate. |
| **Weight tying** | Sharing the embedding matrix with the output head. |
| **Cross-entropy** | −log probability assigned to the correct token. |
| **Perplexity** | exp(loss). Lower means less surprised. |
| **AdamW** | Adam optimizer with decoupled weight decay. |
| **Warmup** | Linearly increasing learning rate at the start. |
| **Cosine decay** | Slowly lowering the learning rate with a cosine curve. |
| **Temperature** | Divides logits to sharpen or flatten sampling. |
| **KV cache** | Stored keys and values from earlier tokens so generation does not recompute them. |
| **Label smoothing** | Spreads a little target mass over other vocabulary items. |
| **Gradient accumulation** | Several microbatches share one optimizer step to emulate a larger batch. |
| **Beam search** | Keeps the top k partial sequences by cumulative log-probability. |
| **Checkpoint averaging** | Element-wise mean of the last k checkpoints, used as a cheap ensemble. |
| **Batch prior (L0)** | Mean predicted class probability over an unlabelled pool; subtracted as `λ log π` to undo label bias. |
| **Option rotation** | Repeats a multiple-choice prompt with the classes assigned to different letters and averages the result. |
| **p_yes** | Calibrated probability that a message is out of scope; replaces the ad-hoc confused flag. |
| **Expected score** | `sum(level_k * p_k)` over calibrated reply-quality levels, used to rerank best-of-N candidates. |
| **top-k** | Keep only the k largest logits. |
| **top-p** | Keep the smallest set reaching cumulative probability p. |
| **EOS / BOS** | End-of-sequence and beginning-of-sequence markers. |
| **Probe** | A small classifier trained on frozen hidden states. |
| **Platt scaling** | Smoothing hard targets to avoid overconfidence. |
| **Temperature calibration** | Fitting T to minimize log loss. |
| **ECE** | Gap between confidence and accuracy. |
| **Macro F1** | Unweighted mean of per-class F1 scores. |
| **Bootstrap CI** | Confidence interval from resampling with replacement. |
| **PPO** | Policy gradient with a clipped update and a KL penalty. |
| **GAE** | Generalized advantage estimate, balancing bias and variance. |
| **DPO** | Preference optimization without a value network or rollouts. |
| **ONNX** | Portable model graph format. |
| **Dynamic quantization** | Offline integer weights, runtime activation scales. |
| **SHA-256 pinning** | Hash checks that stop stale artifacts from loading. |

---

## 6. Known mismatches in the repository

These are real. They are listed so you do not debug them twice.

| Issue | Details |
|---|---|
| Stale config default | `HermitConfig.vocab_size = 2833`; shipped tokenizer is 3,766 |
| Stale local web artifacts | Local ONNX has 2,831-token vocab; deploy CI regenerates it |
| Three vocab eras | 2,833 default, 2,831 older PPO/DPO/final run, 3,766 current |
| Two training runs | `best_model.pt` step 27,200; `final_model.pt` from an older 30k run |
| Eval table vs reports | `docs/05-eval.md:19` reward 0.461 vs `eval_out/sft/report.json` 0.461 |
| Probe template vs human | 0.9988 template accuracy vs 0.5303 on 126 hand-written rows |
| `--epochs 30` in retrain scripts | Neither probe trainer defines that flag; remove it |
| Tags parsed only in user text | Generated tool tags are not rescanned |
| No top-p in Python | top-p exists only in `web/model.js` |
| No true API token streaming | `/chat/stream` streams whitespace-split words |

---

## 7. Quick sanity checks

```bash
# parameter count with the shipped vocabulary
python - <<'PY'
from hermitlm.config import HermitConfig
from hermitlm.training.model import HermitLM
c = HermitConfig(); c.vocab_size = 3766
m = HermitLM(c)
print(m.param_count())   # 8286726
PY

# dataset sizes
wc -l data/train.jsonl data/eval.jsonl data/human_eval.jsonl

# artifact sizes
stat -c '%n %s' web/model.onnx web/model.quant.onnx web/probe.json

# evaluation
python scripts/eval.py --checkpoint checkpoints/best_model.pt --out-dir eval_out/sft
python scripts/eval_decision.py --method probe --max-n 5000 --cal-n 1000 \
  --bootstrap 1000 --out-dir eval_out/decision_probe
python scripts/eval_decision.py --method logit --max-n 400 --cal-n 200 \
  --bootstrap 0 --out-dir eval_out/decision_order

# refresh the shipped L0 prior and the browser probe
python scripts/fit_probe_prior.py --max-n 4000
python scripts/train_yes_score_heads.py --score-n 6000 --device xpu
python scripts/export_probe.py --output web/probe.json
python scripts/eval_aux_heads.py --out-dir eval_out/aux_heads

# deploy diagnostics
python -m hermitlm.tools.check
pytest -q
ruff check .
```

---

**Next:** [Chapters index](README.md)
