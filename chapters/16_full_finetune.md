# Chapter 16 — Full Fine-Tuning and Preference Tuning

> *Full fine-tuning moves every knob. Preference tuning teaches the crab which reply is better.*

---

## The 5-year-old analogy

A full fine-tune sends the whole crab back to school. Every one of its 8.29 million settings can change. Preference tuning is a stricter teacher: instead of a single correct answer, it shows two replies and says which one a good crab would give.

`hermitlm/training/train.py` produced the shipped RoPE checkpoint with full SFT. PPO and DPO are optional stages layered on top of an SFT model.

```mermaid
flowchart TD
    A["best_model.pt<br/>8.29M params"] --> B["train.py: AdamW on every parameter"]
    B --> C["new best_model.pt"]
    C --> D["PPO: score replies, clipped update"]
    C --> E["DPO: chosen vs rejected pairs"]
    D --> F["checkpoints/ppo/"]
    E --> G["checkpoints/dpo/"]
```

---

## Full fine-tuning

For each batch, the model predicts the next token, masked cross-entropy measures the mistake, gradients flow through every parameter, and AdamW nudges them. The shipped run used:

| Setting | Value |
|---|---:|
| Batch size | 32 |
| Learning rate | 2e-4 → 2e-5 (cosine) |
| Warmup | 800 steps |
| Configured max steps | 32,000 |
| Actual best step | 27,200 |
| Weight decay / grad clip | 0.1 / 1.0 |
| Device | Intel Arc XPU |

$$ \Large \eta_t = \eta_{\min} + (\eta_0 - \eta_{\min})\cdot\frac{1 + \cos(\pi p)}{2} $$

A full fine-tune overwrites `best_model.pt`, so the hash-pinned probes, yes/score heads, thresholds, ONNX exports and eval numbers all have to be rebuilt. `scripts/rope_retrain.ps1` is that pipeline.

Use full fine-tuning when you want one permanent persona and can afford the rebuild. LoRA is cheaper and leaves the shipped artifacts valid.

$$ \Large \text{AdamW state for full model} \approx 8{,}286{,}726 \times 8 = 66{,}293{,}808 \text{ bytes} $$

---

## Preference tuning: PPO

After SFT the crab can speak but sometimes says "As an AI language model...". A scorecard (`hermitlm/training/reward.py:111-125`) gives plus points for crab vocabulary and minus points for repetition, shouting, bad length and character breaks:

$$ \Large R = 2.0\min(\text{overlap}, 0.4) - 1.5\,\text{repetition} - \text{length penalty} - \text{style penalty} - 3\,\text{break-phrase count} $$

PPO samples 16 prompts for 200 iterations, scores replies, and updates a policy with a value head. A KL penalty keeps it near the frozen SFT model:

$$ \Large \text{kl}_t = \log\pi_{\text{old}}(a_t|s_t) - \log\pi_{\text{ref}}(a_t|s_t) $$

$$ \Large r_t = -0.15\,\text{kl}_t,\qquad r_T \leftarrow r_T + \text{score}(\text{reply}) $$

Generalised advantage estimation (`ppo.py:212-219`) uses `γ = 1.0`, `λ = 0.95`:

$$ \Large \delta_t = r_t + \gamma V_{t+1} - V_t $$

$$ \Large \hat{A}_t = \delta_t + \gamma\lambda\hat{A}_{t+1} $$

The clipped surrogate prevents huge jumps (`ppo.py:263-271`):

$$ \Large \rho_t(\theta) = \exp\left(\log\pi_{\text{new}} - \log\pi_{\text{old}}\right) $$

$$ \Large L_{\text{policy}} = -\text{mean}\left[\min\left(\rho_t\hat{A}_t,\ \text{clip}(\rho_t,0.8,1.2)\hat{A}_t\right)\right] $$

$$ \Large L_{\text{total}} = L_{\text{policy}} + 0.5L_{\text{value}} - 0.01H $$

$$ \Large 200 \times 4 \times \frac{16}{8} = 1{,}600 \text{ optimizer steps} $$

A probability ratio of 1.5 is clamped to 1.2; 0.6 is clamped to 0.8.

---

## Preference tuning: DPO

DPO removes the reward model, value head and rollout loop. It needs only pairs `(prompt, chosen, rejected)`. `build_pairs` (`dpo.py:17`) samples four candidates at `temperature = 0.8`, keeps the best and worst, and requires a score gap of at least `0.15`.

For each reply we compute the masked mean log-probability under the policy and a frozen reference:

$$ \Large r_\pi = \overline{\log \pi}(y_w) - \overline{\log \pi}(y_l) $$

$$ \Large r_{\text{ref}} = \overline{\log \pi_{\text{ref}}}(y_w) - \overline{\log \pi_{\text{ref}}}(y_l) $$

$$ \Large \mathcal{L}_{\text{DPO}} = -\log\sigma\left(\beta\,(r_\pi - r_{\text{ref}})\right),\qquad \beta = 0.1 $$

With `β = 0.1` and a margin difference of `0.5`:

$$ \Large \mathcal{L} = -\log\sigma(0.05) \approx 0.688 $$

The reference is a copy of the SFT model, run under `torch.no_grad()`. It anchors optimisation so the policy cannot drift into high-probability nonsense. `dpo.py:44-61` implements the loss with `F.logsigmoid`.

| Property | PPO (`ppo.py`) | DPO (`dpo.py`) |
|---|---|---|
| Signal | Scorecard reward | Preference pairs |
| Loop | Sample, score, update | One supervised-style batch loop |
| Extra model | Reward + value head | Frozen reference |
| Learning rate | 1e-5 | 5e-6 |
| Stability | Clipping + GAE | Simpler, no clipping |

Use PPO when a reward scorecard exists and exploration helps. Use DPO when preference pairs are easier to collect. Neither checkpoint is the shipped model; both are demonstrations that the stages work.

---

## Math and calculations

$$ \Large \text{maximum overlap credit} = 2 \times 0.4 = +0.8 $$

$$ \Large \text{empty reply reward} = -3.0 $$

$$ \Large \text{PPO rollouts} = 16 \times 200 = 3{,}200 $$

$$ \Large \text{DPO generations} = 200 \times 4 \times 4 = 3{,}200 $$

$$ \Large \text{DPO learning-rate ratio} = \frac{5\times10^{-6}}{2\times10^{-4}} = \frac{1}{40} $$

---

## Code you should remember

| File and lines | What it does |
|---|---|
| `hermitlm/training/train.py:63-70` | Cosine learning-rate schedule |
| `hermitlm/training/reward.py:111-125` | Persona reward scorecard |
| `hermitlm/training/ppo.py:191-229` | KL rewards, GAE, whitening |
| `hermitlm/training/ppo.py:232-287` | Clipped surrogate |
| `hermitlm/training/dpo.py:17-61` | Pairs and DPO loss |
| `scripts/rope_retrain.ps1` | Full downstream rebuild pipeline |

---

**Next:** [Chapter 17 — Export and the Browser](17_export_browser.md)
