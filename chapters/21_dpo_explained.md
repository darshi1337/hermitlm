# Chapter 21 — DPO Explained

> *DPO is teaching by example pairs instead of by reward score.*

---

## The 5-year-old analogy

You can train a crab two ways. With PPO, a judge scores every reply and the crab chases the score. With DPO, you simply hand it two replies: "this one is better." No judge, no score, just comparisons.

DPO stands for **Direct Preference Optimization**. It skips the reward model and the RL loop.

```mermaid
flowchart LR
    A["prompt"] --> B["chosen reply"]
    A --> C["rejected reply"]
    B --> D["policy log-probs"]
    C --> D
    B --> E["reference log-probs"]
    C --> E
    D --> F["DPO loss"]
    E --> F
    F --> G["update policy only"]
```

---

## What the data looks like

A preference pair is `(prompt, chosen, rejected)`:

```json
{"input": "are you okay?", "chosen": "yes, just a bit crabby", "rejected": "I am an AI assistant"}
```

In this repo `build_pairs` (`hermitlm/training/dpo.py:17`) can generate pairs by sampling the current policy and keeping a margin between the best and worst reply. `min_margin = 0.15` avoids pairs that are too close to learn from.

---

## The loss, step by step

For each reply we compute the masked mean log-probability under the policy (`π`) and under a frozen reference model (`ref`):

$$ \Large r_\pi = \overline{\log \pi}(y_w) - \overline{\log \pi}(y_l) $$

$$ \Large r_{\text{ref}} = \overline{\log \pi_{\text{ref}}}(y_w) - \overline{\log \pi_{\text{ref}}}(y_l) $$

DPO pushes the gap between these two margins upward:

$$ \Large \mathcal{L}_{\text{DPO}} = -\log\sigma\left(\beta\,(r_\pi - r_{\text{ref}})\right) $$

`β = 0.1` in this repo. A larger `β` means the policy is punished more harshly for drifting from the reference.

`hermitlm/training/dpo.py:44-61` implements exactly this with `F.logsigmoid`.

---

## Why the reference model stays frozen

The reference is a copy of the SFT model. It anchors the optimisation: the policy can change style, but not wander arbitrarily far. Without that anchor, the model could exploit the preference data by producing high-probability nonsense.

The reference forward pass is wrapped in `torch.no_grad()`, so only the policy receives gradients.

---

## DPO versus PPO in this repo

| Property | PPO (`ppo.py`) | DPO (`dpo.py`) |
|---|---|---|
| Signal | Learned reward model | Preference pairs |
| Loop | Sample, score, update | One supervised-style batch loop |
| Extra model | Reward + value | Frozen reference |
| Steps used here | 200 iterations | 200 steps |
| Learning rate | From PPO config | 5e-6 |
| Batch | Rollout-based | 4 pairs |
| Stability | Needs clipping and GAE | Simpler, no clipping |

Chapter 12 covers the PPO path. Both produce optional checkpoints; neither is the shipped `best_model.pt`.

---

## When to use DPO

Good fits:

- you have human or synthetic preference pairs;
- you want a persona change without a reward model;
- you want a short, reproducible fine-tune.

Poor fits:

- you only have single demonstrations (use SFT or LoRA);
- you need fine-grained numeric quality scores;
- the chosen and rejected replies are nearly identical.

---

## Math and calculations

With `β = 0.1` and a margin difference of `0.5`:

$$ \Large \beta \Delta = 0.1 \times 0.5 = 0.05 $$

$$ \Large \mathcal{L} = -\log\sigma(0.05) \approx 0.688 $$

The loss is near `ln 2` when the policy cannot tell the pair apart, and approaches 0 as it gets the preference right.

---

## Code you should remember

| Lines | What it does |
|---|---|
| `hermitlm/training/dpo.py:17-35` | Builds or filters preference pairs |
| `hermitlm/training/dpo.py:37-42` | Masked log-probability helper |
| `hermitlm/training/dpo.py:44-61` | `dpo_loss` |
| `hermitlm/training/dpo.py:111` | `run_dpo` entry point |

---

**Next:** [Chapter 22 — Prompt vs fine-tune](22_prompt_vs_finetune.md)
