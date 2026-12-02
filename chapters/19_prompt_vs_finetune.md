# Chapter 19 — Prompt vs Fine-Tune

> *A prompt is a note you hand the crab. A fine-tune changes the crab.*

---

## The 5-year-old analogy

If the crab sometimes forgets to say "oh. it's you...", you can pin a note on its tank: "always greet like a crab." That is a prompt. It works today, costs nothing, and can be torn off.

If you want the crab to *be* a librarian for the rest of its life, you send it to training. That is a fine-tune. It costs time, but the behaviour is always on.

```mermaid
flowchart TD
    A["Need a behaviour change"] --> B{"Same prompt<br/>every time?"}
    B -->|yes| C["Write a better prompt"]
    B -->|no| D{"Many examples<br/>available?"}
    D -->|few| C
    D -->|many| E["LoRA fine-tune"]
    E --> F{"Permanent<br/>single task?"}
    F -->|yes| G["Full fine-tune or DPO"]
    F -->|no| H["Keep the adapter"]
```

---

## The decision table

| Question | Prompt | LoRA | Full / DPO |
|---|---|---|---|
| Cost to try | Seconds | Minutes | Hours |
| Needs labelled data | No | Yes | Yes |
| Uses context tokens | Yes | No | No |
| Changes base checkpoint | No | No | Yes |
| Rebuild probes | No | No | Yes |
| Many variants at once | Easy | Easy | Expensive |
| Deep style change | Weak | Good | Best |

A prompt competes with the conversation for the 512-token window. LoRA and full fine-tuning bake the behaviour into weights, leaving the window free.

---

## Cost math for this repo

A LoRA adapter at `r = 8` stores:

$$ \Large 253{,}440 \times 4 = 1{,}013{,}760 \text{ bytes} $$

A full checkpoint stores:

$$ \Large 8{,}286{,}726 \times 4 = 33{,}146{,}904 \text{ bytes} $$

The adapter is about **3.1%** of the full checkpoint. With ten personas, full fine-tuning costs ten full checkpoints; LoRA costs one base plus ten small adapters.

---

## A hybrid workflow

The best answer is often both:

1. Use a prompt to specify the immediate task and format.
2. Use LoRA to teach the recurring persona and tool conventions.
3. Keep the base checkpoint and probes untouched, so the browser stays valid.

This is how HermitLM is organised: `[mode crab]` prefixes in the training data teach the persona at the weight level, while the runtime prompt still controls temperature, top-k and tool hints.

---

## When to choose what in HermitLM

| Goal | Use |
|---|---|
| Try a new tone once | Prompt |
| A new recurring persona | `train_lora.py` |
| A permanent base model | `train.py` |
| Better replies from pairs | `dpo.py` |
| A new hard behaviour with a reward | `ppo.py` |
| Ship to the browser unchanged | LoRA adapter, base untouched |

---

## Further reading

The seven chapters in this section mirror [the reference fine-tuning guide](https://github.com/raiyanyahya/how-to-train-your-gpt/blob/master/fine-tuning/README.md). That guide adds a runnable LoRA notebook; this textbook uses HermitLM's own `lora.py` and `train_lora.py` instead.

---

## Math and calculations

$$ \Large \text{adapter ratio} = \frac{1{,}013{,}760}{33{,}146{,}904} = 3.06\% $$

$$ \Large \text{prompt cost} = \text{tokens used by instructions} $$

$$ \Large \text{fine-tune cost} = \text{training steps} \times \text{time per step} $$

---

## Code you should remember

| File | What it does |
|---|---|
| `hermitlm/training/train_lora.py` | Cheap, reversible behaviour change |
| `hermitlm/training/train.py` | Permanent base change |
| `hermitlm/training/dpo.py` | Preference-pair fine-tune |
| `runtime/inference.py` | Prompt-side controls at inference time |

---

**Next:** [Chapter 20 — Export and the Browser](20_export_browser.md)
