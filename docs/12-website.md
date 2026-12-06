# Website

The chat UI in `web/` runs the model entirely client-side and can switch between eleven exported
variants from the Settings panel:

| Model | Checkpoint | ONNX artifact | Probe |
|---|---|---|---|
| legacy · absolute positions | `checkpoints/legacy_absolute/best_model.pt` | `model-legacy.quant.onnx` | `probe-legacy.json` |
| RoPE · current | `checkpoints/best_model.pt` | `model-rope.quant.onnx` | `probe-rope.json` |
| RoPE + LoRA | `checkpoints/lora_merged_model.pt` | `model-lora.quant.onnx` | `probe-lora.json` |
| RoPE + QLoRA | `checkpoints/qlora_merged_model.pt` | `model-qlora.quant.onnx` | `probe-qlora.json` |
| RoPE + PPO | `checkpoints/ppo_final.pt` | `model-ppo.quant.onnx` | `probe-ppo.json` |
| RoPE + DPO | `checkpoints/dpo_final.pt` | `model-dpo.quant.onnx` | `probe-dpo.json` |
| LoRA + PPO | `checkpoints/lora_ppo_final.pt` | `model-lora_ppo.quant.onnx` | `probe-lora_ppo.json` |
| LoRA + DPO | `checkpoints/lora_dpo_final.pt` | `model-lora_dpo.quant.onnx` | `probe-lora_dpo.json` |
| QLoRA + PPO | `checkpoints/qlora_ppo_final.pt` | `model-qlora_ppo.quant.onnx` | `probe-qlora_ppo.json` |
| QLoRA + DPO | `checkpoints/qlora_dpo_final.pt` | `model-qlora_dpo.quant.onnx` | `probe-qlora_dpo.json` |
| encoder-decoder · paired | `checkpoints/encoder_decoder.pt` | `model-encoder_decoder-encoder.quant.onnx` + `model-encoder_decoder-decoder.quant.onnx` | none |

`scripts/build_site_variants.py` exports and quantizes all eleven and writes `web/asset-manifest.json`
plus a variant-specific probe JSON for each. `web/models.json` lists the labels and file names; the
page reads it on startup, or falls back to the old single-model files if it is missing. A `?model=`
URL parameter selects a variant on load. The fp32 exports are dropped from the Pages artifact
(deploy.yml), so ten decoder graphs plus the two encoder-decoder graphs ship. The encoder-decoder variant has no intent chip; it treats the user message as a source sequence and decodes a reply token by token.

The page uses onnxruntime-web plus a from-scratch byte-level BPE tokenizer. `export_onnx.py`
copies `data/tokenizer.json` into `web/tokenizer.json` for the browser. The page generates
responses in the browser with no backend. A generated `web/asset-manifest.json` keys the browser Cache API
by the quantized model's SHA-256, so new deploys cannot pair stale cached weights with a fresh probe.

The UI streams tokens as they generate and offers temperature/top-K,
persona modes (normal/sleepy/hungry/guard-crab), a stop button, and speech synthesis.

The UI has a light/dark theme toggle (OS preference by default), a clear-chat button, and a
Settings panel with model, temperature, top-K, persona mode, voice output and a stop button.
Changing the model reloads its ONNX graph and probe artifact; generation is paused while the
new graph starts. Voice input uses the browser speech-recognition API when available; replies can
be read aloud with speech synthesis. `Enter` sends and `Esc` stops generation.

Every reply shows a probe decision-model intent chip (`web/intent.js` + the selected variant's
`probe-*.json`). Classification costs a single forward pass over the prompt. Each model has its
own fitted probe, so the hidden layer, temperatures and thresholds match the weights being used.
Each probe ships a label-free `L0` batch prior at $\lambda = 0.5$, applied identically in the API
and browser; the classifier reports `level: "L0"` when it is active. A high `p_yes` from the
calibrated yes/no head links to a web search.
The chip shows coarse and fine intent with confidence. Low confidence asks a clarifying question
with quick-reply chips instead of guessing. Settings shows per-intent session counts.

`.github/workflows/deploy.yml` exports the model and publishes
`web/` to GitHub Pages on every push to `main`.
