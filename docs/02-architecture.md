# Architecture

| Field | Value |
| --- | --- |
| Parameters | 8.29M (8,286,726) |
| Layers | 6 transformer blocks |
| Hidden dim (`d_model`) | 320 |
| Attention heads | 8 (40 dims per head) |
| FFN | 800 hidden, SwiGLU / SiLU |
| Vocabulary | 3,766 byte-level BPE tokens |
| Max sequence | 512 tokens |
| Norm | LayerNorm (pre-norm residual blocks) |
| Position | RoPE (rotary Q/K, no learned table) |
| LM head | Weight-tied with token embeddings |
| Dropout | 0.1 (disabled during probe fitting) |
| Web artifact | uint8 dynamic quantization (~9.9 MB vs 38.2 MB fp32) |
| LoRA fine-tuning | 253,440 trainable adapter params (`r=8`); base stays frozen |
| QLoRA fine-tuning | NF4-style 4-bit base, double-quantized scales, same 253,440 adapters |

Small causal transformer. Rotary positions, standard attention, LayerNorm, weight tying, and a compact SwiGLU feed-forward block.

### How the 8.29M count is derived

`HermitLM.param_count()` counts unique parameters (the tied `lm_head` is not counted twice):

| Component | Calculation | Parameters |
| --- | --- | --- |
| Token embedding | 3,766 × 320 | 1,205,120 |
| 6 × attention QKV | 6 × (320 × 960 + 960) | 1,848,960 |
| 6 × attention output | 6 × (320 × 320 + 320) | 616,320 |
| 6 × SwiGLU FFN | 6 × (3 × 320 × 800) | 4,608,000 |
| 6 × learnable `β` | 6 × 1 | 6 |
| 6 × block LayerNorms | 6 × (2 × 320 × 2) | 7,680 |
| Final LayerNorm | 2 × 320 | 640 |
| LM head | tied to token embedding | 0 |
| **Total** | | **8,286,726** |

The raw checkpoint `state_dict` sums to 9,491,846 because it stores `lm_head.weight` a second
time; weight tying removes that duplicate 1,205,120-parameter matrix. RoPE adds no trainable
parameters: its cosine and sine tables are non-persistent buffers, rebuilt from the config at
load time.

### Fine-tuning parameters

`hermitlm/training/lora.py` adds rank-8 adapters to attention QKV/output and FFN w1/w2/w3 in all
six blocks:

| Component | Calculation | Parameters |
| --- | --- | --- |
| Per block | `8 × (320 + 960 + 320 + 320 + 320 + 800 + 320 + 800 + 800 + 320)` | 42,240 |
| Six blocks | `6 × 42,240` | 253,440 |

That is 3.06% of the base model. Adapters are saved separately in `checkpoints/lora_adapter.pt`;
merging is done in a copy so hash-pinned probes stay valid.
