# Chapter 17 — Export and the Browser

> *The training rig stays on the workbench. A quantized copy of the model goes into the shop window.*

---

## The 5-year-old analogy

PyTorch is a big workshop full of tools. A browser is a small backpack. To fit the crab into the backpack we:

1. trace the model into a **portable recipe** (ONNX)
2. replace most 32-bit numbers with **8-bit numbers** (quantization)
3. let the browser run the recipe with **onnxruntime-web** on WASM

The result is 9,882,076 bytes instead of 38,232,813 bytes. The model still speaks crab.

The site now exports eleven variants, not one. `scripts/build_site_variants.py` calls
`export_onnx.py --name model-<variant>` for the ten decoder-only variants and
`export_encoder_decoder_onnx.py` for the paired model, quantizes each graph, and exports a matching
`probe-<variant>.json` where a probe exists. The legacy checkpoint needs `config.use_rope = False` so its learned
`pos_emb` is restored; the LoRA/QLoRA variants are built by merging adapters into copies of the
RoPE checkpoint; the PPO/DPO variants are preference-tuned finals. The encoder-decoder uses two
graphs — encoder and decoder — and has no intent probe. `web/models.json` tells the
settings dropdown which files to load, and
`web/asset-manifest.json` carries a SHA-256 for each quantized graph so switching models cannot mix
cached weights with the wrong probe.

```mermaid
flowchart TD
    A["checkpoints/best_model.pt"] --> B["export_onnx.py"]
    B --> C["web/model.onnx<br/>38.2 MB, fp32"]
    B --> D["ChatWithHidden wrapper<br/>logits + last_hidden"]
    C --> E["quantize_onnx.py"]
    E --> F["web/model.quant.onnx<br/>9.9 MB, uint8"]
    F --> G["onnxruntime-web session"]
    H["web/probe.json"] --> I["web/intent.js"]
    G --> J["generate tokens"]
    I --> K["classify intent"]
```

---

## Why export at all

A PyTorch checkpoint needs Python, PyTorch and the matching class definitions. A browser has none of those. ONNX writes the graph as a portable file with named inputs and outputs.

The exporter saves two outputs. `logits` drives sampling. `last_hidden` feeds the probe head that reads intent. Both come from one forward pass.

The page caches the quantized graph by hash. A new artifact gets a new cache key, so stale weights cannot linger.

---

## ONNX export

`scripts/export_onnx.py:22-46`:

```python
22:    # Export the hidden layer selected by the probe head, so the browser
23:    # computes exactly the features the head was fitted on.
24:    probe_path = Path("checkpoints/decision_probe.pt")
25:    layer = None
26:    if probe_path.exists():
27:        probe = torch.load(probe_path, map_location="cpu", weights_only=True)
28:        from hermitlm.tools.decision_model import _resolved_layer
29:
30:        resolved = _resolved_layer(probe)
31:        if resolved is not None and resolved >= 0:
32:            layer = resolved
33:    wrapper = ChatWithHidden(model, layer=layer)
34:    dummy = torch.randint(0, config.vocab_size, (1, 8), dtype=torch.long)
35:
36:    onnx_path = output_dir / "model.onnx"
37:    torch.onnx.export(
38:        wrapper,
39:        (dummy,),
40:        str(onnx_path),
41:        input_names=["input_ids"],
42:        output_names=["logits", "last_hidden"],
43:        dynamic_axes={"input_ids": {1: "seq_len"}, "logits": {1: "seq_len"}},
44:        opset_version=opset,
45:        dynamo=False,
46:    )
```

Key choices:

| Choice | Reason |
|---|---|
| `ChatWithHidden` wrapper | One forward pass returns both logits and probe features |
| `dynamic_axes` | Sequence length is not fixed at 8; it grows as tokens are generated |
| `opset_version=17` | Compatibility with onnxruntime-web |
| `dynamo=False` | Legacy TorchScript exporter path |
| Copy `tokenizer.json` | The browser needs the exact vocabulary |

`_resolved_layer()` accepts `chosen_layer`, `layer` or the older `selection` dict. For the shipped
probe it returns `5`, so `layer = 5` and the wrapper uses the hidden state after the sixth block
(`model.py:281-282`).

Exported graph (inspected from the file itself):

| Property | Value |
|---|---|
| Input | `input_ids[1, seq_len]` |
| Outputs | `logits[1, seq_len, 2831]`, `last_hidden[1, 320]` |
| Nodes | 354 |
| Float32 initializers | 71 |

> The local `web/model.onnx` was exported from an older 2,831-vocabulary checkpoint. Deploy CI regenerates it from the current model. Chapter 1 notes this mismatch.

---

## What quantization trades

Float32 stores each weight in four bytes. uint8 stores it in one byte. Quantization divides the float range into 256 steps and stores an integer step for each weight.

A scale and a zero-point rebuild an approximate float at run time. The error stays small for weights with a narrow range. The gain is a 3.94 times smaller download.

Dynamic quantization fixes the integer weights offline and computes activation scales during inference. The browser pays a little arithmetic to save a lot of bandwidth.

## Dynamic quantization

`scripts/quantize_onnx.py:6-15` is the whole script:

```python
 6: def main():
 7:     from onnxruntime.quantization import QuantType, quantize_dynamic
 9:     p = argparse.ArgumentParser()
10:     p.add_argument("--input", default="web/model.onnx")
11:     p.add_argument("--output", default="web/model.quant.onnx")
12:     a = p.parse_args()
13:     quantize_dynamic(Path(a.input), Path(a.output), weight_type=QuantType.QUInt8)
14:     inp, out = Path(a.input).stat().st_size, Path(a.output).stat().st_size
15:     print(f"{inp/1e6:.1f}MB -> {out/1e6:.1f}MB : {a.output}")
```

**Dynamic** means weights are quantized offline but activation scales are computed at runtime. No calibration dataset is needed.

The quantized graph contains:

- 66 uint8 weight arrays
- 31 `MatMulInteger` nodes (integer matrix products)
- 25 `DynamicQuantizeLinear` nodes (runtime activation quantization)
- 2 `DequantizeLinear` nodes (restore float for LayerNorm and output)

### The affine quantization formula

For a real value `r` mapped to an unsigned 8-bit integer `q ∈ [0, 255]`:

$$ \Large \text{scale} = \frac{r_{\max}-r_{\min}}{q_{\max}-q_{\min}} $$

$$ \Large \text{zero point} = \text{clip}\left(\text{round}\left(q_{\min} - \frac{r_{\min}}{\text{scale}}\right), 0, 255\right) $$

$$ \Large q = \text{clip}\left(\text{round}\left(\frac{r}{\text{scale}}\right) + \text{zero point}, 0, 255\right) $$

$$ \Large \hat{r} = \text{scale} \times (q - \text{zero point}) $$

Worked example with weights in `[−0.5, 0.5]`:

$$ \Large \text{scale} = \frac{0.5-(-0.5)}{255} = \frac{1}{255} = 0.00392157 $$

$$ \Large \text{zero point} = \text{round}\left(0-\frac{-0.5}{0.00392157}\right) = \text{round}(127.5) = 128 $$

$$ \Large r = 0.25 $$

$$ \Large q = \text{round}\left(\frac{0.25}{0.00392157}\right)+128 = 64+128 = 192 $$

$$ \Large \hat{r} = 0.00392157 \times (192-128) = 0.25098 $$

The reconstruction error is about 0.001, small compared with model weight noise.

### Size math

$$ \Large \text{fp32 size} = 36{,}282{,}163 \text{ bytes} $$

$$ \Large \text{uint8 size} = 9{,}215{,}272 \text{ bytes} $$

$$ \Large \text{compression ratio} = \frac{36{,}282{,}163}{9{,}215{,}272} = 3.94\times $$

$$ \Large \text{size reduction} = 1-\frac{9{,}215{,}272}{36{,}282{,}163} = 74.6\% $$

Not every array shrinks 4×. LayerNorm scales, biases and scale/zero-point parameters stay float32, which is why the ratio is below 4.

---

## Probe export and the asset manifest

`scripts/export_probe.py:14-19` calls `export_probe()` to write `web/probe.json`. The JSON contains:

| Key | Value |
|---|---|
| `options` | `["a","b","c","d","e","f","g"]` |
| `fine_options` | 21 sorted fine labels |
| `head7`, `head_bin`, `head21` | weight and bias matrices |
| `temperature7`, `temperature_bin`, `temperature21` | 0.07181, 0.11627, 60.09169 |
| `head_yes`, `temperature_yes` | calibrated out-of-scope head |
| `head_score`, `temperature_score` | 5-way reply-quality head |
| `score_levels`, `score_thresholds`, `score_labels` | level centres, bucket edges and label tokens (`0`–`4`) |
| `chosen_layer`, `head_layer` | layer the heads were fitted on (`5` = sixth block, `-1` = final hidden state) |
| `thresholds` | fit-time clarify/escalation/tool thresholds |
| `refit` | per-head solver, alpha, temperature plus fold count and seed |
| `priors` | label-free coarse/confused/fine/yes/score priors fitted by `scripts/fit_probe_prior.py` and `scripts/train_yes_score_heads.py` |
| `prior_lambda` | 0.5 |
| `schema_version` | 3 |
| three SHA-256 hashes | checkpoint, tokenizer, prompt template |

File size: 251,637 bytes. `export_probe()` emits all heads and priors for both selection-format
and legacy artifacts, so the browser and the API apply the same corrections.

`scripts/write_asset_manifest.py:21-33` writes `asset-manifest.json` with the SHA-256 and byte size of `model.quant.onnx`, `tokenizer.json` and `probe.json`. The browser uses the model hash as the Cache API version (`web/model.js:9-18`):

```javascript
 9: export async function fetchAssetVersion() {
10:   try {
11:     const res = await fetch("./asset-manifest.json", { cache: "no-store" });
12:     if (!res.ok) return DEFAULT_ASSET_VERSION;
13:     const manifest = await res.json();
14:     return (manifest["model.quant.onnx"] || {}).sha256 || DEFAULT_ASSET_VERSION;
```

A new deploy therefore cannot pair stale cached weights with a fresh probe.

---

## Browser session and inference

`web/model.js:157-173` creates the session:

```javascript
157:  static async load(modelUrl, { onProgress, version } = {}) {
158:    const data = await HermitModel.fetchBuffer(modelUrl, { version, onProgress: ... });
168:    const session = await ort.InferenceSession.create(data, {
169:      executionProviders: ["wasm"],
170:    });
172:    return new HermitModel(session);
173:  }
```

`web/index.html:584-620` starts everything: download runtime, load tokenizer and quantized model (fall back to fp32), load the probe, enable the input box.

Each generation step (`web/model.js:208-228`):

```javascript
208:      const inputTensor = new ort.Tensor(
209:        "int64",
210:        BigInt64Array.from(context.map((id) => BigInt(id))),
211:        [1, context.length]
212:      );
213:
214:      const results = await this.session.run({ input_ids: inputTensor });
215:      const logits = results.logits;
218:      const lastLogits = logits.data.subarray(
219:        (T - 1) * vocabSize,
220:        T * vocabSize
221:      );
223:      const nextId = sampleNext(lastLogits, temperature, topK, topP);
```

`classify()` (`web/model.js:183-196`) uses the **same session** and reads `results.last_hidden.data`, so classification costs one extra forward pass and no extra download.

The browser sampler implements temperature, top-k and top-p (chapter 10). `web/intent.js:37-85` runs the heads with temperature scaling, the exported priors and softmax. `p_yes` comes from `head_yes` when present (falling back to `head_bin`), and out-of-scope escalation uses `YES_THRESHOLD = 0.5`, matching `HERMIT_YES_THRESHOLD` in the API.

---

## Deploy workflow

`.github/workflows/deploy.yml` runs on every push to `main`:

```mermaid
flowchart LR
    A["export_onnx.py"] --> B["quantize_onnx.py"]
    B --> C["rm web/model.onnx"]
    C --> D["export_probe.py"]
    D --> E["fetch_vendor.py"]
    E --> F["write_asset_manifest.py"]
    F --> G["upload web/ to Pages"]
```

Dropping the fp32 model keeps the upload around 6 MB. The comment in the workflow says this avoids the action timeout. Local and self-hosted copies keep `model.onnx` and can use the fp32 fallback (`web/index.html:597-602`).

Vendored runtime: `web/vendor/` pins onnxruntime-web **1.19.2** with SHA-256 checks (`scripts/fetch_vendor.py:14-19`).

---

## Math and calculations

### Bytes per weight

$$ \Large \text{fp32 weight} = 4 \text{ bytes} $$

$$ \Large \text{uint8 weight} = 1 \text{ byte} $$

$$ \Large \text{naive saving} = \frac{4-1}{4} = 75\% $$

$$ \Large \text{observed saving} = 74.6\% $$

The 0.4 percentage-point gap is metadata and float32 parameters that were not quantized.

### Quantized tensor sizes

For a 3,766 × 320 token-embedding matrix:

$$ \Large \text{fp32 embedding} = 3{,}766 \times 320 \times 4 = 4{,}830{,}720 \text{ bytes} $$

$$ \Large \text{uint8 embedding} = 3{,}766 \times 320 \times 1 = 1{,}205{,}120 \text{ bytes} $$

$$ \Large \text{saved} = 4{,}830{,}720 - 1{,}205{,}120 = 3{,}623{,}040 \text{ bytes} $$

### Cache key

$$ \Large \text{manifest hash} = \text{SHA-256}(\text{model.quant.onnx}) $$

$$ \Large \text{cache name} = \text{hermit-assets-} + \text{hash} $$

Without the manifest, `DEFAULT_ASSET_VERSION = "v2"` is used and the cache name is `hermit-assets-v2` (`web/model.js:7`).

### Browser token work

$$ \Large \text{one decode step} = \text{one forward pass over } (\text{prompt length} + \text{generated so far}) \text{ tokens} $$

$$ \Large 80 \text{ generated tokens} = 80 \text{ forward passes} $$

$$ \Large \text{context length} = \min(\text{prompt length} + t, 512) $$

---

## What the browser cannot do

The browser does not train. It runs one forward pass per token and samples from the logits. The tokenizer file and probe JSON travel with the model.

There is no Python process and no server call for chat generation. Web search and Wolfram still depend on live services. The file `web/model.quant.onnx` is the whole language model.

## Code you should remember

| File and lines | What it does |
|---|---|
| `hermitlm/training/model.py:216-233` | ONNX wrapper with two outputs |
| `scripts/export_onnx.py:22-46` | Export with dynamic sequence axis |
| `scripts/quantize_onnx.py:6-15` | uint8 dynamic quantization |
| `scripts/export_probe.py:14-19` | Probe JSON export (includes priors) |
| `scripts/fit_probe_prior.py` | Label-free prior fitting into a probe artifact |
| `scripts/train_yes_score_heads.py` | Yes/no and score head fitting into the probe |
| `scripts/write_asset_manifest.py:21-33` | SHA-256 asset manifest |
| `web/model.js:9-18` | Version from manifest |
| `web/model.js:157-173` | onnxruntime-web session |
| `web/model.js:198-230` | Browser generation loop |
| `.github/workflows/deploy.yml:41-66` | Deployment pipeline |

---

**Next:** [Chapter 18 — Evaluation](18_evaluation.md)
