"""Measure load time, prefill latency and decode throughput for site variants."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

from hermitlm.training.encoder_decoder import (
    causal_mask,
    load_encoder_decoder_checkpoint,
    pad_mask,
)

VARIANTS = (
    "legacy", "rope", "lora", "qlora",
    "ppo", "dpo", "lora_ppo", "lora_dpo", "qlora_ppo", "qlora_dpo", "encoder_decoder",
)
PROMPT = "<|im_start|>user\nhello crab<|im_end|>\n<|im_start|>assistant\n"


def bench_variant(variant: str, tokenizer_path: str, new_tokens: int) -> dict:
    path = Path("web") / f"model-{variant}.quant.onnx"
    started = time.perf_counter()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    load_seconds = time.perf_counter() - started

    tokenizer = Tokenizer.from_file(tokenizer_path)
    ids = [tokenizer.token_to_id("<|im_start|>")] + tokenizer.encode(PROMPT).ids
    feed = np.array([ids], dtype=np.int64)

    started = time.perf_counter()
    logits = session.run(None, {"input_ids": feed})[0]
    prefill_seconds = time.perf_counter() - started

    next_id = int(np.argmax(logits[0, -1]))
    started = time.perf_counter()
    for _ in range(new_tokens):
        feed = np.concatenate([feed, [[next_id]]], axis=1)
        logits = session.run(None, {"input_ids": feed})[0]
        next_id = int(np.argmax(logits[0, -1]))
    decode_seconds = time.perf_counter() - started

    return {
        "bytes": path.stat().st_size,
        "load_seconds": round(load_seconds, 3),
        "prompt_tokens": len(ids),
        "prefill_seconds": round(prefill_seconds, 3),
        "decode_tokens": new_tokens,
        "decode_seconds": round(decode_seconds, 3),
        "tokens_per_second": round(new_tokens / max(decode_seconds, 1e-6), 1),
    }


def bench_encoder_decoder(tokenizer_path: str, new_tokens: int) -> dict:
    path = Path("checkpoints/encoder_decoder.pt")
    started = time.perf_counter()
    model, _ = load_encoder_decoder_checkpoint(str(path))
    model = model.eval().to("cpu")
    load_seconds = time.perf_counter() - started

    tokenizer = Tokenizer.from_file(tokenizer_path)
    bos = tokenizer.token_to_id("<|im_start|>")
    eos = tokenizer.token_to_id("<|im_end|>")
    pad = tokenizer.token_to_id("<pad>")
    src_ids = [bos] + tokenizer.encode(PROMPT).ids + [eos]
    src = torch.tensor([src_ids], dtype=torch.long)

    started = time.perf_counter()
    memory, src_mask = model.encode(src)
    tgt = torch.tensor([[bos]], dtype=torch.long)
    prefill_seconds = time.perf_counter() - started

    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(new_tokens):
            tgt_mask = causal_mask(tgt.size(1), tgt.device) & pad_mask(tgt, pad)
            hidden = model._decode(tgt, memory, tgt_mask, src_mask)
            next_id = int(model.lm_head(hidden[:, -1, :]).argmax(dim=-1).item())
            tgt = torch.cat([tgt, torch.tensor([[next_id]])], dim=1)
            if next_id == eos:
                break
    decode_seconds = time.perf_counter() - started
    generated = tgt.size(1) - 1

    return {
        "bytes": path.stat().st_size,
        "load_seconds": round(load_seconds, 3),
        "prompt_tokens": len(src_ids),
        "prefill_seconds": round(prefill_seconds, 3),
        "decode_tokens": generated,
        "decode_seconds": round(decode_seconds, 3),
        "tokens_per_second": round(generated / max(decode_seconds, 1e-6), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--output", default="eval_out/speed_benchmarks.json")
    args = parser.parse_args()

    report = {}
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        report[variant] = (
            bench_encoder_decoder(args.tokenizer, args.new_tokens)
            if variant == "encoder_decoder"
            else bench_variant(variant, args.tokenizer, args.new_tokens)
        )
        print(variant, json.dumps(report[variant]))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
