"""Benchmark HermitLM variants with lm-evaluation-harness.

Run with: python scripts/bench_lm_eval.py --limit 200
Quality results land in eval_out/lm_eval_benchmarks.json.
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from lm_eval import simple_evaluate
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tokenizers import Tokenizer

from hermitlm.training.encoder_decoder import load_encoder_decoder_checkpoint
from hermitlm.training.lora import load_adapter
from hermitlm.training.model import load_model_from_checkpoint

VARIANTS = {
    "legacy": "checkpoints/legacy_absolute/best_model.pt",
    "rope": "checkpoints/best_model.pt",
    "lora": "checkpoints/best_model.pt",
    "qlora": "checkpoints/best_model.pt",
    "ppo": "checkpoints/ppo_final.pt",
    "dpo": "checkpoints/dpo_final.pt",
    "lora_ppo": "checkpoints/lora_ppo_final.pt",
    "lora_dpo": "checkpoints/lora_dpo_final.pt",
    "qlora_ppo": "checkpoints/qlora_ppo_final.pt",
    "qlora_dpo": "checkpoints/qlora_dpo_final.pt",
    "encoder_decoder": "checkpoints/encoder_decoder.pt",
    "exp_baseline": "checkpoints/experiments/baseline/best_model.pt",
    "exp_ls01": "checkpoints/experiments/ls01/best_model.pt",
    "exp_acc4": "checkpoints/experiments/acc4/best_model.pt",
    "exp_ls01_acc4": "checkpoints/experiments/ls01_acc4/best_model.pt",
}
ADAPTERS = {
    "lora": "checkpoints/lora_adapter.pt",
    "qlora": "checkpoints/qlora_adapter.pt",
}
DEFAULT_TASKS = ["arc_easy", "hellaswag", "piqa", "winogrande"]


@register_model("hermitlm")
class HermitLMEval(LM):
    """Minimal LM interface for the standard lm-eval loglikelihood tasks."""

    def __init__(self, variant: str = "rope", tokenizer_path: str = "data/tokenizer.json", max_length: int = 512):
        super().__init__()
        self.variant = variant
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.bos_id = self.tokenizer.token_to_id("<|im_start|>")
        self.eos_id = self.tokenizer.token_to_id("<|im_end|>")
        self.pad_id = self.tokenizer.token_to_id("<pad>") or 0
        self.max_length = max_length

        model, _ = load_model_from_checkpoint(VARIANTS[variant])
        if variant in ADAPTERS:
            load_adapter(model, ADAPTERS[variant])
        self.model = model.eval().to("cpu")

    @property
    def eot_token_id(self):
        return self.eos_id

    @property
    def tokenizer_name(self):
        return "hermitlm-byte-bpe"

    def tok_encode(self, string: str) -> list[int]:
        return self.tokenizer.encode(string).ids

    def tok_decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens)

    def _logits(self, ids: list[int]):
        context = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            logits, _ = self.model(context)
        return F.log_softmax(logits[0].float(), dim=-1)

    def loglikelihood(self, requests):
        results = []
        for request in requests:
            context, continuation = request.args
            prefix = [self.bos_id] + self.tok_encode(context)
            cont_ids = self.tok_encode(continuation)
            if not cont_ids:
                results.append((0.0, True))
                continue

            ids = (prefix + cont_ids + [self.eos_id])[: self.max_length]
            usable = min(len(cont_ids), len(ids) - len(prefix))
            if usable <= 0:
                results.append((0.0, False))
                continue

            logprobs = self._logits(ids)
            total = 0.0
            for offset in range(usable):
                position = len(prefix) - 1 + offset
                if position < len(ids) - 1:
                    total += float(logprobs[position, cont_ids[offset]])
            results.append((total, usable == len(cont_ids)))
        return results

    def loglikelihood_rolling(self, requests):
        results = []
        for request in requests:
            ids = ([self.bos_id] + self.tok_encode(request.args[0]) + [self.eos_id])[: self.max_length]
            if len(ids) < 2:
                results.append(0.0)
                continue
            logprobs = self._logits(ids)
            total = sum(float(logprobs[i, ids[i + 1]]) for i in range(len(ids) - 1))
            results.append(total)
        return results

    def generate_until(self, requests):
        outputs = []
        for request in requests:
            context, until = request.args
            ids = [self.bos_id] + self.tok_encode(context)
            generated = self.model.generate(
                torch.tensor([ids], dtype=torch.long),
                max_new_tokens=32,
                temperature=0.8,
                top_k=20,
            )[0].tolist()
            text = self.tok_decode(generated[len(ids) :])
            for stop in until or []:
                if stop and stop in text:
                    text = text.split(stop, 1)[0]
                    break
            outputs.append(text.strip())
        return outputs


@register_model("hermitlm-encoder-decoder")
class EncoderDecoderEval(LM):
    """lm-eval adapter that treats context as source and continuation as target."""

    def __init__(self, checkpoint_path: str = "checkpoints/encoder_decoder.pt", tokenizer_path: str = "data/tokenizer.json"):
        super().__init__()
        self.model, _ = load_encoder_decoder_checkpoint(checkpoint_path)
        self.model = self.model.eval().to("cpu")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.bos_id = self.tokenizer.token_to_id("<|im_start|>")
        self.eos_id = self.tokenizer.token_to_id("<|im_end|>")
        self.pad_id = self.tokenizer.token_to_id("<pad>") or 0
        self.max_src_len = self.model.config.max_seq_len
        self.max_tgt_len = 128

    @property
    def eot_token_id(self):
        return self.eos_id

    @property
    def tokenizer_name(self):
        return "hermitlm-byte-bpe"

    def tok_encode(self, string: str) -> list[int]:
        return self.tokenizer.encode(string).ids

    def tok_decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens)

    def _source(self, text: str) -> torch.Tensor:
        ids = ([self.bos_id] + self.tok_encode(text) + [self.eos_id])[: self.max_src_len]
        return torch.tensor([ids], dtype=torch.long)

    def _score(self, source: str, target_ids: list[int]) -> float:
        src = self._source(source)
        tgt_ids = [self.bos_id] + target_ids
        labels = target_ids + [self.eos_id]
        labels_tensor = torch.tensor([labels], dtype=torch.long)
        with torch.no_grad():
            logits, _ = self.model(src, torch.tensor([tgt_ids], dtype=torch.long), targets=labels_tensor)
        logprobs = F.log_softmax(logits[0].float(), dim=-1)
        return float(sum(logprobs[i, labels[i]] for i in range(len(labels))))

    def loglikelihood(self, requests):
        results = []
        for request in requests:
            context, continuation = request.args
            target_ids = self.tok_encode(continuation)[: self.max_tgt_len - 2]
            results.append((self._score(context, target_ids), True))
        return results

    def loglikelihood_rolling(self, requests):
        results = []
        for request in requests:
            text = request.args[0]
            target_ids = self.tok_encode(text)[: self.max_tgt_len - 2]
            results.append(self._score(text, target_ids))
        return results

    def generate_until(self, requests):
        outputs = []
        for request in requests:
            context, until = request.args
            src = self._source(context)
            with torch.no_grad():
                ids = self.model.generate(src, max_new_tokens=32, temperature=0.8, top_k=20)[0].tolist()
            text = self.tok_decode(ids[1:])
            for stop in until or []:
                if stop and stop in text:
                    text = text.split(stop, 1)[0]
                    break
            outputs.append(text.strip())
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default="legacy,rope,lora,qlora")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--output", default="eval_out/lm_eval_benchmarks.json")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    report = {}

    for variant in variants:
        started = time.time()
        print(f"\n== {variant} ==", flush=True)
        if variant == "encoder_decoder":
            model = EncoderDecoderEval(checkpoint_path=VARIANTS[variant], tokenizer_path=args.tokenizer)
        else:
            model = HermitLMEval(variant=variant, tokenizer_path=args.tokenizer)
        results = simple_evaluate(
            model=model,
            tasks=tasks,
            limit=args.limit,
            batch_size=1,
            log_samples=False,
            bootstrap_iters=1000,
        )
        scores = {}
        for name, group in (results.get("results") or {}).items():
            for metric, value in group.items():
                if metric.endswith(",none"):
                    scores[f"{name}:{metric}"] = round(float(value), 5)
        report[variant] = {
            "scores": scores,
            "seconds": round(time.time() - started, 1),
            "limit": args.limit,
            "tasks": tasks,
        }
        print(json.dumps(report[variant], indent=2), flush=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
