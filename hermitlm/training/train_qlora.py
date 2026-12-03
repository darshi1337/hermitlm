"""Short QLoRA fine-tune of the shipped RoPE checkpoint.

Base weights, probes and ONNX artifacts are never overwritten; only a small
adapter artifact is written. Progress is written atomically to
``eval_out/train_qlora_status.json`` (override with ``HERMIT_QLORA_STATUS``).
"""

import argparse
import json
import math
import os
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch

from hermitlm.config import HermitConfig
from hermitlm.settings import TRAIN_DEVICE
from hermitlm.training.dataset import get_dataloader
from hermitlm.training.lora import lora_parameter_count, lora_parameters, save_adapter
from hermitlm.training.model import HermitLM
from hermitlm.training.qlora import QLoRAConfig, apply_qlora, quantized_bytes
from hermitlm.training.train import (
    accelerator_available,
    check_token_ids,
    compute_loss,
    evaluate,
    sync_config_with_tokenizer,
)

STATUS_PATH = os.getenv("HERMIT_QLORA_STATUS", os.path.join("eval_out", "train_qlora_status.json"))


def write_status(**fields):
    parent = os.path.dirname(STATUS_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {"updated_at": time.time(), "updated_iso": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
    tmp = STATUS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(tmp, STATUS_PATH)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--eval", default="data/eval.jsonl")
    parser.add_argument("--out", default="checkpoints/qlora_adapter.pt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=TRAIN_DEVICE)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type in ("cuda", "xpu") and not accelerator_available(device.type):
        raise RuntimeError(f"Requested {device.type} but it is unavailable; use --device cpu for debugging")

    torch.manual_seed(args.seed)
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mc = HermitConfig(**ckpt["config"])
    sync_config_with_tokenizer(mc, args.tokenizer)

    model = HermitLM(mc)
    model.load_state_dict(ckpt["model_state_dict"])

    config = QLoRAConfig(r=args.rank, alpha=args.alpha, dropout=args.dropout, block_size=args.block_size)
    base_params = model.param_count()
    apply_qlora(model, config)
    model.to(device)

    n_lora = lora_parameter_count(model)
    print(f"Base params: {base_params:,} | QLoRA params: {n_lora:,} | quantized bytes: {quantized_bytes(model):,}")

    train_loader, train_dataset = get_dataloader(args.train, args.tokenizer, mc.max_seq_len, args.batch_size, shuffle=True)
    eval_loader, eval_dataset = get_dataloader(args.eval, args.tokenizer, mc.max_seq_len, args.batch_size, shuffle=False)
    print(f"Train: {len(train_dataset):,}, Eval: {len(eval_dataset):,}")

    baseline = evaluate(model, eval_loader, device)
    print(f"Baseline eval loss: {baseline:.4f}")

    optimizer = torch.optim.AdamW(
        [p for p in lora_parameters(model) if p.requires_grad],
        lr=args.lr,
        weight_decay=0.0,
        betas=(0.9, 0.95),
    )

    started = time.time()
    write_status(
        stage="qlora", status="running", step=0, max_steps=args.steps, progress=0.0,
        device=str(device), base_eval=baseline, eval_loss=baseline, best_eval=baseline,
        lora_params=n_lora, qbytes=quantized_bytes(model), base_checkpoint=args.checkpoint,
        started_at=started,
    )

    best_eval = baseline
    step = 0
    losses = []

    def lr_at(current):
        coeff = 0.5 * (1 + math.cos(math.pi * current / max(1, args.steps)))
        return args.lr * coeff

    print(f"\nTraining QLoRA for {args.steps} steps...")
    print(f"{'Step':>6} | {'LR':>10} | {'Train':>10} | {'Eval':>10} | {'Time':>8}")

    while step < args.steps:
        for x, y, mask in train_loader:
            if step >= args.steps:
                break

            x, y, mask = x.to(device), y.to(device), mask.to(device)
            check_token_ids(x, model.config.vocab_size, "train")

            lr = lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            logits, _ = model(x)
            loss = compute_loss(logits, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(lora_parameters(model)), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            losses.append(loss.item())
            elapsed = time.time() - started

            if step % args.log_interval == 0:
                avg = sum(losses[-args.log_interval:]) / len(losses[-args.log_interval:])
                print(f"{step:6d} | {lr:10.6f} | {avg:10.4f} | {'--':>10} | {elapsed:7.1f}s")
                write_status(
                    stage="qlora", status="running", step=step, max_steps=args.steps,
                    progress=step / args.steps, lr=lr, train_loss=avg, eval_loss=None,
                    best_eval=best_eval, lora_params=n_lora, qbytes=quantized_bytes(model), device=str(device),
                    base_eval=baseline, base_checkpoint=args.checkpoint,
                    elapsed_sec=elapsed,
                    eta_sec=(elapsed / max(1, step)) * (args.steps - step),
                    started_at=started,
                )

            if step > 0 and step % args.eval_interval == 0:
                el = evaluate(model, eval_loader, device)
                avg = sum(losses[-args.eval_interval:]) / min(len(losses), args.eval_interval)
                print(f"{step:6d} | {lr:10.6f} | {avg:10.4f} | {el:10.4f} | {elapsed:7.1f}s")
                if el < best_eval:
                    best_eval = el
                    save_adapter(
                        model, args.out, step=step, eval_loss=el, base_eval=baseline,
                        base_checkpoint=args.checkpoint, base_config=vars(mc),
                        qbytes=quantized_bytes(model),
                    )
                    print(f"  -> Best adapter (eval={el:.4f})")
                write_status(
                    stage="qlora", status="running", step=step, max_steps=args.steps,
                    progress=step / args.steps, lr=lr, train_loss=avg, eval_loss=el,
                    best_eval=best_eval, lora_params=n_lora, qbytes=quantized_bytes(model), device=str(device),
                    base_eval=baseline, base_checkpoint=args.checkpoint,
                    elapsed_sec=elapsed,
                    eta_sec=(elapsed / max(1, step)) * (args.steps - step),
                    started_at=started,
                )

            step += 1

    if best_eval == baseline:
        save_adapter(
            model, args.out, step=step, eval_loss=baseline, base_eval=baseline,
            base_checkpoint=args.checkpoint, base_config=vars(mc),
            qbytes=quantized_bytes(model),
        )

    elapsed = time.time() - started
    print(f"\nDone! {elapsed:.0f}s, best eval: {best_eval:.4f} (base {baseline:.4f})")
    write_status(
        stage="qlora", status="complete", step=step, max_steps=args.steps, progress=1.0,
        eval_loss=best_eval, best_eval=best_eval, base_eval=baseline,
        lora_params=n_lora, qbytes=quantized_bytes(model), device=str(device), base_checkpoint=args.checkpoint,
        adapter_path=args.out, elapsed_sec=elapsed, eta_sec=0.0, started_at=started,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write_status(stage="qlora", status="failed", error=repr(exc))
        raise
