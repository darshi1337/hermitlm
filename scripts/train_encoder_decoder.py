"""Train the optional encoder-decoder model on paired source/target JSONL.

Example:
    python scripts/train_encoder_decoder.py \
        --train data/seq2seq_train.jsonl \
        --eval data/seq2seq_eval.jsonl \
        --out checkpoints/encoder_decoder.pt
"""

import argparse
import json
import math
import os
import random
import time

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from hermitlm.config import EncoderDecoderConfig
from hermitlm.training.encoder_decoder import EncoderDecoderLM, save_encoder_decoder
from hermitlm.training.seq2seq_dataset import Seq2SeqDataset, collate_seq2seq

STATUS_PATH = os.getenv("HERMIT_ENCODER_STATUS", os.path.join("eval_out", "encoder_decoder_status.json"))


def write_status(**fields) -> None:
    """Atomically write progress for the minute-by-minute monitor."""
    parent = os.path.dirname(STATUS_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {"updated_at": time.time(), "updated_iso": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
    tmp = STATUS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(tmp, STATUS_PATH)


def get_lr(step: int, args) -> float:
    if step < args.warmup_steps:
        return args.lr * step / max(1, args.warmup_steps)
    progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * progress))
    return args.min_lr + (args.lr - args.min_lr) * coeff


def pick_device(name: str) -> torch.device:
    if name == "auto":
        for kind in ("cuda", "xpu", "mps"):
            if kind == "cuda" and torch.cuda.is_available():
                return torch.device(kind)
            if kind == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
                return torch.device(kind)
            if kind == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device(kind)
        return torch.device("cpu")
    return torch.device(name)


def batches(loader, steps: int):
    iterator = iter(loader)
    for _ in range(steps):
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(loader)
            yield next(iterator)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an encoder-decoder HermitLM")
    parser.add_argument("--train", default="data/seq2seq_train.jsonl")
    parser.add_argument("--eval", default=None)
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--out", default="checkpoints/encoder_decoder.pt")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-src-len", type=int, default=256)
    parser.add_argument("--max-tgt-len", type=int, default=128)
    parser.add_argument("--n-encoder-layers", type=int, default=4)
    parser.add_argument("--n-decoder-layers", type=int, default=4)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    config = EncoderDecoderConfig(
        vocab_size=tokenizer.get_vocab_size(),
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
    )

    train_set = Seq2SeqDataset(
        args.train, args.tokenizer, args.max_src_len, args.max_tgt_len
    )
    if len(train_set) == 0:
        raise SystemExit(f"no paired rows found in {args.train}")
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_seq2seq
    )

    model = EncoderDecoderLM(config).to(device)
    print(model.param_summary(), flush=True)
    started = time.time()
    write_status(
        stage="encoder_decoder", status="running", step=0, max_steps=args.max_steps,
        progress=0.0, device=str(device), params=model.param_count(),
        train_rows=len(train_set), started_at=started,
    )

    eval_loader = None
    if args.eval:
        eval_set = Seq2SeqDataset(
            args.eval, args.tokenizer, args.max_src_len, args.max_tgt_len
        )
        if len(eval_set):
            eval_loader = DataLoader(
                eval_set, batch_size=args.batch_size, shuffle=False,
                collate_fn=collate_seq2seq,
            )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.train()
    for step, (src, tgt_in, labels) in enumerate(batches(train_loader, args.max_steps)):
        src = src.to(device)
        tgt_in = tgt_in.to(device)
        labels = labels.to(device)

        lr = get_lr(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        _logits, loss = model(src, tgt_in, targets=labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % 50 == 0 or step == args.max_steps - 1:
            message = f"step {step}/{args.max_steps} loss={loss.item():.4f} lr={lr:.2e}"
            eval_loss = None
            if eval_loader is not None:
                model.eval()
                total, count = 0.0, 0
                with torch.no_grad():
                    for e_src, e_in, e_labels in eval_loader:
                        _, e_loss = model(
                            e_src.to(device), e_in.to(device), targets=e_labels.to(device)
                        )
                        total += float(e_loss) * e_src.size(0)
                        count += e_src.size(0)
                model.train()
                eval_loss = total / max(1, count)
                message += f" eval_loss={eval_loss:.4f}"
            print(message, flush=True)

            elapsed = time.time() - started
            write_status(
                stage="encoder_decoder", status="running", step=step,
                max_steps=args.max_steps, progress=step / args.max_steps,
                lr=lr, train_loss=float(loss.item()), eval_loss=eval_loss,
                device=str(device), params=model.param_count(),
                train_rows=len(train_set), elapsed_sec=elapsed,
                eta_sec=(elapsed / max(1, step)) * (args.max_steps - step),
                started_at=started,
            )

        if (step + 1) % args.save_interval == 0 and (step + 1) < args.max_steps:
            partial = args.out.replace(".pt", f"_step{step + 1}.pt")
            save_encoder_decoder(model, partial)

    save_encoder_decoder(model, args.out)
    print(f"saved {args.out}", flush=True)
    write_status(
        stage="encoder_decoder", status="complete", step=args.max_steps,
        max_steps=args.max_steps, progress=1.0, device=str(device),
        params=model.param_count(), train_rows=len(train_set),
        elapsed_sec=time.time() - started, eta_sec=0.0, started_at=started,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write_status(stage="encoder_decoder", status="failed", error=repr(exc))
        raise
