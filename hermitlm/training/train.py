import json
import math
import os
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from tokenizers import Tokenizer

from hermitlm.config import HermitConfig, TrainConfig
from hermitlm.training.dataset import get_dataloader
from hermitlm.training.model import HermitLM

STATUS_PATH = os.getenv("HERMIT_TRAIN_STATUS", os.path.join("eval_out", "train_status.json"))


def _iso_now():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def write_train_status(**fields):
    """Atomically write a machine-readable progress snapshot for monitors."""
    parent = os.path.dirname(STATUS_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)

    payload = {"updated_at": time.time(), "updated_iso": _iso_now()}
    payload.update(fields)

    tmp_path = STATUS_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp_path, STATUS_PATH)


def accelerator_available(kind):
    """Return True if the requested accelerator backend is usable."""
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    if kind == "mps":
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    return False


def get_device(config):
    if config.device == "auto":
        for kind in ("cuda", "xpu", "mps"):
            if accelerator_available(kind):
                return torch.device(kind)
        return torch.device("cpu")
    device = torch.device(config.device)
    if device.type in ("cuda", "xpu") and not accelerator_available(device.type):
        raise RuntimeError(
            f"Training was requested on {device.type} but that backend is not "
            "available. Install the matching PyTorch build and driver, or set "
            "HERMIT_TRAIN_DEVICE=cpu for a CPU-only debug run."
        )
    return device

def get_lr(step, config):
    if step < config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps

    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * progress))

    return config.min_lr + (config.learning_rate - config.min_lr) * coeff

def compute_loss(logits, targets, mask, label_smoothing=0.0):
    vocab_size = logits.size(-1)

    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, vocab_size),
        targets.view(-1),
        reduction="none",
        label_smoothing=label_smoothing,
    )

    loss = (loss * mask.view(-1)).sum() / mask.sum()
    return loss

def sync_config_with_tokenizer(config, tokenizer_path):
    tokenizer = Tokenizer.from_file(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()

    if config.vocab_size != vocab_size:
        print(
            f"Tokenizer vocab size is {vocab_size}; "
            f"overriding config vocab_size={config.vocab_size}"
        )
        config.vocab_size = vocab_size

    for attr, token in [
        ("pad_id", "<pad>"),
        ("bos_id", "<|im_start|>"),
        ("eos_id", "<|im_end|>"),
    ]:
        token_id = tokenizer.token_to_id(token)
        if token_id is not None:
            setattr(config, attr, token_id)

def check_token_ids(x, vocab_size, split):
    max_id = int(x.max().item())
    if max_id >= vocab_size:
        raise ValueError(
            f"{split} batch contains token id {max_id}, "
            f"but model vocab_size is {vocab_size}. "
            "Regenerate the tokenizer or let train.py sync from tokenizer.json."
        )

@torch.no_grad()
def evaluate(model, loader, device, max_batches=50, label_smoothing=0.0):
    model.eval()
    total_loss, n = 0, 0

    for x, y, mask in loader:
        if n >= max_batches:
            break

        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        check_token_ids(x, model.config.vocab_size, "eval")
        logits, _ = model(x)
        loss = compute_loss(logits, y, mask, label_smoothing)

        total_loss += loss.item()
        n += 1

    model.train()
    return total_loss / max(1, n)

def train():
    from hermitlm.settings import TRAIN_DEVICE

    mc = HermitConfig()
    tc = TrainConfig()
    tc.device = TRAIN_DEVICE
    tc.output_dir = os.getenv("HERMIT_OUTPUT_DIR", tc.output_dir)
    tc.max_steps = int(os.getenv("HERMIT_MAX_STEPS", tc.max_steps))
    tc.batch_size = int(os.getenv("HERMIT_BATCH_SIZE", tc.batch_size))
    tc.label_smoothing = float(os.getenv("HERMIT_LABEL_SMOOTHING", tc.label_smoothing))
    tc.grad_accum = int(os.getenv("HERMIT_GRAD_ACCUM", tc.grad_accum))

    device = get_device(tc)
    torch.manual_seed(tc.seed)

    print(f"Device: {device}")

    tokenizer_path = os.path.join(tc.data_dir, "tokenizer.json")
    sync_config_with_tokenizer(mc, tokenizer_path)

    model = HermitLM(mc).to(device)
    print(model.param_summary())

    started_at = time.time()
    write_train_status(
        stage="sft",
        status="running",
        step=0,
        max_steps=tc.max_steps,
        progress=0.0,
        device=str(device),
        params=model.param_count(),
        started_at=started_at,
        started_iso=_iso_now(),
    )

    train_loader, train_dataset = get_dataloader(
        os.path.join(tc.data_dir, "train.jsonl"),
        tokenizer_path,
        mc.max_seq_len,
        tc.batch_size,
        shuffle=True,
    )

    eval_loader, eval_dataset = get_dataloader(
        os.path.join(tc.data_dir, "eval.jsonl"),
        tokenizer_path,
        mc.max_seq_len,
        tc.batch_size,
        shuffle=False,
    )

    print(f"Train: {len(train_dataset):,}, Eval: {len(eval_dataset):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tc.learning_rate,
        weight_decay=tc.weight_decay,
        betas=(0.9, 0.95),
    )

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    os.makedirs(tc.output_dir, exist_ok=True)

    with open(os.path.join(tc.output_dir, "config.json"), "w") as f:
        json.dump({"model": vars(mc), "train": vars(tc)}, f, indent=2)

    model.train()
    step, best_eval = 0, float("inf")
    losses = []
    t0 = time.time()
    last_eval = None

    def beta_range() -> str:
        values = [float(block.ffn.beta.detach().to("cpu")) for block in model.blocks]
        return f"{min(values):.4f}/{max(values):.4f}"

    print(f"\nTraining for {tc.max_steps} steps...")
    print(f"{'Step':>6} | {'LR':>10} | {'Train':>10} | {'Eval':>10} | {'Beta':>13} | {'Time':>8}")
    print("-" * 70)

    micro = 0
    accumulated = 0.0
    while step < tc.max_steps:
        for x, y, mask in train_loader:
            if step >= tc.max_steps:
                break

            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)

            check_token_ids(x, model.config.vocab_size, "train")

            lr = get_lr(step, tc)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # ── Forward / backward (one microbatch) ──
            if use_amp:
                assert scaler is not None
                with torch.cuda.amp.autocast():
                    logits, _ = model(x)
                    raw_loss = compute_loss(logits, y, mask, tc.label_smoothing)
                scaler.scale(raw_loss / tc.grad_accum).backward()
            else:
                logits, _ = model(x)
                raw_loss = compute_loss(logits, y, mask, tc.label_smoothing)
                (raw_loss / tc.grad_accum).backward()

            accumulated += float(raw_loss.item())
            micro += 1
            if micro < tc.grad_accum:
                continue

            # ── Optimizer step after grad_accum microbatches ──
            if use_amp:
                assert scaler is not None
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            losses.append(accumulated / micro)
            accumulated = 0.0
            micro = 0

            # ── Logging ──
            if step % 100 == 0:
                avg = sum(losses[-100:]) / len(losses[-100:])
                elapsed = time.time() - t0
                print(f"{step:6d} | {lr:10.6f} | {avg:10.4f} | {'--':>10} | {beta_range():>13} | {elapsed:7.1f}s")
                eta = (elapsed / max(1, step)) * (tc.max_steps - step)
                write_train_status(
                    stage="sft",
                    status="running",
                    step=step,
                    max_steps=tc.max_steps,
                    progress=step / tc.max_steps,
                    lr=lr,
                    train_loss=avg,
                    eval_loss=last_eval,
                    best_eval=best_eval if math.isfinite(best_eval) else None,
                    beta_range=beta_range(),
                    grad_accum=tc.grad_accum,
                    elapsed_sec=elapsed,
                    eta_sec=eta,
                    device=str(device),
                    params=model.param_count(),
                    started_at=started_at,
                    started_iso=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started_at)),
                )

            # ── Eval ──
            if step > 0 and step % tc.eval_interval == 0:
                el = evaluate(model, eval_loader, device, label_smoothing=tc.label_smoothing)
                last_eval = el
                avg_train = sum(losses[-tc.eval_interval:]) / min(len(losses), tc.eval_interval)
                elapsed = time.time() - t0

                print(f"{step:6d} | {lr:10.6f} | {avg_train:10.4f} | {el:10.4f} | {beta_range():>13} | {elapsed:7.1f}s")

                if el < best_eval:
                    best_eval = el
                    torch.save({
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "config": vars(mc),
                        "eval_loss": el,
                    }, os.path.join(tc.output_dir, "best_model.pt"))
                    print(f"  -> Best model (eval={el:.4f})")

                write_train_status(
                    stage="sft",
                    status="running",
                    step=step,
                    max_steps=tc.max_steps,
                    progress=step / tc.max_steps,
                    lr=lr,
                    train_loss=avg_train,
                    eval_loss=el,
                    best_eval=best_eval if math.isfinite(best_eval) else None,
                    last_eval_step=step,
                    beta_range=beta_range(),
                    grad_accum=tc.grad_accum,
                    elapsed_sec=elapsed,
                    eta_sec=(elapsed / max(1, step)) * (tc.max_steps - step),
                    device=str(device),
                    params=model.param_count(),
                    started_at=started_at,
                    started_iso=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started_at)),
                )

            # ── Save ──
            if step > 0 and step % tc.save_interval == 0:
                torch.save({
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "config": vars(mc),
                }, os.path.join(tc.output_dir, f"step_{step}.pt"))

            step += 1

    # Final save
    torch.save({
        "step": step,
        "model_state_dict": model.state_dict(),
        "config": vars(mc),
        "train_losses": losses,
    }, os.path.join(tc.output_dir, "final_model.pt"))

    elapsed = time.time() - t0
    final_betas = [float(b.detach().to("cpu")) for b in (blk.ffn.beta for blk in model.blocks)]
    print(f"\nDone! {elapsed:.0f}s, best eval: {best_eval:.4f}")
    print(f"Swish beta per block: {final_betas}")

    write_train_status(
        stage="sft",
        status="complete",
        step=step,
        max_steps=tc.max_steps,
        progress=1.0,
        eval_loss=last_eval,
        best_eval=best_eval if math.isfinite(best_eval) else None,
        beta_range=beta_range(),
        final_betas=final_betas,
        elapsed_sec=elapsed,
        eta_sec=0.0,
        device=str(device),
        params=model.param_count(),
        started_at=started_at,
        started_iso=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started_at)),
    )


if __name__ == "__main__":
    try:
        train()
    except Exception as exc:
        write_train_status(stage="sft", status="failed", error=repr(exc))
        raise
