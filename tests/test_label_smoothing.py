import torch

from hermitlm.config import TrainConfig
from hermitlm.training.train import compute_loss


def test_default_label_smoothing_is_zero():
    assert TrainConfig().label_smoothing == 0.0


def test_label_smoothing_raises_loss_for_confident_correct_tokens():
    vocab = 32
    logits = torch.zeros(2, 4, vocab)
    logits[..., 3] = 10.0
    targets = torch.full((2, 4), 3, dtype=torch.long)
    mask = torch.ones(2, 4)

    plain = compute_loss(logits, targets, mask, 0.0)
    smoothed = compute_loss(logits, targets, mask, 0.1)

    assert torch.isfinite(plain) and torch.isfinite(smoothed)
    assert smoothed.item() > plain.item()
    assert plain.item() < 1e-2
