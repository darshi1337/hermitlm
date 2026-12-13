import torch
from torch import nn
from torch.nn import functional as F

from hermitlm.config import TrainConfig


def test_default_accumulation_is_one():
    assert TrainConfig().grad_accum == 1


def test_accumulated_gradients_match_full_batch():
    torch.manual_seed(3)
    x = torch.randn(8, 4)
    y = torch.randn(8, 1)

    def grads(micro: int):
        torch.manual_seed(9)
        layer = nn.Linear(4, 1)
        layer.zero_grad(set_to_none=True)
        if micro == 1:
            F.mse_loss(layer(x), y).backward()
        else:
            chunks = list(x.chunk(micro))
            targets = list(y.chunk(micro))
            for part, target in zip(chunks, targets):
                (F.mse_loss(layer(part), target) / micro).backward()
        return layer.weight.grad.clone(), layer.bias.grad.clone()

    full_w, full_b = grads(1)
    accum_w, accum_b = grads(4)
    assert torch.allclose(full_w, accum_w, atol=1e-6)
    assert torch.allclose(full_b, accum_b, atol=1e-6)
