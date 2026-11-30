import math
import os

import pytest
import torch
import torch.nn.functional as F

from hermitlm.config import HermitConfig
from hermitlm.training.model import HermitLM

CHECKPOINT = "checkpoints/best_model.pt"
needs_checkpoint = pytest.mark.skipif(not os.path.exists(CHECKPOINT), reason="requires shipped checkpoint")


def _small_model() -> HermitLM:
    config = HermitConfig(d_model=16, n_layers=2, n_heads=4, ffn_hidden=32, vocab_size=64)
    return HermitLM(config).eval()


def test_beta_is_a_learnable_parameter_initialized_to_one():
    model = _small_model()
    betas = [block.ffn.beta for block in model.blocks]
    assert len(betas) == 2
    assert all(isinstance(beta, torch.nn.Parameter) for beta in betas)
    assert all(float(beta.detach()) == 1.0 for beta in betas)
    assert model.param_count() == sum(p.numel() for p in model.parameters())


def test_beta_one_matches_fixed_silu():
    model = _small_model()
    ffn = model.blocks[0].ffn
    x = torch.randn(3, 5, 16)
    with torch.no_grad():
        reference = ffn.w3(F.silu(ffn.w2(x)) * ffn.w1(x))
        assert torch.allclose(ffn(x), reference, atol=1e-6)


def test_gradient_flows_to_beta():
    model = _small_model()
    ffn = model.blocks[0].ffn
    ffn.beta.grad = None
    loss = ffn(torch.randn(2, 4, 16)).pow(2).mean()
    loss.backward()
    assert ffn.beta.grad is not None
    assert torch.isfinite(ffn.beta.grad).all()


@needs_checkpoint
def test_shipped_checkpoint_has_learned_beta_and_loads_strictly():
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    config = HermitConfig(**ckpt["config"])
    config.vocab_size = ckpt["model_state_dict"]["tok_emb.weight"].shape[0]
    model = HermitLM(config)
    model.load_state_dict(ckpt["model_state_dict"])  # strict by default
    values = []
    for layer in range(config.n_layers):
        key = f"blocks.{layer}.ffn.beta"
        assert key in ckpt["model_state_dict"]
        values.append(float(ckpt["model_state_dict"][key]))
    assert all(math.isfinite(value) for value in values)
    assert any(abs(value - 1.0) > 1e-4 for value in values)
    assert [float(block.ffn.beta.detach()) for block in model.blocks] == pytest.approx(values)
