import os

import pytest
import torch

from hermitlm.config import HermitConfig
from hermitlm.training.model import HermitLM, RotaryEmbedding, rotate_half


def test_rotate_half_swaps_and_negates_halves():
    x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
    assert rotate_half(x).tolist() == [[[[-3.0, -4.0, 1.0, 2.0]]]]


def test_rope_preserves_vector_length():
    rope = RotaryEmbedding(head_dim=8, max_seq_len=32)
    q = torch.randn(2, 3, 16, 8)
    k = torch.randn(2, 3, 16, 8)

    q_rot, k_rot = rope(q, k)

    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5)


def test_rope_score_depends_only_on_relative_distance():
    rope = RotaryEmbedding(head_dim=8, max_seq_len=64)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 1, 8)

    q_seq = q.expand(1, 1, 64, 8)
    k_seq = k.expand(1, 1, 64, 8)
    q_rot, k_rot = rope(q_seq, k_seq)

    def score(m, n):
        return (q_rot[:, :, m] * k_rot[:, :, n]).sum()

    baseline = score(0, 7)
    for m, n in [(3, 10), (20, 27), (50, 57)]:
        assert torch.allclose(score(m, n), baseline, atol=1e-5)


def test_rope_handles_multiple_sequence_lengths():
    rope = RotaryEmbedding(head_dim=40, max_seq_len=512)

    for seq_len in (1, 17, 512):
        q = torch.randn(1, 8, seq_len, 40)
        k = torch.randn(1, 8, seq_len, 40)
        q_rot, k_rot = rope(q, k)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape
        assert torch.isfinite(q_rot).all()
        assert torch.isfinite(k_rot).all()


def test_model_has_rope_and_no_absolute_position_table():
    config = HermitConfig(d_model=16, n_layers=2, n_heads=4, ffn_hidden=32, vocab_size=64)
    model = HermitLM(config)

    assert not hasattr(model, "pos_emb")
    assert all(block.attn.rotary.head_dim == 4 for block in model.blocks)


def test_legacy_mode_restores_learned_positions():
    config = HermitConfig(d_model=16, n_layers=2, n_heads=4, ffn_hidden=32, vocab_size=64, use_rope=False)
    model = HermitLM(config)

    assert model.pos_emb.weight.numel() == config.max_seq_len * config.d_model
    assert all(block.attn.rotary is None for block in model.blocks)
    logits, _ = model(torch.randint(0, config.vocab_size, (2, 8)))
    assert logits.shape == (2, 8, config.vocab_size)


def test_legacy_checkpoint_loads_without_rope():
    from hermitlm.training.model import load_model_from_checkpoint

    path = "checkpoints/legacy_absolute/best_model.pt"
    if not os.path.exists(path):
        pytest.skip("requires local legacy checkpoint")
    model, _ = load_model_from_checkpoint(path)
    assert model.config.use_rope is False
    assert hasattr(model, "pos_emb")
    assert model.param_count() == 8_450_566


def test_rope_gradients_reach_queries_and_keys():
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)
    q = torch.randn(1, 2, 16, 8, requires_grad=True)
    k = torch.randn(1, 2, 16, 8, requires_grad=True)

    q_rot, k_rot = rope(q, k)
    (q_rot.square().mean() + k_rot.square().mean()).backward()

    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()


CHECKPOINT = "checkpoints/best_model.pt"


@pytest.mark.skipif(not os.path.exists(CHECKPOINT), reason="requires shipped checkpoint")
def test_shipped_checkpoint_uses_rope():
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"]
    if "pos_emb.weight" in state:
        pytest.skip("checkpoint predates the RoPE retrain")

    assert not any("pos_emb" in key for key in state)

    config = HermitConfig(**ckpt["config"])
    config.vocab_size = state["tok_emb.weight"].shape[0]
    model = HermitLM(config)
    model.load_state_dict(state)

    assert any("rotary.cos_cached" in name for name, _ in model.named_buffers())
    assert model.param_count() == 8_286_726
