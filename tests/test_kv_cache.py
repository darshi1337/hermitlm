import torch

from hermitlm.config import HermitConfig
from hermitlm.training.model import HermitLM


def _model(record_attention: bool = False):
    config = HermitConfig(
        vocab_size=64,
        max_seq_len=32,
        d_model=16,
        n_layers=2,
        n_heads=2,
        ffn_hidden=32,
        dropout=0.0,
        record_attention=record_attention,
    )
    return HermitLM(config).eval()


def test_cached_logits_match_full_forward():
    model = _model()
    tokens = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        expected, _ = model(tokens)

        past = None
        for position in range(tokens.size(1)):
            logits, past = model.forward_step(tokens[:, position : position + 1], past)

    assert torch.allclose(logits[0, -1], expected[0, -1], atol=1e-5)
    assert past[0][0].size(2) == 8
    assert past[0][1].size(2) == 8


def test_cache_generation_matches_full_generation():
    prompt = torch.randint(0, 64, (1, 4))

    torch.manual_seed(7)
    cached = _model().generate(prompt, max_new_tokens=12, temperature=0.8, top_k=20, use_cache=True)

    torch.manual_seed(7)
    full = _model().generate(prompt, max_new_tokens=12, temperature=0.8, top_k=20, use_cache=False)

    assert torch.equal(cached, full)


def test_attention_weights_can_be_recorded():
    model = _model(record_attention=True)
    with torch.no_grad():
        model(torch.randint(0, 64, (2, 6)))
    for block in model.blocks:
        weights = block.attn.attn_weights
        assert weights.shape == (2, 2, 6, 6)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 2, 6), atol=1e-5)
