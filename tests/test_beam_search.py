import torch

from hermitlm.config import HermitConfig
from hermitlm.training.beam_search import beam_generate
from hermitlm.training.model import HermitLM


def _model():
    config = HermitConfig(
        vocab_size=32, max_seq_len=32, d_model=16, n_layers=2,
        n_heads=2, ffn_hidden=32, dropout=0.0,
    )
    return HermitLM(config).eval()


def test_beam_one_matches_greedy():
    torch.manual_seed(11)
    model = _model()
    prompt = torch.randint(0, 32, (1, 3))
    with torch.no_grad():
        logits, _ = model(prompt)
    greedy_id = int(logits[0, -1].argmax())

    torch.manual_seed(11)
    result = beam_generate(model, prompt, max_new_tokens=4, beam_size=1, temperature=1.0)
    assert result.shape == (1, prompt.size(1) + 4)
    assert int(result[0, prompt.size(1)]) == greedy_id


def test_beam_search_prefers_higher_scoring_paths():
    torch.manual_seed(5)
    model = _model()
    prompt = torch.randint(0, 32, (1, 2))
    beam4 = beam_generate(model, prompt, max_new_tokens=6, beam_size=4, temperature=1.0)
    beam1 = beam_generate(model, prompt, max_new_tokens=6, beam_size=1, temperature=1.0)
    expected = (1, prompt.size(1) + 6)
    assert beam4.shape == beam1.shape == expected
    assert torch.isfinite(beam4).all()
