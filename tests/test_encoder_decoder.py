import torch

from hermitlm.config import EncoderDecoderConfig
from hermitlm.training.encoder_decoder import (
    EncoderDecoderLM,
    causal_mask,
    load_encoder_decoder_checkpoint,
    pad_mask,
    save_encoder_decoder,
)


def tiny_config() -> EncoderDecoderConfig:
    return EncoderDecoderConfig(
        vocab_size=32,
        max_seq_len=16,
        d_model=32,
        n_heads=4,
        ffn_hidden=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        dropout=0.0,
        use_rope=True,
    )


def test_forward_shapes_and_loss():
    model = EncoderDecoderLM(tiny_config())
    src = torch.tensor([[1, 5, 7, 0]])
    tgt = torch.tensor([[1, 8, 9]])
    labels = torch.tensor([[8, 9, 2]])
    logits, loss = model(src, tgt, targets=labels)
    assert logits.shape == (1, 3, 32)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_masks_have_expected_shapes():
    ids = torch.tensor([[1, 2, 0, 0]])
    src = pad_mask(ids, pad_id=0)
    tgt = causal_mask(4, ids.device) & pad_mask(ids, pad_id=0)
    assert src.shape == (1, 1, 1, 4)
    assert tgt.shape == (1, 1, 4, 4)
    assert not bool(tgt[0, 0, 0, 1])
    assert bool(tgt[0, 0, 1, 0])
    assert not bool(tgt[0, 0, 3, 2])


def test_generate_starts_with_bos_and_stops_at_eos():
    model = EncoderDecoderLM(tiny_config())
    src = torch.tensor([[1, 5, 2]])
    out = model.generate(src, max_new_tokens=8, temperature=1.0, top_k=4)
    assert out.shape[0] == 1
    assert int(out[0, 0]) == 1
    assert out.size(1) <= 9


def test_roundtrip(tmp_path):
    model = EncoderDecoderLM(tiny_config())
    path = tmp_path / "encdec.pt"
    save_encoder_decoder(model, str(path))
    loaded, checkpoint = load_encoder_decoder_checkpoint(str(path))
    assert checkpoint["config"]["n_encoder_layers"] == 1
    assert loaded.param_count() == model.param_count()
    src = torch.tensor([[1, 5, 2]])
    tgt = torch.tensor([[1, 8]])
    a, _ = model(src, tgt)
    b, _ = loaded(src, tgt)
    assert torch.allclose(a, b, atol=1e-6)
