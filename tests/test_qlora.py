import copy

import torch

from hermitlm.config import HermitConfig
from hermitlm.training.lora import load_adapter, lora_parameter_count, save_adapter
from hermitlm.training.model import HermitLM
from hermitlm.training.qlora import (
    NF4_LEVELS,
    QLoRAConfig,
    apply_qlora,
    dequantize_blockwise,
    merge_qlora,
    quantize_blockwise,
    quantized_bytes,
)


def _toy_model():
    torch.manual_seed(0)
    config = HermitConfig(
        vocab_size=64,
        max_seq_len=32,
        d_model=16,
        n_layers=2,
        n_heads=2,
        ffn_hidden=32,
        dropout=0.0,
    )
    return HermitLM(config).eval()


def _qlora_model():
    model = _toy_model()
    apply_qlora(model, QLoRAConfig(r=4, alpha=8.0, dropout=0.0, block_size=16))
    model.eval()
    return model


def test_nf4_levels_are_sixteen_symmetric_values():
    assert NF4_LEVELS.numel() == 16
    assert torch.allclose(NF4_LEVELS, -NF4_LEVELS.flip(0), atol=1e-6)
    assert NF4_LEVELS.min() == -1.0 and NF4_LEVELS.max() == 1.0


def test_blockwise_quantization_roundtrip():
    weight = torch.randn(48, 16)
    payload = quantize_blockwise(weight, block_size=16)
    restored = dequantize_blockwise(payload, torch.float32, torch.device("cpu"))

    assert restored.shape == weight.shape
    assert payload["codes"].dtype == torch.uint8
    assert payload["scale_q"].dtype == torch.uint8
    relative_error = (restored - weight).abs().mean() / weight.abs().mean()
    assert relative_error.item() < 0.12


def test_qlora_starts_close_to_base_and_trains_only_adapters():
    base = _toy_model()
    model = _qlora_model()

    assert lora_parameter_count(model) == 1_920
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for layer in model.modules() if hasattr(layer, "lora_A") for p in (layer.lora_A, layer.lora_B)}

    idx = torch.randint(0, base.config.vocab_size, (2, 8))
    with torch.no_grad():
        expected, _ = base(idx)
        actual, _ = model(idx)
    diff = (expected - actual).abs()
    assert diff.mean().item() < 0.01
    assert (diff.mean() / expected.abs().mean()).item() < 0.06


def test_quantized_weights_are_smaller_than_fp32():
    model = _qlora_model()
    fp32_bytes = 10 * 48 * 16 * 4  # five targets x two blocks
    assert quantized_bytes(model) < fp32_bytes


def test_qlora_save_load_roundtrip(tmp_path):
    base = _toy_model()
    model = copy.deepcopy(base)
    apply_qlora(model, QLoRAConfig(r=4, alpha=8.0, dropout=0.0, block_size=16))
    model.eval()
    path = tmp_path / "qlora_adapter.pt"
    save_adapter(model, str(path), step=7, eval_loss=0.5)

    restored = copy.deepcopy(base)
    load_adapter(restored, str(path))
    restored.eval()

    idx = torch.randint(0, model.config.vocab_size, (1, 9))
    with torch.no_grad():
        expected, _ = model(idx)
        actual, _ = restored(idx)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_merge_matches_unmerged_forward():
    model = _qlora_model()
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "lora_A"):
                module.lora_B.uniform_(-0.05, 0.05)

    idx = torch.randint(0, model.config.vocab_size, (2, 6))
    with torch.no_grad():
        expected, _ = model(idx)

    merged = merge_qlora(copy.deepcopy(model))
    merged.eval()
    with torch.no_grad():
        actual, _ = merged(idx)
    assert torch.allclose(expected, actual, atol=1e-5)


def test_config_validation():
    for kwargs in ({"r": 0}, {"alpha": 0}, {"dropout": 1.0}, {"block_size": 0}):
        try:
            QLoRAConfig(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
