import copy

import pytest
import torch

from hermitlm.config import HermitConfig
from hermitlm.training.lora import (
    LoRAConfig,
    LoRALinear,
    apply_lora,
    load_adapter,
    lora_parameter_count,
    lora_parameters,
    merge_lora,
    save_adapter,
)
from hermitlm.training.model import HermitLM


def _toy_model():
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


def test_zero_init_is_identity_and_targets_are_wrapped():
    base = _toy_model()
    adapted = copy.deepcopy(base)
    apply_lora(adapted, LoRAConfig(r=4, alpha=8.0, dropout=0.0))

    assert len(adapted.lora_paths) == 10
    assert lora_parameter_count(adapted) > 0

    idx = torch.randint(0, base.config.vocab_size, (2, 7))
    with torch.no_grad():
        expected, _ = base(idx)
        actual, _ = adapted(idx)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_only_lora_parameters_train():
    model = _toy_model()
    apply_lora(model, LoRAConfig(r=4, alpha=8.0, dropout=0.0))
    trainable = {id(p) for p in lora_parameters(model)}
    assert all(p.requires_grad for p in lora_parameters(model))
    assert all(not p.requires_grad for p in model.parameters() if id(p) not in trainable)


def test_adapter_changes_forward_and_gradients_reach_it():
    model = _toy_model()
    apply_lora(model, LoRAConfig(r=4, alpha=8.0, dropout=0.0))

    for layer in model.modules():
        if isinstance(layer, LoRALinear):
            with torch.no_grad():
                layer.lora_B.fill_(0.01)
            break

    idx = torch.randint(0, model.config.vocab_size, (1, 5))
    logits, _ = model(idx)
    logits.sum().backward()
    grads = [p.grad for p in lora_parameters(model)]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)


def test_merge_matches_unmerged_forward(tmp_path):
    model = _toy_model()
    apply_lora(model, LoRAConfig(r=4, alpha=8.0, dropout=0.0))

    idx = torch.randint(0, model.config.vocab_size, (2, 6))
    with torch.no_grad():
        before, _ = model(idx)
        for layer in model.modules():
            if isinstance(layer, LoRALinear):
                layer.lora_A.uniform_(-0.1, 0.1)
                layer.lora_B.uniform_(-0.1, 0.1)
        adapted, _ = model(idx)

    merged = merge_lora(copy.deepcopy(model))
    assert not any(isinstance(m, LoRALinear) for m in merged.modules())
    with torch.no_grad():
        after, _ = merged(idx)
    assert torch.allclose(adapted, after, atol=1e-5)
    assert not torch.allclose(before, after, atol=1e-5)


def test_adapter_save_load_roundtrip(tmp_path):
    base = _toy_model()
    model = copy.deepcopy(base)
    apply_lora(model, LoRAConfig(r=4, alpha=8.0, dropout=0.0))
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, LoRALinear):
                layer.lora_A.uniform_(-0.2, 0.2)
                layer.lora_B.uniform_(-0.2, 0.2)

    path = tmp_path / "adapter.pt"
    save_adapter(model, str(path), step=42, eval_loss=0.5)

    restored = copy.deepcopy(base)
    load_adapter(restored, str(path))

    idx = torch.randint(0, base.config.vocab_size, (1, 9))
    with torch.no_grad():
        expected, _ = model(idx)
        actual, _ = restored(idx)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_config_validation():
    with pytest.raises(ValueError):
        LoRAConfig(r=0)
    with pytest.raises(ValueError):
        LoRAConfig(alpha=0)
    with pytest.raises(ValueError):
        LoRAConfig(dropout=1.0)


def test_merged_toy_model_exports_to_onnx(tmp_path):
    pytest.importorskip("onnx", reason="ONNX export requires the onnx package")
    from torch import nn

    class LogitsOnly(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, idx):
            logits, _ = self.model(idx)
            return logits

    model = _toy_model()
    apply_lora(model, LoRAConfig(r=4, alpha=8.0, dropout=0.0))
    merge_lora(model)
    model.eval()

    output = tmp_path / "model.onnx"
    torch.onnx.export(
        LogitsOnly(model),
        (torch.randint(0, model.config.vocab_size, (1, 4)),),
        str(output),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {1: "seq_len"}, "logits": {1: "seq_len"}},
        opset_version=17,
        dynamo=False,
    )
    assert output.exists() and output.stat().st_size > 0
