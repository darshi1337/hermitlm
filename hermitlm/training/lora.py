"""Low-rank adapters (LoRA) for HermitLM, implemented with plain PyTorch.

No ``peft`` or ``bitsandbytes`` dependency is required: a LoRA layer wraps an
existing ``nn.Linear`` and learns a small rank-``r`` update while the original
weight stays frozen.
"""

import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    targets: tuple[str, ...] = field(
        default_factory=lambda: ("attn.qkv", "attn.out", "ffn.w1", "ffn.w2", "ffn.w3")
    )

    def __post_init__(self):
        if self.r < 1:
            raise ValueError(f"LoRA rank must be positive, got {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"LoRA alpha must be positive, got {self.alpha}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout}")


class LoRALinear(nn.Module):
    """Wrap a frozen ``Linear`` with the trainable update ``B @ A``."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear can only wrap nn.Linear, got {type(base)}")

        self.base = base
        self.r = r
        self.scaling = alpha / r
        self.merged = False
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        self.dropout = nn.Dropout(dropout)

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B starts at zero, so the adapter is an identity at initialisation.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        self.base.weight.add_((self.lora_B @ self.lora_A) * self.scaling)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        self.base.weight.sub_((self.lora_B @ self.lora_A) * self.scaling)
        self.merged = False

    def effective_weight(self) -> torch.Tensor:
        """Return the weight the layer applies during the current mode."""
        if self.merged:
            return self.base.weight
        return self.base.weight + (self.lora_B @ self.lora_A) * self.scaling

    def to_linear(self) -> nn.Linear:
        """Return a plain Linear with the adapter folded in."""
        self.merge()
        return self.base


def _parent(path: str, module: nn.Module) -> tuple[nn.Module, str]:
    if "." in path:
        parent_path, leaf = path.rsplit(".", 1)
        parent = module.get_submodule(parent_path)
    else:
        parent, leaf = module, path
    return parent, leaf


def _target_paths(model: nn.Module, targets: tuple[str, ...]) -> list[str]:
    paths = []
    for path, child in model.named_modules():
        if (path.endswith(tuple(f".{t}" for t in targets)) or path in targets) and isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
            paths.append(path)
    return paths


def apply_lora(model: nn.Module, config: LoRAConfig | None = None, **kwargs) -> nn.Module:
    """Attach LoRA adapters in place and freeze every non-adapter parameter."""
    if config is None:
        config = LoRAConfig(**kwargs)

    paths = _target_paths(model, config.targets)
    if not paths:
        raise ValueError(f"No LoRA target modules found for {config.targets}")

    for path in paths:
        parent, leaf = _parent(path, model)
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf), config.r, config.alpha, config.dropout))

    for param in model.parameters():
        param.requires_grad_(False)
    for param in lora_parameters(model):
        param.requires_grad_(True)

    model.lora_config = config
    model.lora_paths = paths
    model.adapter_type = "lora"
    return model


def lora_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    for module in model.modules():
        if isinstance(module, LoRALinear) and not module.merged:
            yield module.lora_A
            yield module.lora_B


def lora_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in lora_parameters(model))


def merge_lora(model: nn.Module) -> nn.Module:
    """Fold adapters into the base weights and restore plain ``Linear`` layers."""
    for path, layer in list(model.named_modules()):
        if isinstance(layer, LoRALinear):
            parent, leaf = _parent(path, model)
            setattr(parent, leaf, layer.to_linear())

    for param in model.parameters():
        param.requires_grad_(True)

    model.lora_config = None
    model.lora_paths = []
    model.adapter_type = "merged"
    return model


def save_adapter(model: nn.Module, path: str, **metadata) -> dict:
    """Write adapter tensors and config to ``path``; return the saved payload."""
    config = getattr(model, "lora_config", None)
    if config is None:
        raise RuntimeError("Model has no LoRA adapters; call apply_lora first")

    adapters = {}
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            adapters[name] = {
                "lora_A": layer.lora_A.detach().to("cpu").clone(),
                "lora_B": layer.lora_B.detach().to("cpu").clone(),
            }

    payload = {
        "config": asdict(config),
        "adapter_type": getattr(model, "adapter_type", "lora"),
        "adapters": adapters,
        "targets": list(model.lora_paths),
        **metadata,
    }
    torch.save(payload, path)
    return payload


def load_adapter(model: nn.Module, path: str, strict: bool = True) -> nn.Module:
    """Load adapters saved by :func:`save_adapter` into a fresh base model."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    adapter_type = payload.get("adapter_type", "lora")
    if adapter_type == "qlora":
        from hermitlm.training.qlora import QLoRAConfig, apply_qlora

        apply_qlora(model, QLoRAConfig(**payload["config"]))
    else:
        config = LoRAConfig(**payload["config"])
        apply_lora(model, config)

    adapters = payload["adapters"]
    expected = set(model.lora_paths)
    found = set(adapters)
    if strict and expected != found:
        raise RuntimeError(f"Adapter paths do not match model: missing={expected - found}, extra={found - expected}")

    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear) and name in adapters:
            layer.lora_A.data.copy_(adapters[name]["lora_A"].to(layer.lora_A.device))
            layer.lora_B.data.copy_(adapters[name]["lora_B"].to(layer.lora_B.device))
    return model
