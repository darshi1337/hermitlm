"""QLoRA: NF4-style quantized frozen weights with trainable LoRA adapters.

Implemented with plain PyTorch so it runs on Intel Arc XPU and CPU without
``bitsandbytes``. The base weight is stored as 4-bit codes plus per-block
scales; the scales themselves are quantized to uint8 (double quantization).
"""

from dataclasses import dataclass, field
from math import prod

import torch
import torch.nn.functional as F
from torch import nn

from hermitlm.training.lora import LoRALinear, _parent, _target_paths

# NF4-style levels: quantiles of a standard normal, normalised to [-1, 1].
NF4_LEVELS = torch.tensor(
    [
        -1.0, -0.70756877, -0.5422091, -0.41681885,
        -0.31090474, -0.21594631, -0.12734098, -0.04209538,
        0.04209538, 0.12734098, 0.21594631, 0.31090474,
        0.41681885, 0.5422091, 0.70756877, 1.0,
    ],
    dtype=torch.float32,
)


@dataclass
class QLoRAConfig:
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    targets: tuple[str, ...] = field(
        default_factory=lambda: ("attn.qkv", "attn.out", "ffn.w1", "ffn.w2", "ffn.w3")
    )
    block_size: int = 64

    def __post_init__(self):
        if self.r < 1:
            raise ValueError(f"QLoRA rank must be positive, got {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"QLoRA alpha must be positive, got {self.alpha}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"QLoRA dropout must be in [0, 1), got {self.dropout}")
        if self.block_size < 1:
            raise ValueError(f"QLoRA block size must be positive, got {self.block_size}")


def quantize_blockwise(weight: torch.Tensor, block_size: int = 64):
    """Return 4-bit codes and double-quantized scales for a 2D weight."""
    flat = weight.detach().float().reshape(-1)
    pad = (-flat.numel()) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))

    blocks = flat.view(-1, block_size)
    scales = blocks.abs().amax(dim=1).clamp(min=1e-8)
    normalised = blocks / scales[:, None]

    levels = NF4_LEVELS.to(blocks.device)
    codes = (normalised.unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)

    scale_min = scales.min()
    scale_max = scales.max()
    scale_step = (scale_max - scale_min) / 255.0
    if scale_step.item() == 0.0:
        scale_step = torch.ones_like(scale_step)
    quant_scales = ((scales - scale_min) / scale_step).round().clamp(0, 255).to(torch.uint8)

    return {
        "codes": codes,
        "scale_min": scale_min,
        "scale_step": scale_step,
        "scale_q": quant_scales,
        "shape": tuple(weight.shape),
        "pad": pad,
    }


def dequantize_blockwise(payload: dict, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    codes = payload["codes"].to(device)
    flat_codes = codes.reshape(-1).long()
    scales = payload["scale_q"].to(device=device, dtype=torch.float32) * payload["scale_step"].to(device) + payload["scale_min"].to(device)
    levels = NF4_LEVELS.to(device=device, dtype=torch.float32)
    block_size = payload["codes"].shape[1]
    positions = torch.arange(flat_codes.numel(), device=scales.device) // block_size
    values = levels[flat_codes] * scales[positions]
    values = values[: prod(payload["shape"])]
    return values.reshape(payload["shape"]).to(dtype)


class QLoRALinear(LoRALinear):
    """A frozen NF4 weight plus trainable low-rank A/B matrices."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float, block_size: int = 64):
        super().__init__(base, r, alpha, dropout)
        self.block_size = block_size
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight_dtype = base.weight.dtype

        payload = quantize_blockwise(base.weight, block_size)
        self.register_buffer("codes", payload["codes"])
        self.register_buffer("scale_min", payload["scale_min"])
        self.register_buffer("scale_step", payload["scale_step"])
        self.register_buffer("scale_q", payload["scale_q"])
        self.weight_shape = payload["shape"]
        self.pad = payload["pad"]
        self._weight_cache = None

        bias = base.bias.detach().clone() if base.bias is not None else None
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.base = None  # the fp32 weight is no longer stored

    def dequantize(self) -> torch.Tensor:
        payload = {
            "codes": self.codes.detach().cpu(),
            "scale_min": self.scale_min.detach().cpu(),
            "scale_step": self.scale_step.detach().cpu(),
            "scale_q": self.scale_q.detach().cpu(),
            "shape": self.weight_shape,
            "pad": self.pad,
        }
        # Advanced indexing on XPU produces tensors the linear kernel cannot
        # consume reliably; build on CPU once, then move a clean tensor back.
        return dequantize_blockwise(payload, torch.float32, torch.device("cpu")).to(self.codes.device)

    def cached_weight(self) -> torch.Tensor:
        """Keep one dequantized copy per device to avoid repeated XPU allocations."""
        if self._weight_cache is None or self._weight_cache.device != self.codes.device:
            self._weight_cache = self.dequantize()
        return self._weight_cache

    def effective_weight(self) -> torch.Tensor:
        merged = getattr(self, "merged_weight", None)
        if merged is not None:
            return merged
        delta = (self.lora_B @ self.lora_A) * self.scaling
        return self.dequantize() + delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.cached_weight() if not self.merged else self.effective_weight()
        weight = weight.to(x.dtype)
        out = F.linear(x, weight, self.bias)
        if self.merged:
            return out
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        self.register_buffer("merged_weight", self.effective_weight(), persistent=False)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        del self.merged_weight
        self.merged = False

    def to_linear(self) -> nn.Linear:
        weight = self.effective_weight().detach().to(self.weight_dtype)
        layer = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None)
        layer.weight.data.copy_(weight)
        if self.bias is not None:
            layer.bias.data.copy_(self.bias.detach().to(self.weight_dtype))
        self.merged = True
        return layer


def apply_qlora(model: nn.Module, config: QLoRAConfig | None = None, **kwargs) -> nn.Module:
    """Quantize target layers in place and attach trainable LoRA adapters."""
    if config is None:
        config = QLoRAConfig(**kwargs)

    paths = _target_paths(model, config.targets)
    if not paths:
        raise ValueError(f"No QLoRA target modules found for {config.targets}")

    for path in paths:
        parent, leaf = _parent(path, model)
        setattr(parent, leaf, QLoRALinear(getattr(parent, leaf), config.r, config.alpha, config.dropout, config.block_size))

    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.modules():
        if isinstance(param, QLoRALinear):
            param.lora_A.requires_grad_(True)
            param.lora_B.requires_grad_(True)

    model.lora_config = config
    model.lora_paths = paths
    model.adapter_type = "qlora"
    return model


def merge_qlora(model: nn.Module) -> nn.Module:
    """Fold QLoRA adapters into plain Linear layers for export."""
    for path, layer in list(model.named_modules()):
        if isinstance(layer, QLoRALinear):
            parent, leaf = _parent(path, model)
            setattr(parent, leaf, layer.to_linear())

    for param in model.parameters():
        param.requires_grad_(True)

    model.lora_config = None
    model.lora_paths = []
    model.adapter_type = "merged"
    return model


def quantized_bytes(model: nn.Module) -> int:
    """Bytes held by the quantized base weights (codes plus scales)."""
    return sum(
        layer.codes.numel() + layer.scale_q.numel() + 2
        for layer in model.modules()
        if isinstance(layer, QLoRALinear)
    )
