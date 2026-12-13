import math
from typing import Literal, overload

import torch
import torch.nn.functional as F
from torch import nn

from hermitlm.config import HermitConfig


def rotate_half(x):
    """Rotate the two halves of the last dimension, GPT-NeoX style."""
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding (RoPE) for queries and keys.

    Each adjacent pair of head dimensions is treated as a 2D vector and
    rotated by an angle proportional to the token position. The dot product
    of a rotated query and key then depends only on their distance.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, q, k, start_pos: int = 0):
        """Apply RoPE to q and k of shape (batch, heads, seq_len, head_dim)."""
        seq_len = q.size(-2)
        cos = self.cos_cached[start_pos : start_pos + seq_len].to(dtype=q.dtype)
        sin = self.sin_cached[start_pos : start_pos + seq_len].to(dtype=q.dtype)

        q_rot = (q * cos) + (rotate_half(q) * sin)
        k_rot = (k * cos) + (rotate_half(k) * sin)
        return q_rot, k_rot


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.rotary = RotaryEmbedding(self.head_dim, config.max_seq_len) if config.use_rope else None
        self.record_attention = getattr(config, "record_attention", False)
        self.attn_weights = None

    def forward(self, x, mask=None, past=None, use_cache=False):
        B, T, C = x.shape

        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        # Position enters here: rotate queries and keys by their seat index.
        start_pos = past[0].size(2) if past is not None else 0
        if self.rotary is not None:
            q, k = self.rotary(q, k, start_pos=start_pos)

        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            attn = attn.masked_fill(~mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        if self.record_attention:
            self.attn_weights = attn.detach()
        attn = self.dropout(attn)

        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        out = self.out(out)
        if use_cache:
            return out, (k, v)
        return out

class FFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.ffn_hidden

        self.w1 = nn.Linear(config.d_model, hidden, bias=False)
        self.w2 = nn.Linear(config.d_model, hidden, bias=False)
        self.w3 = nn.Linear(hidden, config.d_model, bias=False)

        # Learnable Swish sharpness. At beta=1 this is exactly F.silu, so an
        # identity-initialised checkpoint behaves identically to the old model.
        self.beta = nn.Parameter(torch.tensor(1.0))

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate = self.w2(x)
        swish_gate = gate * torch.sigmoid(self.beta * gate)
        return self.dropout(self.w3(swish_gate * self.w1(x)))

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = Attention(config)

        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = FFN(config)

    def forward(self, x, mask=None, past=None, use_cache=False):
        attn_out, present = self.attn(self.norm1(x), mask, past, use_cache=True)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        if use_cache:
            return x, present
        return x

class HermitLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        if not config.use_rope:
            self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)

        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            Block(config) for _ in range(config.n_layers)
        ])

        self.norm = nn.LayerNorm(config.d_model)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # weight tying
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _embed(self, idx):
        """Token lookup, plus learned positions only for the legacy model."""
        x = self.tok_emb(idx)
        pos_emb = getattr(self, "pos_emb", None)
        if pos_emb is not None:
            pos = torch.arange(0, idx.size(1), device=idx.device)
            x = x + pos_emb(pos)
        return self.drop(x)

    @overload
    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None, return_hidden: Literal[False] = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

    @overload
    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None, return_hidden: Literal[True] = True
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]: ...

    def forward(self, idx, targets=None, return_hidden=False):
        _B, T = idx.shape

        x = self._embed(idx)

        # causal mask
        mask = torch.tril(torch.ones(T, T, device=idx.device)).bool()
        mask = mask.unsqueeze(0).unsqueeze(0)

        for block in self.blocks:
            x = block(x, mask)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=self.config.pad_id
            )

        if return_hidden:
            return logits, loss, x

        return logits, loss

    def forward_hidden_layers(self, idx):
        """Return per-block hidden states at every position, shape (B, T, L, d)."""
        T = idx.size(1)
        x = self._embed(idx)
        mask = torch.tril(torch.ones(T, T, device=idx.device)).bool()
        mask = mask.unsqueeze(0).unsqueeze(0)
        hidden = []
        for block in self.blocks:
            x = block(x, mask)
            hidden.append(x)
        return torch.stack(hidden, dim=2)

    def forward_with_hidden_layers(self, idx):
        """Return (logits, per-block hidden states) in a single pass."""
        T = idx.size(1)
        x = self._embed(idx)
        mask = torch.tril(torch.ones(T, T, device=idx.device)).bool()
        mask = mask.unsqueeze(0).unsqueeze(0)
        hidden = []
        for block in self.blocks:
            x = block(x, mask)
            hidden.append(x)
        logits = self.lm_head(self.norm(x))
        return logits, torch.stack(hidden, dim=2)

    def forward_step(self, idx, past=None):
        """One token per block with optional KV cache; returns logits and new cache."""
        x = self._embed(idx)
        past = past if past is not None else [None] * len(self.blocks)
        presents = []
        for block, cached in zip(self.blocks, past):
            x, present = block(x, mask=None, past=cached, use_cache=True)
            presents.append(present)
        return self.lm_head(self.norm(x)), presents

    @staticmethod
    def _sample(logits, temperature, top_k):
        # Sampling is tiny (one vocab vector per step). Doing it on CPU avoids
        # flaky Level Zero errors on Intel XPU and keeps generation identical.
        sample_logits = logits.float().cpu() / temperature
        if top_k > 0:
            v, _ = torch.topk(sample_logits, min(top_k, sample_logits.size(-1)))
            sample_logits = torch.where(
                sample_logits < v[:, [-1]],
                torch.full_like(sample_logits, float("-inf")),
                sample_logits,
            )
        probs = F.softmax(sample_logits, dim=-1)
        next_cpu = torch.multinomial(probs, num_samples=1)
        return next_cpu, next_cpu.to(logits.device)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=64, temperature=0.8, top_k=50, use_cache=True):
        was_training = self.training
        self.eval()

        try:
            context = idx[:, -self.config.max_seq_len :]
            if use_cache:
                past = None
                for position in range(context.size(1)):
                    logits, past = self.forward_step(context[:, position : position + 1], past)
            else:
                logits, _ = self(context)
                past = None

            for _ in range(max_new_tokens):
                next_cpu, next_id = self._sample(logits[:, -1, :], temperature, top_k)
                idx = torch.cat([idx, next_id], dim=1)

                if next_cpu.numel() == 1 and int(next_cpu.item()) == self.config.eos_id:
                    break

                if use_cache:
                    logits, past = self.forward_step(next_id, past)
                else:
                    idx_cond = idx[:, -self.config.max_seq_len :]
                    logits, _ = self(idx_cond)
        finally:
            self.train(was_training)

        return idx

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    def param_summary(self):
        total = self.param_count()
        return f"HermitLM: {total:,} params ({total/1e6:.2f}M)"


def load_model_from_checkpoint(path: str, map_location="cpu") -> tuple[HermitLM, dict]:
    """Build the right architecture for a checkpoint, including legacy RoPE-less ones."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    config = HermitConfig(**checkpoint["config"])
    state = checkpoint["model_state_dict"]
    if "pos_emb.weight" in state:
        config.use_rope = False
    model = HermitLM(config)
    model.load_state_dict(state)
    return model, checkpoint


class ChatWithHidden(nn.Module):
    """ONNX export wrapper. Returns chat logits plus the last-token hidden state.

    The hidden state feeds the probe decision model, so one shared artifact
    serves both chat generation and single-pass intent classification.
    """

    def __init__(self, model: HermitLM, layer: int | None = None):
        super().__init__()
        self.model = model
        self.layer = layer

    def forward(self, idx):
        if self.layer is None:
            _logits, _loss, hidden = self.model(idx, return_hidden=True)
            return _logits, hidden[:, -1, :]
        logits, hidden = self.model.forward_with_hidden_layers(idx)
        return logits, hidden[:, -1, self.layer, :]