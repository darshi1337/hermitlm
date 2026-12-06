"""Encoder-decoder (sequence-to-sequence) variant of the HermitLM blocks.

This module adds a second architecture without changing the decoder-only model
used by chat. It reuses ``Attention`` and ``FFN`` from ``model.py`` and adds a
cross-attention layer where the decoder reads the encoded source.
"""

import math
from dataclasses import asdict

import torch
import torch.nn.functional as F
from torch import nn

from hermitlm.config import EncoderDecoderConfig
from hermitlm.training.model import FFN, Attention


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


def pad_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Return a (B, 1, 1, T) mask that is True for real tokens."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Return a (1, 1, T, T) lower-triangular mask."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)).view(
        1, 1, seq_len, seq_len
    )


class EncoderBlock(nn.Module):
    """Self-attention and FFN with pre-norm residuals. No causal mask."""

    def __init__(self, config: EncoderDecoderConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = Attention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = FFN(config)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), src_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class CrossAttention(nn.Module):
    """Q comes from the decoder; K and V come from the encoded source."""

    def __init__(self, config: EncoderDecoderConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.q = nn.Linear(config.d_model, config.d_model)
        self.kv = nn.Linear(config.d_model, 2 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        s = memory.size(1)

        q = self.q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(memory).view(b, s, 2, self.n_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if src_mask is not None:
            attn = attn.masked_fill(~src_mask, float("-inf"))
        attn = self.dropout(F.softmax(attn, dim=-1))

        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.out(out)


class DecoderBlock(nn.Module):
    """Causal self-attention, cross-attention, then FFN."""

    def __init__(self, config: EncoderDecoderConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.self_attn = Attention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.cross_attn = CrossAttention(config)
        self.norm3 = nn.LayerNorm(config.d_model)
        self.ffn = FFN(config)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        src_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), tgt_mask)
        x = x + self.cross_attn(self.norm2(x), memory, src_mask)
        x = x + self.ffn(self.norm3(x))
        return x


class EncoderDecoderLM(nn.Module):
    """A decoder-only model plus an encoder stack and cross-attention."""

    def __init__(self, config: EncoderDecoderConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        if not config.use_rope:
            self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.encoder = nn.ModuleList(
            [EncoderBlock(config) for _ in range(config.n_encoder_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.n_decoder_layers)]
        )

        self.enc_norm = nn.LayerNorm(config.d_model)
        self.dec_norm = nn.LayerNorm(config.d_model)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(_init_weights)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        pos_emb = getattr(self, "pos_emb", None)
        if pos_emb is not None:
            pos = torch.arange(0, ids.size(1), device=ids.device)
            x = x + pos_emb(pos)
        return self.drop(x)

    def encode(
        self, src_ids: torch.Tensor, src_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if src_mask is None:
            src_mask = pad_mask(src_ids, self.config.pad_id)
        x = self._embed(src_ids)
        for block in self.encoder:
            x = block(x, src_mask)
        return self.enc_norm(x), src_mask

    def _decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self._embed(tgt_ids)
        for block in self.decoder:
            x = block(x, memory, tgt_mask, src_mask)
        return self.dec_norm(x)

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_hidden: bool = False,
    ):
        memory, src_mask = self.encode(src_ids)

        t = tgt_ids.size(1)
        tgt_mask = causal_mask(t, tgt_ids.device) & pad_mask(tgt_ids, self.config.pad_id)
        hidden = self._decode(tgt_ids, memory, tgt_mask, src_mask)
        logits = self.lm_head(hidden)

        loss = None
        if targets is not None:
            mask = (targets != self.config.pad_id).to(logits.dtype)
            per_token = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                reduction="none",
            )
            loss = (per_token * mask.view(-1)).sum() / mask.sum().clamp(min=1.0)

        if return_hidden:
            return logits, loss, hidden
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int = 0,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        was_training = self.training
        self.eval()
        try:
            memory, src_mask = self.encode(src_ids)
            ids = torch.full(
                (src_ids.size(0), 1),
                self.config.bos_id,
                dtype=torch.long,
                device=src_ids.device,
            )
            for _ in range(max_new_tokens):
                tgt_mask = causal_mask(ids.size(1), ids.device) & pad_mask(
                    ids, self.config.pad_id
                )
                hidden = self._decode(ids, memory, tgt_mask, src_mask)
                logits = self.lm_head(hidden[:, -1, :]) / temperature
                if top_k > 0:
                    cutoff = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
                ids = torch.cat([ids, next_id], dim=1)
                if ids.size(0) == 1 and int(next_id.item()) == self.config.eos_id:
                    break
            return ids
        finally:
            self.train(was_training)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_summary(self) -> str:
        total = self.param_count()
        return f"EncoderDecoderLM: {total:,} params ({total/1e6:.2f}M)"


def save_encoder_decoder(model: EncoderDecoderLM, path: str) -> None:
    torch.save(
        {"config": asdict(model.config), "model_state_dict": model.state_dict()},
        path,
    )


def load_encoder_decoder_checkpoint(
    path: str, map_location: str = "cpu"
) -> tuple[EncoderDecoderLM, dict]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    config = EncoderDecoderConfig(**checkpoint["config"])
    model = EncoderDecoderLM(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint
