"""Beam search for the decoder-only HermitLM."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hermitlm.training.model import HermitLM


@dataclass
class Beam:
    ids: list[int]
    score: float
    finished: bool = False


@torch.no_grad()
def beam_generate(
    model: HermitLM,
    idx: torch.Tensor,
    max_new_tokens: int = 64,
    beam_size: int = 4,
    length_penalty: float = 0.6,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Return one sequence found by penalised beam search."""
    if beam_size < 1:
        raise ValueError("beam_size must be at least 1")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    was_training = model.training
    model.eval()
    try:
        context = idx[:, -model.config.max_seq_len :]
        logits, _ = model(context)
        logprobs = F.log_softmax(logits[0, -1].float() / temperature, dim=-1)
        best = torch.topk(logprobs, min(beam_size, logprobs.numel()))
        beams = [
            Beam(context[0].tolist() + [int(token)], float(score))
            for token, score in zip(best.indices, best.values)
        ]

        for _ in range(max_new_tokens - 1):
            candidates: list[Beam] = []
            for beam in beams:
                if beam.finished:
                    candidates.append(beam)
                    continue
                seq = torch.tensor([beam.ids], dtype=torch.long, device=context.device)
                logits, _ = model(seq[:, -model.config.max_seq_len :])
                probs = F.log_softmax(logits[0, -1].float() / temperature, dim=-1)
                top = torch.topk(probs, min(beam_size, probs.numel()))
                for token, score in zip(top.indices, top.values):
                    token_id = int(token)
                    finished = token_id == model.config.eos_id
                    candidates.append(
                        Beam(beam.ids + [token_id], beam.score + float(score), finished)
                    )

            candidates.sort(key=lambda b: b.score / (len(b.ids) ** length_penalty), reverse=True)
            beams = candidates[:beam_size]
            if beams and beams[0].finished:
                break

        best_beam = beams[0]
        return torch.tensor([best_beam.ids], dtype=torch.long, device=context.device)
    finally:
        model.train(was_training)
