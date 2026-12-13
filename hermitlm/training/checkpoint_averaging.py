"""Average several checkpoints into one model (the last-k trick)."""

from pathlib import Path

import torch


def average_checkpoints(paths: list[str], output: str, weights: list[float] | None = None) -> dict:
    """Average state dicts element-wise and save a checkpoint compatible with HermitLM."""
    if not paths:
        raise ValueError("at least one checkpoint is required")
    if weights is None:
        weights = [1.0 / len(paths)] * len(paths)
    if len(weights) != len(paths):
        raise ValueError("weights must match the checkpoint count")

    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("weights must sum to a positive number")

    checkpoints = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    reference = checkpoints[0]["model_state_dict"]
    averaged = {key: torch.zeros_like(value, dtype=torch.float32) for key, value in reference.items()}

    for checkpoint, weight in zip(checkpoints, weights):
        state = checkpoint["model_state_dict"]
        if set(state) != set(reference):
            raise ValueError(f"checkpoint keys differ: {paths[0]} vs another input")
        scale = weight / total_weight
        for key, value in state.items():
            if value.shape != reference[key].shape:
                raise ValueError(f"shape mismatch for {key}")
            averaged[key] += value.float() * scale

    for key, value in reference.items():
        averaged[key] = averaged[key].to(value.dtype)

    payload = dict(checkpoints[0])
    payload["model_state_dict"] = averaged
    payload["averaged_from"] = list(paths)
    payload["averaging_weights"] = [w / total_weight for w in weights]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    return payload
