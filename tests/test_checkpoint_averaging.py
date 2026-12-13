import torch

from hermitlm.config import HermitConfig
from hermitlm.training.checkpoint_averaging import average_checkpoints
from hermitlm.training.model import HermitLM


def _checkpoint(path, value):
    config = HermitConfig(vocab_size=16, max_seq_len=16, d_model=16, n_layers=2, n_heads=2, ffn_hidden=32)
    model = HermitLM(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(value)
    torch.save({"config": vars(config), "model_state_dict": model.state_dict()}, path)
    return path


def test_averages_two_checkpoints(tmp_path):
    first = _checkpoint(tmp_path / "a.pt", 0.0)
    second = _checkpoint(tmp_path / "b.pt", 1.0)
    output = tmp_path / "avg.pt"

    payload = average_checkpoints([str(first), str(second)], str(output))

    result = torch.load(output, map_location="cpu", weights_only=True)
    for value in result["model_state_dict"].values():
        assert torch.allclose(value, torch.full_like(value, 0.5))
    assert payload["averaged_from"] == [str(first), str(second)]


def test_weighted_average(tmp_path):
    first = _checkpoint(tmp_path / "a.pt", 0.0)
    second = _checkpoint(tmp_path / "b.pt", 1.0)
    output = tmp_path / "avg.pt"

    average_checkpoints([str(first), str(second)], str(output), weights=[3.0, 1.0])
    result = torch.load(output, map_location="cpu", weights_only=True)
    for value in result["model_state_dict"].values():
        assert torch.allclose(value, torch.full_like(value, 0.25))
