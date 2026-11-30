"""Add identity-initialised Swish beta to existing checkpoints.

New FFNs carry a learnable scalar ``beta`` per block. At beta=1 the forward
pass is identical to the old fixed-SiLU model, so migration needs no retrain.
The script also refreshes the checkpoint hash pinned in the probe artifacts
and in web/probe.json.
"""
import argparse
from pathlib import Path

import torch

from hermitlm.tools.artifacts import file_sha256

BEST = Path("checkpoints/best_model.pt")
PROBES = (Path("checkpoints/decision_probe.pt"), Path("checkpoints/decision_tool_probe.pt"))
WEB_PROBE = Path("web/probe.json")


def add_beta(path: Path) -> bool:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"]
    n_layers = int(ckpt.get("config", {}).get("n_layers", 6))
    added = 0
    for layer in range(n_layers):
        key = f"blocks.{layer}.ffn.beta"
        if key not in state:
            state[key] = torch.tensor(1.0)
            added += 1
    if added:
        torch.save(ckpt, path)
    return added > 0


def repin() -> str:
    digest = file_sha256(BEST)
    for path in PROBES:
        if not path.exists():
            continue
        probe = torch.load(path, map_location="cpu", weights_only=True)
        probe["checkpoint_sha256"] = digest
        torch.save(probe, path)
    if WEB_PROBE.exists():
        from hermitlm.tools.decision_model import export_probe

        export_probe(str(PROBES[0]), str(WEB_PROBE))
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate checkpoints to learnable Swish beta")
    parser.add_argument("--checkpoint", action="append", type=Path, default=None,
                        help="specific checkpoint to migrate (repeatable); default: all checkpoints/*.pt")
    args = parser.parse_args()

    paths = args.checkpoint or sorted(
        p for p in Path("checkpoints").glob("*.pt") if not p.name.startswith("decision_")
    )
    changed = [str(path) for path in paths if add_beta(path)]
    print(f"added beta to {len(changed)} checkpoint(s)")
    digest = repin()
    print(f"repinned probes to checkpoint sha256 {digest[:12]}...")


if __name__ == "__main__":
    main()
