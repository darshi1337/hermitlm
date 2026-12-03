"""Build PPO/DPO finals from the RoPE, LoRA-merged and QLoRA-merged bases."""

import os
import shutil
from pathlib import Path

from hermitlm.config import PPOConfig
from hermitlm.training.dpo import run_dpo
from hermitlm.training.ppo import run_ppo

BASES = {
    "ppo": "checkpoints/best_model.pt",
    "dpo": "checkpoints/best_model.pt",
    "lora_ppo": "checkpoints/lora_merged_model.pt",
    "lora_dpo": "checkpoints/lora_merged_model.pt",
    "qlora_ppo": "checkpoints/qlora_merged_model.pt",
    "qlora_dpo": "checkpoints/qlora_merged_model.pt",
}


def main():
    device = os.getenv("PREF_DEVICE", "cpu")
    ppo_iterations = int(os.getenv("PREF_PPO_ITER", "200"))
    for name, base in BASES.items():
        final = Path("checkpoints") / f"{name}_final.pt"
        if final.exists():
            print(f"skip {name}: {final} exists", flush=True)
            continue

        print(f"\n== {name} from {base} ==", flush=True)
        if name.endswith("_ppo") or name == "ppo":
            temp_dir = Path("checkpoints") / f"ppo_{name}_work"
            config = PPOConfig(
                sft_checkpoint=base,
                output_dir=str(temp_dir),
                total_iterations=ppo_iterations,
                device=device,
            )
            run_ppo(pc=config)
            source = temp_dir / "ppo_final.pt"
        else:
            source = final
            run_dpo(sft_checkpoint=base, out=str(final), steps=200, device=device)

        if name.startswith("ppo") or name.endswith("_ppo"):
            shutil.copyfile(source, final)
        print(f"saved {final}", flush=True)


if __name__ == "__main__":
    main()
