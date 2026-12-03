"""Render benchmark comparison graphs for the shipped model variants."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

QUALITY_PATH = Path("eval_out/lm_eval_benchmarks.json")
SPEED_PATH = Path("eval_out/speed_benchmarks.json")
TASKS = ("arc_easy", "hellaswag", "piqa", "winogrande")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def quality_graph(report: dict, output: Path) -> None:
    names = list(report)
    means, errors, matrix = [], [], []
    for name in names:
        scores = report[name]["scores"]
        values = [scores.get(f"{task}:acc,none", 0.0) for task in TASKS]
        stderrs = [scores.get(f"{task}:acc_stderr,none", 0.0) for task in TASKS]
        matrix.append(values)
        means.append(float(np.mean(values)))
        errors.append(float(np.mean(stderrs)))

    fig, (ax_bar, ax_heat) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2, 3]})
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(names)))
    ax_bar.bar(names, means, yerr=errors, capsize=3, color=colors)
    ax_bar.set_ylabel("mean accuracy")
    ax_bar.set_title("lm-eval accuracy across four tasks (200 samples/task)")
    ax_bar.set_ylim(0, 0.7)
    ax_bar.grid(axis="y", alpha=0.3)

    heat = ax_heat.imshow(np.array(matrix).T, aspect="auto", cmap="viridis", vmin=0, vmax=0.7)
    ax_heat.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax_heat.set_yticks(range(len(TASKS)), TASKS)
    for row in range(len(TASKS)):
        for col in range(len(names)):
            ax_heat.text(col, row, f"{matrix[col][row]:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(heat, ax=ax_heat, label="accuracy")
    ax_heat.set_title("Per-task accuracy")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def speed_graph(report: dict, output: Path) -> None:
    names = list(report)
    load = [report[name]["load_seconds"] for name in names]
    rate = [report[name]["tokens_per_second"] for name in names]
    colors = plt.cm.plasma(np.linspace(0.15, 0.9, len(names)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(names, load, color=colors)
    axes[0].set_ylabel("seconds")
    axes[0].set_title("ONNX session load time")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(names, rate, color=colors)
    axes[1].set_ylabel("tokens / second")
    axes[1].set_title("Greedy decode throughput (32 tokens, CPU)")
    axes[1].grid(axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    quality_graph(load_json(QUALITY_PATH), Path("assets/benchmark-quality.png"))
    speed_graph(load_json(SPEED_PATH), Path("assets/benchmark-speed.png"))
    print("Wrote assets/benchmark-quality.png and assets/benchmark-speed.png")


if __name__ == "__main__":
    main()
