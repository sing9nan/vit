from collections import defaultdict
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np

ABLATIONS = {
    "aug_cosine": ("Warmup + cosine", "#257de0"),
    "aug": ("Baseline", "#f47230"),
    "pos_sin": ("Sin-cos position", "#00b894"),
    "depth3": ("3 blocks (not 6)", "#f2a600"),
    "patch8": ("Patch size 8 (not 4)", "#ee7fac"),
    "pos_none": ("No position emb.", "#008a17"),
    "noaug": ("No augmentation", "#6a4ce2"),
    "depth1": ("1 block (not 6)", "#ec4647"),
}


def find_runs(root="output"):
    return sorted(p for p in Path(root).glob("*_seed*") if p.is_dir())


def split_name(run_dir):
    config, seed = run_dir.name.rsplit("_seed", 1)
    return config, int(seed)


def read_curve(run_dir):
    return json.loads((run_dir / "training_curve.json").read_text())


def plot_curve(curve, label):
    accuracy = [100 * epoch["validation"]["Accuracy"] for epoch in curve]
    epochs = np.arange(1, len(curve) + 1)
    plt.plot(epochs, accuracy, label=label)


def plot_ablations(curves, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    label_y = float("inf")
    for config, (label, color) in ABLATIONS.items():
        accuracy = np.mean(
            [[100 * epoch["validation"]["Accuracy"] for epoch in curve] for curve in curves[config]],
            axis=0,
        )
        epochs = np.arange(1, len(accuracy) + 1)
        main = config in ("aug", "aug_cosine")
        ax.plot(epochs, accuracy, color=color, linewidth=2 if main else 1.5, zorder=4 if main else 3)

        # Label each line at its right end, moved down if it would overlap the one above
        end = accuracy[-10:].mean()
        label_y = min(end, label_y - 2.1)
        last = epochs[-1]
        ax.plot([last + 1, last + 4], [end, label_y], color=color, linewidth=1.2, clip_on=False)
        ax.text(last + 5, label_y, label, va="center", fontsize=9,
                fontweight="bold" if config == "aug" else "normal")

    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)", xlim=(0, last + 1), ylim=(30, 84))
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.1, right=0.74, top=0.97, bottom=0.1)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def get_last10_mean_acc(curve):
    return np.mean([100 * epoch["validation"]["Accuracy"] for epoch in curve[-10:]])


if __name__ == "__main__":
    results = defaultdict(list) 
    curves = defaultdict(list)
    for run_dir in find_runs():
        config, seed = split_name(run_dir)
        curve = read_curve(run_dir)
        curves[config].append(curve)
        results[config].append(get_last10_mean_acc(curve))
        if config in ("aug", "noaug"):
            plot_curve(curve, f"{config} seed {seed}")

    print("| Config | Val acc (last 10 epochs) | Seed gap |")
    print("|---|---|---|")
    for config, accs in sorted(results.items(), key=lambda item: -np.mean(item[1])):
        print(f"| {config} | {np.mean(accs):.1f}% | {max(accs) - min(accs):.1f} |")

    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy (%)")
    plt.legend()
    Path("assets").mkdir(exist_ok=True)
    plt.savefig("assets/aug_vs_noaug.png", dpi=150)

    plot_ablations(curves, "assets/ablation_curves.png")
