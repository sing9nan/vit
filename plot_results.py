from collections import defaultdict
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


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


def get_last10_mean_acc(curve):
    return np.mean([100 * epoch["validation"]["Accuracy"] for epoch in curve[-10:]])


if __name__ == "__main__":
    results = defaultdict(list) 
    for run_dir in find_runs():
        config, seed = split_name(run_dir)
        curve = read_curve(run_dir)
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
