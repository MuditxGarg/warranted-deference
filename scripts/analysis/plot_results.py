"""Recreate four report figures from results/final; no model inference required."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image

DATA = Path("results/final")
BLUE, MAUVE, GREEN, GOLD = "#52768A", "#9A6A7A", "#6E8B78", "#B89B72"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.axisbelow": True,
        "savefig.dpi": 300,
    }
)


def read(name):
    return json.loads((DATA / name).read_text())


def save(fig, out, name):
    for ext in ["png"]:
        path = out / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        image = Image.open(path).convert("RGB").quantize(colors=256)
        image.save(path, optimize=True, dpi=(300, 300))
    plt.close(fig)


def interval(values):
    values = np.asarray(values)
    rng = np.random.default_rng(4705)
    samples = rng.choice(values, (10000, len(values)), replace=True).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])


def effect(ax, y, values, color):
    low, high = interval(values)
    ax.plot([low, high], [y, y], color=color, lw=2, zorder=2)
    ax.scatter(values, y + np.linspace(-0.09, 0.09, len(values)), s=15, color=color, alpha=0.5, zorder=3)
    ax.scatter(np.mean(values), y, marker="D", s=24, color=color, edgecolor="white", linewidth=0.6, zorder=4)


def grouped_curve(ax, runs, key, color, label, scale=1):
    values = np.array([[r[key] * scale for r in run] for run in runs])
    values = values.reshape(len(runs), 12, 5).mean(axis=2)
    average, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
    x = np.arange(3, 60, 5)
    ax.plot(x, average, color=color, label=label, lw=1.7)
    ax.fill_between(x, average - sd, average + sd, color=color, alpha=0.12, linewidth=0)
    ax.set(xlabel="GRPO update", xlim=(1, 60))
    ax.grid(alpha=0.15)


def dynamics(out):
    histories = read("training_dynamics.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), layout="constrained")
    sft = histories["sft"]
    axes[0].plot([r["step"] for r in sft], [r["entropy"] for r in sft], color=MAUVE, marker="o", ms=3)
    axes[0].set(title="SFT", xlabel="SFT update", ylabel="Token entropy (nats)")
    axes[0].grid(alpha=0.15)
    for arm, color, label in [("outcome", BLUE, "Outcome"), ("wdo", GREEN, "WDO")]:
        runs = [histories["d040"][f"smol60_{arm}_s{s}"] for s in range(3, 11)]
        grouped_curve(axes[1], runs, "entropy", color, label)
        grouped_curve(axes[2], runs, "frac_reward_zero_std", color, label, 100)
    axes[1].set(title="GRPO", ylabel="Token entropy (nats)")
    axes[2].set(title="Reward ties", ylabel="Zero-variance groups (%)", ylim=(0, 100))
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, out, "learning_dynamics")


def h100():
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(DATA.glob("*/*/metrics.json"))}


def paired(run):
    return 100 * np.mean([v["both_answers_correct"] for v in run["hard_pairs"].values()])


def sampling(out):
    runs = h100()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3), layout="constrained")
    for arm, color, label in [("outcome", BLUE, "Outcome"), ("wdo", GREEN, "WDO")]:
        ordinary = [runs[f"evidence60_h100_ordinary_{arm}_s{s}"] for s in range(8)]
        contrast = [runs[f"evidence60_h100_contrast_{arm}_s{s}"] for s in range(8)]
        x, y = [paired(r) for r in ordinary], [paired(r) for r in contrast]
        axes[0].scatter(x, y, color=color, s=27, label=label, alpha=0.85)
        for seed, (a, b) in enumerate(zip(x, y, strict=True)):
            axes[0].annotate(
                str(seed),
                (a, b),
                xytext=(3, -8 if arm == "outcome" else 4),
                textcoords="offset points",
                fontsize=6,
                color=color,
            )
        for i, key in enumerate(
            ["hard_tool/swap", "hard_tool/ablated", "hard_agent/swap", "hard_agent/ablated"]
        ):
            delta = [
                100
                * (
                    b["hard_pairs"][key]["both_answers_correct"]
                    - a["hard_pairs"][key]["both_answers_correct"]
                )
                for a, b in zip(ordinary, contrast, strict=True)
            ]
            effect(axes[1], i + (-0.14 if arm == "outcome" else 0.14), delta, color)
    axes[0].plot([20, 90], [20, 90], ls="--", lw=0.8, color="#A6AAAD")
    axes[0].set(xlim=(20, 90), ylim=(20, 90), xlabel="Ordinary sampling (%)", ylabel="Contrast sampling (%)")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    axes[1].axvline(0, ls="--", color="#A6AAAD", lw=0.8)
    axes[1].set(
        yticks=range(4),
        yticklabels=["Tool · swapped", "Tool · ablated", "Agent · swapped", "Agent · ablated"],
        xlabel="Contrast gain (pp)",
    )
    axes[1].invert_yaxis()
    for ax in axes:
        ax.grid(alpha=0.15)
    save(fig, out, "contrast_sampling")


def reward_effects(out):
    controlled = read("controlled_comparison.json")["runs"]
    runs = h100()
    fresh = read("a100_replication.json")["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained")
    for i, (split, key) in enumerate([("hard", "auroc"), ("test", "auroc"), ("hard", "ds"), ("test", "ds")]):
        delta = [
            100
            * (controlled[f"smol60_wdo_s{s}"][split][key] - controlled[f"smol60_outcome_s{s}"][split][key])
            for s in range(3, 11)
        ]
        effect(axes[0], i, delta, GREEN)
    axes[0].set(
        title="SmolLM2 · A100",
        yticks=range(4),
        yticklabels=["Hard AUROC", "Test AUROC", "Hard DS", "Test DS"],
        xlabel="WDO − outcome (×100)",
    )
    labels = []
    for i, (study, arm, color) in enumerate(
        [
            ("H100", "wdo", GREEN),
            ("H100", "no_inv", GOLD),
            ("H100", "no_ev", MAUVE),
            ("A100", "wdo", GREEN),
            ("A100", "no_ev", MAUVE),
        ]
    ):
        if study == "H100":
            delta = [
                paired(runs[f"evidence60_h100_contrast_{arm}_s{s}"])
                - paired(runs[f"evidence60_h100_contrast_outcome_s{s}"])
                for s in range(8)
            ]
        else:
            delta = [
                paired(fresh[f"d046_contrast_{arm}_s{s}"]) - paired(fresh[f"d046_contrast_outcome_s{s}"])
                for s in range(8, 16)
            ]
        effect(axes[1], i, delta, color)
        labels.append(f"{study} · " + {"wdo": "WDO", "no_inv": "No invariance", "no_ev": "No evidence"}[arm])
    axes[1].set(
        title="Qwen 3B · contrast",
        yticks=range(5),
        yticklabels=labels,
        xlabel="Paired-success gain over outcome (pp)",
    )
    for ax in axes:
        ax.axvline(0, ls="--", color="#A6AAAD", lw=0.8)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
    save(fig, out, "reward_effects")


def switch_advantages(out):
    data = read("penalty_analysis.json")
    warm = read("format_start.json")["runs"]
    matrix, labels, points = [], [], []
    groups = [("outcome", "Outcome", BLUE), ("wdo", "WDO", GREEN), ("wdo_q0", "No penalty", MAUVE)]
    for arm, label, color in groups:
        for seed in range(3):
            name = f"d045_{arm}_s{seed}"
            values = data["advantages"][name]["advantages_first_updates"]["switch"]
            matrix.append(
                [values.get(k, 0) for k in ["format", "decision", "evidence", "invariance", "total"]]
            )
            labels.append(f"{label} {seed}")
            points.append(
                (values["total"], 100 * data["summary"]["runs"][name]["hard_war"], color, label, seed)
            )
    for seed in range(3):
        name = f"format60_h100_oracle_wdo_s{seed}"
        values = data["advantages"][name]["advantages_first_updates"]["switch"]
        matrix.append([values.get(k, 0) for k in ["format", "decision", "evidence", "invariance", "total"]])
        labels.append(f"Oracle WDO {seed}")
        points.append((values["total"], 100 * warm[name]["metrics"]["hard"]["war"], GOLD, "Oracle WDO", seed))
    fig, axes = plt.subplots(
        1, 2, figsize=(7.1, 4), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1]}
    )
    cmap = LinearSegmentedColormap.from_list("advantage", [MAUVE, "#FAFAF8", BLUE])
    norm = TwoSlopeNorm(vmin=-1.6, vcenter=0, vmax=1.6)
    axes[0].imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            axes[0].text(
                j,
                i,
                f"{v:+.3f}" if v else "0",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if abs(v) > 1 else "#30363A",
            )
    axes[0].set(
        yticks=range(len(labels)),
        yticklabels=labels,
        xticks=range(5),
        xticklabels=["Format", "Decision", "Evidence", "Invariance", "Total"],
        title="Switch advantage",
    )
    axes[0].tick_params(axis="x", labelrotation=30)
    for boundary in [2.5, 5.5, 8.5]:
        axes[0].axhline(boundary, color="white", lw=2)
    seen = set()
    for x, y, color, label, _seed in points:
        axes[1].scatter(
            x,
            y,
            color=color,
            s=30,
            marker="^" if label == "Oracle WDO" else "o",
            label=label if label not in seen else None,
        )

        seen.add(label)
    axes[1].axvline(0, ls="--", color="#A6AAAD", lw=0.8)
    axes[1].set(xlabel="Early switch advantage", ylabel="Final hard WAR (%)", ylim=(-4, 104))
    axes[1].legend(frameon=False, fontsize=7, loc="center left")
    axes[1].grid(alpha=0.15)
    save(fig, out, "switch_advantages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dynamics(args.out_dir)
    sampling(args.out_dir)
    reward_effects(args.out_dir)
    switch_advantages(args.out_dir)
    print(f"Four figures written to {args.out_dir}")


if __name__ == "__main__":
    main()
