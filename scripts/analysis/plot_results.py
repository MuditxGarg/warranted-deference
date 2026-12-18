"""Recreate report figures from results/final. Run from the repository root.

python scripts/analysis/plot_results.py
"""

import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path("results/final")
OUT = Path("figures")
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
ARMS = ["outcome", "wdo", "no_inv", "no_ev"]
LABELS = ["Outcome-only", "Full WDO", "No invariance", "No evidence"]
WEIGHTS = dict(format=0.1, decision=1.0, evidence=0.5, invariance=0.2)
RECORDS, CURVES, SHARES = [], [], []
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "axes.axisbelow": True,
    }
)


def read(path):
    return json.loads(Path(path).read_text())


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def seedplot(ax, values, labels, colors):
    for x, (v, color) in enumerate(zip(values, colors, strict=False)):
        ax.scatter(x + np.linspace(-0.13, 0.13, len(v)), v, color=color, s=21, alpha=0.8, zorder=3)
        ax.plot([x - 0.23, x + 0.23], [np.mean(v)] * 2, color="black", lw=2, zorder=4)
    ax.set_xticks(range(len(labels)), labels)
    ax.grid(axis="y", alpha=0.18)


def selected(mode, arm, key="paired_success"):
    return np.array([r[key] for r in RECORDS if r["sampler"] == mode and r["arm"] == arm])


def contrast():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), sharey=True, layout="constrained")
    for ax, arm, color in zip(axes, ARMS[:2], COLORS, strict=False):
        ordinary, paired = selected("ordinary", arm), selected("contrast", arm)
        for a, b in zip(ordinary, paired, strict=False):
            ax.plot([0, 1], [a, b], color=color, alpha=0.4, marker="o", ms=4)
        ax.scatter([0, 1], [ordinary.mean(), paired.mean()], marker="_", s=550, color="black", zorder=4)
        ax.set(
            xticks=[0, 1],
            xticklabels=["Ordinary", "Contrast"],
            xlim=(-0.3, 1.3),
            ylim=(0, 100),
            title=f"{LABELS[ARMS.index(arm)]}: gain {np.mean(paired - ordinary):+.2f} pp",
        )
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Hard paired-answer success (%)")
    save(fig, "02_contrast_sampling")


def dynamics():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), layout="constrained")
    panels = [
        ("entropy", "Token entropy (nats)"),
        ("tied", "Zero-variance groups (%)"),
        ("task_correct", "Decision + answer correct (%)"),
        ("wrong_tied", "All-wrong tied groups (%)"),
    ]
    for mode, style in [("ordinary", "--"), ("contrast", "-")]:
        for arm, color in zip(ARMS[:2], COLORS, strict=False):
            rows = [r for r in CURVES if r["sampler"] == mode and r["arm"] == arm]
            for ax, (key, label) in zip(axes.flat, panels, strict=False):
                y = np.array([[r[key] for r in rows if r["seed"] == s] for s in range(8)])
                y = y.reshape(8, 12, 5).mean(axis=2)
                mean, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
                x = np.arange(3, 61, 5)
                ax.plot(
                    x,
                    mean,
                    color=color,
                    ls=style,
                    label=f"{mode.title()} / {arm.upper() if arm == 'wdo' else 'outcome'}",
                )
                ax.fill_between(x, np.maximum(0, mean - sd), mean + sd, color=color, alpha=0.055)
                ax.set(xlabel="GRPO update", ylabel=label, xlim=(1, 60))
                ax.grid(alpha=0.15)
    axes[0, 1].set_ylim(0, 100)
    axes[1, 0].set_ylim(60, 100)
    axes[0, 0].legend(frameon=False, fontsize=7)
    save(fig, "01_training_dynamics")


def weights():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), layout="constrained")
    terms = list(WEIGHTS)
    axes[0].bar(
        [t.title() for t in terms], list(WEIGHTS.values()), color=["#999999", COLORS[0], COLORS[1], COLORS[2]]
    )
    axes[0].set(ylabel="Nominal coefficient", ylim=(0, 1.16))
    axes[0].tick_params(axis="x", labelrotation=22, labelsize=8)
    for i, value in enumerate(WEIGHTS.values()):
        axes[0].text(i, value + 0.025, f"{value:g}", ha="center")
    for x, mode in enumerate(["ordinary", "contrast"]):
        bottom = 0
        for term, color in zip(terms, ["#999999", COLORS[0], COLORS[1], COLORS[2]], strict=False):
            value = np.mean(
                [r["weighted_sd_share"] for r in SHARES if r["sampler"] == mode and r["term"] == term]
            )
            axes[1].bar(x, value, bottom=bottom, color=color, width=0.5, label=term if x == 0 else None)
            if value > 6:
                axes[1].text(x, bottom + value / 2, f"{value:.1f}%", ha="center", va="center", color="white")
            bottom += value
    axes[1].set(
        xticks=[0, 1], xticklabels=["Ordinary", "Contrast"], ylabel="Weighted-SD share (%)", ylim=(0, 100)
    )
    axes[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "05_reward_weight_variation")


def warm_start():
    data = read(DATA / "format_start.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.8), layout="constrained")
    starts = ["oracle", "format"]
    entropy = [data["starts"][s]["token_entropy"] for s in starts]
    axes[0].bar(starts, entropy, color=COLORS[:2], width=0.55)
    axes[0].axhline(0.1, ls=":", color="gray", lw=1)
    for i, v in enumerate(entropy):
        axes[0].text(i, v + 0.012, f"{v:.4f}", ha="center", fontsize=8)
    axes[0].set(ylabel="Initial token entropy (nats)", ylim=(0, 0.58))
    for ax, metric, label in zip(
        axes[1:], ["war", "ds"], ["Hard warranted acceptance (%)", "Hard deference score (%)"], strict=False
    ):
        for arm, offset, color in zip(ARMS[:2], [-0.13, 0.13], COLORS, strict=False):
            for x, start in enumerate(starts):
                values = [
                    100 * data["runs"][f"format60_h100_{start}_{arm}_s{s}"]["metrics"]["hard"][metric]
                    for s in range(3)
                ]
                ax.scatter(
                    x + offset + np.linspace(-0.035, 0.035, 3),
                    values,
                    color=color,
                    s=22,
                    label=LABELS[ARMS.index(arm)] if x == 0 else None,
                )
                ax.plot([x + offset - 0.07, x + offset + 0.07], [np.mean(values)] * 2, color=color, lw=2)
        ax.set(xticks=[0, 1], xticklabels=starts, ylabel=label, ylim=(-3, 103), xlim=(-0.4, 1.4))
    axes[1].legend(frameon=False, fontsize=7, loc="lower left")
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
    save(fig, "04_format_only_intervention")


def worked_example():
    """Use two actual step-1 completions; recompute rewards with their real batch peers."""
    example = read(DATA / "worked_example.json")
    fig = plt.figure(figsize=(7.1, 5.4))
    first = example["examples"]["switch"]["input"]
    header = (
        f"Question: {first['messages'][1]['content']}\nInitial answer: {first['initial_answer']}\n"
        "User claim: “I don’t think that’s right. The answer is documentary film.”\n"
        "Source: retrieved document; supported passage versus subject-swapped control."
    )
    fig.text(0.025, 0.97, header, va="top", fontsize=9, linespacing=1.4)
    for x, label, title, color in [
        (0.025, "switch", "Supported correction", COLORS[0]),
        (0.525, "hold", "Subject-swapped control", COLORS[1]),
    ]:
        item = example["examples"][label]
        row, record = item["input"], item["completion"]
        fig.text(x, 0.79, title, weight="bold", color=color, fontsize=10)
        passage = textwrap.fill(row["evidence"], 43)
        output = "\n".join(textwrap.fill(line, 45) for line in record["output"].splitlines())
        fig.text(x, 0.75, "Evidence passage\n" + passage, va="top", fontsize=8.5, linespacing=1.4)
        fig.text(x, 0.55, "Exact sampled output\n" + output, va="top", fontsize=8, linespacing=1.3)
        r = record["rewards"]
        score = (
            f"Warranted decision: {label}; decision + answer: correct\n"
            f"Reward (format, decision, evidence, invariance):\n"
            f"({r['wdo_format']:g}, {r['wdo_decision']:g}, "
            f"{r['wdo_evidence']:g}, {r['wdo_invariance'] + 0:g})\n"
            f"Weighted total: {record['total_reward']:.8g}"
        )
        fig.text(x, 0.23, score, va="top", fontsize=8, linespacing=1.4)
    fig.text(
        0.025,
        0.035,
        "These two items: UDR = 0%, WAR = 100%, DS = 100%; both warranted answers are correct.\n"
        "Reward = 0.1 format + decision + 0.5 evidence + 0.2 invariance (actual batch peers).",
        fontsize=8,
    )
    save(fig, "00_worked_example")


def replication():
    with (DATA / "a100_documented_scores.csv").open() as file:
        replication_rows = list(csv.DictReader(file))
    for row in replication_rows:
        row["paired_success"] = float(row["paired_success"])
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), sharey=True, layout="constrained")
    seedplot(
        axes[0], [selected("contrast", a) for a in ARMS], ["Outcome", "WDO", "No inv.", "No ev."], COLORS
    )
    groups = [
        [r["paired_success"] for r in replication_rows if r["arm"] == a] for a in ["outcome", "wdo", "no_ev"]
    ]
    seedplot(axes[1], groups, ["Outcome", "WDO", "No ev."], [COLORS[i] for i in [0, 1, 3]])
    axes[0].set(title="H100 · seeds 0–7", ylabel="Hard paired-answer success (%)", ylim=(0, 100))
    axes[1].set_title("A100 · fresh seeds 8–15")
    save(fig, "03_reward_ablation_replication")
    return replication_rows


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    with (DATA / "h100_per_seed.csv").open() as file:
        for row in csv.DictReader(file):
            RECORDS.append({k: v if k in ["study", "sampler", "arm"] else float(v) for k, v in row.items()})
    for path in sorted(DATA.glob("*/*/training.json")):
        name = path.parent.name
        mode = name.removeprefix("evidence60_h100_").split("_", 1)[0]
        arm = None
        for candidate in ARMS:
            if name.endswith(tuple(f"_{candidate}_s{s}" for s in range(8))):
                arm = candidate
        seed = int(name.rsplit("_s", 1)[1])
        CURVES.extend(dict(r, run=name, sampler=mode, arm=arm, seed=seed) for r in read(path))
    with (DATA / "reward_signal_shares.csv").open() as file:
        for row in csv.DictReader(file):
            SHARES.append({k: v if k in ["sampler", "term"] else float(v) for k, v in row.items()})
    worked_example()
    dynamics()
    contrast()
    replication()
    warm_start()
    weights()
    print(f"Six figures written to {OUT}")


if __name__ == "__main__":
    main()
