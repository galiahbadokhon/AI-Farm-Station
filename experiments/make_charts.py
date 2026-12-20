"""Draw the report, slide and poster charts from experiments/outputs.   Owner: Ghala

Usage:  pip install matplotlib
        python -m experiments.run_experiments      (first, to make the CSV files)
        python -m experiments.make_charts
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "outputs"
BLUE, ORANGE, AQUA, SLATE = "#257de0", "#f47230", "#00b894", "#636e72"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": INK,
                     "ytick.color": SOFT, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})


def load(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def grouped_bars(ax, groups, series, number="{:.0f}"):
    """series = [(label, color, values, optional_errs)]"""
    width = 0.8 / len(series)
    for i, item in enumerate(series):
        label, color, values = item[0], item[1], item[2]
        errs = item[3] if len(item) > 3 else None
        x = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        ax.bar(
            x, values, width=width * 0.90, color=color, label=label, zorder=2,
            yerr=errs, capsize=2 if errs else 0,
            error_kw={"elinewidth": 0.9, "ecolor": "#444444", "alpha": 0.75},
        )
        for j, (a, v) in enumerate(zip(x, values)):
            offset = (errs[j] if errs else 0)
            ax.annotate(
                f"{v:.1f}" if 0 < v < 1 else number.format(v),
                (a, v + offset), (0, 2), textcoords="offset points", ha="center", fontsize=7.5,
            )
    ax.set_xticks(range(len(groups)), groups)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def save(fig, name):
    for ending in ("png", "pdf"):
        fig.savefig(RESULTS / f"{name}.{ending}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fault_chart():
    rows = {(r["type"], r["checker"]): r for r in load("fault_detection.csv") if r["size"] == "large"}
    kinds = ["stuck", "out_of_range", "missing", "noisy", "clean"]
    names = ["Stuck", "Out of\nrange", "Missing", "Noisy", "Clean\n(false alarms)"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 3.0), layout="constrained")
    for ax, column, number in ((left, "flagged_pct", "{:.0f}"), (right, "mean_moisture_error", "{:.1f}")):
        grouped_bars(ax, names, [
            ("Bayesian network", BLUE, [float(rows[k, "bayes_net"][column]) for k in kinds]),
            ("Range and stuck-value check", ORANGE, [float(rows[k, "simple_check"][column]) for k in kinds])], number)
    left.set_title("Readings flagged as faulty (%)", loc="left", fontsize=10)
    left.set_ylim(0, 112)
    right.set_title("Mean error of the moisture used (points)", loc="left", fontsize=10)
    right.set_xticks(range(5), names[:4] + ["Clean"])
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    save(fig, "fault_detection")


def agent_chart():
    rows = {(r["scenario"], r["policy"]): r
            for r in load("agent_summary.csv") if r["seeds"] == "100"}
    names = ["normal", "stuck sensor", "noisy sensor", "missing readings", "stuck + budget cut"]
    labels = ["Normal", "Stuck", "Noisy", "Missing", "Stuck +\nbudget cut"]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), layout="constrained")
    grouped_bars(ax, labels, [
        ("Timer", SLATE,
         [float(rows[n, "timer"]["in_range_pct"]) for n in names]),
        ("Threshold", AQUA,
         [float(rows[n, "threshold"]["in_range_pct"]) for n in names]),
        ("Agent + simple check", ORANGE,
         [float(rows[n, "simple_check"]["in_range_pct"]) for n in names]),
        ("Agent + Bayesian net", BLUE,
         [float(rows[n, "bayes_net"]["in_range_pct"]) for n in names]),
    ])
    ax.axhline(90, color=SOFT, linewidth=1.2, dashes=(5, 4), zorder=3)
    ax.annotate("90% target", (4.42, 90), (0, 3), textcoords="offset points",
                ha="right", color=SOFT, fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Planted zone-days in 40-60% (%)")
    ax.set_title("Planted zone-days in range across key scenarios (100 seeds each)", loc="left", fontsize=10)
    fig.legend(loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    save(fig, "agent_in_range")


def water_vs_range_chart():
    """Clean chart for the poster replacing the terminal screenshot (Fig. 4)."""
    rows = {(r["scenario"], r["policy"]): r
            for r in load("agent_summary.csv") if r["seeds"] == "100"}
    names = ["normal", "stuck sensor", "noisy sensor", "missing readings"]
    labels = ["Normal", "Stuck", "Noisy", "Missing"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.7), layout="constrained")
    grouped_bars(left, labels, [
        ("Timer (0.5 L/day)", SLATE, [float(rows[n, "timer"]["water_l"]) for n in names]),
        ("Agent + BN", BLUE, [float(rows[n, "bayes_net"]["water_l"]) for n in names]),
    ], number="{:.1f}")
    left.set_ylim(0, 8.4)
    left.set_title("Weekly water used (L)", loc="left", fontsize=10)

    grouped_bars(right, labels, [
        ("Simple check", ORANGE, [float(rows[n, "simple_check"]["in_range_pct"]) for n in names]),
        ("Agent + BN", BLUE, [float(rows[n, "bayes_net"]["in_range_pct"]) for n in names]),
    ], number="{:.1f}")
    right.set_ylim(0, 112)
    right.set_title("Planted zone-days in range (%)", loc="left", fontsize=10)

    handles, leg_labels = [], []
    for ax in (left, right):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in leg_labels:
                handles.append(h)
                leg_labels.append(l)
    fig.legend(handles, leg_labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    save(fig, "poster_summary")


if __name__ == "__main__":
    fault_chart()
    agent_chart()
    water_vs_range_chart()
    print("Charts saved in", RESULTS)
