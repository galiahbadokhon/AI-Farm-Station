"""Draw the report and poster charts from experiments/outputs.       Owner: Ghala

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
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": INK,
                     "ytick.color": SOFT, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})


def load(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def grouped_bars(ax, groups, series, number="{:.0f}"):
    """series = [(label, color, values)]"""
    width = 0.8 / len(series)
    for i, (label, color, values) in enumerate(series):
        x = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        ax.bar(x, values, width=width * 0.92, color=color, label=label, zorder=2)
        for a, v in zip(x, values):
            ax.annotate(f"{v:.1f}" if 0 < v < 1 else number.format(v), (a, v), (0, 2), textcoords="offset points", ha="center", fontsize=8)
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
    rows = {(r["scenario"], r["policy"]): float(r["in_range_pct"])
            for r in load("agent_summary.csv") if r["seeds"] == "100"}
    names = ["stuck sensor", "noisy sensor", "missing readings"]
    fig, ax = plt.subplots(figsize=(5.6, 3.1), layout="constrained")
    grouped_bars(ax, ["Stuck sensor", "Noisy sensor", "Missing readings"], [
        ("Agent + Bayesian network", BLUE, [rows[n, "bayes_net"] for n in names]),
        ("Agent + simple check", ORANGE, [rows[n, "simple_check"] for n in names]),
        ("Threshold rule", AQUA, [rows[n, "threshold"] for n in names])])
    best = rows["stuck sensor", "oracle"]                    # the oracle never uses the sensor
    ax.axhline(best, color=SOFT, linewidth=1.5, dashes=(6, 4), zorder=3)
    ax.annotate(f"True moisture known: {best:.0f}", (2.42, best), (0, 3), textcoords="offset points",
                ha="right", color=SOFT, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_title("Zone-days with moisture in range (%)", loc="left", fontsize=10)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    save(fig, "agent_in_range")


if __name__ == "__main__":
    fault_chart()
    agent_chart()
    print("Charts saved in", RESULTS)
