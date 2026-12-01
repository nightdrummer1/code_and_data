# -*- coding: utf-8 -*-
"""Figures for the error-in-other-region analysis (per system + overall).

Reads ``results/error_other_region_embedding/{by_system_seed.csv, by_phase.csv}``
and writes two figures (PNG + PDF) into ``results/error_other_region_embedding/figures``.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "error_other_region_embedding"
OUT = RES / "figures"

BLUE, ORANGE = "#2878B5", "#F2A93B"
GREY = "#8C8C8C"

runs = pd.read_csv(RES / "by_system_seed.csv")
phases = pd.read_csv(RES / "by_phase.csv")

# pooled per-system share
per_system = (runs.groupby("system")
              .agg(n_error=("n_error", "sum"),
                   n_other=("n_error_in_other_region", "sum")) )
per_system["share"] = per_system["n_other"] / per_system["n_error"]
per_system = per_system.sort_values("share", ascending=False)

overall_share = runs["n_error_in_other_region"].sum() / runs["n_error"].sum()
n_err = int(runs["n_error"].sum())
n_err_other = int(runs["n_error_in_other_region"].sum())

n_own_points = int((runs["n_test"] - runs["n_other_region"]).sum())
n_other_points = int(runs["n_other_region"].sum())
rate_own = runs["n_error_in_own_region"].sum() / n_own_points
rate_other = n_err_other / n_other_points
rate_all = n_err / runs["n_test"].sum()

OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- figure 1
def figure_by_system() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(per_system))
    bars = ax.bar(x, per_system["share"], color=BLUE, width=0.68,
                  edgecolor="white", linewidth=0.8)
    for xi, (name, row) in zip(x, per_system.iterrows()):
        if not np.isfinite(row["share"]):
            ax.text(xi, 0.03, "no errors", ha="center", va="bottom",
                    fontsize=8, rotation=90, color=GREY)
            continue
        ax.text(xi, row["share"] + 0.02, f"{row['share']:.2f}",
                ha="center", va="bottom", fontsize=9)
        ax.text(xi, 0.02, f"{int(row['n_other'])}/{int(row['n_error'])}",
                ha="center", va="bottom", fontsize=7.5, rotation=90,
                color="white")
    ax.axhline(overall_share, color=ORANGE, lw=1.4, ls="--", zorder=0)
    ax.text(len(x) - 0.4, overall_share + 0.02, f"overall {overall_share:.2f}",
            ha="right", va="bottom", fontsize=9, color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(per_system.index, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Share of errors in a region\ndominated by another class")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "error_other_region_by_system.png", dpi=400,
                facecolor="white")
    fig.savefig(OUT / "error_other_region_by_system.pdf", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def figure_overall() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2),
                             gridspec_kw={"width_ratios": [1.0, 1.35]})

    # (a) composition of the errors
    ax = axes[0]
    ax.bar([0], [n_err_other], color=BLUE, width=0.42, edgecolor="white")
    ax.bar([0], [n_err - n_err_other], bottom=[n_err_other], color=ORANGE,
           width=0.42, edgecolor="white")
    ax.text(0, n_err_other / 2, f"other class\n{n_err_other} "
            f"({overall_share * 100:.1f}%)", ha="center", va="center",
            color="white", fontsize=9.5)
    ax.text(0, n_err_other + (n_err - n_err_other) / 2,
            f"own region\n{n_err - n_err_other} "
            f"({(1 - overall_share) * 100:.1f}%)",
            ha="center", va="center", color="white", fontsize=9.5)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(0, n_err * 1.06)
    ax.set_xticks([])
    ax.set_ylabel(f"Misclassified test compositions (n = {n_err})")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("(a) Where the errors are", fontsize=11)

    # (b) error rate in each kind of region
    ax = axes[1]
    xs = [0, 1]
    vals = [rate_own * 100, rate_other * 100]
    bars = ax.bar(xs, vals, color=[ORANGE, BLUE], width=0.55,
                  edgecolor="white")
    for xi, v, n in zip(xs, vals, (n_own_points, n_other_points)):
        ax.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=11)
        ax.text(xi, -6.5, f"n = {n}", ha="center", va="top", fontsize=8.5,
                color=GREY)
    ax.axhline(rate_all * 100, color=GREY, lw=1.2, ls=":")
    ax.text(1.48, rate_all * 100 + 1.5, f"all {rate_all * 100:.1f}%",
            ha="right", va="bottom", fontsize=8.5, color=GREY)
    ax.set_xticks(xs)
    ax.set_xticklabels(["own region", "other-class region"], fontsize=10)
    ax.set_ylabel("Error rate (%)")
    ax.set_ylim(0, 62)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("(b) Error rate by region", fontsize=11)

    fig.tight_layout()
    fig.savefig(OUT / "error_other_region_overall.png", dpi=400,
                facecolor="white")
    fig.savefig(OUT / "error_other_region_overall.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    figure_by_system()
    figure_overall()
    print("saved to", OUT)
    print(f"pooled share = {overall_share:.4f} | errors = {n_err} "
          f"({n_err_other} in other region)")
    print(f"error rate: own {rate_own:.4f} (n={n_own_points}) | "
          f"other {rate_other:.4f} (n={n_other_points}) | all {rate_all:.4f}")
