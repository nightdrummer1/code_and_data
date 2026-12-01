# -*- coding: utf-8 -*-
"""Assemble the tables and figures of the current discussion into one folder.

Reads the outputs of
    error_in_other_region.py        results/error_other_region_embedding/
    neighbour_stats.py              results/neighbour_analysis/
    compare_neighbour_stats.py      results/neighbour_comparison/
    own_region_error_neighbours.py  results/own_region_errors/

and writes to ``discussion_summary/``:
    tables/  T1..T6 csv files
    figures/ F1..F4 png + pdf
    README.md summary of the numbers
"""

from __future__ import annotations

import json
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
RES = HERE / "results"
OUT = HERE / "discussion_summary"
TAB = OUT / "tables"
FIG = OUT / "figures"

BLUE, ORANGE, GREY = "#2878B5", "#F2A93B", "#8C8C8C"
MODE_LABEL = {"with_test": "with test (80 %)",
              "no_test_all": "no test, pool = all",
              "no_test_train80": "no test, pool = 80 %"}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def build_tables() -> dict[str, pd.DataFrame]:
    tab = {}

    region = load_json(RES / "error_other_region_embedding" / "summary.json")
    tab["T1_region_summary"] = pd.DataFrame([
        {"item": "test samples", "value": region["n_test_total"]},
        {"item": "errors", "value": region["n_error_total"]},
        {"item": "errors in other-class region",
         "value": round(region["error_share_in_other_region_pooled"] * 100, 1)},
        {"item": "errors in own region",
         "value": round((1 - region["error_share_in_other_region_pooled"]) * 100, 1)},
        {"item": "points in own region", "value": region["n_points_own_region"]},
        {"item": "points in other region", "value": region["n_points_other_region"]},
        {"item": "error rate, own region (%)",
         "value": round(region["error_rate_own_region"] * 100, 1)},
        {"item": "error rate, other region (%)",
         "value": round(region["error_rate_other_region"] * 100, 1)},
        {"item": "error rate, all (%)",
         "value": round(region["overall_error_rate"] * 100, 1)},
    ])

    by_phase = pd.read_csv(RES / "error_other_region_embedding" / "by_phase.csv",
                           encoding="utf-8-sig")
    phase = (by_phase.groupby("phase")
             .agg(n_errors=("n_error", "sum"),
                  n_in_other=("n_error_in_other_region", "sum")))
    phase["share_in_other (%)"] = (phase["n_in_other"] / phase["n_errors"] * 100).round(1)
    phase["share_of_all_errors (%)"] = (phase["n_errors"] / phase["n_errors"].sum() * 100).round(1)
    phase = phase.reset_index().rename(columns={"phase": "class"})
    phase["class"] = phase["class"].map({1: "single-phase", 2: "two-phase",
                                         3: "three-phase"})
    tab["T2_per_phase"] = phase

    by_run = pd.read_csv(RES / "error_other_region_embedding" / "by_system_seed.csv",
                         encoding="utf-8-sig")
    sys_tab = (by_run.groupby("system")
               .agg(n_errors=("n_error", "sum"),
                    n_in_other=("n_error_in_other_region", "sum")))
    sys_tab["share_in_other (%)"] = (sys_tab["n_in_other"] / sys_tab["n_errors"] * 100).round(1)
    seed_std = by_run.groupby("system")["error_share_in_other_region"].std().round(3)
    sys_tab["sd_over_seeds"] = seed_std
    sys_tab = sys_tab.sort_values("share_in_other (%)", ascending=False)
    tab["T3_per_system"] = sys_tab.reset_index()

    neigh = load_json(RES / "neighbour_analysis" / "summary.json")
    tab["T4_neighbours_by_mode"] = pd.DataFrame([
        {"mode": MODE_LABEL[m],
         "n_errors": v["n_errors"],
         "mean_cos": round(v["mean_cos"], 4),
         "mean_distance": round(v["mean_distance"], 4),
         "same_class_neighbours": round(v["mean_same_class_neighbours"], 2)}
        for m, v in neigh["by_mode"].items()
    ])

    comp = load_json(RES / "neighbour_comparison" / "compare_summary.json")["targets"]
    rows = []
    keys = ["n_matched_errors", "mean_intersection_out_of_10", "median_intersection",
            "mean_jaccard", "share_with_ge5_shared", "share_with_zero_shared",
            "mean_abs_d_cos", "mean_d_dist", "mean_abs_d_dist",
            "pearson_cos_shared", "pearson_dist_shared"]
    for key in keys:
        rows.append({"metric": key,
                     "vs all-pool": round(comp["no_test_all"][key], 4),
                     "vs 80%-pool": round(comp["no_test_train80"][key], 4)})
    tab["T5_neighbour_comparison"] = pd.DataFrame(rows)

    own = load_json(RES / "own_region_errors" / "summary.json")
    subset_keys = ["own_region_correct_no_test", "own_region_wrong_no_test",
                   "all_correct_no_test", "own_region", "other_region"]
    rows = []
    for key in subset_keys:
        row = {"subset": key}
        for mode in ("with_test", "no_test_all", "no_test_train80"):
            d = own["modes"][mode].get(key)
            row[f"n ({mode})"] = d["n_errors"] if d else 0
            row[f"dist ({mode})"] = round(d["mean_distance"], 3) if d else np.nan
        rows.append(row)
    tab["T6_own_region_split"] = pd.DataFrame(rows)
    return tab


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def figure_by_system(by_run: pd.DataFrame) -> None:
    sys_tab = (by_run.groupby("system")
               .agg(n_error=("n_error", "sum"),
                    n_other=("n_error_in_other_region", "sum")))
    sys_tab["share"] = sys_tab["n_other"] / sys_tab["n_error"]
    sys_tab = sys_tab.sort_values("share", ascending=False)
    overall = by_run["n_error_in_other_region"].sum() / by_run["n_error"].sum()

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(sys_tab))
    ax.bar(x, sys_tab["share"], color=BLUE, width=0.68, edgecolor="white")
    for xi, (name, row) in zip(x, sys_tab.iterrows()):
        if not np.isfinite(row["share"]):
            ax.text(xi, 0.03, "no errors", ha="center", va="bottom",
                    fontsize=8, rotation=90, color=GREY)
            continue
        ax.text(xi, row["share"] + 0.02, f"{row['share']:.2f}",
                ha="center", va="bottom", fontsize=9)
        ax.text(xi, 0.02, f"{int(row['n_other'])}/{int(row['n_error'])}",
                ha="center", va="bottom", fontsize=7.5, rotation=90, color="white")
    ax.axhline(overall, color=ORANGE, lw=1.4, ls="--")
    ax.text(len(x) - 0.4, overall + 0.02, f"overall {overall:.2f}",
            ha="right", va="bottom", fontsize=9, color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(sys_tab.index, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Share of errors in a region\ndominated by another class")
    ax.set_ylim(0, 1.05)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "F1_error_share_by_system.png", dpi=400, facecolor="white")
    fig.savefig(FIG / "F1_error_share_by_system.pdf", facecolor="white")
    plt.close(fig)


def figure_overall(region: dict) -> None:
    n_err = region["n_error_total"]
    n_other = int(round(region["error_share_in_other_region_pooled"] * n_err))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2),
                             gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax = axes[0]
    ax.bar([0], [n_other], color=BLUE, width=0.42, edgecolor="white")
    ax.bar([0], [n_err - n_other], bottom=[n_other], color=ORANGE,
           width=0.42, edgecolor="white")
    ax.text(0, n_other / 2, f"other class\n{n_other}\n({region['error_share_in_other_region_pooled']*100:.1f}%)",
            ha="center", va="center", color="white", fontsize=9)
    ax.text(0, n_other + (n_err - n_other) / 2,
            f"own region\n{n_err - n_other}\n({(1-region['error_share_in_other_region_pooled'])*100:.1f}%)",
            ha="center", va="center", color="white", fontsize=9)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(0, n_err * 1.06)
    ax.set_xticks([])
    ax.set_ylabel(f"Misclassified test compositions (n = {n_err})")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("(a) Where the errors are", fontsize=11)

    ax = axes[1]
    vals = [region["error_rate_own_region"] * 100, region["error_rate_other_region"] * 100]
    ax.bar([0, 1], vals, color=[ORANGE, BLUE], width=0.55, edgecolor="white")
    for xi, v in zip([0, 1], vals):
        ax.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=11)
    ax.axhline(region["overall_error_rate"] * 100, color=GREY, lw=1.2, ls=":")
    ax.text(1.48, region["overall_error_rate"] * 100 + 1.5,
            f"all {region['overall_error_rate']*100:.1f}%", ha="right",
            va="bottom", fontsize=8.5, color=GREY)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["own region", "other-class region"], fontsize=10)
    ax.set_ylabel("Error rate (%)")
    ax.set_ylim(0, 62)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("(b) Error rate by region", fontsize=11)

    fig.tight_layout()
    fig.savefig(FIG / "F2_region_overview.png", dpi=400, facecolor="white")
    fig.savefig(FIG / "F2_region_overview.pdf", facecolor="white")
    plt.close(fig)


def figure_own_region(own: dict) -> None:
    modes = ["with_test", "no_test_all", "no_test_train80"]
    correct = [own["modes"][m]["own_region_correct_no_test"]["mean_distance"] for m in modes]
    wrong = [own["modes"][m]["own_region_wrong_no_test"]["mean_distance"] for m in modes]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(modes))
    w = 0.36
    ax.bar(x - w / 2, correct, width=w, color=BLUE, edgecolor="white",
           label="error fixed by the 100 % model (n = 79)")
    ax.bar(x + w / 2, wrong, width=w, color=ORANGE, edgecolor="white",
           label="error in both models (n = 46)")
    for xi, a, b in zip(x, correct, wrong):
        ax.text(xi - w / 2, a + 0.02, f"{a:.2f}", ha="center", va="bottom", fontsize=9)
        ax.text(xi + w / 2, b + 0.02, f"{b:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABEL[m] for m in modes], fontsize=9)
    ax.set_ylabel("Mean distance to the 10\nnearest training samples")
    ax.set_ylim(0, max(correct + wrong) * 1.25)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "F3_own_region_distances.png", dpi=400, facecolor="white")
    fig.savefig(FIG / "F3_own_region_distances.pdf", facecolor="white")
    plt.close(fig)


def figure_intersection() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.38
    for i, (target, label, color) in enumerate((
            ("no_test_all", "pool = all samples", ORANGE),
            ("no_test_train80", "pool = 80 % (strict)", BLUE))):
        by_error = pd.read_csv(RES / "neighbour_comparison"
                               / f"compare_by_error_{target}.csv",
                               encoding="utf-8-sig")
        counts = by_error["n_common_neighbours"].value_counts().reindex(range(11), fill_value=0)
        ax.bar(np.arange(11) + (i - 0.5) * width, counts, width=width,
               color=color, label=label, edgecolor="white")
    ax.set_xticks(range(11))
    ax.set_xlabel("Number of shared neighbours (out of 10)")
    ax.set_ylabel("Number of error samples")
    ax.legend(fontsize=9, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "F4_shared_neighbours.png", dpi=400, facecolor="white")
    fig.savefig(FIG / "F4_shared_neighbours.pdf", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    tables = build_tables()
    for name, frame in tables.items():
        frame.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")

    region = load_json(RES / "error_other_region_embedding" / "summary.json")
    by_run = pd.read_csv(RES / "error_other_region_embedding" / "by_system_seed.csv",
                         encoding="utf-8-sig")
    own = load_json(RES / "own_region_errors" / "summary.json")
    comp = load_json(RES / "neighbour_comparison" / "compare_summary.json")["targets"]

    figure_by_system(by_run)
    figure_overall(region)
    figure_own_region(own)
    figure_intersection()

    readme = f"""# Discussion summary (embedding-space analysis)

Generated from the scripts in this folder; all numbers below are reproduced in
`tables/` (csv) and `figures/` (png + pdf).

## 1. Where the held-out errors lie

* {region['n_test_total']} held-out samples, {region['n_error_total']} errors
  ({region['overall_error_rate']*100:.1f} %).
* {region['error_share_in_other_region_pooled']*100:.1f} % of the errors lie in a
  region dominated by another phase-count class (Gaussian KDE dominance in the
  3-D whitened PCA of the last-layer embedding).
* error rate: {region['error_rate_own_region']*100:.1f} % inside the own region
  (n = {region['n_points_own_region']}) vs {region['error_rate_other_region']*100:.1f} %
  in other regions (n = {region['n_points_other_region']}).
* per class: single {tables['T2_per_phase'].iloc[0]['share_in_other (%)']:.1f} %,
  two-phase {tables['T2_per_phase'].iloc[1]['share_in_other (%)']:.1f} %,
  three-phase {tables['T2_per_phase'].iloc[2]['share_in_other (%)']:.1f} %.

## 2. Neighbour structure of the errors (k = 10)

| mode | mean cos | mean distance | same-class neighbours |
|---|---|---|---|
| with test (80 %) | {tables['T4_neighbours_by_mode'].iloc[0]['mean_cos']} | {tables['T4_neighbours_by_mode'].iloc[0]['mean_distance']} | {tables['T4_neighbours_by_mode'].iloc[0]['same_class_neighbours']} |
| no test, pool = all | {tables['T4_neighbours_by_mode'].iloc[1]['mean_cos']} | {tables['T4_neighbours_by_mode'].iloc[1]['mean_distance']} | {tables['T4_neighbours_by_mode'].iloc[1]['same_class_neighbours']} |
| no test, pool = 80 % | {tables['T4_neighbours_by_mode'].iloc[2]['mean_cos']} | {tables['T4_neighbours_by_mode'].iloc[2]['mean_distance']} | {tables['T4_neighbours_by_mode'].iloc[2]['same_class_neighbours']} |

Cosine is saturated (~0.99) in the 64-D ReLU space; the Euclidean distance is the
more informative quantity.

## 3. Same error, two models

Matching the {comp['no_test_all']['n_matched_errors']} held-out errors sample by sample:

| metric | vs all-pool | vs 80 %-pool (strict) |
|---|---|---|
| shared neighbours (of 10) | {comp['no_test_all']['mean_intersection_out_of_10']:.2f} | {comp['no_test_train80']['mean_intersection_out_of_10']:.2f} |
| Jaccard | {comp['no_test_all']['mean_jaccard']:.3f} | {comp['no_test_train80']['mean_jaccard']:.3f} |
| Pearson, distance | {comp['no_test_all']['pearson_dist_shared']:.3f} | {comp['no_test_train80']['pearson_dist_shared']:.3f} |
| Pearson, cos | {comp['no_test_all']['pearson_cos_shared']:.3f} | {comp['no_test_train80']['pearson_cos_shared']:.3f} |

Aligning the neighbour pool raises the shared-neighbour count from
{comp['no_test_all']['mean_intersection_out_of_10']:.2f} to
{comp['no_test_train80']['mean_intersection_out_of_10']:.2f}, so most of the
apparent change comes from the pool, not from the representation.

## 4. Errors inside their own region

{own['n_own_region']} of the {own['n_errors_total']} errors sit inside the region of
their true class. Among them {own['n_own_region_correct_no_test']} are predicted
correctly by the 100 %-trained model and
{own['n_own_region'] - own['n_own_region_correct_no_test']} remain wrong.

* errors fixed by the 100 % model: mean distance
  {own['modes']['with_test']['own_region_correct_no_test']['mean_distance']:.3f}
* errors wrong in both models: mean distance
  {own['modes']['with_test']['own_region_wrong_no_test']['mean_distance']:.3f}

The fixed errors sit farther from the training samples: coverage-limited errors
rather than boundary/overlap errors.

## Files

| table | content |
|---|---|
| T1_region_summary | overall counts and error rates |
| T2_per_phase | errors per phase-count class |
| T3_per_system | errors per ternary system |
| T4_neighbours_by_mode | neighbour statistics of the three modes |
| T5_neighbour_comparison | intersection of neighbour sets, both pools |
| T6_own_region_split | own-region errors split by no-test correctness |

| figure | content |
|---|---|
| F1_error_share_by_system | share of errors in other regions, per system |
| F2_region_overview | (a) error split, (b) error rate by region |
| F3_own_region_distances | mean neighbour distance, fixed vs persistent errors |
| F4_shared_neighbours | distribution of shared neighbours, both pools |
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print("tables:", sorted(tables))
    print("figures: F1..F4")
    print("saved to", OUT)


if __name__ == "__main__":
    main()
