# -*- coding: utf-8 -*-
"""Density-dominant phase class vs test error rate (figures + tables).

For each configuration a Gaussian KDE is fitted to each phase-count class of the
training set in the same three-dimensional whitened PCA space used by
``embedding_overlap_pca3.py`` (scaler and PCA fitted on training embeddings
only). Each held-out test sample is assigned to the class with the highest
density at its position; samples whose assigned class differs from the true
label lie in a region dominated by another class.

Outputs
-------
density_dominance/by_system.csv
density_dominance/by_system_phase.csv
density_dominance/by_system_phase_confusion.csv
density_dominance/summary.json
density_dominance/density_dominance_vs_error.png|pdf
png/density_dominance/confusion/<System>_confusion.png|pdf   (three panels)
png/density_dominance/error_share/density_dominance_error_share.png|pdf
"""

from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
OUT = BASE / "density_dominance"
PNG = BASE.parent / "png" / "density_dominance"
CONF_DIR = PNG / "confusion"
SHARE_DIR = PNG / "error_share"
FACTORS = (0.75, 1.0, 1.25)

SYSTEMS = ["Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
           "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al"]
# Phase palette for the error-share figure (colour + darker outline), taken from
# the reference legend figure: #3282BD / #FF992A / #C62823.
CLASSES = [(1, "Single-phase", "#3282BD", "#245E88"),
           (2, "Two-phase", "#FF992A", "#BF7320"),
           (3, "Three-phase", "#C62823", "#8F1D19")]
PRED_ROOT = BASE.parent / "our_dnn_dev" / "1"


def load_predictions(system):
    matches = list(PRED_ROOT.glob(f"{system}*/pred.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one pred.csv for {system}, found {matches}")
    frame = pd.read_csv(matches[0])
    return frame["true"].to_numpy(int), frame["prediction"].to_numpy(int)


def analyse_configuration(system, dev):
    run = json.loads((BASE / f"{system}_result" / dev / "result.json").read_text())
    train = np.asarray(run["train_embedding"], dtype=float)
    y_train = np.asarray(run["train_label"], dtype=int)
    test = np.asarray(run["test_embedding"], dtype=float)
    y_test = np.asarray(run["test_label"], dtype=int)

    true_csv, pred_csv = load_predictions(system)
    if len(true_csv) != len(y_test) or not np.array_equal(true_csv, y_test):
        raise ValueError(f"pred.csv and result.json do not align for {system}")
    correct = pred_csv == y_test

    scaler = StandardScaler().fit(train)
    pca = PCA(n_components=3, whiten=True, svd_solver="full").fit(
        scaler.transform(train))
    z_train = pca.transform(scaler.transform(train))
    z_test = pca.transform(scaler.transform(test))

    # Scott-type scaling for three dimensions, as in label_kde_overlap.py.
    h = len(train) ** (-1 / 7)
    classes = sorted(int(c) for c in np.unique(y_train))

    rows, phase_rows, confusion_rows, sensitivity = [], [], [], {}
    for factor in FACTORS:
        log_density = np.column_stack([
            KernelDensity(bandwidth=h * factor, rtol=1e-5)
            .fit(z_train[y_train == c]).score_samples(z_test)
            for c in classes
        ])
        dominant = np.asarray(classes)[log_density.argmax(axis=1)]
        mismatch = dominant != y_test
        sensitivity[str(factor)] = float(mismatch.mean())
        if factor != 1.0:
            continue

        true_idx = np.array([classes.index(c) for c in y_test])
        own = log_density[np.arange(len(y_test)), true_idx]
        other = log_density.copy()
        other[np.arange(len(y_test)), true_idx] = -np.inf
        margin = own - other.max(axis=1)

        rows.append({
            "test_system": system, "dev_system": dev, "n_test": len(y_test),
            "n_error": int((~correct).sum()),
            "dominance_mismatch_rate": float(mismatch.mean()),
            "mean_log_density_margin": float(margin.mean()),
            "median_log_density_margin": float(np.median(margin)),
        })
        for c in classes:
            mask = y_test == c
            if not mask.any():
                continue
            n = int(mask.sum())
            n_error = int((~correct[mask]).sum())
            n_mismatch = int(mismatch[mask].sum())
            n_mismatch_error = int((mismatch[mask] & ~correct[mask]).sum())
            n_mismatch_correct = int((mismatch[mask] & correct[mask]).sum())
            n_own_error = int((~mismatch[mask] & ~correct[mask]).sum())
            n_own_correct = int((~mismatch[mask] & correct[mask]).sum())
            phase_rows.append({
                "test_system": system, "dev_system": dev, "phase": c,
                "n_test": n, "n_error": n_error,
                "dominance_mismatch_rate": float(n_mismatch / n),
                "error_share_in_other_region": (
                    float(n_mismatch_error / n_error) if n_error else np.nan),
            })
            confusion_rows.append({
                "test_system": system, "dev_system": dev, "phase": c,
                "n_other_region": n_mismatch, "n_own_region": n - n_mismatch,
                "own_region_correct": n_own_correct,
                "own_region_error": n_own_error,
                "other_region_correct": n_mismatch_correct,
                "other_region_error": n_mismatch_error,
            })
    return rows, phase_rows, confusion_rows, sensitivity


def plot_scatter(frame, r_p, p_p, r_s, p_s):
    plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    x = frame["dominance_mismatch_rate"] * 100
    y = frame["error_rate"] * 100
    ax.scatter(x, y, s=46, color="#7B98C3", edgecolor="#3F5A7D",
               linewidth=0.7, zorder=3)
    for _, row in frame.iterrows():
        px, py = row["dominance_mismatch_rate"] * 100, row["error_rate"] * 100
        right_edge = px > x.max() - 3
        ax.annotate(row["test_system"], (px, py),
                    xytext=(-7, 5) if right_edge else (6, 5),
                    textcoords="offset points", fontsize=7.5, color="#333333",
                    ha="right" if right_edge else "left")
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, slope * xs + intercept, color="#C97B3D", linewidth=1.2,
            linestyle="--", zorder=2)
    ax.set_xlim(x.min() - 2, x.max() + 3)
    ax.set_ylim(-1, y.max() + 3)
    ax.set_xlabel("Test samples in a region dominated by another class (%)",
                  fontsize=10.5)
    ax.set_ylabel("Test error rate (%)", fontsize=10.5)
    ax.set_title(f"Local class dominance vs held-out error\n"
                 f"Pearson r = {r_p:+.2f}, Spearman ρ = {r_s:+.2f}",
                 fontsize=11, fontweight="bold")
    # ax.grid(alpha=0.25, linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"density_dominance_vs_error.{ext}", dpi=600,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_figures(confusion):
    plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42})
    cmap = LinearSegmentedColormap.from_list(
        "own", ["#FFFFFF", "#DCE7F2", "#9FBBD9", "#4F7FAE"])
    for system in SYSTEMS:
        sub = confusion[confusion.test_system == system]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5))
        for ax, (phase, label, _, _) in zip(axes, CLASSES):
            row = sub[sub.phase == phase]
            if row.empty:
                ax.axis("off")
                ax.set_title(f"{label} (no test samples)", fontsize=10)
                continue
            r = row.iloc[0]
            matrix = np.array([[r.own_region_correct, r.own_region_error],
                               [r.other_region_correct, r.other_region_error]],
                              dtype=float)
            n = matrix.sum()
            ax.imshow(matrix, cmap=cmap, aspect="auto",
                      vmin=0, vmax=max(matrix.max(), 1))
            for i in range(2):
                for j in range(2):
                    value = int(matrix[i, j])
                    frac = value / n * 100 if n else 0
                    colour = "white" if matrix[i, j] > 0.6 * matrix.max() else "#1A1A1A"
                    ax.text(j, i, f"{value}\n({frac:.1f}%)", ha="center",
                            va="center", fontsize=9.5, color=colour)
            ax.set_xticks([0, 1], ["Correct", "Misclassified"], fontsize=9)
            ax.set_yticks([0, 1], ["Own-class\nregion", "Other-class\nregion"],
                          fontsize=9)
            ax.set_title(f"{label} (n={int(n)})", fontsize=10)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_linewidth(0.8)
        dev = sub.dev_system.iloc[0]
        fig.suptitle(f"Test = {system}   |   Dev = {dev}", fontsize=11,
                     fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        for ext in ("png", "pdf"):
            fig.savefig(CONF_DIR / f"{system}_confusion.{ext}", dpi=500,
                        bbox_inches="tight", facecolor="white")
        plt.close(fig)


def plot_error_share(phase):
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "pdf.fonttype": 42,
    })
    share = (phase.pivot(index="test_system", columns="phase",
                         values="error_share_in_other_region") * 100
             ).reindex(SYSTEMS)
    fig, ax = plt.subplots(figsize=(10.6, 4.4))
    x = np.arange(len(SYSTEMS))
    width = 0.26
    for offset, (cls, label, color, edge) in zip((-width, 0, width), CLASSES):
        values = (share[cls].to_numpy(dtype=float) if cls in share
                  else np.full(len(SYSTEMS), np.nan))
        bars = ax.bar(x + offset, np.nan_to_num(values, nan=0.0), width,
                      label=label, color=color, edgecolor=edge,
                      linewidth=0.7, zorder=3)
        for bar, value in zip(bars, values):
            if np.isnan(value):
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5,
                    f"{value:.0f}", ha="center", va="bottom", fontsize=7.5,
                    color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(SYSTEMS, fontsize=10, fontweight="bold")
    # No blank space at either end: the frame starts and ends on the outer edge
    # of the first and last bar groups (offset width + half a bar).
    ax.set_xlim(x.min() - 1.5 * width, x.max() + 1.5 * width)
    ax.set_xlabel("Held-out test system", fontsize=11, labelpad=6,
                  fontweight="bold")
    ax.set_ylabel("Misclassified samples in another\nclass's region (% of errors)",
                  fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 20))
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")
    # ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    # Full box: show the top and right spines, but without tick marks.
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
    ax.tick_params(top=False, right=False, bottom=True, left=True)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3,
                    frameon=False, fontsize=10, handlelength=1.2,
                    columnspacing=2.0)
    for text in leg.get_texts():
        text.set_fontweight("bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(SHARE_DIR / f"density_dominance_error_share.{ext}", dpi=600,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    for directory in (OUT, CONF_DIR, SHARE_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    chosen = json.loads((BASE / "chosen.json").read_text())
    rows, phase_rows, confusion_rows, sensitivity = [], [], [], {}
    for system, dev in chosen.items():
        r, p, c, s = analyse_configuration(system, dev)
        rows += r
        phase_rows += p
        confusion_rows += c
        sensitivity[system] = s
        print(f"{system} / {dev}: mismatch {r[0]['dominance_mismatch_rate']:.4f}, "
              f"errors {r[0]['n_error']}")

    frame = pd.DataFrame(rows)
    phase = pd.DataFrame(phase_rows)
    confusion = pd.DataFrame(confusion_rows)

    nn = pd.read_csv(BASE / "embedding_overlap_pca3" / "by_system.csv")
    err = pd.read_csv(BASE / "embedding_overlap" / "overlap_by_system.csv")
    frame = frame.merge(
        nn[["system", "conflict_rate"]].rename(
            columns={"system": "test_system", "conflict_rate": "nn_conflict_rate"}),
        on="test_system", how="left")
    frame = frame.merge(
        err[["system", "error_rate"]].rename(columns={"system": "test_system"}),
        on="test_system", how="left")

    valid = frame.dropna(subset=["error_rate"])
    r_p, p_p = pearsonr(valid["dominance_mismatch_rate"], valid["error_rate"])
    r_s, p_s = spearmanr(valid["dominance_mismatch_rate"], valid["error_rate"])

    frame.to_csv(OUT / "by_system.csv", index=False)
    phase.to_csv(OUT / "by_system_phase.csv", index=False)
    confusion.to_csv(OUT / "by_system_phase_confusion.csv", index=False)
    summary = {
        "protocol": {
            "space": "3D whitened PCA; StandardScaler and PCA fitted on training embeddings only",
            "density": "Gaussian KDE per phase-count class fitted on training samples",
            "bandwidth": "n_train ** (-1/7) (Scott-type scaling for 3 dimensions)",
            "assignment": "class with the highest KDE density at the test sample position",
            "prediction": "pred.csv of the same configuration (true labels verified against result.json)",
            "scope": "descriptive density-dominant regions in the projected space; "
                     "not a decision boundary, not Bayes error",
            "configurations": len(frame),
            "n_test_samples": int(frame.n_test.sum()),
        },
        "correlations_with_error_rate": {
            "dominance_mismatch_pearson": [float(r_p), float(p_p)],
            "dominance_mismatch_spearman": [float(r_s), float(p_s)],
        },
        "bandwidth_sensitivity": sensitivity,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + phase.round(3).to_string(index=False))
    print(f"\nPearson r = {r_p:+.3f} (p={p_p:.4f})   Spearman rho = {r_s:+.3f} (p={p_s:.4f})")

    if not args.no_plot:
        plot_scatter(valid, r_p, p_p, r_s, p_s)
        plot_confusion_figures(confusion)
        plot_error_share(phase)
    print("saved", OUT, "and", PNG)


if __name__ == "__main__":
    main()
