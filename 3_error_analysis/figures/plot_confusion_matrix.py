"""Per-system and overall composition of phase-region misclassifications.

Left panel :  heat-map of the mean misclassification share for every held-out
              system, averaged over the three independent runs.
Right panel:  donut chart of the pooled composition over all three runs.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix


BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "our_dnn_dev"
OUTPUT_DIR = BASE_DIR / "png" / "misclassification_patterns"

CLASS_LABELS = [1, 2, 3]
SYSTEMS = [
    "Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
    "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al",
]
PAIR_LABELS = [
    "One vs two",
    "One vs three",
    "Two vs three",
]
PAIR_COLORS = ["#3B6FB6", "#53A58E", "#E07A3F"]


def configure_plot_style() -> None:
    """Apply a consistent publication-style theme."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def pairwise_counts(prediction_file: Path) -> np.ndarray:
    """Bidirectional error counts for the three-phase-region pairs."""
    data = pd.read_csv(prediction_file, usecols=["true", "prediction"])
    matrix = confusion_matrix(data["true"], data["prediction"], labels=CLASS_LABELS)
    # Combine both error directions within each pair of phase regions.
    return np.array(
        [
            matrix[0, 1] + matrix[1, 0],
            matrix[0, 2] + matrix[2, 0],
            matrix[1, 2] + matrix[2, 1],
        ],
        dtype=float,
    )


def collect_counts(run: int) -> dict[str, np.ndarray]:
    """Per-system pair counts for one run, keyed by system name."""
    run_dir = DATA_ROOT / str(run)
    prediction_files = sorted(run_dir.glob("*/pred.csv"))
    if not prediction_files:
        raise FileNotFoundError(f"No pred.csv files were found under {run_dir}")

    counts = {}
    for prediction_file in prediction_files:
        system = re.sub(r"\d+$", "", prediction_file.parent.name)
        counts[system] = counts.get(system, np.zeros(3)) + pairwise_counts(
            prediction_file
        )
    return counts


def donut(ax, counts, total):
    wedges, _, autotexts = ax.pie(
        counts,
        colors=PAIR_COLORS,
        startangle=90,
        counterclock=False,
        radius=0.96,
        autopct="%1.1f%%",
        pctdistance=0.80,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 1.8},
        textprops={"color": "white", "fontsize": 9, "fontweight": "bold"},
    )
    proportions = counts / total * 100
    for wedge, label, proportion in zip(wedges, autotexts, proportions):
        if proportion < 5:  # keep tiny sectors legible
            angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
            label.set_position((1.12 * np.cos(angle), 1.12 * np.sin(angle)))
            label.set_color("#202020")
            label.set_bbox(
                {"boxstyle": "round,pad=0.18", "facecolor": "white",
                 "edgecolor": "none", "alpha": 0.92}
            )
    ax.text(0, 0.06, f"{total:,}", ha="center", va="center",
            fontsize=15, fontweight="bold", color="#202020")
    ax.text(0, -0.12, "errors", ha="center", va="center",
            fontsize=9, color="#666666")
    ax.set_aspect("equal")
    return wedges


def main() -> None:
    configure_plot_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_counts = {run: collect_counts(run) for run in range(1, 4)}

    # Per-system mean share over the three runs (percent of that system's errors).
    # Absolute counts per system, averaged over the three runs.
    share = np.zeros((len(SYSTEMS), 3))
    for i, system in enumerate(SYSTEMS):
        per_run = [run_counts[run][system] for run in range(1, 4)]
        share[i] = np.mean(np.array(per_run, dtype=float), axis=0)

    totals = {run: sum(c.sum() for c in run_counts[run].values())
              for run in range(1, 4)}
    overall = np.sum([run_counts[run][s] for run in range(1, 4)
                      for s in run_counts[run]], axis=0)
    overall_total = int(overall.sum())
    print("run totals:", totals, "pooled:", overall_total)

    fig = plt.figure(figsize=(12.0, 4.8))
    fig.patch.set_facecolor("white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.22)
    ax_map = fig.add_subplot(grid[0, 0])
    ax_pie = fig.add_subplot(grid[0, 1])

    # Left panel column order: one vs two, two vs three, one vs three.
    column_order = [0, 2, 1]
    share_plot = share[:, column_order]
    labels_plot = [PAIR_LABELS[i] for i in column_order]

    cmap = LinearSegmentedColormap.from_list(
        "count", ["#F7FCF0", "#C7E9E0", "#6FB7D6", "#2F6FA8", "#1F3864"]
    )
    vmax = float(np.nanmax(share_plot)) if np.nanmax(share_plot) > 0 else 1.0
    image = ax_map.imshow(share_plot, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
    for i in range(share_plot.shape[0]):
        for j in range(share_plot.shape[1]):
            value = share_plot[i, j]
            ax_map.text(j, i, f"{value:.0f}", ha="center", va="center",
                        fontsize=8.5, color="white" if value > 0.55 * vmax else "#1A1A1A")
    ax_map.set_xticks(range(3), labels_plot, fontsize=8.5)
    ax_map.set_yticks(range(len(SYSTEMS)), SYSTEMS, fontsize=9)
    ax_map.set_ylabel("Held-out test system", fontsize=10)
    ax_map.set_title("(a) Mean number of misclassifications per system", pad=10)
    ax_map.tick_params(length=0)
    for spine in ax_map.spines.values():
        spine.set_linewidth(0.8)

    cbar = fig.colorbar(image, ax=ax_map, orientation="horizontal",
                        fraction=0.055, pad=0.16, aspect=38)
    cbar.set_label("Number of misclassifications (mean of three runs)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    wedges = donut(ax_pie, overall, overall_total)
    ax_pie.set_title("(b) Pooled over three runs", pad=10)

    fig.legend(wedges, [label.replace("\n ", " ") for label in PAIR_LABELS],
               loc="outside lower center", ncol=3, frameon=False, fontsize=9.5,
               handlelength=1.1, columnspacing=1.6)

    png_path = OUTPUT_DIR / "phase_region_misclassification_composition.png"
    pdf_path = OUTPUT_DIR / "phase_region_misclassification_composition.pdf"
    summary_path = OUTPUT_DIR / "phase_region_misclassification_counts.csv"

    fig.savefig(png_path, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    table = pd.DataFrame(share_plot, index=SYSTEMS,
                         columns=[l.replace("\n ", " ") for l in labels_plot])
    table.index.name = "Test system"
    table.to_csv(summary_path, float_format="%.1f")
    print(table.round(1).to_string())
    print("pooled counts:", dict(zip([l.replace('\n ', ' ') for l in PAIR_LABELS],
                                     overall.astype(int))))
    print(f"\nSaved PNG: {png_path}")


if __name__ == "__main__":
    main()
