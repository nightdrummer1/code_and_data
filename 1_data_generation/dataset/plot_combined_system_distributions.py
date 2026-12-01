"""Plot paginated stacked histograms, coloured by ternary system."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "Times New Roman",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
})

OUR_FEATURES = [
    # "GSmagmom range", "GSmagmom mean", "GSmagmom avg_dev",
    # "GSvolume_pa range", "GSvolume_pa mean", "GSvolume_pa avg_dev",
    # "MendeleevNumber range", "MendeleevNumber mean", "MendeleevNumber avg_dev",
    # "NdValence range", "NdValence mean", "NdValence avg_dev",
    # "NdUnfilled range", "NdUnfilled mean", "NdUnfilled avg_dev",
    # "NsValence range", "NsValence mean", "NsValence avg_dev",
    # "NsUnfilled range", "NsUnfilled mean", "NsUnfilled avg_dev",
    # "SpaceGroupNumber range", "SpaceGroupNumber mean", "SpaceGroupNumber avg_dev",
    # "Column range", "Column mean", "Column avg_dev",
    # "Row range", "Row mean", "Row avg_dev",
    # "Electronegativity range", "Electronegativity mean", "Electronegativity avg_dev",
    # "Cp_mean", "Cp_avgdev", "H_mean", "H_avgdev", "S_mean", "S_avgdev",
    "G binary", "Label binary", "G_BCC",
]

DEFFRENNES_FEATURES = [
    "Number mean", "Number avg_dev", "MendeleevNumber mean",
    "MendeleevNumber avg_dev", "AtomicWeight mean", "AtomicWeight avg_dev",
    "MeltingT mean", "MeltingT avg_dev", "Column mean", "Column avg_dev",
    "Row mean", "Row avg_dev", "CovalentRadius mean", "CovalentRadius avg_dev",
    "Electronegativity mean", "Electronegativity avg_dev", "NsValence mean",
    "NsValence avg_dev", "NpValence mean", "NpValence avg_dev",
    "NdValence mean", "NdValence avg_dev", "NValence mean", "NValence avg_dev",
    "NsUnfilled mean", "NsUnfilled avg_dev", "NpUnfilled mean",
    "NpUnfilled avg_dev", "NUnfilled mean", "NUnfilled avg_dev",
    "GSvolume_pa mean", "GSvolume_pa avg_dev", "S mean", "S avg_dev",
    "HeatCont mean", "HeatCont avg_dev", "Sfus mean", "Sfus avg_dev",
    "Hfus mean", "Hfus avg_dev", "Cp mean", "Cp avg_dev", "Gex Liq",
    "G binary", "Label binary",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, default=18)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--density", action="store_true",
                        help="Normalise every bin to show its system composition.")
    parser.add_argument("--output-dir", type=Path,
                        default=BASE / "combined_system_distributions")
    return parser.parse_args()


def system_palette(n):
    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    return [cmap(i) for i in range(n)]


def finite_values(df, feature, system):
    values = pd.to_numeric(
        df.loc[df["ternary_system"] == system, feature], errors="coerce"
    ).to_numpy(float)
    return values[np.isfinite(values)]


def shared_edges(series, bins):
    values = pd.to_numeric(series, errors="coerce").to_numpy(float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.linspace(0, 1, bins + 1)
    low, high = values.min(), values.max()
    if np.isclose(low, high):
        pad = max(abs(low) * 0.05, 0.5)
        return np.linspace(low - pad, high + pad, bins + 1)
    return np.histogram_bin_edges(values, bins=bins)


def draw_feature(ax, df, feature, systems, colors, bins, density):
    edges = shared_edges(df[feature], bins)
    counts = np.vstack([
        np.histogram(finite_values(df, feature, system), bins=edges)[0]
        for system in systems
    ]).astype(float)
    if density:
        totals = counts.sum(axis=0, keepdims=True)
        counts = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0) * 100

    left = edges[:-1]
    widths = np.diff(edges)
    bottom = np.zeros(len(left))
    for system, color, values in zip(systems, colors, counts):
        ax.bar(left, values, width=widths, bottom=bottom, align="edge",
               color=color, edgecolor="white", linewidth=0.25, label=system)
        bottom += values

    ax.set_title(feature, fontsize=10, pad=5)
    ax.set_ylabel("System composition (%)" if density else "Count", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(axis="y", color="#B8B8B8", linewidth=0.45, alpha=0.45)
    ax.set_axisbelow(True)


def plot_dataset(path, features, display_name, output_dir, args):
    df = pd.read_csv(path)
    features = [f for f in features if f in df and pd.api.types.is_numeric_dtype(df[f])]
    systems = sorted(df["ternary_system"].dropna().astype(str).unique())
    colors = system_palette(len(systems))
    per_page = args.columns * args.rows
    pages = math.ceil(len(features) / per_page)
    output_dir.mkdir(parents=True, exist_ok=True)

    for page in range(pages):
        subset = features[page * per_page:(page + 1) * per_page]
        fig, axes = plt.subplots(args.rows, args.columns,
                                 figsize=(5.0 * args.columns, 3.7 * args.rows),
                                 squeeze=False)
        for ax, feature in zip(axes.flat, subset):
            draw_feature(ax, df, feature, systems, colors, args.bins, args.density)
        for ax in axes.flat[len(subset):]:
            ax.remove()

        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none")
                   for c in colors]
        fig.legend(handles, systems, loc="lower center", ncol=5, frameon=False,
                   fontsize=9, bbox_to_anchor=(0.5, 0.012))
        mode = "bin composition" if args.density else "sample count"
        fig.suptitle(
            f"feature distributions by ternary system ({mode})",
            fontsize=16, y=0.995,
        )
        fig.subplots_adjust(left=0.06, right=0.985, top=0.955, bottom=0.09,
                            hspace=0.34, wspace=0.25)
        suffix = "composition" if args.density else "count"
        output = output_dir / f"{path.stem}_{suffix}_page_{page + 1:02d}.png"
        fig.savefig(output, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved: {output.resolve()}")


def main():
    args = parse_args()
    datasets = [
        (BASE / "our.csv", OUR_FEATURES, "This work"),
        (BASE / "deffrennes.csv", DEFFRENNES_FEATURES, "Deffrennes"),
    ]
    for path, features, name in datasets:
        plot_dataset(path, features, name, args.output_dir, args)


if __name__ == "__main__":
    main()
