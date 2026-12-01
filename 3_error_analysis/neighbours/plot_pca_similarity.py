# -*- coding: utf-8 -*-
"""PCA of the last-layer embeddings for the two within-system experiments.

Same visual language as ``baseline DNN/plot_embedding_pca.py``: 2-D PCA of the
standardised 64-D embedding, coloured by phase-count class, misclassified samples
as black crosses, no tick labels, legend in the lower-right corner.

Left panel  (a) ``within_system_runs``        model trained on 80 %,
                                              PCA of the 266 held-out samples
Right panel (b) ``within_system_runs_notest`` model trained on 100 %,
                                              PCA of all 1,326 samples

Outputs (``pca_similarity/<seed>/<System>.png``), 600 dpi.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RUNS_TEST = HERE / "within_system_runs"
RUNS_NOTEST = HERE / "within_system_runs_notest"
OUT = HERE / "pca_similarity"

SYSTEMS = ["Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
           "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al"]
SEEDS = [42]

PHASE_COLORS = {1: "#3282BD", 2: "#FF992A", 3: "#C62823"}

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False


def pca2(z: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(z)
    return PCA(n_components=2).fit_transform(scaler.transform(z))


def panel(ax, z, y, pred, title):
    xy = pca2(z)
    for cls in sorted(np.unique(y)):
        mask = y == cls
        ax.scatter(xy[mask, 0], xy[mask, 1], s=14,
                   color=PHASE_COLORS.get(int(cls) + 1, "#B0B0B0"),
                   edgecolors="none", zorder=2,
                   label=f"phase-count class={int(cls) + 1}")
    mis = pred != y
    if mis.any():
        ax.scatter(xy[mis, 0], xy[mis, 1], s=22, marker="x", color="black",
                   linewidths=0.9, zorder=10, alpha=1, label="Misclassified")
    ax.set_xlabel("PCA1", fontsize=16)
    ax.set_ylabel("PCA2", fontsize=16)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.tick_params(labelbottom=False, labelleft=False)
    ax.legend(fontsize=14, loc="lower right")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="*", default=SYSTEMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    for seed in args.seeds:
        out_dir = args.out / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)

        for system in args.systems:
            test_npz = RUNS_TEST / system / f"seed_{seed}" / "embeddings.npz"
            none_npz = RUNS_NOTEST / system / f"seed_{seed}" / "embeddings.npz"
            if not test_npz.exists() or not none_npz.exists():
                print(f"[skip] {system} seed {seed}")
                continue

            a = np.load(test_npz)
            b = np.load(none_npz)
            y_test = a["y_test"].astype(int)
            pred_test = a["prediction"].astype(int)
            y_all = b["y_train"].astype(int)
            pred_all = b["prediction"].astype(int)

            fig, axes = plt.subplots(1, 2, figsize=(16, 7))
            panel(axes[0], a["z_test"], y_test, pred_test,
                  f"(a) with test  |  held-out (n={len(y_test)}, "
                  f"errors={int((pred_test != y_test).sum())})\n"
                  f"Test={system}  |  Embedding PCA colored by phase-count class")
            panel(axes[1], b["z_train"], y_all, pred_all,
                  f"(b) no test  |  in-sample (n={len(y_all)}, "
                  f"errors={int((pred_all != y_all).sum())})\n"
                  f"Train={system}  |  Embedding PCA colored by phase-count class")

            fig.tight_layout()
            path = out_dir / f"{system}.png"
            fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"[ok] {system} seed {seed} -> {path.name}")

    print("saved to", args.out)


if __name__ == "__main__":
    main()
