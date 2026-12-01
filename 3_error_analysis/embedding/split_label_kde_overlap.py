"""Compute train/validation/test phase-label KDE overlap for the ten selected runs.

The scaler, PCA projection and KDE bandwidth are fitted only on the training
embeddings of each run. Validation and test embeddings are transformed with the
same objects. The training values are reused from the existing manuscript
analysis so that this supplement does not change the published training-only
numbers.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from label_kde_overlap import estimate_overlap


BASE = Path(__file__).resolve().parent
OUT = BASE / "split_label_kde_overlap_3d"
TRAIN_DIR = BASE / "training_label_kde_overlap_3d"
PAIRS = ["1_vs_2", "2_vs_3", "1_vs_3"]
PAIR_LABELS = ["One vs two", "Two vs three", "One vs three"]
SPLITS = [("train", "Training"), ("dev", "Validation"), ("test", "Test")]
BANDWIDTH_FACTORS = [0.75, 1.0, 1.25]


def class_counts(labels):
    values, counts = np.unique(labels, return_counts=True)
    return {int(value): int(count) for value, count in zip(values, counts)}


def build_rows(samples):
    chosen = json.loads((BASE / "chosen.json").read_text(encoding="utf-8"))
    train_frame = pd.read_csv(TRAIN_DIR / "we_need_kde_overlap_3d.csv")
    train_frame = train_frame.set_index(["test", "dev"])
    train_report = json.loads(
        (TRAIN_DIR / "validation_runs_training_label_kde_overlap_3d.json").read_text(
            encoding="utf-8"
        )
    )
    rows = []
    sources = {}
    for config_index, (test, dev) in enumerate(chosen.items()):
        source = BASE / f"{test}_result" / dev / "result.json"
        raw = source.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        run = json.loads(raw)
        train = np.asarray(run["train_embedding"], dtype=float)
        train_labels = np.asarray(run["train_label"], dtype=int)
        scaler = StandardScaler().fit(train)
        pca = PCA(n_components=3, whiten=True, svd_solver="full").fit(
            scaler.transform(train)
        )
        if pca.explained_variance_[-1] < 1e-12:
            raise ValueError(f"Degenerate PCA for {test}/dev_{dev}")
        bandwidth = len(train) ** (-1 / 7)
        report_key = f"{test}/dev_{dev}"
        report_run = train_report["runs"][report_key]
        if not np.isclose(report_run["base_bandwidth"], bandwidth):
            raise ValueError(f"Bandwidth mismatch for {report_key}")
        sources[report_key] = {
            "path": str(source),
            "sha256": digest,
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "pca_cumulative_explained_variance_ratio": float(
                pca.explained_variance_ratio_.sum()
            ),
        }
        for split_index, (split, _) in enumerate(SPLITS):
            labels = np.asarray(run[f"{split}_label"], dtype=int)
            counts = class_counts(labels)
            absent = sorted(set((1, 2, 3)) - set(counts))
            if split == "train":
                frame_row = train_frame.loc[(test, dev)]
                for pair in PAIRS:
                    if pair not in report_run["pairs"]:
                        continue
                    values = report_run["pairs"][pair]
                    a, b = map(int, pair.split("_vs_"))
                    rows.append(
                        {
                            "test_system": test,
                            "validation_system": dev,
                            "split": split,
                            "label_a": a,
                            "label_b": b,
                            "n_label_a": counts[a],
                            "n_label_b": counts[b],
                            "n_split_samples": len(labels),
                            "pca_cumulative_explained_variance_ratio": float(
                                pca.explained_variance_ratio_.sum()
                            ),
                            "base_bandwidth": bandwidth,
                            "overlap": float(frame_row[pair]),
                            "monte_carlo_standard_error": values[
                                "monte_carlo_standard_error"
                            ],
                            "numerical_95pct_lower": values[
                                "approximate_95pct_numerical_interval"
                            ][0],
                            "numerical_95pct_upper": values[
                                "approximate_95pct_numerical_interval"
                            ][1],
                            **{
                                f"overlap_bandwidth_factor_{factor:g}": float(
                                    values["bandwidth_sensitivity"][str(factor)][
                                        "overlap"
                                    ]
                                )
                                for factor in BANDWIDTH_FACTORS
                            },
                            "absent_labels": ";".join(map(str, absent)),
                            "source": str(source.relative_to(BASE)),
                        }
                    )
                continue
            embeddings = pca.transform(
                scaler.transform(np.asarray(run[f"{split}_embedding"], dtype=float))
            )
            if embeddings.shape != (len(labels), 3) or not np.isfinite(embeddings).all():
                raise ValueError(f"Invalid {split} embedding for {report_key}")
            groups = {label: embeddings[labels == label] for label in counts}
            rng = np.random.default_rng(
                np.random.SeedSequence([20261008, config_index, split_index])
            )
            for a, b in itertools.combinations(sorted(groups), 2):
                pair = f"{a}_vs_{b}"
                sensitivity = {
                    factor: estimate_overlap(
                        groups[a], groups[b], bandwidth * factor, samples, rng
                    )
                    for factor in BANDWIDTH_FACTORS
                }
                baseline = sensitivity[1.0]
                rows.append(
                    {
                        "test_system": test,
                        "validation_system": dev,
                        "split": split,
                        "label_a": a,
                        "label_b": b,
                        "n_label_a": counts[a],
                        "n_label_b": counts[b],
                        "n_split_samples": len(labels),
                        "pca_cumulative_explained_variance_ratio": float(
                            pca.explained_variance_ratio_.sum()
                        ),
                        "base_bandwidth": bandwidth,
                        "overlap": baseline["overlap"],
                        "monte_carlo_standard_error": baseline[
                            "monte_carlo_standard_error"
                        ],
                        "numerical_95pct_lower": baseline[
                            "approximate_95pct_numerical_interval"
                        ][0],
                        "numerical_95pct_upper": baseline[
                            "approximate_95pct_numerical_interval"
                        ][1],
                        **{
                            f"overlap_bandwidth_factor_{factor:g}": float(
                                sensitivity[factor]["overlap"]
                            )
                            for factor in BANDWIDTH_FACTORS
                        },
                        "absent_labels": ";".join(map(str, absent)),
                        "source": str(source.relative_to(BASE)),
                    }
                )
    return rows, sources


def summarize(frame):
    records = []
    expected = frame[["test_system", "validation_system"]].drop_duplicates().shape[0]
    for split, split_label in SPLITS:
        for pair, pair_label in zip(PAIRS, PAIR_LABELS):
            values = frame[(frame.split == split) & (frame.label_a.astype(str) + "_vs_" + frame.label_b.astype(str) == pair)]
            records.append(
                {
                    "split": split,
                    "split_label": split_label,
                    "pair": pair,
                    "pair_label": pair_label,
                    "mean_overlap": values.overlap.mean(),
                    "min_overlap": values.overlap.min(),
                    "max_overlap": values.overlap.max(),
                    "n_available_configurations": len(values),
                    "n_missing_configurations": expected - len(values),
                }
            )
    return pd.DataFrame(records)


def build_wide(frame):
    prepared = frame.copy()
    prepared["pair"] = (
        prepared.label_a.astype(str)
        + "_vs_"
        + prepared.label_b.astype(str)
    )
    wide = prepared.pivot(
        index=["test_system", "validation_system"],
        columns=["split", "pair"],
        values="overlap",
    )
    wide.columns = [f"{split}_{pair}" for split, pair in wide.columns]
    columns = [
        f"{split}_{pair}"
        for split in ("train", "dev", "test")
        for pair in PAIRS
    ]
    return wide[columns].reset_index()


def plot_heatmaps(summary_frame, output):
    output.mkdir(parents=True, exist_ok=True)
    chosen = list(
        summary_frame[
            ["test_system", "validation_system"]
        ].drop_duplicates().itertuples(index=False, name=None)
    )
    row_labels = [f"{test} / {dev}" for test, dev in chosen]
    values = {}
    for split, _ in SPLITS:
        matrix = np.full((len(chosen), len(PAIRS)), np.nan)
        for row_index, (test, dev) in enumerate(chosen):
            subset = summary_frame[
                (summary_frame.split == split)
                & (summary_frame.test_system == test)
                & (summary_frame.validation_system == dev)
            ]
            for pair_index, pair in enumerate(PAIRS):
                selected = subset[
                    (
                        subset.label_a.astype(str)
                        + "_vs_"
                        + subset.label_b.astype(str)
                    )
                    == pair
                ]
                if len(selected):
                    matrix[row_index, pair_index] = selected.iloc[0].overlap
        values[split] = matrix
    finite = np.concatenate([matrix[np.isfinite(matrix)] for matrix in values.values()])
    vmax = max(0.32, np.ceil(finite.max() * 10) / 10)
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15.5, 5.8),
        sharey=True,
        gridspec_kw={"wspace": 0.34},
        layout="constrained",
    )
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#ECECEC")
    image = None
    for axis, (split, split_label), letter in zip(
        axes, SPLITS, ["(a)", "(b)", "(c)"]
    ):
        matrix = np.ma.masked_invalid(values[split])
        image = axis.imshow(matrix, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        axis.set_xticks(range(3), PAIR_LABELS, rotation=0, ha="center")
        axis.set_yticks(range(len(chosen)), row_labels if split == "train" else [""] * len(chosen))
        axis.set_title(f"{letter} {split_label}", loc="left", fontweight="bold", pad=10)
        if split == "train":
            axis.set_ylabel("Test system / validation system")
        axis.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(chosen), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.4)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.tick_params(axis="y", length=0)
        for row_index in range(len(chosen)):
            for column_index in range(3):
                value = values[split][row_index, column_index]
                text = "NA" if not np.isfinite(value) else f"{value:.3f}"
                color = "#263746" if not np.isfinite(value) or value < 0.19 else "white"
                axis.text(
                    column_index,
                    row_index,
                    text,
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    color=color,
                )
    colorbar = fig.colorbar(
        image,
        ax=axes,
        orientation="horizontal",
        pad=0.08,
        shrink=0.55,
        ticks=np.linspace(0, vmax, 5),
    )
    colorbar.set_label("KDE overlap coefficient")
    stem = output / "split_kde_overlap_heatmaps"
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            stem.with_suffix(f".{extension}"),
            dpi=350,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    caption = (
        "KDE overlap between phase regions in the three-dimensional whitened PCA projection "
        "of the selected DNN encodings. Panels show (a) the pooled training set, (b) the validation "
        "system, and (c) the test system for the ten retained test–validation configurations. "
        "Validation and test embeddings come from entirely held-out systems rather than random "
        "subsets. The scaler and PCA were fitted on training embeddings only; all splits use the "
        "same training-derived bandwidth. Each class density is normalized separately. NA indicates "
        "that a class is absent from that split. Cells are Monte Carlo point estimates; they are "
        "descriptive and are not independent experiments."
    )
    (output / "figure_caption.txt").write_text(caption, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4000)
    args = parser.parse_args()
    if args.samples < 100:
        parser.error("--samples must be at least 100")
    rows, sources = build_rows(args.samples)
    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    summary_frame = summarize(frame)
    frame.to_csv(OUT / "split_label_kde_overlap_3d.csv", index=False, encoding="utf-8-sig")
    summary_frame.to_csv(
        OUT / "split_label_kde_overlap_summary.csv", index=False, encoding="utf-8-sig"
    )
    build_wide(frame).to_csv(
        OUT / "split_label_kde_overlap_wide.csv", index=False, encoding="utf-8-sig"
    )
    report = {
        "method": {
            "scope": "training, validation and test embeddings of the ten selected configurations",
            "projection": "StandardScaler and PCA(n_components=3, whiten=True) fitted on training embeddings only",
            "bandwidth": "training-set clipped Scott scaling n_train**(-1/7), fixed across all three splits",
            "kde": "Gaussian KDE fitted separately to each phase-count class within each split",
            "overlap": "integral min(p_a,p_b); each class density normalized independently",
            "integration": "importance Monte Carlo from an equal mixture of the two class KDEs",
            "integration_samples_per_pair_per_bandwidth": args.samples,
            "bandwidth_factors": BANDWIDTH_FACTORS,
            "training_values": "reused from training_label_kde_overlap_3d without recomputation",
            "missing_pairs": "a pair is omitted when either class is absent from that split",
            "interpretation": "split-wise phase-label separation in the projected representation; not classification error or Bayes error",
            "limitations": [
                "Validation and test sets are smaller than the training set, so their KDEs are less precise.",
                "The common training bandwidth keeps smoothing comparable but is not split-optimal.",
                "Monte Carlo intervals quantify numerical integration error only.",
                "The ten configurations reuse compositions and are not independent datasets.",
            ],
        },
        "sources": sources,
        "rows": int(len(frame)),
        "summary": summary_frame.to_dict(orient="records"),
    }
    (OUT / "split_label_kde_overlap_3d.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_heatmaps(frame, OUT / "figures")
    print(summary_frame.to_string(index=False))
    print(f"Saved {len(frame)} rows to {OUT}")


if __name__ == "__main__":
    main()
