# -*- coding: utf-8 -*-
"""Neighbour statistics restricted to errors that lie inside their own region.

An error sample is "in its own region" when the class with the highest Gaussian
KDE density (the same 3-D whitened-PCA protocol as ``error_in_other_region.py``,
fitted on the training split of ``within_system_runs``) is its true class.

For those samples the 10-nearest-training-sample statistics computed by
``neighbour_stats.py`` are filtered and summarised, in particular the mean
Euclidean distance to the surrounding training samples, in the three modes

    with_test        / no_test_all        / no_test_train80

Outputs (``results/own_region_errors/``):
    error_flags.csv   one row per held-out error sample (own region or not)
    summary.json      counts, distances and cosine per region type and mode
    by_error.csv      the filtered neighbour summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "dataset" / "our.csv"
if not DATA.exists():
    DATA = HERE.parent.parent / "dataset" / "our.csv"

RUNS_TEST = HERE / "within_system_runs"
RUNS_NOTEST = HERE / "within_system_runs_notest"
NEIGH = HERE / "results" / "neighbour_analysis"
OUT = HERE / "results" / "own_region_errors"

COMP = ["Fe", "Co", "Ni", "Cr", "Al"]
TARGET = ["n_phase1", "n_phase2", "n_phase3"]
SYSTEMS = ["Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
           "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al"]
SEEDS = [42, 43, 44]
MODES = ["with_test", "no_test_all", "no_test_train80"]


def composition_keys(comp):
    return ["|".join(f"{v:g}" for v in row) for row in comp]


def dominant_class(z_train, y_train, z_test):
    """KDE density dominance in the 3-D whitened-PCA embedding space."""
    scaler = StandardScaler().fit(z_train)
    pca = PCA(n_components=3, whiten=True, svd_solver="full").fit(
        scaler.transform(z_train))
    ztr = pca.transform(scaler.transform(z_train))
    zte = pca.transform(scaler.transform(z_test))
    h = len(ztr) ** (-1 / 7)
    classes = sorted(int(c) for c in np.unique(y_train))
    dens = np.column_stack([
        KernelDensity(bandwidth=h, rtol=1e-5).fit(ztr[y_train == c])
        .score_samples(zte)
        for c in classes
    ])
    return np.asarray(classes)[dens.argmax(axis=1)]


def build_flags(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system in SYSTEMS:
        sub = frame[frame["ternary_system"] == system].reset_index(drop=True)
        comp = sub[COMP].to_numpy(float)
        y = np.argmax(sub[TARGET].to_numpy(), axis=1)
        keys = composition_keys(comp)
        for seed in SEEDS:
            npz = RUNS_TEST / system / f"seed_{seed}" / "embeddings.npz"
            if not npz.exists():
                continue
            emb = np.load(npz)
            train_idx, test_idx = train_test_split(
                np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
            y_test = emb["y_test"].astype(int)
            pred = emb["prediction"].astype(int)
            err = pred != y_test
            if not err.any():
                continue

            dom = dominant_class(emb["z_train"], emb["y_train"].astype(int),
                                 emb["z_test"])

            # prediction of the 100 %-trained model on the same compositions
            notest_npz = RUNS_NOTEST / system / f"seed_{seed}" / "embeddings.npz"
            if notest_npz.exists():
                other = np.load(notest_npz)
                lookup = {key: j for j, key in enumerate(keys)}
                pred_other = other["prediction"].astype(int)
                y_other = other["y_train"].astype(int)
            else:
                pred_other = y_other = None

            for i in np.flatnonzero(err):
                key = keys[test_idx[i]]
                if pred_other is not None:
                    j = lookup[key]
                    correct_no_test = bool(pred_other[j] == y_other[j])
                else:
                    correct_no_test = None
                rows.append({
                    "system": system, "seed": seed,
                    "error": key,
                    "true_class": int(y_test[i]) + 1,
                    "pred_class": int(pred[i]) + 1,
                    "dominant_class": int(dom[i]) + 1,
                    "own_region": bool(dom[i] == y_test[i]),
                    "correct_no_test": correct_no_test,
                })
    return pd.DataFrame(rows)


def stats_for(sub: pd.DataFrame) -> dict:
    return {
        "n_errors": int(len(sub)),
        "mean_distance": float(sub["mean_distance"].mean()),
        "median_distance": float(sub["mean_distance"].median()),
        "mean_cos": float(sub["mean_cos"].mean()),
        "mean_same_class_neighbours": float(sub["n_same_class_nb"].mean()),
        "mean_nearest_distance": float(sub["min_distance"].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    frame = pd.read_csv(DATA)
    flags = build_flags(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    flags.to_csv(args.out / "error_flags.csv", index=False, encoding="utf-8-sig")

    summary = pd.read_csv(NEIGH / "neighbour_summary.csv", encoding="utf-8-sig")
    merged = summary.merge(flags, on=["system", "seed", "error"], how="inner")
    if merged.empty:
        raise SystemExit("no matching error samples between the two tables")
    merged.to_csv(args.out / "by_error.csv", index=False, encoding="utf-8-sig")

    result = {}
    for mode in MODES:
        block = merged[merged["mode"] == mode]
        if block.empty:
            continue
        own = block[block["own_region"]]
        other = block[~block["own_region"]]
        result[mode] = {
            "own_region": stats_for(own),
            "other_region": stats_for(other),
        }
        # split by whether the 100 %-trained model gets the same sample right
        if block["correct_no_test"].notna().any():
            ok = block["correct_no_test"].astype(bool)
            result[mode].update({
                "own_region_correct_no_test": stats_for(own[own["correct_no_test"].astype(bool)]),
                "own_region_wrong_no_test": stats_for(own[~own["correct_no_test"].astype(bool)]),
                "other_region_correct_no_test": stats_for(other[other["correct_no_test"].astype(bool)]),
                "all_correct_no_test": stats_for(block[ok]),
            })

    # per-rank distances for the own-region errors (with_test mode)
    long = pd.read_csv(NEIGH / "neighbour_long.csv", encoding="utf-8-sig")
    own_keys = flags[flags["own_region"]][["system", "seed", "error"]]
    profile = {}
    for mode in MODES:
        block = long[long["mode"] == mode].merge(own_keys, on=["system", "seed", "error"])
        if block.empty:
            continue
        profile[mode] = {
            str(rank): float(g["distance"].mean())
            for rank, g in block.groupby("rank")
        }
    result["distance_by_rank_own_region"] = profile

    payload = {
        "n_errors_total": int(len(flags)),
        "n_own_region": int(flags["own_region"].sum()),
        "n_other_region": int((~flags["own_region"]).sum()),
        "n_correct_no_test": int(flags["correct_no_test"].sum()),
        "n_own_region_correct_no_test": int(
            (flags["own_region"] & flags["correct_no_test"].astype(bool)).sum()),
        "modes": result,
    }
    (args.out / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("saved to", args.out)


if __name__ == "__main__":
    main()
