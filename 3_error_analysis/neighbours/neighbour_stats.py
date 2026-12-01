# -*- coding: utf-8 -*-
"""Neighbour statistics of the held-out errors, computed in both experiments.

The set of **error samples** is defined by the ``within_system_runs`` experiment
(``test_or_not = True``): the held-out compositions that the model misclassifies.
For exactly those compositions we then, in **each** experiment,

    within_system_runs/          model trained on 80 %, error sample is held out
    within_system_runs_notest/   model trained on 100 %, error sample is in-sample

compute the k = 10 nearest **training** samples in the 64-D last-layer embedding
space and record

    * the neighbour identities (composition, true phase-count class),
    * the cosine similarity  cos = a·b / (|a| |b|),
    * the Euclidean distance |a - b|.

The held-out split is reproduced with the same
``train_test_split(..., test_size=0.2, stratify=y, random_state=seed)`` call, so
the rows of ``z_train`` map back to dataset compositions.

Outputs (``results/neighbour_analysis/``):
    neighbour_long.csv      one row per (mode, system, seed, error, rank)
    neighbour_summary.csv   one row per (mode, system, seed, error)
    summary.json            counts and means per mode
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "dataset" / "our.csv"
if not DATA.exists():
    DATA = HERE.parent.parent / "dataset" / "our.csv"

RUNS_TEST = HERE / "within_system_runs"
RUNS_NOTEST = HERE / "within_system_runs_notest"
OUT = HERE / "results" / "neighbour_analysis"

SYSTEMS = ["Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
           "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al"]
SEEDS = [42, 43, 44]
COMP = ["Fe", "Co", "Ni", "Cr", "Al"]
TARGET = ["n_phase1", "n_phase2", "n_phase3"]
K = 10


def composition_keys(comp) -> list[str]:
    return ["|".join(f"{v:g}" for v in row) for row in comp]


def cosine_rows(a, b):
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    return (a * b).sum(axis=1) / (na * nb + 1e-12)


def nearest(z_query, z_ref, k, self_idx=None):
    """Indices and distances of the k nearest reference rows.

    ``self_idx`` gives, for every query row, the reference column that is the
    sample itself (excluded from its own neighbour list).
    """
    d = pairwise_distances(z_query, z_ref, metric="euclidean")
    if self_idx is not None:
        d[np.arange(len(z_query)), self_idx] = np.inf
    order = np.argsort(d, axis=1)[:, :k]
    dist = np.take_along_axis(d, order, axis=1)
    return order, dist


def record(long_rows, sum_rows, mode, system, seed, keys, y_true, y_pred,
           z_query, z_ref, y_ref, key_ref, self_idx, k):
    order, dist = nearest(z_query, z_ref, k, self_idx=self_idx)
    cos = np.vstack([cosine_rows(z_query[i:i + 1], z_ref[order[i]])
                     for i in range(len(z_query))])
    for row_i, key in enumerate(keys):
        sum_rows.append({
            "mode": mode, "system": system, "seed": seed, "error": key,
            "true_class": int(y_true[row_i]) + 1,
            "pred_class": int(y_pred[row_i]) + 1,
            "n_same_class_nb": int((y_ref[order[row_i]] == y_true[row_i]).sum()),
            "mean_cos": float(cos[row_i].mean()),
            "mean_distance": float(dist[row_i].mean()),
            "min_distance": float(dist[row_i].min()),
        })
        for rank in range(k):
            j = int(order[row_i, rank])
            long_rows.append({
                "mode": mode, "system": system, "seed": seed, "error": key,
                "true_class": int(y_true[row_i]) + 1,
                "pred_class": int(y_pred[row_i]) + 1,
                "rank": rank + 1,
                "neighbour": key_ref[j],
                "neighbour_class": int(y_ref[j]) + 1,
                "cos": float(cos[row_i, rank]),
                "distance": float(dist[row_i, rank]),
            })


def analyse_with_test(frame, systems, seeds, k):
    """Held-out errors and their neighbours in the 80 %-trained model."""
    long_rows, sum_rows = [], []
    errors = {}          # (system, seed) -> (keys, y_true, y_pred, test_idx)
    for system in systems:
        sub = frame[frame["ternary_system"] == system].reset_index(drop=True)
        comp = sub[COMP].to_numpy(float)
        y = np.argmax(sub[TARGET].to_numpy(), axis=1)
        for seed in seeds:
            npz = RUNS_TEST / system / f"seed_{seed}" / "embeddings.npz"
            if not npz.exists():
                print(f"[skip] {npz} missing")
                continue
            emb = np.load(npz)
            train_idx, test_idx = train_test_split(
                np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
            z_train, y_train = emb["z_train"], emb["y_train"].astype(int)
            if not np.array_equal(y[train_idx], y_train):
                raise ValueError(f"{system}/{seed}: train labels do not match")

            y_test = emb["y_test"].astype(int)
            pred = emb["prediction"].astype(int)
            mask = pred != y_test
            if not mask.any():
                continue
            key_err = np.asarray(composition_keys(comp[test_idx]))[mask]
            errors[(system, seed)] = (key_err, y_test[mask], pred[mask],
                                      test_idx[mask], train_idx)

            record(long_rows, sum_rows, "with_test", system, seed,
                   key_err, y_test[mask], pred[mask],
                   emb["z_test"][mask], z_train, y_train,
                   composition_keys(comp[train_idx]),
                   self_idx=None, k=k)
            print(f"[with_test] {system} seed={seed}: {int(mask.sum())} errors",
                  flush=True)
    return long_rows, sum_rows, errors


def analyse_no_test(frame, systems, seeds, k, errors):
    """Same held-out error compositions, neighbours in the 100 %-trained model.

    Two reference pools are produced so the effect of the pool can be separated
    from the effect of the model:

    ``no_test_all``       pool = all training samples of the 100 % model
    ``no_test_train80``   pool = only the 80 % training rows of ``within_system_runs``
                          (identical pool to the ``with_test`` mode)
    """
    long_rows, sum_rows = [], []
    for system in systems:
        sub = frame[frame["ternary_system"] == system].reset_index(drop=True)
        comp = sub[COMP].to_numpy(float)
        y = np.argmax(sub[TARGET].to_numpy(), axis=1)
        keys_all = composition_keys(comp)
        lookup = {key: i for i, key in enumerate(keys_all)}

        for seed in seeds:
            if (system, seed) not in errors:
                continue
            key_err, y_true, y_pred, idx_err, train_idx = errors[(system, seed)]
            npz = RUNS_NOTEST / system / f"seed_{seed}" / "embeddings.npz"
            if not npz.exists():
                print(f"[skip] {npz} missing")
                continue
            emb = np.load(npz)
            z_all, y_all = emb["z_train"], emb["y_train"].astype(int)
            if not np.array_equal(y, y_all):
                raise ValueError(f"{system}/{seed}: labels do not match")

            missing = [key for key in key_err if key not in lookup]
            if missing:
                raise ValueError(f"{system}/{seed}: {len(missing)} error samples "
                                 f"not found in the no-test set")
            idx = np.array([lookup[key] for key in key_err])
            if not np.array_equal(np.sort(idx), np.sort(idx_err)):
                raise ValueError(f"{system}/{seed}: error rows disagree with "
                                 f"the reproduced split")
            z_query = z_all[idx]          # embeddings of the same held-out rows

            # (a) pool = every training sample of the 100 % model
            record(long_rows, sum_rows, "no_test_all", system, seed,
                   key_err, y_true, y_pred,
                   z_query, z_all, y_all, keys_all, self_idx=idx, k=k)

            # (b) pool = the same 80 % training rows as in with_test
            z_pool = z_all[train_idx]
            record(long_rows, sum_rows, "no_test_train80", system, seed,
                   key_err, y_true, y_pred,
                   z_query, z_pool, y_all[train_idx],
                   np.asarray(keys_all)[train_idx], self_idx=None, k=k)
            print(f"[no_test]   {system} seed={seed}: {len(key_err)} errors "
                  f"(pools: all / train80)", flush=True)
    return long_rows, sum_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="*", default=SYSTEMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    frame = pd.read_csv(DATA)
    long_a, sum_a, errors = analyse_with_test(frame, args.systems, args.seeds, args.k)
    long_b, sum_b = analyse_no_test(frame, args.systems, args.seeds, args.k, errors)

    long = pd.concat([pd.DataFrame(long_a), pd.DataFrame(long_b)], ignore_index=True)
    summary = pd.concat([pd.DataFrame(sum_a), pd.DataFrame(sum_b)], ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.out / "neighbour_long.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "neighbour_summary.csv", index=False,
                   encoding="utf-8-sig")

    stats = {}
    for mode, g in summary.groupby("mode"):
        stats[mode] = {
            "n_errors": int(len(g)),
            "mean_cos": float(g["mean_cos"].mean()),
            "mean_distance": float(g["mean_distance"].mean()),
            "mean_same_class_neighbours": float(g["n_same_class_nb"].mean()),
        }
    payload = {"k": args.k, "by_mode": stats}
    (args.out / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("saved to", args.out)


if __name__ == "__main__":
    main()
