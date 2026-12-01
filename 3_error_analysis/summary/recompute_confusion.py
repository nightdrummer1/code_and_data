# -*- coding: utf-8 -*-
"""Recompute the per-system confusion matrices of the tuned DNN from the raw predictions.

Data source
-----------
F:\\FindX\\all_result\\our_dnn_dev\\<run>\\<system><id>\\pred.csv
  run   = 1, 2, 3   (three independent training runs)
  columns used: "true" (reference class, 1/2/3) and "prediction" (predicted class)

Outputs (written next to this script)
-------------------------------------
confusion_run1.csv      raw counts of run 1
confusion_run2.csv      raw counts of run 2
confusion_run3.csv      raw counts of run 3
confusion_mean.csv      mean over the three runs (+ rounded counts and class accuracies)

Rows are the reference class and columns the predicted class, as in the manuscript table.
"""

import os

import numpy as np
import pandas as pd

BASE = r"F:\FindX\all_result\our_dnn_dev"
OUT = os.path.dirname(os.path.abspath(__file__))
RUNS = ["1", "2", "3"]

COLUMNS = ["1->1", "1->2", "1->3", "2->1", "2->2", "2->3", "3->1", "3->2", "3->3"]


def system_dirs(run):
    path = os.path.join(BASE, run)
    return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))


def system_name(dirname):
    """'Co-Cr-Al664944623' -> 'Co-Cr-Al'."""
    for i, ch in enumerate(dirname):
        if ch.isdigit():
            return dirname[:i]
    return dirname


def confusion(pred_csv):
    df = pd.read_csv(pred_csv, usecols=["true", "prediction"])
    y_true = df["true"].astype(int).to_numpy()
    y_pred = df["prediction"].astype(int).to_numpy()
    mat = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        mat[t - 1, p - 1] += 1
    return mat


def matrix_to_row(system, mat):
    n_ref = mat.sum(axis=1)
    diag = np.diag(mat)
    row = {
        "system": system,
        "n_ref1": int(n_ref[0]),
        "n_ref2": int(n_ref[1]),
        "n_ref3": int(n_ref[2]),
        "n_total": int(n_ref.sum()),
    }
    for col, value in zip(COLUMNS, mat.reshape(-1)):
        row[col] = int(value)
    row["errors"] = int(mat.sum() - diag.sum())
    for k in range(3):
        row[f"acc_class{k + 1}"] = round(diag[k] / n_ref[k], 4) if n_ref[k] else float("nan")
    row["overall_acc"] = round(diag.sum() / n_ref.sum(), 4)
    return row


def main():
    run_tables = {}
    for run in RUNS:
        rows = []
        for d in system_dirs(run):
            pred = os.path.join(BASE, run, d, "pred.csv")
            if not os.path.exists(pred):
                print(f"[warn] missing {pred}")
                continue
            rows.append(matrix_to_row(system_name(d), confusion(pred)))
        table = pd.DataFrame(rows).set_index("system").sort_index()
        run_tables[run] = table
        out_csv = os.path.join(OUT, f"confusion_run{run}.csv")
        table.to_csv(out_csv, encoding="utf-8-sig")
        print(f"run {run}: {len(table)} systems, "
              f"total errors = {int(table['errors'].sum())} -> {os.path.basename(out_csv)}")

    # ------------------------------------------------------------------ mean
    count_cols = COLUMNS + ["n_ref1", "n_ref2", "n_ref3", "n_total", "errors"]
    stacked = np.stack([run_tables[r][count_cols].to_numpy(dtype=float) for r in RUNS])
    mean_counts = stacked.mean(axis=0)
    mean_table = pd.DataFrame(mean_counts, index=run_tables[RUNS[0]].index, columns=count_cols)

    # mean of the per-run class accuracies (the quantity reported in the manuscript)
    acc_cols = [f"acc_class{k}" for k in (1, 2, 3)] + ["overall_acc"]
    acc_stack = np.stack([run_tables[r][acc_cols].to_numpy(dtype=float) for r in RUNS])
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_acc = np.nanmean(acc_stack, axis=0)
    for j, col in enumerate(acc_cols):
        mean_table[f"mean_{col}"] = np.round(mean_acc[:, j], 4)

    # rounded counts for a printable table
    for col in COLUMNS:
        mean_table[f"{col}_round"] = np.rint(mean_table[col]).astype(int)

    # totals row (sum over systems) with counts, accuracies recomputed from the totals
    total = mean_table[count_cols].sum()
    for k in range(3):
        total[f"mean_acc_class{k + 1}"] = (
            mean_table[f"{k + 1}->{k + 1}"].sum() / mean_table[f"n_ref{k + 1}"].sum()
        )
    total["mean_overall_acc"] = (
        sum(mean_table[[f"{i}->{i}" for i in (1, 2, 3)]].sum())
        / mean_table["n_total"].sum()
    )
    for col in COLUMNS:
        total[f"{col}_round"] = int(np.rint(total[col]))
    mean_table.loc["Total"] = total

    mean_table.index.name = "system"
    mean_table.to_csv(os.path.join(OUT, "confusion_mean.csv"), encoding="utf-8-sig")
    print(f"mean over {len(RUNS)} runs -> confusion_mean.csv")

    # ------------------------------------------------------------ verification
    print("\nmean confusion matrix (rounded counts):")
    cols = [f"{c}_round" for c in COLUMNS]
    print(mean_table.loc[:, ["n_ref1", "n_ref2", "n_ref3"] + cols].round(1).to_string())
    print("\nmean class accuracies over all systems:",
          {k: round(mean_table.loc["Total", f"mean_acc_class{k}"], 4) for k in (1, 2, 3)})
    print("total errors per run:", [int(run_tables[r]["errors"].sum()) for r in RUNS],
          "| mean:", round(np.mean([run_tables[r]["errors"].sum() for r in RUNS]), 2))


if __name__ == "__main__":
    main()
