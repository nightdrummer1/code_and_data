# -*- coding: utf-8 -*-
"""Within-system train/test split experiment (20% stratified test set).

For each ternary system and each of the three fixed seeds:
  * draw a label-stratified 20% test set (``train_test_split`` with
    ``stratify=y``); the remaining 80% is used for training;
  * standardise the descriptors on the training split only;
  * train the same simple DNN used elsewhere in this folder
    (48-64-128-64-3, ReLU, CrossEntropyLoss, AdamW, lr=1e-4, batch=32,
     200 epochs);
  * keep the per-epoch loss history and the per-sample predictions.

``test_or_not`` (``--test-or-not``, default True)
------------------------------------------------
True  留出测试集，按上面的流程跑，结果写到 ``within_system_runs/``。
False 不再留测试集：全部样本作为训练集，训练完成后对**整个训练集**做前向
      编码并保存最后一层表征，结果写到 ``within_system_runs_notest/``，
      与 True 的结果完全分开。

``embeddings.npz`` 保存 DNN 最后一层（``l3`` 的 64 维 ReLU 输出）::

    True :  z_train (n_train, 64)  y_train (n_train,)      prediction (n_test,)
            z_test  (n_test,  64)  y_test  (n_test,)       prob       (n_test, 3)
    False:  z_train (n_all,   64)  y_train (n_all,)        prediction (n_all,)
            prob    (n_all, 3)

Outputs (True) / outputs (False)
--------------------------------
<system>/seed_<seed>/pred.csv          | predictions_all.csv
<system>/seed_<seed>/history.csv       | history.csv
<system>/seed_<seed>/metrics.json      | metrics.json
<system>/seed_<seed>/embeddings.npz    | embeddings.npz
results_long.csv / results_summary.csv | results_train.csv / results_train_summary.csv
test_phase_distribution.csv            | —
run_manifest.json                      | run_manifest.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from BaseModel import FEATURE_COLS, TARGET_COLS, MyDataSet, Net

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "dataset" / "our.csv"
if not DATA.exists():
    DATA = HERE.parent.parent / "dataset" / "our.csv"


# --------------------------------------------------------------------------- #
# 顶部开关：True = 留出测试集；False = 不留测试集，全网训练并编码整个训练集
TEST_OR_NOT = False

OUT = HERE / "within_system_runs"                 # True  的结果目录
OUT_NO_TEST = HERE / "within_system_runs_notest"  # False 的结果目录（分开保存）
# --------------------------------------------------------------------------- #

SYSTEMS = ["Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
           "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al"]
SEEDS = [42, 43, 44]
COMP_COLS = ["Fe", "Co", "Ni", "Cr", "Al"]


def train_one(x_train, y_train, x_test, y_test, seed, epochs, device):
    """Train the DNN and return losses, predictions and last-layer features.

    ``x_test`` may be ``None`` (no test set): the loss history then has NaN test
    losses and the returned test entries are ``None``.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    net = Net(x_train.shape[1], 3).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(MyDataSet(x_train, y_train), batch_size=32,
                        shuffle=True, num_workers=0)

    history = []
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for xb, yb in loader:
            pred = net(xb)
            loss = loss_fn(pred, yb)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item() * len(xb)
        if x_test is not None:
            net.eval()
            with torch.no_grad():
                test_logits = net(x_test)
                test_loss = float(loss_fn(test_logits, y_test).item())
        else:
            test_loss = float("nan")
        history.append((epoch + 1, total / len(x_train), test_loss))

    net.eval()
    with torch.no_grad():
        prob_train = torch.softmax(net(x_train), dim=1).cpu().numpy()
        z_train = net.last_x.detach().cpu().numpy()
        if x_test is not None:
            prob_test = torch.softmax(net(x_test), dim=1).cpu().numpy()
            z_test = net.last_x.detach().cpu().numpy()
        else:
            prob_test, z_test = None, None

    return {
        "history": history,
        "z_train": z_train, "prob_train": prob_train,
        "z_test": z_test, "prob_test": prob_test,
    }


def save_embeddings(path: Path, z_train, y_train, prediction, prob, z_test=None,
                    y_test=None) -> None:
    payload = {
        "z_train": np.asarray(z_train, dtype=np.float32),
        "y_train": np.asarray(y_train),
        "prediction": np.asarray(prediction, dtype=np.int8),
        "prob": np.asarray(prob, dtype=np.float32),
    }
    if z_test is not None:
        payload["z_test"] = np.asarray(z_test, dtype=np.float32)
        payload["y_test"] = np.asarray(y_test)
    np.savez_compressed(path, **payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-or-not", type=str, default=str(TEST_OR_NOT).lower(),
        choices=["true", "false"],
        help="true: hold out a stratified test set (default); "
             "false: train on all data and encode the whole training set")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-embeddings", action="store_true",
                        help="do not write embeddings.npz (last-layer features)")
    args = parser.parse_args()

    test_or_not = args.test_or_not.lower() == "true"
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    frame = pd.read_csv(DATA)
    systems = args.systems or SYSTEMS

    out_dir = OUT if test_or_not else OUT_NO_TEST
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    rows, dist_rows = [], []
    started = time.time()
    for system in systems:
        sub = frame[frame["ternary_system"] == system].reset_index(drop=True)
        X = sub[FEATURE_COLS].to_numpy(np.float32)
        y = np.argmax(sub[TARGET_COLS].to_numpy(), axis=1)
        comp = sub[COMP_COLS].to_numpy()

        for seed in args.seeds:
            if test_or_not:
                train_idx, test_idx = train_test_split(
                    np.arange(len(y)), test_size=args.test_fraction,
                    stratify=y, random_state=seed)
            else:
                train_idx = np.arange(len(y))
                test_idx = None

            scaler = StandardScaler().fit(X[train_idx])
            x_train = torch.tensor(scaler.transform(X[train_idx]),
                                   dtype=torch.float32).to(device)
            y_train = torch.tensor(y[train_idx], dtype=torch.long).to(device)

            if test_idx is not None:
                x_test = torch.tensor(scaler.transform(X[test_idx]),
                                      dtype=torch.float32).to(device)
                y_test_t = torch.tensor(y[test_idx], dtype=torch.long).to(device)
            else:
                x_test = y_test_t = None

            out = train_one(x_train, y_train, x_test, y_test_t,
                            seed, args.epochs, device)
            history = out["history"]
            run_dir = out_dir / system / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history, columns=["epoch", "train_loss", "test_loss"]
                         ).to_csv(run_dir / "history.csv", index=False)

            if test_or_not:
                # ------------------- with a held-out test set -------------------
                prob = out["prob_test"]
                pred = prob.argmax(axis=1)
                y_test = y[test_idx]

                present = sorted(set(y_test.tolist()) | set(pred.tolist()))
                acc = float(accuracy_score(y_test, pred))
                mf1 = float(f1_score(y_test, pred, labels=present,
                                     average="macro", zero_division=0))
                cm = confusion_matrix(y_test, pred, labels=[0, 1, 2]).tolist()
                prec, rec, f1, sup = precision_recall_fscore_support(
                    y_test, pred, labels=[0, 1, 2], zero_division=0)

                pd.DataFrame({
                    "true": y_test + 1, "prediction": pred + 1,
                    "p1": prob[:, 0], "p2": prob[:, 1], "p3": prob[:, 2],
                    **{c: comp[test_idx, k] for k, c in enumerate(COMP_COLS)},
                }).to_csv(run_dir / "pred.csv", index=False)
                if not args.no_embeddings:
                    save_embeddings(run_dir / "embeddings.npz",
                                    out["z_train"], y[train_idx], pred, prob,
                                    z_test=out["z_test"], y_test=y_test)

                counts = np.bincount(y_test, minlength=3)
                metrics = {
                    "system": system, "seed": seed, "test_or_not": True,
                    "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
                    "accuracy": acc, "macro_f1": mf1,
                    "final_train_loss": float(history[-1][1]),
                    "final_test_loss": float(history[-1][2]),
                    "test_class_counts": {int(c) + 1: int(n)
                                          for c, n in enumerate(counts)},
                    "confusion_matrix": cm,
                    "per_class": {int(c) + 1: {"support": int(sup[c]),
                                               "precision": float(prec[c]),
                                               "recall": float(rec[c]),
                                               "f1": float(f1[c])}
                                  for c in range(3)},
                }
                (run_dir / "metrics.json").write_text(
                    json.dumps(metrics, indent=2), encoding="utf-8")

                for c in range(3):
                    dist_rows.append({"system": system, "seed": seed,
                                      "phase": c + 1, "n_test": int(counts[c])})
                rows.append({"system": system, "seed": seed,
                             "n_train": int(len(train_idx)),
                             "n_test": int(len(test_idx)),
                             "accuracy": acc, "macro_f1": mf1,
                             **{f"recall_phase{c+1}": float(rec[c])
                                for c in range(3)},
                             **{f"f1_phase{c+1}": float(f1[c])
                                for c in range(3)},
                             "final_train_loss": float(history[-1][1])})
                print(f"[{system}] seed={seed} acc={acc:.4f} f1={mf1:.4f} "
                      f"({time.time()-started:.0f}s)", flush=True)
            else:
                # ------------- no test set: encode the whole training set ------
                prob = out["prob_train"]
                pred = prob.argmax(axis=1)
                acc = float(accuracy_score(y, pred))
                mf1 = float(f1_score(y, pred, labels=[0, 1, 2],
                                     average="macro", zero_division=0))
                cm = confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()

                pd.DataFrame({
                    "true": y + 1, "prediction": pred + 1,
                    "p1": prob[:, 0], "p2": prob[:, 1], "p3": prob[:, 2],
                    **{c: comp[:, k] for k, c in enumerate(COMP_COLS)},
                }).to_csv(run_dir / "predictions_all.csv", index=False)
                if not args.no_embeddings:
                    save_embeddings(run_dir / "embeddings.npz",
                                    out["z_train"], y, pred, prob)

                counts = np.bincount(y, minlength=3)
                metrics = {
                    "system": system, "seed": seed, "test_or_not": False,
                    "n_train": int(len(y)), "n_test": 0,
                    "train_accuracy": acc, "train_macro_f1": mf1,
                    "final_train_loss": float(history[-1][1]),
                    "class_counts": {int(c) + 1: int(n)
                                     for c, n in enumerate(counts)},
                    "confusion_matrix": cm,
                }
                (run_dir / "metrics.json").write_text(
                    json.dumps(metrics, indent=2), encoding="utf-8")

                rows.append({"system": system, "seed": seed,
                             "n_train": int(len(y)),
                             "train_accuracy": acc, "train_macro_f1": mf1,
                             "final_train_loss": float(history[-1][1])})
                print(f"[{system}] seed={seed} (no test) train_acc={acc:.4f} "
                      f"({time.time()-started:.0f}s)", flush=True)

    long = pd.DataFrame(rows)
    if test_or_not:
        long.to_csv(out_dir / "results_long.csv", index=False)
        summary = long.groupby("system").agg(
            n_runs=("seed", "count"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            recall_phase1=("recall_phase1", "mean"),
            recall_phase2=("recall_phase2", "mean"),
            recall_phase3=("recall_phase3", "mean"),
        ).reindex(systems).reset_index()
        summary.to_csv(out_dir / "results_summary.csv", index=False)
        pd.DataFrame(dist_rows).to_csv(out_dir / "test_phase_distribution.csv",
                                       index=False)
    else:
        long.to_csv(out_dir / "results_train.csv", index=False)
        summary = long.groupby("system").agg(
            n_runs=("seed", "count"),
            train_accuracy_mean=("train_accuracy", "mean"),
            train_accuracy_std=("train_accuracy", "std"),
            train_macro_f1_mean=("train_macro_f1", "mean"),
        ).reindex(systems).reset_index()
        summary.to_csv(out_dir / "results_train_summary.csv", index=False)

    (out_dir / "run_manifest.json").write_text(json.dumps({
        "data": str(DATA),
        "feature_cols": FEATURE_COLS,
        "target_cols": TARGET_COLS,
        "systems": systems,
        "seeds": args.seeds,
        "test_or_not": test_or_not,
        "test_fraction": args.test_fraction if test_or_not else None,
        "stratify": ("phase-count label (argmax of n_phase1/2/3)"
                     if test_or_not else None),
        "epochs": args.epochs,
        "batch_size": 32,
        "learning_rate": 1e-4,
        "optimizer": "AdamW",
        "architecture": "48-64-128-64-3, ReLU",
        "device": str(device),
        "save_embeddings": not args.no_embeddings,
        "embedding_layer": ("last hidden layer: 64-D ReLU output of l3, "
                            "input of the final linear layer"),
    }, indent=2), encoding="utf-8")

    print("\n" + summary.round(4).to_string(index=False))
    if test_or_not:
        print(f"\noverall accuracy = {long.accuracy.mean():.4f} "
              f"(sd over runs {long.accuracy.std():.4f}); "
              f"macro-F1 = {long.macro_f1.mean():.4f}")
    else:
        print(f"\noverall train accuracy = {long.train_accuracy.mean():.4f} "
              f"(sd over runs {long.train_accuracy.std():.4f})")
    print("saved", out_dir)


if __name__ == "__main__":
    main()
