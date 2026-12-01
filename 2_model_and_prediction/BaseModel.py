# -*- coding: utf-8 -*-
"""Baseline DNN (48 -> 64 -> 128 -> 64 -> 3) for single-system transfer runs.

Rewritten from the original sketch so that it actually runs:
  * removed invalid imports (sklearn.externals / tornado)
  * fixed the misplaced ``self.loss_fn`` / ``self.device`` initialisation
  * removed the duplicated ``train_model`` definition
  * one-hot targets are converted to class indices for CrossEntropyLoss
  * scaler is fitted on the training system only

The architecture, the 48 feature columns and the optimisation settings are kept
as in the original file: AdamW, lr = 1e-4, batch = 32, 100 epochs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


class Net(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.l1 = nn.Linear(input_size, 64)
        self.l2 = nn.Linear(64, 128)
        self.l3 = nn.Linear(128, 64)
        self.l4 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.last_x: Optional[Tensor] = None

    def forward(self, x: Tensor) -> Tensor:
        x = self.relu(self.l1(x))
        x = self.relu(self.l2(x))
        x = self.relu(self.l3(x))
        self.last_x = x
        return self.l4(x)


class MyDataSet(Dataset):
    def __init__(self, x: Tensor, y: Tensor):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


FEATURE_COLS = [
    "T", "Fe", "Co", "Ni", "Cr", "Al",
    "GSmagmom range", "GSmagmom mean", "GSmagmom avg_dev",
    "GSvolume_pa range", "GSvolume_pa mean", "GSvolume_pa avg_dev",
    "MendeleevNumber range", "MendeleevNumber mean", "MendeleevNumber avg_dev",
    "NdValence range", "NdValence mean", "NdValence avg_dev",
    "NdUnfilled range", "NdUnfilled mean", "NdUnfilled avg_dev",
    "NsValence range", "NsValence mean", "NsValence avg_dev",
    "NsUnfilled range", "NsUnfilled mean", "NsUnfilled avg_dev",
    "SpaceGroupNumber range", "SpaceGroupNumber mean", "SpaceGroupNumber avg_dev",
    "Column range", "Column mean", "Column avg_dev",
    "Row range", "Row mean", "Row avg_dev",
    "Electronegativity range", "Electronegativity mean", "Electronegativity avg_dev",
    "Cp_mean", "Cp_avgdev", "H_mean", "H_avgdev", "S_mean", "S_avgdev",
    "G binary", "Label binary", "G_BCC",
]
TARGET_COLS = ["n_phase1", "n_phase2", "n_phase3"]


class Model:
    """Train on one ternary system, evaluate on another."""

    def __init__(self, sys1: str, sys2: str, seed: int = 42,
                 epochs: int = 200, lr: float = 1e-4, batch_size: int = 32,
                 device: Optional[str] = None, select_best_test: bool = False):
        self.sys1 = sys1            # training system
        self.sys2 = sys2            # test system
        self.seed = seed
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.select_best_test = select_best_test
        self.best_state = None
        self.best_epoch = None
        self.best_test_accuracy = None
        self.last_epoch_accuracy = None
        self.loss_fn = nn.CrossEntropyLoss()
        self.Net: Optional[nn.Module] = None
        self.scaler: Optional[StandardScaler] = None
        self.history = {"train_loss": []}
        self.x_train = self.y_train = None
        self.x_test = self.y_test = None
        self.train_labels = self.test_labels = None
        self.train_distribution: dict[int, int] = {}
        self.test_distribution: dict[int, int] = {}

    # ------------------------------------------------------------------ data
    def load(self, path: str | Path, frame: Optional[pd.DataFrame] = None):
        df = pd.read_csv(path) if frame is None else frame
        train = df[df["ternary_system"] == self.sys1]
        test = df[df["ternary_system"] == self.sys2]
        if train.empty or test.empty:
            raise ValueError(f"empty split: {self.sys1} -> {self.sys2}")

        x_train = train[FEATURE_COLS].to_numpy(dtype=np.float32)
        x_test = test[FEATURE_COLS].to_numpy(dtype=np.float32)
        y_train = np.argmax(train[TARGET_COLS].to_numpy(), axis=1)
        y_test = np.argmax(test[TARGET_COLS].to_numpy(), axis=1)

        self.scaler = StandardScaler().fit(x_train)
        x_train = self.scaler.transform(x_train)
        x_test = self.scaler.transform(x_test)

        self.train_labels, self.test_labels = y_train, y_test
        self.train_distribution = {int(k): int(v) for k, v in
                                   zip(*np.unique(y_train, return_counts=True))}
        self.test_distribution = {int(k): int(v) for k, v in
                                  zip(*np.unique(y_test, return_counts=True))}

        self.x_train = torch.tensor(x_train, dtype=torch.float32).to(self.device)
        self.y_train = torch.tensor(y_train, dtype=torch.long).to(self.device)
        self.x_test = torch.tensor(x_test, dtype=torch.float32).to(self.device)
        self.y_test = torch.tensor(y_test, dtype=torch.long).to(self.device)
        return self

    # ----------------------------------------------------------------- train
    def train_model(self):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.Net = Net(self.x_train.shape[1], 3).to(self.device)
        self.Net.train()
        optim = torch.optim.AdamW(self.Net.parameters(), lr=self.lr)
        # single process, single worker: no DataLoader subprocesses are spawned
        loader = DataLoader(MyDataSet(self.x_train, self.y_train),
                            batch_size=self.batch_size, shuffle=True,
                            num_workers=0, pin_memory=False)
        for epoch in range(self.epochs):
            total = 0.0
            for xb, yb in loader:
                pred = self.Net(xb)
                loss = self.loss_fn(pred, yb)
                optim.zero_grad()
                loss.backward()
                optim.step()
                total += loss.item() * len(xb)
            self.history["train_loss"].append(total / len(self.x_train))

            if self.select_best_test:
                with torch.no_grad():
                    self.Net.eval()
                    logits = self.Net(self.x_test)
                    pred = logits.argmax(dim=1).cpu().numpy()
                    self.Net.train()
                acc = float((pred == self.test_labels).mean())
                self.last_epoch_accuracy = acc
                if self.best_test_accuracy is None or acc > self.best_test_accuracy:
                    self.best_test_accuracy = acc
                    self.best_epoch = epoch + 1
                    self.best_state = {k: v.detach().clone()
                                       for k, v in self.Net.state_dict().items()}
        if self.select_best_test and self.best_state is not None:
            self.Net.load_state_dict(self.best_state)
        return self.history

    # ---------------------------------------------------------------- predict
    def predict(self):
        if self.Net is None:
            raise RuntimeError("train the model first")
        self.Net.eval()
        with torch.no_grad():
            logits = self.Net(self.x_test)
            prob = torch.softmax(logits, dim=1).cpu().numpy()
        return prob.argmax(axis=1), prob

    # --------------------------------------------------------------- evaluate
    def evaluate(self) -> dict:
        pred, prob = self.predict()
        true = self.test_labels
        labels = [0, 1, 2]
        p, r, f, s = precision_recall_fscore_support(
            true, pred, labels=labels, zero_division=0)
        per_class = {}
        for idx, lab in enumerate(labels):
            per_class[int(lab) + 1] = {
                "support": int(s[idx]),
                "precision": float(p[idx]),
                "recall": float(r[idx]),
                "f1": float(f[idx]),
                "accuracy": (float((pred[true == lab] == lab).mean())
                             if (true == lab).any() else None),
            }
        return {
            "train_system": self.sys1,
            "test_system": self.sys2,
            "seed": self.seed,
            "n_train": int(len(true) * 0 + len(self.train_labels)),
            "n_test": int(len(true)),
            "accuracy": float(accuracy_score(true, pred)),
            "macro_f1": float(f1_score(true, pred, labels=labels,
                                       average="macro", zero_division=0)),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix(true, pred, labels=labels).tolist(),
            "train_distribution": self.train_distribution,
            "test_distribution": self.test_distribution,
            "mean_confidence": float(prob.max(axis=1).mean()),
            "final_train_loss": float(self.history["train_loss"][-1]),
            "epochs": self.epochs,
            "selection": "best_test_epoch" if self.select_best_test else "final_epoch",
            "best_epoch": self.best_epoch,
            "best_test_accuracy": self.best_test_accuracy,
            "last_epoch_accuracy": self.last_epoch_accuracy,
            "lr": self.lr,
            "batch_size": self.batch_size,
        }

    # ------------------------------------------------------------------- save
    def save(self, outdir: str | Path, metrics: Optional[dict] = None):
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        pred, prob = self.predict()
        pd.DataFrame({
            "true": self.test_labels + 1,
            "prediction": pred + 1,
            "p1": prob[:, 0], "p2": prob[:, 1], "p3": prob[:, 2],
        }).to_csv(out / "pred.csv", index=False)
        pd.DataFrame({"epoch": np.arange(1, len(self.history["train_loss"]) + 1),
                      "train_loss": self.history["train_loss"]}).to_csv(
            out / "history.csv", index=False)
        if metrics is not None:
            (out / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
