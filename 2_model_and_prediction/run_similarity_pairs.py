# -*- coding: utf-8 -*-
"""Single-system transfer runs: train on one ternary system, test on another.

For every ordered pair (train_system -> test_system) and every seed, the
baseline DNN is trained on the training system only and evaluated on the test
system. All artefacts are written per pair/seed; the aggregate tables are
written once at the end.

Layout
------
runs/<train>__to__<test>/seed_<k>/{pred.csv, metrics.json, history.csv,
                                  embeddings.npz}
results/pair_metrics.csv          long format, one row per pair x seed
results/pair_summary.csv          mean/std over seeds per pair
results/phase_accuracy.csv        per-phase recall per pair (mean over seeds)
results/train_phase_distribution.csv
results/run_manifest.json

``embeddings.npz`` stores the last hidden layer of the DNN, i.e. the 64-D ReLU
output of ``l3`` that feeds the final linear layer:

    z_train (n_train, 64)   y_train    (n_train,)
    z_test  (n_test,  64)   y_test     (n_test,)
    prediction (n_test,)    prob       (n_test, 3)

Use ``--no-embeddings`` to skip writing it.

Usage
-----
python run_similarity_pairs.py                       # full 10 x 9 x 3 seeds
python run_similarity_pairs.py --seeds 1 --max-pairs 3   # smoke test
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from BaseModel import FEATURE_COLS, TARGET_COLS, Model

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "dataset" / "our.csv"
if not DEFAULT_DATA.exists():
    DEFAULT_DATA = HERE.parent.parent / "dataset" / "our.csv"



def save_embeddings(model: Model, run_dir: Path) -> None:
    """Save the last hidden layer (64-D ReLU output of ``l3``) for train and test."""
    net = model.Net
    if net is None:
        raise RuntimeError("the model has not been trained")
    net.eval()
    with torch.no_grad():
        net(model.x_train)
        z_train = net.last_x.detach().cpu().numpy()
        prob = torch.softmax(net(model.x_test), dim=1).cpu().numpy()
        z_test = net.last_x.detach().cpu().numpy()

    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        run_dir / "embeddings.npz",
        z_train=z_train.astype(np.float32),
        y_train=np.asarray(model.train_labels),
        z_test=z_test.astype(np.float32),
        y_test=np.asarray(model.test_labels),
        prediction=prob.argmax(axis=1).astype(np.int8),
        prob=prob.astype(np.float32),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out", default=str(HERE / "runs"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--systems", nargs="*", default=None,
                        help="restrict to these systems")
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="stop after this many ordered pairs (smoke test)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--select-best-test", action="store_true",
                        help="keep the epoch with the best test accuracy "
                             "(diagnostic upper bound; not an unbiased estimate)")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="do not write embeddings.npz (last-layer features)")
    args = parser.parse_args()

    data = Path(args.data)
    out_root = Path(args.out)
    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print(f"[mode] single process; DataLoader workers = 0; "
          f"select_best_test = {args.select_best_test}")
    frame = pd.read_csv(data)

    # ------------------------------------------------------------------ checks
    missing = [c for c in FEATURE_COLS + TARGET_COLS + ["ternary_system"]
               if c not in frame.columns]
    if missing:
        raise SystemExit(f"missing columns in {data}: {missing}")
    if not np.isfinite(frame[FEATURE_COLS].to_numpy()).all():
        raise SystemExit("non-finite values in the feature matrix")

    systems = sorted(frame["ternary_system"].unique())
    if args.systems:
        systems = [s for s in systems if s in set(args.systems)]
    print(f"[data] {data}  systems = {len(systems)}  rows = {len(frame)}")

    # training-set phase distribution (per source system)
    dist_rows = []
    for s in systems:
        sub = frame[frame["ternary_system"] == s]
        labels = np.argmax(sub[TARGET_COLS].to_numpy(), axis=1)
        counts = np.bincount(labels, minlength=3)
        dist_rows.append({
            "system": s,
            "n_samples": int(len(sub)),
            "one_phase": int(counts[0]),
            "two_phase": int(counts[1]),
            "three_phase": int(counts[2]),
            "one_share": float(counts[0] / len(sub)),
            "two_share": float(counts[1] / len(sub)),
            "three_share": float(counts[2] / len(sub)),
        })
    dist = pd.DataFrame(dist_rows)
    dist.to_csv(res_dir / "train_phase_distribution.csv", index=False)
    print(dist.to_string(index=False))

    # -------------------------------------------------------------------- runs
    pairs = [(a, b) for a in systems for b in systems if a != b]
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]

    rows, phase_rows = [], []
    started = time.time()
    for pi, (train_sys, test_sys) in enumerate(pairs, 1):
        for k in range(args.seeds):
            seed = 42 + k
            run_dir = out_root / f"{train_sys}__to__{test_sys}" / f"seed_{seed}"
            m = Model(train_sys, test_sys, seed=seed, epochs=args.epochs,
                      lr=args.lr, batch_size=args.batch_size, device=args.device,
                      select_best_test=args.select_best_test)
            m.load(data, frame=frame)
            m.train_model()
            metrics = m.evaluate()
            m.save(run_dir, metrics)
            if not args.no_embeddings:
                save_embeddings(m, run_dir)

            rows.append({
                "train_system": train_sys,
                "test_system": test_sys,
                "seed": seed,
                "n_train": metrics["n_train"],
                "n_test": metrics["n_test"],
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "mean_confidence": metrics["mean_confidence"],
                "final_train_loss": metrics["final_train_loss"],
                "selection": metrics["selection"],
                "best_epoch": metrics["best_epoch"],
                "best_test_accuracy": metrics["best_test_accuracy"],
                "last_epoch_accuracy": metrics["last_epoch_accuracy"],
                **{f"acc_phase{c}": metrics["per_class"][c]["accuracy"]
                   for c in (1, 2, 3)},
                **{f"f1_phase{c}": metrics["per_class"][c]["f1"]
                   for c in (1, 2, 3)},
                **{f"support_phase{c}": metrics["per_class"][c]["support"]
                   for c in (1, 2, 3)},
            })
            for c in (1, 2, 3):
                pc = metrics["per_class"][c]
                phase_rows.append({
                    "train_system": train_sys, "test_system": test_sys,
                    "seed": seed, "phase": c,
                    "support": pc["support"], "accuracy": pc["accuracy"],
                    "precision": pc["precision"], "recall": pc["recall"],
                    "f1": pc["f1"],
                })
            print(f"[{pi:3d}/{len(pairs)}] {train_sys} -> {test_sys} "
                  f"seed={seed}  acc={metrics['accuracy']:.4f} "
                  f"f1={metrics['macro_f1']:.4f} "
                  f"({time.time() - started:.0f}s)", flush=True)

            # checkpoint the long table so a crash does not lose everything
            if len(rows) % 10 == 0:
                pd.DataFrame(rows).to_csv(res_dir / "pair_metrics.csv", index=False)

    long = pd.DataFrame(rows)
    long.to_csv(res_dir / "pair_metrics.csv", index=False)
    pd.DataFrame(phase_rows).to_csv(res_dir / "phase_accuracy.csv", index=False)

    # ------------------------------------------------------------- aggregates
    agg = long.groupby(["train_system", "test_system"]).agg(
        n_seeds=("seed", "count"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        acc_phase1_mean=("acc_phase1", "mean"),
        acc_phase2_mean=("acc_phase2", "mean"),
        acc_phase3_mean=("acc_phase3", "mean"),
        f1_phase1_mean=("f1_phase1", "mean"),
        f1_phase2_mean=("f1_phase2", "mean"),
        f1_phase3_mean=("f1_phase3", "mean"),
    ).reset_index()
    agg.to_csv(res_dir / "pair_summary.csv", index=False)

    manifest = {
        "data": str(data),
        "n_systems": len(systems),
        "systems": systems,
        "n_pairs": len(pairs),
        "seeds": args.seeds,
        "seed_values": [42 + k for k in range(args.seeds)],
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "device": args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        "model": "48-64-128-64-3, ReLU, CrossEntropyLoss, AdamW",
        "select_best_test": args.select_best_test,
        "save_embeddings": not args.no_embeddings,
        "embedding_layer": ("last hidden layer: 64-D ReLU output of l3, "
                            "input of the final linear layer"),
        "selection_note": ("oracle: epoch chosen on the test set; diagnostic upper "
                           "bound only, not an unbiased estimate") if args.select_best_test else "final epoch",
        "scaler": "StandardScaler fitted on the training system only",
        "duration_seconds": round(time.time() - started, 1),
        "n_runs": len(long),
    }
    (res_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] {len(long)} runs in {manifest['duration_seconds']} s")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
