# -*- coding: utf-8 -*-
"""统计体系内（within-system）预测错误中，落在"别的相区类别主导区域"的比例。

方法（与 baseline DNN/density_dominance.py 相同的 KDE 主导判定协议）：
  1. 每个体系、每个种子：测试集直接取 within_system_runs/<体系>/seed_<s>/pred.csv；
     训练集取 dataset/our.csv 中该体系去掉这些测试成分后剩下的行
     （成分唯一，因此与 run_within_system_split.py 的 80/20 划分完全一致）；
  2. 在训练集上对每个相区类别（1/2/3 相）分别拟合高斯 KDE；
  3. 每个测试成分归入"密度最高的类别"——即它所在的密度主导区；
  4. 主导类别 ≠ 真实类别 的点记为"落在其它区域"；
  5. 统计：错误中有多大比例落在其它区域，以及其它区/本区各自的错误率。

用法：
    python error_in_other_region.py                     # 全部体系、全部种子
    python error_in_other_region.py --systems Co-Cr-Al Fe-Co-Ni --seeds 42
    python error_in_other_region.py --out results/error_other_region

输出（默认 results/error_other_region/）：
    by_system_seed.csv   每个 (体系, 种子) 一行
    by_phase.csv         每个 (体系, 种子, 相区) 一行
    summary.json         总体 / 分体系 / 分相区 / 带宽敏感性
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "dataset" / "our.csv"
if not DEFAULT_DATA.exists():
    DEFAULT_DATA = HERE.parent.parent / "dataset" / "our.csv"

DEFAULT_RUNS = HERE / "within_system_runs"
DEFAULT_OUT = HERE / "results" / "error_other_region"

SYSTEMS = ["Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
           "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al"]
SEEDS = [42, 43, 44]
COMP = ["Fe", "Co", "Ni", "Cr", "Al"]
TARGET = ["n_phase1", "n_phase2", "n_phase3"]
PHASE_NAMES = {1: "single-phase", 2: "two-phase", 3: "three-phase"}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    data: Path = DEFAULT_DATA
    runs: Path = DEFAULT_RUNS
    out: Path = DEFAULT_OUT
    systems: list[str] = field(default_factory=lambda: list(SYSTEMS))
    seeds: list[int] = field(default_factory=lambda: list(SEEDS))
    factors: tuple[float, ...] = (0.75, 1.0, 1.25)
    space: str = "embedding"   # "embedding" (l3, 64-D) or "composition"
    n_components: int = 2      # only used by the composition fallback


def kde_dominance(z_train, y_train, z_test, classes, factor, base_bandwidth):
    """每个测试点归入密度最高的类别；返回 (主导类别数组, 各密度矩阵)。"""
    h = base_bandwidth * factor
    log_density = np.column_stack([
        KernelDensity(bandwidth=h, rtol=1e-5)
        .fit(z_train[y_train == c])
        .score_samples(z_test)
        for c in classes
    ])
    return np.asarray(classes)[log_density.argmax(axis=1)]


def load_run(cfg: Config, system: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (训练集 DataFrame, 测试集 DataFrame)。测试集取自 pred.csv。"""
    frame = pd.read_csv(cfg.data)
    sub = frame[frame["ternary_system"] == system].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"{system}: not found in {cfg.data}")

    lookup = {tuple(row): i for i, row in enumerate(sub[COMP].to_numpy())}
    pred_path = cfg.runs / system / f"seed_{seed}" / "pred.csv"
    pred = pd.read_csv(pred_path)

    missing = [row for row in map(tuple, pred[COMP].to_numpy()) if row not in lookup]
    if missing:
        raise ValueError(f"{system}/seed_{seed}: {len(missing)} test compositions "
                         f"not found in the dataset")

    test_idx = [lookup[tuple(row)] for row in pred[COMP].to_numpy()]
    test = sub.iloc[test_idx].reset_index(drop=True)
    file_labels = pred["true"].to_numpy(int)
    data_labels = np.argmax(test[TARGET].to_numpy(), axis=1) + 1
    if not np.array_equal(file_labels, data_labels):
        raise ValueError(f"{system}/seed_{seed}: labels in pred.csv disagree "
                         f"with the dataset")

    train = sub.drop(index=test_idx).reset_index(drop=True)
    test = test.assign(prediction=pred["prediction"].to_numpy(int))
    return train, test


def load_embeddings(cfg: Config, system: str, seed: int):
    """读回该 run 保存的最后一层表征；不存在则返回 None。"""
    path = cfg.runs / system / f"seed_{seed}" / "embeddings.npz"
    if not path.exists():
        return None
    data = np.load(path)
    return {k: data[k] for k in data.files}


# --------------------------------------------------------------------------- #
# 单个 run 的分析
# --------------------------------------------------------------------------- #
def analyse_run(cfg: Config, system: str, seed: int) -> tuple[dict, list[dict]]:
    train, test = load_run(cfg, system, seed)

    y_comp_train = np.argmax(train[TARGET].to_numpy(), axis=1)
    y_comp_test = np.argmax(test[TARGET].to_numpy(), axis=1)
    pred = test["prediction"].to_numpy(int) - 1
    error = pred != y_comp_test

    embeddings = load_embeddings(cfg, system, seed) if cfg.space != "composition" else None
    if embeddings is not None:
        # 用 DNN 最后一层（64 维）表征，与 density_dominance.py 一致：3 维白化 PCA
        y_train = embeddings["y_train"].astype(int)
        y_test = embeddings["y_test"].astype(int)
        if not np.array_equal(y_test, y_comp_test):
            raise ValueError(f"{system}/seed_{seed}: embedding labels != dataset labels")
        scaler = StandardScaler().fit(embeddings["z_train"])
        pca = PCA(n_components=3, whiten=True, svd_solver="full").fit(
            scaler.transform(embeddings["z_train"]))
        z_train = pca.transform(scaler.transform(embeddings["z_train"]))
        z_test = pca.transform(scaler.transform(embeddings["z_test"]))
        n_components = 3
        space_used = "embedding(l3, 64-D)"
    else:
        # 退回成分空间：三元成分只有两个独立自由度，用 2 维 PCA
        comp_train = train[COMP].to_numpy(float)
        comp_test = test[COMP].to_numpy(float)
        y_train, y_test = y_comp_train, y_comp_test
        scaler = StandardScaler().fit(comp_train)
        pca = PCA(n_components=2, whiten=True, svd_solver="full").fit(
            scaler.transform(comp_train))
        z_train = pca.transform(scaler.transform(comp_train))
        z_test = pca.transform(scaler.transform(comp_test))
        n_components = 2
        space_used = "composition"

    classes = sorted(int(c) for c in np.unique(y_train))
    base_bandwidth = len(z_train) ** (-1 / (n_components + 4))  # Scott 规则

    dominance = {
        factor: kde_dominance(z_train, y_train, z_test, classes, factor,
                              base_bandwidth)
        for factor in cfg.factors
    }
    main = dominance[1.0]
    other_region = main != y_test

    n_error = int(error.sum())
    n_error_other = int((error & other_region).sum())

    row = {
        "system": system,
        "seed": seed,
        "space": space_used,
        "n_train": len(train),
        "n_test": len(test),
        "n_error": n_error,
        "n_other_region": int(other_region.sum()),
        "n_error_in_other_region": n_error_other,
        "n_error_in_own_region": n_error - n_error_other,
        "error_share_in_other_region": (n_error_other / n_error) if n_error else np.nan,
    }
    for factor in cfg.factors:
        if factor == 1.0:
            continue
        share = ((error & (dominance[factor] != y_test)).sum() / n_error
                 if n_error else np.nan)
        row[f"error_share_in_other_region_bandwidth_{factor:g}"] = share

    phase_rows = []
    for c in classes:
        mask = y_test == c
        n_c = int(mask.sum())
        n_err = int((error & mask).sum())
        n_err_other = int((error & mask & other_region).sum())
        phase_rows.append({
            "system": system,
            "seed": seed,
            "phase": c + 1,
            "phase_name": PHASE_NAMES.get(c + 1, str(c + 1)),
            "n_test": n_c,
            "n_error": n_err,
            "n_error_in_other_region": n_err_other,
            "error_share_in_other_region": (n_err_other / n_err) if n_err else np.nan,
            "share_in_other_region": float((mask & other_region).sum() / n_c),
        })
    return row, phase_rows


# --------------------------------------------------------------------------- #
# 汇总与输出
# --------------------------------------------------------------------------- #
def summarise(cfg: Config, by_run: pd.DataFrame, by_phase: pd.DataFrame) -> dict:
    def share(frame: pd.DataFrame) -> float:
        """按错误数加权汇总（空集合返回 nan）。"""
        total = float(frame["n_error"].sum())
        return float(frame["n_error_in_other_region"].sum() / total) if total else float("nan")

    n_own = int((by_run["n_test"] - by_run["n_other_region"]).sum())
    n_other = int(by_run["n_other_region"].sum())
    err_own = int(by_run["n_error_in_own_region"].sum())
    err_other = int(by_run["n_error_in_other_region"].sum())

    per_system = {
        system: {
            "n_error": int(g["n_error"].sum()),
            "error_share_in_other_region": share(g),
            "mean_over_seeds": float(g["error_share_in_other_region"].mean()),
        }
        for system, g in by_run.groupby("system")
    }
    per_phase = {
        PHASE_NAMES.get(int(phase), str(phase)): {
            "n_error": int(g["n_error"].sum()),
            "error_share_in_other_region": share(g),
        }
        for phase, g in by_phase.groupby("phase")
    }

    sensitivity = {}
    for factor in cfg.factors:
        if factor == 1.0:
            sensitivity["1.0"] = float(by_run["error_share_in_other_region"].mean())
        else:
            col = f"error_share_in_other_region_bandwidth_{factor:g}"
            sensitivity[f"{factor:g}"] = float(by_run[col].mean())

    return {
        "settings": {
            "space": str(by_run["space"].iloc[0]),
            "embedding_source": "embeddings.npz written by run_within_system_split.py",
            "kde": "Gaussian KDE per class on the training split; Scott bandwidth",
            "bandwidth_factors": list(cfg.factors),
        },
        "n_runs": int(len(by_run)),
        "systems": sorted(by_run["system"].unique().tolist()),
        "seeds": sorted(int(s) for s in by_run["seed"].unique()),
        "n_test_total": int(by_run["n_test"].sum()),
        "n_error_total": int(by_run["n_error"].sum()),
        "overall_error_rate": float(by_run["n_error"].sum() / by_run["n_test"].sum()),
        "error_share_in_other_region_pooled": share(by_run),
        "n_points_own_region": n_own,
        "n_points_other_region": n_other,
        "error_rate_own_region": (err_own / n_own) if n_own else float("nan"),
        "error_rate_other_region": (err_other / n_other) if n_other else float("nan"),
        "per_system": per_system,
        "per_phase": per_phase,
        "bandwidth_sensitivity": sensitivity,
    }


def print_report(summary: dict) -> None:
    print("=" * 68)
    print(f"runs: {summary['n_runs']}  |  test points: {summary['n_test_total']}  "
          f"|  errors: {summary['n_error_total']}")
    print(f"overall error rate            : {summary['overall_error_rate']:.4f}")
    print(f"errors in other-class region  : "
          f"{summary['error_share_in_other_region_pooled']:.4f}")
    print(f"error rate, own region        : {summary['error_rate_own_region']:.4f} "
          f"(n={summary['n_points_own_region']})")
    print(f"error rate, other region      : {summary['error_rate_other_region']:.4f} "
          f"(n={summary['n_points_other_region']})")
    print("-" * 68)
    print("per phase class:")
    for name, stats in summary["per_phase"].items():
        print(f"  {name:14s} errors={stats['n_error']:4d}  "
              f"share_in_other_region={stats['error_share_in_other_region']:.4f}")
    print("-" * 68)
    print("per system:")
    for name, stats in summary["per_system"].items():
        print(f"  {name:10s} errors={stats['n_error']:4d}  "
              f"share_in_other_region={stats['error_share_in_other_region']:.4f}")
    print("-" * 68)
    print("bandwidth sensitivity (mean over runs):",
          {k: round(v, 4) for k, v in summary["bandwidth_sensitivity"].items()})
    print("=" * 68)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--systems", nargs="+", default=SYSTEMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--space", choices=["embedding", "composition"],
                        default="embedding",
                        help="embedding: last-layer 64-D features; "
                             "composition: Fe/Co/Ni/Cr/Al coordinates")
    args = parser.parse_args()

    cfg = Config(data=args.data, runs=args.runs, out=args.out,
                 systems=args.systems, seeds=args.seeds, space=args.space)

    run_rows, phase_rows = [], []
    for system in cfg.systems:
        for seed in cfg.seeds:
            try:
                row, phases = analyse_run(cfg, system, seed)
            except FileNotFoundError as exc:
                print(f"[skip] {exc}")
                continue
            run_rows.append(row)
            phase_rows.extend(phases)
            print(f"[ok] {system} seed {seed}: "
                  f"{row['n_error']} errors, "
                  f"{row['error_share_in_other_region']:.3f} in other region")

    by_run = pd.DataFrame(run_rows)
    by_phase = pd.DataFrame(phase_rows)
    cfg.out.mkdir(parents=True, exist_ok=True)
    by_run.to_csv(cfg.out / "by_system_seed.csv", index=False, encoding="utf-8-sig")
    by_phase.to_csv(cfg.out / "by_phase.csv", index=False, encoding="utf-8-sig")

    summary = summarise(cfg, by_run, by_phase)
    (cfg.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print_report(summary)
    print(f"saved to {cfg.out}")


if __name__ == "__main__":
    main()
