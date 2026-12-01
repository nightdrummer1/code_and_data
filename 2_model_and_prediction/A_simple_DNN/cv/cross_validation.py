"""
Leave-One-System-Out 嵌套交叉验证 + Optuna 调参

参考 网格搜索.py 的思路：

  外层 (10 折):  每个体系依次作为最终 hold-out 测试集
  内层 (Optuna 目标): 剩余 9 个体系做 leave-one-out CV
    - 每次拿出 1 个体系做验证，其余 8 个做训练
    - 9 折的平均 accuracy 作为 Optuna 最大化目标
    - Pool 并行跑 9 折
  最优参数找到后: 在 9 个体系上全量训练，在 hold-out 上评估

输出:
  - cv/output/{system}/best_params.json, best_model.pt, pred.csv
  - cv/output/cv_summary.json
  - cv/output/per_fold_metrics.png, confusion_matrix.png
  - cv/optuna_db/{system}.db  (断点续跑)
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

from Model import UnifiedModel
from config import ManualConfig, SearchSpace, TrainConfig
from data import SYSTEMS


# ============================================================
# 内层单折训练函数（必须是顶级函数，供 multiprocessing pickle）
# ============================================================

def _train_eval_fold(args: Tuple) -> float:
    """
    内层 CV 单折：在其他体系上训练，在一个体系上验证。

    Args:
        args: (params_dict, X, y, test_mask, train_mask)

    Returns:
        accuracy
    """
    params_dict, X, y, test_mask, train_mask = args

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]

    # 标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 构建模型
    model = UnifiedModel(**params_dict)

    model.fit(x=X_train, y=y_train, x_dev=X_test, y_dev=y_test, verbose=False)

    y_prob = model.predict(X_test)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)

    return float(accuracy_score(y_true, y_pred))


# ============================================================
# 内层 9 折交叉验证
# ============================================================

def inner_cross_validate(
    params_dict: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    system_labels: np.ndarray,
    inner_systems: List[str],
    n_workers: int = 1,
) -> Tuple[float, float]:
    """
    内层 leave-one-system-out CV（9 折），并行执行。

    Args:
        params_dict: 模型超参
        X, y: 仅包含 inner_systems 的数据 (numpy)
        system_labels: 每条样本对应的体系名称 (numpy)
        inner_systems: 内层 CV 体系列表（9 个）
        n_workers: 并行进程数

    Returns:
        (mean_accuracy, std_accuracy)
    """
    args_list = []
    for test_sys in inner_systems:
        test_mask = system_labels == test_sys
        train_mask = ~test_mask
        args_list.append((params_dict, X, y, test_mask, train_mask))

    if n_workers <= 1 or len(args_list) <= 1:
        scores = [_train_eval_fold(a) for a in args_list]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            scores = list(executor.map(_train_eval_fold, args_list))

    scores = np.array(scores)
    return float(np.mean(scores)), float(np.std(scores, ddof=1))


# ============================================================
# Optuna 目标函数 & 调参
# ============================================================

def _make_objective(
    X: np.ndarray,
    y: np.ndarray,
    system_labels: np.ndarray,
    inner_systems: List[str],
    n_layers: int,
    n_workers: int,
    search_space: SearchSpace,
    batch_size: int,
):
    """创建 Optuna 目标函数（闭包捕获数据引用），使用 SearchSpace 定义超参搜索范围"""

    def objective(trial: optuna.Trial) -> float:
        sp = search_space

        # ---- 网络结构 (SearchSpace) ----
        hidden_size = [
            trial.suggest_int(f"hidden_{i}", sp.hidden_size[0], sp.hidden_size[1], log=sp.hidden_size[2])
            for i in range(n_layers)
        ]
        drop_out = [
            trial.suggest_float(f"drop_out_{i}", sp.drop_out[0], sp.drop_out[1])
            for i in range(n_layers)
        ]

        # ---- 训练超参 (SearchSpace) ----
        lr = trial.suggest_float("lr", sp.lr[0], sp.lr[1], log=sp.lr[2])
        weight_decay = trial.suggest_float(
            "weight_decay", sp.weight_decay[0], sp.weight_decay[1], log=sp.weight_decay[2]
        )
        epoch = trial.suggest_int("epoch", sp.epoch[0], sp.epoch[1], step=sp.epoch[2])

        # ---- 学习率衰减器类型（额外调参，不在 SearchSpace 中） ----
        scheduler_type = 'cosine'
        if scheduler_type == "cosine":
            T_max_inv = trial.suggest_int("T_max_inv", sp.T_max_inv[0], sp.T_max_inv[1], step=sp.T_max_inv[2])
            patience = 10  # plateau 参数不用，设默认值
            factor = 0.5

        params_dict = {
            "hidden_size": hidden_size,
            "drop_out": drop_out,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "epoch": epoch,
            "scheduler_type": scheduler_type,
            "T_max_inv": T_max_inv,
            "patience": patience,
            "factor": factor,
            "early_stopping": False
        }

        mean_score, std_score = inner_cross_validate(
            params_dict, X, y, system_labels, inner_systems, n_workers
        )

        trial.set_user_attr("cv_scores_mean", mean_score)
        trial.set_user_attr("cv_scores_std", std_score)

        return mean_score

    return objective


def _params_to_model_kwargs(
    best_params: Dict[str, Any],
    n_layers: int,
    batch_size: int,
) -> Dict[str, Any]:
    """将 Optuna best_params 转为 UnifiedModel 构造参数"""
    return {
        "lr": best_params["lr"],
        "weight_decay": best_params["weight_decay"],
        "batch_size": batch_size,
        "epoch": best_params["epoch"],
        "hidden_size": [best_params[f"hidden_{i}"] for i in range(n_layers)],
        "drop_out": [best_params[f"drop_out_{i}"] for i in range(n_layers)],
        "scheduler_type": best_params.get("scheduler_type", "cosine"),
        "T_max_inv": best_params.get("T_max_inv", 1),
        "patience": best_params.get("patience", 10),
        "factor": best_params.get("factor", 0.5),
        "early_stopping": best_params.get("early_stopping", False),
    }


# ============================================================
# 主流程：嵌套交叉验证
# ============================================================

def run_cross_validation(
    n_trials: int = 50,
    n_layers: int = 4,
    n_workers: int = 5,
    search_space: SearchSpace = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Leave-One-System-Out 嵌套交叉验证。

    Args:
        n_trials: Optuna 每个体系的试验次数
        n_layers: 隐藏层层数
        n_workers: 内层 9 折 CV 并行进程数
        search_space: 超参搜索空间，默认使用 SearchSpace()
        verbose: 是否打印详情

    Returns:
        cv_results 字典
    """
    if search_space is None:
        search_space = SearchSpace()

    config = ManualConfig()
    feature_cols = config.feature_cols
    target_cols = config.target_cols
    batch_size = config.batch_size

    dataset_path = os.path.join(PROJECT_DIR, "dataset", "All_in_onehot.csv")
    df = pd.read_csv(dataset_path)

    output_root = os.path.join(SCRIPT_DIR, "output")
    optuna_db_dir = os.path.join(SCRIPT_DIR, "optuna_db")
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(optuna_db_dir, exist_ok=True)

    per_fold: List[Dict[str, Any]] = []
    all_y_true: List[np.ndarray] = []
    all_y_pred: List[np.ndarray] = []

    print(f"\n{'=' * 60}")
    print(f"Leave-One-System-Out 嵌套交叉验证")
    print(f"  体系数: {len(SYSTEMS)}")
    print(f"  样本总数: {len(df)}")
    print(f"  Optuna trials/system: {n_trials}")
    print(f"  内层 CV 并行: {n_workers} workers")
    print(f"{'=' * 60}\n")

    for fold_idx, test_system in list(enumerate(SYSTEMS))[9:]:
        print(f"\n{'─' * 60}")
        print(f"外层 Fold {fold_idx + 1}/{len(SYSTEMS)}  |  Hold-out: {test_system}")
        print(f"{'─' * 60}")

        # ---- 分离 hold-out ----
        test_mask = df["ternary_system"] == test_system
        df_inner = df[~test_mask].copy()
        df_test = df[test_mask].copy()

        inner_systems = [s for s in SYSTEMS if s != test_system]
        print(f"  内层 CV 体系 ({len(inner_systems)}): {inner_systems}")

        X_inner = df_inner[feature_cols].values.astype(np.float64)
        y_inner = df_inner[target_cols].values.astype(np.float64)
        system_labels_inner = df_inner["ternary_system"].values

        X_holdout = df_test[feature_cols].values.astype(np.float64)
        y_holdout = df_test[target_cols].values.astype(np.float64)

        # ---- Optuna 调参（内层 9 折 CV） ----
        print(f"  开始 Optuna 调参...")
        objective_fn = _make_objective(
            X_inner, y_inner, system_labels_inner,
            inner_systems, n_layers, n_workers, search_space, batch_size,
        )

        study = optuna.create_study(
            direction="maximize",
            study_name=f"{test_system}_cv",
            storage=f"sqlite:///{os.path.join(optuna_db_dir, f'{test_system}.db')}",
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=42),
        )

        study.optimize(objective_fn, n_trials=n_trials, n_jobs=1)

        best_params = study.best_params
        best_cv_score = study.best_value
        print(f"  最优 CV accuracy: {best_cv_score:.4f}")
        print(f"  最优参数: {json.dumps(best_params, indent=2)}")

        # ---- 用最优参数在 9 个体系上全量训练，在 hold-out 上评估 ----
        scaler = StandardScaler()
        X_inner_scaled = scaler.fit_transform(X_inner)
        X_holdout_scaled = scaler.transform(X_holdout)

        best_model = UnifiedModel(
            **_params_to_model_kwargs(best_params, n_layers, batch_size)
        )
        print(f"  在 {len(inner_systems)} 个体系上最终训练...")
        best_model.fit(
            x=X_inner_scaled, y=y_inner,
            x_dev=X_holdout_scaled, y_dev=y_holdout,
            verbose=verbose,
        )

        # ---- 评估 ----
        y_prob = best_model.predict(X_holdout_scaled)
        y_pred = np.argmax(y_prob, axis=1) + 1
        y_true = df_test["n_phases"].values
        y_true_0idx = y_true - 1
        y_pred_0idx = y_pred - 1

        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro")

        all_y_true.append(y_true_0idx)
        all_y_pred.append(y_pred_0idx)

        print(f"  Hold-out test -> acc={acc:.4f}, macro_f1={macro_f1:.4f}")

        # ---- 保存本折结果 ----
        fold_dir = os.path.join(output_root, test_system)
        os.makedirs(fold_dir, exist_ok=True)

        best_params_saved = dict(best_params)
        best_params_saved.update({
            "hold_out_system": test_system,
            "inner_systems": inner_systems,
            "best_cv_accuracy": best_cv_score,
            "n_layers": n_layers,
            "test_accuracy": acc,
            "test_macro_f1": macro_f1,
        })
        with open(os.path.join(fold_dir, "best_params.json"), "w", encoding="utf-8") as f:
            json.dump(best_params_saved, f, indent=4, ensure_ascii=False)

        best_model.save(os.path.join(fold_dir, "best_model.pt"))

        pred_df = df_test.copy()
        pred_df[["p1", "p2", "p3"]] = y_prob
        pred_df["prediction"] = y_pred
        pred_df.to_csv(os.path.join(fold_dir, "pred.csv"), index=False)

        # 保存 Optuna trials DataFrame
        trials_df = study.trials_dataframe()
        trials_df.to_csv(os.path.join(fold_dir, "optuna_trials.csv"), index=False)

        per_fold.append({
            "fold": fold_idx + 1,
            "test_system": test_system,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "best_cv_accuracy": best_cv_score,
        })

    # ============================================================
    # 汇总
    # ============================================================
    acc_arr = np.array([f["accuracy"] for f in per_fold])
    f1_arr = np.array([f["macro_f1"] for f in per_fold])

    summary = {
        "accuracy_mean": float(np.mean(acc_arr)),
        "accuracy_std": float(np.std(acc_arr, ddof=1)),
        "macro_f1_mean": float(np.mean(f1_arr)),
        "macro_f1_std": float(np.std(f1_arr, ddof=1)),
    }

    print(f"\n{'=' * 60}")
    print("外层交叉验证汇总")
    print(f"{'=' * 60}")
    for r in per_fold:
        print(
            f"  Fold {r['fold']:2d} | hold-out={r['test_system']:<10s} "
            f"| test_acc={r['accuracy']:.4f} | test_f1={r['macro_f1']:.4f} "
            f"| cv_acc={r['best_cv_accuracy']:.4f}"
        )
    print(f"{'─' * 60}")
    print(f"  Accuracy  mean +/- std: {summary['accuracy_mean']:.4f} +/- {summary['accuracy_std']:.4f}")
    print(f"  Macro F1  mean +/- std: {summary['macro_f1_mean']:.4f} +/- {summary['macro_f1_std']:.4f}")
    print(f"{'=' * 60}\n")

    # ---- 全局分类报告 ----
    all_y_true_cat = np.concatenate(all_y_true)
    all_y_pred_cat = np.concatenate(all_y_pred)

    print("全局分类报告（所有 hold-out 体系合并）:")
    print(classification_report(
        all_y_true_cat, all_y_pred_cat,
        target_names=["Phase 1", "Phase 2", "Phase 3"],
        digits=4,
    ))

    cm = confusion_matrix(all_y_true_cat, all_y_pred_cat)
    print("混淆矩阵:")
    print(cm)

    # ---- 保存汇总 JSON ----
    cv_summary = {
        "per_fold": per_fold,
        "summary": summary,
        "confusion_matrix": cm.tolist(),
        "config": {
            "n_trials": n_trials,
            "n_layers": n_layers,
            "n_workers": n_workers,
            "batch_size": batch_size,
        },
    }
    with open(os.path.join(output_root, "cv_summary.json"), "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=4, ensure_ascii=False)
    print(f"汇总已保存至: {os.path.join(output_root, 'cv_summary.json')}")

    return {
        "per_fold": per_fold,
        "summary": summary,
        "all_y_true": all_y_true_cat,
        "all_y_pred": all_y_pred_cat,
        "confusion_matrix": cm,
    }


# ============================================================
# 绘图
# ============================================================

def plot_results(cv_results: Dict[str, Any], output_dir: str) -> None:
    """绘制汇总图表"""
    per_fold = cv_results["per_fold"]
    summary = cv_results["summary"]
    n = len(per_fold)
    system_names = [f["test_system"] for f in per_fold]
    accs = [f["accuracy"] for f in per_fold]
    f1s = [f["macro_f1"] for f in per_fold]
    cv_accs = [f["best_cv_accuracy"] for f in per_fold]

    # ---- 图1: 每体系 Accuracy / F1 / CV Accuracy ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    x = np.arange(n)
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, n))

    axes[0].bar(x, accs, color=colors, edgecolor="black")
    axes[0].axhline(summary["accuracy_mean"], color="red", linestyle="--",
                     label=f"mean={summary['accuracy_mean']:.4f}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(system_names, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("Test Accuracy (Hold-out)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].legend()

    axes[1].bar(x, f1s, color=colors, edgecolor="black")
    axes[1].axhline(summary["macro_f1_mean"], color="red", linestyle="--",
                    label=f"mean={summary['macro_f1_mean']:.4f}")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(system_names, rotation=45, ha="right", fontsize=8)
    axes[1].set_title("Test Macro F1 (Hold-out)")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    axes[2].bar(x, cv_accs, color=colors, edgecolor="black")
    axes[2].axhline(np.mean(cv_accs), color="red", linestyle="--",
                    label=f"mean={np.mean(cv_accs):.4f}")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(system_names, rotation=45, ha="right", fontsize=8)
    axes[2].set_title("Best CV Accuracy (Inner 9-fold)")
    axes[2].set_ylabel("CV Accuracy")
    axes[2].set_ylim(0, 1)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "per_fold_metrics.png"), dpi=150)
    plt.close()

    # ---- 图2: 混淆矩阵 ----
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = cv_results["confusion_matrix"]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["Phase 1", "Phase 2", "Phase 3"])
    ax.set_yticklabels(["Phase 1", "Phase 2", "Phase 3"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (All Hold-out Systems)")

    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    print(f"图表已保存至: {output_dir}")


# ============================================================
# 入口
# ============================================================

def main() -> None:
    output_dir = os.path.join(SCRIPT_DIR, "output")
    os.makedirs(output_dir, exist_ok=True)

    cv_results = run_cross_validation(
        n_trials=1,
        n_layers=4,
        n_workers=4,
        verbose=True,
    )

    plot_results(cv_results, output_dir)


if __name__ == "__main__":
    main()
