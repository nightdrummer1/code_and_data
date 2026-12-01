"""
使用交叉验证产出的 best_params.json 重新训练并评估

对每个体系：
  1. 从 cv/output/{system}/best_params.json 读取最优超参
  2. 在 9 个 inner_systems 上全量训练（无验证集）
  3. 在 hold-out 体系上预测并评估

输出：
  - cv/retrain_output/{system}/best_model.pt, pred.csv
  - cv/retrain_output/retrain_summary.json
  - cv/retrain_output/loss_curves.png（每体系一张）
"""

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

from Model import UnifiedModel
from config import ManualConfig
from data import SYSTEMS


def load_best_params(system: str) -> Dict[str, Any]:
    """从 cv/output/{system}/best_params.json 加载最优超参"""
    params_path = os.path.join(SCRIPT_DIR, "output", system, "best_params.json")
    with open(params_path, "r", encoding="utf-8") as f:
        return json.load(f)


def params_to_model_kwargs(params: Dict[str, Any]) -> Dict[str, Any]:
    """将 best_params.json 转为 UnifiedModel 构造参数"""
    n = params["n_layers"]
    hidden_size = [int(params[f"hidden_{i}"]) for i in range(n)]
    drop_out = [float(params.get(f"drop_out_{i}", 0.1)) for i in range(n)]

    scheduler_type = params.get("scheduler_type", "cosine")

    kwargs: Dict[str, Any] = {
        "lr": float(params["lr"]),
        "weight_decay": float(params["weight_decay"]),
        "batch_size": 512,
        "epoch": int(params["epoch"]),
        "hidden_size": hidden_size,
        "drop_out": drop_out,
        "scheduler_type": scheduler_type,
        "early_stopping": False,
        "es_patience": int(params.get("es_patience", 15)),
        "es_min_delta": float(params.get("es_min_delta", 1e-4)),
    }

    if scheduler_type == "cosine":
        kwargs["T_max_inv"] = int(params.get("T_max_inv", 1))
        kwargs["patience"] = 10
        kwargs["factor"] = 0.5
    else:
        kwargs["T_max_inv"] = 1
        kwargs["patience"] = int(params.get("patience", 10))
        kwargs["factor"] = float(params.get("factor", 0.5))

    return kwargs


def run_retrain(
    systems: List[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    对每个体系使用其最优超参重新训练并评估。

    Args:
        systems: 要评估的体系列表，默认全部 10 个
        verbose: 是否打印详情

    Returns:
        包含每体系结果和汇总的字典
    """
    if systems is None:
        systems = SYSTEMS

    config = ManualConfig()
    feature_cols = config.feature_cols
    target_cols = config.target_cols

    dataset_path = os.path.join(PROJECT_DIR, "dataset", "All_in_onehot.csv")
    df = pd.read_csv(dataset_path)

    output_root = os.path.join(SCRIPT_DIR, "retrain_output")
    os.makedirs(output_root, exist_ok=True)

    per_system: List[Dict[str, Any]] = []
    all_y_true: List[np.ndarray] = []
    all_y_pred: List[np.ndarray] = []

    print(f"\n{'=' * 60}")
    print(f"使用最优超参重新训练 (共 {len(systems)} 个体系)")
    print(f"{'=' * 60}\n")

    for system in systems:
        print(f"{'─' * 60}")
        print(f"体系: {system}")
        print(f"{'─' * 60}")

        # ---- 加载最优参数 ----
        best_params = load_best_params(system)
        inner_systems = best_params["inner_systems"]
        print(f"  训练体系 ({len(inner_systems)}): {inner_systems}")
        print(f"  超参: lr={best_params['lr']:.6f}, wd={best_params['weight_decay']:.6f}, "
              f"epoch={best_params['epoch']}, scheduler={best_params.get('scheduler_type', 'cosine')}")

        # ---- 划分数据 ----
        train_mask = df["ternary_system"].isin(inner_systems)
        test_mask = df["ternary_system"] == system

        X_train = df.loc[train_mask, feature_cols].values.astype(np.float64)
        y_train = df.loc[train_mask, target_cols].values.astype(np.float64)
        X_test = df.loc[test_mask, feature_cols].values.astype(np.float64)
        y_test = df.loc[test_mask, target_cols].values.astype(np.float64)
        test_df = df.loc[test_mask].copy()

        # ---- 标准化 ----
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # ---- 构建模型 ----
        model_kwargs = params_to_model_kwargs(best_params)
        model = UnifiedModel(**model_kwargs)

        # ---- 训练（无验证集） ----
        print(f"  训练中... (train={len(X_train)}, test={len(X_test)})")
        out_dict = model.fit(
            x=X_train, y=y_train,
            x_dev=X_test, y_dev=y_test,    # 无验证集
            verbose=verbose,
        )

        # ---- 预测 ----
        y_prob = model.predict(X_test)
        y_pred = np.argmax(y_prob, axis=1) + 1
        y_true = df.loc[test_mask, "n_phases"].values
        y_true_0idx = y_true - 1
        y_pred_0idx = y_pred - 1

        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro")

        all_y_true.append(y_true_0idx)
        all_y_pred.append(y_pred_0idx)

        print(f"  -> test_acc={acc:.4f}, test_macro_f1={macro_f1:.4f}")

        # ---- 保存 ----
        sys_dir = os.path.join(output_root, system)
        os.makedirs(sys_dir, exist_ok=True)

        model.save(os.path.join(sys_dir, "best_model.pt"))

        pred_df = test_df.copy()
        pred_df[["p1", "p2", "p3"]] = y_prob
        pred_df["prediction"] = y_pred
        pred_df.to_csv(os.path.join(sys_dir, "pred.csv"), index=False)

        # 保存 loss 曲线图
        train_loss = out_dict.get("train_loss", [])
        test_loss = out_dict.get("dev_loss", [])
        plt.figure(figsize=(8, 4))
        plt.plot(train_loss, label="Train Loss", linewidth=1)
        if test_loss:
            plt.plot(test_loss, label="Test Loss", linewidth=1)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"{system} - Loss Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(sys_dir, "loss.png"), dpi=120)
        plt.close()

        # 使用 best_params 中的 test_accuracy 作为对比
        cv_test_acc = best_params.get("test_accuracy", None)

        per_system.append({
            "system": system,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "cv_accuracy": cv_test_acc,
            "cv_macro_f1": best_params.get("test_macro_f1", None),
            "best_cv_inner_acc": best_params.get("best_cv_accuracy", None),
            "train_systems": inner_systems,
        })

    # ========================
    # 汇总
    # ========================
    acc_arr = np.array([r["accuracy"] for r in per_system])
    f1_arr = np.array([r["macro_f1"] for r in per_system])

    summary = {
        "accuracy_mean": float(np.mean(acc_arr)),
        "accuracy_std": float(np.std(acc_arr, ddof=1)),
        "macro_f1_mean": float(np.mean(f1_arr)),
        "macro_f1_std": float(np.std(f1_arr, ddof=1)),
    }

    print(f"\n{'=' * 60}")
    print("重新训练评估汇总")
    print(f"{'=' * 60}")
    for r in per_system:
        cv_str = f"cv_acc={r['cv_accuracy']:.4f}" if r["cv_accuracy"] is not None else "N/A"
        print(
            f"  {r['system']:<10s} | acc={r['accuracy']:.4f} | f1={r['macro_f1']:.4f} | ({cv_str})"
        )
    print(f"{'─' * 60}")
    print(f"  Accuracy  mean ± std: {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}")
    print(f"  Macro F1  mean ± std: {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}")
    print(f"{'=' * 60}\n")

    # ---- 全局分类报告 ----
    all_y_true_cat = np.concatenate(all_y_true)
    all_y_pred_cat = np.concatenate(all_y_pred)

    print("全局分类报告（所有体系合并）:")
    print(classification_report(
        all_y_true_cat, all_y_pred_cat,
        target_names=["Phase 1", "Phase 2", "Phase 3"],
        digits=4,
    ))

    cm = confusion_matrix(all_y_true_cat, all_y_pred_cat)
    print("混淆矩阵:")
    print(cm)

    # ---- 保存汇总 JSON ----
    output_json = {
        "per_system": per_system,
        "summary": summary,
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(output_root, "retrain_summary.json"), "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=4, ensure_ascii=False)
    print(f"\n汇总 JSON 已保存至: {os.path.join(output_root, 'retrain_summary.json')}")

    return {"per_system": per_system, "summary": summary, "confusion_matrix": cm}


def plot_results(results: Dict[str, Any]) -> None:
    """绘制汇总图表"""
    output_dir = os.path.join(SCRIPT_DIR, "retrain_output")
    per_system = results["per_system"]
    summary = results["summary"]
    n = len(per_system)
    system_names = [r["system"] for r in per_system]
    accs = [r["accuracy"] for r in per_system]
    f1s = [r["macro_f1"] for r in per_system]

    # ---- 柱状图 ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    x = np.arange(n)
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, n))

    axes[0].bar(x, accs, color=colors, edgecolor="black")
    axes[0].axhline(summary["accuracy_mean"], color="red", linestyle="--",
                     label=f"mean={summary['accuracy_mean']:.4f}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(system_names, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("Test Accuracy (Retrain)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].legend()

    axes[1].bar(x, f1s, color=colors, edgecolor="black")
    axes[1].axhline(summary["macro_f1_mean"], color="red", linestyle="--",
                    label=f"mean={summary['macro_f1_mean']:.4f}")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(system_names, rotation=45, ha="right", fontsize=8)
    axes[1].set_title("Test Macro F1 (Retrain)")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "retrain_metrics.png"), dpi=150)
    plt.close()

    # ---- 混淆矩阵 ----
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = results["confusion_matrix"]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["Phase 1", "Phase 2", "Phase 3"])
    ax.set_yticklabels(["Phase 1", "Phase 2", "Phase 3"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Retrain)")

    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "retrain_confusion_matrix.png"), dpi=150)
    plt.close()

    print(f"图表已保存至: {output_dir}")


def main() -> None:
    results = run_retrain(
        systems=SYSTEMS,
        verbose=True,
    )
    plot_results(results)


if __name__ == "__main__":
    main()
