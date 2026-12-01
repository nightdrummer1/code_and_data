"""
交叉验证式 Optuna 调参脚本。

对每个测试体系 (test_system)，在剩余的 9 个体系中逐一选取验证集 (dev_system)，
其余 8 个作为训练集，进行完整的 Optuna 超参数搜索。

每个 (test_system, dev_system) 组合的最优模型都会在测试集上评估并保存结果。
"""

import json
import os
from typing import Dict, List, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from config import ManualConfig, TuningConfig
from data import (
    SYSTEMS,
    build_search_space,
    prepare_data,
    save_json,
    save_prediction,
)
from tuner import OptunaModelTuner

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def evaluate_on_test(
    model,
    x_test: np.ndarray,
    test_df: pd.DataFrame,
    result_dir: str,
) -> Dict[str, float]:
    """在测试集上评估模型并保存预测结果。"""
    y_prob = model.predict(x_test)
    y_pred = np.argmax(y_prob, axis=1) + 1

    save_prediction(test_df, y_prob, result_dir)

    if "n_phases" in test_df.columns:
        y_true = test_df["n_phases"].values
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    else:
        acc = -1.0
        macro_f1 = -1.0

    return {"test_accuracy": acc, "test_macro_f1": macro_f1}


def run_cv(
    systems_to_run: List[str] | None = None,
    manual_config: ManualConfig | None = None,
    tuning_config: TuningConfig | None = None,
    scheduler_type: Literal["cosine", "plateau"] = "cosine",
    best_params_path: str | None = None,
) -> None:
    """
    对每个测试体系进行交叉验证式调参。

    Args:
        systems_to_run: 要作为测试集的体系列表，默认全部 10 个。
        manual_config: 手动配置。
        tuning_config: 调参配置。
        scheduler_type: 学习率衰减器类型。
        best_params_path: 历史最优参数路径（用于缩小搜索空间）。
    """
    if systems_to_run is None:
        systems_to_run = SYSTEMS
    if manual_config is None:
        manual_config = ManualConfig()
    if tuning_config is None:
        tuning_config = TuningConfig()

    dataset_path = os.path.join(SCRIPT_DIR, "dataset/All_in_onehot.csv")
    result_root = os.path.join(SCRIPT_DIR, "cv_result")

    data = pd.read_csv(dataset_path)

    # 加载历史最优参数（可选）
    previous_best_params = None
    if best_params_path is not None and os.path.exists(best_params_path):
        with open(best_params_path, "r") as f:
            previous_best_params = json.load(f)
        print(f"Loaded previous best params from: {best_params_path}")

    search_space = build_search_space(
        previous_best_params, n_layers=manual_config.n_layers
    )

    # 汇总所有结果
    all_results: List[Dict] = []

    for test_system in systems_to_run:
        # 剩余 9 个体系
        remaining = [s for s in SYSTEMS if s != test_system]
        for dev_system in remaining:

            train_systems = [s for s in remaining if s != dev_system]
            dev_systems = [dev_system]
            test_systems = [test_system]

            print(
                f"\n{'=' * 60}\n"
                f"Test: {test_system}  |  Dev: {dev_system}\n"
                f"Train ({len(train_systems)}): {train_systems}\n"
                f"Scheduler: {scheduler_type}\n"
                f"{'=' * 60}"
            )

            # 准备数据
            x_train, y_train, x_dev, y_dev, x_test, test_df, _ = prepare_data(
                data=data,
                feature_cols=manual_config.feature_cols,
                target_cols=manual_config.target_cols,
                train_sys=train_systems,
                dev_sys=dev_systems,
                test_sys=test_systems,
            )

            # 创建 tuner（每个 (test, dev) 组合用独立的 study 名称）
            tuner = OptunaModelTuner(
                tuning_config=tuning_config,
                search_space=search_space,
                result_root=result_root,
                ternary_system=f"{test_system}__dev_{dev_system}",
                n_layers=manual_config.n_layers,
                batch_size=manual_config.batch_size,
                scheduler_type=scheduler_type,
            )

            best_model, best_params, study = tuner.fit(
                x_train, y_train, x_dev, y_dev
            )

            # 结果保存目录
            result_dir = os.path.join(
                result_root, test_system, f"dev_{dev_system}"
            )
            os.makedirs(result_dir, exist_ok=True)

            # 保存最佳参数
            best_params_to_save = dict(best_params)
            best_params_to_save.update(
                {
                    "test_system": test_system,
                    "dev_system": dev_system,
                    "train_systems": train_systems,
                    "best_objective_value": study.best_value,
                    "n_layers": manual_config.n_layers,
                    "batch_size": manual_config.batch_size,
                    "scheduler_type": scheduler_type,
                    "early_stopping": tuner.early_stopping,
                    "es_patience": best_params.get("es_patience", 15),
                    "es_min_delta": best_params.get("es_min_delta", 1e-4),
                }
            )

            print(f"\nBest params for test={test_system}, dev={dev_system}:")
            print(best_params_to_save)
            print(f"Best objective value: {study.best_value}")

            best_model.save(os.path.join(result_dir, "best_model_dict.pt"))
            save_json(
                best_params_to_save,
                os.path.join(result_dir, "best_params.json"),
            )

            # 在测试集上评估
            test_metrics = evaluate_on_test(
                best_model, x_test, test_df, result_dir
            )

            print(
                f"Test Accuracy: {test_metrics['test_accuracy']:.4f}  |  "
                f"Test Macro-F1: {test_metrics['test_macro_f1']:.4f}"
            )

            # 记录汇总
            result_entry = {
                "test_system": test_system,
                "dev_system": dev_system,
                "train_systems": train_systems,
                "best_objective_value": study.best_value,
                "test_accuracy": test_metrics["test_accuracy"],
                "test_macro_f1": test_metrics["test_macro_f1"],
            }
            result_entry.update(best_params)
            all_results.append(result_entry)

            # 每个 test_system 完成后保存一次汇总（增量写入防止丢失）
            summary_path = os.path.join(result_root, "cv_summary.json")
            temp_path = summary_path + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            os.replace(temp_path, summary_path)

            # 同时保存 CSV 版本
            summary_csv = os.path.join(result_root, "cv_summary.csv")
            pd.DataFrame(all_results).to_csv(summary_csv, index=False)

    print(f"\n{'=' * 60}")
    print(f"交叉验证调参全部完成！共 {len(all_results)} 个组合。")
    print(f"结果保存在: {result_root}")
    print(f"汇总文件: {os.path.join(result_root, 'cv_summary.json')}")
    print(f"汇总表格: {os.path.join(result_root, 'cv_summary.csv')}")

if __name__ == "__main__":
    run_cv(
        systems_to_run=['Co-Ni-Al','Fe-Co-Cr','Fe-Ni-Al'],
        tuning_config=TuningConfig(repeat=5,n_trials=20),
        scheduler_type="cosine",
    )
