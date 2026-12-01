"""
对某一个体系进行调参（没有test集）
- 10个体系中9个作为训练集
- 用户指定的1个体系作为验证集
"""
import os
from typing import Literal

import pandas as pd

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


def split_systems_limited(
    dev_sys: str,
    all_systems: list[str] = SYSTEMS,
) -> tuple[list[str], list[str]]:
    """
    将体系划分为训练集和验证集（没有测试集）
    
    Args:
        dev_sys: 作为验证集的体系名称
        all_systems: 所有体系列表
        
    Returns:
        train_sys: 训练集体系列表（9个）
        dev_sys_list: 验证集体系列表（1个）
    """
    if dev_sys not in all_systems:
        raise ValueError(f"Unknown ternary system: {dev_sys}. Available: {all_systems}")
    
    train_sys = [s for s in all_systems if s != dev_sys]
    dev_sys_list = [dev_sys]
    
    return train_sys, dev_sys_list


def run(
    dev_system: str = 'Co-Ni-Cr',
    manual_config: ManualConfig = ManualConfig(),
    tuning_config: TuningConfig = TuningConfig(),
    scheduler_type: Literal["cosine", "plateau"] = "cosine",
    best_params_path: str | None = None,
) -> None:
    """
    对指定体系进行调参（该体系作为验证集，其余9个体系作为训练集）
    
    Args:
        dev_system: 作为验证集的体系名称
        manual_config: 手动配置
        tuning_config: 调参配置（包含 early_stopping 设置）
        scheduler_type: 学习率衰减器类型
        best_params_path: 历史最优参数路径（用于缩小搜索空间）
    """
    dataset_path = os.path.join(SCRIPT_DIR, "dataset/All_in_onehot.csv")
    result_root = os.path.join(SCRIPT_DIR, "The_limited_result")

    data = pd.read_csv(dataset_path)

    previous_best_params = None
    if best_params_path is not None and os.path.exists(best_params_path):
        import json
        with open(best_params_path, "r") as f:
            previous_best_params = json.load(f)
        print(f"Loaded previous best params from: {best_params_path}")

    search_space = build_search_space(previous_best_params, n_layers=manual_config.n_layers)

    train_sys, dev_sys_list = split_systems_limited(
        dev_sys=dev_system,
        all_systems=SYSTEMS,
    )

    print(
        f"\n{'=' * 60}\n"
        f"开始对 {dev_system} 体系进行调参（无测试集）\n"
        f"train_sys ({len(train_sys)}个): {train_sys}\n"
        f"dev_sys (1个): {dev_sys_list}\n"
        f"scheduler: {scheduler_type}\n"
        f"early_stopping: {ManualConfig().early_stopping}\n"
        f"{'=' * 60}"
    )

    x_train, y_train, x_dev, y_dev, x_test, test_df, scaler = prepare_data(
        data=data,
        feature_cols=manual_config.feature_cols,
        target_cols=manual_config.target_cols,
        train_sys=train_sys,
        dev_sys=dev_sys_list,
        test_sys=[],  # 没有测试集
    )

    tuner = OptunaModelTuner(
        tuning_config=tuning_config,
        search_space=search_space,
        result_root=result_root,
        ternary_system=dev_system,
        n_layers=manual_config.n_layers,
        batch_size=manual_config.batch_size,
        scheduler_type=scheduler_type,
    )

    best_model, best_params, study = tuner.fit(x_train, y_train, x_dev, y_dev)

    result_dir = os.path.join(result_root, f'{dev_system}_limited')
    os.makedirs(result_dir, exist_ok=True)

    best_params_to_save = dict(best_params)
    best_params_to_save.update(
        {
            "train_sys": train_sys,
            "dev_sys": dev_sys_list,
            "test_sys": [],
            "best_objective_value": study.best_value,
            "n_layers": manual_config.n_layers,
            "batch_size": manual_config.batch_size,
            "scheduler_type": scheduler_type,
            "early_stopping": tuner.early_stopping,
            "es_patience": best_params.get("es_patience", 15),
            "es_min_delta": best_params.get("es_min_delta", 1e-4),
        }
    )

    print("Best params:")
    print(best_params_to_save)
    print("Best objective value:")
    print(study.best_value)

    best_model.save(os.path.join(result_dir, "best_model_dict.pt"))
    save_json(best_params_to_save, os.path.join(result_dir, "best_params.json"))

    print(f"\n结果已保存到: {result_dir}")


if __name__ == "__main__":
    run(
        dev_system='Fe-Co-Cr',
        tuning_config=TuningConfig(),
        scheduler_type="cosine",
    )
