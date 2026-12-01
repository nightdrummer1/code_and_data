"""
Refactored Optuna tuning script for ternary-system phase classification.

所有核心模块已拆分到独立文件：
- config.py : 配置类 (TrainConfig / TuningConfig / SearchSpace / ManualConfig)
- train.py  : 训练逻辑 (Model / run_single_training / caluc_std)
- data.py   : 数据处理 (split_systems / prepare_data / build_search_space / IO)
- tuner.py  : Optuna 封装 (OptunaModelTuner)
- runner.py : 统一入口 (run())

旧的 optuna_bak.py 现仅作向后兼容保留。
"""

import json
import os

import pandas as pd

from config import ManualConfig, SearchSpace, TrainConfig, TuningConfig
from data import (
    NORMAL_SYS,
    ODD_SYS,
    SYSTEMS,
    build_search_space,
    prepare_data,
    save_json,
    save_prediction,
    split_systems,
)
from tuner import OptunaModelTuner
from train import Model, caluc_std, run_single_training


def main() -> None:
    SCRIPT_DIR = __file__ and __file__.rsplit(os.sep, 1)[0] or "."
    dataset_path = os.path.join(SCRIPT_DIR, "dataset/All_in_onehot.csv")
    result_root = os.path.join(SCRIPT_DIR, "optuna_result")

    n_layers = 4
    batch_size = 512

    data = pd.read_csv(dataset_path)

    tuning_config = TuningConfig(
        n_trials=50,
        timeout=None,
        repeat=10,
        n_workers=5,
        beta=5.0,
        load_if_exists=True,
    )

    feature_cols = [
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
    target_cols = ["n_phase1", "n_phase2", "n_phase3"]

    for test_system in SYSTEMS:
        best_params_path = None
        train_sys, dev_sys, test_sys = split_systems(
            test_sys=test_system,
            normal_sys=NORMAL_SYS,
            odd_sys=ODD_SYS,
        )

        if best_params_path is None:
            search_space = build_search_space(n_layers=n_layers)
        else:
            with open(best_params_path, "r") as f:
                previous_best_params = json.load(f)
            print(previous_best_params)
            search_space = build_search_space(previous_best_params, n_layers=n_layers)

        print(
            f"\n开始对 {test_system} 体系进行调参"
            f"\ntrain_sys: {train_sys}"
            f"\ndev_sys: {dev_sys}"
            f"\ntest_sys: {test_sys}\n"
        )

        x_train, y_train, x_dev, y_dev, x_test, test_df, _ = prepare_data(
            data=data,
            feature_cols=feature_cols,
            target_cols=target_cols,
            train_sys=train_sys,
            dev_sys=dev_sys,
            test_sys=test_sys,
        )

        tuner = OptunaModelTuner(
            tuning_config=tuning_config,
            search_space=search_space,
            result_root=result_root,
            ternary_system=test_system,
            n_layers=n_layers,
            batch_size=batch_size,
        )

        best_model, best_params, study = tuner.fit(x_train, y_train, x_dev, y_dev)

        result_dir = os.path.join(result_root, test_system)
        os.makedirs(result_dir, exist_ok=True)

        best_params_to_save = dict(best_params)
        best_params_to_save.update(
            {
                "train_sys": train_sys,
                "dev_sys": dev_sys,
                "test_sys": test_sys,
                "best_objective_value": study.best_value,
                "n_layers": n_layers,
                "batch_size": batch_size,
            }
        )

        print("Best params:")
        print(best_params_to_save)
        print("Best objective value:")
        print(study.best_value)

        best_model.save(os.path.join(result_dir, "best_model_dict.pt"))
        save_json(best_params_to_save, os.path.join(result_dir, "best_params.json"))

        y_prob = best_model.predict(x_test)
        save_prediction(test_df, y_prob, result_dir)


if __name__ == "__main__":
    main()
