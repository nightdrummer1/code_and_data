#coding=utf-8
import json
import os
from typing import Literal
import pandas as pd
from config import ManualConfig, TuningConfig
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_manufactured_result(
    result_root: str,
    test_system: str,
    manual_config: ManualConfig,
    train_sys: list[str],
    dev_sys: list[str],
    test_sys: list[str],
    best_objective_value: float,
) -> None:
    manufactured_dir = os.path.join(result_root, "manufactured")
    os.makedirs(manufactured_dir, exist_ok=True)

    result_file = os.path.join(manufactured_dir, f"{test_system}.json")

    last_count = 0
    records = []
    if os.path.exists(result_file) and os.path.getsize(result_file) > 0:
        with open(result_file, "r", encoding="utf-8") as f:
            try:
                records = json.load(f)
            except json.JSONDecodeError:
                records = []
        if records:
            last_count = records[-1].get("count", 0)

    current_count = last_count + 1
    tuning_config = TuningConfig()
    manual_record = {
        "count": current_count,
        "manual_config": {
            "n_layers": manual_config.n_layers,
            "batch_size": manual_config.batch_size,
            "scheduler_type": manual_config.scheduler_type,
            "early_stopping": manual_config.early_stopping,
            "feature_cols": manual_config.feature_cols,
            "target_cols": manual_config.target_cols,
        },
        "tuning_config": {
            'n_trials':tuning_config.n_trials,
            'timeout:':tuning_config.timeout,
            'repeat': tuning_config.repeat,
            'n_workers':tuning_config.n_workers,
            'beta': tuning_config.beta,
            'alpha':tuning_config.alpha,
            'load_if_exists': tuning_config.load_if_exists
        },
        "train_sys": train_sys,
        "dev_sys": dev_sys,
        "test_sys": test_sys,
        "best_objective_value": best_objective_value,
    }

    records.append(manual_record)

    temp_file = result_file + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(temp_file, result_file)

    print(f"手动调参结果已保存至: {result_file} (第{current_count}次)")


def run(
    systems_to_run: list[str] =SYSTEMS ,
    manual_config: ManualConfig = ManualConfig(),
    tuning_config: TuningConfig = TuningConfig(),
    scheduler_type: Literal["cosine", "plateau"] = ManualConfig().scheduler_type,
    best_params_path: str | None = None,
) -> None:
    dataset_path = os.path.join(SCRIPT_DIR, "dataset/All_in_onehot.csv")
    result_root = os.path.join(SCRIPT_DIR, "optuna_result")

    data = pd.read_csv(dataset_path)

    for test_system in systems_to_run:
        previous_best_params = None
        if best_params_path is not None and os.path.exists(best_params_path):
            import json

            with open(best_params_path, "r") as f:
                previous_best_params = json.load(f)
            print(previous_best_params)

        search_space = build_search_space(previous_best_params, n_layers=manual_config.n_layers)

        train_sys, dev_sys, test_sys = split_systems(
            test_sys=test_system,
            normal_sys=NORMAL_SYS,
            odd_sys=ODD_SYS,
        )

        if  os.path.exists(os.path.join(SCRIPT_DIR,f'optuna_temp/{test_sys[0]}'+'_study.db')):
            print('存在缓存，请注意')


        print(
            f"\n{'=' * 60}\n"
            f"开始对 {test_system} 体系进行调参\n"
            f"train_sys: {train_sys}\n"
            f"dev_sys:  {dev_sys}\n"
            f"test_sys: {test_sys}\n"
            f"scheduler: {scheduler_type}\n"
            f"{'=' * 60}"
        )

        x_train, y_train, x_dev, y_dev, x_test, test_df, _ = prepare_data(
            data=data,
            feature_cols=manual_config.feature_cols,
            target_cols=manual_config.target_cols,
            train_sys=train_sys,
            dev_sys=dev_sys,
            test_sys=test_sys,
        )
        tuner = OptunaModelTuner(
            tuning_config=tuning_config,
            search_space=search_space,
            result_root=result_root,
            ternary_system=test_system,
            n_layers=manual_config.n_layers,
            batch_size=manual_config.batch_size,
            scheduler_type=scheduler_type,
        )

        best_model, best_params, study = tuner.fit(x_train,y_train,x_dev,y_dev)

        result_dir = os.path.join(result_root, test_system)
        os.makedirs(result_dir, exist_ok=True)

        best_params_to_save = dict(best_params)
        best_params_to_save.update(
            {
                "train_sys": train_sys,
                "dev_sys": dev_sys,
                "test_sys": test_sys,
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

        y_prob = best_model.predict(x_test)
        save_prediction(test_df, y_prob, result_dir)

        save_manufactured_result(
            result_root=result_root,
            test_system=test_system,
            manual_config=manual_config,
            train_sys=train_sys,
            dev_sys=dev_sys,
            test_sys=test_sys,
            best_objective_value=study.best_value,
        )



if __name__ == "__main__":
    run()
