import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
from concurrent.futures import ProcessPoolExecutor

from config import SearchSpace, TrainConfig, TuningConfig,ManualConfig
from train import Model, run_single_training


class OptunaModelTuner:
    def __init__(
        self,
        tuning_config: TuningConfig,
        search_space: SearchSpace,
        result_root: str,
        ternary_system: str,
        n_layers: int,
        batch_size: int,
        scheduler_type: str = "cosine",
    ) -> None:
        self.tuning_config = tuning_config
        self.search_space = search_space
        self.ternary_system = ternary_system
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.scheduler_type = scheduler_type
        # 是否开启早停（从配置读取）
        self.early_stopping = ManualConfig().early_stopping

        self.study: Optional[optuna.Study] = None
        self.best_model: Optional[Model] = None
        self.best_params: Optional[Dict[str, Any]] = None

        self.result_dir = os.path.join(result_root, ternary_system)
        self.result_csv = os.path.join(self.result_dir, f"{n_layers}_trace.csv")
        self.study_db = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "optuna_temp",
            f"{ternary_system}_study.db",
        )

        os.makedirs(self.result_dir, exist_ok=True)
        os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "optuna_temp"), exist_ok=True)

    def suggest_train_config(self, trial: optuna.Trial) -> TrainConfig:
        sp = self.search_space

        lr = trial.suggest_float("lr", sp.lr[0], sp.lr[1], log=sp.lr[2])
        weight_decay = trial.suggest_float(
            "weight_decay", sp.weight_decay[0], sp.weight_decay[1], log=sp.weight_decay[2]
        )
        drop_out = [
            trial.suggest_float(f"drop_out_{i}", sp.drop_out[0], sp.drop_out[1])
            for i in range(self.n_layers)
        ]
        hidden_size = [
            trial.suggest_int(f"hidden_{i}", sp.hidden_size[0], sp.hidden_size[1], log=sp.hidden_size[2])
            for i in range(self.n_layers)
        ]
        epoch = trial.suggest_int("epoch", sp.epoch[0], sp.epoch[1], step=sp.epoch[2])

        # 根据选择的学习率衰减器类型选择参数
        if self.scheduler_type == "cosine":
            T_max_inv = trial.suggest_int(
                "T_max_inv", sp.T_max_inv[0], sp.T_max_inv[1], step=sp.T_max_inv[2]
            )
            patience = 10
            factor = 0.5
        elif self.scheduler_type == "plateau":
            patience = trial.suggest_int(
                "patience", sp.patience[0], sp.patience[1], step=sp.patience[2]
            )
            factor = trial.suggest_float("factor", sp.factor[0], sp.factor[1])
            T_max_inv = 1
        else:
            T_max_inv = 1
            patience = 10
            factor = 0.5

        # 早停参数调优（根据配置决定是否开启）
        if self.early_stopping:
            es_patience = trial.suggest_int(
                "es_patience", sp.es_patience[0], sp.es_patience[1], step=sp.es_patience[2]
            )
            es_min_delta = trial.suggest_float(
                "es_min_delta", sp.es_min_delta[0], sp.es_min_delta[1], log=sp.es_min_delta[2]
            )
        else:
            es_patience = 15
            es_min_delta = 1e-4

        return TrainConfig(
            lr=lr,
            weight_decay=weight_decay,
            batch_size=self.batch_size,
            epoch=epoch,
            hidden_size=hidden_size,
            drop_out=drop_out,
            scheduler_type=self.scheduler_type,
            T_max_inv=T_max_inv,
            patience=patience,
            factor=factor,
            early_stopping=self.early_stopping,
            es_patience=es_patience,
            es_min_delta=es_min_delta,
        )

    def _save_trial_result(
        self,
        trial: optuna.Trial,
        objective_value: float,
        mean_dev_loss: float,
        std_dev_loss: float,
        mean_acc: float,
        per_repeat_stats: Optional[List[Dict[str, float]]] = None,
    ) -> None:
        import pandas as pd

        params = trial.params
        max_layers = self.n_layers

        row: Dict[str, Any] = {
            "trial_number": trial.number,
            "objective_value": objective_value,
            "mean_dev_score": mean_dev_loss,
            "std_dev_score": std_dev_loss,
            "mean_acc": mean_acc,
            "beta": self.tuning_config.beta,
            "alpha": self.tuning_config.alpha,
            "epoch": params.get("epoch", 50),
            "scheduler_type": self.scheduler_type,
        }
        row.update(params)

        for i in range(max_layers):
            row.setdefault(f"hidden_{i}", None)
            row.setdefault(f"drop_out_{i}", None)

        if per_repeat_stats is not None:
            for rep_idx, rep_stats in enumerate(per_repeat_stats):
                row[f"rep_{rep_idx}_final_loss"] = rep_stats["final_loss"]
                row[f"rep_{rep_idx}_last5_std"] = rep_stats["last5_std"]

        df_new = pd.DataFrame([row])
        if os.path.exists(self.result_csv):
            df_old = pd.read_csv(self.result_csv)
            df_new = pd.concat([df_old, df_new], ignore_index=True)
        df_new.to_csv(self.result_csv, index=False)

    def objective(
        self,
        trial: optuna.Trial,
        x: np.ndarray,
        y: np.ndarray,
        x_dev: np.ndarray,
        y_dev: np.ndarray,
    ) -> float:
        train_config = self.suggest_train_config(trial)

        args_list = [
            (train_config, x, y, x_dev, y_dev, self.tuning_config.alpha, self.tuning_config.beta)
            for _ in range(self.tuning_config.repeat)
        ]

        if self.tuning_config.n_workers == 1 or self.tuning_config.repeat == 1:
            results = [run_single_training(args) for args in args_list]
        else:
            with ProcessPoolExecutor(max_workers=self.tuning_config.n_workers) as executor:
                results = list(executor.map(run_single_training, args_list))

        score_list = [dev_score for dev_score, _, _, _ in results]
        loss_curve_list = [dev_curve for _, dev_curve, _, _ in results]
        acc_list = [acc for _, _, acc, _ in results]
        mean_dev_score = float(np.mean(score_list))
        acc_gap = float(np.max(score_list) - np.min(score_list))
        mean_acc = float(np.mean(acc_list))

        per_repeat_stats = []
        for curve in loss_curve_list:
            final = float(curve[-1])
            last5_std = float(np.std(curve[-5:]))
            per_repeat_stats.append({"final_loss": final, "last5_std": last5_std})

        print(mean_dev_score)
        objective_value = self.tuning_config.alpha*mean_dev_score - self.tuning_config.gamma*acc_gap

        self._save_trial_result(
            trial=trial,
            objective_value=float(objective_value),
            mean_dev_loss=mean_dev_score,
            std_dev_loss=acc_gap,
            mean_acc=mean_acc,
            per_repeat_stats=per_repeat_stats,
        )

        return float(objective_value)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_dev: np.ndarray,
        y_dev: np.ndarray,
    ) -> Tuple[Model, Dict[str, Any], optuna.Study]:
        # 采用贝叶斯优化算法
        sampler = optuna.samplers.TPESampler()

        self.study = optuna.create_study(
            direction="maximize",
            study_name=f"{self.ternary_system}_study",
            storage=f"sqlite:///{self.study_db}",
            load_if_exists=self.tuning_config.load_if_exists,
            sampler=sampler,
        )
        try:
            self.study.optimize(
                lambda trial: self.objective(trial, x, y, x_dev, y_dev),
                n_trials=self.tuning_config.n_trials,
                timeout=self.tuning_config.timeout,
                n_jobs=self.tuning_config.n_jobs,
            )
        except KeyboardInterrupt:
            print('Interrupted by user,try to save')
        self.best_params = dict(self.study.best_params)
        best_train_config = self._params_to_train_config(self.best_params)

        self.best_model = Model(best_train_config)
        self.best_model.fit(x, y, x_dev, y_dev, verbose=True)

        return self.best_model, self.best_params, self.study

    def _params_to_train_config(self, params: Dict[str, Any]) -> TrainConfig:
        n = self.n_layers
        hidden_size = [params[f"hidden_{i}"] for i in range(n)]
        drop_out = [params.get(f"drop_out_{i}", 0.1) for i in range(n)]
        
        # 根据选择的学习率衰减器类型设置参数
        if self.scheduler_type == "cosine":
            T_max_inv = int(params.get("T_max_inv", 1))
            patience = 10
            factor = 0.5
        elif self.scheduler_type == "plateau":
            patience = int(params.get("patience", 10))
            factor = params.get("factor", 0.5)
            T_max_inv = 1
        else:
            T_max_inv = 1
            patience = 10
            factor = 0.5

        # 早停参数
        es_patience = int(params.get("es_patience", 15))
        es_min_delta = params.get("es_min_delta", 1e-4)

        return TrainConfig(
            lr=params["lr"],
            weight_decay=params["weight_decay"],
            batch_size=self.batch_size,
            epoch=params.get("epoch", 50),
            hidden_size=hidden_size,
            drop_out=drop_out,
            scheduler_type=self.scheduler_type,
            T_max_inv=T_max_inv,
            patience=patience,
            factor=factor,
            early_stopping=self.tuning_config.early_stopping,
            es_patience=es_patience,
            es_min_delta=es_min_delta,
        )
