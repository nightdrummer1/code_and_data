from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from torch import Tensor
from Model import UnifiedModel
from config import TrainConfig


class Model:
    """
    适配 TrainConfig 的包装类，内部使用 UnifiedModel
    """

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.unified_model = UnifiedModel(
            lr=config.lr,
            weight_decay=config.weight_decay,
            batch_size=config.batch_size,
            epoch=config.epoch,
            hidden_size=config.hidden_size,
            drop_out=config.drop_out,
            scheduler_type=config.scheduler_type,
            T_max_inv=config.T_max_inv,
            patience=config.patience,
            factor=config.factor,
            min_lr=config.min_lr,
            early_stopping=config.early_stopping,
            es_patience=config.es_patience,
            es_min_delta=config.es_min_delta,
        )

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_dev: Optional[np.ndarray] = None,
        y_dev: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> Tuple[List[float], Optional[List[float]]]:
        result = self.unified_model.fit(
            x=x,
            y=y,
            x_dev=x_dev,
            y_dev=y_dev,
            verbose=verbose,
        )
        return result["train_loss"], result["dev_loss"] if result["dev_loss"] else None

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.unified_model.predict(x)

    def save(self, path: str) -> None:
        self.unified_model.save(path)

    def load(self, path: str, input_size: int, output_size: int) -> None:
        self.unified_model.load(path, input_size, output_size)


def run_single_training(args: Tuple[Any, ...]) -> Tuple[float, List[float], float,float]:
    train_config, x, y, x_dev, y_dev, alpha, beta = args

    model = Model(train_config)
    _, dev_loss_list = model.fit(x, y, x_dev, y_dev, verbose=False)

    if not dev_loss_list:
        raise RuntimeError("dev_loss_list is empty. Please provide dev set.")

    y_prob = model.predict(x_dev)
    y_true = np.argmax(y_dev, axis=1)
    y_pred = np.argmax(y_prob, axis=1)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    best_dev_score = acc
    return best_dev_score, dev_loss_list, acc,macro_f1


def caluc_std(loss_curve: list[float]) -> float:
    from utilis import ema

    loss_curve = np.array(loss_curve)
    ema_result = np.array(ema.EMA(loss_curve))
    diff = abs(loss_curve - ema_result)
    return float(np.std(diff[-5:]))
