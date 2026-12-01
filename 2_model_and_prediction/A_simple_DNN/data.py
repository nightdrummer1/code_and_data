import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import ManualConfig, SearchSpace


def split_systems(
    test_sys: str,
    normal_sys: List[str],
    odd_sys: List[str],
) -> Tuple[List[str], List[str], List[str]]:
    rng = random.Random()
    # if test_sys in normal_sys:
    #     p_to_p={
    #         'Co-Ni-Cr':'Co-Cr-Al',
    #         'Fe-Ni-Al':"Fe-Co-Al",
    #         # "Fe-Ni-Cr": 'Fe-Co-Cr', #'Co-Ni-Cr'
    #         # 'Fe-Co-Cr' : "Fe-Ni-Cr"
    #     }
    #     dev_sys = [p_to_p[test_sys]] if test_sys in p_to_p else ['Co-Cr-Al'] if test_sys != 'Co-Cr-Al' else['Fe-Cr-Al']
    #     train_sys = [s for s in normal_sys + odd_sys if s not in dev_sys and s != test_sys]
    # elif test_sys in odd_sys:
    #     p_to_p_local = {
    #         'Co-Ni-Al': 'Fe-Cr-Al',
    #         'Fe-Cr-Al': 'Co-Ni-Al'
    #     }
    #     dev_sys = [p_to_p_local[test_sys]] if test_sys != 'Ni-Cr-Al' else ['Fe-Cr-Al', 'Co-Ni-Al']
    #     train_sys = list(normal_sys) + [i for i in odd_sys if i not in dev_sys and i != test_sys]
    # else:
    #     raise ValueError(f"Unknown ternary system: {test_sys}")
    p_to_p = {
    "Co-Cr-Al": "Fe-Cr-Al",
    "Co-Ni-Al": "Fe-Co-Ni",
    "Co-Ni-Cr": "Co-Ni-Al",
    "Fe-Co-Al": "Fe-Co-Cr",
    "Fe-Co-Cr": "Fe-Ni-Cr",
    "Fe-Co-Ni": "Fe-Ni-Cr",
    "Fe-Cr-Al": "Fe-Co-Ni",
    "Fe-Ni-Al": "Fe-Cr-Al",
    "Fe-Ni-Cr": "Fe-Cr-Al",
    "Ni-Cr-Al": "Fe-Co-Ni"
    }
    dev_sys = p_to_p[test_sys]
    train_sys = [i for i in SYSTEMS if i !=test_sys and i !=dev_sys]
    return train_sys, [dev_sys], [test_sys]


def prepare_data(
    data: pd.DataFrame,
    feature_cols: Sequence[str],
    target_cols: Sequence[str],
    train_sys: Sequence[str],
    dev_sys: Sequence[str],
    test_sys: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, StandardScaler]:
    train_df = data[data["ternary_system"].isin(train_sys)].copy()
    dev_df = data[data["ternary_system"].isin(dev_sys)].copy()
    test_df = data[data["ternary_system"].isin(test_sys)].copy()

    x_train = train_df[list(feature_cols)].values
    y_train = train_df[list(target_cols)].values
    x_dev = dev_df[list(feature_cols)].values
    y_dev = dev_df[list(target_cols)].values
    x_test = test_df[list(feature_cols)].values

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_dev = scaler.transform(x_dev)
    x_test = scaler.transform(x_test) if len(x_test) > 0 else x_test

    return x_train, y_train, x_dev, y_dev, x_test, test_df, scaler


def build_search_space(best_params: Optional[dict] = None, n_layers: int = 4) -> SearchSpace:
    if best_params is None:
        return SearchSpace(
            lr=(1e-5, 3e-3, True),
            weight_decay=(1e-6, 1e-2, True),
            drop_out=(0.0, 0.5),
            hidden_size=(64, 1024, True),
            T_max_inv=(1, 5, 1),
            epoch=(50, 500, 10),
        )

    def around_float(value, ratio=0.5, low_limit=None, high_limit=None, log=False):
        low = value * (1 - ratio)
        high = value * (1 + ratio)

        if low_limit is not None:
            low = max(low, low_limit)
        if high_limit is not None:
            high = min(high, high_limit)

        if log:
            low = max(low, 1e-12)

        return (low, high, log)

    def around_int(value, radius, step=1, low_limit=None, high_limit=None):
        low = value - radius
        high = value + radius

        if low_limit is not None:
            low = max(low, low_limit)
        if high_limit is not None:
            high = min(high, high_limit)

        low = int(low // step * step)
        high = int(high // step * step)

        return (low, high, step)

    return SearchSpace(
        lr=around_float(
            best_params["lr"],
            ratio=0.5,
            low_limit=1e-6,
            high_limit=1e-2,
            log=True,
        ),
        weight_decay=around_float(
            best_params["weight_decay"],
            ratio=0.8,
            low_limit=1e-8,
            high_limit=1e-1,
            log=True,
        ),
        drop_out=(
            max(0.0, min(best_params.get(f"drop_out_{i}", 0.3) for i in range(n_layers)) - 0.1),
            min(0.8, max(best_params.get(f"drop_out_{i}", 0.3) for i in range(n_layers)) + 0.1),
        ),
        hidden_size=(
            max(32, min(best_params[f"hidden_{i}"] for i in range(n_layers)) - 64),
            min(1024, max(best_params[f"hidden_{i}"] for i in range(n_layers)) + 64),
            True,
        ),
        T_max_inv=around_int(
            int(best_params.get("T_max_inv", 1)),
            radius=1,
            step=1,
            low_limit=1,
            high_limit=5,
        ),
        epoch=around_int(
            int(best_params.get("epoch", 100)),
            radius=50,
            step=10,
            low_limit=50,
            high_limit=500,
        ),
    )


def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def save_prediction(raw_df: pd.DataFrame, y_prob: np.ndarray, path: str) -> None:
    result_df = raw_df.copy()
    result_df[["p1", "p2", "p3"]] = y_prob
    result_df["prediction"] = np.argmax(y_prob, axis=1) + 1
    result_df.to_csv(os.path.join(path, "pred.csv"), index=False)


SYSTEMS = [
    "Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
    "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al",
]

NORMAL_SYS = [
    "Co-Cr-Al", "Co-Ni-Cr",
    "Fe-Co-Al", "Fe-Co-Cr", "Fe-Co-Ni",
    "Fe-Ni-Al", "Fe-Ni-Cr",
]

ODD_SYS = ["Fe-Cr-Al", "Co-Ni-Al", "Ni-Cr-Al"]
