from dataclasses import dataclass,fields
from typing import Tuple, List, Union
import numpy as np


@dataclass()
class TuningConfig:
    load_if_exists: bool = True
    n_trials: int = 100
    second_n_trials: int =100
    timeout: float = None
    n_jobs: int = 1
    n_worker:int = 4
    repeat :int = 10
    ...




@dataclass()
class FeatureImportanceConfig:
    leave : int = 10
    ...

@dataclass()
class SearchConfig:
    # 整数参数 (low, high, step)
    n_estimators: Tuple[int, int, int] = (50, 200, 50)
    # max_depth: Tuple[int, int, int] = (5, 30, 1)  # 注意：None 需单独处理（见注释）

    # 浮点参数 (low, high, step)
    max_samples: Tuple[float, float, float] = (0.2, 0.7, 0.1)
    # min_impurity_decrease: Tuple[float, float, float] = (0.001, 0.01, 0.001)
    def __dict__(self):
        grid_dict = {
           i.name :list(np.arange(i.default[0],i.default[1]+1e-6,i.default[2])) for i in fields(self.__class__)
        }
        return grid_dict


@dataclass()
class SecondSearchConfig:
    """更宽、更细的搜索范围"""
    n_estimators: Tuple[int, int, int] = (100, 400, 50)
    # max_depth: Tuple[int, int, int] = (10, 50, 1)

    max_samples: Tuple[float, float, float] = (0.2, 0.8, 0.1)
    # min_impurity_decrease: Tuple[float, float, float] = (0.01, 0.02, 0.001)
    def __dict__(self):
        grid_dict = {
           i.name :list(np.arange(i.default[0],i.default[1]+1e-6,i.default[2])) for i in fields(self.__class__)
        }
        return grid_dict

Ternary_systems = [
        'Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr',
        'Fe-Co-Al', 'Fe-Co-Cr',
        'Fe-Co-Ni', 'Fe-Cr-Al',
        'Fe-Ni-Al', 'Fe-Ni-Cr',
        'Ni-Cr-Al']