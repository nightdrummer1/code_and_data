from typing import Tuple,Optional,Literal
from dataclasses import dataclass


@dataclass
class BaseSearchSpace:
    lr: Tuple[float, float, bool] = (1e-4, 1e-1, True)
    weight_decay: Tuple[float, float, bool] = (1e-6, 1e-1, True)
    drop_out: Tuple[float, float,float] = (0.0, 0.4,0.05)
    hidden_size: Tuple[int, int, bool] = (20,500,20)
    epoch: Tuple[int, int, int] = (100, 2500, 200)

@dataclass
class EarlyStoppingSearchSpace(BaseSearchSpace):
    es_patience: Tuple[int, int, int] = (5, 30, 1)
@dataclass
class NormalSearchSpace(BaseSearchSpace):
    pass

@dataclass
class BaseTuningConfig:
    n_trials: int = 35
    timeout: Optional[int] = None
    repeat: int = 1
    n_workers: int = -1
    n_jobs: int = 1
    load_if_exists: bool = True

@dataclass
class ManualConfig:
    early_stopping: Optional[bool] = False
    n_layers: int = 3
    batch_size: int = 32000
    scheduler: Optional[Literal["cosine", "plateau"]] = None