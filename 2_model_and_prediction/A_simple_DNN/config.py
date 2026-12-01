from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Literal

import torch


EARLY_STOPPING = True

@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 32
    epoch: int = 500
    hidden_size: List[int] = field(default_factory=lambda: [128, 256, 256, 128])
    drop_out: List[float] = field(default_factory=lambda: [0.1, 0.1, 0.1, 0.1])
    
    # 学习率衰减器配置
    scheduler_type: Literal["cosine", "plateau"] = "cosine"
    
    # CosineAnnealingLR 参数
    T_max_inv: int = 1
    
    # ReduceLROnPlateau 参数
    patience: int = 10
    factor: float = 0.5
    min_lr: float = 1e-6

    # 早停配置
    early_stopping: bool = True
    es_patience: int = 15
    es_min_delta: float = 1e-4

    # 损失函数配置
    class_weight: Optional[torch.Tensor] = None


@dataclass
class TuningConfig:
    n_trials: int = 50
    timeout: Optional[int] = None
    repeat: int = 10
    n_workers: int = 5
    n_jobs: int = 1      # optimize 内部并行数（SQLite 下建议 =1）
    beta: float = 0.0    # macro_f1 权重
    alpha: float = 1.  # accuracy 权重
    gamma:float = 0.5 # accuracy上下最大差权重
    load_if_exists: bool = True
    early_stopping = EARLY_STOPPING
    


@dataclass
class SearchSpace:
    lr: Tuple[float, float, bool] = (1e-4, 1e-1, True)
    weight_decay: Tuple[float, float, bool] = (1e-6, 1e-1, True)
    drop_out: Tuple[float, float] = (0.0, 0.5)
    hidden_size: Tuple[int, int, bool] = (64, 512, True)
    epoch: Tuple[int, int, int] = (50, 500, 25)
    
    # CosineAnnealingLR 参数空间
    T_max_inv: Tuple[int, int, int] = (1, 5, 1)
    
    # ReduceLROnPlateau 参数空间
    patience: Tuple[int, int, int] = (5, 20, 1)
    factor: Tuple[float, float] = (0.1, 0.8)

    # 早停参数空间
    es_patience: Tuple[int, int, int] = (5, 30, 1)
    es_min_delta: Tuple[float, float, bool] = (1e-5, 1e-3, True)


@dataclass
class ManualConfig:
    # 是否开启早停（手动选择）
    early_stopping: bool = EARLY_STOPPING

    n_layers: int = 4
    batch_size: int = 512
    
    # 学习率衰减器类型: "cosine" 或 "plateau"
    scheduler_type: Literal["cosine", "plateau"] = "cosine"
    
    feature_cols: List[str] = field(default_factory=lambda: [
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
        "G binary", "Label binary",'G_BCC'
    ])
    target_cols: List[str] = field(default_factory=lambda: ["n_phase1", "n_phase2", "n_phase3"])
