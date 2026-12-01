import os.path
import random

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import torch
import torch.nn as nn
import json
from typing import Union
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from copy import deepcopy

from Model import UnifiedModel

# torch.manual_seed(1045467661797439)


class Model:
    """
    兼容旧接口的包装类，内部使用 UnifiedModel
    """

    def __init__(
            self,
            lr: float = 1e-3,
            weight_decay=1e-2,
            batch_size: int = 32,
            patience: int = 5,
            hidden_size: list = [128, 256, 256, 128],
            epoch: int = 500,
            drop_out: Union[float, list] = 0.1,
            predict_sys: str = None,
            min_delta: float = None,

            # =========================
            # 新增参数
            # =========================
            activation: str = 'ReLU',
            loss_name: str = 'CrossEntropyLoss',
            scheduler_type: str = 'cosine',
            T_max_inv: int = 1,
            factor: float = 0.5,
            min_lr: float = 5e-5,
            
            # =========================
            # 早停参数
            # =========================
            early_stopping: bool = False,
            es_patience: int = 15,
            es_min_delta: float = 1e-4,
    ) -> None:
        # 转换参数名以适配 UnifiedModel
        self.unified_model = UnifiedModel(
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epoch=epoch,
            hidden_size=hidden_size,
            drop_out=drop_out,
            predict_sys=predict_sys,
            min_delta=min_delta if min_delta is not None else 1e-4,
            activation=activation,
            loss_name=loss_name,
            scheduler_type=scheduler_type,
            T_max_inv=T_max_inv,
            patience=patience,
            factor=factor,
            min_lr=min_lr,
            early_stopping=early_stopping,
            es_patience=es_patience,
            es_min_delta=es_min_delta,
        )
        self.predict_sys = predict_sys
        self.device = self.unified_model.device

    def fit(
            self,
            x,
            y,
            x_dev=None,
            y_dev=None,
            x_test=None,
            y_test=None,
            verbose: bool = True
    ) -> dict[str, list]:
        return self.unified_model.fit(
            x=x,
            y=y,
            x_dev=x_dev,
            y_dev=y_dev,
            x_test=x_test,
            y_test=y_test,
            verbose=verbose,
        )

    def predict(self, x):
        return self.unified_model.predict(x)

    def load(self, path):
        # 简单实现：直接加载完整模型
        import torch
        self.unified_model.net = torch.load(path, map_location=self.device)
        self.unified_model.net.to(self.device)

    def load_state(self, path):
        # 兼容新格式
        state = torch.load(path, map_location=self.device)
        if isinstance(state, dict) and "model_state_dict" in state:
            input_size = self.unified_model.hidden_size[0] if self.unified_model.hidden_size else 128
            output_size = 3  # 默认输出维度
            self.unified_model.load(path, input_size, output_size)
        elif isinstance(state, dict) and "model_state_dict" not in state:
            # 旧格式：直接是 state_dict
            if self.unified_model.net is None:
                # 需要先初始化网络
                pass
            else:
                self.unified_model.net.load_state_dict(state)
                self.unified_model.net.to(self.device)
        else:
            # 完整模型
            self.unified_model.net = state
            self.unified_model.net.to(self.device)


def save(
        rar_df: pd.DataFrame,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        score: float,
        path: str,
        t_sys,
        model:Model
):

    raw_df = deepcopy(rar_df)

    raw_df[['p1', 'p2', 'p3']] = y_prob

    raw_df['prediction'] = y_pred

    raw_df = raw_df.rename(
        columns={
            'n_phases': 'true',
            'Label binary': 'CALPHAD extrapolate'
        }
    )

    raw_df.to_csv(path + '/pred.csv', index=False)
    model.unified_model.save(path+'/model.pth')


def build_model_from_params(params: dict, predict_sys: str) -> Model:
    """从 best_params.json 中解析参数并创建 Model"""
    n_layers = params.get('n_layers', 4)
    hidden_size = [int(params[f"hidden_{i}"]) for i in range(n_layers)]
    drop_out = [params.get(f"drop_out_{i}", 0.1) for i in range(n_layers)]

    activation = "ReLU"
    loss_name = "CrossEntropyLoss"
    scheduler_type = params.get('scheduler_type', 'cosine')

    early_stopping = params.get('early_stopping', False)
    es_patience = params.get('es_patience', params.get('patience', 10))
    es_min_delta = params.get('es_min_delta', params.get('min_delta', 1e-4))

    return Model(
        hidden_size=hidden_size,
        lr=params['lr'],
        epoch=params.get('epoch', 500),
        batch_size=params.get('batch_size', 512),
        weight_decay=params['weight_decay'],
        drop_out=drop_out,
        predict_sys=predict_sys,
        min_delta=es_min_delta,
        activation=activation,
        loss_name=loss_name,
        scheduler_type=scheduler_type,
        T_max_inv=params.get('T_max_inv', 1),
        patience=es_patience,
        factor=params.get('factor', 0.5),
        min_lr=params.get('min_lr', 5e-5),
        early_stopping=early_stopping,
        es_patience=es_patience,
        es_min_delta=es_min_delta,
    )


def run_one_cv_fold(
    data: pd.DataFrame,
    params: dict,
    test_sys: str,
    result_root: str,
    feature: list,
    target: list,
):
    """对单个 CV fold 执行训练 + 预测 + 保存"""
    dev_dir_name = params.get('dev_system', 'unknown_dev')
    result_path = os.path.join(result_root, test_sys, f"dev_{dev_dir_name}")
    os.makedirs(result_path, exist_ok=True)

    # --- 兼容两种 key 命名 ---
    train_sys = params.get('train_systems', params.get('train_sys', []))
    dev_sys = params.get('dev_system', params.get('dev_sys', None))
    # dev_sys 可能是单个字符串或列表
    if isinstance(dev_sys, str):
        dev_sys = [dev_sys]
    elif dev_sys is None:
        dev_sys = []

    print(f"\n{'=' * 50}")
    print(f"test={test_sys}  dev={dev_dir_name}")
    print(f"train_sys({len(train_sys)}): {train_sys}")
    print(f"dev_sys: {dev_sys}")
    print(f"{'=' * 50}")

    # --- 数据划分 ---
    mask_train = data['ternary_system'].isin(train_sys)
    mask_dev = data['ternary_system'].isin(dev_sys)
    mask_test = data['ternary_system'].isin([test_sys])

    X_train = data.loc[mask_train, feature].values
    y_train = data.loc[mask_train, target].values
    X_dev = data.loc[mask_dev, feature].values
    y_dev = data.loc[mask_dev, target].values
    X_test = data.loc[mask_test, feature].values
    y_test = data.loc[mask_test, target].values
    test_df = data.loc[mask_test].copy()

    # --- 标准化 ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    if len(X_dev) > 0:
        X_dev = scaler.transform(X_dev)
    X_test = scaler.transform(X_test)

    # --- 训练 ---
    model = build_model_from_params(params, test_sys)
    out_dict = model.fit(
        X_train, y_train,
        x_dev=X_dev if len(X_dev) > 0 else None,
        y_dev=y_dev if len(y_dev) > 0 else None,
        x_test=X_test,
        y_test=y_test,
    )

    train_loss = out_dict['train_loss']
    dev_loss = out_dict['dev_loss']
    test_loss = out_dict['test_loss']

    # --- 预测 & 评估 ---
    y_prob: np.ndarray = model.predict(X_test)
    y_pred = y_prob.argmax(axis=1) + 1
    score = accuracy_score(test_df['n_phases'].values, y_pred)

    print(f"Accuracy: {score:.4f}")

    # --- loss 曲线 ---
    plt.figure()
    plt.plot(train_loss, label='Train Loss')
    if test_loss:
        plt.plot(test_loss, label='Test Loss')
    if dev_loss:
        plt.plot(dev_loss, label='Dev Loss')
        the_minest = np.argmin(dev_loss)
        plt.axvline(the_minest, color='red', linestyle='-', linewidth=0.5)
    plt.legend()
    plt.savefig(os.path.join(result_path, 'loss.png'))
    plt.close()

    # --- 保存预测 & 模型 ---
    save(test_df[feature + ['n_phases']], y_pred, y_prob, float(score),
         result_path, [test_sys], model)

    # 保存一份分数方便汇总
    with open(os.path.join(result_path, 'score.json'), 'w') as f:
        json.dump({
            'test_sys': test_sys,
            'dev_sys': dev_dir_name,
            'accuracy': float(score),
        }, f, indent=2)

    return score


if __name__ == '__main__':

    data = pd.read_csv(os.path.join(SCRIPT_DIR, './dataset/All_in_onehot.csv'))

    CV_RESULT_ROOT = os.path.join(SCRIPT_DIR, './cv_with_es')
    RETRAIN_ROOT = os.path.join(SCRIPT_DIR, './cv_result_bak/retrain')

    feature = [
        'T', 'Fe', 'Co', 'Ni', 'Cr', 'Al',
        'GSmagmom range', 'GSmagmom mean',
        'GSmagmom avg_dev', 'GSvolume_pa range',
        'GSvolume_pa mean',
        'GSvolume_pa avg_dev', 'MendeleevNumber range',
        'MendeleevNumber mean',
        'MendeleevNumber avg_dev', 'NdValence range',
        'NdValence mean',
        'NdValence avg_dev', 'NdUnfilled range',
        'NdUnfilled mean',
        'NdUnfilled avg_dev', 'NsValence range',
        'NsValence mean',
        'NsValence avg_dev', 'NsUnfilled range',
        'NsUnfilled mean',
        'NsUnfilled avg_dev', 'SpaceGroupNumber range',
        'SpaceGroupNumber mean',
        'SpaceGroupNumber avg_dev', 'Column range',
        'Column mean',
        'Column avg_dev', 'Row range',
        'Row mean', 'Row avg_dev',
        'Electronegativity range',
        'Electronegativity mean',
        'Electronegativity avg_dev',
        'Cp_mean', 'Cp_avgdev',
        'H_mean', 'H_avgdev',
        'S_mean', 'S_avgdev'
    ] + ['G binary', 'Label binary', 'G_BCC']+['Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr', 'Fe-Co-Al',
       'Fe-Co-Cr', 'Fe-Co-Ni', 'Fe-Cr-Al', 'Fe-Ni-Al', 'Fe-Ni-Cr', 'Ni-Cr-Al']

    target = ['n_phase1', 'n_phase2', 'n_phase3']

    systems = [
        'Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr',
        'Fe-Co-Al', 'Fe-Co-Cr',
        'Fe-Co-Ni', 'Fe-Cr-Al',
        'Fe-Ni-Al', 'Fe-Ni-Cr',
        'Ni-Cr-Al'
    ]

    all_result = {}

    for sys in systems:
        sys_cv_dir = os.path.join(CV_RESULT_ROOT, sys)
        if not os.path.isdir(sys_cv_dir):
            print(f"[跳过] 未找到 {sys} 的 CV 结果目录: {sys_cv_dir}")
            continue

        # 找到所有 dev_* 子文件夹
        dev_dirs = [
            d for d in os.listdir(sys_cv_dir)
            if d.startswith('dev_') and os.path.isdir(os.path.join(sys_cv_dir, d))
        ]

        if not dev_dirs:
            print(f"[跳过] {sys} 下没有 dev_* 子文件夹")
            continue

        sys_result = {}
        for dev_name in sorted(dev_dirs):
            params_path = os.path.join(sys_cv_dir, dev_name, 'best_params.json')
            if not os.path.exists(params_path):
                print(f"[跳过] 未找到 {params_path}")
                continue

            with open(params_path, 'r') as f:
                params = json.load(f)

            score = run_one_cv_fold(
                data=data,
                params=params,
                test_sys=sys,
                result_root=RETRAIN_ROOT,
                feature=feature,
                target=target,
            )
            sys_result[dev_name] = score

        all_result[sys] = sys_result

    # --- 汇总 ---
    summary = {}
    for sys_name, devs in all_result.items():
        scores = list(devs.values())
        summary[sys_name] = {
            'folds': devs,
            'mean': round(float(np.mean(scores)), 4),
            'std': round(float(np.std(scores)), 4),
        }
        print(f"{sys_name}: mean={summary[sys_name]['mean']:.4f}  std={summary[sys_name]['std']:.4f}")

    summary_path = os.path.join(RETRAIN_ROOT, 'cv_summary.json')
    os.makedirs(RETRAIN_ROOT, exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n汇总结果已保存到: {summary_path}")