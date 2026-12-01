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


SEED = random.randint(0, 2**32 - 1)
# SEED = 3989117949
print(f"Use seed: {SEED}")
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)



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


if __name__ == '__main__':

    param_dir = f'./finallychosen'
    data = pd.read_csv(os.path.join(SCRIPT_DIR, './dataset/All_in_onehot.csv'))

    result_dict = {}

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
    ] + ['G binary', 'Label binary', 'G_BCC']

    target = ['n_phase1', 'n_phase2', 'n_phase3']

    systems = [
        'Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr',
        'Fe-Co-Al', 'Fe-Co-Cr',
        'Fe-Co-Ni', 'Fe-Cr-Al',
        'Fe-Ni-Al', 'Fe-Ni-Cr',
        'Ni-Cr-Al'
    ]

    for sys in ['Fe-Co-Ni']:
        param_path = os.path.join(param_dir, f'{sys}/best_params.json')

        with open(os.path.join(SCRIPT_DIR, param_path), 'r') as f :
            params = json.load(f)

        train_sys = params.get('train_sys',params.get('train_systems'))
        dev_sys = params.get('dev_sys',params.get('dev_system'))
        test_sys = params.get('test_sys',params.get('test_system',None))
        if isinstance(dev_sys, str):
            dev_sys = [dev_sys]
        if isinstance(test_sys, str):
            test_sys = [test_sys]




        RESULT_PATH = os.path.join(SCRIPT_DIR, f'../../results/simple_dnn/{sys}')

        if not os.path.exists(RESULT_PATH):
            os.makedirs(RESULT_PATH)

        data_dict: dict[str, pd.DataFrame] = {}
        mask_dict: dict[str, list] = {}

        mask_dict['train'] = data['ternary_system'].isin(train_sys).tolist()
        mask_dict['dev'] = data['ternary_system'].isin(dev_sys).tolist()
        mask_dict['test'] = data['ternary_system'].isin(test_sys).tolist()

        for split in ['train','dev', 'test']:
            data_dict[split] = data[mask_dict[split]].copy()

        X_train, y_train = (
            data_dict['train'][feature].values,
            data_dict['train'][target].values
        )

        X_dev, y_dev = data_dict['dev'][feature].values, data_dict['dev'][target].values
        X_test, y_test = (
            data_dict['test'][feature].values,
            data_dict['test'][target].values
        )

        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)
        X_dev = scaler.transform(X_dev)
        X_test = scaler.transform(X_test)

        n_layers = 0
        while f"hidden_{n_layers}" in params:
            n_layers += 1

        hidden_size = [int(params[f"hidden_{i}"]) for i in range(n_layers)]
        drop_out = [params.get(f"drop_out_{i}", 0.1) for i in range(n_layers)]

        # =========================
        # 激活 & 损失：固定 ReLU + CrossEntropyLoss
        # =========================
        activation = "ReLU"
        loss_name = "CrossEntropyLoss"
        scheduler_type = params.get('scheduler_type', 'cosine')

        # 早停参数：兼容新旧参数名
        # 如果 JSON 中没有 early_stopping 参数或其值为 False，则不开启早停
        early_stopping = params.get('early_stopping', False)
        es_patience = params.get('es_patience', params.get('patience', 10))
        es_min_delta = params.get('es_min_delta', params.get('min_delta', 1e-4))

        model = Model(
            hidden_size=hidden_size,
            lr=params['lr'],
            epoch=params.get('epoch', 500),
            batch_size=params['batch_size'],
            weight_decay=params['weight_decay'],
            drop_out=drop_out,
            predict_sys=sys,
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

        out_dict = model.fit(
            X_train,
            y_train,
            x_dev=X_dev,
            y_dev=y_dev,
            x_test=X_test,
            y_test=y_test
        )

        train_loss = out_dict['train_loss']
        dev_loss = out_dict['dev_loss']
        test_loss = out_dict['test_loss']

        y_prob: np.ndarray = model.predict(X_test)

        the_minest = np.argmin(dev_loss)

        y_pred = y_prob.argmax(axis=1) + 1

        score = accuracy_score(
            data_dict['test']['n_phases'].values,
            y_pred
        )

        print(test_loss)

        plt.plot(train_loss, label='Train Loss')
        if test_loss is not None:
            plt.plot(test_loss, label='Test Loss')
        if dev_loss is not None:
            plt.plot(dev_loss, label='Dev Loss')
            plt.axvline(the_minest,color = 'red',linestyle='-',linewidth=0.5)
        

        plt.legend()

        plt.savefig(f'{RESULT_PATH}/loss.png')

        plt.close()

        print(score)

        save(
            data_dict['test'][feature + ['n_phases']],
            y_pred,
            y_prob,
            float(score),
            RESULT_PATH,
            test_sys,
            model
        )

        result_dict[sys] = score

        gpu_seed = torch.initial_seed()

        print(gpu_seed)

    with open(os.path.join(SCRIPT_DIR, '../../results/simple_dnn/result.json'), 'w') as f:
        json.dump(result_dict, f)