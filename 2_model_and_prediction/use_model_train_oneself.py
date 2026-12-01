import os

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Any, Optional
import torch
from torch import Tensor
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
from torch.optim import AdamW


class Net(nn.Module):
    def __init__(self, input_size, output_size, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.l1 = nn.Linear(input_size,64)

        self.l2 = nn.Linear(64,128)

        self.l3 = nn.Linear(128,64)

        self.l4 = nn.Linear(64,output_size)
        self.relu = nn.ReLU()

        self.last_x:Optional[Tensor] = None

    def forward(self,x):
        x = self.l1(x)
        x = self.relu(x)
        x = self.l2(x)
        x = self.relu(x)
        x = self.l3(x)
        x = self.relu(x)
        self.last_x =x
        x = self.l4(x)

        return x



class MyDataSet(Dataset):

    def __init__(self,x,y):
        super().__init__()
        self.x = x
        self.y = y
    def __len__(self):
        return len(self.x)
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]



class Model():
    def __init__(self, system_name):
        self.system_name = system_name
        self.feature_cols=[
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
            "G binary", "Label binary", 'G_BCC'
        ]
        self.target_cols = ["n_phase1", "n_phase2", "n_phase3"]

        self.loss_fn = nn.CrossEntropyLoss()
        self.Net :Optional[nn.Module] = None


        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'


    def data_processing(self, path):
        df = pd.read_csv(path)
        mask = df['ternary_system'] == self.system_name
        train_data = df[mask]

        x_train = train_data[self.feature_cols]
        y_train = train_data[self.target_cols].values

        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)

        x_train = torch.tensor(x_train).float().to(self.device)
        y_train = torch.tensor(y_train).float().to(self.device)

        return x_train, y_train

    def train_model(self, x, y, epoch=100):
        self.Net = Net(x.shape[1], y.shape[1]).to(self.device)
        self.Net.train()
        optim = AdamW(self.Net.parameters(), lr=1e-4)
        train_dl = DataLoader(
            dataset=MyDataSet(x, y),
            batch_size=32,
            shuffle=True
        )
        loss_fn = self.loss_fn.to(self.device)

        train_loss = []
        for ep in range(epoch):
            loss_value = 0
            for xl, yl in train_dl:
                pred = self.Net(xl)
                loss = loss_fn(pred, yl)
                loss_value += loss.item()
                optim.zero_grad()
                loss.backward()
                optim.step()
            train_loss.append(loss_value / len(train_dl))

        return {'train_loss': train_loss}
    def return_last_layer(self, x: Tensor):
        if self.Net is None:
            raise NotImplementedError('please train model')
        with torch.no_grad():
            self.Net(x)
            last_layer = self.Net.last_x
            last_layer = last_layer.detach().cpu().numpy()
        return last_layer


    def run(self, path: str):
        x, y = self.data_processing(path=path)
        loss_trail = self.train_model(x, y, epoch=100)
        last_train_layer = self.return_last_layer(x)
        y = y.detach().cpu().numpy()
        return loss_trail, last_train_layer, np.argmax(y, axis=1) + 1


if __name__ == '__main__':
    import json
    abs_wk_space = os.path.dirname(os.path.abspath(__file__))
    systems = [
        'Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr',
        'Fe-Co-Al', 'Fe-Co-Cr',
        'Fe-Co-Ni', 'Fe-Cr-Al',
        'Fe-Ni-Al', 'Fe-Ni-Cr',
        'Ni-Cr-Al'
    ]
    for test_sys in systems:
        model = Model(system_name=test_sys)
        loss_trail, last_train_layer, train_label = model.run(
            path=os.path.join(abs_wk_space, '..', 'dataset', 'our.csv'))

        save_path = os.path.join(abs_wk_space, f'{test_sys}_result', 'self_result')
        os.makedirs(save_path, exist_ok=True)

        plt.plot(loss_trail['train_loss'])
        plt.savefig(os.path.join(save_path, 'loss_trail.png'))
        plt.close()

        out_dict = {
            **loss_trail,
            'train_embedding': last_train_layer.tolist(),
            'train_label': train_label.tolist(),
        }

        with open(os.path.join(save_path, 'result.json'), 'w') as f:
            json.dump(out_dict, f, indent=2)

        print(f'[DONE] {test_sys}  |  n_train={len(train_label)}')













