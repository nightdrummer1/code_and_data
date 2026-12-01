import os
from warnings import warn
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Any, Optional, Literal
import torch
from torch import Tensor
from sklearn.externals.array_api_compat import torch
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
from torch.optim import AdamW
from tornado.gen import with_timeout


class Net(nn.Module):
    def __init__(self, input_size, output_size, hidden_size=None, drop_out=None, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if drop_out is None:
            drop_out = [0.1,0.1,.1]
        if hidden_size is None:
            hidden_size = [64, 128, 64]
        if len(drop_out) < len(hidden_size):
            for _ in range( len(hidden_size)-len(drop_out)):
                drop_out.append(0)
        elif len(drop_out) > len(hidden_size):
            warn('dropout比hidden_size长度大，已经截断。')

        input = input_size
        model = []
        for i in range(len(hidden_size)):
            model.extend([
                nn.Linear(input, hidden_size[i]),
                nn.ReLU(),
                nn.Dropout(drop_out[i]),
            ])
            input = hidden_size[i]
        model.append(nn.Linear(hidden_size[-1], output_size))
        self.model = nn.Sequential(*model)


    def forward(self,x):
        out = self.model(x)

        return out



class MyDataSet(Dataset):

    def __init__(self,x,y):
        super().__init__()
        self.x = x
        self.y = y
    def __len__(self):
        return len(self.x)
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-4,start = True):
        self.patience = patience
        self.counter = 0
        self.min_delta = min_delta
        self.best = np.inf
        self.start = start

    def step(self, loss):
        if not self.start:
            return False,True
        if loss < self.best - self.min_delta:
            self.best = loss
            self.counter = 0
            return False, True

        self.counter += 1
        return self.counter > self.patience, False


class Model():
    def __init__(self,model_type:Literal['uni-classify','muti-classify','regression']
                 ,**kwargs):
        self.kwargs = kwargs
        self.Net :Optional[nn.Module] = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.best_state:float = np.nan
        self.type = model_type
        if self.type == 'uni-classify':
            self.loss_fn = nn.CrossEntropyLoss()
        elif self.type == 'muti-classify':
            self.loss_fn = nn.BCEWithLogitsLoss()
        elif self.type == 'regression':
            self.loss_fn = nn.MSELoss()



    def train_model(self,x_train,y_train,x_dev = None,y_dev=None,x_test=None,y_test = None,verbose:\
            Optional[Literal[1,2]]=None):
        ### 参数读取部分
        epoch = self.kwargs.get('epoch',100)
        drop_out = self.kwargs.get('drop_out',None)
        batch_size = self.kwargs.get('batch_size',32)
        lr = self.kwargs.get('lr',1e-4)
        early_stopping = self.kwargs.get('early_stopping',False)
        patience = self.kwargs.get('patience',15)
        min_delta = self.kwargs.get('min_delta',1e-4)
        weight_decay = self.kwargs.get('weight_decay',1e-2)
        hidden_size = self.kwargs.get('hidden_size',None)
        ###
        step = int(epoch/10)


        x_train = torch.tensor(x_train,device=self.device).float()
        y_train = torch.tensor(y_train,device=self.device).float()

        self.Net = Net(x_train.shape[1], y_train.shape[1],hidden_size=hidden_size,drop_out=drop_out).to(self.device)


        self.Net.train()
        optim = AdamW(self.Net.parameters(),lr=lr,weight_decay=weight_decay)
        trian_dl = DataLoader(
           dataset=MyDataSet(x_train,y_train),
           batch_size=batch_size,
           shuffle=True
        )
        loss_fn = self.loss_fn.to(self.device)

        if early_stopping:
            es = EarlyStopping(patience=patience,min_delta=min_delta)
        else:
            es = EarlyStopping(start = False)

        dev_loss = None

        if x_dev is not None:
            x_dev = torch.tensor(x_dev,device=self.device).float()
            y_dev = torch.tensor(y_dev,device=self.device).float()
            dev_dl = DataLoader(
               dataset=MyDataSet(x_dev,y_dev),
               batch_size=batch_size,
               shuffle=True
           )
        if x_test is not None:
            x_test = torch.tensor(x_test,device=self.device).float()
            y_test = torch.tensor(y_test,device=self.device).float()
            test_dl = DataLoader(
               dataset=MyDataSet(x_test,y_test),
               batch_size=batch_size,
               shuffle=True

           )

        return_trail = {
           'train_loss':[],
           'dev_loss':[],
           'test_loss':[]
        }
        # 训练开始处
        for ep in range(epoch):
           loss_value = 0
           for xl,yl in trian_dl:
               pred = self.Net(xl)
               loss = loss_fn(pred, yl)
               loss_value += loss.item()
               optim.zero_grad()
               loss.backward()
               optim.step()
           trian_loss = loss_value / len(trian_dl)
           return_trail['train_loss'] .append(trian_loss)
           # 验证集开始处。
           if x_dev is not None:
                with torch.no_grad():
                    loss_value = 0
                    for xl,yl in dev_dl:
                        pred_dev = self.Net(xl)
                        loss = loss_fn(pred_dev, yl)
                        loss_value+=loss.item()
                    dev_loss = loss_value / len(dev_dl)
                    return_trail['dev_loss'].append(dev_loss)
           if verbose == 1:
               print(f'{ep}/{epoch}:train loss: {trian_loss},dev loss: {dev_loss}')
           elif verbose == 2 and ep%step == 0:
               print(f'{ep}/{epoch}:train loss: {trian_loss},dev loss: {dev_loss}')


           should_stop,is_best = es.step(dev_loss)


           if x_test is not None:
               with torch.no_grad():
                   loss_value = 0
                   for xl,yl in test_dl:
                       pred_test = self.Net(xl)
                       loss = loss_fn(pred_test, yl)
                       loss_value+=loss.item()
                   test_loss = loss_value / len(test_dl)
                   return_trail['test_loss'].append(test_loss)
           if is_best:
               self.best_state = self.Net.state_dict()
           if should_stop:
               break
        self.Net.load_state_dict(self.best_state)

        return return_trail



    def predict(self,x:Tensor|np.ndarray|list):
        if self.Net is None:
            raise NotImplementedError('please train model')

        if not isinstance(x, Tensor):
            x = Tensor(x)
            x = x.to(self.device)

        self.Net.eval()

        with torch.no_grad():
            result= self.Net(x)
            if 'classify' in self.type:
                result:Tensor = nn.Softmax(dim=1)(result)


        return result.detach().cpu().numpy()
















