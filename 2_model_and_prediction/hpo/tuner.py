import json
import tempfile
import numpy as np
import optuna
from optuna.samplers import TPESampler
from typing import Dict,Any,Literal
from numpy import floating
from sklearn.metrics import mean_squared_error
from Tunner.config import *
import os
from multiprocessing import Pool
from Tunner.NetWorkModel import*

abs_path = os.path.dirname(os.path.abspath(__file__))


def get_score(model_type, y_pred: np.ndarray, y_true) -> float:
    if 'classify' in model_type:
        y_pred = np.argmax(y_pred, axis=1)
        y_true = np.argmax(y_true, axis=1)
        return accuracy_score(y_pred, y_true)
    else:
        return -mean_squared_error(y_pred, y_true, multioutput='uniform_average')


class BayesTunner():
    def __init__(self,
                 x_train:np.ndarray,
                 y_train:np.ndarray,
                 x_dev:np.ndarray,
                 y_dev:np.ndarray,
                 x_test:np.ndarray=None,
                 y_test:np.ndarray=None,
                 model_type: Literal['uni-classify', 'muti-classify', 'regression'] = 'uni-classify',
                 sampler=None,
                 save_path = abs_path+'./optuna_result'
                 ):
        self.data_dict = {
            'x_train': x_train,
            'y_train': y_train,
            'x_dev': x_dev,
            'y_dev': y_dev,
            'x_test': x_test,
            'y_test': y_test,
        }
        self.model_type = model_type
        self.manual_config = ManualConfig()
        self.temp_dir = abs_path + './optuna_temp'
        self.trace_dir = abs_path + './optuna_trace'
        self.search_space = NormalSearchSpace()
        self.tuning_config = BaseTuningConfig()

        self.sampler = sampler if sampler is not None else TPESampler()

        self.save_path = save_path

        if not os.path.exists(self.temp_dir):
            os.makedirs(self.temp_dir)
        if not os.path.exists(self.trace_dir):
            os.makedirs(self.trace_dir)


        ...
    def suggest_train_config(self,trial):
        ss = self.search_space
        mc = self.manual_config

        def _suggest(name, spec):
            if len(spec) == 3 and isinstance(spec[2], bool):
                low, high, log = spec
                return trial.suggest_float(name, low, high, log=log)
            elif len(spec) == 3 and isinstance(spec[2], int) :
                low, high, step = spec
                return trial.suggest_int(name, low, high, step=step)
            elif len(spec) == 3 and isinstance(spec[2], float) :
                low, high, step = spec
                return trial.suggest_float(name, low, high, step=step)
            low, high = spec
            return trial.suggest_float(name, low, high)

        out_params = {}

        for name,tuple in ss.__dict__.items():
            if name != 'hidden_size' and name != 'drop_out':
                out_params[name] = _suggest(name, tuple)
            else:
                out_params[name] = []
                for i in range(mc.n_layers):
                    out_params[name].append(_suggest(f'{name}_{i}', tuple))

        for name,value in mc.__dict__.items():
            out_params[name] = value


        a = 0
        return out_params



    def build_study_name(self):
        return 'deffrennes'






    @staticmethod
    def one_train(model_type,data_dict,params):
        model = Model(model_type=model_type,**params)
        out_dict = {}
        loss_curve_dict = model.train_model(verbose=params['verbose'],**data_dict)
        y_pred = model.predict(data_dict['x_dev'])
        score = get_score(model_type,y_pred,data_dict['y_dev'])

        out_dict['score'] = score
        out_dict.update(loss_curve_dict)
        return out_dict




    def objective(self,trial:optuna.trial.Trial)-> floating[Any]:
        params = self.suggest_train_config(trial)
        params['verbose'] = 2
        job_params = []

        if self.tuning_config.repeat > 1:
            for _ in range(self.tuning_config.repeat):
                job_params.append((self.model_type,self.data_dict,params))
            with Pool(self.tuning_config.n_jobs) as pool:
                result = pool.starmap(self.one_train, job_params)
                acc = [i['score'] for i in result]
                acc = np.mean(acc)
        else:
            result = [self.one_train(self.model_type,self.data_dict,params)]
            acc = result[0]['score']


        self.save_one_trail(result,trial)


        return acc
    def save_one_trail(self,result,trail):
        if not os.path.exists(self.trace_dir+f'/{trail.study.study_name}_tune_trace.csv'):
            temp_dict = {}
            temp_dict['tail_time'] = [trail.number]
            local_df = pd.DataFrame(temp_dict)
            local_df.drop(index=0, inplace=True)
        else:
            local_df = pd.read_csv(self.trace_dir+f'/{trail.study.study_name}_tune_trace.csv')

        n = len(local_df)

        add_dict = {}

        acc = np.mean([i['score'] for i in result])
        add_dict['tail_time'] = trail.number
        add_dict['average_acc'] = acc
        add_dict.update(trail.params)
        for num,content in enumerate(result):
            add_dict[f'{num}th_score'] = content['score']

        for name,value in add_dict.items():
            local_df.loc[n,name] = value

        local_df.to_csv(self.trace_dir+f'/{trail.study.study_name}_tune_trace.csv',index=False)















    def tune(self) -> Dict[str, Any]:
        study_name = self.build_study_name()
        storage_path = os.path.join(self.temp_dir, f"{study_name}.db")
        storage = f"sqlite:///{storage_path}"
        if self.manual_config.early_stopping:
            pruner = optuna.pruners.MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=10,
                interval_steps=2,
            )
        else:
            pruner = optuna.pruners.NopPruner()
        study = optuna.create_study(
            direction="maximize",
            study_name=study_name,
            storage=storage,
            load_if_exists=self.tuning_config.load_if_exists,
            pruner=pruner,
            sampler=self.sampler
        )
        remain = self.tuning_config.n_trials - len(study.trials)

        study.optimize(
            self.objective,
            n_trials=remain,
            timeout=self.tuning_config.timeout,
            n_jobs=self.tuning_config.n_workers,
            show_progress_bar=True,
        )


        # 保存最优解法
        best_params = study.best_params

        for name,values in self.manual_config.__dict__.items():
            best_params[name] = values

        out_dict = {'best_params': best_params,
                    'best_objective_value': study.best_value}

        with open(self.save_path+f'/{study.study_name}_result.json', 'w') as f:
            json.dump(out_dict, f,indent=3)











