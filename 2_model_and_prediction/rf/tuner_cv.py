# 实现两种不同的调参方式，一种是九折交叉验证，一种是基于重要性的选择。
import gc
import os
from copy import deepcopy
from multiprocessing.pool import Pool
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import config



def main_log(save_dir = '.'):
    def log(func):
        def wrapper(*args,**kwargs):

            result = func(*args,**kwargs)

            feature_importance: list[list] = [features_important for _, features_important in result]
            score = [sco for sco, _ in result]

            with open(os.path.join(save_dir,'log.txt'),"a",encoding='utf-8') as f:
                f.write(f"{func.__name__}\n:"
                        f"features: {kwargs.get('features',None)}\n"
                        f"search_space:{args}"
                        f"score:{score}\n"
                        f"mean_score:{np.mean(score)}\n"
                        f"mean_feature_importance:{np.mean(feature_importance,axis=0)}\n\n\n\n")

            return result
        return wrapper
    return log




class NineFoldCrossValidateOptunaTuner():
    def __init__(self,tuning_system,X_train:pd.DataFrame, y_train:pd.DataFrame):
        self.ABS_PATH = os.path.dirname(os.path.abspath(__file__))

        self.tuningconfig = config.TuningConfig()
        self.search_space = config.SearchConfig()
        self.second_search_space = config.SecondSearchConfig()


        self.study : optuna.Study
        self.tuning_system = tuning_system
        self.X_train = X_train
        self.y_train = y_train
        self.study_db = os.path.join(
            self.ABS_PATH,
            "optuna_temp",
            f"{tuning_system}_study.db",
        )
        self.second_study_db = os.path.join(self.ABS_PATH,
            "optuna_temp",
            f"second_{tuning_system}_study.db",)
        if not os.path.exists(os.path.join(self.ABS_PATH,'optuna_temp')):
            os.makedirs(os.path.join(self.ABS_PATH,'optuna_temp'))

        self.tune_count = 0
        self.feature_config = config.FeatureImportanceConfig()


    def optuna_fit(self,search_space,features = None)->tuple[dict,float]:
        assert 'ternary_system'  in self.X_train.columns

        sampler = optuna.samplers.GridSampler(search_space.__dict__())

        study = optuna.study.create_study(
            direction="maximize",
            study_name=f"{self.tuning_system}_study" if features is None else f"{self.tuning_system}_second_study",
            storage=f"sqlite:///{self.study_db}" if features is None else f"sqlite:///{self.second_study_db}",
            load_if_exists=self.tuningconfig.load_if_exists,
            sampler=sampler,
        )
        study.optimize(
            lambda trail:self.objective(trail,features,search_space),
            n_trials=self.tuningconfig.n_trials if features is None else self.tuningconfig.second_n_trials,
            timeout=self.tuningconfig.timeout,
            n_jobs=self.tuningconfig.n_jobs,
        )
        return study.best_params,study.best_value

# nine_cross_validate
    @staticmethod
    def start_one_calc(params,x_train,y_train,x_dev,y_dev) ->tuple[float,list[float]]:
        rfc = RandomForestClassifier(**params)
        rfc.fit(x_train,y_train)

        y_pred = rfc.predict(x_dev)
        score = accuracy_score(y_dev,y_pred)
        feature_importance = rfc.feature_importances_
        gc.collect()
        return score , feature_importance
    @main_log(save_dir='optuna_temp')
    def nine_cross_validate(self,search_space,features = None,repeat = 10):
        ternary_system = self.X_train['ternary_system'].unique()

        _result = []

        for _ in range(repeat):
            args = []
            for system in ternary_system:
                mask = self.X_train['ternary_system'] == system

                X_dev = self.X_train[mask]
                y_dev = self.y_train[mask]

                X_train = self.X_train[~mask]
                y_train = self.y_train[~mask]

                if features is not None:
                    X_train = X_train[features]
                    X_dev = X_dev[features]
                X_train = X_train.drop(columns='ternary_system')
                X_dev = X_dev.drop(columns='ternary_system')

                args.append((search_space, X_train, y_train, X_dev, y_dev))

            with Pool(self.tuningconfig.n_worker) as p:
                result:list[tuple[float,list[float]]] = p.starmap(self.start_one_calc, args)

                score = np.array([i for i,_ in result])
                important_list = np.array([i for _,i in result])

                _result.append((score.mean(),important_list.mean(axis=0)))



        return _result


    def objective(self,trial:optuna.trial.Trial,features=None,search_space=None):
        sp = self.mk_search_space(trial,search_space)

        result = self.nine_cross_validate(sp,features=features,repeat = 10)

        score = [sco for sco,_ in result]
        mean_score = np.mean(score)


        self.save_one_objective_result(trial,score,mean_score)

        return mean_score

    def feature_engine_fit(self,params):
        # 获取特征值
        features = self.X_train.columns.tolist()

        best_comb = [[],[],-np.inf]


        while True:

            # 获取结果
            result = self.nine_cross_validate(params,features=features,repeat = 1)

            # 获取特征重要性和平均精确度。
            feature_importance:list[list] = [features_important for _,features_important in result]
            score = [sco for sco,_ in result]

            mean_score = np.mean(score)

            if mean_score > best_comb[2]:
                print(best_comb[2],'替代的精度:',mean_score)
                best_comb = [deepcopy(features),deepcopy(feature_importance),deepcopy(mean_score)]



            # 获取每个特征的平均重要性。
            feature_importance = np.array(feature_importance)
            feature_importance = np.mean(feature_importance,axis=0)


            if len(features) <=self.feature_config.leave:
                break
            # 获取到最小特征重要性的idx
            min_idx = np.argmin(feature_importance)

            out = features.pop(min_idx)
            print(f'被弹出去的特征为:{out},其重要性为：{feature_importance[min_idx]}',flush=True)
        print('使用',best_comb[0],flush=True)

        return best_comb[0],best_comb[1],(best_comb[2],params)



    def mk_search_space(self,trial:optuna.trial.Trial,search_space):
        searching_space :dict[str,int|float] = {}

        searching_space['max_samples'] = trial.suggest_float('max_samples',
                                                        search_space.max_samples[0],
                                                        search_space.max_samples[1],
                                                        step=search_space.max_samples[2])
        searching_space['n_estimators'] = trial.suggest_int('n_estimators',
                                                         search_space.n_estimators[0],
                                                         search_space.n_estimators[1],
                                                         step=search_space.n_estimators[2])

        # searching_space['max_depth'] = trial.suggest_int('max_depth',
        #                                                  search_space.max_depth[0],
        #                                                  search_space.max_depth[1],
        #                                                  step=search_space.max_depth[2])
        #
        # searching_space['min_impurity_decrease'] = trial.suggest_float('min_impurity_decrease',
        #                                                                search_space.min_impurity_decrease[0],
        #                                                                search_space.min_impurity_decrease[1],
        #                                                                step=search_space.min_impurity_decrease[2])


        return searching_space


    def save_one_objective_result(self,trial,result,mean_score):
        if not os.path.exists(os.path.join(self.ABS_PATH,f"tune_result/{self.tuning_system}")):
            os.makedirs(os.path.join(self.ABS_PATH,f"tune_result//{self.tuning_system}"))

        params = trial.params
        params.update({f'times{i}':result[i] for i in range(len(result))})
        params['objective_values'] = mean_score

        new_df = pd.DataFrame(params,index=[self.tune_count])
        self.tune_count += 1

        if os.path.exists(os.path.join(self.ABS_PATH,f"tune_result/{self.tuning_system}",f"trace.csv")):
            old_df = pd.read_csv(os.path.join(self.ABS_PATH,f"tune_result/{self.tuning_system}",f"trace.csv"))
            new_df = pd.concat([old_df,new_df],axis=0)

        new_df.to_csv(os.path.join(self.ABS_PATH,f"tune_result/{self.tuning_system}","trace.csv"),index=False)

    def fit(self)->tuple[dict,list,list]:

        first_time_tune_result , _ = self.optuna_fit(search_space=self.search_space)

        important_feature,feature_importance,score_state_tuple = self.feature_engine_fit(first_time_tune_result)

        second_time_tune_result,best_score = self.optuna_fit(search_space=self.second_search_space,features=important_feature)

        if best_score<score_state_tuple[0]:
            second_time_tune_result = score_state_tuple[1]





        return second_time_tune_result,important_feature,feature_importance

class DevValidateOptunaTuner:

    def __init__(self,tuning_system,X_train:pd.DataFrame, y_train:pd.DataFrame,X_dev:pd.DataFrame,y_dev:pd.DataFrame):
        self.ABS_PATH = os.path.dirname(os.path.abspath(__file__))

        self.tuningconfig = config.TuningConfig()
        self.search_space = config.SearchConfig()
        self.second_search_space = config.SecondSearchConfig()

        self.study: optuna.Study

        self.tuning_system = tuning_system
        self.X_train = X_train
        self.y_train = y_train
        self.X_dev = X_dev
        self.y_dev = y_dev
        self.feature_config = config.FeatureImportanceConfig()



        self.study_db = os.path.join(
            self.ABS_PATH,
            "optuna_temp",
            f"{tuning_system}_has_dev_study.db",
        )
        self.second_study_db = os.path.join(self.ABS_PATH,
                                            "optuna_temp",
                                            f"second_{tuning_system}_has_dev_study.db", )
        if not os.path.exists(os.path.join(self.ABS_PATH, 'optuna_temp')):
            os.makedirs(os.path.join(self.ABS_PATH, 'optuna_temp'))

        self.tune_count = 0

    def mk_search_space(self,trial:optuna.trial.Trial,search_space)->dict:
        searching_space :dict[str,int|float] = {}

        searching_space['max_samples'] = trial.suggest_float('max_samples',
                                                        search_space.max_samples[0],
                                                        search_space.max_samples[1],
                                                        step=search_space.max_samples[2])
        searching_space['n_estimators'] = trial.suggest_int('n_estimators',
                                                         search_space.n_estimators[0],
                                                         search_space.n_estimators[1],
                                                         step=search_space.n_estimators[2])

        # searching_space['max_depth'] = trial.suggest_int('max_depth',
        #                                                  search_space.max_depth[0],
        #                                                  search_space.max_depth[1],
        #                                                  step=search_space.max_depth[2])
        #
        # searching_space['min_impurity_decrease'] = trial.suggest_float('min_impurity_decrease',
        #                                                                search_space.min_impurity_decrease[0],
        #                                                                search_space.min_impurity_decrease[1],)
        return searching_space

    def optuna_fit(self,search_space,features = None):

        sampler = optuna.samplers.GridSampler(search_space.__dict__())


        self.study = optuna.create_study(
            direction="maximize",
            study_name=f"{self.tuning_system}_study" if features is None else f"{self.tuning_system}_second_has_dev_study",
            storage=f"sqlite:///{self.study_db}" if features is None else f"sqlite:///{self.second_study_db}",
            load_if_exists=self.tuningconfig.load_if_exists,
            sampler=sampler,

        )

        self.study.optimize(
            lambda trial: self.objective(trial,search_space,features),
            n_trials=self.tuningconfig.n_trials if features is None else self.tuningconfig.second_n_trials,
            timeout= self.tuningconfig.timeout,
            n_jobs = self.tuningconfig.n_jobs,
                            )
        return self.study.best_params
    def objective(self,trial:optuna.trial.Trial,search_space,features=None):
        sp = self.mk_search_space(trial,search_space)

        result = self.optimize(sp,features,repeat=10)
        score = [i for i,_ in result]

        score = np.mean(score)

        return score


    @main_log()
    def optimize(self,param,features = None,repeat = 1):

        assert 'ternary_system' in self.X_train.columns

        args = []
        _result = []
        X_train = self.X_train
        X_dev = self.X_dev

        if features is not None:
            X_train = X_train[features]
            X_dev = X_dev[features]
        X_train = X_train.drop('ternary_system',axis=1)
        X_dev = X_dev.drop('ternary_system',axis=1)

        if repeat >1:
            for i in range(repeat):
                args.append((param,X_train,self.y_train,X_dev,self.y_dev))
        elif repeat == 1:
            args = [param,X_train,self.y_train,X_dev,self.y_dev]
        if repeat > 1:
            with Pool(self.tuningconfig.n_worker) as p:
                result = p.starmap(func=self.do,iterable=args)
        elif repeat == 1:
            result = self.do(*args)
        if repeat >1:
            score = [i for i,_ in result]
            features_importance = [i for _,i in result]
        elif repeat ==1:
            score,features_importance = result
            score = [score]
            features_importance = [features_importance]
        _result = list(zip(score,features_importance))
        return _result

    @staticmethod
    def do(param,X_train,y_train,X_dev,y_dev):
        rfc = RandomForestClassifier(**param)

        rfc.fit(X_train,y_train)

        y_pred = rfc.predict(X_dev)

        score = accuracy_score(y_pred,y_dev)
        feature_importance = rfc.feature_importances_
        return [score,feature_importance]



    def feature_engine_fit(self,param):

        features = self.X_train.columns.tolist()
        save_list = [[],[],-np.inf]
        old_features_len = len(features)
        while True:

            result =self.optimize(param,features,repeat=1)

            score = [i for i,_ in result]

            features_important = [i for _,i in result]

            score = np.mean(score)
            print(f'旧有的精度为：{save_list[2]},新的精度为:{score}\n\n')
            if score>save_list[2]:
                print(f'发生替换！旧有的精度为:{save_list[2]}新的精度为:{score}\n\n',flush=True)
                save_list[0] = deepcopy(features)
                save_list[1] = deepcopy(features_important)
                save_list[2] = deepcopy(score)

            min_idx = np.argmin(features_important)

            out_features = features.pop(min_idx)
            print(f'被弹出去的特征是{out_features}\n',flush=True)
            if len(features) <=self.feature_config.leave:
                break
        print(f'总共弹出了{old_features_len - save_list[0].__len__()}个特征',flush=True)
        return save_list[0],save_list[1],save_list[2]









    def fit(self):


        first_time_tune_result: dict = self.optuna_fit(search_space=self.search_space)

        print(self.feature_config.leave,flush=True)

        important_feature, feature_importance,score = self.feature_engine_fit(first_time_tune_result)

        second_time_tune_result  = self.optuna_fit(search_space=self.second_search_space,features=important_feature)



        return second_time_tune_result,important_feature,feature_importance



