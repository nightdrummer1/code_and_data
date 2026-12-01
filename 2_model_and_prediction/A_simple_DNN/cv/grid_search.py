# coding='utf-8'
import os.path

import matplotlib.pyplot as plt
from sklearn.model_selection import ParameterGrid
import numpy as np
from collections import defaultdict
import pandas as pd
from MyTorchNet import *
from multiprocessing import Pool
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import gc
import optuna
import json


ternary_systems = ['Al-Co-Cr', 'Al-Co-Ni', 'Al-Fe-Co',
                                'Al-Fe-Cr', 'Al-Fe-Ni', 'Al-Ni-Cr',
                                'Cr-Co-Ni', 'Cr-Fe-Co', 'Cr-Fe-Ni',
                                'Ni-Fe-Co'
                                ]

def objective(trial, model_class, X, y, sys):

    params = {
        # ===== 网络结构 =====
        'layer1': trial.suggest_int('layer1', 128, 1024, step=64),
        'layer2': trial.suggest_int('layer2', 64, 512, step=64),
        'layer3': trial.suggest_int('layer3', 16, 256, step=16),
        'layer4': trial.suggest_int('layer4', 16, 128, step=16),

        # ===== dropout（防止过拟合）=====
        'drop1': trial.suggest_float('drop1', 0.05, 0.3),
        'drop2': trial.suggest_float('drop2', 0.05, 0.3),
        'drop3': trial.suggest_float('drop3', 0.01, 0.3),

        # ===== 学习率（log很关键）=====
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 3e-3, log=True),

        # ===== batch size =====
        'batch_size': trial.suggest_categorical('batch_size', [8, 16, 32, 64]),

        # ===== epoch =====
        'epoch': trial.suggest_int('epoch', 50, 300, step=50),

        'save_path': 'loss'
    }

    # ===== 调用你的CV =====
    scores = cross_validate(model_class, params, X, y, sys)

    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))

    # ===== 保存详细信息 =====
    trial.set_user_attr("cv_scores", scores.tolist())
    trial.set_user_attr("mean_score", mean_score)
    trial.set_user_attr("std_score", std_score)

    return mean_score
def run_optuna(model_class, X, y, sys,n):

    if not os.path.exists("optuna_db"):
        os.mkdir("optuna_db")

    study = optuna.create_study(
        direction="maximize",
        study_name=f"{sys}_study",
        storage=f"sqlite:///optuna_db/{sys}.db",  # ⭐ 核心：断点续跑
        load_if_exists=True
    )

    study.optimize(
        lambda trial: objective(trial, model_class, X, y, sys),
        n_trials=n,   # ⭐ 可以放心开大（你说一周OK）
        n_jobs=1         # ⚠️ 你内部已有多进程
    )

    return study
def save_optuna_results(study, sys):

    df = study.trials_dataframe()

    extra_data = []
    for t in study.trials:
        extra_data.append({
            "cv_scores": t.user_attrs.get("cv_scores"),
            "mean_score": t.user_attrs.get("mean_score"),
            "std_score": t.user_attrs.get("std_score"),
        })

    extra_df = pd.DataFrame(extra_data)
    full_df = pd.concat([df, extra_df], axis=1)

    if not os.path.exists("optuna_results"):
        os.mkdir("optuna_results")

    full_df.to_csv(f"optuna_results/{sys}_optuna_results.csv", index=False)

    print(f"\n🔥 {sys} 最优参数:")
    print(study.best_params)
    print(f"🔥 最优分数: {study.best_value}")
def cross_validate(model,param,X,y,sys):
    score=[]
    p_lst=[]
    local_ternary_systems = [ i  for i in ternary_systems if i != sys]

    print('九重交叉验证开始')

    with Pool(7) as p:
        for s in local_ternary_systems:
            print(f'创建进程{s}')
            pr=p.apply_async(do,args=(model,param,X,y,s))
            p_lst.append(pr)
        for i in p_lst:
            score.append(i.get())
    score = np.array(score)
    print('本次九重交叉验证结束')
    return score
def do(model,param:dict,X:pd.DataFrame,y,sys):
    model=model(**param)
    mask = X['ternary_system'] == sys
    # 数据处理一下：
    X_train = X[~mask].drop(columns=['ternary_system']).values
    y_train = y[~mask].values
    X_test = X[mask].drop(columns=['ternary_system']).values
    y_test = y[mask].values
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model.fit(X_train, y_train)
    score=model.score(X_test, y_test)
    print(score)
    return  score

if __name__ == '__main__':

    data = pd.read_csv('../../dataset/All.csv')

    base = ['T', 'Fe', 'Co', 'Ni', 'Cr', 'Al']
    ln = [f'ln_{i}' for i in base]
    # base +=ln

    magpie = [
                 'Column mean', 'Column avg_dev',
                 'Row mean', 'Row avg_dev',
                 'NUnfilled mean', 'NUnfilled avg_dev',
                 'MendeleevNumber mean', 'MendeleevNumber avg_dev',
                 'Electronegativity mean', 'Electronegativity avg_dev',
                 'NValence mean', 'NValence avg_dev',
                 'CovalentRadius mean', 'CovalentRadius avg_dev',
                 'GSvolume_pa mean', 'GSvolume_pa avg_dev',
                 'MeltingT mean', 'MeltingT avg_dev',
                 'ternary_system'
             ] + base
    explict = [
        'S_config', 'T*S_config',
        'r_delta','mean atom_radius',
        'ma_mi_elec','G_ex','G_BCC'

    ]

    thermo = magpie + [
        'Cp_mean', 'H_mean', 'S_mean', 'Hfus_mean', 'Sfus_mean',
        'H_avgdev', 'S_avgdev', 'Hfus_avgdev', 'Sfus_avgdev', 'Cp_avgdev',

    ]+explict

    feature = thermo + [
        'G binary', 'Label binary', 'Gex Liq'
    ]

    X = data[feature]
    y = data[['n_phase1','n_phase2','n_phase3']]
    inpu = 'n'
    n = 100
    for sys in ternary_systems:
        if inpu == 'n':
            inpu = input(f'当前的初试体系是{sys},是否继续?')
            if inpu == 'n':
                exit()

        print(f"\n🚀 开始优化: {sys}")

        mask = X['ternary_system'] == sys
        X_, y_ = X[~mask], y[~mask]

        study = run_optuna(MyMoudle, X_, y_, sys,n)

        save_optuna_results(study, sys)



