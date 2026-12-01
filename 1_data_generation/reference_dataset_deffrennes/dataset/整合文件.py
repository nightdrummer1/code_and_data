from json import encoder

import  pandas as pd
import os

from sklearn.preprocessing import OneHotEncoder


def mk_name(row:pd.Series)->list[str]:
    ele_lst = []
    name = row.index
    for i in range(5):
        if row.iloc[i] >0:
            ele_lst.append(name[i])
    return ele_lst


file_list = os.listdir("./")
file_list = [i for i in file_list if i.endswith(".csv")]

first = pd.read_csv(file_list[0])
first['ternary_system'] = '-'.join(mk_name(first.iloc[34]))

for file in file_list[1:]:
    second = pd.read_csv(file)
    second['ternary_system'] = '-'.join(mk_name(second.iloc[34]))
    first = pd.concat([first, second],axis=0)
first.to_csv('All_for_rf.csv',index=False)

encoder = OneHotEncoder(sparse_output=False)
OHE =encoder.fit_transform(first['n_phases'].to_numpy().reshape(-1,1))
first[['n_phase1','n_phase2','n_phase3']] = OHE
first.to_csv('All_for_rf_in_one_hot.csv',index=False)