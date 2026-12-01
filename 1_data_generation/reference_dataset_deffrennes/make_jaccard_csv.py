import pandas as pd
import numpy as np
import json

ternary_system = ['Al-Cu-Mg', 'Al-Cu-Si', 'Al-Cu-Zn', 'Al-Mg-Si', 'Al-Mg-Zn',
                  'Al-Si-Zn', 'Cu-Mg-Si', 'Cu-Mg-Zn', 'Cu-Si-Zn', 'Mg-Si-Zn']



with open('phase_comb_jaccard.json','r') as f:
    jaccard_dict = json.load(f)


jaccard_matrix = np.eye(10)
for i in range(10):
    for j in range(10):
        if j == i:
            continue
        for k in jaccard_dict.keys():
            if ternary_system[i] in k and ternary_system[j] in k:
                jaccard_matrix[i][j] = jaccard_dict[k]['jaccard']
jaccard_df = pd.DataFrame(jaccard_matrix,columns=ternary_system,index=ternary_system)

jaccard_df.to_csv('phase_comb_jaccard.csv')