import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Times New Roman'
import numpy as np
import os
from scipy.stats import ks_2samp
import warnings
warnings.filterwarnings('ignore')

deffrennes_data = pd.read_csv('deffrennes.csv')
our_data = pd.read_csv('our.csv')

our_ternary = ['Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr', 'Fe-Co-Al', 'Fe-Co-Cr', 'Fe-Co-Ni',
 'Fe-Cr-Al', 'Fe-Ni-Al', 'Fe-Ni-Cr', 'Ni-Cr-Al']
deffrennes_ternary = ['Al-Cu-Mg', 'Mg-Si-Zn', 'Al-Cu-Si', 'Al-Cu-Zn', 'Al-Mg-Si', 'Al-Mg-Zn',
 'Al-Si-Zn', 'Cu-Mg-Si', 'Cu-Mg-Zn', 'Cu-Si-Zn']
target = ['n_phases','n_phase1','n_phase2','n_phase3','phase_name']
deffrennes_test_dev_dict = {
    "Al-Cu-Mg": "Al-Mg-Si",
    "Al-Cu-Si": "Al-Si-Zn",
    "Al-Cu-Zn": "Al-Si-Zn",
    "Al-Mg-Si": "Al-Si-Zn",
    "Al-Mg-Zn": "Al-Mg-Si",
    "Al-Si-Zn": "Al-Mg-Si",
    "Cu-Mg-Si": "Al-Mg-Si",
    "Cu-Mg-Zn": "Al-Mg-Si",
    "Cu-Si-Zn": "Al-Si-Zn",
    "Mg-Si-Zn": "Al-Si-Zn"
    }
our_test_dev_dict = {'Co-Cr-Al': 'Fe-Cr-Al',
 'Co-Ni-Al': 'Co-Cr-Al',
 'Co-Ni-Cr': 'Fe-Co-Cr',
 'Fe-Co-Al': 'Co-Ni-Cr',
 'Fe-Co-Cr': 'Fe-Ni-Cr',
 'Fe-Co-Ni': 'Fe-Ni-Al',
 'Fe-Cr-Al': 'Fe-Ni-Cr',
 'Fe-Ni-Al': 'Co-Ni-Al',
 'Fe-Ni-Cr': 'Co-Ni-Cr',
 'Ni-Cr-Al': 'Fe-Co-Ni'}

with open('our_features.txt','r') as f:
    our_remain_property = eval(f.read())
with open('deffrennes_features.txt','r') as f:
    deffrennes_remain_property = eval(f.read())

os.makedirs('plots_deffrennes', exist_ok=True)
os.makedirs('plots_our', exist_ok=True)

def plot_remaining_feature_distributions(df, test_dev_dict, remain_property_dict, all_systems, dataset_name, save_dir, n_cols=4):
    for test_system in all_systems:
        dev_system = test_dev_dict[test_system]
        test_data = df[df['ternary_system'].isin([test_system, dev_system])]
        train_data = df[~df['ternary_system'].isin([test_system, dev_system])]
        
        features_use = remain_property_dict[test_system]['features_use']
        feature_cols = [f for f in features_use if f in df.columns and pd.api.types.is_numeric_dtype(df[f])]
        
        n_features = len(feature_cols)
        if n_features == 0:
            print(f'{test_system}: No valid numeric features found')
            continue
        
        n_rows = int(np.ceil(n_features / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for i, feat in enumerate(feature_cols):
            ax = axes[i]
            train_vals = train_data[feat].dropna().values
            test_vals = test_data[feat].dropna().values
            
            if len(train_vals) == 0 or len(test_vals) == 0:
                ax.set_title(f'{feat}\n(no data)')
                ax.axis('off')
                continue
            
            all_min = min(train_vals.min(), test_vals.min())
            all_max = max(train_vals.max(), test_vals.max())
            bins = np.linspace(all_min, all_max, 30)
            
            ax.hist(train_vals, bins=bins, alpha=0.6, label=f'Train (n={len(train_vals)})', 
                    color='steelblue', density=True, edgecolor='white')
            ax.hist(test_vals, bins=bins, alpha=0.6, label=f'Test={test_system}+{dev_system} (n={len(test_vals)})', 
                    color='coral', density=True, edgecolor='white')
            
            try:
                ks_stat, ks_p = ks_2samp(train_vals, test_vals)
                title = f'{feat}\nKS={ks_stat:.3f}, p={ks_p:.2e}'
            except Exception:
                title = f'{feat}'
            
            ax.set_title(title, fontsize=9)
            ax.legend(fontsize=7, loc='upper right')
            ax.tick_params(labelsize=7)
        
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
        
        fig.suptitle(f'{dataset_name} - Test System: {test_system}\nTrain=all others | Remaining Features Distribution', 
                     fontsize=14, fontweight='bold', y=1.002)
        plt.tight_layout()
        safe_name = test_system.replace('-', '_')
        plt.savefig(f'{save_dir}/{safe_name}_remaining_features_dist.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {save_dir}/{safe_name}_remaining_features_dist.png')

print('=== Plotting Deffrennes Remaining Features ===')
plot_remaining_feature_distributions(
    df=deffrennes_data,
    test_dev_dict=deffrennes_test_dev_dict,
    remain_property_dict=deffrennes_remain_property,
    all_systems=deffrennes_ternary,
    dataset_name='Deffrennes Dataset',
    save_dir='plots_deffrennes',
    n_cols=4
)

print()
print('=== Plotting Our Remaining Features ===')
plot_remaining_feature_distributions(
    df=our_data,
    test_dev_dict=our_test_dev_dict,
    remain_property_dict=our_remain_property,
    all_systems=our_ternary,
    dataset_name='This work',
    save_dir='plots_our',
    n_cols=4
)
