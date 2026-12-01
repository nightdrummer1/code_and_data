# %% Per-system overall accuracy comparison: Our Method vs CALPHAD (with error bars)
import json
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from publication_bar_style import enable_publication_bar_style
# enable_publication_bar_style()
from matplotlib.ticker import FuncFormatter

BASE = os.path.dirname(__file__)
SUMMARY_PATH = os.path.join(BASE, 'acc_summary.json')
PNG_DIR = os.path.join(BASE, 'png', 'acc_compare')
os.makedirs(PNG_DIR, exist_ok=True)

# ---------- Global style ----------
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.axisbelow'] = True

OUR_COLOR = '#7B98C3'
CAL_COLOR = '#CE9963'

DISPLAY_NAME = {
    'deffrennes_dnn_cross': 'Deffrennes  |  DNN (Cross-Val)',
    'deffrennes_dnn_dev':   'Deffrennes  |  DNN (Dev-Split)',
    'deffrennes_rf_cross':  'Deffrennes  |  RF  (Cross-Val)',
    'deffrennes_rf_dev':    'Deffrennes  |  RF  (Dev-Split)',
    'our_dnn_cross':        'This work  |  DNN (Cross-Val)',
    'our_dnn_cv':           'This work  |  DNN (Dev-Split, graph)',
    'our_dnn_dev':          'This work  |  DNN (Dev-Split)',
    'our_rf_cross':         'This work  |  RF  (Cross-Val)',
    'our_rf_dev':           'This work  |  RF  (Dev-Split)',
}

OUR_SYSTEMS = ['Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr', 'Fe-Co-Al', 'Fe-Co-Cr',
               'Fe-Co-Ni', 'Fe-Cr-Al', 'Fe-Ni-Al', 'Fe-Ni-Cr', 'Ni-Cr-Al']
DEFF_SYSTEMS = ['Al-Cu-Mg', 'Mg-Si-Zn', 'Al-Cu-Si', 'Al-Cu-Zn', 'Al-Mg-Si',
                'Al-Mg-Zn', 'Al-Si-Zn', 'Cu-Mg-Si', 'Cu-Mg-Zn', 'Cu-Si-Zn']


with open(SUMMARY_PATH, 'r') as f:
    data = json.load(f)


def extract_fold_accuracies(data_dict, systems):
    """从全部可用运行中提取每个体系的 mean 和 std"""
    fold_keys = [k for k in data_dict
                 if k not in ('our_average_acc', 'calphad_average_acc')]
    n = len(systems)
    our_stack = []
    cal_stack = []

    for fk in sorted(fold_keys, key=int):
        fold = data_dict[fk]
        row_our = np.zeros(n)
        row_cal = np.zeros(n)

        for j, sys_name in enumerate(systems):
            # our accuracy: 匹配 system 键（dev 有哈希后缀需 strip）
            found_our = False
            for key, val in fold.items():
                if key in ('overall_sight', 'calphad_accuracy'):
                    continue
                if re.sub(r'\d+$', '', key) == sys_name:
                    row_our[j] = val
                    found_our = True
                    break
            if not found_our:
                # fallback to overall_sight list
                os_list = fold.get('overall_sight', [])
                if j < len(os_list):
                    row_our[j] = os_list[j]

            # calphad accuracy: from calphad_accuracy list
            cal_list = fold.get('calphad_accuracy', [])
            if j < len(cal_list):
                row_cal[j] = cal_list[j]

        our_stack.append(row_our)
        cal_stack.append(row_cal)

    our_arr = np.array(our_stack, dtype=float)
    cal_arr = np.array(cal_stack, dtype=float)

    our_mean = np.nanmean(our_arr, axis=0)
    our_std = np.nanstd(our_arr, axis=0)
    cal_mean = np.nanmean(cal_arr, axis=0)
    cal_std = np.nanstd(cal_arr, axis=0)

    return our_mean, our_std, cal_mean, cal_std


def plot_one(file_name, data_dict):
    systems = OUR_SYSTEMS if 'our' in file_name else DEFF_SYSTEMS

    our_mean, our_std, cal_mean, cal_std = extract_fold_accuracies(data_dict, systems)
    our_mean = np.nan_to_num(our_mean, nan=0.0)
    our_std = np.nan_to_num(our_std, nan=0.0)
    cal_mean = np.nan_to_num(cal_mean, nan=0.0)
    cal_std = np.nan_to_num(cal_std, nan=0.0)

    n = len(systems)
    x = np.arange(n)
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5.8))
    fig.subplots_adjust(top=0.86, bottom=0.18, left=0.08, right=0.98)

    bars_our = ax.bar(x - width / 2, our_mean, width=width,
                      color=OUR_COLOR, linewidth=0.8,
                      alpha=0.92, label='This work', zorder=3)
    bars_cal = ax.bar(x + width / 2, cal_mean, width=width,
                      color=CAL_COLOR, linewidth=0.8,
                      alpha=0.92, label='CALPHAD (Label binary)', zorder=3)

    # 误差棒
    ax.errorbar(x - width/2, our_mean, yerr=our_std, fmt='none',
                ecolor='#1A3A65', capsize=4, capthick=1.2, linewidth=1.0,
                zorder=5)
    ax.errorbar(x + width/2, cal_mean, yerr=cal_std, fmt='none',
                ecolor='#8A3D00', capsize=4, capthick=1.2, linewidth=1.0,
                zorder=5)

    def _label(bars, vals, text_color):
        for b, v in zip(bars, vals):
            if v <= 0:
                continue
            ax.text(b.get_x() + b.get_width() / 2., v + 0.012,
                    f'{v:.3f}', ha='center', va='bottom',
                    fontsize=7.8, color=text_color, fontweight='bold')

    _label(bars_our, our_mean, '#1A3A65')
    _label(bars_cal, cal_mean, '#8A3D00')

    ax.set_title(f'Per-System Overall Accuracy Compare\n{DISPLAY_NAME.get(file_name, file_name)}',
                 fontsize=13, fontweight='bold', pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=32, ha='right', fontsize=10)
    ax.set_ylabel('Overall Accuracy', fontsize=11, labelpad=8)

    ymax = max(our_mean.max() + our_std.max(),
               cal_mean.max() + cal_std.max()) if len(our_mean) else 1.0
    ax.set_ylim(0, min(1.05, max(1.08, ymax * 1.22 if ymax < 1.1 else 1.08)))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'))
    ax.grid(axis='y', linestyle='--', linewidth=0.6, alpha=0.55, zorder=0)
    ax.grid(axis='x', linestyle=':',  linewidth=0.4, alpha=0.3,  zorder=0)

    ax.legend(loc='lower left', frameon=True, fancybox=True,
              fontsize=9.5, ncol=2, facecolor='white', edgecolor='#BBBBBB')

    out_path = os.path.join(PNG_DIR, f'{file_name}_acc_compare.png')
    plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[SAVED] {out_path}')


for file_name, data_dict in data.items():
    plot_one(file_name, data_dict)

print(f'\nAll {len(data)} accuracy comparison plots generated.')
