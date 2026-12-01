"""Exhaustive-tuning accuracy heatmap

Read cv_result_es.json / cv_result_no_es.json and plot accuracy heatmaps
for each test system vs validation system, highlighting the max in each row.
The supplied table selections are marked on the corresponding ES/no-ES plot.

Output: png/cv_result/
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Times New Roman"
import matplotlib.patches as mpatches
import matplotlib.patheffects as path_effects
from matplotlib.colors import Normalize
from matplotlib.colors import LinearSegmentedColormap


BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'png', 'cv_result')
os.makedirs(OUT, exist_ok=True)

SYSTEMS = ['Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr', 'Fe-Co-Al', 'Fe-Co-Cr',
           'Fe-Co-Ni', 'Fe-Cr-Al', 'Fe-Ni-Al', 'Fe-Ni-Cr', 'Ni-Cr-Al']

# (Test system, development system, early stopping), transcribed from the table.
# One explicit selection for each of the ten test systems.
TABLE_SELECTIONS = [
    ('Co-Cr-Al', 'Fe-Cr-Al', True),
    ('Co-Ni-Al', 'Co-Cr-Al', False),
    ('Co-Ni-Cr', 'Fe-Co-Cr', False),
    ('Fe-Co-Al', 'Co-Ni-Cr', True),
    ('Fe-Co-Cr', 'Fe-Ni-Cr', True),
    ('Fe-Co-Ni', 'Fe-Ni-Al', True),
    ('Fe-Cr-Al', 'Fe-Ni-Cr', True),
    ('Fe-Ni-Al', 'Co-Ni-Al', False),
    ('Fe-Ni-Cr', 'Co-Ni-Al', False),
    ('Ni-Cr-Al', 'Fe-Co-Ni', True),
]
SELECTION_COLOR = '#0066CC'

# Both plots use the same system order and absolute accuracy-to-color mapping.
ACCURACY_NORM = Normalize(vmin=0.5, vmax=1.0, clip=True)
ACCURACY_CMAP = LinearSegmentedColormap.from_list(
    'acc',
    ['#FFF7BC', '#FEB24C', '#F03B20', '#D00D20']   # 浅黄 → 橙 → 红 → 深红
).copy()
ACCURACY_CMAP.set_bad('white')


def load_and_plot(json_path, title_suffix, save_name, *, early_stopping):
    with open(json_path, 'r') as f:
        data = json.load(f)

    n = len(SYSTEMS)
    matrix = np.full((n, n), np.nan)

    for i, train_sys in enumerate(SYSTEMS):
        entry = data.get(train_sys, {})
        cv = entry.get('cv_summary', {})
        for j, val_sys in enumerate(SYSTEMS):
            key = f'dev_{val_sys}'
            if key in cv:
                matrix[i, j] = cv[key]

    # 查找每行最大值位置
    max_positions = np.zeros((n, n), dtype=bool)
    for i in range(n):
        row = matrix[i, :]
        valid = ~np.isnan(row)
        if valid.any():
            max_val = np.nanmax(row[valid])
            max_positions[i, :] = (row == max_val) & valid

    fig, ax = plt.subplots(figsize=(11.5, 10))

    # 热图
    im = ax.imshow(matrix, cmap=ACCURACY_CMAP, norm=ACCURACY_NORM,
                   aspect='equal', interpolation='nearest')

    # 标注数值
    for i in range(n):
        for j in range(n):
            val = matrix[i, j]
            if np.isnan(val):
                continue
            ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                    fontsize=17, color='black', fontweight='bold')

    # 每行最大值用细深灰框标出，略微内缩以避免边框被裁切。
    for i in range(n):
        for j in range(n):
            if max_positions[i, j]:
                rect = mpatches.Rectangle(
                    (j - 0.47, i - 0.47), 0.94, 0.94,
                    fill=False, edgecolor='#444444', linewidth=0.9, zorder=10)
                ax.add_patch(rect)

    # Blue frames mark only the combinations selected in the supplied table.
    # A thin white halo keeps the blue visible even on the darkest cells.
    for test_sys, dev_sys, use_es in TABLE_SELECTIONS:
        if use_es != early_stopping:
            continue
        i, j = SYSTEMS.index(test_sys), SYSTEMS.index(dev_sys)
        if not np.isfinite(matrix[i, j]):
            raise ValueError(f'Missing accuracy for table selection: {test_sys}, {dev_sys}')
        rect = mpatches.Rectangle(
            (j - 0.47, i - 0.47), 0.94, 0.94,
            fill=False, edgecolor=SELECTION_COLOR, linewidth=2.4, zorder=11,
            label='Table-selected combination')
        rect.set_path_effects([
            path_effects.Stroke(linewidth=3.6, foreground='white'),
            path_effects.Normal(),
        ])
        ax.add_patch(rect)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(SYSTEMS, rotation=45,ha='right', fontsize=18)
    ax.set_yticklabels(SYSTEMS, fontsize=18)
    ax.set_xlabel('Validation System', fontsize=18.5, labelpad=8,fontdict={'weight':'bold'})
    ax.set_ylabel('Test System', fontsize=18.5, labelpad=8,fontdict={'weight':'bold'})
    ax.set_title(f'Exhaustive Tuning Accuracy Heatmap\n{title_suffix}',
                 fontsize=15, fontweight='bold', pad=15)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Accuracy', fontsize=18, fontfamily='Times New Roman',fontdict={'weight':'bold'})
    cbar.set_ticks(np.linspace(0.5, 1.0, 6))
    cbar.ax.tick_params(labelsize=18, labelcolor='black')
    for tick_label in cbar.ax.get_yticklabels():
        tick_label.set_fontweight('bold')
        tick_label.set_fontfamily('Times New Roman')

    ax.legend(handles=[
        mpatches.Patch(facecolor='none', edgecolor=SELECTION_COLOR,
                       linewidth=2.4, label='Table-selected combination'),
        mpatches.Patch(facecolor='none', edgecolor='#444444',
                       linewidth=0.9, label='Row maximum'),
    ], loc='upper center', bbox_to_anchor=(0.5, -0.20),
       ncol=2, frameon=False, fontsize=10,
       prop={'family': 'Times New Roman', 'size': 10,'weight':'bold'})

    plt.tight_layout()
    save_path = os.path.join(OUT, save_name)
    fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'[SAVED] {save_path}')


if __name__ == '__main__':
    # ---- 两张热图 ----
    load_and_plot(
        os.path.join(BASE, 'cv_result_no_es.json'),
        title_suffix='Without Early Stopping',
        save_name='cv_heatmap_no_es.png',
        early_stopping=False,
    )

    load_and_plot(
        os.path.join(BASE, 'cv_result_es.json'),
        title_suffix='With Early Stopping',
        save_name='cv_heatmap_es.png',
        early_stopping=True,
    )

    print('\nDone.')
