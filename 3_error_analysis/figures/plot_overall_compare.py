"""
plot_overall_compare.py

Aggregate comparison charts -- paired flat bars per method, averaged over the ten
systems, with CALPHAD extrapolation baselines drawn as dashed reference lines:

    One chart per dataset: blue accuracy and red macro-F1.

Data comes from acc_summary.json (accuracy) and summary.json (F1); see summary_io.py for
the field meanings. No error bars, no background fill.
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary_io import accuracy, calphad_accuracy, calphad_f1, f1

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'png', 'overall_summary')
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'    # 公式与 Times 风格一致
# NOTE: our_dnn_cv is labelled as the graph-analysis SV run -- correct the label here if
# this experiment actually holds another setting.
METHODS = {
    'our': [('our_dnn_cross', 'DNN+CV'),
            ('our_dnn_cv', 'DNN+SV (graph analysis)'),
            ('our_dnn_dev', 'DNN+SV (exhaustive tune)'),
            ('our_rf_cross', 'RF+CV'),
            ('our_rf_dev', 'RF+SV')],
    'deffrennes': [('deffrennes_dnn_cross', 'DNN+CV'),
                   ('deffrennes_dnn_dev', 'DNN+SV (tuned)'),
                   ('deffrennes_rf_cross', 'RF+CV'),
                   ('deffrennes_rf_dev', 'RF+SV')],
}
TITLES = {'our': 'This work', 'deffrennes': 'Deffrennes dataset'}
METRICS = [('acc', 'Accuracy', '#7B98C3'),
           ('f1', 'Macro-F1', '#CE9963')]


def mean_of(exp, metric):
    vals = (accuracy(exp) if metric == 'acc' else f1(exp))
    return None if vals is None else float(np.nanmean(vals))


def plot_comparison(who, methods):
    rows = []
    for exp, label in methods:
        values = []
        for metric, _, _ in METRICS:
            value = mean_of(exp, metric)
            if value is None or not np.isfinite(value):
                print(f'  [skip] {exp}: not present in '
                      f'{"acc_summary.json" if metric == "acc" else "summary.json"}')
                value = np.nan
            values.append(value)
        if np.isfinite(values).any():
            rows.append((label, values))
    if not rows:
        return

    ref = f'{who}_rf_cross'  # CALPHAD is identical for every experiment.
    baselines = {
        'acc': float(np.nanmean(calphad_accuracy(ref))),
        'f1': float(np.nanmean(calphad_f1(ref))),
    }

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(rows))
    width = 0.34
    metric_handles, baseline_handles = [], []
    for index, (metric, label, colour) in enumerate(METRICS):
        values = [values[index] for _, values in rows]
        positions = x + (index - 0.5) * width
        rects = ax.bar(positions, values, width,
                       color=colour, edgecolor='none', zorder=3, label=label)
        metric_handles.append(rects)
        for rect, value in zip(rects, values):
            if not np.isfinite(value):
                ax.text(rect.get_x() + rect.get_width() / 2, 0.02, 'N/A',
                        ha='center', va='bottom', fontsize=10, color='#666666')
                continue
            ax.text(rect.get_x() + rect.get_width() / 2, value + 0.01, f'{value:.3f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold', zorder=4,
                    bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
        baseline = baselines[metric]
        baseline_handles.append(ax.axhline(
            baseline, color=colour, linestyle='--', linewidth=1.5,
            label=f'CALPHAD {label} = {baseline:.3f}', zorder=2))

    ax.set_xticks(x)
    ax.set_xticklabels([label.replace(' (', '\n(') for label, _ in rows], fontsize=18)
    # No blank margin at either side: the frame starts and ends on the outer
    # edge of the first and last bar pair.
    ax.set_xlim(x[0] - width-0.1, x[-1] + width+0.1)
    ax.set_ylabel('Score', fontsize=20,fontweight = 'bold')
    ax.set_title(f'{TITLES[who]}: Accuracy and Macro-F1',
                 fontsize=15, fontweight='bold', pad=14)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.set_yticklabels([f'{i:.1f}' for i in np.arange(0, 1.01, 0.1)],fontsize=18)
    ax.tick_params(axis='y', labelsize=18)
    ax.tick_params(axis='x', which='major', top=False, bottom=True,
                   labeltop=False, labelbottom=True, length=4, width=0.8)
    ax.tick_params(axis='y', which='major', left=True, right=False,
                   labelleft=True, labelright=False, length=4, width=0.8)
    ax.set_axisbelow(True)
    # ax.grid(axis='y', linestyle='--', alpha=0.25, zorder=0)
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    ax.legend(handles=metric_handles + baseline_handles, loc='upper center',
              bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False,prop={'size':17,'weight':'bold'})

    fig.tight_layout()
    path = os.path.join(OUT_DIR, f'{who}_overall_accuracy_f1.png')
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {path}')
    for label, values in rows:
        print('  %-26s Accuracy %.3f  Macro-F1 %.3f' % (label, *values))
    print('  %-26s Accuracy %.3f  Macro-F1 %.3f' %
          ('CALPHAD (reference)', baselines['acc'], baselines['f1']))


if __name__ == '__main__':
    for who, methods in METHODS.items():
        plot_comparison(who, methods)
