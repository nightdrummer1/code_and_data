# %% Average phase region accuracy and F1 per experiment (with error bars)
#
# Reads summary.json and draws, for every experiment, two bar charts over the three
# phase regions (1-phase / 2-phase / 3-phase), comparing "This work" with the CALPHAD
# extrapolation baseline:
#
#     acc -> <tag>_acc_<c>   (falls back to the legacy <tag>_<c> key)
#     f1  -> <tag>_f1_<c>
#
# where <tag> is "our" or "calphad" and c = 0, 1, 2 is the phase region, not a run index.
# Each bar is the mean over every available run and over the systems in that list.
# The summary.json key names changed between versions, so the lookups below are
# resolved at runtime instead of hard-coded.
#
# Following summary.json's documented convention, a value of 0 means "the system has no
# sample of that phase region" (e.g. Fe-Co-Ni has no three-phase compositions) and is
# treated as missing rather than as a real score of zero. Set ZERO_IS_MISSING = False to
# plot the raw values instead.
import json
import os
import numpy as np
import matplotlib.pyplot as plt
# from publication_bar_style import enable_publication_bar_style
# enable_publication_bar_style()
from matplotlib.ticker import FuncFormatter

BASE = os.path.dirname(__file__)
SUMMARY_PATH = os.path.join(BASE, 'summary.json')
PNG_DIR = os.path.join(BASE, 'png', 'phase_region_avg')
os.makedirs(PNG_DIR, exist_ok=True)

ZERO_IS_MISSING = True

# (metric, chart title, y-axis label, output filename prefix)
METRICS = [
    ('acc', 'Average Phase Region Accuracy', 'Accuracy', ''),
    ('f1',  'Average Phase Region F1 Score', 'F1 Score', 'f1_'),
]

# ---------- Global style ----------
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.spines.top'] = True
plt.rcParams['axes.spines.right'] = True
plt.rcParams['axes.axisbelow'] = True

OUR_COLOR = '#7B98C3'
CAL_COLOR = '#4D4D4D'          # neutral grey: the CALPHAD baseline is not a phase region

# Phase-region colours follow the manuscript legend: 1-phase blue, 2-phase
# orange, 3-phase dark red.  The bars of "This work" are coloured by the phase
# region they belong to, whereas CALPHAD keeps the neutral grey above.
PHASE_COLORS = ['#3282BD', '#FF992A', '#C62823']


def darken(color, amount=0.62):
    """Return a darker version of ``color`` for error bars and value labels."""
    from matplotlib.colors import to_rgb
    return tuple(c * amount for c in to_rgb(color))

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

PHASE_LABELS = ['Single-phase', 'Two-phase', 'Three-phase']


with open(SUMMARY_PATH, 'r') as f:
    summary = json.load(f)


def resolve_key_template(overall_sight, tag, metric):
    """Return the key template for <tag>/<metric>, adapted to the summary.json version.

    Newer files use <tag>_<metric>_<c>; older ones used the bare <tag>_<c>, which held
    accuracy only. Returns None when neither is present, so the metric is skipped
    instead of silently plotting the wrong quantity.
    """
    templates = ([f'{tag}_f1_{{c}}'] if metric == 'f1'
                 else [f'{tag}_acc_{{c}}', f'{tag}_{{c}}'])
    for template in templates:
        if template.format(c=0) in overall_sight:
            return template
    return None


def run_keys(data_dict):
    """Numeric run keys in summary.json, ordered 0, 1, ..."""
    return sorted((str(key) for key in data_dict if str(key).isdigit()), key=int)


def collect(data_dict, key_template, phase_idx):
    """All values of one phase region over the available runs, with 0 read as missing."""
    values = []
    for fold_key in run_keys(data_dict):
        if fold_key not in data_dict:
            continue
        overall_sight = data_dict[fold_key].get('overall_sight', {})
        series = overall_sight.get(key_template.format(c=phase_idx), [])
        values.extend(series)
    arr = np.array(values, dtype=float)
    if ZERO_IS_MISSING:
        arr[arr == 0] = np.nan
    return arr


def plot_one_experiment(file_name, data_dict, metric, title, ylabel, prefix):
    our_keys = resolve_key_template(data_dict.get('0', {}).get('overall_sight', {}), 'our', metric)
    cal_keys = resolve_key_template(data_dict.get('0', {}).get('overall_sight', {}), 'calphad', metric)
    if our_keys is None or cal_keys is None:
        print(f'[SKIP] {file_name}: overall_sight has no {metric} keys '
              f'(our={our_keys}, calphad={cal_keys})')
        return False

    our_data = np.zeros(3)
    calphad_data = np.zeros(3)
    our_std = np.zeros(3)
    calphad_std = np.zeros(3)

    # 从 3 个 run 取每相区的 mean 和 std
    for i in range(3):
        our_arr = collect(data_dict, our_keys, i)
        cal_arr = collect(data_dict, cal_keys, i)
        our_data[i] = np.nanmean(our_arr) if our_arr.size and not np.all(np.isnan(our_arr)) else np.nan
        our_std[i] = np.nanstd(our_arr) if our_arr.size and not np.all(np.isnan(our_arr)) else 0.0
        calphad_data[i] = np.nanmean(cal_arr) if cal_arr.size and not np.all(np.isnan(cal_arr)) else np.nan
        calphad_std[i] = np.nanstd(cal_arr) if cal_arr.size and not np.all(np.isnan(cal_arr)) else 0.0

    x = np.arange(3)
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.12, right=0.97)

    bars_our = ax.bar(x - width / 2, np.nan_to_num(our_data), width=width,
                      color=PHASE_COLORS, linewidth=0.8,
                      alpha=0.92, label='This work', zorder=3)
    bars_cal = ax.bar(x + width / 2, np.nan_to_num(calphad_data), width=width,
                      color=CAL_COLOR, linewidth=0.8,
                      alpha=0.92, label='CALPHAD', zorder=3)

    # 误差棒已按要求去掉（mean 与 s.d. 仍照常计算，只是不画出来）

    def _label(bars, vals, text_colors):
        for b, v, c in zip(bars, vals, text_colors):
            if np.isnan(v) or v <= 0:
                continue
            ax.text(b.get_x() + b.get_width() / 2., v + 0.018,
                    f'{v:.3f}', ha='center', va='bottom',
                    fontsize=9, color=c, fontweight='bold')

    _label(bars_our, our_data, [darken(c) for c in PHASE_COLORS])
    _label(bars_cal, calphad_data, ['#333333'] * 3)

    ax.set_title(f'{title}\n{DISPLAY_NAME.get(file_name, file_name)}',
                 fontsize=18.5, fontweight='bold', pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(PHASE_LABELS, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18, labelpad=8)
    finite = [v for v in np.concatenate([our_data, calphad_data]) if np.isfinite(v)]
    ymax = max(finite) if finite else 0.0
    ax.set_ylim(0, min(1.0, max(1.08, ymax * 1.18 if ymax < 1 else 1.08)))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_yticklabels([f'{i:1f}' for i in np.linspace(0,1,6)], fontsize=18)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'))
    # ax.grid(axis='y', linestyle='--', linewidth=0.6, alpha=0.55, zorder=0)
    ax.grid(axis='x', linestyle=':',  linewidth=0.4, alpha=0.3,  zorder=0)

    # 图例：三种相区颜色 + CALPHAD 中性灰
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, label=l, alpha=0.92)
               for c, l in zip(PHASE_COLORS, PHASE_LABELS)]
    handles.append(Patch(facecolor=CAL_COLOR, label='CALPHAD', alpha=0.92))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.13),
              frameon=False, fontsize=14, ncol=4, columnspacing=1.6,
              handlelength=1.4)

    out_path = os.path.join(PNG_DIR, f'all_phase_{prefix}{file_name}.png')
    plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[SAVED] {out_path}')
    return True


# ---------- 遍历 summary.json 里的全部实验 ----------
counts = {metric: 0 for metric, _, _, _ in METRICS}
for file_name, data_dict in summary.items():
    for metric, title, ylabel, prefix in METRICS:
        if plot_one_experiment(file_name, data_dict, metric, title, ylabel, prefix):
            counts[metric] += 1

total = sum(counts.values())
detail = ', '.join(f'{metric}={counts[metric]}' for metric, _, _, _ in METRICS)
print(f'\nGenerated {total} phase region plots ({detail}) '
      f'from {len(summary)} experiments -> {PNG_DIR}')
