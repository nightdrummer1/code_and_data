"""
plot_f1_scores.py

Per-phase F1 scores of the four (now five) worked-up experiments, computed directly from the
stored predictions with sklearn:

  1. per-system chart  -- 10 systems x the phase regions that system actually contains
  2. overall chart     -- model vs CALPHAD extrapolation, per phase region

A phase region that a system does not contain (e.g. the three-phase region of Fe-Co-Ni) is
skipped instead of being scored as 0: sklearn would report F1 = 0 for such a class, which
would drag every average down and is not a real score.  No error bars and no background
fill; the spread over the available runs is printed to the console.

Output: png/f1_scores/
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from publication_bar_style import enable_publication_bar_style

enable_publication_bar_style()

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'png', 'f1_scores')
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.axisbelow'] = True

SYSTEMS = ['Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr', 'Fe-Co-Al', 'Fe-Co-Cr',
           'Fe-Co-Ni', 'Fe-Cr-Al', 'Fe-Ni-Al', 'Fe-Ni-Cr', 'Ni-Cr-Al']
PHASES = (1, 2, 3)
PHASE_COLORS = {1: '#4472C4', 2: '#ED7D31', 3: '#70AD47'}
PHASE_LABELS = {1: '1-phase', 2: '2-phase', 3: '3-phase'}

EXPERIMENTS = [
    ('our_dnn_cross', 'dnn', 'DNN + CV'),
    ('our_dnn_cv',    'dnn', 'DNN + SV (graph analysis)'),
    ('our_dnn_dev',   'dnn', 'DNN + SV (tuned)'),
    ('our_rf_cross',  'rf',  'RF + CV'),
    ('our_rf_dev',    'rf',  'RF + SV'),
]


def run_dirs(exp_dir):
    """Every run folder in an experiment, ordered naturally (1, 2, ..., 10)."""
    return sorted((p for p in exp_dir.iterdir() if p.is_dir()),
                  key=lambda p: [int(t) if t.isdigit() else t.lower()
                                 for t in re.split(r'(\d+)', p.name)])

dataset = pd.read_csv(os.path.join(BASE, 'dataset', 'our.csv'))


def read_predictions(group, model_type):
    """(y_true, y_pred) of one system folder, or None when the file is not usable."""
    csv_name = 'pred.csv' if model_type == 'dnn' else 'predictions.csv'
    path = os.path.join(group, csv_name)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    true_col = next((c for c in ('true', 'n_phases') if c in df.columns), None)
    pred_col = next((c for c in ('prediction', 'pred', 'predicted_n_phases') if c in df.columns), None)
    if true_col is None or pred_col is None:
        return None
    return df[true_col].values.astype(int), df[pred_col].values.astype(int)


# f1[exp][system][phase] = [per-run F1 values]; a phase the system does not contain is NaN
f1 = {}
calphad_f1 = {}

for exp_key, model_type, display in EXPERIMENTS:
    exp_dir = os.path.join(BASE, exp_key)
    if not os.path.isdir(exp_dir):
        print(f'[SKIP] {exp_key} (folder not found)')
        continue

    f1[exp_key] = {s: {p: [] for p in PHASES} for s in SYSTEMS}

    for sys_name in SYSTEMS:
        cal_done = False
        for fold_path in run_dirs(Path(exp_dir)):
            folder = next((d.name for d in fold_path.iterdir()
                           if d.is_dir()
                           and (re.sub(r'\d+$', '', d.name) == sys_name
                                if model_type == 'dnn' else d.name == sys_name)), None)
            if folder is None:
                continue
            got = read_predictions(str(fold_path / folder), model_type)
            if got is None:
                continue
            y_true, y_pred = got
            present = sorted(set(y_true))                 # regions this system really contains

            for ph in PHASES:
                f1[exp_key][sys_name][ph].append(
                    f1_score(y_true, y_pred, labels=[ph], average=None, zero_division=0)[0]
                    if ph in present else np.nan)

            if not cal_done:                              # CALPHAD is the same for every run
                sub = dataset[dataset['ternary_system'] == sys_name]
                y_cal = sub['Label binary'].values.astype(int)[:len(y_true)]
                for ph in PHASES:
                    calphad_f1.setdefault(exp_key, {s: {} for s in SYSTEMS})[sys_name][ph] = (
                        f1_score(y_true, y_cal, labels=[ph], average=None, zero_division=0)[0]
                        if ph in present else np.nan)
                cal_done = True

    n_folds = max((len(f1[exp_key][s][p]) for s in SYSTEMS for p in PHASES), default=0)
    print(f'[LOADED] {exp_key}: {len(SYSTEMS)} systems x {n_folds} runs')


def mean_of(values):
    return float(np.nanmean(values)) if np.any(np.isfinite(values)) else np.nan


def bar_heights(heights):
    """NaN (phase absent) -> 0 so that the bar style helper still gets finite extents."""
    return [0.0 if not np.isfinite(h) else h for h in heights]


for exp_key, _, display in EXPERIMENTS:
    if exp_key not in f1:
        continue

    # ---------- chart 1: per system, per phase region ----------
    x = np.arange(len(SYSTEMS))
    width = 0.26
    fig, ax = plt.subplots(figsize=(14, 6))
    for pi, ph in enumerate(PHASES):
        heights = [mean_of(f1[exp_key][s][ph]) for s in SYSTEMS]
        bars = ax.bar(x + (pi - 1) * width, bar_heights(heights), width, color=PHASE_COLORS[ph],
                      alpha=0.9, edgecolor='white', linewidth=0.6, label=PHASE_LABELS[ph])
        for bar, h in zip(bars, heights):
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f'{h:.3f}',
                        ha='center', va='bottom', fontsize=6.5, fontweight='bold', rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(SYSTEMS, rotation=30, ha='right', fontsize=10)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title(f'Per-Phase F1 Score - {display}', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    fig.savefig(os.path.join(OUT_DIR, f'{exp_key}_per_phase_f1.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # ---------- chart 2: overall per phase region, model vs CALPHAD ----------
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    x = np.arange(len(PHASES))
    width = 0.3
    for name, offset, colour, source in (('Model', -width / 2, '#4472C4', 'model'),
                                         ('CALPHAD', width / 2, '#E15759', 'calphad')):
        heights = []
        for ph in PHASES:
            if source == 'model':
                values = [v for s in SYSTEMS for v in f1[exp_key][s][ph]]
            else:
                values = [calphad_f1[exp_key][s][ph] for s in SYSTEMS]
            heights.append(mean_of(values))
        bars = ax.bar(x + offset, bar_heights(heights), width, color=colour, alpha=0.9,
                      edgecolor='white', linewidth=0.6, label=name)
        for bar, h in zip(bars, heights):
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f'{h:.3f}',
                        ha='center', va='bottom', fontsize=9.5, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([PHASE_LABELS[p] for p in PHASES], fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title(f'Overall Per-Phase F1 Score - {display}', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10, loc='lower right', framealpha=0.9)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    fig.savefig(os.path.join(OUT_DIR, f'{exp_key}_overall_f1.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'[SAVED] {exp_key}_per_phase_f1.png / {exp_key}_overall_f1.png')

# ---------- console summary (spread over runs is reported here, not drawn) ----------
print('\n=== F1 summary (phases absent from a system are skipped) ===')
print('%-28s %-8s %-9s %-9s %s' % ('experiment', 'source', '1-phase', '2-phase', '3-phase  (mean +/- sd over runs)'))
for exp_key, _, display in EXPERIMENTS:
    if exp_key not in f1:
        continue
    for source in ('model', 'calphad'):
        cells = []
        for ph in PHASES:
            if source == 'model':
                vals = np.array([v for s in SYSTEMS for v in f1[exp_key][s][ph]], dtype=float)
            else:
                vals = np.array([calphad_f1[exp_key][s][ph] for s in SYSTEMS], dtype=float)
            vals = vals[np.isfinite(vals)]
            cells.append(f'{vals.mean():.3f} +/- {vals.std():.3f}' if vals.size else 'n/a')
        print('%-28s %-8s %-9s %-9s %s' % (display, source, cells[0], cells[1], cells[2]))
print(f'\nAll plots saved to {OUT_DIR}')
