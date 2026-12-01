"""
summary_io.py -- shared readers for the all_result summary files.

acc_summary.json
    [experiment]['our_average_acc']      per-system accuracy, already averaged over all runs
    [experiment]['calphad_average_acc']  CALPHAD extrapolation baseline

summary.json
    [experiment]['0'|'1'|...]            every available repeated run
    ['overall_sight']['<tag>_f1_<c>']    one-vs-rest F1 of phase region c (c = 0,1,2 ->
                                         one-, two-, three-phase region), one value per system
    ['overall_sight']['<tag>_acc_<c>']   the same for accuracy

The F1 charts use summary.json: a system's value is the mean over the runs of the mean
over its available phase regions (the standard macro-F1 definition). The accuracy arrays
of summary.json are one-vs-rest accuracies whose mean is (1 + 2 x pooled accuracy) / 3,
so accuracy always comes from acc_summary.json instead.

A value of 0 means the system has no sample of that region (e.g. Fe-Co-Ni has no
three-phase compositions) and is treated as missing.
"""

import csv
import json
import os

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
REGIONS = (0, 1, 2)

SYSTEMS = {
    'our': ['Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr', 'Fe-Co-Al', 'Fe-Co-Cr',
            'Fe-Co-Ni', 'Fe-Cr-Al', 'Fe-Ni-Al', 'Fe-Ni-Cr', 'Ni-Cr-Al'],
    'deffrennes': ['Al-Cu-Mg', 'Al-Cu-Si', 'Al-Cu-Zn', 'Al-Mg-Si', 'Al-Mg-Zn',
                   'Al-Si-Zn', 'Cu-Mg-Si', 'Cu-Mg-Zn', 'Cu-Si-Zn', 'Mg-Si-Zn'],
}

# (experiment suffix, label, colour)
SERIES = [('rf_cross', 'RF+CV', '#2196F3'),
          ('rf_dev', 'RF+SV', '#64B5F6'),
          ('dnn_cross', 'DNN+CV', '#FF9800'),
          ('dnn_dev', 'DNN+SV', '#FFB74D'),
          ('calphad', 'CALPHAD', '#4CAF50')]

ACC = json.load(open(os.path.join(BASE, 'acc_summary.json'), encoding='utf-8'))
SUMM = json.load(open(os.path.join(BASE, 'summary.json'), encoding='utf-8'))


_PRESENT = {}


def _present_regions(who):
    """{system: set of phase-region indices} present in dataset/<who>.csv (1/2/3 -> 0/1/2)."""
    if who not in _PRESENT:
        regions = {}
        with open(os.path.join(BASE, 'dataset', f'{who}.csv'), encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                regions.setdefault(row['ternary_system'], set()).add(int(float(row['n_phases'])) - 1)
        _PRESENT[who] = regions
    return _PRESENT[who]


def _run_keys(exp):
    """Run keys present in summary.json, ordered numerically (0, 1, ...)."""
    return tuple(sorted((key for key in SUMM.get(exp, {}) if key.isdigit()), key=int))


def _per_region(exp, tag, metric):
    """(regions, runs, systems) array; regions absent from a system are set to NaN.

    A region-specific F1 of 0 is kept -- it is a genuine score, not a missing value;
    only regions that the dataset shows to be absent (e.g. the three-phase region of
    Fe-Co-Ni) are dropped.
    """
    runs = _run_keys(exp)
    if not runs:
        raise KeyError(f'{exp}: no numeric run keys in summary.json')
    a = np.array([[SUMM[exp][r]['overall_sight'][f'{tag}_{metric}_{c}'] for r in runs]
                  for c in REGIONS], dtype=float)
    who = exp.split('_')[0]
    present = _present_regions(who)
    for i, name in enumerate(SYSTEMS[who]):
        for c in REGIONS:
            if c not in present.get(name, set(REGIONS)):
                a[c, :, i] = np.nan
    return a


def accuracy(exp):
    """Per-system pooled accuracy, or None when acc_summary.json has no such experiment."""
    return np.array(ACC[exp]['our_average_acc'], dtype=float) if exp in ACC else None


def calphad_accuracy(exp):
    return np.array(ACC[exp]['calphad_average_acc'], dtype=float)


def f1(exp):
    """Per-system macro-F1 = mean over the runs of the mean over the available phase
    regions, or None when summary.json has no such experiment."""
    if exp not in SUMM:
        return None
    return np.nanmean(np.nanmean(_per_region(exp, 'our', 'f1'), axis=0), axis=0)


def calphad_f1(exp):
    return np.nanmean(np.nanmean(_per_region(exp, 'calphad', 'f1'), axis=0), axis=0)
