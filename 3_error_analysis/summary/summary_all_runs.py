"""Build summary.json / acc_summary.json from every available run folder.

The original notebook assumed exactly three run folders and indexed them by their
position in ``os.listdir``.  This module discovers the run folders explicitly, so an
experiment can contain three, five, or any other number of runs.  It keeps the JSON
layout used by the existing plotting scripts:

summary.json
    [experiment]['0'..'N-1'][system] = per-phase accuracy/F1 dictionaries
    [experiment]['0'..'N-1']['overall_sight'] = per-phase lists over systems
    [experiment]['our_average_acc'], ['calphad_average_acc'] = per-system mean baseline
    [experiment]['our_average_f1'], ['calphad_average_f1'] = per-phase mean over runs

acc_summary.json
    [experiment]['0'..'N-1'][system] = pooled accuracy of that run
    [experiment]['0'..'N-1']['overall_sight'] = pooled accuracies over systems
    [experiment]['0'..'N-1']['calphad_accuracy'] = CALPHAD accuracies over systems
    [experiment]['our_average_acc'], ['calphad_average_acc'] = per-system means
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


OUR_SYSTEMS = [
    'Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr', 'Fe-Co-Al', 'Fe-Co-Cr',
    'Fe-Co-Ni', 'Fe-Cr-Al', 'Fe-Ni-Al', 'Fe-Ni-Cr', 'Ni-Cr-Al',
]
DEFFRENNES_SYSTEMS = [
    'Al-Cu-Mg', 'Mg-Si-Zn', 'Al-Cu-Si', 'Al-Cu-Zn', 'Al-Mg-Si',
    'Al-Mg-Zn', 'Al-Si-Zn', 'Cu-Mg-Si', 'Cu-Mg-Zn', 'Cu-Si-Zn',
]

EXPERIMENTS = [
    'deffrennes_dnn_cross',
    'deffrennes_dnn_dev',
    'deffrennes_rf_cross',
    'deffrennes_rf_dev',
    'our_dnn_cross',
    'our_dnn_dev',
    'our_rf_cross',
    'our_rf_dev',
    'our_dnn_cv',
]

PHASES = (1, 2, 3)
PHASE_INDEX = {1: 0, 2: 1, 3: 2}


def _natural_key(name: str):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', name)]


def _run_dirs(experiment_dir: Path) -> list[Path]:
    return sorted((p for p in experiment_dir.iterdir() if p.is_dir()),
                  key=lambda p: _natural_key(p.name))


def _canonical_system(folder_name: str, systems: list[str]) -> str | None:
    """Match both plain names and names with a numeric/hash suffix."""
    matches = [s for s in systems if folder_name == s or folder_name.startswith(s)]
    return max(matches, key=len) if matches else None


def _prediction_file(system_dir: Path, model_type: str) -> Path | None:
    names = ('pred.csv', 'predictions.csv') if model_type == 'dnn' else ('predictions.csv',)
    for name in names:
        path = system_dir / name
        if path.exists():
            return path
    for path in system_dir.glob('*pred*.csv'):
        return path
    return None


def _column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    return next((name for name in candidates if name in df.columns), None)


def _phase_accuracy(true: np.ndarray, pred: np.ndarray, phase: int) -> float:
    """Per-class recall: fraction of samples of `phase` that are predicted as `phase`.

    (The earlier implementation returned the one-vs-rest agreement
    ``accuracy_score(true == phase, pred == phase)``, which also counts every
    correctly rejected sample and is therefore dominated by the class frequencies.)
    """
    if phase not in set(true.tolist()):
        return 0.0
    mask = true == phase
    return float(np.mean(pred[mask] == phase))


def _phase_f1(true: np.ndarray, pred: np.ndarray, phase: int) -> float:
    if phase not in set(true.tolist()):
        return 0.0
    return float(f1_score(true, pred, labels=[phase], average=None, zero_division=0)[0])


def _build_one_run(run_dir: Path, systems: list[str], model_type: str,
                   dataset: pd.DataFrame) -> tuple[dict, dict]:
    overall = {f'{tag}_{metric}_{phase - 1}': []
               for tag in ('our', 'calphad')
               for metric in ('acc', 'f1')
               for phase in PHASES}
    summary_run: dict = {'overall_sight': overall}
    acc_run: dict = {'overall_sight': []}
    calphad_acc: list[float] = []

    found: set[str] = set()
    for folder in sorted(run_dir.iterdir(), key=lambda p: p.name):
        if not folder.is_dir():
            continue
        system = _canonical_system(folder.name, systems)
        if system is None or system in found:
            continue
        pred_path = _prediction_file(folder, model_type)
        if pred_path is None:
            continue

        frame = pd.read_csv(pred_path)
        true_col = _column(frame, ('true', 'n_phases'))
        pred_col = _column(frame, ('prediction', 'pred', 'predicted_n_phases'))
        if true_col is None or pred_col is None:
            continue
        true = frame[true_col].astype(int).to_numpy()
        pred = frame[pred_col].astype(int).to_numpy()
        subset = dataset[dataset['ternary_system'] == system]
        calphad = subset['Label binary'].astype(int).to_numpy()
        n = min(len(true), len(pred), len(calphad))
        if n == 0:
            continue
        true, pred, calphad = true[:n], pred[:n], calphad[:n]

        summary_run[system] = {
            'our_accuracy': {phase - 1: _phase_accuracy(true, pred, phase) for phase in PHASES},
            'calphad_accuracy': {phase - 1: _phase_accuracy(true, calphad, phase) for phase in PHASES},
            'our_f1': {phase - 1: _phase_f1(true, pred, phase) for phase in PHASES},
            'calphad_f1': {phase - 1: _phase_f1(true, calphad, phase) for phase in PHASES},
        }
        acc_run[system] = float(accuracy_score(true, pred))
        acc_run['overall_sight'].append(acc_run[system])
        calphad_acc.append(float(accuracy_score(true, calphad)))

        for phase in PHASES:
            c = phase - 1
            overall[f'our_acc_{c}'].append(summary_run[system]['our_accuracy'][c])
            overall[f'calphad_acc_{c}'].append(summary_run[system]['calphad_accuracy'][c])
            overall[f'our_f1_{c}'].append(summary_run[system]['our_f1'][c])
            overall[f'calphad_f1_{c}'].append(summary_run[system]['calphad_f1'][c])
        found.add(system)

    if found != set(systems):
        missing = sorted(set(systems) - found)
        raise FileNotFoundError(f'{run_dir}: missing systems {missing}')
    acc_run['calphad_accuracy'] = calphad_acc
    return summary_run, acc_run


def build_summaries(base_dir: Path | str) -> tuple[dict, dict]:
    base_dir = Path(base_dir)
    summary: dict = {}
    acc_summary: dict = {}

    for experiment in EXPERIMENTS:
        experiment_dir = base_dir / experiment
        if not experiment_dir.is_dir():
            continue
        who = experiment.split('_')[0]
        systems = OUR_SYSTEMS if who == 'our' else DEFFRENNES_SYSTEMS
        model_type = 'dnn' if 'dnn' in experiment else 'rf'
        dataset = pd.read_csv(base_dir / 'dataset' / f'{who}.csv')
        runs = _run_dirs(experiment_dir)

        summary[experiment] = {}
        acc_summary[experiment] = {}
        acc_rows, cal_rows = [], []
        for index, run_dir in enumerate(runs):
            run_summary, run_acc = _build_one_run(run_dir, systems, model_type, dataset)
            summary[experiment][str(index)] = run_summary
            acc_summary[experiment][str(index)] = run_acc
            acc_rows.append(run_acc['overall_sight'])
            cal_rows.append(run_acc['calphad_accuracy'])

        summary[experiment]['our_average_acc'] = np.mean(acc_rows, axis=0).tolist()
        summary[experiment]['calphad_average_acc'] = np.mean(cal_rows, axis=0).tolist()
        acc_summary[experiment]['our_average_acc'] = summary[experiment]['our_average_acc']
        acc_summary[experiment]['calphad_average_acc'] = summary[experiment]['calphad_average_acc']

        summary[experiment]['our_average_f1'] = {}
        summary[experiment]['calphad_average_f1'] = {}
        for phase in PHASES:
            c = phase - 1
            summary[experiment]['our_average_f1'][c] = np.mean(
                [summary[experiment][str(i)]['overall_sight'][f'our_f1_{c}']
                 for i in range(len(runs))], axis=0).tolist()
            summary[experiment]['calphad_average_f1'][c] = np.mean(
                [summary[experiment][str(i)]['overall_sight'][f'calphad_f1_{c}']
                 for i in range(len(runs))], axis=0).tolist()

    return summary, acc_summary


def write_summaries(base_dir: Path | str) -> tuple[dict, dict]:
    base_dir = Path(base_dir)
    summary, acc_summary = build_summaries(base_dir)
    (base_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=4), encoding='utf-8')
    (base_dir / 'acc_summary.json').write_text(
        json.dumps(acc_summary, ensure_ascii=False, indent=4), encoding='utf-8')
    return summary, acc_summary


if __name__ == '__main__':
    summary, acc_summary = write_summaries(Path(__file__).resolve().parent)
    for experiment in summary:
        n_runs = sum(key.isdigit() for key in summary[experiment])
        print(f'{experiment}: {n_runs} runs')
