"""Analyze training-label overlap for every saved test/development run."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from label_kde_overlap import estimate_overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=20261008)
    args = parser.parse_args()
    if args.samples < 100:
        parser.error('--samples must be >= 100')
    base = Path(__file__).resolve().parent
    output = base / 'training_label_kde_overlap_3d' / 'validation_runs_training_label_kde_overlap_3d.json'
    paths = sorted(p for p in base.glob('*_result/*/result.json') if p.parent.name != 'self_result')
    if not paths:
        raise FileNotFoundError('No test/development run exports found')
    report = {
        'method': {
            'input_pattern': '*_result/<development_system>/result.json; self_result excluded',
            'embedding_field': 'train_embedding', 'label_field': 'train_label',
            'scope': 'within the pooled training set of each saved test/development model',
            'preprocessing': 'StandardScaler fit to train_embedding, followed by shared 3D PCA whiten=True within that run',
            'density': 'Gaussian KDE for each label; common bandwidth n_train**(-1/7) in whitened coordinates',
            'bandwidth_factors': [0.75, 1.0, 1.25],
            'overlap': 'integral min(p_a,p_b); each class density normalized independently',
            'integration': 'importance Monte Carlo from equal mixture of the two KDEs',
            'samples_per_pair_per_bandwidth': args.samples,
            'kde_evaluation_relative_tolerance': 1e-5,
            'seed': args.seed,
            'numerical_intervals': 'Monte Carlo error only, not data/training confidence intervals',
            'interpretation': 'training-set label separation in projected representation, not extrapolation accuracy',
        },
        'expected_runs': len(paths), 'completed_runs': 0, 'runs': {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic per-run seeds permit safe resumption without recomputing completed runs.
    if output.exists():
        previous = json.loads(output.read_text(encoding='utf-8'))
        if previous['method'] != report['method']:
            raise ValueError('Existing output uses different settings; use matching settings or a new filename')
        report['runs'] = previous['runs']
    for index, path in enumerate(paths):
        test = path.parent.parent.name.removesuffix('_result')
        dev = path.parent.name
        key = f'{test}/dev_{dev}'
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if key in report['runs'] and report['runs'][key]['source_sha256'] == digest:
            continue
        data = json.loads(raw)
        x, y = np.asarray(data['train_embedding'], dtype=float), np.asarray(data['train_label'], dtype=int)
        if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all():
            raise ValueError(f'Invalid training data: {path}')
        pca = PCA(n_components=3, whiten=True, svd_solver='full')
        z = pca.fit_transform(StandardScaler().fit_transform(x))
        if pca.explained_variance_[-1] < 1e-12:
            raise ValueError(f'Degenerate PCA: {path}')
        groups = {int(label): z[y == label] for label in np.unique(y)}
        h = len(x)**(-1/7)
        result = {
            'test_system': test, 'development_system': dev,
            'source': str(path.relative_to(base)), 'source_sha256': digest,
            'n_training_samples': len(x), 'embedding_dimension': x.shape[1],
            'class_counts': {str(k): len(v) for k,v in groups.items()},
            'absent_labels': sorted({1,2,3} - set(groups)),
            'pca_explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
            'pca_cumulative_explained_variance_ratio': float(pca.explained_variance_ratio_.sum()),
            'base_bandwidth': h, 'pairs': {},
        }
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, index]))
        for a,b in itertools.combinations(groups, 2):
            sensitivity = {str(f): estimate_overlap(groups[a], groups[b], h*f, args.samples, rng) for f in [0.75,1.,1.25]}
            result['pairs'][f'{a}_vs_{b}'] = {**sensitivity['1.0'], 'bandwidth_sensitivity': sensitivity}
        report['runs'][key] = result
        report['completed_runs'] = len(report['runs'])
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        print(f'{len(report["runs"])}/{len(paths)} {key} completed', flush=True)
    report['completed_runs'] = len(report['runs'])
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Saved {report["completed_runs"]} runs to {output}', flush=True)


if __name__ == '__main__':
    main()
