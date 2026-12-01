"""Within-system phase-label KDE overlap from existing self-trained embeddings.

Each system has its own PCA, shared by all labels of that system. No
coordinates or point clouds from different encoders are compared.
"""
from pathlib import Path
import argparse
import itertools
import json
import hashlib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from export_label_kde_overlap import export_results


def estimate_overlap(a, b, bandwidth, samples, rng):
    # Draw from q=(p_a+p_b)/2. Integral min(p_a,p_b) = E_q[min(p_a,p_b)/q].
    ka = KernelDensity(bandwidth=bandwidth, rtol=1e-5).fit(a)
    kb = KernelDensity(bandwidth=bandwidth, rtol=1e-5).fit(b)
    select_a = rng.random(samples) < 0.5
    points = np.empty((samples, 3))
    points[select_a] = a[rng.integers(len(a), size=select_a.sum())]
    points[~select_a] = b[rng.integers(len(b), size=(~select_a).sum())]
    points += rng.normal(scale=bandwidth, size=points.shape)
    la, lb = ka.score_samples(points), kb.score_samples(points)
    weights = np.exp(np.log(2) + np.minimum(la, lb) - np.logaddexp(la, lb))
    value = float(weights.mean())
    se = float(weights.std(ddof=1) / np.sqrt(samples))
    return {
        'overlap': value,
        'monte_carlo_standard_error': se,
        'approximate_95pct_numerical_interval': [max(0., value-1.96*se), min(1., value+1.96*se)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=12000)
    parser.add_argument('--seed', type=int, default=20261008)
    args = parser.parse_args()
    if args.samples < 100:
        parser.error('--samples must be at least 100')
    base = Path(__file__).resolve().parent
    rng = np.random.default_rng(args.seed)
    report = {
        'method': {
            'scope': 'within each independently self-trained system, training embeddings only',
            'input': '*_result/self_result/result.json: train_embedding and train_label',
            'preprocessing': 'StandardScaler fit on all training embeddings of one system',
            'projection': 'one PCA(n_components=3, whiten=True) per system, shared by all labels',
            'kde': 'Gaussian KDE; common isotropic bandwidth for all labels in pooled-whitened PCA coordinates',
            'base_bandwidth': 'n_total ** (-1/7), pooled Scott scaling for dimension 3',
            'bandwidth_factors': [0.75, 1.0, 1.25],
            'definition': 'integral min(p_label_a(z), p_label_b(z)) dz; normalized conditional class densities',
            'integration': 'importance Monte Carlo sampled from (p_a+p_b)/2; covers unbounded Gaussian tails',
            'integration_samples_per_pair_per_bandwidth': args.samples,
            'seed': args.seed,
            'interpretation': '0: separated class distributions; 1: identical class distributions',
            'limitations': [
                'Measures training-label overlap after 3D projection, not held-out generalization.',
                'PCA discards information and KDE smoothing affects overlap.',
                'Numerical intervals quantify Monte Carlo error only, not sampling or training uncertainty.',
                'Class priors are not included; class imbalance does not directly weight the overlap.',
            ],
        },
        'systems': {},
    }
    inputs = sorted(base.glob('*_result/self_result/result.json'))
    if not inputs:
        raise FileNotFoundError('No self-trained embedding exports found')
    for path in inputs:
        name = path.parent.parent.name.removesuffix('_result')
        data = json.loads(path.read_text(encoding='utf-8'))
        x = np.asarray(data['train_embedding'], dtype=float)
        y = np.asarray(data['train_label'], dtype=int)
        if x.ndim != 2 or len(x) != len(y) or min(x.shape) < 3 or not np.isfinite(x).all():
            raise ValueError(f'Invalid embedding or labels: {path}')
        scaled = StandardScaler().fit_transform(x)
        pca = PCA(n_components=3, whiten=True, svd_solver='full')
        z = pca.fit_transform(scaled)
        if pca.explained_variance_[-1] < 1e-12:
            raise ValueError(f'Embedding has fewer than three nondegenerate PCA dimensions: {name}')
        groups = {int(label): z[y == label] for label in np.unique(y)}
        h = len(x) ** (-1/7)
        result = {
            'source': str(path.relative_to(base)),
            'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'n_training_samples': len(x),
            'embedding_dimension': x.shape[1],
            'class_counts': {str(k): len(v) for k,v in groups.items()},
            'pca_explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
            'pca_cumulative_explained_variance_ratio': float(pca.explained_variance_ratio_.sum()),
            'base_bandwidth': h,
            'pairs': {},
        }
        for a,b in itertools.combinations(groups, 2):
            sensitivities = {}
            for factor in [0.75, 1.0, 1.25]:
                sensitivities[str(factor)] = estimate_overlap(groups[a], groups[b], h*factor, args.samples, rng)
            result['pairs'][f'{a}_vs_{b}'] = {
                **sensitivities['1.0'],
                'bandwidth_sensitivity': sensitivities,
            }
        absent = sorted({1,2,3} - set(groups))
        result['absent_labels'] = absent
        report['systems'][name] = result
        pairs = ', '.join(f'{k}={v["overlap"]:.4f}' for k,v in result['pairs'].items())
        print(f'{name}: PCA={result["pca_cumulative_explained_variance_ratio"]:.3f}; {pairs}', flush=True)
    export_results(report, base / 'training_label_kde_overlap_3d')


if __name__ == '__main__':
    main()
