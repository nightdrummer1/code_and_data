"""Export existing within-system KDE results as JSON and one-row-per-pair CSV."""
import argparse
import csv
import json
from pathlib import Path


def export_results(report, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = 'training_label_kde_overlap_3d'
    rows = []
    for system, result in report['systems'].items():
        for pair, values in result['pairs'].items():
            a, b = pair.split('_vs_')
            row = {
                'system': system,
                'label_a': int(a), 'label_b': int(b),
                'n_label_a': result['class_counts'][a],
                'n_label_b': result['class_counts'][b],
                'n_training_samples': result['n_training_samples'],
                'embedding_dimension': result['embedding_dimension'],
                'pca_cumulative_explained_variance_ratio': result['pca_cumulative_explained_variance_ratio'],
                'base_bandwidth': result['base_bandwidth'],
                'overlap': values['overlap'],
                'monte_carlo_standard_error': values['monte_carlo_standard_error'],
                'numerical_95pct_lower': values['approximate_95pct_numerical_interval'][0],
                'numerical_95pct_upper': values['approximate_95pct_numerical_interval'][1],
                'integration_samples': report['method']['integration_samples_per_pair_per_bandwidth'],
                'absent_labels': ';'.join(map(str, result['absent_labels'])),
                'source': result['source'],
            }
            for factor, sensitivity in values['bandwidth_sensitivity'].items():
                row[f'overlap_bandwidth_factor_{factor}'] = sensitivity['overlap']
            rows.append(row)
    if not rows:
        raise ValueError('No label-pair results to export')
    csv_path = output_dir / f'{stem}.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_dir / f'{stem}.json'
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Exported {len(rows)} label pairs from {len(report["systems"])} systems')
    print(csv_path)
    print(json_path)
    return csv_path, json_path


if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output-dir', type=Path, default=base / 'training_label_kde_overlap_3d')
    args = parser.parse_args()
    source = args.input or base / 'training_label_kde_overlap_3d.json'
    if args.input is None and not source.exists():
        source = args.output_dir / 'training_label_kde_overlap_3d.json'
    export_results(json.loads(source.read_text(encoding='utf-8')), args.output_dir)
