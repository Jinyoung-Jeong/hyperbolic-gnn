"""Recompute Table A2 from all released trajectory-level measurements."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('final_mse', 'mean_mse', 'shock_region_mse', 'overshoot', 'undershoot')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite(value):
    return str(value).lower() == 'true'


def average(values):
    values = [float(v) if v not in ('', None) else float('nan') for v in values]
    return statistics.mean(values) if values and all(map(math.isfinite, values)) else None


def gain(parent, conditioned):
    return 100 * (parent - conditioned) / parent if parent is not None and conditioned is not None and parent > 0 else None


def aggregate(rows, protocol):
    conditions = ['original_1024'] + [f'unseen_{n}' for n in protocol['target_nodes']]
    expected = set(itertools.product(protocol['data_seeds'], protocol['knn'], protocol['models'], conditions, protocol['trajectory_indices']))
    keys = [(int(r['data_seed']), int(r['knn']), r['model'], r['condition'], int(r['trajectory_index'])) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('Missing, duplicate, or unexpected evaluation cases')
    setting_rows = []
    for seed, knn, condition, model in itertools.product(protocol['data_seeds'], protocol['knn'], conditions, protocol['models']):
        selected = [r for r in rows if (int(r['data_seed']), int(r['knn']), r['condition'], r['model']) == (seed, knn, condition, model)]
        row = dict(data_seed=seed, knn=knn, condition=condition, model=model,
                   nodes=int(selected[0]['nodes']), n_cases=len(selected),
                   nonfinite_cases=sum(not finite(r['finite']) for r in selected))
        row.update({key: average([r[key] for r in selected]) for key in METRICS})
        setting_rows.append(row)
    paired = []
    for seed, knn, condition in itertools.product(protocol['data_seeds'], protocol['knn'], conditions):
        selected = {r['model']: r for r in setting_rows if (r['data_seed'], r['knn'], r['condition']) == (seed, knn, condition)}
        parent, conditioned = selected['geometry_no_cfl'], selected['geometry_abs_cfl']
        row = dict(data_seed=seed, knn=knn, condition=condition, nodes=parent['nodes'])
        for key in METRICS:
            row[f'no_cfl_{key}'] = parent[key]
            row[f'abs_cfl_{key}'] = conditioned[key]
            row[f'{key}_reduction_percent'] = gain(parent[key], conditioned[key])
        paired.append(row)
    summary = []
    for condition in conditions:
        selected = [r for r in paired if r['condition'] == condition]
        row = dict(condition=condition, nodes=selected[0]['nodes'], n_settings=len(selected))
        for key in METRICS:
            row[f'no_cfl_{key}'] = average([r[f'no_cfl_{key}'] for r in selected])
            row[f'abs_cfl_{key}'] = average([r[f'abs_cfl_{key}'] for r in selected])
            row[f'mean_paired_{key}_reduction_percent'] = average([r[f'{key}_reduction_percent'] for r in selected])
        row['final_mse_wins'] = sum(r['final_mse_reduction_percent'] is not None and r['final_mse_reduction_percent'] > 0 for r in selected)
        row['nonfinite_cases'] = sum(not finite(r['finite']) for r in rows if r['condition'] == condition)
        summary.append(row)
    return setting_rows, paired, summary


def check_table(expected, saved, identity):
    expected = {tuple(str(r[k]) for k in identity): r for r in expected}
    observed = {tuple(r[k] for k in identity): r for r in saved}
    if expected.keys() != observed.keys() or len(observed) != len(saved):
        raise AssertionError('Table row keys differ')
    for row_key, row in expected.items():
        for name, value in row.items():
            actual = observed[row_key][name]
            if isinstance(value, (int, float)):
                assert math.isclose(float(actual), value, rel_tol=1e-10, abs_tol=1e-12), (row_key, name)
            elif value is None:
                assert actual == '', (row_key, name)
            else:
                assert actual == value, (row_key, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results/cross_graph')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cross_graph.json')
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text(encoding='utf-8'))
    rows = read_csv(args.results_dir / 'case_metrics.csv')
    settings, pairs, summary = aggregate(rows, protocol)
    for name, expected, identity in [
        ('setting_metrics.csv', settings, ('data_seed', 'knn', 'condition', 'model')),
        ('paired_settings.csv', pairs, ('data_seed', 'knn', 'condition')),
        ('cross_graph_summary.csv', summary, ('condition',)),
    ]:
        check_table(expected, read_csv(args.results_dir / name), identity)
    print(f'PASS: {len(rows)} cases; {len(settings)} model-setting rows; {len(pairs)} paired settings; {len(summary)} Table A2 rows')


if __name__ == '__main__':
    main()
