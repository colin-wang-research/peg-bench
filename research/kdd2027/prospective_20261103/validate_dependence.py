#!/usr/bin/env python3
"""Audit saved dependent-path results using independent closed-form accounting."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(root):
    root = Path(root)
    manifest = json.loads((root/'MANIFEST.json').read_text())
    protocol = json.loads((root/'PROTOCOL.json').read_text())
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
    with gzip.open(root/'replications.csv.gz', 'rt') as f:
        records = list(csv.DictReader(f))
    summaries = list(csv.DictReader((root/'summary.csv').open()))
    count = protocol['independent_long_paths_per_rho']
    if manifest['pilot']:
        count = protocol['pilot_paths_per_rho']
    assert len(records) == count * 3 * 3 * 2 * 2 * 2
    assert len(summaries) == 72
    estimates = {}
    truths = {}
    all_seeds = []
    signals = np.array([-1., -1/3, 1/3, 1.])
    cost = protocol['cost']
    max_error = 0.
    for rho in protocol['rhos']:
        with np.load(root/f'exogenous_rho_{rho}.npz') as saved:
            states = saved['states']
            all_seeds.extend(map(int, saved['seeds']))
        assert states.shape == (count, 3073)
        for n in protocol['sample_days']:
            h = n * protocol['steps_per_day']
            observed = signals[states[:, :h]]
            future = signals[states[:, 1:h+1]]
            totals = []
            for q in (np.ones_like(observed), -np.ones_like(observed), np.sign(observed)):
                # Cash identity: all changes from flat start to flat finish.
                charges = cost * np.abs(np.diff(q, axis=1, prepend=0, append=0)).sum(axis=1)
                totals.append((q*future).sum(axis=1)-charges)
            estimates[rho, n, 'null_L_minus_S'] = (totals[0]-totals[1])/n
            estimates[rho, n, 'alt_F_minus_L'] = (totals[2]-totals[0])/n
            truths[rho, n, 'null_L_minus_S'] = 0.
            truths[rho, n, 'alt_F_minus_L'] = (h*2*rho/3 - cost*(h-1)*(1-rho))/n
    assert len(set(all_seeds)) == len(all_seeds)
    for row in records:
        key = float(row['rho']), int(row['days']), row['contrast']
        expected = estimates[key][int(row['replication'])]
        max_error = max(max_error, abs(float(row['estimate'])-expected))
        assert abs(float(row['estimate'])-expected) < 1e-10
        truth = truths[key]
        assert abs(float(row['exact_difference'])-truth) < 1e-9
        lo, hi = float(row['lower']), float(row['upper'])
        assert int(row['covered']) == int(lo-1e-12 <= truth <= hi+1e-12)
        assert int(row['excludes_zero']) == int(lo > 1e-12 or hi < -1e-12)
    for row in summaries:
        selected = [r for r in records if all(r[k] == row[k] for k in ('rho', 'days', 'block_days', 'contrast', 'interval'))]
        assert len(selected) == count
        assert abs(sum(int(r['covered']) for r in selected)/count-float(row['coverage'])) < 1e-12
        assert abs(sum(int(r['excludes_zero']) for r in selected)/count-float(row['zero_exclusion_rate'])) < 1e-12
        if row['contrast'].startswith('null'):
            assert float(row['empirical_sd_of_estimate']) > 0
    return {'passed': True, 'files_hashed': len(manifest['files']),
            'records_checked': len(records), 'summary_cells_checked': len(summaries),
            'independent_seeds': len(all_seeds), 'max_cash_identity_error': max_error,
            'truth_check': 'stationary analytic values, independent of forward DP code',
            'accounting_check': 'all saved paths; gross less variation from flat start to flat finish',
            'output_bytes': sum(p.stat().st_size for p in root.iterdir() if p.is_file())}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = audit(args.directory)
    body = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(body)
    print(body)
