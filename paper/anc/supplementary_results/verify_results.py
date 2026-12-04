#!/usr/bin/env python3
"""Reconstruct PEG-Bench supplementary numbers from adjacent derived records.

Requires only NumPy and the Python standard library. No raw data, fitting,
downloads, parent-directory imports, or performance reruns are needed.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def close(actual, expected, message):
    if not np.allclose(actual, expected, rtol=1e-11, atol=1e-12):
        raise ValueError(f'{message}: {actual!r} != {expected!r}')


def verify_manifest():
    manifest = read_json('MANIFEST.json')
    for name, entry in manifest['files'].items():
        if Path(name).name != name:
            raise ValueError('Manifest names must refer to adjacent files')
        content = (ROOT / name).read_bytes()
        if len(content) != entry['bytes'] or hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise ValueError(f'File fingerprint mismatch: {name}')
    return len(manifest['files'])


def verify_retail():
    daily, intervals = rows('retail_paired_daily.csv'), rows('retail_paired_intervals.csv')
    components = rows('retail_daily_components.csv')
    summary = read_json('retail_summary.json')
    dates = sorted({r['date'] for r in daily})
    if len(dates) != 61 or not np.all(np.diff(np.array(dates, dtype='datetime64[D]')).astype(int) == 1):
        raise ValueError('Expected 61 consecutive common retail dates')
    pairs = [('LightGBM', 'Ridge'), ('LightGBM', 'Seasonal'), ('KMeans64', 'LightGBM')]
    by = {(r['model'], r['date']): r for r in components}
    if len(by) != len(components) or len(by) != 4 * 61:
        raise ValueError('Duplicate or missing daily component rows')
    for row in components:
        close(float(row['order_coefficient']), .1, 'order coefficient')
        expected = (.05 * float(row['mean_inventory']) + float(row['mean_shortage'])
                    + .1 * float(row['order_fraction']))
        close(float(row['mean_cost']), expected, 'daily additive cost identity')
    daily_lookup = {(r['model_b'], r['model_a'], r['date']): r for r in daily}
    if len(daily_lookup) != len(daily) or len(daily) != 3 * 61:
        raise ValueError('Duplicate or missing paired daily rows')
    delta = np.empty((61, 3))
    for j, (b, a) in enumerate(pairs):
        for i, date in enumerate(dates):
            record = daily_lookup[b, a, date]
            if int(record['products']) != 256:
                raise ValueError('Unexpected retail product count')
            mean_b, mean_a = float(by[b, date]['mean_cost']), float(by[a, date]['mean_cost'])
            close(mean_b, float(record['mean_cost_b']), 'paired numerator cost')
            close(mean_a, float(record['mean_cost_a']), 'paired reference cost')
            delta[i, j] = mean_b - mean_a
            close(delta[i, j], float(record['mean_product_cost_difference']), 'paired daily difference')
    rebuilt = []
    for block in (7, 14):
        with np.load(ROOT / f'retail_bootstrap_block_{block}.npz', allow_pickle=False) as saved:
            if list(zip(saved['comparison_b'], saved['comparison_a'])) != pairs:
                raise ValueError('Bootstrap comparison order mismatch')
            index = saved['date_indices']
            rng = np.random.default_rng(20261016 + block)
            starts = rng.integers(0, 61, (19999, math.ceil(61 / block)))
            regenerated = ((starts[:, :, None] + np.arange(block)) % 61).reshape(19999, -1)[:, :61]
            if not np.array_equal(index, regenerated):
                raise ValueError('Seed-based reconstruction differs from saved date indices')
            bootstrap = delta[index].mean(axis=1)
            close(bootstrap, saved['mean_differences'], 'all bootstrap draws')
            for j, (b, a) in enumerate(pairs):
                row = next(r for r in intervals if r['model_b'] == b and r['model_a'] == a and int(r['block_length']) == block)
                quantiles = np.quantile(bootstrap[:, j], [.025, .975, .05 / 6, 1 - .05 / 6])
                fields = ['pointwise_low', 'pointwise_high', 'exploratory_family_low', 'exploratory_family_high']
                close(quantiles, [float(row[f]) for f in fields], 'pointwise and family interval endpoints')
                close(delta[:, j].mean(), float(row['mean_cost_difference']), 'mean cost contrast')
                close([float(row['draws']), float(row['family_size']), float(row['n_dates'])], [19999, 3, 61], 'bootstrap settings')
                mean_b = np.mean([float(by[b, date]['mean_cost']) for date in dates])
                mean_a = np.mean([float(by[a, date]['mean_cost']) for date in dates])
                close(1 - mean_b / mean_a, float(row['relative_cost_reduction_vs_a']), 'relative cost reduction')
                rebuilt.append(dict(model_b=b, model_a=a, block_days=block, mean_difference=float(delta[:, j].mean()),
                                    pointwise_95=[float(x) for x in quantiles[:2]], nominal_family_95=[float(x) for x in quantiles[2:]]))
    mean_costs = {m: float(np.mean([float(by[m, date]['mean_cost']) for date in dates]))
                  for m in ('LightGBM', 'Ridge', 'Seasonal', 'KMeans64')}
    for m, value in mean_costs.items():
        close(value, summary['costs'][m], 'saved model mean cost')
    component_delta = {}
    for key, coefficient in [('mean_shortage', 1.), ('mean_inventory', .05), ('order_fraction', .1)]:
        component_delta[key] = float(np.mean([coefficient * (float(by['LightGBM', d][key]) - float(by['Ridge', d][key])) for d in dates]))
    close(sum(component_delta.values()), delta[:, 0].mean(), 'aggregate cost decomposition')
    return dict(dates=61, products=256, means=mean_costs, six_intervals=rebuilt,
                relative_reduction_vs_ridge=1 - mean_costs['LightGBM'] / mean_costs['Ridge'],
                relative_reduction_vs_seasonal=1 - mean_costs['LightGBM'] / mean_costs['Seasonal'],
                lgbm_minus_ridge_cost_components=component_delta,
                status='exploratory post-hoc comparisons; three-contrast nominal adjustment is not full selection correction')


def verify_cloud():
    daily, contrasts, entity = rows('cloud_daily_models.csv'), rows('cloud_daily_contrasts.csv'), rows('cloud_entity_day_contrasts.csv')
    lookup = {(r['group'], int(r['trace_day']), r['model']): r for r in daily}
    if len(lookup) != 16:
        raise ValueError('Expected four models, two groups and two dates')
    rebuilt = []
    for record in contrasts:
        group, day, b, a = record['group'], int(record['trace_day']), record['model_b'], record['model_a']
        rb, ra = lookup[group, day, b], lookup[group, day, a]
        for field in ('entities', 'scored_bins', 'total_bins'):
            if rb[field] != ra[field]:
                raise ValueError(f'Cloud paired coverage mismatch: {field}')
        difference = float(rb['mean_cost']) - float(ra['mean_cost'])
        close(difference, float(record['mean_cost_difference']), 'cloud daily mean difference')
        values = [float(r['mean_cost_difference']) for r in entity if r['group'] == group and int(r['trace_day']) == day
                  and r['model_b'] == b and r['model_a'] == a]
        if len(values) != int(record['entities']):
            raise ValueError('Cloud entity contrast count mismatch')
        close(np.mean(values), difference, 'cloud mean of per-entity differences')
        close([np.median(values), np.quantile(values, .1), np.quantile(values, .9), np.mean(np.array(values) < 0)],
              [float(record[k]) for k in ['median_entity_difference', 'entity_q10', 'entity_q90', 'fraction_entities_lower_cost_b']],
              'cloud descriptive distribution')
        if b == 'LightGBM' and a == 'Persistence':
            rebuilt.append(dict(group=group, trace_day=day, lgbm_minus_persistence=difference))
    for r in rows('cloud_aggregate.csv'):
        close(np.mean([float(lookup[r['group'], d, r['model']]['mean_cost']) for d in (6, 7)]), float(r['mean_cost']), 'cloud two-day average')
    return dict(reconstructed_daily_contrasts=len(contrasts), headline_contrasts=rebuilt,
                status='descriptive two-day comparisons; entity quantiles are not confidence intervals')


def verify_synthetic():
    records = rows('synthetic_replay_scaling.csv')
    validation = read_json('synthetic_replay_validation.json')
    for r in records:
        times = json.loads(r['seconds_json'])
        if len(times) != 3 or int(r['workers']) != 1 or r['kind'] != 'synthetic':
            raise ValueError('Unexpected synthetic measurement design')
        median = np.median(times)
        close(median, float(r['median_wall_seconds']), 'synthetic measured median')
        close(int(r['total_events']) / median, float(r['events_per_second']), 'synthetic measured throughput')
        saved = next(s for s in validation['timing'] if s['total_events'] == int(r['total_events'])
                     and s['entities'] == int(r['entities']) and s['time_chunk_size'] == int(r['time_chunk_size']))
        close(median, saved['median_wall_seconds'], 'synthetic saved validation timing')
    cases = {(r['total_events'], r['entities']) for r in validation['checks']}
    if cases != {(n, e) for n in (10000, 100000, 1000000) for e in (1, 16)}:
        raise ValueError('Missing synthetic chunk-equivalence record')
    for r in validation['checks']:
        if not all(r[k] for k in ('exact_state_equality', 'state_preserved_across_time_chunks', 'terminal_close_only_once')):
            raise ValueError('Original synthetic validation recorded a failure')
    return dict(timing_records=len(records), original_recorded_equivalence_cases=len(cases),
                million_event_seconds=[dict(entities=int(r['entities']), chunk_size=int(r['time_chunk_size']), median_seconds=float(r['median_wall_seconds']))
                                       for r in records if int(r['total_events']) == 1000000],
                scope='Reconstructs recorded timings and checks six original equivalence records. Does not rerun or independently remeasure the replay engine.')


def main():
    count = verify_manifest()
    report = dict(status='passed', verified_at_utc=datetime.now(timezone.utc).isoformat(), numpy_version=np.__version__,
                  fingerprints_checked=count, retail=verify_retail(), cloud=verify_cloud(), synthetic=verify_synthetic())
    (ROOT / 'verification_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print('PASS: six retail intervals, full bootstrap draws, cost decomposition, 24 cloud contrasts, and 12 timing records.')
    print('Report: verification_report.json')


if __name__ == '__main__':
    main()
