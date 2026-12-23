from collections import defaultdict
from itertools import product
from statistics import mean, stdev

from .utils import save_csv

SCORES = ('spearman', 'kendall', 'p@10', 'map')


def export_winners(path, records, datasets, cases, seeds):
    grid = defaultdict(set)
    for case in cases:
        grid[case.method].add((case.t, case.psi, case.h))
    trials = defaultdict(dict)
    for record in records:
        p = record['parameters']
        key = (record['dataset'], p['method'], record['seed'])
        trials[key][p['t'], p['psi'], p['h']] = record
    coverage, winners, summaries = [], [], []
    for dataset, method in product(datasets, grid):
        selected = []
        for seed in seeds:
            candidates = {p: r for p, r in trials[dataset, method, seed].items()
                          if p in grid[method] and r['metrics']['p@10'] is not None}
            coverage.append(dict(dataset=dataset, method=method, seed=seed, completed=len(candidates),
                                 planned=len(grid[method])))
            if candidates.keys() != grid[method]:
                continue
            # Rank by P@10 first; prefer fewer rounds, then fewer centers and partitions on a tie.
            t, psi, h = max(candidates, key=lambda p: (
                round(candidates[p]['metrics']['p@10'], 12), -p[2], -p[1], -p[0]))
            record = candidates[t, psi, h]
            row = dict(dataset=dataset, method=method, seed=seed, t=t, psi=psi, h=h,
                       trial_id=record['trial_id'], **{metric: record['metrics'].get(metric) for metric in SCORES})
            selected.append(row)
            winners.append(row)
        if len(selected) == len(seeds):
            row = dict(dataset=dataset, method=method, seeds=len(seeds),
                       selection='P@10 on the same official queries as evaluation')
            for metric in SCORES:
                values = [item[metric] for item in selected if item[metric] is not None]
                row[metric + '_mean'] = mean(values) if values else None
                row[metric + '_sd'] = stdev(values) if len(values) > 1 else None
            summaries.append(row)
    save_csv(path / 'coverage.csv', coverage)
    save_csv(path / 'best-per-seed.csv', winners)
    save_csv(path / 'best-average.csv', summaries)
