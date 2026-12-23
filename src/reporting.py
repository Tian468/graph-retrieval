from collections import defaultdict
import json
from statistics import mean, stdev

from .utils import atomic_write, save_csv

QUALITY = ('p@1', 'p@5', 'p@10', 'p@20', 'spearman', 'kendall', 'map')
EFFICIENCY = ('dimension', 'fit_seconds', 'db_encoding_seconds', 'query_encoding_seconds',
              'retrieval_seconds', 'avg_query_ms', 'storage_mb')
METHOD_ORDER = ('WL-Subtree', 'Graph2Vec', 'GCC', 'GRALE', 'GraphMAE', 'IGK', 'IGK-Sum', 'IGK-Voronoi',
                'IGK-NeighSum-Sum', 'IGK-NeighSum-Mean',
                'WDK', 'WDK-Concat', 'mWDK', 'mWDK-Concat', 'IGIN', 'GREED', 'WL-Mean',
                'LDP', 'GL2Vec', 'FGSD', 'NetLSD', 'FeatherGraph')


def summarize(output):
    groups = defaultdict(dict)
    for path in sorted((output / 'metrics').glob('*.json'), key=lambda path: path.stat().st_mtime_ns):
        record = json.loads(path.read_text(encoding='utf-8'))
        params = record['parameters']
        key = (record['dataset'], tuple(params.items()), record['graph2vec_dimensions'],
               record['graph2vec_epochs'], record['threads'], json.dumps(record['environment'], sort_keys=True))
        groups[key][record['seed']] = record
    rows = []
    for (dataset, params, dimensions, epochs, threads, env), trials in groups.items():
        row = {'dataset': dataset, **dict(params), 'seeds': len(trials), 'graph2vec_dimensions': dimensions,
               'graph2vec_epochs': epochs, 'threads': threads, 'environment': env,
               'ged_supervision': 'Yes' if dict(params)['method'] == 'GREED' else 'No'}
        model = next(iter(trials.values()))['model']
        row['baseline_type'] = 'topology-only' if row['method'] == 'GCC' else ''
        if 'pooling' in model:
            row['pooling'] = model['pooling']
        if row['method'] == 'WL-Subtree':
            row['pooling'] = 'subtree counts'
        for key in EFFICIENCY:
            values = [record[key] for record in trials.values()]
            row[key + '_mean'] = mean(values)
            row[key + '_sd'] = stdev(values) if len(values) > 1 else None
        metrics = dict.fromkeys([*QUALITY, *(key for record in trials.values() for key in record['metrics'])])
        for key in metrics:
            values = [record['metrics'][key] for record in trials.values() if record['metrics'].get(key) is not None]
            row[key + '_mean'] = mean(values) if values else None
            row[key + '_sd'] = stdev(values) if len(values) > 1 else None
        for key in ('database_zero_ratio', 'query_zero_ratio', 'database_duplicate_ratio', 'query_duplicate_ratio'):
            values = [record[key] for record in trials.values()]
            row[key + '_mean'] = mean(values)
            row[key + '_sd'] = stdev(values) if len(values) > 1 else None
        rows.append(row)
    return sorted(rows, key=lambda row: (row['dataset'], row['study'], METHOD_ORDER.index(row['method']),
                                        row['t'], row['psi'], row['h']))


def latex_table(path, rows, metrics, main=False):
    fields = ('method', 'ged_supervision', 'h', 't', 'psi', 'pooling', 'normalization', 'ged', 'seeds')
    headers = ('Method', 'GED supervision', '$h$', '$t$', '$\\psi$', 'Pooling', 'Norm.', 'GED', 'Runs')
    if main:
        fields = ('method', 'ged_supervision', 'seeds')
        headers = ('Method', 'GED supervision', 'Runs')
    headers = (*headers, *[m.replace('_', r'\_') for m in metrics])

    def cell(row, metric):
        average, deviation = row.get(metric + '_mean'), row.get(metric + '_sd')
        if average is None:
            return '--'
        return f'{average:.4f}' if deviation is None else f'${average:.4f} \\pm {deviation:.4f}$'

    lines = [r'\begin{tabular}{l' + 'r' * (len(headers) - 1) + '}', r'\hline',
             ' & '.join(headers) + r' \\', r'\hline']
    for row in rows:
        columns = [str(row[field]).replace('_', r'\_') for field in fields] + [cell(row, m) for m in metrics]
        lines.append(' & '.join(columns) + r' \\')
    lines.extend((r'\hline', r'\end{tabular}', ''))
    atomic_write(path, lambda stream: stream.write('\n'.join(lines)))


def write_reports(output, rows):
    save_csv(output / 'tables' / 'all-configurations.csv', rows)
    dataset_stats = [json.loads(file.read_text(encoding='utf-8'))
                     for file in sorted((output / 'logs').glob('*-data.json'))]
    save_csv(output / 'tables' / 'datasets.csv', dataset_stats)
    tables = defaultdict(list)
    table_fields = ('dataset', 'study', 'ged', 'features')
    for row in rows:
        tables[tuple(row[field] for field in table_fields)].append(row)
    for key, entries in tables.items():
        path = output / 'tables' / '-'.join(key)
        columns = EFFICIENCY + QUALITY if key[1].startswith('efficiency') else QUALITY
        if key[1] == 'main':
            fields = ('method', 'baseline_type', 'ged_supervision', 'seeds',
                      *(f'{metric}_{stat}' for metric in QUALITY for stat in ('mean', 'sd')))
            save_csv(path.with_suffix('.csv'), [{field: row[field] for field in fields} for row in entries])
            latex_table(path.with_suffix('.tex'), entries, QUALITY, main=True)
            efficiency = path.with_name(path.name + '-efficiency')
            identity_fields = ('dataset', 'method', 'ged_supervision', 'h', 't', 'psi', 'pooling',
                               'normalization', 'ged', 'seeds')
            fields = (*identity_fields, *(f'{metric}_{stat}' for metric in EFFICIENCY for stat in ('mean', 'sd')))
            save_csv(efficiency.with_suffix('.csv'), [{field: row[field] for field in fields} for row in entries])
            latex_table(efficiency.with_suffix('.tex'), entries, EFFICIENCY)
        else:
            save_csv(path.with_suffix('.csv'), entries)
            latex_table(path.with_suffix('.tex'), entries, columns)


def plot_sensitivity(output, rows):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    cases = defaultdict(list)
    for row in rows:
        if row['study'] in ('depth-original', 'depth-voronoi', 'psi', 't'):
            cases[tuple(row[key] for key in ('dataset', 'study', 'ged', 'features', 'normalization'))].append(row)
    for (dataset, study, ged, features, normalization), data in cases.items():
        parameter = 'h' if study.startswith('depth') else study
        metrics = ['p@10', 'spearman', 'encoding_seconds'] if parameter == 'h' else ['p@10']
        fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics) + 0.6, 3.45), squeeze=False,
                                 layout='constrained')
        for axis, metric in zip(axes[0], metrics, strict=True):
            for method in dict.fromkeys(row['method'] for row in data):
                points = sorted((row for row in data if row['method'] == method), key=lambda row: row[parameter])
                if metric == 'encoding_seconds':
                    values = [p['db_encoding_seconds_mean'] + p['query_encoding_seconds_mean'] for p in points]
                    errors = None
                else:
                    values = [p.get(metric + '_mean') for p in points]
                    errors = [p.get(metric + '_sd') or 0 for p in points]
                if any(v is None for v in values):
                    continue
                axis.errorbar([p[parameter] for p in points], values, yerr=errors, marker='o',
                              linewidth=1.4, capsize=2, label=method)
            axis.set_xlabel({'h': 'Aggregation rounds', 'psi': 'Centers per partition', 't': 'Partitions'}[parameter])
            axis.set_ylabel({'p@10': 'P@10', 'spearman': 'Spearman ρ', 'encoding_seconds': 'DB + query encoding (s)'}[metric])
            axis.set_xticks(sorted({row[parameter] for row in data}))
            if parameter in {'psi', 't'}:
                axis.set_xscale('log', base=2)
                axis.set_xticks(sorted({row[parameter] for row in data}), labels=sorted({row[parameter] for row in data}))
            axis.grid(alpha=0.22)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(f'{dataset} · {study} · {ged} GED')
        name = f'{dataset}-{study}-{ged}-{features}-{normalization}'
        for extension in ('pdf', 'png'):
            fig.savefig(figures / f'{name}.{extension}', dpi=300)
        plt.close(fig)
