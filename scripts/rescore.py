"""Recompute scores from saved retrieval rankings without running the models."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import make_cases
from src.metrics import score_all
from src.reporting import summarize, write_reports
from src.search import export_winners
from src.utils import cache_key, save_csv, save_json


def rescore(output):
    ged_cache = {}
    search_records = []
    count = 0
    for path in sorted((output / 'metrics').glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        parameters = record['parameters']
        if 'map' not in record['metrics']:
            ged_file = record['ged_file']
            if ged_file not in ged_cache:
                with np.load(output / 'rankings' / ged_file, allow_pickle=False) as data:
                    ged_cache[ged_file] = {
                        key: data[key] for key in ('ged', 'normalized_ged', 'database_ids', 'query_ids')}
            truth = ged_cache[ged_file]
            ged = truth['ged' if parameters['ged'] == 'raw' else 'normalized_ged']
            with np.load(output / 'rankings' / path.with_suffix('.npz').name, allow_pickle=False) as data:
                database_ids, query_ids = data['database_ids'], data['query_ids']
                if (not np.array_equal(database_ids, truth['database_ids'])
                        or not np.array_equal(query_ids, truth['query_ids'])):
                    raise ValueError(f'GED and ranking graph IDs differ for {path.name}')
                # Saved rankings contain global IDs and use -1 for excluded candidates.
                columns = {int(graph_id): col for col, graph_id in enumerate(database_ids)}
                columns[-1] = -1
                order = np.vectorize(columns.__getitem__, otypes=[np.intp])(data['ranking_ids'])
                rows, scores = score_all(ged, data['distances'], order, database_ids, query_ids, record['top_k'])
            record['metrics'] = scores
            save_csv(path.with_name(path.stem + '-queries.csv'), rows)
            save_json(path, record)
            count += 1
        if parameters['study'] == 'ged-search':
            search_records.append(record)
    write_reports(output, summarize(output))
    for path in (output / 'logs').glob('ged-search-*-status.json'):
        status = json.loads(path.read_text(encoding='utf-8'))
        config, environment = status['config'], status['environment']
        report = output / 'tables' / f'ged-search-{cache_key([config, None, environment])}'
        if not report.is_dir():
            continue
        failed_datasets = {failure['dataset'] for failure in status['failures'] if 'case' not in failure}
        records = [r for r in search_records
                   if r['environment'] == environment and r['dataset'] not in failed_datasets]
        export_winners(report, records,
                       config['datasets'], make_cases(config, 'ged-search'), config['seeds'])
    print(f'{output}: rescored {count} saved trials', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outputs', type=Path, nargs='+')
    for directory in parser.parse_args().outputs:
        rescore(directory)
