"""Run retrieval with training-only Kendall selection and official test queries."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from audit_exact_ged import gelato_data, sha256 as archive_digest, summarize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import RetrievalDataset, load_dataset
from src.experiment import DETERMINISTIC, FIXED_POOLING, SEARCH_METHODS, make_cases, run_trial
from src.preprocessing import Graph, undirected_adjacency
from src.utils import ROOT, cache_key, data_digest, environment, save_csv, save_json, save_npz, source_digest

DATASET = 'ZINC-16-edge-unlabeled'
RELEASE_SHA = '938f6c2f7f1f77b23d2ad2f90f7b69f107aeaaa38ad3611466c270e7cf96dd47'


def splits_from(archive):
    if archive_digest(archive) != RELEASE_SHA:
        raise ValueError('Unexpected ZINC-16 archive SHA-256.')
    records, ged, official, edge_codes, uncertified = gelato_data(archive)
    if len(records) != 836 or edge_codes != {1} or uncertified:
        raise ValueError('Unexpected ZINC-16 release schema.')
    if not np.isfinite(ged[np.triu_indices(len(records), 1)]).all():
        raise ValueError('The official ZINC-16 GED matrix is incomplete.')
    # The only entries allowed to be absent are each graph's distance to itself.
    np.fill_diagonal(ged, 0)
    graphs = []
    for graph_id, (labels, edges) in enumerate(records):
        labels = np.asarray(labels, dtype=int)
        if not ((0 <= labels) & (labels < 16)).all():
            raise ValueError('Unknown ZINC-16 atom code.')
        adjacency = undirected_adjacency(np.asarray(edges, dtype=int).reshape(-1, 2).T, len(labels))
        graphs.append(Graph(graph_id, adjacency, np.eye(16)[labels], labels))
    sizes = np.array([graph.adjacency.shape[0] for graph in graphs])
    normalized = 2 * ged / (sizes[:, None] + sizes[None, :])
    train, test = sorted(official['train']), sorted(official['test'])
    if (len(train), len(official['val']), len(test)) != (502, 167, 167):
        raise ValueError('Unexpected official ZINC-16 split sizes.')
    if len(set(train + official['val'] + test)) != len(graphs):
        raise ValueError('The official ZINC-16 partitions must be disjoint.')
    # Official test is untouched during search. The official val partition is unused.
    fit, validation = training_partition(train)

    def split(db, queries):
        meta = dict(dataset=DATASET, database=len(db), queries=len(queries), source_sha256=RELEASE_SHA,
                    ged=summarize(ged, queries, db))
        return RetrievalDataset([graphs[i] for i in db], [graphs[i] for i in queries],
                                ged[np.ix_(queries, db)], normalized[np.ix_(queries, db)], meta,
                                ged[np.ix_(db, db)])

    return split(fit, validation), split(train, test)


def training_partition(ids):
    order = np.random.default_rng(0).permutation(ids)
    validation_count = round(0.2 * len(ids))
    return sorted(order[validation_count:].tolist()), sorted(order[:validation_count].tolist())


def legacy_splits(data_root, name):
    test = load_dataset(data_root, name)
    if not test.statistics['expected_split_match']:
        raise ValueError(f'{name}: unexpected official split sizes.')
    raw = test.database_ged
    if (not np.isfinite(raw[np.triu_indices(len(raw), 1)]).all()
            or not np.isfinite(test.ged).all()):
        raise ValueError(f'{name}: incomplete exact GED coverage.')
    fit_ids, val_ids = training_partition(range(len(test.database)))
    fit = [test.database[i] for i in fit_ids]
    val = [test.database[i] for i in val_ids]
    if name == 'LINUX':
        # Like the official split loader, fit the degree vocabulary on the database.
        degrees = np.unique(np.concatenate([g.node_labels for g in fit]))
        columns = {degree: i for i, degree in enumerate(degrees)}
        one_hot = np.eye(len(degrees) + 1)

        def encode(graph):
            indices = [columns.get(degree, len(degrees)) for degree in graph.node_labels]
            return replace(graph, features=one_hot[indices])

        fit = [encode(g) for g in fit]
        val = [encode(g) for g in val]
    sizes = np.array([len(g.features) for g in test.database])
    ged = raw[np.ix_(val_ids, fit_ids)]
    normalized = 2 * ged / (sizes[val_ids, None] + sizes[None, fit_ids])
    meta = dict(dataset=name, database=len(fit), queries=len(val), ged=summarize(raw, val_ids, fit_ids))
    return RetrievalDataset(fit, val, ged, normalized, meta, raw[np.ix_(fit_ids, fit_ids)]), test


def context_for(split, output, config, env):
    dataset = split.statistics['dataset']
    database_ids = [g.id for g in split.database]
    query_ids = [g.id for g in split.queries]
    arrays = dict(database_ids=database_ids, query_ids=query_ids, ged=split.ged,
                  normalized_ged=split.normalized_ged, database_ged=split.database_ged)
    db, queries = data_digest(split.database), data_digest(split.queries)
    tag = cache_key([db, queries, sha256(split.ged.tobytes()).hexdigest()])
    ged_file = output / 'rankings' / f'{dataset}-{tag}-ged.npz'
    if not ged_file.exists():
        save_npz(ged_file, **arrays)
    model_source = source_digest(list((ROOT / 'src' / 'methods').glob('*.py')) + [
        ROOT / 'src' / f'{name}.py' for name in ('experiment', 'aggregation', 'isolation_kernel', 'preprocessing')])
    scoring = source_digest([ROOT / 'src' / f'{name}.py' for name in ('metrics', 'retrieval')])
    return dict(ged_file=ged_file.name, environment=env, scoring=scoring,
                encoding=[dataset, db, queries, model_source, env, config['threads'],
                          config['graph2vec_dimensions'], config['graph2vec_epochs']])


def run(args):
    config = yaml.safe_load((ROOT / 'configs' / 'default.yaml').read_text(encoding='utf-8'))
    config['threads'] = args.threads
    if args.methods:
        config['methods'] = args.methods
    if args.smoke:
        config['ged_search'].update(t=[2], psi=[4], h=[1, 2])
        config.update(t=2, psi=4, h=2)
    tuned = [method for method in config['methods'] if method in SEARCH_METHODS]
    config['ged_search']['methods'] = tuned
    validation, test = (legacy_splits(args.data_root, args.dataset) if args.dataset
                        else splits_from(args.archive))
    output = args.output
    env = environment()
    contexts = [context_for(split, output, config, env) for split in (validation, test)]
    save_json(output / 'logs' / 'data.json', dict(validation=validation.statistics, test=test.statistics))
    cases = make_cases(config, 'ged-search')
    fixed = make_cases(config, 'main')
    selected, finalized, unavailable = [], [], {}

    def evaluate(case, seed, split, context):
        case = replace(case, pooling=FIXED_POOLING.get(case.method, case.pooling))
        print(f'{case.study} {case.method} seed={seed} t={case.t} psi={case.psi} h={case.h}', flush=True)
        message, path = run_trial(case, seed, split, config, output, context)
        record = json.loads(path.read_text(encoding='utf-8'))
        print(f"{message} Kendall={record['metrics']['kendall']}", flush=True)
        return record

    with threadpool_limits(limits=config['threads']):
        for case in fixed:
            if case.method == 'GCC' and not (ROOT / config['gcc_checkpoint']).is_file():
                unavailable[case.method] = 'Official GCC MoCo checkpoint unavailable.'
                continue
            if case.method == 'GRALE':
                unavailable[case.method] = 'Edge-unlabeled release has no GRALE-compatible bond labels.'
                continue
            if case.method == 'WL-Subtree':
                candidates = [replace(case, study='ged-validation', h=h) for h in config['ged_search']['h']]
            else:
                candidates = [replace(c, study='ged-validation') for c in cases if c.method == case.method]
            seeds = [0] if args.smoke or case.method in DETERMINISTIC else config['seeds']
            for seed in seeds:
                if candidates:
                    records = [evaluate(c, seed, validation, contexts[0]) for c in candidates]
                    eligible = [(r, c) for r, c in zip(records, candidates, strict=True)
                                if r['metrics']['kendall'] is not None and r['metrics']['p@10'] is not None]
                    if not eligible:
                        raise ValueError(f'{case.method} seed {seed}: no defined validation rank correlations.')
                    winner, chosen = max(eligible, key=lambda item: (
                        round(item[0]['metrics']['kendall'], 12), round(item[0]['metrics']['p@10'], 12),
                        -item[1].h, -item[1].psi, -item[1].t))
                    selected.append(dict(method=case.method, seed=seed, t=chosen.t, psi=chosen.psi, h=chosen.h,
                                         validation_trial=winner['trial_id'], kendall=winner['metrics']['kendall'],
                                         p_at_10=winner['metrics']['p@10']))
                    save_csv(output / 'tables' / 'validation-winners.csv', selected)
                    case_for_test = replace(chosen, study='main')
                else:
                    case_for_test = case
                result = evaluate(case_for_test, seed, test, contexts[1])
                seconds = sum(result[key] for key in ('fit_seconds', 'db_encoding_seconds',
                                                       'query_encoding_seconds', 'retrieval_seconds'))
                finalized.append(dict(method=case.method, seed=seed, trial_id=result['trial_id'],
                                      kendall=result['metrics']['kendall'], p_at_10=result['metrics']['p@10'],
                                      total_seconds=seconds))
                save_csv(output / 'tables' / 'test-per-seed.csv', finalized)
    rows = []
    for method in dict.fromkeys(r['method'] for r in finalized):
        records = [r for r in finalized if r['method'] == method]
        row = dict(method=method, seeds=len(records))
        for field in ('kendall', 'p_at_10', 'total_seconds'):
            values = [r[field] for r in records if r[field] is not None]
            row[field] = mean(values) if values else None
        rows.append(row)
    save_csv(output / 'tables' / 'test-average.csv', rows)
    save_json(output / 'logs' / 'status.json', dict(unavailable_methods=unavailable))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?')
    parser.add_argument('--dataset', choices=('AIDS700nef', 'LINUX'))
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if (args.archive is None) == (args.dataset is None):
        parser.error('Provide either the ZINC-16 archive or --dataset.')
    run(args)
