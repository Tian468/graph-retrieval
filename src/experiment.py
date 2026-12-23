from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from itertools import product
from time import perf_counter
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

from .datasets import load_dataset
from .metrics import score_all
from .methods.igin import IGIN
from .methods.igk import IGK
from .methods.igk_neighsum import IGKNeighSum
from .methods.mwdk import MWDK
from .methods.wdk import WDK, WDKConcat
from .methods.wl import WLMean, WLSubtree
from .retrieval import normalize_l2, retrieve
from .utils import ROOT, cache_key, data_digest, environment, save_csv, save_json, save_npz, source_digest

CORE = ('IGK', 'WDK', 'mWDK')
NEIGHBOR_SUM_METHODS = ('IGK-NeighSum-Sum', 'IGK-NeighSum-Mean')
FIXED_POOLING = {'IGK-Sum': 'sum', 'IGK-NeighSum-Sum': 'sum', 'IGK-NeighSum-Mean': 'mean',
                 'WDK-Concat': 'mean', 'mWDK-Concat': 'mean', 'IGIN': 'sum'}
SEARCH_METHODS = (*CORE, *FIXED_POOLING)
DETERMINISTIC = {'LDP', 'WL-Subtree', 'FGSD', 'NetLSD', 'WL-Mean', 'GRALE'}


@dataclass(frozen=True)
class Case:
    study: str
    method: str
    t: int
    psi: int
    h: int
    pooling: str
    normalization: str
    ged: str
    features: str


def build_model(case, seed, config, dataset=None):
    args = (case.t, case.psi, case.h, seed)
    pooling = FIXED_POOLING.get(case.method, case.pooling)
    if case.method in NEIGHBOR_SUM_METHODS:
        return IGKNeighSum(*args, pooling=pooling)
    if case.method in ('IGK', 'IGK-Sum', 'IGK-Voronoi'):
        return IGK(*args, kind='voronoi' if case.method == 'IGK-Voronoi' else 'forest', pooling=pooling)
    if case.method == 'WDK':
        return WDK(*args, pooling=pooling)
    if case.method == 'WDK-Concat':
        return WDKConcat(*args, pooling=pooling)
    if case.method in ('mWDK', 'mWDK-Concat'):
        return MWDK(*args, pooling=pooling, concatenate=case.method == 'mWDK-Concat')
    if case.method == 'IGIN':
        return IGIN(*args)
    if case.method == 'WL-Mean':
        return WLMean(case.h, case.pooling)
    if case.method == 'WL-Subtree':
        return WLSubtree(case.h)
    if case.method == 'GraphMAE':
        from .methods.graphmae import GraphMAE
        return GraphMAE(seed, config['graphmae'], config['threads'])
    if case.method == 'GREED':
        from .methods.greed import GREED
        return GREED(seed, config['greed'], config['threads'])
    if case.method == 'GCC':
        from .methods.gcc import GCC
        return GCC(ROOT / config['gcc_checkpoint'], seed, config['threads'])
    if case.method == 'GRALE':
        from .methods.grale import GRALE
        return GRALE(ROOT / config['grale_checkpoint'], ROOT / config['grale_upstream'],
                     ROOT / config['grale_inputs'], dataset, config['threads'])
    from .methods.baselines import KarateClub
    return KarateClub(case.method, seed, config)


def make_cases(config, study):
    base = Case(study, '', **{key: config[key] for key in (
        't', 'psi', 'h', 'pooling', 'normalization', 'ged', 'features')})
    if study == 'main':
        return [replace(base, method=method) for method in config['methods']]
    if study == 'ged-search':
        grid = config['ged_search']
        return [replace(base, method=method, t=t, psi=psi, h=h)
                for method, t, psi, h in product(grid.get('methods', CORE), grid['t'], grid['psi'], grid['h'])]
    if study == 'sensitivity':
        sweeps = config['sweeps']
        cases = []
        for label, methods in [('depth-original', CORE), ('depth-voronoi', ('IGK-Voronoi', 'WDK', 'mWDK'))]:
            cases.extend(replace(base, study=label, method=method, t=100, psi=64, h=h)
                         for method in methods for h in sweeps['h'])
        for parameter in ('psi', 't'):
            fixed = replace(base, t=100, psi=64, h=3)
            cases.extend(replace(fixed, study=parameter, method=method, **{parameter: value})
                         for method in CORE for value in sweeps[parameter])
        return cases
    if study == 'ablation':
        cases = [replace(base, study='ablation-native', method=m, t=100, psi=64, h=3)
                 for m in ('WL-Mean', 'IGK', 'IGK-Sum', 'IGK-Voronoi', 'WDK', 'WDK-Concat',
                           'mWDK', 'mWDK-Concat', 'IGIN')]
        cases.extend(replace(base, study='ablation-equal-budget', method=m, t=t, psi=64, h=3)
                     for m, t in [('IGK-Voronoi', 25), ('WDK', 100), ('mWDK', 100)])
        return cases
    if study == 'efficiency':
        cases = [replace(base, study='efficiency-vectors', method=method, normalization=norm)
                 for method in config['methods'] for norm in ('none', 'l2')]
        cases.extend(replace(base, study='efficiency-pooling', method=method, pooling=pool, normalization=norm)
                     for method in CORE for pool in ('mean', 'sum') for norm in ('none', 'l2'))
        return cases
    raise ValueError(study)


def vectors_for(model_case, seed, split, config, output, embedding_id):
    vector_path = output / 'embeddings' / f'{embedding_id}.npz'
    metadata_path = vector_path.with_suffix('.json')
    if metadata_path.exists() and vector_path.exists():
        with np.load(vector_path, allow_pickle=False) as data:
            return data['database'], data['queries'], json.loads(metadata_path.read_text(encoding='utf-8'))

    start = perf_counter()
    model = build_model(model_case, seed, config, split.statistics['dataset'])
    if model_case.method == 'GREED':
        model.fit(split.database, split.database_ged)
    else:
        model.fit(split.database)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    encode = model.transform_blocks if isinstance(model, IGKNeighSum) else model.transform
    database = np.asarray(encode(split.database))
    db_seconds = perf_counter() - start
    start = perf_counter()
    queries = np.asarray(encode(split.queries))
    query_seconds = perf_counter() - start
    if (database.ndim != (3 if isinstance(model, IGKNeighSum) else 2)
            or queries.shape != (len(split.queries), *database.shape[1:]) or database.shape[0] != len(split.database)):
        raise ValueError('Invalid graph embedding shape.')
    if not database.shape[1] or not np.isfinite(database).all() or not np.isfinite(queries).all():
        raise ValueError('Graph embeddings are empty or contain nonfinite values.')
    metadata = model.metadata()
    copies = metadata.get('block_multiplicities')
    dimension = database.shape[-1] * sum(copies) if copies else database.shape[1]
    details = dict(fit_seconds=fit_seconds, db_encoding_seconds=db_seconds,
                   query_encoding_seconds=query_seconds, dimension=dimension,
                   storage_mb=database.nbytes / 1e6, model=metadata)
    save_npz(vector_path, database=database, queries=queries,
             database_ids=[g.id for g in split.database], query_ids=[g.id for g in split.queries])
    save_json(metadata_path, details)
    return database, queries, details


def vector_diagnostics(vectors, copies=None):
    counts = Counter(sha256(row.tobytes()).digest() for row in vectors)
    squared = (np.einsum('ikj,ikj,k->i', vectors, vectors, copies) if copies
               else np.einsum('ij,ij->i', vectors, vectors))
    norms = np.sqrt(squared)
    duplicate = sum(count for count in counts.values() if count > 1)
    return norms, float(np.mean(norms == 0)), duplicate / len(vectors)


def run_trial(case, seed, split, config, output, context):
    if case.method in NEIGHBOR_SUM_METHODS and case.normalization != 'none':
        raise ValueError('IGK-NeighSum experiments use unnormalized embeddings.')
    settings = asdict(case)
    embedding_settings = {k: v for k, v in settings.items() if k not in ('study', 'normalization', 'ged')}
    if case.method == 'GraphMAE':
        embedding_settings['network'] = config['graphmae']
    if case.method == 'GREED':
        embedding_settings['network'] = config['greed']
        embedding_settings['training_ged'] = sha256(split.database_ged.tobytes()).hexdigest()
    if case.method == 'GCC':
        from .utils import file_digest
        checkpoint = ROOT / config['gcc_checkpoint']
        with checkpoint.open('rb') as stream:
            embedding_settings['checkpoint_sha256'] = file_digest(stream, 'sha256').hexdigest()
    if case.method == 'GRALE':
        grale = build_model(case, seed, config, split.statistics['dataset'])
        embedding_settings['grale_input_and_checkpoint'] = grale.fingerprint(split.database + split.queries)
    embedding_id = cache_key([embedding_settings, seed, context['encoding']])
    ged = split.ged if case.ged == 'raw' else split.normalized_ged
    ged_digest = sha256(np.ascontiguousarray(ged).tobytes()).hexdigest()
    trial_id = cache_key([embedding_id, settings, context['scoring'], ged_digest, config['top_k']])
    record_path = output / 'metrics' / f'{trial_id}.json'
    if record_path.exists():
        return 'cached', record_path
    database, queries, details = vectors_for(case, seed, split, config, output, embedding_id)
    db_ids = np.array([graph.id for graph in split.database])
    query_ids = np.array([graph.id for graph in split.queries])
    if case.normalization == 'l2':
        database, queries = normalize_l2(database), normalize_l2(queries)
    valid = np.isfinite(ged)
    start = perf_counter()
    copies = details['model'].get('block_multiplicities')
    distances, order, ranking = retrieve(database, queries, db_ids, valid, copies)
    retrieval_seconds = perf_counter() - start
    per_query, aggregate = score_all(ged, distances, order, db_ids, query_ids, config['top_k'])
    db_norms, db_zero, db_duplicate = vector_diagnostics(database, copies)
    query_norms, query_zero, query_duplicate = vector_diagnostics(queries, copies)
    save_npz(output / 'rankings' / f'{trial_id}.npz', distances=distances, ranking_ids=ranking,
             top_k_ids=ranking[:, :max(config['top_k'])], database_ids=db_ids, query_ids=query_ids,
             database_norms=db_norms, query_norms=query_norms)
    save_csv(output / 'metrics' / f'{trial_id}-queries.csv', per_query)
    save_json(record_path, dict(dataset=split.statistics['dataset'], seed=seed, trial_id=trial_id,
              embedding_id=embedding_id, ged_file=context['ged_file'], parameters=settings,
              ged_supervision=case.method == 'GREED',
              graph2vec_dimensions=config['graph2vec_dimensions'], graph2vec_epochs=config['graph2vec_epochs'],
              top_k=config['top_k'], threads=config['threads'], environment=context['environment'],
              metrics=aggregate, **details, retrieval_seconds=retrieval_seconds,
              avg_query_ms=1000 * retrieval_seconds / len(query_ids), database_zero_ratio=db_zero,
              query_zero_ratio=query_zero, database_duplicate_ratio=db_duplicate,
              query_duplicate_ratio=query_duplicate))
    return f"P@10={aggregate.get('p@10')}", record_path


def run_suite(config, study, data_root, output, case_filter=None):
    cases = make_cases(config, study)
    if case_filter:
        cases = [case for case in cases if case.method in case_filter]
    cases = [replace(case, pooling=FIXED_POOLING.get(case.method, case.pooling)) for case in cases]
    if not cases:
        raise ValueError('No cases match the selection.')
    env = environment()
    model_paths = list((ROOT / 'src' / 'methods').glob('*.py')) + [ROOT / 'src' / path for path in (
        'aggregation.py', 'preprocessing.py', 'datasets.py', 'isolation_kernel.py')]
    model_source = source_digest(model_paths)
    scoring_source = source_digest([ROOT / 'src' / f'{name}.py' for name in ('retrieval', 'metrics', 'experiment')])
    failures = []
    search_records = []
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=config['threads']):
        for name in config['datasets']:
            splits = {}
            for feature_mode in sorted({case.features for case in cases}):
                try:
                    split = load_dataset(data_root, name, feature_mode)
                except Exception:
                    failures.append({'dataset': name, 'features': feature_mode, 'trace': traceback.format_exc()})
                    print(f'{name} data failure\n{failures[-1]["trace"]}', flush=True)
                    continue
                db = data_digest(split.database)
                query = data_digest(split.queries)
                ged_arrays = (split.ged, split.normalized_ged, split.database_ged)
                ged_hash = sha256(b''.join(matrix.tobytes() for matrix in ged_arrays)).hexdigest()
                ged_id = cache_key([db, query, ged_hash])
                ged_file = output / 'rankings' / f'{name}-{ged_id}-ged.npz'
                if not ged_file.exists():
                    save_npz(ged_file, ged=split.ged, normalized_ged=split.normalized_ged,
                             database_ged=split.database_ged,
                             database_ids=[g.id for g in split.database], query_ids=[g.id for g in split.queries])
                context = dict(ged_file=ged_file.name, environment=env, scoring=scoring_source,
                               encoding=[name, db, query, model_source, env, config['threads'],
                                         config['graph2vec_dimensions'], config['graph2vec_epochs']])
                save_json(output / 'logs' / f'{name}-{feature_mode}-data.json', split.statistics)
                splits[feature_mode] = split, context
            for case in cases:
                if case.features not in splits:
                    continue
                split, context = splits[case.features]
                seeds = [0] if case.method in DETERMINISTIC else config['seeds']
                for seed in seeds:
                    print(f'{name} {case.study} {case.method} t={case.t} psi={case.psi} h={case.h} seed={seed}', flush=True)
                    try:
                        message, record_path = run_trial(case, seed, split, config, output, context)
                        print(message, flush=True)
                        if study == 'ged-search':
                            search_records.append(json.loads(record_path.read_text(encoding='utf-8')))
                    except Exception:
                        failures.append({'dataset': name, 'seed': seed, 'case': asdict(case),
                                         'trace': traceback.format_exc()})
                        print(failures[-1]['trace'], flush=True)
    save_json(output / 'logs' / f'{study}-{cache_key([config, case_filter])}-status.json',
              {'config': config, 'failures': failures, 'environment': env})
    if study == 'ged-search':
        from .search import export_winners
        report = output / 'tables' / f'ged-search-{cache_key([config, case_filter, env])}'
        export_winners(report, search_records, config['datasets'], cases, config['seeds'])
        print(f'GED search coverage and results: {report}', flush=True)
    return failures
