import argparse
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.datasets import EXPECTED_SPLITS
from src.experiment import SEARCH_METHODS, run_suite
from src.utils import ROOT

METHODS = ('LDP', 'WL-Subtree', 'Graph2Vec', 'GL2Vec', 'FGSD', 'NetLSD', 'FeatherGraph',
           'IGK', 'IGK-Sum', 'IGK-NeighSum-Sum', 'IGK-NeighSum-Mean', 'WDK', 'WDK-Concat', 'mWDK', 'mWDK-Concat', 'IGIN',
           'WL-Mean', 'IGK-Voronoi', 'GraphMAE', 'GREED', 'GCC', 'GRALE')


def main(study):
    parser = argparse.ArgumentParser(description=f'Run the {study} whole-graph GED experiments.')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'default.yaml')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--datasets', nargs='+', choices=EXPECTED_SPLITS)
    parser.add_argument('--methods', nargs='+', choices=SEARCH_METHODS if study == 'ged-search' else METHODS)
    parser.add_argument('--seeds', nargs='+', type=int)
    for parameter in ('t', 'psi', 'h', 'threads'):
        parser.add_argument(f'--{parameter}', type=int)
    parser.add_argument('--ged', choices=('raw', 'normalized'))
    parser.add_argument('--features', choices=('default', 'degree', 'ldp'))
    parser.add_argument('--pooling', choices=('mean', 'sum'))
    parser.add_argument('--normalization', choices=('none', 'l2'))
    parser.add_argument('--gcc-checkpoint', help='Official GCC MoCo GIN checkpoint file')
    parser.add_argument('--grale-checkpoint', help='Official GRALE last.ckpt file')
    parser.add_argument('--grale-upstream', help='Root of the official GRALE checkout')
    parser.add_argument('--grale-inputs', help='Directory containing real GRALE-compatible label tensors')
    if study in ('sensitivity', 'ged-search'):
        for parameter in ('h', 'psi', 't'):
            parser.add_argument(f'--sweep-{parameter}', nargs='*', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    for key in list(config):
        value = getattr(args, key, None)
        if value is not None and (key != 'methods' or study in {'main', 'efficiency'}):
            config[key] = value
    if study == 'sensitivity':
        for parameter in ('h', 'psi', 't'):
            values = getattr(args, f'sweep_{parameter}')
            if values is not None:
                config['sweeps'][parameter] = values
    if study == 'ged-search':
        if args.methods:
            config['ged_search']['methods'] = list(dict.fromkeys(args.methods))
        for parameter in ('h', 'psi', 't'):
            values = getattr(args, f'sweep_{parameter}')
            fixed = getattr(args, parameter)
            if values is not None and fixed is not None:
                parser.error(f'Use either --{parameter} or --sweep-{parameter}.')
            if values is None:
                values = [fixed] if fixed is not None else config['ged_search'][parameter]
            if not values or min(values) < 1:
                parser.error(f'The {parameter} search grid must contain positive values.')
            config['ged_search'][parameter] = list(dict.fromkeys(values))
        if 10 not in config['top_k']:
            parser.error('The GED search requires P@10.')
        config['seeds'] = list(dict.fromkeys(config['seeds']))
    if any(config[field] < 1 for field in ('t', 'psi', 'h', 'threads')) or any(k <= 0 for k in config['top_k']):
        parser.error('t, psi, h, threads, and top_k must be positive.')
    if not config['seeds'] or any(not 0 <= seed < 2**32 for seed in config['seeds']):
        parser.error('Specify at least one seed in the unsigned 32-bit range.')
    # IGK labels every sampled row with its position, as the upstream tree code does.
    warnings.filterwarnings('ignore', message='The number of unique classes is greater than 50%',
                            category=UserWarning, module=r'sklearn\.tree\._classes')
    failures = run_suite(config, study, args.data_root, args.output, None if study == 'ged-search' else args.methods)
    if failures:
        print(f'{len(failures)} failure(s); see {args.output / "logs"}', flush=True)
        return 1
    return 0
