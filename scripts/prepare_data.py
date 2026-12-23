import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import EXPECTED_SPLITS, load_dataset
from src.utils import ROOT, save_json


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Load and validate the official PyG GED datasets.')
    parser.add_argument('--datasets', nargs='+', choices=EXPECTED_SPLITS, default=list(EXPECTED_SPLITS))
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    for name in args.datasets:
        dataset = load_dataset(args.data_root, name)
        path = args.output / 'logs' / f'{name}-default-data.json'
        save_json(path, dataset.statistics)
        print(dataset.statistics)
