import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reporting import plot_sensitivity, summarize, write_reports
from src.utils import ROOT


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export CSV/LaTeX tables and PDF/PNG figures.')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    rows = summarize(args.output)
    if not rows:
        parser.exit(1, f'No completed trials under {args.output}\n')
    write_reports(args.output, rows)
    if not args.tables_only:
        plot_sensitivity(args.output, rows)
    print(f'Exported {len(rows)} configuration rows from completed trials.')
