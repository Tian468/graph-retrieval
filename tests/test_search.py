import csv

import pytest

from src.experiment import Case
from src.search import export_winners


def test_winners_share_a_single_configuration_for_all_metrics(tmp_path):
    cases = [Case('ged-search', 'IGK', 100, 64, h, 'mean', 'none', 'raw', 'default') for h in (1, 3)]
    records = []
    for seed, h, precision, rank in ((0, 1, .25, .9), (0, 3, .5, .3), (1, 1, .25, .5),
                                     (1, 3, .25, .7), (2, 1, .75, .1), (2, 3, .5, .9)):
        records.append(dict(dataset='AIDS700nef', seed=seed, trial_id=f'{seed}-{h}',
                            parameters=dict(method='IGK', t=100, psi=64, h=h),
                            metrics={'p@10': precision, 'spearman': rank, 'kendall': .2}))
    export_winners(tmp_path, records, ['AIDS700nef', 'LINUX'], cases, [0, 1, 2])
    with (tmp_path / 'best-per-seed.csv').open(newline='') as stream:
        assert [r['h'] for r in csv.DictReader(stream)] == ['3', '1', '1']
    with (tmp_path / 'best-average.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]['dataset'] == 'AIDS700nef'
    assert float(rows[0]['p@10_mean']) == .5
    assert float(rows[0]['spearman_mean']) == pytest.approx(.3)
