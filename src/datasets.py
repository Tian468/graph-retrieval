from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .preprocessing import Graph, prepare_graphs

EXPECTED_SPLITS = {'AIDS700nef': (560, 140), 'LINUX': (800, 200), 'IMDBMulti': (1200, 300)}


@dataclass(frozen=True)
class RetrievalDataset:
    database: list[Graph]
    queries: list[Graph]
    ged: np.ndarray
    normalized_ged: np.ndarray
    statistics: dict
    database_ged: np.ndarray | None = None


def select_ged(raw_ged, normalized_ged, db_ids, query_ids):
    ids = np.concatenate((db_ids, query_ids))
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Duplicate graph IDs or database/query overlap.')
    matrices = []
    for source in (raw_ged, normalized_ged):
        matrix = np.asarray(source)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or ids.min() < 0 or ids.max() >= len(matrix):
            raise ValueError('Invalid global GED matrix or graph IDs.')
        selected = np.asarray(matrix[np.ix_(query_ids, db_ids)], dtype=np.float64)
        if np.isnan(selected).any() or np.any(selected < 0):
            raise ValueError('GED must contain nonnegative values and no NaN.')
        matrices.append(selected)
    # Keep a common candidate set for both GED modes.
    available = np.isfinite(matrices[0]) & np.isfinite(matrices[1])
    for matrix in matrices:
        matrix[~available] = np.inf
    return tuple(matrices)


def load_dataset(root, name, feature_mode='default'):
    from torch_geometric.data import download_google_url
    from torch_geometric.datasets import GEDDataset

    class CompleteGEDDataset(GEDDataset):
        @property
        def raw_file_names(self):
            return [*super().raw_file_names, str(Path(self.name) / 'ged.pickle')]

        def download(self):
            # The processed release is sufficient for retrieval. This also supports
            # migrating a complete cache to a server without the original archive.
            if not self.force_reload and all(
                (Path(self.processed_dir) / f'{self.name}_{part}.pt').is_file()
                for part in ('training', 'test', 'ged', 'norm_ged')
            ):
                return
            # PyG 2.7 downloads the pickle to raw/, but its processor expects raw/<name>/.
            spec = self.datasets[self.name]
            raw = Path(self.raw_dir)
            if not all(path.is_dir() for path in (raw / self.name / 'train', raw / self.name / 'test')):
                with TemporaryDirectory(dir=raw) as temp:
                    archive = download_google_url(spec['id'], temp, 'data')
                    spec['extract'](archive, str(raw))
            destination = raw / self.name / 'ged.pickle'
            if not destination.exists():
                with TemporaryDirectory(dir=raw) as temp:
                    original = download_google_url(spec['pickle'], temp, 'ged.pickle')
                    Path(original).replace(destination)

    processed = Path(root) / 'processed'
    force = (processed / f'{name}_training.pt').exists() and any(not (processed / f'{name}_{item}.pt').exists()
                                                                for item in ('ged', 'norm_ged'))
    train = CompleteGEDDataset(root=str(root), name=name, train=True, force_reload=force)
    test = CompleteGEDDataset(root=str(root), name=name, train=False)
    db_items = sorted(train, key=lambda graph: int(graph.i))
    query_items = sorted(test, key=lambda graph: int(graph.i))
    db_ids = np.array([int(graph.i) for graph in db_items])
    query_ids = np.array([int(graph.i) for graph in query_items])
    ged, normalized = select_ged(train.ged, train.norm_ged, db_ids, query_ids)
    database_ged = np.asarray(train.ged)[np.ix_(db_ids, db_ids)].astype(np.float64)
    if np.isnan(database_ged).any() or np.any(database_ged < 0) or not np.array_equal(database_ged, database_ged.T):
        raise ValueError('Invalid train-to-train GED matrix.')
    db, queries, vocabulary = prepare_graphs(name, db_items, query_items, feature_mode)
    graphs = db + queries
    if any(len(graph.features) == 0 for graph in graphs):
        raise ValueError('A loaded graph has no nodes.')
    expected_db, expected_query = EXPECTED_SPLITS[name]
    source = Path(root) / f'{name}-source.json'
    provenance = json.loads(source.read_text(encoding='utf-8')) if source.exists() else {'source': 'PyG GEDDataset'}
    stats = dict(dataset=name, graphs=len(graphs), database=len(db), queries=len(queries),
                 expected_database=expected_db, expected_queries=expected_query,
                 expected_pairs=expected_db * expected_query, actual_pairs=int(ged.size),
                 expected_split_match=(len(db), len(queries)) == (expected_db, expected_query),
                 missing_pairs=int(np.isinf(ged).sum()),
                 missing_database_pairs=int(np.isinf(database_ged).sum()), feature_mode=feature_mode,
                 ged_reference='precomputed approximate GED' if name == 'IMDBMulti' else 'precomputed GED',
                 feature_dimension=db[0].features.shape[1], degree_vocabulary=vocabulary,
                 average_nodes=float(np.mean([len(g.features) for g in graphs])),
                 average_undirected_edges=float(np.mean([
                     (g.adjacency.nnz + g.adjacency.diagonal().sum()) / 2 for g in graphs
                 ])), provenance=provenance)
    return RetrievalDataset(db, queries, ged, normalized, stats, database_ged)
