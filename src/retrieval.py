import numpy as np
from scipy.spatial.distance import cdist


def normalize_l2(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)


def retrieve(database, queries, database_ids, valid, copies=None):
    if copies is None:
        distances = cdist(queries, database, metric='euclidean')
    else:
        # Each block is present this many times in the full concatenated vector.
        distances = np.zeros(valid.shape, dtype=float)
        for k, count in enumerate(copies):
            distances += count * cdist(queries[:, k], database[:, k], metric='sqeuclidean')
        np.sqrt(distances, out=distances)
    columns = np.argsort(database_ids, kind='stable')
    sortable = np.where(valid, distances, np.inf)
    order = columns[np.argsort(sortable[:, columns], axis=1, kind='stable')]
    valid_order = np.take_along_axis(valid, order, axis=1)
    ranking_ids = np.where(valid_order, np.asarray(database_ids)[order], -1)
    return distances, order, ranking_ids
