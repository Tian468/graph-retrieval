from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Graph:
    id: int
    adjacency: sparse.csr_matrix
    features: np.ndarray
    node_labels: np.ndarray


def undirected_adjacency(edge_index, n):
    row, col = np.asarray(edge_index, dtype=np.int64)
    adjacency = sparse.csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency.data.fill(1.0)
    adjacency.sort_indices()
    return adjacency


def node_degrees(adjacency):
    return np.diff(adjacency.indptr)


def local_degree_profile(adjacency):
    degrees = node_degrees(adjacency)
    profile = np.zeros((len(degrees), 5), dtype=float)
    profile[:, 0] = degrees
    for node, (lo, hi) in enumerate(zip(adjacency.indptr[:-1], adjacency.indptr[1:])):
        neighbors = degrees[adjacency.indices[lo:hi]]
        if len(neighbors):
            profile[node, 1:] = neighbors.min(), neighbors.max(), neighbors.mean(), neighbors.std()
    return profile


def prepare_graphs(name, database, queries, feature_mode='default'):
    def convert(items):
        return [(int(g.i), undirected_adjacency(g.edge_index, int(g.num_nodes)), g.x) for g in items]

    raw_database, raw_queries = convert(database), convert(queries)
    degree_vocabulary = {}
    if name in {'LINUX', 'IMDBMulti'} and feature_mode == 'default':
        values = np.unique(np.concatenate([node_degrees(adj) for _, adj, _ in raw_database]))
        degree_vocabulary = {int(value): idx for idx, value in enumerate(values)}

    def encode(items):
        graphs = []
        for identifier, adjacency, attributes in items:
            degrees = node_degrees(adjacency)
            if name == 'AIDS700nef':
                atoms = np.asarray(attributes, dtype=float)
                if atoms.ndim != 2 or len(atoms) != len(degrees) or not np.all(
                    ((atoms == 0) | (atoms == 1)).all(axis=1) & (atoms.sum(axis=1) == 1)
                ):
                    raise ValueError(f'Invalid atomic one-hot inputs for AIDS graph {identifier}.')
                node_labels = atoms.argmax(axis=1)
            else:
                node_labels = degrees
            if feature_mode == 'degree':
                features = degrees.astype(float)[:, None]
            elif feature_mode == 'ldp':
                features = local_degree_profile(adjacency)
            elif name == 'AIDS700nef':
                features = atoms
            else:
                oov = len(degree_vocabulary)
                columns = [degree_vocabulary.get(int(value), oov) for value in degrees]
                features = np.eye(oov + 1)[columns]
            graphs.append(Graph(identifier, adjacency, features, node_labels))
        return graphs

    return encode(raw_database), encode(raw_queries), degree_vocabulary
