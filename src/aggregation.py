import numpy as np
from scipy import sparse


def propagation_matrix(adjacency):
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.divide(0.5, degree, out=np.zeros_like(degree), where=degree > 0)
    self_weight = np.where(degree > 0, 0.5, 1.0)
    return (sparse.diags(self_weight) + sparse.diags(inverse) @ adjacency).tocsr()


def batch_graphs(graphs, graph_operator=propagation_matrix):
    sizes = np.array([len(graph.features) for graph in graphs])
    membership = np.repeat(np.arange(len(graphs)), sizes)
    pool = sparse.csr_matrix((np.ones(len(membership)), (membership, np.arange(len(membership)))),
                             shape=(len(graphs), len(membership)))
    propagation = sparse.block_diag([graph_operator(g.adjacency) for g in graphs], format='csr')
    features = np.vstack([g.features for g in graphs])
    return features, propagation, pool, sizes
