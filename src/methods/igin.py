from scipy import sparse

from ..aggregation import batch_graphs
from ..isolation_kernel import IsolationKernel
from . import GraphEmbedder


def without_self_loops(adjacency):
    adjacency = adjacency.copy()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency


def neighborhood_input(features, adjacency):
    return sparse.hstack((features, adjacency @ features), format='csr')


class IGIN(GraphEmbedder):
    """Fit a Voronoi IK on each layer's center and neighbor-sum features."""

    def __init__(self, t, psi, h, seed):
        if h < 1:
            raise ValueError('Expected h >= 1.')
        self.t, self.psi, self.h, self.seed = t, psi, h, seed

    def fit(self, graphs):
        features, adjacency, _, _ = batch_graphs(graphs, without_self_loops)
        self.kernels = []
        for layer in range(self.h + 1):
            kernel = IsolationKernel('voronoi', self.t, self.psi, (self.seed + layer) % 2**32)
            self.kernels.append(kernel.fit(features))
            if layer < self.h:
                features = neighborhood_input(kernel.transform(features), adjacency)
        return self

    def transform(self, graphs):
        features, adjacency, pool, _ = batch_graphs(graphs, without_self_loops)
        features = self.kernels[0].transform(features)
        layers = [pool @ features]
        for kernel in self.kernels[1:]:
            features = kernel.transform(neighborhood_input(features, adjacency))
            layers.append(pool @ features)
        return sparse.hstack(layers, format='csr').toarray()

    def metadata(self):
        return {'ik': 'voronoi', 'pooling': 'sum', 'neighbor_aggregation': 'sum',
                'partition_widths': [kernel.widths for kernel in self.kernels],
                'fitted_ik_layers': len(self.kernels)}
