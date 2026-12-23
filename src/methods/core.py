import numpy as np
from scipy import sparse

from ..aggregation import batch_graphs
from ..isolation_kernel import IsolationKernel
from . import GraphEmbedder


class KernelEmbedder(GraphEmbedder):
    repeated = False
    concatenate = False
    include_input_layer = False

    def __init__(self, t, psi, h, seed, kind='voronoi', pooling='mean'):
        if h < 1 or pooling not in {'mean', 'sum'}:
            raise ValueError('Expected h >= 1 and mean or sum pooling.')
        self.t, self.psi, self.h, self.seed = t, psi, h, seed
        self.kind, self.pooling = kind, pooling

    def fit(self, graphs):
        features, propagation, _, _ = batch_graphs(graphs)
        self.kernels = []
        for layer in range(self.h if self.repeated else 1):
            # The first seed is the same for all methods. Later layers use independent seeds.
            kernel = IsolationKernel(self.kind, self.t, self.psi, (self.seed + layer) % 2**32)
            self.kernels.append(kernel.fit(features))
            if self.repeated and layer < self.h - 1:
                features = propagation @ kernel.transform(features)
        return self

    def transform(self, graphs):
        features, propagation, pool, sizes = batch_graphs(graphs)
        if not self.repeated:
            features = self.kernels[0].transform(features)
        pooled = [pool @ features] if self.include_input_layer else []
        for layer in range(self.h):
            if self.repeated:
                features = self.kernels[layer].transform(features)
            features = propagation @ features
            if self.concatenate or layer == self.h - 1:
                pooled.append(pool @ features)
        vectors = sparse.hstack(pooled, format='csr').toarray()
        return vectors / sizes[:, None] if self.pooling == 'mean' else vectors

    def metadata(self):
        return {'ik': self.kind, 'partition_widths': [kernel.widths for kernel in self.kernels],
                'fitted_ik_layers': len(self.kernels)}
