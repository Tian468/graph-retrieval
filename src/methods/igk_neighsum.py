from math import comb

import numpy as np

from ..aggregation import batch_graphs
from .igin import without_self_loops
from .igk import IGK


class IGKNeighSum(IGK):
    """Concatenate center and neighbor-sum features after one initial tree IK."""

    def transform_blocks(self, graphs):
        features, adjacency, pool, sizes = batch_graphs(graphs, without_self_loops)
        features = self.kernels[0].transform(features)
        blocks = [(pool @ features).toarray()]
        for _ in range(self.h):
            features = adjacency @ features
            blocks.append((pool @ features).toarray())
        vectors = np.stack(blocks, axis=1)
        return vectors / sizes[:, None, None] if self.pooling == 'mean' else vectors

    def transform(self, graphs):
        blocks = self.transform_blocks(graphs)
        layer = [0]
        order = layer.copy()
        for _ in range(self.h):
            layer = layer + [k + 1 for k in layer]
            order.extend(layer)
        return blocks[:, order].reshape(len(graphs), -1)

    def metadata(self):
        return {**super().metadata(), 'pooling': self.pooling,
                'block_multiplicities': [comb(self.h + 1, k + 1) for k in range(self.h + 1)]}
