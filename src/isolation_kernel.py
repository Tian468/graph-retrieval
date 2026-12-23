import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.tree import DecisionTreeClassifier


class IsolationKernel:
    """Random isolation trees as in the IGK implementation, or nearest-center partitions."""

    def __init__(self, kind='voronoi', t=100, psi=64, seed=0):
        if kind not in {'forest', 'voronoi'} or t < 1 or psi < 1:
            raise ValueError('Invalid isolation kernel configuration.')
        self.kind, self.t, self.psi, self.seed = kind, t, psi, seed

    def fit(self, X):
        if X.shape[0] < self.psi:
            raise ValueError(f'psi={self.psi} exceeds the number of database nodes.')
        rng = np.random.RandomState(self.seed)
        self.partitions = []
        self.widths = []
        self.sample_indices = []
        self.input_width = X.shape[1]
        if self.kind == 'forest':
            # Same random tree construction and RNG stream as IGK_kernel_S.generate_partitions.
            for _ in range(self.t):
                indices = rng.permutation(X.shape[0])[:self.psi]
                tree = DecisionTreeClassifier(splitter='random', random_state=rng)
                tree.fit(X[indices], np.arange(self.psi))
                leaves = np.flatnonzero(tree.tree_.children_left < 0)
                self.partitions.append((tree, leaves))
                self.widths.append(len(leaves))
                self.sample_indices.append(indices)
        else:
            for _ in range(self.t):
                indices = rng.choice(X.shape[0], self.psi, replace=False)
                centers = X[indices].copy()
                if sparse.issparse(centers):
                    centers = centers.tocsr()
                    centers.sort_indices()
                    norms = np.asarray(centers.multiply(centers).sum(axis=1)).ravel()
                    self.partitions.append((centers, norms))
                else:
                    self.partitions.append((centers, None))
                self.widths.append(self.psi)
                self.sample_indices.append(indices)
        self.dimension = sum(self.widths)
        return self

    def transform(self, X):
        if not hasattr(self, 'partitions') or X.shape[1] != self.input_width:
            raise ValueError('Fit the mapping first and pass inputs with the fitted feature width.')
        assignments = np.empty((X.shape[0], self.t), dtype=np.int32)
        offset = 0
        for column, ((partition, metadata), width) in enumerate(zip(self.partitions, self.widths)):
            if self.kind == 'forest':
                cell = np.searchsorted(metadata, partition.apply(X))
            elif metadata is None:
                values = X.toarray() if sparse.issparse(X) else X
                cell = cdist(values, partition, 'sqeuclidean').argmin(axis=1)
            else:
                values = sparse.csr_matrix(X)
                # The query's squared norm is the same for every center.
                distances = metadata - 2.0 * (values @ partition.T).toarray()
                cell = distances.argmin(axis=1)
            # np.argmin selects the first center, including repeated centers.
            assignments[:, column] = cell + offset
            offset += width
        indices = assignments.ravel()
        indptr = np.arange(0, len(indices) + 1, self.t, dtype=np.int32)
        return sparse.csr_matrix((np.ones(len(indices)), indices, indptr),
                                 shape=(X.shape[0], self.dimension))

    def fit_transform(self, X):
        return self.fit(X).transform(X)
