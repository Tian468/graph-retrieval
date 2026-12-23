from collections import Counter
from hashlib import sha256

import numpy as np

from ..aggregation import batch_graphs
from . import GraphEmbedder


class WLMean(GraphEmbedder):
    def __init__(self, h, pooling='mean'):
        self.h, self.pooling = h, pooling

    def fit(self, graphs):
        return self

    def transform(self, graphs):
        features, propagation, pool, sizes = batch_graphs(graphs)
        for _ in range(self.h):
            features = propagation @ features
        vectors = pool @ features
        return vectors / sizes[:, None] if self.pooling == 'mean' else vectors


def wl_counts(graph, depth):
    labels = [f'label={int(label)}' for label in graph.node_labels]
    counts = Counter((0, label) for label in labels)
    adjacency = graph.adjacency
    for layer in range(1, depth + 1):
        labels = [sha256('|'.join([label] + sorted(labels[j] for j in
                  adjacency.indices[adjacency.indptr[i]:adjacency.indptr[i + 1]])).encode()).hexdigest()
                  for i, label in enumerate(labels)]
        counts.update((layer, label) for label in labels)
    return counts


class WLSubtree(GraphEmbedder):
    def __init__(self, h):
        self.h = h

    def fit(self, graphs):
        tokens = {token for graph in graphs for token in wl_counts(graph, self.h)}
        self.vocabulary = {token: i for i, token in enumerate(sorted(tokens))}
        return self

    def transform(self, graphs):
        vectors = np.zeros((len(graphs), len(self.vocabulary)))
        for i, graph in enumerate(graphs):
            for token, count in wl_counts(graph, self.h).items():
                if token in self.vocabulary:
                    vectors[i, self.vocabulary[token]] = count
        return vectors

    def metadata(self):
        return {'vocabulary_size': len(self.vocabulary), 'unseen_query_subtrees': 'ignored'}
