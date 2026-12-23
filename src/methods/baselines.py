from inspect import signature

import networkx as nx
import numpy as np

from . import GraphEmbedder


class KarateClub(GraphEmbedder):
    """Adapters for the upstream estimators, using infer for both splits."""

    def __init__(self, name, seed, config):
        import karateclub

        self.name = name
        cls = getattr(karateclub, name)
        parameters = signature(cls).parameters
        options = {'seed': seed} if 'seed' in parameters else {}
        self.is_trained = name in {'Graph2Vec', 'GL2Vec'}
        if self.is_trained:
            options['workers'] = 1  # Doc2Vec's multithreaded training is nondeterministic.
        if name == 'Graph2Vec':
            options.update(dimensions=config['graph2vec_dimensions'], epochs=config['graph2vec_epochs'])
            if 'use_node_attribute' in parameters:
                options['use_node_attribute'] = 'feature'
            else:
                options['attributed'] = True
        self.model = cls(**options)
        bound = signature(cls).bind_partial(**options)
        bound.apply_defaults()
        self.parameters = dict(bound.arguments)

    def _graphs(self, graphs):
        out = []
        for graph in graphs:
            nx_graph = nx.from_scipy_sparse_array(graph.adjacency)
            if self.name == 'Graph2Vec':
                nx.set_node_attributes(nx_graph, dict(enumerate(map(str, graph.node_labels))), 'feature')
            out.append(nx_graph)
        return out

    def fit(self, graphs):
        if self.is_trained:
            self.model.fit(self._graphs(graphs))
        return self

    def transform(self, graphs):
        return np.asarray(self.model.infer(self._graphs(graphs)))

    def metadata(self):
        return {'implementation': 'Karate Club', 'estimator_parameters': self.parameters,
                'topology_only': self.name != 'Graph2Vec',
                'node_input': 'atom type / degree' if self.name == 'Graph2Vec' else 'topology'}
