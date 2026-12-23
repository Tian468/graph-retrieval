"""Strict adapter to the author's pretrained GRALE encode() interface."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.csgraph import shortest_path
import torch

from . import GraphEmbedder


class GRALE(GraphEmbedder):
    def __init__(self, checkpoint, upstream, inputs, dataset, threads):
        self.checkpoint, self.upstream = Path(checkpoint), Path(upstream)
        self.inputs = Path(inputs) / dataset
        self.dataset, self.threads = dataset, threads

    def input_files(self, graphs):
        return [self.inputs / f'{graph.id}.npz' for graph in graphs]

    def validate_input_files(self, graphs):
        missing = [path.stem for path in self.input_files(graphs) if not path.is_file()]
        if missing:
            raise ValueError(f'{self.dataset}: {len(missing)} graph(s) lack GRALE-compatible node and edge '
                             f'label tensors; first missing graph ID {missing[0]}. '
                             'The PyG features in this project use a different schema.')

    def fingerprint(self, graphs):
        self.validate_input_files(graphs)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f'Official GRALE checkpoint missing: {self.checkpoint}')
        digest = sha256()
        for path in [self.checkpoint, *self.input_files(graphs), *sorted((self.upstream / 'GRALE').rglob('*.py'))]:
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(chunk)
        return digest.hexdigest()

    def fit(self, graphs):
        self.validate_input_files(graphs)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f'Official GRALE checkpoint missing: {self.checkpoint}')
        if not (self.upstream / 'GRALE' / 'main.py').is_file():
            raise FileNotFoundError(f'Official GRALE source missing: {self.upstream}')
        sys.path.insert(0, str(self.upstream))
        try:
            from GRALE.data import BatchedDenseData, DenseData
            from GRALE.main import GRALE_model
        finally:
            sys.path.remove(str(self.upstream))
        self.dense_data, self.batched_data = DenseData, BatchedDenseData
        torch.set_num_threads(self.threads)
        self.model = GRALE_model.load_from_checkpoint(str(self.checkpoint), map_location='cpu')
        self.model.requires_grad_(False).eval()
        self._validate_sizes(graphs)
        return self

    def _validate_sizes(self, graphs):
        limit = int(self.model.n_nodes_max)
        oversized = [g.id for g in graphs if g.adjacency.shape[0] > limit]
        if oversized:
            raise ValueError(f'{self.dataset}: {len(oversized)} graph(s) exceed the GRALE limit of {limit} nodes; '
                             f'first offending graph ID {oversized[0]}.')

    def _input(self, graph, path):
        n = graph.adjacency.shape[0]
        with np.load(path, allow_pickle=False) as data:
            nodes, edges = data['node_labels'], data['edge_labels']
        hp = self.model.hparams
        if nodes.shape != (n, hp['node_labels_dim']) or edges.shape != (n, n, hp['edge_labels_dim']):
            raise ValueError(f'{self.dataset} graph {graph.id}: label tensor shapes do not match the checkpoint.')
        if not np.isfinite(nodes).all() or not np.isfinite(edges).all():
            raise ValueError(f'{self.dataset} graph {graph.id}: label tensors contain nonfinite values.')
        sp = shortest_path(graph.adjacency, directed=False, unweighted=True)
        sp[~np.isfinite(sp)] = -1
        return self.dense_data(n, nodes={'labels': torch.as_tensor(nodes, dtype=torch.float32)}, edges={
            'labels': torch.as_tensor(edges, dtype=torch.float32),
            'adjacency': torch.as_tensor(graph.adjacency.toarray(), dtype=torch.float32),
            'SP': torch.as_tensor(sp, dtype=torch.float32),
        })

    @torch.inference_mode()
    def transform(self, graphs):
        self.validate_input_files(graphs)
        self._validate_sizes(graphs)
        embeddings = []
        for graph, path in zip(graphs, self.input_files(graphs), strict=True):
            batch = self.batched_data.from_list([self._input(graph, path)])
            embeddings.append(self.model.encode(batch).reshape(1, -1).cpu().numpy())
        return np.concatenate(embeddings)

    def metadata(self):
        return dict(implementation='Official GRALE encode()', training='none', ged_supervision=False,
                    checkpoint=str(self.checkpoint), node_limit=int(self.model.n_nodes_max),
                    pooling='official encoder; graph tokens flattened for Euclidean distance')
