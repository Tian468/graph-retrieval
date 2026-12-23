"""Frozen GCC MoCo GIN, adapted from THUDM/GCC's full-graph inference to PyTorch."""

from argparse import Namespace
from ..utils import file_digest
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackError, eigsh
import torch
from torch import nn
from torch.nn import functional as F

from . import GraphEmbedder


def topology_inputs(adjacency, width, rng):
    """GCC's normalized-adjacency eigenvectors, degree, and max-degree root flag."""
    n = adjacency.shape[0]
    degree = np.asarray(adjacency.sum(axis=0)).ravel().astype(np.int64)
    root = np.zeros(n, dtype=np.float32)
    root[np.argmax(degree)] = 1
    positional = np.zeros((n, width), dtype=np.float32)
    k = min(n - 2, width)
    if k > 0 and adjacency.nnz:
        scale = sparse.diags(degree.clip(1).astype(float) ** -0.5)
        normalized = scale @ adjacency @ scale
        ncv = min(n, max(2 * k + 1, 20))
        initial = rng.rand(n)
        for _ in range(10):
            try:
                _, vectors = eigsh(normalized, k=k, which='LA', ncv=ncv, v0=initial)
            except ArpackError:
                ncv = min(ncv * 2, n)
            else:
                norm = np.linalg.norm(vectors, axis=1, keepdims=True)
                positional[:, :k] = np.divide(vectors, norm, out=np.zeros_like(vectors), where=norm != 0)
                break
    return torch.from_numpy(positional), torch.from_numpy(degree), torch.from_numpy(root)


class _MLP(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.linears = nn.ModuleList((nn.Linear(width, hidden), nn.Linear(hidden, hidden)))
        self.batch_norms = nn.ModuleList((nn.BatchNorm1d(hidden),))

    def forward(self, x):
        return self.linears[1](F.relu(self.batch_norms[0](self.linears[0](x))))


class _ApplyNode(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.mlp = _MLP(width, hidden)
        self.bn = nn.BatchNorm1d(hidden)

    def forward(self, x):
        return F.relu(self.bn(self.mlp(x)))


class _GINLayer(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.apply_func = _ApplyNode(width, hidden)
        self.register_buffer('eps', torch.zeros(1))

    def forward(self, x, edges):
        src, dst = edges
        neighbors = torch.zeros_like(x).index_add_(0, dst, x[src])
        return self.apply_func((1 + self.eps) * x + neighbors)


class _GIN(nn.Module):
    def __init__(self, width, hidden, depth):
        super().__init__()
        self.ginlayers = nn.ModuleList(_GINLayer(width if i == 0 else hidden, hidden) for i in range(depth - 1))
        self.batch_norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in self.ginlayers)
        self.linears_prediction = nn.ModuleList(nn.Linear(width if i == 0 else hidden, hidden) for i in range(depth))

    def forward(self, x, edges):
        # The upstream eval disables dropout and sums projected, sum-pooled layers.
        output = self.linears_prediction[0](x.sum(dim=0))
        for i, (conv, bn) in enumerate(zip(self.ginlayers, self.batch_norms), start=1):
            x = F.relu(bn(conv(x, edges)))
            output = output + self.linears_prediction[i](x.sum(dim=0))
        return output


class _Encoder(nn.Module):
    def __init__(self, opt):
        super().__init__()
        width = opt.positional_embedding_size + opt.degree_embedding_size + 1
        self.gnn = _GIN(width, opt.hidden_size, opt.num_layer)
        self.degree_embedding = nn.Embedding(opt.max_degree + 1, opt.degree_embedding_size)
        self.opt = opt

    def forward(self, pos, degree, root, edges):
        x = torch.cat((pos, self.degree_embedding(degree.clamp(0, self.opt.max_degree)), root[:, None]), dim=1)
        vector = self.gnn(x, edges)
        return F.normalize(vector, dim=0, eps=1e-5) if self.opt.norm else vector


class GCC(GraphEmbedder):
    def __init__(self, checkpoint: Path, seed, threads):
        self.path, self.seed, self.threads = checkpoint, seed, threads

    def fit(self, graphs):
        if not self.path.is_file():
            raise FileNotFoundError(f'Official GCC MoCo checkpoint missing: {self.path}')
        with self.path.open('rb') as stream:
            self.checkpoint_sha256 = file_digest(stream, 'sha256').hexdigest()
        torch.set_num_threads(self.threads)
        with torch.serialization.safe_globals([Namespace]):
            checkpoint = torch.load(self.path, map_location='cpu', weights_only=True)
        opt = checkpoint['opt']
        if opt.model != 'gin' or opt.moco is not True:
            raise ValueError('Expected a GCC MoCo GIN checkpoint.')
        self.encoder = _Encoder(opt)
        # The upstream GIN branch never calls its Set2Set or final readout modules.
        active = {k: v for k, v in checkpoint['model'].items() if not k.startswith(('set2set.', 'lin_readout.'))}
        self.encoder.load_state_dict(active, strict=True)
        self.encoder.requires_grad_(False).eval()
        self.epoch = checkpoint.get('epoch')
        return self

    @torch.inference_mode()
    def transform(self, graphs):
        width = self.encoder.opt.positional_embedding_size
        rows = []
        for graph in graphs:
            seed = np.random.SeedSequence([self.seed, graph.id]).generate_state(1)[0]
            rng = np.random.RandomState(seed)
            edges = torch.as_tensor(np.asarray(graph.adjacency.nonzero()), dtype=torch.long)
            # Both official graph-classification views keep the entire input graph.
            views = [self.encoder(*topology_inputs(graph.adjacency, width, rng), edges) for _ in range(2)]
            rows.append(((views[0] + views[1]) / 2).numpy())
        return np.stack(rows)

    def metadata(self):
        return dict(implementation='THUDM/GCC MoCo GIN (PyTorch inference port)', topology_only=True,
                    training='none', ged_supervision=False, pooling='layerwise sum and projection; two views averaged',
                    normalization='L2 per view' if self.encoder.opt.norm else 'none (checkpoint setting)',
                    checkpoint=str(self.path), checkpoint_sha256=self.checkpoint_sha256, checkpoint_epoch=self.epoch)
