import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINConv, global_mean_pool

from . import GraphEmbedder
from .torch_graphs import mini_batches, torch_graphs


def gin_layer(in_dim, width, out_dim, encoding):
    mlp = [nn.Linear(in_dim, width), nn.BatchNorm1d(width), nn.PReLU(), nn.Linear(width, out_dim)]
    if encoding:
        mlp += [nn.BatchNorm1d(out_dim), nn.PReLU()]
    return GINConv(nn.Sequential(*mlp), train_eps=False)


class MaskedAttributeModel(nn.Module):
    """GraphMAE's GIN encoder and one-layer GIN decoder, expressed in PyG."""

    def __init__(self, input_dim, config):
        super().__init__()
        width = config['dimensions']
        self.encoder = nn.ModuleList(gin_layer(input_dim if i == 0 else width, width, width, True)
                                     for i in range(config['layers']))
        self.mask_token = nn.Parameter(torch.zeros(1, input_dim))
        self.project = nn.Linear(width, width, bias=False)
        self.decoder = gin_layer(width, width, input_dim, False)
        self.rate, self.alpha, self.dropout = (config[k] for k in ('mask_rate', 'alpha', 'dropout'))

    def encode(self, x, edge_index):
        for layer in self.encoder:
            x = layer(F.dropout(x, p=self.dropout, training=self.training), edge_index)
        return x

    def forward(self, x, edge_index):
        count = max(1, int(self.rate * len(x)))
        mask = torch.randperm(len(x), device=x.device)[:count]
        masked = x.clone()
        masked[mask] = self.mask_token
        rep = self.project(self.encode(masked, edge_index))
        rep = rep.clone()
        rep[mask] = 0
        reconstructed = self.decoder(F.dropout(rep, p=self.dropout, training=self.training), edge_index)[mask]
        cosine = (F.normalize(reconstructed, dim=1) * F.normalize(x[mask], dim=1)).sum(dim=1)
        return (1 - cosine).pow(self.alpha).mean()


class GraphMAE(GraphEmbedder):
    def __init__(self, seed, config, threads):
        self.seed, self.config, self.threads = seed, config, threads

    def fit(self, graphs):
        torch.set_num_threads(self.threads)
        values = torch_graphs(graphs)
        self.fit_graph_ids = [graph.id for graph in graphs]
        self.loss_by_epoch = []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.model = MaskedAttributeModel(values[0].x.shape[1], self.config)
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config['learning_rate'],
                                        weight_decay=self.config['weight_decay'])
            for _ in range(self.config['epochs']):
                losses = []
                batches = mini_batches(values, torch.randperm(len(graphs)).tolist(), self.config['batch_size'])
                for batch in batches:
                    if batch.x.shape[0] < 2:  # BatchNorm needs more than one node in training mode.
                        continue
                    optimizer.zero_grad()
                    loss = self.model(batch.x, batch.edge_index)
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
                if not losses or not np.isfinite(losses).all():
                    raise ValueError('GraphMAE training did not produce finite reconstruction losses.')
                self.loss_by_epoch.append(float(np.mean(losses)))
        return self

    @torch.no_grad()
    def transform(self, graphs):
        self.model.eval()
        batches = mini_batches(torch_graphs(graphs), range(len(graphs)), self.config['batch_size'])
        vectors = [global_mean_pool(self.model.encode(b.x, b.edge_index), b.batch).numpy() for b in batches]
        return np.concatenate(vectors)

    def metadata(self):
        return dict(training='self-supervised masked attribute reconstruction', ged_supervision=False,
                    encoder='GIN', decoder='1-layer GIN with latent re-masking', pooling='mean',
                    config=self.config, fit_graph_ids=self.fit_graph_ids, reconstruction_loss=self.loss_by_epoch)
