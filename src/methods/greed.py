from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GINConv, global_add_pool

from . import GraphEmbedder
from .torch_graphs import mini_batches, torch_graphs


class GREEDEncoder(nn.Module):
    """The original GREED NormGEDModel's GIN/add-pooling encoder."""

    def __init__(self, n_layers, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.pre = nn.Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList(GINConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                                       nn.Linear(hidden_dim, hidden_dim)))
                                   for _ in range(n_layers))
        self.post = nn.Sequential(nn.Linear(hidden_dim * (n_layers + 1), hidden_dim), nn.ReLU(),
                                  nn.Linear(hidden_dim, output_dim))

    def forward(self, graph):
        nodes = self.pre(graph.x)
        shortcut = nodes
        states = [nodes]
        for i, conv in enumerate(self.convs):
            nodes = conv(nodes, graph.edge_index)
            if i % 2 == 1:
                nodes = nodes + shortcut
                shortcut = nodes
            nodes = F.relu(nodes)
            states.append(nodes)
        return self.post(global_add_pool(torch.cat(states, dim=1), graph.batch))


def pair_splits(ged, validation_fraction, rng):
    n = len(ged)
    if not 0 < validation_fraction < 1 or n < 3:
        raise ValueError('GREED requires a separate validation subset and at least three graphs.')
    perm = rng.permutation(n)
    n_validation = min(n - 2, max(1, round(n * validation_fraction)))
    validation, training = np.split(perm, [n_validation])
    i, j = np.triu_indices(len(training), k=1)
    pairs = np.column_stack((training[i], training[j]))
    train_pairs = pairs[np.isfinite(ged[pairs[:, 0], pairs[:, 1]])]
    val_pairs = np.argwhere(np.isfinite(ged[np.ix_(validation, training)]))
    val_pairs = np.column_stack((validation[val_pairs[:, 0]], training[val_pairs[:, 1]]))
    if not len(train_pairs) or not len(val_pairs):
        raise ValueError('GREED needs finite GED on both train/train and held-out/train graph pairs.')
    return training, validation, train_pairs, val_pairs


def exact_ged_loss(prediction, target):
    # The upstream interval loss is relu(lb-p)^2 + relu(p-ub)^2; lb=ub for exact GED.
    return F.mse_loss(prediction, target)


class GREED(GraphEmbedder):
    def __init__(self, seed, config, threads):
        self.seed, self.config, self.threads = seed, config, threads

    def _encode(self, graphs):
        batches = mini_batches(graphs, range(len(graphs)), self.config['batch_size'])
        return torch.cat([self.encoder(batch) for batch in batches])

    def fit(self, graphs, ged):
        if ged is None or ged.shape != (len(graphs), len(graphs)):
            raise ValueError('GREED expects the official database-to-database GED matrix.')
        rng = np.random.default_rng(self.seed)
        cfg = self.config
        train, val, available, held_out = pair_splits(ged, cfg['validation_fraction'], rng)
        chosen = rng.choice(len(held_out), min(cfg['validation_pairs'], len(held_out)), replace=False)
        validation_pairs = held_out[chosen]
        ged_values = torch.as_tensor(ged, dtype=torch.float32)
        inputs = torch_graphs(graphs)
        torch.set_num_threads(self.threads)
        self.training_ids = [graphs[i].id for i in train]
        self.validation_ids = [graphs[i].id for i in val]
        self.pair_counts = {'available_training': len(available), 'validation': len(validation_pairs)}
        self.loss_history = []
        best_loss = float('inf')
        best_parameters = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.encoder = GREEDEncoder(cfg['layers'], inputs[0].x.shape[1], cfg['hidden_dimensions'],
                                        cfg['dimensions'])
            optimizer = torch.optim.Adam(self.encoder.parameters(), lr=cfg['learning_rate'])
            for epoch in range(cfg['epochs']):
                self.encoder.train()
                selected = rng.choice(len(available), min(cfg['train_pairs_per_epoch'], len(available)), replace=False)
                pairs = available[selected]
                train_losses = []
                for offset in range(0, len(pairs), cfg['batch_size']):
                    sample = pairs[offset:offset + cfg['batch_size']]
                    unique, local = np.unique(sample, return_inverse=True)
                    left, right = torch.as_tensor(local.reshape(-1, 2)).T
                    batch = Batch.from_data_list([inputs[i] for i in unique])
                    emb = self.encoder(batch)
                    distance = torch.linalg.vector_norm(emb[left] - emb[right], dim=-1)
                    loss = exact_ged_loss(distance, ged_values[sample[:, 0], sample[:, 1]])
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), cfg['max_grad_norm'])
                    optimizer.step()
                    train_losses.append(loss.item())
                self.encoder.eval()
                with torch.no_grad():
                    emb = self._encode(inputs)
                    left, right = validation_pairs.T
                    distances = torch.linalg.vector_norm(emb[left] - emb[right], dim=-1)
                    validation_loss = exact_ged_loss(distances, ged_values[left, right]).item()
                if not np.isfinite(train_losses).all() or not np.isfinite(validation_loss):
                    raise ValueError('Nonfinite GREED training or validation loss.')
                self.loss_history.append(dict(train=float(np.mean(train_losses)), validation=validation_loss))
                if validation_loss < best_loss:
                    best_loss, self.best_epoch = validation_loss, epoch + 1
                    best_parameters = deepcopy(self.encoder.state_dict())
                if epoch + 1 - self.best_epoch >= cfg['patience']:
                    break
        self.encoder.load_state_dict(best_parameters)
        return self

    @torch.no_grad()
    def transform(self, graphs):
        self.encoder.eval()
        return self._encode(torch_graphs(graphs)).numpy()

    def metadata(self):
        return dict(training='supervised', ged_supervision=True, pooling='sum',
                    branch='NormGEDModel', loss='squared interval loss with lower=upper=raw GED',
                    config=self.config, train_graph_ids=self.training_ids, validation_graph_ids=self.validation_ids,
                    pairs=self.pair_counts, best_epoch=self.best_epoch, losses=self.loss_history)
