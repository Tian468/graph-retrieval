import numpy as np
import torch
from torch_geometric.data import Batch, Data


def torch_graphs(graphs):
    result = []
    for graph in graphs:
        edges = np.asarray(graph.adjacency.nonzero(), dtype=np.int64)
        result.append(Data(x=torch.as_tensor(graph.features, dtype=torch.float32),
                           edge_index=torch.from_numpy(edges)))
    return result


def mini_batches(graphs, order, size):
    for first in range(0, len(order), size):
        yield Batch.from_data_list([graphs[i] for i in order[first:first + size]])
