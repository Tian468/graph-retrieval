from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from src.methods.gcc import GCC, _Encoder, topology_inputs
from src.methods.grale import GRALE
from src.preprocessing import Graph, undirected_adjacency


def sample_graph():
    edges = np.array([[0, 1], [1, 2]])
    return Graph(5, undirected_adjacency(edges, 3), np.eye(3), np.arange(3))


def test_gcc_checkpoint_loaded_frozen_and_uses_topology(tmp_path):
    opt = Namespace(model='gin', moco=True, positional_embedding_size=4, degree_embedding_size=2,
                    hidden_size=8, num_layer=3, max_degree=8, norm=True)
    native = _Encoder(opt)
    path = tmp_path / 'moco.pth'
    torch.save(dict(opt=opt, model=native.state_dict(), epoch=1), path)
    graph = sample_graph()
    model = GCC(path, seed=0, threads=1).fit([graph])
    assert not model.encoder.training
    assert not any(p.requires_grad for p in model.encoder.parameters())
    pos, degree, root = topology_inputs(graph.adjacency, 4, np.random.RandomState(0))
    assert pos.shape == (3, 4)
    assert degree.tolist() == [1, 2, 1] and root.tolist() == [0, 1, 0]
    result = model.transform([graph])
    assert result.shape == (1, 8) and np.isfinite(result).all()
    np.testing.assert_array_equal(result, model.transform([graph]))


def test_grale_requires_actual_schema_and_does_not_truncate(tmp_path):
    graph = sample_graph()
    baseline = GRALE(tmp_path / 'last.ckpt', tmp_path, tmp_path, 'LINUX', 1)
    with pytest.raises(ValueError, match='lack GRALE-compatible'):
        baseline.validate_input_files([graph])
    baseline.model = SimpleNamespace(n_nodes_max=2)
    with pytest.raises(ValueError, match='exceed the GRALE limit'):
        baseline._validate_sizes([graph])


def test_grale_uses_official_encode_contract(tmp_path):
    graph = sample_graph()
    baseline = GRALE(tmp_path / 'last.ckpt', tmp_path, tmp_path, 'LINUX', 1)
    baseline.inputs.mkdir()
    np.savez(baseline.input_files([graph])[0], node_labels=np.eye(3), edge_labels=np.ones((3, 3, 1)))
    baseline.dense_data = lambda n, **fields: fields
    baseline.batched_data = SimpleNamespace(from_list=lambda items: items[0])

    def encode(batch):
        torch.testing.assert_close(batch['edges']['adjacency'], torch.tensor(graph.adjacency.toarray()).float())
        assert batch['edges']['SP'][0, 2] == 2
        return torch.arange(6).reshape(1, 2, 3)

    baseline.model = SimpleNamespace(n_nodes_max=3, hparams={'node_labels_dim': 3, 'edge_labels_dim': 1},
                                     encode=encode)
    np.testing.assert_array_equal(baseline.transform([graph]), np.arange(6)[None])
