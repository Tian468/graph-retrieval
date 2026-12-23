import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torch_geometric')

from src.methods.graphmae import GraphMAE
from src.methods.greed import GREED, exact_ged_loss, pair_splits
from src.preprocessing import Graph, undirected_adjacency


def graphs(n):
    items = []
    for i in range(n):
        edges = np.array([[0, 1], [1, 2]]) if i % 2 else np.array([[0, 0], [1, 2]])
        labels = np.array([i % 2, (i // 2) % 2, 1])
        items.append(Graph(i, undirected_adjacency(edges, 3), np.eye(2)[labels], labels))
    return items


def test_graphmae_only_requires_attributes_and_freezes_evaluation():
    config = dict(dimensions=8, layers=3, epochs=2, batch_size=3, learning_rate=0.01,
                  weight_decay=0., mask_rate=0.5, alpha=2, dropout=0.2)
    db = graphs(6)
    model = GraphMAE(0, config, 1).fit(db)
    queries = graphs(8)[6:]
    first = model.transform(queries)
    assert model.fit_graph_ids == list(range(6))
    assert first.shape == (2, 8)
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, model.transform(queries))


def test_greed_pair_splits_and_exact_interval_loss():
    ids = np.arange(8)
    ged = np.abs(ids[:, None] - ids[None, :]).astype(float)
    ged[1, 2] = ged[2, 1] = np.inf
    train, val, pairs, val_pairs = pair_splits(ged, 0.25, np.random.default_rng(0))
    assert set(train).isdisjoint(val)
    assert set(pairs.ravel()) <= set(train)
    assert set(val_pairs[:, 0]) <= set(val)
    assert set(val_pairs[:, 1]) <= set(train)
    assert np.isfinite(ged[pairs[:, 0], pairs[:, 1]]).all()
    pred, actual = torch.tensor([0., 2., 4.]), torch.tensor([2., 2., 2.])
    expected = ((actual - pred).relu().square() + (pred - actual).relu().square()).mean()
    torch.testing.assert_close(exact_ged_loss(pred, actual), expected)


def test_greed_only_fits_official_database_and_restores_model():
    config = dict(hidden_dimensions=8, dimensions=8, layers=3, epochs=2, patience=1,
                  batch_size=8, train_pairs_per_epoch=12, validation_pairs=8, validation_fraction=0.25,
                  learning_rate=0.01, max_grad_norm=0.1)
    db = graphs(8)
    ids = np.arange(len(db))
    ged = np.abs(ids[:, None] - ids[None, :]).astype(float)
    model = GREED(1, config, 1).fit(db, ged)
    assert set(model.training_ids).union(model.validation_ids) == set(ids)
    assert set(model.training_ids).isdisjoint(model.validation_ids)
    assert model.best_epoch in (1, 2)
    assert model.metadata()['pooling'] == 'sum'
    queries = graphs(10)[8:]
    vectors = model.transform(db + queries)
    assert vectors.shape == (10, 8)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(model.transform(queries), vectors[-2:], rtol=1e-6, atol=1e-6)
