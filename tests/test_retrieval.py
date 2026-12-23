from types import SimpleNamespace
import pickle

import numpy as np
import pytest
from scipy import sparse

from src.aggregation import batch_graphs, propagation_matrix
from src.datasets import load_dataset, select_ged
from src.isolation_kernel import IsolationKernel
from src.metrics import score_all, score_query
from src.methods.igin import IGIN
from src.methods.igk import IGK
from src.methods.igk_neighsum import IGKNeighSum
from src.methods.mwdk import MWDK
from src.methods.wdk import WDK
from src.methods.wl import WLSubtree
from src.preprocessing import Graph, prepare_graphs, undirected_adjacency
from src.retrieval import retrieve


def graph(identifier, features, edges):
    features = np.asarray(features, dtype=float).reshape(-1, 1)
    adjacency = undirected_adjacency(np.asarray(edges, dtype=int).reshape(-1, 2).T, len(features))
    return Graph(identifier, adjacency, features, features[:, 0].astype(int))


@pytest.fixture
def database():
    return [graph(1, [1, 2, 1], [(0, 1)]), graph(3, [0, 3, 2], [(0, 1), (1, 2)])]


def test_ged_uses_global_ids_and_excludes_missing():
    raw = np.arange(49., dtype=float).reshape(7, 7)
    norm = raw / 2
    norm[6, 1] = np.inf
    ged, normalized = select_ged(raw, norm, [4, 1], [6, 2])
    np.testing.assert_array_equal(ged, [[46, np.inf], [18, 15]])
    np.testing.assert_array_equal(normalized, [[23, np.inf], [9, 7.5]])


def test_map_uses_the_full_ranking_and_includes_ground_truth_ties():
    ged = np.array([[10, *range(10), 9, np.inf]], dtype=float)
    ids = np.arange(ged.shape[1])
    order = ids[None, :]
    rows, aggregate = score_all(ged, order, order, ids, [20], [10])
    expected = np.mean(np.arange(1, 12) / np.arange(2, 13))
    assert rows[0]['ap'] == pytest.approx(expected)
    assert aggregate['map'] == pytest.approx(expected)


def test_database_query_overlap_and_malformed_ged():
    raw = np.zeros((5, 5))
    with pytest.raises(ValueError, match='overlap'):
        select_ged(raw, raw, [0, 2], [2, 3])
    raw[1, 0] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        select_ged(raw, raw, [0], [1])
    raw[1, 0] = -1
    with pytest.raises(ValueError, match='nonnegative'):
        select_ged(raw, raw, [0], [1])


@pytest.mark.parametrize('dataset', ['LINUX', 'IMDBMulti'])
def test_undirected_degree_vocabulary_and_unknown_degree(dataset):
    def item(identifier, edges):
        return SimpleNamespace(i=identifier, x=None, num_nodes=3,
                               edge_index=np.asarray(edges).T)

    db, queries, vocabulary = prepare_graphs(dataset, [item(0, [(0, 1), (1, 0)])],
                                            [item(1, [(0, 1), (1, 0), (0, 2)])])
    assert vocabulary == {0: 0, 1: 1}
    np.testing.assert_array_equal(db[0].features, [[0, 1, 0], [0, 1, 0], [1, 0, 0]])
    np.testing.assert_array_equal(queries[0].features, [[0, 0, 1], [0, 1, 0], [0, 1, 0]])


def test_imdbmulti_loads_through_pyg(tmp_path):
    pytest.importorskip('torch_geometric')
    nx = pytest.importorskip('networkx')
    raw = tmp_path / 'raw' / 'IMDBMulti'
    (raw / 'train').mkdir(parents=True)
    (raw / 'test').mkdir()
    nx.write_gexf(nx.path_graph(2), raw / 'train' / '7.gexf')
    nx.write_gexf(nx.path_graph(3), raw / 'train' / '2.gexf')
    nx.write_gexf(nx.complete_graph(4), raw / 'test' / '1.gexf')
    with (raw / 'ged.pickle').open('wb') as stream:
        pickle.dump({(2, 2): 0, (7, 7): 0, (2, 7): 2, (1, 2): 5, (1, 7): 7}, stream)
    split = load_dataset(tmp_path, 'IMDBMulti')
    assert [graph.id for graph in split.database] == [0, 1]
    assert [graph.id for graph in split.queries] == [2]
    assert split.statistics['ged_reference'] == 'precomputed approximate GED'
    np.testing.assert_array_equal(split.ged, [[5, 7]])
    np.testing.assert_array_equal(split.queries[0].features, np.tile([0, 0, 1], (4, 1)))


@pytest.mark.parametrize('pooling', ['sum', 'mean'])
def test_igk_neighbor_sum_keeps_every_expanded_coordinate(pooling):
    first = graph(1, [0, 1, 2], [(0, 0), (0, 1), (0, 2)])
    second = graph(2, [1, 0], [(0, 1), (1, 1)])
    model = IGKNeighSum(t=2, psi=3, h=3, seed=7, pooling=pooling).fit([first])
    expected = []
    for item in (first, second):
        layer = model.kernels[0].transform(item.features).toarray()
        adjacency = item.adjacency.toarray()
        np.fill_diagonal(adjacency, 0)
        layers = [layer]
        for _ in range(model.h):
            layer = np.concatenate((layer, adjacency @ layer), axis=1)
            layers.append(layer)
        nodes = np.concatenate(layers, axis=1)
        expected.append(nodes.sum(axis=0) if pooling == 'sum' else nodes.mean(axis=0))
    expanded = model.transform([first, second])
    np.testing.assert_allclose(expanded, expected)
    assert expanded.shape[1] == 15 * model.kernels[0].dimension
    blocks = model.transform_blocks([first, second])
    ids = np.arange(2)
    valid = np.ones((2, 2), dtype=bool)
    normal, ranking, _ = retrieve(expanded, expanded, ids, valid)
    packed, packed_ranking, _ = retrieve(blocks, blocks, ids, valid, model.metadata()['block_multiplicities'])
    np.testing.assert_allclose(normal, packed)
    np.testing.assert_array_equal(ranking, packed_ranking)


def test_igin_concatenates_center_and_neighbor_sums_then_sum_pools():
    database = graph(1, [[0], [1], [2]], [(0, 0), (0, 1), (0, 2)])
    query = graph(2, [[1], [0], [1]], [(1, 1), (0, 1), (0, 2)])
    adjacency = sparse.csr_matrix([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    model = IGIN(t=2, psi=3, h=2, seed=7).fit([database])
    expected_layers = []
    database_features, query_features = database.features, query.features
    for layer in range(3):
        kernel = IsolationKernel('voronoi', 2, 3, 7 + layer).fit(database_features)
        db_nodes = kernel.transform(database_features)
        query_nodes = kernel.transform(query_features)
        expected_layers.append(np.asarray(query_nodes.sum(axis=0)))
        database_features = sparse.hstack((db_nodes, adjacency @ db_nodes), format='csr')
        query_features = sparse.hstack((query_nodes, adjacency @ query_nodes), format='csr')
    vectors = model.transform([query])
    assert vectors.shape == (1, 18)
    np.testing.assert_array_equal(vectors, np.hstack(expected_layers))
    np.testing.assert_array_equal(vectors.reshape(3, 2, 3).sum(axis=-1), np.full((3, 2), 3))


def test_isolated_vertices_stay_unchanged(database):
    first = database[0]
    result = propagation_matrix(first.adjacency) @ first.features
    np.testing.assert_allclose(result[:, 0], [1.5, 1.5, 1.0])


def test_voronoi_discrete_ties_activate_one_center_per_partition():
    data = np.array([[1., 1.], [1., 1.], [2., 2.]])
    ik = IsolationKernel(t=4, psi=3).fit(data)
    for values in (data, sparse.csr_matrix(data)):
        mapped = ik.transform(values).toarray().reshape(3, 4, 3)
        np.testing.assert_array_equal(mapped.sum(axis=2), 1)
        for i, indices in enumerate(ik.sample_indices):
            assert mapped[0, i].argmax() == np.flatnonzero(indices != 2)[0]
    sparse_model = IsolationKernel(t=4, psi=3).fit(sparse.csr_matrix(data))
    np.testing.assert_array_equal(sparse_model.transform(data).toarray(), ik.transform(data).toarray())


def test_forest_leaf_mapping_with_repeated_inputs():
    data = np.array([[0.], [1.], [1.], [3.]])
    ik = IsolationKernel('forest', t=3, psi=4).fit(data)
    assert ik.widths == [3, 3, 3]
    mapped = ik.transform(data).toarray()
    np.testing.assert_array_equal(mapped[1], mapped[2])
    np.testing.assert_array_equal(mapped.sum(axis=1), 3)


@pytest.mark.parametrize('method', [IGK, WDK, MWDK])
def test_repeat_encoding_shared_fit_permutation_and_finite(database, method):
    model = method(3, 3, 3, 7).fit(database)
    sample = database[1]
    permutation = np.array([2, 0, 1])
    renumbered = Graph(91, sample.adjacency[permutation][:, permutation], sample.features[permutation],
                       sample.node_labels[permutation])
    repeated = model.transform([sample, sample, renumbered])
    assert np.isfinite(repeated).all()
    np.testing.assert_array_equal(repeated[0], repeated[1])
    np.testing.assert_allclose(repeated[0], repeated[2])
    np.testing.assert_allclose(repeated[0], model.transform(database)[1])
    width = model.kernels[0].dimension if method is IGK else 9
    assert repeated.shape == (3, width * (4 if method is IGK else 1))


def test_query_never_fits_and_mwdk_reuses_all_layer_maps(database, monkeypatch):
    query = graph(20, [999, 998], [(0, 1)])
    observations = []
    fit = IsolationKernel.fit

    def spy(self, x):
        observations.append(x.copy())
        return fit(self, x)

    monkeypatch.setattr(IsolationKernel, 'fit', spy)
    model = MWDK(3, 3, 3, 7).fit(database)
    features, propagation, _, _ = batch_graphs(database)
    for index, kernel in enumerate(model.kernels):
        assert kernel is not model.kernels[index - 1]
        observed = observations[index]
        np.testing.assert_allclose(observed.toarray() if sparse.issparse(observed) else observed,
                                   features.toarray() if sparse.issparse(features) else features)
        features = propagation @ kernel.transform(features)
    features, propagation, pool, sizes = batch_graphs([query])
    for kernel in model.kernels:
        features = propagation @ kernel.transform(features)
    expected = (pool @ features).toarray() / sizes[:, None]
    np.testing.assert_equal(model.transform([query]), expected)
    assert len(observations) == 3


def test_controlled_comparison_equivalences(database):
    a = IGK(4, 3, 3, 5, kind='voronoi').fit(database).transform(database)
    b = WDK(4, 3, 3, 5).fit(database).transform(database)
    np.testing.assert_allclose(a[:, -12:], b)
    a = MWDK(4, 3, 1, 5).fit(database).transform(database)
    b = WDK(4, 3, 1, 5).fit(database).transform(database)
    np.testing.assert_allclose(a, b)


def test_wl_subtree_keeps_database_vocabulary(database):
    model = WLSubtree(2).fit(database)
    query = graph(21, [999, 998], [(0, 1)])
    assert model.transform([query]).sum() == 0
    np.testing.assert_array_equal(model.transform(database).sum(axis=1), [9, 9])


def test_perfect_ranking_and_undefined_metrics():
    data = np.array([0., 1., 2., 3.])
    ids = np.arange(4)
    scores = score_query(data, data, ids, ids, [1, 2, 4])
    assert scores['p@1'] == scores['p@2'] == scores['p@4'] == 1
    assert scores['spearman'] == scores['kendall'] == 1
    _, stats = score_all(data[None], np.zeros((1, 4)), ids[None], ids, [4], [1])
    assert stats['spearman'] is None and stats['spearman_undefined_count'] == 1


def test_ties_missing_candidates_and_id_tiebreak():
    ids = np.array([20, 30, 10, 40])
    db = np.array([[1.], [-1.], [1.], [0.]])
    ged = np.array([[2., 3., 2., np.inf]])
    distances, order, rank_ids = retrieve(db, np.array([[0.]]), ids, np.isfinite(ged))
    np.testing.assert_array_equal(rank_ids, [[10, 20, 30, -1]])
    scores = score_query(ged[0], distances[0], order[0], ids, [1, 2, 4])
    assert scores['p@1'] == scores['p@2'] == scores['strict_p@1'] == 1
    assert scores['expected_p@1'] == pytest.approx(2 / 3)
    assert scores['boundary_tied@1'] is True
    assert scores['p@4'] is None
