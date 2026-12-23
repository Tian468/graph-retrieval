import numpy as np
from scipy.stats import kendalltau, spearmanr


def score_query(ged, distances, vector_order, database_ids, ks):
    valid = np.isfinite(ged)
    truth = np.flatnonzero(valid)
    truth = truth[np.lexsort((database_ids[truth], ged[truth]))]
    ranked = vector_order[vector_order >= 0]
    ranked = ranked[valid[ranked]]
    scores = {'valid_candidates': int(valid.sum()),
              'constant_vector_distance': bool(len(ranked) and np.ptp(distances[ranked]) == 0),
              'constant_ged': bool(len(ranked) and np.ptp(ged[ranked]) == 0),
              'tied_vector_candidates': None, 'spearman': None, 'kendall': None, 'ap': None}
    if len(truth) >= 10:
        relevant_ranks = np.flatnonzero(ged[ranked] <= ged[truth[9]]) + 1
        scores['ap'] = float(np.mean(np.arange(1, len(relevant_ranks) + 1) / relevant_ranks))
    if len(ranked):
        _, counts = np.unique(distances[ranked], return_counts=True)
        scores['tied_vector_candidates'] = float(counts[counts > 1].sum() / len(ranked))
    if len(ranked) > 1 and not (scores['constant_vector_distance'] or scores['constant_ged']):
        scores['spearman'] = float(spearmanr(ged[valid], distances[valid]).statistic)
        scores['kendall'] = float(kendalltau(ged[valid], distances[valid], variant='b').statistic)

    for k in ks:
        fields = [f'p@{k}', f'strict_p@{k}', f'expected_p@{k}', f'boundary_tied@{k}',
                  f'boundary_tie_candidates@{k}']
        if len(truth) < k:
            scores.update(dict.fromkeys(fields))
            continue
        threshold = ged[truth[k - 1]]
        retrieved = ranked[:k]
        relevant = ged <= threshold
        scores[fields[0]] = float(relevant[retrieved].mean())
        scores[fields[1]] = len(set(truth[:k]).intersection(retrieved)) / k
        boundary = distances[retrieved[-1]]
        earlier = valid & (distances < boundary)
        tied = valid & (distances == boundary)
        slots, tied_count = k - earlier.sum(), tied.sum()
        crossing = slots < tied_count
        scores[fields[2]] = float(((relevant & earlier).sum() + slots * relevant[tied].mean()) / k)
        scores[fields[3]] = bool(crossing)
        scores[fields[4]] = float(tied_count / len(ranked)) if crossing else 0.0
    return scores


def score_all(ged, distances, order, db_ids, query_ids, ks):
    rows = [dict(query_id=int(query_id), **score_query(g, d, rank, db_ids, ks))
            for query_id, g, d, rank in zip(query_ids, ged, distances, order, strict=True)]
    aggregate = {}
    for key in rows[0]:
        if key == 'query_id':
            continue
        values = [row[key] for row in rows if row[key] is not None]
        aggregate['map' if key == 'ap' else key] = float(np.mean(values)) if values else None
        if key in {'spearman', 'kendall'}:
            aggregate[key + '_undefined_count'] = len(rows) - len(values)
            aggregate[key + '_undefined_ratio'] = (len(rows) - len(values)) / len(rows)
    return rows, aggregate
