"""Import Linux's precomputed exact GED from the pinned GED-via-OT release."""

import argparse
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, save_json, file_digest

COMMIT = '80205152c3d418da94f8b600cbfa36d6cf088a39'


def pair_rows(path):
    decoder = json.JSONDecoder()
    with path.open(encoding='utf-8') as stream:
        if stream.read(1) != '[':
            raise ValueError('Expected TaGED.json to be an array.')
        chunk = stream.read(1 << 20)
        pos = 0
        while True:
            while pos < len(chunk) and (chunk[pos].isspace() or chunk[pos] == ','):
                pos += 1
            if pos < len(chunk) and chunk[pos] == ']':
                if chunk[pos + 1:].strip() or stream.read().strip():
                    raise ValueError('Unexpected data after the TaGED array.')
                return
            try:
                row, pos = decoder.raw_decode(chunk, pos)
            except json.JSONDecodeError:
                more = stream.read(1 << 20)
                if not more:
                    raise ValueError('TaGED.json ended before the array was complete.') from None
                chunk, pos = chunk[pos:] + more, 0
            else:
                yield row


def read_pairs(path, db_ids, query_ids):
    ids = db_ids | query_ids
    pairs = {}
    for left, right, value, relabel, node_edits, edge_edits, _ in pair_rows(path):
        if left not in ids or right not in ids or (left in query_ids and right in query_ids):
            continue
        if value != relabel + node_edits + edge_edits or min(value, relabel, node_edits, edge_edits) < 0:
            raise ValueError(f'Invalid type-aware GED for graph pair {left}, {right}.')
        key = (min(left, right), max(left, right))
        if key in pairs and pairs[key] != value:
            raise ValueError(f'Conflicting GED entries for graph pair {left}, {right}.')
        pairs[key] = value
    cross = sum((left in db_ids) != (right in db_ids) for left, right in pairs)
    expected = len(db_ids) * len(query_ids)
    if cross != expected:
        raise ValueError(f'GED-via-OT covers {cross}/{expected} query/database pairs.')
    return pairs, cross


def import_linux(source, data_root):
    split_paths = {key: sorted((source / key).glob('*.json')) for key in ('train', 'test')}
    database, queries = ({int(path.stem) for path in split_paths[key]} for key in ('train', 'test'))
    if (len(database), len(queries)) != (800, 200) or database & queries:
        raise ValueError('Expected 800 training and 200 disjoint test graph IDs.')
    ged = source / 'TaGED.json'
    pairs, cross = read_pairs(ged, database, queries)
    with ged.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    destination = data_root / 'raw' / 'LINUX'
    if destination.exists():
        raise FileExistsError(f'Existing LINUX raw data: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / 'LINUX'
        for split, paths in split_paths.items():
            (staging / split).mkdir(parents=True)
            for path in paths:
                graph = json.loads(path.read_text(encoding='utf-8'))
                n, edges = graph['n'], graph['graph']
                if not 1 <= n <= 10 or len(edges) != graph['m'] or graph['labels'] is not None:
                    raise ValueError(f'Unexpected Linux topology/labels in {path}.')
                topology = nx.Graph()
                topology.add_nodes_from(range(n))
                topology.add_edges_from(edges)
                if set(topology) != set(range(n)) or topology.number_of_edges() != len(edges):
                    raise ValueError(f'Invalid node indices or duplicate edges in {path}.')
                nx.write_gexf(topology, staging / split / f'{path.stem}.gexf')
        with (staging / 'ged.pickle').open('wb') as stream:
            pickle.dump(pairs, stream, protocol=4)
        staging.rename(destination)
    save_json(data_root / 'LINUX-source.json', dict(
        source='GED-via-Optimal-Transport Linux; exact precomputed A* GED converted to the PyG raw format',
        url=f'https://github.com/chengqihao/GED-via-Optimal-Transport/tree/{COMMIT}/json_data/Linux',
        upstream_ged_sha256=digest, cross_pairs=cross, covered_database_pairs=len(pairs) - cross))
    print(f'Imported {cross:,} evaluation pairs into {destination}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='GED-via-Optimal-Transport/json_data/Linux')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    import_linux(args.source, args.data_root)
