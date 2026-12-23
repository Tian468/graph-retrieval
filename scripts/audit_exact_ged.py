"""Audit published GED archives without extracting untrusted archive paths."""

import argparse
import sys
import io
import json
from pathlib import Path, PurePosixPath
import pickle
import tarfile
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import file_digest


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def summarize(ged, queries, database, same=False):
    values = ged[np.ix_(queries, database)]
    pairs = values[np.triu_indices(len(queries), 1)] if same else values.ravel()
    known = pairs[np.isfinite(pairs)]
    tied, at_10, comparable = [], 0, 0
    for i, row in enumerate(values):
        if same:
            row = np.delete(row, i)
        row = np.sort(row[np.isfinite(row)])
        _, counts = np.unique(row, return_counts=True)
        if len(row):
            tied.append(float(counts[counts > 1].sum() / len(row)))
        if len(row) >= 10:
            comparable += 1
            at_10 += int((row == row[9]).sum() > 1)
    return dict(known_pairs=len(known), expected_pairs=len(pairs), zero_pairs=int((known == 0).sum()),
                zero_ratio=float((known == 0).mean()) if len(known) else None,
                mean_tied_candidate_fraction=float(np.mean(tied)) if tied else None,
                queries_with_10_known=comparable, queries_with_tie_at_10=at_10)


def complete_subset(ged, ids):
    ids = np.asarray(sorted(ids), dtype=int)
    missing = ~np.isfinite(ged[np.ix_(ids, ids)])
    np.fill_diagonal(missing, False)
    counts = missing.sum(axis=1)
    keep = np.ones(len(ids), dtype=bool)
    while np.any(counts > 0):
        # Use only pair availability. Break ties by the original graph ID.
        index = int(counts.argmax())
        keep[index] = False
        counts -= missing[index]
        missing[:, index] = False
        counts[index] = 0
    return ids[keep].tolist()


def audit(ged, splits):
    if not len(ged) or sum(map(len, splits.values())) != len(set().union(*map(set, splits.values()))):
        raise ValueError('Empty data or overlapping graph splits.')
    if any(not 0 <= i < len(ged) for ids in splits.values() for i in ids):
        raise ValueError('Split contains an invalid graph index.')
    train, test = splits['train'], splits['test']
    clique = complete_subset(ged, train)
    return dict(split_sizes={key: len(ids) for key, ids in splits.items()},
                all=summarize(ged, list(range(len(ged))), list(range(len(ged))), same=True),
                train_train=summarize(ged, train, train, same=True),
                test_train=summarize(ged, test, train),
                val_train=summarize(ged, splits.get('val', []), train),
                complete_train_subset_graph_ids=clique)


def add_pair(ged, i, j, value):
    if not 0 <= i < len(ged) or not 0 <= j < len(ged) or not np.isfinite(value) or value < 0:
        raise ValueError(f'Invalid GED entry for {(i, j)}.')
    if (i == j and value != 0) or (np.isfinite(ged[i, j]) and ged[i, j] != value):
        raise ValueError(f'Inconsistent GED entry for {(i, j)}.')
    ged[i, j] = ged[j, i] = value


def member(archive, name):
    matches = [item for item in archive.namelist() if PurePosixPath(item).name == name]
    if len(matches) != 1:
        raise ValueError(f'Expected one {name}, found {len(matches)}.')
    return archive.open(matches[0])


def gelato_data(path):
    with zipfile.ZipFile(path) as archive:
        with member(archive, 'graphs.txt') as stream:
            lines = iter(io.TextIOWrapper(stream, encoding='utf-8').read().splitlines())
        count = int(next(lines))
        graphs, edge_labels = [], set()
        header = next(lines, None)
        for _ in range(count):
            int(header)
            labels = list(map(int, next(lines).split()))
            edges = []
            header = next(lines, None)
            while header is not None and not header.isdigit():
                left, right, label = map(int, header.split())
                if not 0 <= left < len(labels) or not 0 <= right < len(labels):
                    raise ValueError('Invalid Gelato edge endpoint.')
                edge_labels.add(label)
                edges.append((left, right))
                header = next(lines, None)
            graphs.append((labels, edges))
        if header is not None:
            raise ValueError('Unexpected extra graph data.')
        with member(archive, 'splits.json') as stream:
            splits = dict(zip(('train', 'val', 'test', 'larger'), json.load(stream), strict=True))
        ged = np.full((count, count), np.inf)
        uncertified = 0
        with member(archive, 'match.txt') as stream:
            lines = iter(io.TextIOWrapper(stream, encoding='utf-8'))
            for line in lines:
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                i, j, size, upper, lower = line.split()[:5]
                for _ in range(int(size)):
                    int(next(lines))
                upper, lower = float(upper), float(lower)
                if upper == lower and 0 <= lower < np.inf:
                    add_pair(ged, int(i), int(j), upper)
                else:
                    uncertified += 1
    return graphs, ged, splits, edge_labels, uncertified


def gelato(path):
    graphs, ged, splits, edge_labels, uncertified = gelato_data(path)
    sizes = [len(labels) for labels, _ in graphs]
    node_labels = {label for labels, _ in graphs for label in labels}
    return dict(graphs=len(graphs), node_range=[min(sizes), max(sizes)], node_codes=sorted(node_labels),
                edge_codes=sorted(edge_labels), non_exact_rows=uncertified, archive_sha256=sha256(path),
                **audit(ged, splits))


class PlainPickle(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'Unexpected pickle global: {module}.{name}')


def grey_c_alkane(path):
    sizes, edges, symbols, bond_types = [], [], set(), set()
    with tarfile.open(path) as archive:
        for entry in archive:
            if not entry.isfile() or PurePosixPath(entry.name).suffix != '.ct':
                continue
            with archive.extractfile(entry) as stream:
                lines = stream.read().decode('ascii').splitlines()
            nodes, bonds = map(int, lines[1].split())
            sizes.append(nodes)
            edges.append(bonds)
            symbols.update(row.split()[3] for row in lines[2:2 + nodes])
            bond_types.update(int(row.split()[2]) for row in lines[2 + nodes:2 + nodes + bonds])
    return dict(graphs=len(sizes), node_range=[min(sizes), max(sizes)],
                average_nodes=float(np.mean(sizes)), average_edges=float(np.mean(edges)),
                atom_symbols=sorted(symbols), bond_types=sorted(bond_types), coordinates_in_raw_files=True,
                official_split_in_archive=False, ged_in_archive=False, archive_sha256=sha256(path))


def alkane(path, pickle_path):
    raw_splits = {'train': [], 'test': []}
    labels = {'node': set(), 'edge': set()}
    sizes = []
    with tarfile.open(path) as archive:
        for entry in archive:
            name = PurePosixPath(entry.name)
            if not entry.isfile() or name.suffix != '.gexf' or name.parent.name not in raw_splits:
                continue
            raw_splits[name.parent.name].append(int(name.stem))
            with archive.extractfile(entry) as stream:
                root = ET.parse(stream).getroot()
            sizes.append(len(root.findall('.//{*}node')))
            for group in root.findall('.//{*}attributes'):
                labels[group.attrib['class']].update(a.attrib['title'] for a in group)
    ids = sorted(raw_splits['train'] + raw_splits['test'])
    index = {gid: i for i, gid in enumerate(ids)}
    splits = {key: [index[i] for i in values] for key, values in raw_splits.items()}
    ged = np.full((len(ids), len(ids)), np.inf)
    with pickle_path.open('rb') as stream:
        for (i, j), value in PlainPickle(stream).load().items():
            add_pair(ged, index[i], index[j], value)
    result = audit(ged, splits)
    result['complete_train_subset_graph_ids'] = [ids[i] for i in result['complete_train_subset_graph_ids']]
    return dict(graphs=len(ids), node_range=[min(sizes), max(sizes)],
                node_attributes=sorted(labels['node']), edge_attributes=sorted(labels['edge']),
                archive_sha256=sha256(path), ged_sha256=sha256(pickle_path), **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument('--ged-pickle', type=Path)
    kind.add_argument('--greyc-alkane', action='store_true')
    args = parser.parse_args()
    if args.greyc_alkane:
        result = grey_c_alkane(args.archive)
    elif args.ged_pickle:
        result = alkane(args.archive, args.ged_pickle)
    else:
        result = gelato(args.archive)
    print(json.dumps(result, indent=2))
