import csv
from hashlib import sha256, new
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def file_digest(stream, algorithm):
    digest = new(algorithm)
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest


def cache_key(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def environment():
    versions = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'torch', 'torch-geometric', 'networkx',
                 'karateclub', 'gensim', 'pygsp', 'matplotlib', 'threadpoolctl'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    import os
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'cpu': platform.processor() or platform.machine(), 'logical_cpus': os.cpu_count(),
            'packages': versions}


def source_digest(paths):
    digest = sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def data_digest(graphs):
    digest = sha256()
    for graph in graphs:
        digest.update(np.asarray([graph.id, *graph.features.shape], dtype=np.int64).tobytes())
        for values in (graph.features, graph.node_labels, graph.adjacency.indptr, graph.adjacency.indices):
            digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def atomic_write(path, writer, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    keywords = {} if binary else {'encoding': 'utf-8', 'newline': ''}
    with tempfile.NamedTemporaryFile(mode='wb' if binary else 'w', dir=path.parent, delete=False,
                                     **keywords) as stream:
        temp = Path(stream.name)
        try:
            writer(stream)
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, record):
    atomic_write(path, lambda stream: json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False))


def save_npz(path, **arrays):
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays), binary=True)


def save_csv(path, rows):
    if not rows:
        return

    def write(stream):
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write)
