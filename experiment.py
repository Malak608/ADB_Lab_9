"""Practice 9 experiment: rebalancing cost, balance, and HNSW-backed node search.

    python labs/lab09/practice/experiment.py

Prints markdown tables (copied into results.md). Fixed seeds: the output is reproducible.
"""

import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))          # student.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # labs/lab09/vector_search.py

from student import ShardedVectorStore          # noqa: E402
from vector_search import HNSWIndex             # noqa: E402

N_DOCS, DIM, REPLICATION = 2000, 32, 3
NODES = 5
TRIALS = 5
VNODES = (1, 16, 128)


def make_docs(seed=0):
    return np.random.default_rng(seed).normal(size=(N_DOCS, DIM))


def build_store(vecs, names, vnodes):
    store = ShardedVectorStore(names, DIM, replication=REPLICATION, vnodes=vnodes)
    store.upsert_many([(f"doc{i}", v, "") for i, v in enumerate(vecs)])
    return store


def movement_and_balance(vecs):
    ideal = 1 / (NODES + 1)
    print(f"## 1. Adding a 6th node to a {NODES}-node ring ({N_DOCS} docs x {REPLICATION} copies, "
          f"{TRIALS} different rings per row)\n")
    print("| vnodes | copies moved (mean) | fraction moved: mean | min | max | ideal |")
    print("|---:|---:|---:|---:|---:|---:|")
    balance_rows = []
    for v in VNODES:
        fractions, moved_counts, max_mean, min_mean, cv = [], [], [], [], []
        for t in range(TRIALS):
            names = [f"t{t}-n{i}" for i in range(NODES)]
            store = build_store(vecs, names, v)
            counts = np.array([len(d) for d in store.copies().values()])
            max_mean.append(counts.max() / counts.mean())
            min_mean.append(counts.min() / counts.mean())
            cv.append(counts.std() / counts.mean())
            if t == 0:
                first = counts.tolist()
            moved = store.add_node(f"t{t}-new")
            moved_counts.append(moved)
            fractions.append(moved / (N_DOCS * REPLICATION))
        print(f"| {v} | {statistics.mean(moved_counts):.0f} | {statistics.mean(fractions):.3f} | "
              f"{min(fractions):.3f} | {max(fractions):.3f} | {ideal:.3f} |")
        balance_rows.append((v, first, statistics.mean(max_mean), statistics.mean(min_mean), statistics.mean(cv)))
    print(f"\n## 2. Balance: documents (copies) per node on the {NODES}-node ring "
          f"(ideal = {N_DOCS * REPLICATION // NODES} per node)\n")
    print("| vnodes | counts, ring 0 | max/mean (avg of 5 rings) | min/mean | std/mean |")
    print("|---:|:---|---:|---:|---:|")
    for v, first, mx, mn, c in balance_rows:
        print(f"| {v} | {first} | {mx:.2f} | {mn:.2f} | {c:.3f} |")


def hnsw_experiment(vecs):
    print(f"\n## 3. Exact node search vs one HNSWIndex per node ({N_DOCS} docs, dim {DIM}, k=10, 100 queries)\n")
    names = [f"n{i}" for i in range(NODES)]
    store = build_store(vecs, names, 64)
    unit = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    queries = np.random.default_rng(1).normal(size=(100, DIM))

    t0 = time.time()
    indexes = {}
    for n, ids in store.copies().items():
        pos = [int(d[3:]) for d in ids]
        indexes[n] = (ids, unit[pos], HNSWIndex(DIM, M=12, ef_construction=80).build(unit[pos]))
    build_s = time.time() - t0

    exact = [[d for d, _ in store.search(q, 10)["results"]] for q in queries]
    exact_dist = store.search(queries[0], 10)["distances"]
    print("| method | recall@10 | distances per query | vs exact |")
    print("|:---|---:|---:|---:|")
    print(f"| exact on every node | 1.000 | {exact_dist} | 1.00x |")
    for ef in (10, 50):
        for ids, mat, index in indexes.values():
            index.distance_count = 0
        recalls = []
        for q, truth in zip(queries, exact):
            qn = q / np.linalg.norm(q)
            best = {}
            for ids, mat, index in indexes.values():
                for p in index.search(qn, 10, ef=ef):
                    best.setdefault(ids[p], float(mat[p] @ qn))
            top = [d for d, _ in sorted(best.items(), key=lambda t: (-t[1], t[0]))[:10]]
            recalls.append(len(set(top) & set(truth)) / 10)
        dist = sum(index.distance_count for _, _, index in indexes.values()) / len(queries)
        print(f"| HNSW per node, ef={ef} | {np.mean(recalls):.3f} | {dist:.0f} | {dist / exact_dist:.2f}x |")
    print(f"\n(index build time for the {NODES} node indexes: {build_s:.1f} s)")


if __name__ == "__main__":
    data = make_docs()
    movement_and_balance(data)
    hnsw_experiment(data)