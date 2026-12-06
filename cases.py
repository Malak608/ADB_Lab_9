"""Prints the observed outcome of the six required cases (used for results.md)."""
import numpy as np
from student import ShardedVectorStore, TransactionAborted, Unavailable

N = ["n1", "n2", "n3", "n4", "n5"]
D = 8
rng = np.random.default_rng(0)

print("CASE 1: placement of 5 docs, replication=3, before / after add_node('n6')")
s = ShardedVectorStore(N, D)
ids = [f"doc{i}" for i in range(5)]
for d in ids:
    s.upsert(d, rng.normal(size=D), d)
before = {d: s.placement(d) for d in ids}
moved = s.add_node("n6")
for d in ids:
    print(f"  {d}: {before[d]} -> {s.placement(d)}")
print("  copies written by add_node:", moved)

print("CASE 2: search with one node down / all replicas of doc0 down")
s = ShardedVectorStore(N, D)
docs = {f"doc{i}": v for i, v in enumerate(rng.normal(size=(60, D)))}
for d, v in docs.items():
    s.upsert(d, v, d)
s.fail("n3")
a = s.search(docs["doc0"], 3)
print("  one down:", a["complete"], a["nodes_asked"], a["distances"], [d for d, _ in a["results"]])
s = ShardedVectorStore(N, D)
for d, v in docs.items():
    s.upsert(d, v, d)
for n in s.placement("doc0"):
    s.fail(n)
a = s.search(docs["doc0"], 3)
print("  replicas of doc0 down:", s.placement("doc0"), a["complete"], a["nodes_asked"], a["distances"],
      "doc0 in results:", "doc0" in [d for d, _ in a["results"]])
try:
    s.get("doc0")
except Unavailable as e:
    print("  get(doc0) ->", type(e).__name__)

print("CASE 3: write while a replica is down, then recover")
s = ShardedVectorStore(N, D)
s.upsert("doc", np.ones(D), "v1")
p = s.placement("doc"); down = p[0]
s.fail(down)
w = s.upsert("doc", np.arange(1, D + 1), "v2")
print("  placement", p, "down", down, "written to", w, "get ->", s.get("doc"))
s.fail(p[1]); s.fail(p[2]); s.recover(down)
print("  only the down node (stale) is live -> get ->", s.get("doc"), "(before repair)")
s.recover(p[1]); s.recover(p[2])
s.fail(down)
print("  (second run) after recover of the others, newest copy still reachable:", s.get("doc"))
s = ShardedVectorStore(N, D)
s.upsert("doc", np.ones(D), "v1"); s.fail(down); s.upsert("doc", np.arange(1, D + 1), "v2")
print("  recover count:", s.recover(down))
for o in p:
    if o != down: s.fail(o)
print("  only repaired node live -> get ->", s.get("doc"))

print("CASE 4: write below quorum")
s = ShardedVectorStore(N, D)
p = s.placement("doc"); s.fail(p[0]); s.fail(p[1])
try:
    s.upsert("doc", np.ones(D), "x")
except Unavailable as e:
    print("  Unavailable:", e)
print("  copies anywhere:", sum(len(v) for v in s.copies().values()), " get ->", s.get("doc"))

print("CASE 5: batch aborts on a full node")
s = ShardedVectorStore(N, D, replication=2, write_quorum=1, capacity=3)
batch = [(f"d{i}", v, "") for i, v in enumerate(rng.normal(size=(12, D)))]
try:
    s.upsert_many(batch)
except TransactionAborted as e:
    print("  TransactionAborted:", e)
print("  copies after abort:", s.copies())

print("CASE 6: complete but stale")
for W in (1, 2):
    s = ShardedVectorStore(N, D, write_quorum=W)
    a_, b_, c_ = s.placement("doc")
    s.upsert("doc", np.ones(D), "old")
    if W == 1:
        s.fail(a_); s.fail(b_); s.upsert("doc", -np.ones(D), "new"); fresh = [c_]; stale = [a_, b_]
        s.fail(c_); s.recover(a_)
    else:
        s.fail(c_); s.upsert("doc", -np.ones(D), "new"); fresh = [a_, b_]; stale = [c_]
        s.fail(a_); s.fail(b_); s.recover(c_)
    r = s.search(np.ones(D), 1)
    print(f"  W={W}: complete={r['complete']} result={r['results'][0][0]} score={r['results'][0][1]:.3f} get={s.get('doc')}")