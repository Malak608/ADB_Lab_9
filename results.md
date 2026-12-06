<!-- # Practice 9 — Sharded, replicated vector store: results

All numbers below come from real runs (`python test_student.py`, `python test_extra.py`,
`python experiment.py`, `python cases.py`). Python 3.12, NumPy 2.5.4.

## 1. Design and representation choices

* **Ring.** `vnodes` points per node at `blake2b(f"{node}#{i}")` (64 bit). `placement(doc)` hashes the id,
  `bisect_left`s into the sorted points and walks clockwise collecting *distinct* node names
  until `replication` are found. It never looks at which nodes are up. Results are cached per id and
  the cache is cleared whenever the ring changes.
* **Copies.** A node stores `doc_id -> (version, unit_vector, text)`. `version` is one store-wide counter
  that grows with every document written, so "newest" is simply the largest version.
  The store keeps `_written` (every id ever stored) to tell `get -> None` (never written) from
  `Unavailable` (written, no live holder) and to compute `complete`.
* **2PC.** Phase 1: each involved node votes; YES means its share is *staged* (`node.staged`), NO if
  `len(docs) + (new ids) > capacity` (replacing an existing id does not count). Any NO clears every staged
  share and raises `TransactionAborted`. Phase 2: each node moves `staged` into `docs`.
  `upsert` = one-item `upsert_many`.
* **Search.** The coordinator first collects the newest live version of each id (a cheap metadata
  exchange), then each live node ranks only the copies that are the newest live version, takes its local
  top-k (ties by id), and the coordinator merges by `(-score, doc_id)`. `distances` counts the copies that are
  actually compared with the query: on each live node, the copies that are the newest live version of their
  document (stale copies are skipped, so they are not counted).
* **Membership.** `add_node` / `remove_node` rebuild the ring and run `_rebalance`, which only involves
  *live* nodes: copy the newest live version to every live placement node that lacks it, then delete copies
  from live non-placement nodes (only if some live placement node holds the document).
  A node that is down during a membership change is not touched; `recover` repairs it later,
  including dropping its leftover non-placement copies (never the last copy).

## 2. The six required cases (observed)

| # | Case | Observed outcome |
|---|---|---|
| 1 | 5 docs, `replication=3`, then `add_node("n6")` | doc0 `[n1,n5,n4]`, doc1 `[n2,n3,n5]`, doc2 `[n5,n1,n2]`, doc3 `[n4,n2,n5]`, doc4 `[n1,n5,n4]`. After adding n6 only doc3 changed: `[n6,n4,n2]` (n6 became primary, n5 dropped it). `add_node` returned 1 copy written. The other four placements are unchanged: consistent hashing moves only what the new node takes over. |
| 2 | Search with a node down / all replicas of a doc down | 60 docs, n3 down: `complete=True`, `nodes_asked=4`, `distances=149`, results identical to exact search. All replicas of doc0 (`n1,n5,n4`) down: `complete=False`, `nodes_asked=2`, doc0 missing from results, `get("doc0")` raises `Unavailable`. |
| 3 | Write with a replica down, then `recover` | Placement `[n1,n4,n5]`, n1 down, v2 written to `[n4,n5]`. `get` returns **v2** while n1 is down. `recover("n1")` repaired **1** copy; with n4 and n5 then failed, `get` returns **v2** from n1 (before repair n1 held v1). If instead n1 comes back while n4/n5 are still down, `get` returns the old **v1** and `recover` repairs 0 copies (see case 6). |
| 4 | Write below quorum | n1 and n4 down: `Unavailable: 'doc': only 1 live replicas, write quorum is 2`. No copy exists anywhere (`copies()` total 0), `get("doc")` is `None`. |
| 5 | Batch aborts on a full node | `replication=2, write_quorum=1, capacity=3`, 12 docs: `TransactionAborted: nodes voted NO: n1, n2, n5`. `copies()` afterwards is `{n1: [], ..., n5: []}`: even nodes that voted YES kept nothing. |
| 6 | Complete but stale | See section 4: `complete=True`, the result is the old vector (score 1.000 for the *old* direction) and `get` returns `"old"`. |

Why the quorum rule exists (case 4): if a write reached fewer than `W` replicas, a single further failure
could leave the only copy of the new version unreachable while other replicas still serve the old one.
Requiring `W` live replicas bounds how many copies can be missing the newest version
(at most `N - W`), and `W > N/2` makes two conflicting writes impossible to commit on disjoint sets of replicas.
The write is rejected *before* anything is written, so a failed write leaves no partial state.

## 3. Experiment (2,000 random documents, dim 32, replication 3)

Run: `python experiment.py` (fixed seeds; output in `experiment_output.txt`).

**Adding a 6th node to a 5-node ring.** Ideal = 1/6 of the 6,000 copies. Mean over 5 differently named rings.

| vnodes | copies moved (mean) | fraction moved: mean | min | max | ideal |
|---:|---:|---:|---:|---:|---:|
| 1 | 996 | 0.166 | 0.085 | 0.255 | 0.167 |
| 16 | 1011 | 0.168 | 0.142 | 0.194 | 0.167 |
| 128 | 999 | 0.167 | 0.149 | 0.180 | 0.167 |

**Balance** (copies per node, ideal 1200).

| vnodes | counts, ring 0 | max/mean (avg of 5 rings) | min/mean | std/mean |
|---:|:---|---:|---:|---:|
| 1 | [1242, 705, 777, 1862, 1414] | 1.45 | 0.47 | 0.413 |
| 16 | [1273, 1107, 1181, 1351, 1088] | 1.15 | 0.83 | 0.115 |
| 128 | [1179, 1158, 1284, 1188, 1191] | 1.05 | 0.95 | 0.036 |

**Per-node HNSW vs exact** (one `HNSWIndex(M=12, ef_construction=80)` per node, 100 queries, k=10, recall against my exact `search`).

| method | recall@10 | distances per query | vs exact |
|:---|---:|---:|---:|
| exact on every node | 1.000 | 6000 | 1.00x |
| HNSW per node, ef=10 | 0.968 | 1134 | 0.19x |
| HNSW per node, ef=50 | 1.000 | 2958 | 0.49x |

**Interpretation.**
* On average the moved fraction is close to the ideal 1/6 for every `vnodes`: consistent hashing is already
  "minimal movement" in expectation (vs. almost everything with `hash mod N`). What `vnodes` changes is the *variance*:
  with 1 point per node a single ring moved between 8.5% and 25.5%, with 128 only 14.9% to 18.0%.
* Balance improves the same way: with 1 vnode the biggest node holds 1.45x the mean and the smallest 0.47x;
  with 128 the spread is about +-5%. More vnodes cost ring memory and slightly slower ring rebuilds, which was not noticeable here.
* HNSW cuts the work per query to 19% (ef=10) or 49% (ef=50) of brute force. With ef=10 recall is 0.968; with ef=50 it reaches 1.000 on this data.
  The caveats: each node's index holds only about 1,200 vectors, so the saving is modest at this size (HNSW wins more as the data grows),
  random Gaussian vectors are a mild test (real embeddings are clustered), and the Python HNSW is slow per distance, so distance counts, not seconds, are the fair measure.
  Because every document has 3 copies, a document missed by one node's index is often found on another replica, which can raise the merged recall above single-index recall.

## 4. CAP analysis

A "partition" is modelled as nodes marked down; the single coordinator sees only the live side.

* **Reads favour availability.** `search` always answers from whatever live nodes exist. If every document still has a live copy it is `complete`;
  otherwise it returns a partial answer and says so (`complete=False`). `get` raises `Unavailable` only when no live placement node holds the id.
  The price is consistency: nothing checks that the live copies are the newest ones.
* **Writes favour consistency (as far as the quorum goes).** A write needs `write_quorum` live placement nodes, otherwise `Unavailable` and nothing is written (CP behaviour for that write).
  Batches additionally need every involved node to vote YES, so a single full node blocks the whole batch.
* **Moving `write_quorum`.** `W = 1`: writes succeed while any single replica is live (most available), but a write can exist on one node only,
  so later reads can miss it. `W = N`: every replica has every acknowledged write, but one failed replica blocks all writes to its documents.
  `W = 2` of `N = 3` tolerates one failed replica and, with a read quorum `R = 2`, would give consistent reads.
* **Stale but complete (case 6).** Sequence with `replication=3, write_quorum=1`, placement `[a,b,c]`:
  1. `upsert("doc", v1, "old")` reaches a, b, c.
  2. `fail(a)`, `fail(b)`; `upsert("doc", v2, "new")` reaches only c (W=1 is satisfied).
  3. `fail(c)`; `recover(a)`: anti-entropy can only copy from live nodes, and a is the only live holder, so a keeps v1.
  4. `search(v1, 1)` returns `complete=True`, doc scoring 1.000 against the *old* vector; `get` returns `"old"`.

  The same happens with `write_quorum=2`: write v2 to `[a,b]` while c is down, then fail a and b and recover c; c is the only live copy and holds v1
  (both runs are in `cases.py` and `test_extra.py`). `complete` only asserts "at least one live copy exists", i.e. an implicit read quorum `R = 1`.
  The rule `R + W > N` prevents it: every read set of size `R` must then overlap every write set of size `W` in at least one replica,
  which holds the newest version. With `N=3`, `W=2` you need `R=2` (read refuses or reports incomplete unless at least `N - W + 1 = 2` placement replicas of the document are live);
  with `W=1` you need `R=3`. My store does not enforce `R`, which is why it can return stale data while reporting `complete`.

## 5. Key invariants

1. `placement(id)` has `replication` distinct nodes and depends only on the ring (not on liveness).
2. After a successful `upsert_many`, every live placement node of each id holds that id at the newest version; at least `write_quorum` nodes did.
3. A failed write (`Unavailable`, `TransactionAborted`, `ValueError`) leaves every node unchanged (`staged` is cleared, nothing applied).
4. Versions only increase; repair and rebalance copy only newer over older, never the reverse.
5. With all nodes up, after `add_node`, `remove_node` or `recover`, every node holds exactly the documents whose placement includes it, at their newest version.
6. Every copy is a unit vector; `search` equals exact cosine search over the newest live versions when `complete` is true.
7. `recover` and `_rebalance` never delete the last live copy of a document.

## 6. Known simplifications

* One process, no threads, no network, no persistence, no deletes, no hinted handoff (as the assignment says); a "partition" is just `fail`.
* Version numbers come from one global counter, which a real system would replace by vector clocks or timestamps.
* `remove_node` of a node that is down cannot hand over its copies (they are unreachable); documents that existed only there are lost.
* `add_node`/`remove_node` while another node is down leave that node untouched until `recover` (tested in `test_extra.py`).
* `search` first compares versions across all live nodes (cheap metadata); real systems send version digests or do read repair.
* `capacity` counts documents per node, not bytes.
* The experiment uses `vector_search.HNSWIndex` unchanged (it is built from a node's documents when the experiment runs, so it is not updated by later writes).

## 7. Evidence from test runs

* `python test_student.py`: `Ran 17 tests ... OK`.
* `python test_extra.py`: `Ran 8 tests ... OK`. They cover: two failures in a row with recovery of both nodes (versions v1, v2, v3 and repair counts 1 and 1);
  the stale-but-complete search; capacity edge cases (replacing a document on a full node is accepted, a new one aborts, and an abort rolls back other nodes' shares);
  `add_node` while a node is down followed by `recover` (placement invariant restored); `remove_node` of a failed node; empty store / `k` larger than data;
  and ties broken by `doc_id`.
* `python experiment.py` finished in about 5.5 s; tables above are copied from `experiment_output.txt`. -->

# Practice 9 — Sharded, replicated vector store: results

All numbers below come from real runs (`python test_student.py`, `python test_extra.py`,
`python experiment.py`, `python cases.py`).

## 1. Design and representation choices

* **Ring.** `vnodes` points per node at `blake2b(f"{node}#{i}")` (64 bit). `placement(doc)` hashes the id,
  `bisect_left`s into the sorted points and walks clockwise collecting *distinct* node names
  until `replication` are found. It never looks at which nodes are up. Results are cached per id and
  the cache is cleared whenever the ring changes.
* **Copies.** A node stores `doc_id -> (version, unit_vector, text)`. `version` is one store-wide counter
  that grows with every document written, so "newest" is simply the largest version.
  The store keeps `_written` (every id ever stored) to tell `get -> None` (never written) from
  `Unavailable` (written, no live holder) and to compute `complete`.
* **2PC.** Phase 1: each involved node votes; YES means its share is *staged* (`node.staged`), NO if
  `len(docs) + (new ids) > capacity` (replacing an existing id does not count). Any NO clears every staged
  share and raises `TransactionAborted`. Phase 2: each node moves `staged` into `docs`.
  `upsert` = one-item `upsert_many`.
* **Search.** The coordinator first collects the newest live version of each id (a cheap metadata
  exchange), then each live node ranks only the copies that are the newest live version, takes its local
  top-k (ties by id), and the coordinator merges by `(-score, doc_id)`. `distances` counts the copies that are
  actually compared with the query: on each live node, the copies that are the newest live version of their
  document (stale copies are skipped, so they are not counted).
* **Membership.** `add_node` / `remove_node` rebuild the ring and run `_rebalance`, which only involves
  *live* nodes: copy the newest live version to every live placement node that lacks it, then delete copies
  from live non-placement nodes (only if some live placement node holds the document).
  A node that is down during a membership change is not touched; `recover` repairs it later,
  including dropping its leftover non-placement copies (never the last copy).

## 2. The six required cases (observed)

| # | Case | Observed outcome |
|---|---|---|
| 1 | 5 docs, `replication=3`, then `add_node("n6")` | doc0 `[n1,n5,n4]`, doc1 `[n2,n3,n5]`, doc2 `[n5,n1,n2]`, doc3 `[n4,n2,n5]`, doc4 `[n1,n5,n4]`. After adding n6 only doc3 changed: `[n6,n4,n2]` (n6 became primary, n5 dropped it). `add_node` returned 1 copy written. The other four placements are unchanged: consistent hashing moves only what the new node takes over. |
| 2 | Search with a node down / all replicas of a doc down | 60 docs, n3 down: `complete=True`, `nodes_asked=4`, `distances=149`, results identical to exact search. All replicas of doc0 (`n1,n5,n4`) down: `complete=False`, `nodes_asked=2`, doc0 missing from results, `get("doc0")` raises `Unavailable`. |
| 3 | Write with a replica down, then `recover` | Placement `[n1,n4,n5]`, n1 down, v2 written to `[n4,n5]`. `get` returns **v2** while n1 is down. `recover("n1")` repaired **1** copy; with n4 and n5 then failed, `get` returns **v2** from n1 (before repair n1 held v1). If instead n1 comes back while n4/n5 are still down, `get` returns the old **v1** and `recover` repairs 0 copies (see case 6). |
| 4 | Write below quorum | n1 and n4 down: `Unavailable: 'doc': only 1 live replicas, write quorum is 2`. No copy exists anywhere (`copies()` total 0), `get("doc")` is `None`. |
| 5 | Batch aborts on a full node | `replication=2, write_quorum=1, capacity=3`, 12 docs: `TransactionAborted: nodes voted NO: n1, n2, n5`. `copies()` afterwards is `{n1: [], ..., n5: []}`: even nodes that voted YES kept nothing. |
| 6 | Complete but stale | See section 4: `complete=True`, the result is the old vector (score 1.000 for the *old* direction) and `get` returns `"old"`. |

Why the quorum rule exists (case 4): if a write reached fewer than `W` replicas, a single further failure
could leave the only copy of the new version unreachable while other replicas still serve the old one.
Requiring `W` live replicas bounds how many copies can be missing the newest version
(at most `N - W`), and `W > N/2` makes two conflicting writes impossible to commit on disjoint sets of replicas.
The write is rejected *before* anything is written, so a failed write leaves no partial state.

## 3. Experiment (2,000 random documents, dim 32, replication 3)

Run: `python experiment.py` (fixed seeds; output in `experiment.md`).

**Adding a 6th node to a 5-node ring.** Ideal = 1/6 of the 6,000 copies. Mean over 5 differently named rings.

| vnodes | copies moved (mean) | fraction moved: mean | min | max | ideal |
|---:|---:|---:|---:|---:|---:|
| 1 | 996 | 0.166 | 0.085 | 0.255 | 0.167 |
| 16 | 1011 | 0.168 | 0.142 | 0.194 | 0.167 |
| 128 | 999 | 0.167 | 0.149 | 0.180 | 0.167 |

**Balance** (copies per node, ideal 1200).

| vnodes | counts, ring 0 | max/mean (avg of 5 rings) | min/mean | std/mean |
|---:|:---|---:|---:|---:|
| 1 | [1242, 705, 777, 1862, 1414] | 1.45 | 0.47 | 0.413 |
| 16 | [1273, 1107, 1181, 1351, 1088] | 1.15 | 0.83 | 0.115 |
| 128 | [1179, 1158, 1284, 1188, 1191] | 1.05 | 0.95 | 0.036 |

**Per-node HNSW vs exact** (one `HNSWIndex(M=12, ef_construction=80)` per node, 100 queries, k=10, recall against my exact `search`).

| method | recall@10 | distances per query | vs exact |
|:---|---:|---:|---:|
| exact on every node | 1.000 | 6000 | 1.00x |
| HNSW per node, ef=10 | 0.968 | 1134 | 0.19x |
| HNSW per node, ef=50 | 1.000 | 2958 | 0.49x |

**Interpretation.**
* On average the moved fraction is close to the ideal 1/6 for every `vnodes`: consistent hashing is already
  "minimal movement" in expectation (vs. almost everything with `hash mod N`). What `vnodes` changes is the *variance*:
  with 1 point per node a single ring moved between 8.5% and 25.5%, with 128 only 14.9% to 18.0%.
* Balance improves the same way: with 1 vnode the biggest node holds 1.45x the mean and the smallest 0.47x;
  with 128 the spread is about +-5%. More vnodes cost ring memory and slightly slower ring rebuilds, which was not noticeable here.
* HNSW cuts the work per query to 19% (ef=10) or 49% (ef=50) of brute force. With ef=10 recall is 0.968; with ef=50 it reaches 1.000 on this data.
  The caveats: each node's index holds only about 1,200 vectors, so the saving is modest at this size (HNSW wins more as the data grows),
  random Gaussian vectors are a mild test (real embeddings are clustered), and the Python HNSW is slow per distance, so distance counts, not seconds, are the fair measure.
  Because every document has 3 copies, a document missed by one node's index is often found on another replica, which can raise the merged recall above single-index recall.

## 4. CAP analysis

A "partition" is modelled as nodes marked down; the single coordinator sees only the live side.

* **Reads favour availability.** `search` always answers from whatever live nodes exist. If every document still has a live copy it is `complete`;
  otherwise it returns a partial answer and says so (`complete=False`). `get` raises `Unavailable` only when no live placement node holds the id.
  The price is consistency: nothing checks that the live copies are the newest ones.
* **Writes favour consistency (as far as the quorum goes).** A write needs `write_quorum` live placement nodes, otherwise `Unavailable` and nothing is written (CP behaviour for that write).
  Batches additionally need every involved node to vote YES, so a single full node blocks the whole batch.
* **Moving `write_quorum`.** `W = 1`: writes succeed while any single replica is live (most available), but a write can exist on one node only,
  so later reads can miss it. `W = N`: every replica has every acknowledged write, but one failed replica blocks all writes to its documents.
  `W = 2` of `N = 3` tolerates one failed replica and, with a read quorum `R = 2`, would give consistent reads.
* **Stale but complete (case 6).** Sequence with `replication=3, write_quorum=1`, placement `[a,b,c]`:
  1. `upsert("doc", v1, "old")` reaches a, b, c.
  2. `fail(a)`, `fail(b)`; `upsert("doc", v2, "new")` reaches only c (W=1 is satisfied).
  3. `fail(c)`; `recover(a)`: anti-entropy can only copy from live nodes, and a is the only live holder, so a keeps v1.
  4. `search(v1, 1)` returns `complete=True`, doc scoring 1.000 against the *old* vector; `get` returns `"old"`.

  The same happens with `write_quorum=2`: write v2 to `[a,b]` while c is down, then fail a and b and recover c; c is the only live copy and holds v1
  (both runs are in `cases.py` and `test_extra.py`). `complete` only asserts "at least one live copy exists", i.e. an implicit read quorum `R = 1`.
  The rule `R + W > N` prevents it: every read set of size `R` must then overlap every write set of size `W` in at least one replica,
  which holds the newest version. With `N=3`, `W=2` you need `R=2` (read refuses or reports incomplete unless at least `N - W + 1 = 2` placement replicas of the document are live);
  with `W=1` you need `R=3`. My store does not enforce `R`, which is why it can return stale data while reporting `complete`.

## 5. Key invariants

1. `placement(id)` has `replication` distinct nodes and depends only on the ring (not on liveness).
2. After a successful `upsert_many`, every live placement node of each id holds that id at the newest version; at least `write_quorum` nodes did.
3. A failed write (`Unavailable`, `TransactionAborted`, `ValueError`) leaves every node unchanged (`staged` is cleared, nothing applied).
4. Versions only increase; repair and rebalance copy only newer over older, never the reverse.
5. With all nodes up, after `add_node`, `remove_node` or `recover`, every node holds exactly the documents whose placement includes it, at their newest version.
6. Every copy is a unit vector; `search` equals exact cosine search over the newest live versions when `complete` is true.
7. `recover` and `_rebalance` never delete the last live copy of a document.

## 6. Known simplifications

* One process, no threads, no network, no persistence, no deletes, no hinted handoff (as the assignment says); a "partition" is just `fail`.
* Version numbers come from one global counter, which a real system would replace by vector clocks or timestamps.
* `remove_node` of a node that is down cannot hand over its copies (they are unreachable); documents that existed only there are lost.
* `add_node`/`remove_node` while another node is down leave that node untouched until `recover` (tested in `test_extra.py`).
* `search` first compares versions across all live nodes (cheap metadata); real systems send version digests or do read repair.
* `capacity` counts documents per node, not bytes.
* The experiment uses `vector_search.HNSWIndex` unchanged (it is built from a node's documents when the experiment runs, so it is not updated by later writes).

## 7. Evidence from test runs

* `python test_student.py`: `Ran 17 tests ... OK`.
* `python test_extra.py`: `Ran 8 tests ... OK`. They cover: two failures in a row with recovery of both nodes (versions v1, v2, v3 and repair counts 1 and 1);
  the stale-but-complete search; capacity edge cases (replacing a document on a full node is accepted, a new one aborts, and an abort rolls back other nodes' shares);
  `add_node` while a node is down followed by `recover` (placement invariant restored); `remove_node` of a failed node; empty store / `k` larger than data;
  and ties broken by `doc_id`.
* `python experiment.py`: the tables above are copied from its printed output (saved in `experiment.md`). Only the HNSW index build time depends on the machine.