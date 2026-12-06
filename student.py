"""Practice 9: an in-memory sharded, replicated vector store.

Consistent-hash placement with replicas, a write quorum, scatter-gather cosine k-NN,
anti-entropy repair, and two-phase commit for batches.  Standard library + NumPy only.

Representation choices (also listed in results.md):
* every stored copy is a tuple (version, unit_vector, text); `version` comes from one
  store-wide counter that grows with every document written, so "newest" is a plain max;
* a node keeps `staged` writes between the two phases of 2PC (the PREPARED state);
* `_written` remembers every id ever stored (needed for `get -> None` vs `Unavailable`
  and for `search()["complete"]`).
"""

import bisect
import hashlib

import numpy as np


class Unavailable(Exception):
    """Not enough live replicas to accept a write, or none to serve a read."""


class TransactionAborted(Exception):
    """A batch was rolled back; none of its documents were written."""


def _stable_hash(text: str) -> int:
    """64-bit hash that is identical on every run and machine (unlike hash())."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


class _Node:
    __slots__ = ("name", "up", "docs", "staged")

    def __init__(self, name: str):
        self.name = name
        self.up = True
        self.docs: dict[str, tuple] = {}    # doc_id -> (version, unit vector, text)
        self.staged: dict[str, tuple] = {}  # 2PC: writes accepted in phase 1, applied in phase 2


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


class ShardedVectorStore:
    """Consistent-hash placement, replicas with a write quorum, scatter-gather k-NN, 2PC batches."""

    def __init__(self, nodes, dim: int, *, replication: int = 3, write_quorum: int = 2,
                 vnodes: int = 64, capacity: int | None = None):
        names = list(nodes)
        for n in names:
            if not isinstance(n, str) or not n:
                raise ValueError("node names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("node names must be distinct")
        if not _is_int(dim) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if not (_is_int(replication) and _is_int(write_quorum)):
            raise ValueError("replication and write_quorum must be integers")
        if not 1 <= write_quorum <= replication <= len(names):
            raise ValueError("need 1 <= write_quorum <= replication <= number of nodes")
        if not _is_int(vnodes) or vnodes < 1:
            raise ValueError("vnodes must be a positive integer")
        if capacity is not None and (not _is_int(capacity) or capacity < 0):
            raise ValueError("capacity must be None or a non-negative integer")
        self.dim = int(dim)
        self.replication = int(replication)
        self.write_quorum = int(write_quorum)
        self.vnodes = int(vnodes)
        self.capacity = capacity
        self._nodes: dict[str, _Node] = {n: _Node(n) for n in names}
        self._written: set[str] = set()
        self._clock = 0
        self._epoch = 0                     # bumped on every change; invalidates caches
        self._pcache: dict[str, list[str]] = {}
        self._scache = None
        self._build_ring()

    # ------------------------------------------------------------------ helpers
    def _build_ring(self) -> None:
        points = sorted((_stable_hash(f"{name}#{i}"), name)
                        for name in self._nodes for i in range(self.vnodes))
        self._hashes = [h for h, _ in points]
        self._owners = [n for _, n in points]
        self._pcache.clear()

    def _touch(self) -> None:
        self._epoch += 1

    def _node(self, name: str) -> _Node:
        if name not in self._nodes:
            raise KeyError(name)
        return self._nodes[name]

    @staticmethod
    def _check_id(doc_id) -> None:
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("document ids must be non-empty strings")

    def _check_vector(self, vector) -> np.ndarray:
        try:
            v = np.asarray(vector, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("vector must be numeric") from None
        if v.shape != (self.dim,):
            raise ValueError(f"vector must have exactly {self.dim} numbers")
        if not np.all(np.isfinite(v)):
            raise ValueError("vector must be finite")
        norm = float(np.linalg.norm(v))
        if norm == 0.0 or not np.isfinite(norm):
            raise ValueError("vector must not be all zeros")
        return v / norm

    def _newest_live(self, doc_id: str):
        best = None
        for node in self._nodes.values():
            if node.up:
                entry = node.docs.get(doc_id)
                if entry is not None and (best is None or entry[0] > best[0]):
                    best = entry
        return best

    # ---------------------------------------------------- membership and failures
    def placement(self, doc_id: str) -> list[str]:
        self._check_id(doc_id)
        cached = self._pcache.get(doc_id)
        if cached is None:
            i = bisect.bisect_left(self._hashes, _stable_hash(doc_id))
            chosen: list[str] = []
            size = len(self._hashes)
            while len(chosen) < self.replication:
                owner = self._owners[i % size]
                if owner not in chosen:
                    chosen.append(owner)
                i += 1
            self._pcache[doc_id] = cached = chosen
        return list(cached)

    def _rebalance(self) -> int:
        """Make every live node hold exactly the documents it should, at their newest version."""
        written = 0
        for doc_id in sorted(self._written):
            best = self._newest_live(doc_id)
            if best is None:
                continue
            place = self.placement(doc_id)
            for name in place:
                node = self._nodes[name]
                if node.up:
                    cur = node.docs.get(doc_id)
                    if cur is None or cur[0] < best[0]:
                        node.docs[doc_id] = best
                        written += 1
            if any(self._nodes[n].up and doc_id in self._nodes[n].docs for n in place):
                for name, node in self._nodes.items():
                    if node.up and name not in place:
                        node.docs.pop(doc_id, None)
        self._touch()
        return written

    def add_node(self, name: str) -> int:
        if not isinstance(name, str) or not name:
            raise ValueError("node names must be non-empty strings")
        if name in self._nodes:
            raise ValueError(f"node {name!r} already exists")
        self._nodes[name] = _Node(name)
        self._build_ring()
        return self._rebalance()

    def remove_node(self, name: str) -> int:
        self._node(name)
        if len(self._nodes) - 1 < self.replication:
            raise ValueError("removing this node would leave fewer nodes than the replication factor")
        # The node leaves the ring first but stays in the dict, so a live node can hand over
        # its copies during the rebalance. A down node cannot: its copies stay unreachable.
        leaving = self._nodes[name]
        self._nodes = {n: nd for n, nd in self._nodes.items() if n != name}
        self._build_ring()
        self._nodes[name] = leaving
        written = self._rebalance()
        del self._nodes[name]
        self._touch()
        return written

    def fail(self, name: str) -> None:
        self._node(name).up = False
        self._touch()

    def recover(self, name: str) -> int:
        node = self._node(name)
        node.up = True
        self._touch()
        repaired = 0
        for doc_id in sorted(self._written):
            place = self.placement(doc_id)
            if name not in place and doc_id not in node.docs:
                continue
            best = self._newest_live(doc_id)
            if best is None:
                continue
            for n in place:
                target = self._nodes[n]
                if target.up:
                    cur = target.docs.get(doc_id)
                    if cur is None or cur[0] < best[0]:
                        target.docs[doc_id] = best
                        repaired += 1
            if name not in place and doc_id in node.docs:
                # leftover from a membership change while this node was down: drop it, but only
                # if a live placement node holds at least this version (never lose the last copy)
                mine = node.docs[doc_id][0]
                if any(self._nodes[n].up and self._nodes[n].docs.get(doc_id, (-1,))[0] >= mine
                       for n in place):
                    del node.docs[doc_id]
        self._touch()
        return repaired

    def live_nodes(self) -> list[str]:
        return sorted(n for n, nd in self._nodes.items() if nd.up)

    # ------------------------------------------------------------------- data
    def upsert(self, doc_id: str, vector, text: str = "") -> list[str]:
        return self.upsert_many([(doc_id, vector, text)])[doc_id]

    def upsert_many(self, items) -> dict[str, list[str]]:
        # validate everything before touching any node
        prepared, seen = [], set()
        for item in items:
            try:
                doc_id, vector, text = item
            except (TypeError, ValueError):
                raise ValueError("each item must be a (doc_id, vector, text) tuple") from None
            self._check_id(doc_id)
            if doc_id in seen:
                raise ValueError(f"duplicate id {doc_id!r} in one batch")
            seen.add(doc_id)
            if not isinstance(text, str):
                raise ValueError("text must be a string")
            prepared.append((doc_id, self._check_vector(vector), text))
        if not prepared:
            return {}
        # write quorum for every document, before anything is sent
        plan: dict[str, list[str]] = {}
        for doc_id, _, _ in prepared:
            live = [n for n in self.placement(doc_id) if self._nodes[n].up]
            if len(live) < self.write_quorum:
                raise Unavailable(f"{doc_id!r}: only {len(live)} live replicas, "
                                  f"write quorum is {self.write_quorum}")
            plan[doc_id] = live
        entries = {d: (self._clock + i + 1, v, t) for i, (d, v, t) in enumerate(prepared)}
        shares: dict[str, list[str]] = {}
        for doc_id, _, _ in prepared:
            for n in plan[doc_id]:
                shares.setdefault(n, []).append(doc_id)
        # phase 1: every involved node votes; YES means the share is staged (PREPARED)
        votes = {}
        for n, docs in shares.items():
            node = self._nodes[n]
            new = sum(1 for d in docs if d not in node.docs)
            if self.capacity is not None and len(node.docs) + new > self.capacity:
                votes[n] = "NO"
            else:
                node.staged = {d: entries[d] for d in docs}
                votes[n] = "YES"
        if any(v == "NO" for v in votes.values()):
            for n in shares:
                self._nodes[n].staged = {}
            raise TransactionAborted("nodes voted NO: " + ", ".join(sorted(n for n, v in votes.items() if v == "NO")))
        # phase 2: every node applies its share
        self._clock += len(prepared)
        for n in shares:
            node = self._nodes[n]
            node.docs.update(node.staged)
            node.staged = {}
        self._written.update(plan)
        self._touch()
        return {d: list(nodes) for d, nodes in plan.items()}

    def get(self, doc_id: str):
        if not isinstance(doc_id, str) or doc_id not in self._written:
            return None
        best = None
        for n in self.placement(doc_id):
            node = self._nodes[n]
            entry = node.docs.get(doc_id) if node.up else None
            if entry is not None and (best is None or entry[0] > best[0]):
                best = entry
        if best is None:
            raise Unavailable(f"no live placement node holds {doc_id!r}")
        return best[2]

    def _search_state(self):
        if self._scache is not None and self._scache[0] == self._epoch:
            return self._scache[1]
        live = self.live_nodes()
        newest: dict[str, int] = {}
        for n in live:
            for d, e in self._nodes[n].docs.items():
                if newest.get(d, -1) < e[0]:
                    newest[d] = e[0]
        per, copies = [], 0
        for n in live:
            docs = self._nodes[n].docs
            ids = sorted(d for d, e in docs.items() if e[0] == newest[d])  # skip stale copies
            copies += len(ids)
            mat = np.array([docs[d][1] for d in ids]) if ids else np.empty((0, self.dim))
            per.append((ids, mat))
        state = (newest, per, copies, len(live))
        self._scache = (self._epoch, state)
        return state

    def search(self, query, k: int) -> dict:
        q = self._check_vector(query)
        if not _is_int(k) or k <= 0:
            raise ValueError("k must be a positive integer")
        k = int(k)
        newest, per, copies, asked = self._search_state()
        best: dict[str, float] = {}
        for ids, mat in per:                      # scatter: each live node answers its local top k
            if not ids:
                continue
            scores = mat @ q
            order = np.argsort(-scores, kind="stable")[:k]   # ids are sorted -> ties by doc_id
            for i in order:
                best.setdefault(ids[i], float(scores[i]))
        merged = sorted(best.items(), key=lambda t: (-t[1], t[0]))[:k]   # gather and merge
        return {
            "results": merged,
            "complete": all(d in newest for d in self._written),
            "nodes_asked": asked,
            "distances": copies,
        }

    def copies(self) -> dict[str, list[str]]:
        return {n: sorted(nd.docs) for n, nd in sorted(self._nodes.items())}