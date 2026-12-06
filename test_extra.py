"""Original tests for Practice 9 (in addition to test_student.py)."""

import unittest

import numpy as np

from student import ShardedVectorStore, TransactionAborted, Unavailable

NODES = ["n1", "n2", "n3", "n4", "n5"]
DIM = 8


def vectors(count, seed=0):
    return np.random.default_rng(seed).normal(size=(count, DIM))


class TwoFailuresInARow(unittest.TestCase):
    def test_two_nodes_fail_one_after_another_and_both_are_repaired(self):
        store = ShardedVectorStore(NODES, DIM, write_quorum=1)
        a, b, c = store.placement("doc")
        store.upsert("doc", np.ones(DIM), "v1")
        store.fail(a)
        self.assertEqual(sorted(store.upsert("doc", 2 * np.ones(DIM), "v2")), sorted([b, c]))
        store.fail(b)                                          # second failure, right after the first
        self.assertEqual(store.upsert("doc", 3 * np.ones(DIM), "v3"), [c])
        store.fail(c)
        with self.assertRaises(Unavailable):
            store.upsert("doc", np.ones(DIM), "v4")           # nobody is live: even quorum 1 fails
        store.recover(c)
        self.assertEqual(store.recover(a), 1)                  # a was two versions behind
        self.assertEqual(store.recover(b), 1)                  # b was one version behind
        store.fail(c)
        self.assertEqual(store.get("doc"), "v3")
        self.assertEqual(store.recover(c), 0)


class StaleButComplete(unittest.TestCase):
    def test_search_can_be_complete_and_still_return_an_old_version(self):
        store = ShardedVectorStore(NODES, DIM, write_quorum=1)
        a, b, c = store.placement("doc")
        v1, v2 = np.ones(DIM), -np.ones(DIM)
        store.upsert("doc", v1, "old")
        store.fail(a)
        store.fail(b)
        store.upsert("doc", v2, "new")                         # accepted by c alone (W = 1)
        store.fail(c)
        store.recover(a)                                       # a returns while c, the only fresh copy, is down
        answer = store.search(v1, 1)
        self.assertTrue(answer["complete"])                    # a live copy exists...
        self.assertEqual(answer["results"][0][0], "doc")
        self.assertAlmostEqual(answer["results"][0][1], 1.0, places=6)   # ...but it is the OLD vector
        self.assertEqual(store.get("doc"), "old")


class CapacityEdgeCases(unittest.TestCase):
    def test_replacing_a_document_on_a_full_node_is_allowed_but_a_new_one_is_not(self):
        store = ShardedVectorStore(["a", "b", "c"], DIM, replication=1, write_quorum=1, capacity=1)
        store.upsert("x", np.ones(DIM), "x1")
        node = store.placement("x")[0]
        store.upsert("x", -np.ones(DIM), "x2")                 # replace: still 1 document on the node
        self.assertEqual(store.get("x"), "x2")
        y = next(f"y{i}" for i in range(1000) if store.placement(f"y{i}") == [node])
        with self.assertRaises(TransactionAborted):
            store.upsert(y, np.ones(DIM), "no room")
        self.assertEqual(store.copies()[node], ["x"])
        self.assertIsNone(store.get(y))

    def test_one_full_node_aborts_the_whole_batch_even_for_other_nodes(self):
        store = ShardedVectorStore(["a", "b", "c"], DIM, replication=1, write_quorum=1, capacity=1)
        store.upsert("x", np.ones(DIM), "x")
        full = store.placement("x")[0]
        others = [n for n in "abc" if n != full]
        y = next(f"y{i}" for i in range(1000) if store.placement(f"y{i}") == [full])
        z = next(f"z{i}" for i in range(1000) if store.placement(f"z{i}") == [others[0]])
        with self.assertRaises(TransactionAborted):
            store.upsert_many([(z, np.ones(DIM), ""), (y, np.ones(DIM), "")])
        self.assertEqual(store.copies()[others[0]], [])        # z, which fitted, was rolled back too


class MembershipWhileDown(unittest.TestCase):
    def test_add_node_while_a_node_is_down_then_recover_restores_placement(self):
        store = ShardedVectorStore(NODES, DIM)
        for i, v in enumerate(vectors(200, seed=5)):
            store.upsert(f"doc{i}", v, str(i))
        store.fail("n2")
        store.add_node("n6")
        store.recover("n2")
        for node, docs in store.copies().items():
            expected = sorted(f"doc{i}" for i in range(200) if node in store.placement(f"doc{i}"))
            self.assertEqual(docs, expected, node)
        self.assertTrue(store.search(vectors(1, seed=6)[0], 5)["complete"])

    def test_remove_a_failed_node_keeps_documents_that_have_other_replicas(self):
        store = ShardedVectorStore(NODES, DIM)
        for i, v in enumerate(vectors(100, seed=7)):
            store.upsert(f"doc{i}", v, str(i))
        store.fail("n4")
        store.remove_node("n4")
        self.assertTrue(store.search(vectors(1, seed=8)[0], 5)["complete"])
        self.assertTrue(all(store.get(f"doc{i}") == str(i) for i in range(100)))
        with self.assertRaises(KeyError):
            store.remove_node("n4")


class SearchEdgeCases(unittest.TestCase):
    def test_empty_store_and_k_larger_than_the_data(self):
        store = ShardedVectorStore(NODES, DIM)
        empty = store.search(np.ones(DIM), 5)
        self.assertEqual(empty["results"], [])
        self.assertTrue(empty["complete"])
        self.assertEqual(empty["distances"], 0)
        for i, v in enumerate(vectors(4, seed=1)):
            store.upsert(f"d{i}", v)
        self.assertEqual(len(store.search(np.ones(DIM), 50)["results"]), 4)

    def test_equal_scores_are_broken_by_doc_id(self):
        store = ShardedVectorStore(NODES, DIM)
        for name in ("b", "c", "a"):
            store.upsert(name, 5 * np.ones(DIM), name)          # identical direction -> identical score
        ids = [d for d, _ in store.search(np.ones(DIM), 3)["results"]]
        self.assertEqual(ids, ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main(verbosity=2)