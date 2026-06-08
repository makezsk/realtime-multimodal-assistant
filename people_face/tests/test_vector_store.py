import tempfile
import unittest
from pathlib import Path

import numpy as np

from face_system.models import EmbeddingRecord
from face_system.vector_store import FaissVectorStore


def make_record(record_id, user_id, user_name, values):
    return EmbeddingRecord(
        id=record_id,
        user_id=user_id,
        user_name=user_name,
        embedding=np.asarray(values, dtype=np.float32),
        image_path=f"{user_name}.jpg",
    )


class FaissVectorStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_returns_best_cosine_match(self):
        store = FaissVectorStore(self.tmp_path / "faiss.index", self.tmp_path / "embeddings.pkl")
        alice = make_record(1, 10, "Alice", [1.0] + [0.0] * 511)
        bob = make_record(2, 11, "Bob", [0.0, 1.0] + [0.0] * 510)

        store.rebuild([alice, bob])
        match = store.search(np.asarray([0.9, 0.1] + [0.0] * 510, dtype=np.float32), threshold=0.5)

        self.assertIsNotNone(match)
        self.assertEqual(match.user_name, "Alice")
        self.assertGreater(match.score, 0.9)

    def test_search_returns_none_below_threshold(self):
        store = FaissVectorStore(self.tmp_path / "faiss.index", self.tmp_path / "embeddings.pkl")
        alice = make_record(1, 10, "Alice", [1.0] + [0.0] * 511)

        store.rebuild([alice])
        match = store.search(np.asarray([0.0, 1.0] + [0.0] * 510, dtype=np.float32), threshold=0.5)

        self.assertIsNone(match)

    def test_rebuild_saves_and_loads_index_metadata(self):
        index_path = self.tmp_path / "faiss.index"
        metadata_path = self.tmp_path / "embeddings.pkl"
        store = FaissVectorStore(index_path, metadata_path)
        alice = make_record(1, 10, "Alice", [1.0] + [0.0] * 511)
        store.rebuild([alice])

        loaded = FaissVectorStore(index_path, metadata_path)
        loaded.load()
        match = loaded.search(np.asarray([1.0] + [0.0] * 511, dtype=np.float32), threshold=0.5)

        self.assertIsNotNone(match)
        self.assertEqual(match.embedding_id, 1)


if __name__ == "__main__":
    unittest.main()
