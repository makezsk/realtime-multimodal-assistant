import tempfile
import unittest
from pathlib import Path

import numpy as np

from face_system.database import SQLiteFaceDatabase


class SQLiteFaceDatabaseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_upsert_user_reuses_existing_user_id(self):
        db = SQLiteFaceDatabase(self.tmp_path / "faces.sqlite3")

        first_id = db.upsert_user("Alice")
        second_id = db.upsert_user("Alice")

        self.assertEqual(second_id, first_id)
        self.assertEqual(db.list_users()[0].name, "Alice")

    def test_add_embedding_persists_512_float_vector(self):
        db = SQLiteFaceDatabase(self.tmp_path / "faces.sqlite3")
        user_id = db.upsert_user("Bob")
        embedding = np.ones(512, dtype=np.float32)

        embedding_id = db.add_embedding(user_id, embedding, "bob.jpg")
        records = db.list_embeddings()

        self.assertEqual(records[0].id, embedding_id)
        self.assertEqual(records[0].user_id, user_id)
        self.assertEqual(records[0].user_name, "Bob")
        self.assertEqual(records[0].image_path, "bob.jpg")
        self.assertEqual(records[0].embedding.shape, (512,))
        self.assertEqual(records[0].embedding.dtype, np.float32)

    def test_replace_user_embeddings_removes_old_vectors(self):
        db = SQLiteFaceDatabase(self.tmp_path / "faces.sqlite3")
        user_id = db.upsert_user("Carol")
        db.add_embedding(user_id, np.ones(512, dtype=np.float32), "old.jpg")
        new_vector = np.asarray([0.0, 1.0] + [0.0] * 510, dtype=np.float32)

        db.replace_user_embeddings(user_id, [(new_vector, "new.jpg")])
        records = db.list_embeddings()

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].image_path, "new.jpg")
        self.assertTrue(np.allclose(records[0].embedding, new_vector))

    def test_delete_user_removes_user_and_embeddings(self):
        db = SQLiteFaceDatabase(self.tmp_path / "faces.sqlite3")
        user_id = db.upsert_user("Dave")
        db.add_embedding(user_id, np.ones(512, dtype=np.float32), "dave.jpg")

        deleted = db.delete_user("Dave")

        self.assertTrue(deleted)
        self.assertEqual(db.list_users(), [])
        self.assertEqual(db.list_embeddings(), [])


if __name__ == "__main__":
    unittest.main()
