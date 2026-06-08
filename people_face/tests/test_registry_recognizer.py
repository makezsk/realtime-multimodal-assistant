import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from face_system.database import SQLiteFaceDatabase
from face_system.models import DetectedFace
from face_system.recognizer import FaceRecognizer
from face_system.registry import FaceRegistry
from face_system.vector_store import FaissVectorStore


class FakeFaceEngine:
    def __init__(self, faces):
        self.faces = faces

    def extract_faces(self, image):
        return self.faces


class SequentialFakeFaceEngine:
    def __init__(self, face_batches):
        self.face_batches = list(face_batches)
        self.calls = 0

    def extract_faces(self, image):
        self.calls += 1
        if self.face_batches:
            return self.face_batches.pop(0)
        return []


def face(name_vector, bbox=(1, 2, 30, 40), score=0.99):
    return DetectedFace(
        bbox=bbox,
        embedding=np.asarray(name_vector, dtype=np.float32),
        det_score=score,
        landmarks=None,
    )


def make_system(tmp_path, engine):
    db = SQLiteFaceDatabase(tmp_path / "faces.sqlite3")
    store = FaissVectorStore(tmp_path / "faiss.index", tmp_path / "embeddings.pkl")
    return db, store, FaceRegistry(engine, db, store), FaceRecognizer(engine, store, threshold=0.45)


class RegistryRecognizerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_register_images_adds_embeddings_and_rebuilds_index(self):
        image_path = self.tmp_path / "alice.jpg"
        cv2.imwrite(str(image_path), np.zeros((20, 20, 3), dtype=np.uint8))
        engine = FakeFaceEngine([face([1.0] + [0.0] * 511)])
        db, store, registry, _ = make_system(self.tmp_path, engine)

        result = registry.register_images("Alice", [image_path])
        match = store.search(np.asarray([1.0] + [0.0] * 511, dtype=np.float32), threshold=0.5)

        self.assertEqual(result.user_name, "Alice")
        self.assertEqual(result.added_count, 1)
        self.assertEqual(db.list_users()[0].name, "Alice")
        self.assertIsNotNone(match)
        self.assertEqual(match.user_name, "Alice")

    def test_register_retries_with_padding_when_tight_crop_has_no_face(self):
        image_path = self.tmp_path / "alice.jpg"
        cv2.imwrite(str(image_path), np.zeros((20, 20, 3), dtype=np.uint8))
        engine = SequentialFakeFaceEngine([[], [face([1.0] + [0.0] * 511)]])
        db, store, registry, _ = make_system(self.tmp_path, engine)

        result = registry.register_images("Alice", [image_path])
        match = store.search(np.asarray([1.0] + [0.0] * 511, dtype=np.float32), threshold=0.5)

        self.assertEqual(result.added_count, 1)
        self.assertEqual(engine.calls, 2)
        self.assertEqual(match.user_name, "Alice")

    def test_register_replace_updates_duplicate_user(self):
        first_path = self.tmp_path / "alice1.jpg"
        second_path = self.tmp_path / "alice2.jpg"
        cv2.imwrite(str(first_path), np.zeros((20, 20, 3), dtype=np.uint8))
        cv2.imwrite(str(second_path), np.zeros((20, 20, 3), dtype=np.uint8))
        engine = FakeFaceEngine([face([1.0] + [0.0] * 511)])
        db, store, registry, _ = make_system(self.tmp_path, engine)
        registry.register_images("Alice", [first_path])

        engine.faces = [face([0.0, 1.0] + [0.0] * 510)]
        result = registry.register_images("Alice", [second_path], replace=True)

        self.assertEqual(result.added_count, 1)
        self.assertEqual(len(db.list_embeddings()), 1)
        self.assertIsNone(store.search(np.asarray([1.0] + [0.0] * 511, dtype=np.float32), threshold=0.5))
        self.assertEqual(
            store.search(np.asarray([0.0, 1.0] + [0.0] * 510, dtype=np.float32), threshold=0.5).user_name,
            "Alice",
        )

    def test_recognizer_marks_unknown_when_score_below_threshold(self):
        image_path = self.tmp_path / "alice.jpg"
        cv2.imwrite(str(image_path), np.zeros((20, 20, 3), dtype=np.uint8))
        register_engine = FakeFaceEngine([face([1.0] + [0.0] * 511)])
        _, store, registry, _ = make_system(self.tmp_path, register_engine)
        registry.register_images("Alice", [image_path])

        recognize_engine = FakeFaceEngine([face([0.0, 1.0] + [0.0] * 510)])
        recognizer = FaceRecognizer(recognize_engine, store, threshold=0.45)
        results = recognizer.recognize_frame(np.zeros((20, 20, 3), dtype=np.uint8))

        self.assertEqual(results[0].user_name, "Unknown")
        self.assertTrue(results[0].is_unknown)

    def test_recognizer_returns_multiple_faces(self):
        image_path = self.tmp_path / "alice.jpg"
        cv2.imwrite(str(image_path), np.zeros((20, 20, 3), dtype=np.uint8))
        register_engine = FakeFaceEngine([face([1.0] + [0.0] * 511)])
        _, store, registry, _ = make_system(self.tmp_path, register_engine)
        registry.register_images("Alice", [image_path])

        recognize_engine = FakeFaceEngine(
            [
                face([1.0] + [0.0] * 511, bbox=(0, 0, 10, 10)),
                face([0.0, 1.0] + [0.0] * 510, bbox=(20, 20, 30, 30)),
            ]
        )
        recognizer = FaceRecognizer(recognize_engine, store, threshold=0.45)
        results = recognizer.recognize_frame(np.zeros((40, 40, 3), dtype=np.uint8))

        self.assertEqual([result.user_name for result in results], ["Alice", "Unknown"])


if __name__ == "__main__":
    unittest.main()
