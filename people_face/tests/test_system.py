import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from face_system.config import SystemConfig
from face_system.models import DetectedFace
from face_system.system import FaceSystem


class FakeFaceEngine:
    def __init__(self, faces):
        self.faces = faces

    def extract_faces(self, image):
        return self.faces


def face(values, bbox=(1, 2, 30, 40)):
    return DetectedFace(
        bbox=bbox,
        embedding=np.asarray(values, dtype=np.float32),
        det_score=0.99,
        landmarks=None,
    )


class FaceSystemTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_register_and_recognize_through_facade(self):
        image_path = self.tmp_path / "alice.jpg"
        cv2.imwrite(str(image_path), np.zeros((20, 20, 3), dtype=np.uint8))
        config = SystemConfig(data_dir=self.tmp_path / "data")
        engine = FakeFaceEngine([face([1.0] + [0.0] * 511)])
        system = FaceSystem.from_config(config, engine=engine)

        result = system.register("Alice", [image_path], replace=True)
        recognitions = system.recognize_frame(np.zeros((20, 20, 3), dtype=np.uint8))

        self.assertEqual(result.added_count, 1)
        self.assertEqual(system.list_users()[0].name, "Alice")
        self.assertEqual(recognitions[0].user_name, "Alice")

    def test_config_accepts_string_data_dir_for_embedding_projects(self):
        config = SystemConfig(data_dir=str(self.tmp_path / "data"))

        self.assertEqual(config.sqlite_path.name, "faces.sqlite3")

    def test_delete_user_removes_vectors_and_rebuilds_index(self):
        image_path = self.tmp_path / "alice.jpg"
        cv2.imwrite(str(image_path), np.zeros((20, 20, 3), dtype=np.uint8))
        config = SystemConfig(data_dir=self.tmp_path / "data")
        engine = FakeFaceEngine([face([1.0] + [0.0] * 511)])
        system = FaceSystem.from_config(config, engine=engine)
        system.register("Alice", [image_path], replace=True)

        deleted = system.delete_user("Alice")

        self.assertTrue(deleted)
        self.assertEqual(system.list_users(), [])
        self.assertIsNone(system.vector_store.search(np.asarray([1.0] + [0.0] * 511, dtype=np.float32), threshold=0.1))


if __name__ == "__main__":
    unittest.main()
