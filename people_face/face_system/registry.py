from pathlib import Path

import cv2

from face_system.database import SQLiteFaceDatabase
from face_system.models import RegistrationResult
from face_system.utils import read_image
from face_system.vector_store import FaissVectorStore


class FaceRegistry:
    def __init__(self, engine, database: SQLiteFaceDatabase, vector_store: FaissVectorStore):
        self.engine = engine
        self.database = database
        self.vector_store = vector_store

    def register_images(self, name: str, image_paths: list[str | Path], replace: bool = False) -> RegistrationResult:
        user_id = self.database.upsert_user(name)
        accepted: list[tuple[object, str]] = []
        skipped: list[str] = []

        for image_path in image_paths:
            path = Path(image_path)
            image = read_image(path)
            faces = self._extract_registration_faces(image)
            if len(faces) != 1:
                skipped.append(str(path))
                continue
            accepted.append((faces[0].embedding, str(path)))

        if replace:
            self.database.replace_user_embeddings(user_id, accepted)
        else:
            for embedding, image_path in accepted:
                self.database.add_embedding(user_id, embedding, image_path)

        self.vector_store.rebuild(self.database.list_embeddings())
        return RegistrationResult(user_id=user_id, user_name=name.strip(), added_count=len(accepted), skipped_images=skipped)

    def _extract_registration_faces(self, image):
        faces = self.engine.extract_faces(image)
        if faces:
            return faces
        height, width = image.shape[:2]
        border = max(50, min(height, width) // 2)
        padded = cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_REPLICATE)
        return self.engine.extract_faces(padded)
