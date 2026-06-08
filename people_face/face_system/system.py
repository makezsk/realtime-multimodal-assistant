from pathlib import Path

import numpy as np

from face_system.camera import CameraRecognitionApp
from face_system.config import SystemConfig
from face_system.database import SQLiteFaceDatabase
from face_system.engine import InsightFaceEngine
from face_system.models import RecognitionResult, RegistrationResult, UserRecord
from face_system.recognizer import FaceRecognizer
from face_system.registry import FaceRegistry
from face_system.vector_store import FaissVectorStore


class FaceSystem:
    """High-level API for embedding this package in another project."""

    def __init__(
        self,
        config: SystemConfig,
        engine,
        database: SQLiteFaceDatabase,
        vector_store: FaissVectorStore,
    ):
        self.config = config
        self.engine = engine
        self.database = database
        self.vector_store = vector_store
        self.registry = FaceRegistry(engine, database, vector_store)
        self.recognizer = FaceRecognizer(engine, vector_store, threshold=config.threshold)

    @classmethod
    def from_config(cls, config: SystemConfig | None = None, engine=None) -> "FaceSystem":
        config = config or SystemConfig()
        database = SQLiteFaceDatabase(config.sqlite_path)
        vector_store = FaissVectorStore(config.index_path, config.metadata_path)
        if config.index_path.exists() and config.metadata_path.exists():
            vector_store.load()
        else:
            vector_store.rebuild(database.list_embeddings())
        engine = engine or InsightFaceEngine(
            model_name=config.model_name,
            providers=config.providers,
            det_size=config.det_size,
            model_root=config.model_root,
        )
        return cls(config=config, engine=engine, database=database, vector_store=vector_store)

    def register(self, name: str, image_paths: list[str | Path], replace: bool = False) -> RegistrationResult:
        return self.registry.register_images(name, image_paths, replace=replace)

    def recognize_frame(self, frame: np.ndarray) -> list[RecognitionResult]:
        return self.recognizer.recognize_frame(frame)

    def list_users(self) -> list[UserRecord]:
        return self.database.list_users()

    def delete_user(self, name: str) -> bool:
        deleted = self.database.delete_user(name)
        if deleted:
            self.rebuild_index()
        return deleted

    def rebuild_index(self) -> None:
        self.vector_store.rebuild(self.database.list_embeddings())

    def run_camera(self) -> None:
        CameraRecognitionApp(
            self.recognizer,
            camera_index=self.config.camera_index,
            process_every=self.config.process_every,
            width=self.config.frame_width,
            height=self.config.frame_height,
            mirror=self.config.mirror_camera,
        ).run()
