from typing import Any
from pathlib import Path

import numpy as np

from face_system.models import DetectedFace
from face_system.utils import normalize_embedding


class InsightFaceEngine:
    def __init__(
        self,
        model_name: str = "buffalo_l",
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
        det_size: tuple[int, int] = (640, 640),
        model_root: str | Path = "data/models",
    ):
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError(
                "InsightFace is not installed. On Windows, install Microsoft Visual C++ Build Tools first, "
                "then run: .\\myenv\\Scripts\\python.exe -m pip install insightface==0.7.3"
            ) from exc

        self.model_name = model_name
        self.providers = list(providers)
        self.det_size = det_size
        self.app = FaceAnalysis(name=model_name, root=str(model_root), providers=self.providers)
        self.app.prepare(ctx_id=0, det_size=det_size)

    def extract_faces(self, image: np.ndarray) -> list[DetectedFace]:
        faces: list[Any] = self.app.get(image)
        detected: list[DetectedFace] = []
        for face in faces:
            raw_embedding = getattr(face, "normed_embedding", None)
            if raw_embedding is None:
                raw_embedding = getattr(face, "embedding")
            bbox = tuple(int(round(value)) for value in face.bbox.tolist())
            detected.append(
                DetectedFace(
                    bbox=bbox,
                    embedding=normalize_embedding(np.asarray(raw_embedding, dtype=np.float32)),
                    det_score=float(getattr(face, "det_score", 0.0)),
                    landmarks=getattr(face, "kps", None),
                )
            )
        return detected
