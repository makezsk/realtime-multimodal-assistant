from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class UserRecord:
    id: int
    name: str


@dataclass(frozen=True)
class EmbeddingRecord:
    id: int
    user_id: int
    user_name: str
    embedding: np.ndarray
    image_path: str


@dataclass(frozen=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]
    embedding: np.ndarray
    det_score: float
    landmarks: Any = None


@dataclass(frozen=True)
class VectorMatch:
    embedding_id: int
    user_id: int
    user_name: str
    score: float


@dataclass(frozen=True)
class RegistrationResult:
    user_id: int
    user_name: str
    added_count: int
    skipped_images: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RecognitionResult:
    bbox: tuple[int, int, int, int]
    user_name: str
    score: float
    is_unknown: bool
    det_score: float
    embedding_id: int | None = None


@dataclass(frozen=True)
class RegistrationImage:
    path: Path
    embedding: np.ndarray
