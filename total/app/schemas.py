from __future__ import annotations

from dataclasses import dataclass, field
from time import time


@dataclass
class FaceResult:
    name: str
    score: float
    bbox: list[int]
    is_unknown: bool = False


@dataclass
class AssistantState:
    faces: list[FaceResult] = field(default_factory=list)
    best_identity: str = ""
    scene_description: str = ""
    user_text: str = ""
    reply_text: str = ""
    status: str = "idle"
    errors: dict[str, str] = field(default_factory=dict)
    updated_at: float = field(default_factory=time)


@dataclass
class VoiceTurnResult:
    user_text: str
    reply_text: str
    audio_url: str
    state: AssistantState


@dataclass
class FaceRegistrationResult:
    user_name: str
    added_count: int
    skipped_images: list[str] = field(default_factory=list)
    state: AssistantState | None = None
