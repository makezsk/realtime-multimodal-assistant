from __future__ import annotations

from pathlib import Path
from typing import Protocol

from app.schemas import FaceRegistrationResult, FaceResult


class FaceAdapterProtocol(Protocol):
    def analyze(self, image) -> list[FaceResult]:
        ...

    def register(self, name: str, image_paths: list[Path], replace: bool = False) -> FaceRegistrationResult:
        ...


class VisionAdapterProtocol(Protocol):
    def describe(self, image) -> str:
        ...


class VoiceAdapterProtocol(Protocol):
    def transcribe(self, audio_path: Path) -> str:
        ...

    def reply(self, user_text: str, context_prompt: str) -> str:
        ...

    def synthesize(self, reply_text: str) -> Path:
        ...


class WeatherAdapterProtocol(Protocol):
    def answer(self, user_text: str) -> str | None:
        ...


class DisabledFaceAdapter:
    def analyze(self, image) -> list[FaceResult]:
        return []

    def register(self, name: str, image_paths: list[Path], replace: bool = False) -> FaceRegistrationResult:
        raise RuntimeError("face module is unavailable")


class DisabledVisionAdapter:
    def describe(self, image) -> str:
        return ""


class DisabledVoiceAdapter:
    def transcribe(self, audio_path: Path) -> str:
        raise RuntimeError("voice module is unavailable")

    def reply(self, user_text: str, context_prompt: str) -> str:
        raise RuntimeError("voice module is unavailable")

    def synthesize(self, reply_text: str) -> Path:
        raise RuntimeError("voice module is unavailable")


class DisabledWeatherAdapter:
    def answer(self, user_text: str) -> str | None:
        return None
