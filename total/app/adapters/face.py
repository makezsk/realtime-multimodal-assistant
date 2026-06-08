from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.schemas import FaceRegistrationResult, FaceResult


def _map_face_result(raw) -> FaceResult:
    name = str(getattr(raw, "user_name", "") or "")
    score = float(getattr(raw, "score", 0.0) or 0.0)
    bbox = [int(value) for value in getattr(raw, "bbox", [])]
    is_unknown = name.lower() == "unknown" or not name
    return FaceResult(name=name or "Unknown", score=score, bbox=bbox, is_unknown=is_unknown)


def _map_registration_result(raw) -> FaceRegistrationResult:
    return FaceRegistrationResult(
        user_name=str(getattr(raw, "user_name", "") or ""),
        added_count=int(getattr(raw, "added_count", 0) or 0),
        skipped_images=[str(path) for path in getattr(raw, "skipped_images", [])],
    )


class FaceAdapter:
    def __init__(self, settings: Settings) -> None:
        settings.install_module_paths()
        from face_system import FaceSystem, SystemConfig

        config = SystemConfig(data_dir=Path(settings.face_data_dir), threshold=settings.face_threshold)
        self.system = FaceSystem.from_config(config)

    def analyze(self, image) -> list[FaceResult]:
        return [_map_face_result(result) for result in self.system.recognize_frame(image)]

    def register(self, name: str, image_paths: list[Path], replace: bool = False) -> FaceRegistrationResult:
        result = self.system.register(name, image_paths, replace=replace)
        return _map_registration_result(result)
