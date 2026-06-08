from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - exercised when dependencies are not installed
    def load_dotenv(path: Path) -> None:
        return None


def _as_path(value: str | None, base: Path, default: Path) -> Path:
    raw = Path(value) if value else default
    return raw if raw.is_absolute() else (base / raw).resolve()


@dataclass(frozen=True)
class Settings:
    project_root: Path = Path(__file__).resolve().parents[1]

    def __post_init__(self) -> None:
        load_dotenv(self.project_root / ".env")

    @property
    def workspace_root(self) -> Path:
        return self.project_root.parent

    @property
    def face_module_dir(self) -> Path:
        return _as_path(os.getenv("FACE_MODULE_DIR"), self.project_root, self.workspace_root / "people_face")

    @property
    def vision_module_dir(self) -> Path:
        return _as_path(os.getenv("VISION_MODULE_DIR"), self.project_root, self.workspace_root / "SmolVLM")

    @property
    def voice_module_dir(self) -> Path:
        return _as_path(os.getenv("VOICE_MODULE_DIR"), self.project_root, self.workspace_root / "whisper_tts")

    @property
    def face_data_dir(self) -> Path:
        return _as_path(os.getenv("FACE_DATA_DIR"), self.project_root, self.face_module_dir / "data")

    @property
    def vision_model_path(self) -> Path:
        return _as_path(
            os.getenv("VISION_MODEL_PATH"),
            self.project_root,
            self.vision_module_dir / "models" / "SmolVLM-256M-Instruct",
        )

    @property
    def vosk_model_path(self) -> Path:
        return _as_path(
            os.getenv("VOSK_MODEL_PATH"),
            self.project_root,
            self.voice_module_dir / "models" / "vosk-model-small-cn-0.22",
        )

    @property
    def runtime_dir(self) -> Path:
        return _as_path(os.getenv("ASSISTANT_RUNTIME_DIR"), self.project_root, self.project_root / "runtime")

    @property
    def reply_dir(self) -> Path:
        return self.runtime_dir / "replies"

    @property
    def face_interval_seconds(self) -> float:
        return float(os.getenv("FACE_INTERVAL_SECONDS", "1.0"))

    @property
    def face_threshold(self) -> float:
        return float(os.getenv("FACE_THRESHOLD", "0.35"))

    @property
    def vision_interval_seconds(self) -> float:
        return float(os.getenv("VISION_INTERVAL_SECONDS", "3.0"))

    @property
    def vision_max_side(self) -> int:
        return int(os.getenv("VISION_MAX_SIDE", "256"))

    @property
    def vision_max_new_tokens(self) -> int:
        return int(os.getenv("VISION_MAX_NEW_TOKENS", "24"))

    @property
    def chat_fallback_timeout(self) -> float:
        return float(os.getenv("CHAT_FALLBACK_TIMEOUT", "12"))

    @property
    def weather_timeout(self) -> float:
        return float(os.getenv("WEATHER_TIMEOUT", "5"))

    @property
    def host(self) -> str:
        return os.getenv("HOST", "127.0.0.1")

    @property
    def port(self) -> int:
        return int(os.getenv("PORT", "8000"))

    def install_module_paths(self) -> None:
        for path in (self.face_module_dir, self.vision_module_dir, self.voice_module_dir):
            text = str(path)
            if text not in sys.path:
                sys.path.insert(0, text)
