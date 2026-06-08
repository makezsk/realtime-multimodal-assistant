from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    """Raised when required assistant configuration is missing."""


@dataclass(frozen=True)
class AssistantConfig:
    deepseek_api_key: str
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    tts_voice: str = "zh-CN-XiaoxiaoNeural"
    vosk_model_path: Path = Path("models") / "vosk-model-small-cn-0.22"
    runtime_dir: Path = Path("runtime")
    record_seconds: float = 5.0
    sample_rate: int = 16000
    input_device: str | None = None
    chat_timeout: float = 60.0
    chat_max_tokens: int = 180

    @classmethod
    def from_env(
        cls,
        dotenv_path: str | os.PathLike[str] | None = None,
        *,
        load_dotenv_file: bool = True,
    ) -> "AssistantConfig":
        if load_dotenv_file:
            cls._load_dotenv(dotenv_path)

        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise ConfigError("Missing DEEPSEEK_API_KEY in environment or .env file.")

        return cls(
            deepseek_api_key=api_key,
            deepseek_base_url=os.getenv(
                "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
            ).rstrip("/"),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            tts_voice=os.getenv("ASSISTANT_TTS_VOICE", "zh-CN-XiaoxiaoNeural"),
            vosk_model_path=Path(
                os.getenv(
                    "ASSISTANT_VOSK_MODEL_PATH",
                    os.fspath(Path("models") / "vosk-model-small-cn-0.22"),
                )
            ),
            runtime_dir=Path(os.getenv("ASSISTANT_RUNTIME_DIR", "runtime")),
            record_seconds=float(os.getenv("ASSISTANT_RECORD_SECONDS", "5")),
            sample_rate=int(os.getenv("ASSISTANT_SAMPLE_RATE", "16000")),
            input_device=os.getenv("ASSISTANT_INPUT_DEVICE") or None,
            chat_timeout=float(os.getenv("DEEPSEEK_TIMEOUT", "60")),
            chat_max_tokens=int(os.getenv("DEEPSEEK_MAX_TOKENS", "180")),
        )

    @staticmethod
    def _load_dotenv(dotenv_path: str | os.PathLike[str] | None) -> None:
        try:
            from dotenv import load_dotenv
        except ImportError:
            return

        load_dotenv(dotenv_path=dotenv_path)
