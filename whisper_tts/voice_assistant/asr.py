from __future__ import annotations

import json
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class TranscriptionError(RuntimeError):
    """Raised when speech recognition fails."""


@dataclass
class VoskASR:
    model_path: str | Path = Path("models") / "vosk-model-small-cn-0.22"
    _model: Any | None = field(default=None, init=False, repr=False)

    def transcribe(self, audio_path: str | Path) -> str:
        audio = Path(audio_path)
        if not audio.exists():
            raise FileNotFoundError(f"Audio file does not exist: {audio}")

        model = self._get_model()
        text = self._transcribe_wav(model, audio)
        if not text:
            raise TranscriptionError("Vosk produced an empty transcription.")
        return text

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        model_dir = Path(self.model_path)
        if not model_dir.exists():
            raise TranscriptionError(
                f"Vosk model directory does not exist: {model_dir}. "
                "Expected models/vosk-model-small-cn-0.22."
            )

        try:
            from vosk import Model, SetLogLevel
        except ImportError as exc:
            raise TranscriptionError(
                "vosk is required for VoskASR. "
                "Install dependencies from requirements.txt."
            ) from exc

        SetLogLevel(-1)
        self._model = Model(str(model_dir))
        return self._model

    @staticmethod
    def _transcribe_wav(model: Any, audio: Path) -> str:
        try:
            from vosk import KaldiRecognizer
        except ImportError as exc:
            raise TranscriptionError(
                "vosk is required for VoskASR. Install dependencies from requirements.txt."
            ) from exc

        with wave.open(str(audio), "rb") as wav_file:
            if wav_file.getnchannels() != 1:
                raise TranscriptionError("Vosk requires mono WAV audio.")
            if wav_file.getsampwidth() != 2:
                raise TranscriptionError("Vosk requires 16-bit PCM WAV audio.")

            recognizer = KaldiRecognizer(model, wav_file.getframerate())
            while True:
                data = wav_file.readframes(4000)
                if not data:
                    break
                recognizer.AcceptWaveform(data)

            result = json.loads(recognizer.FinalResult())
            return VoskASR._normalize_text(str(result.get("text", "")).strip())

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
