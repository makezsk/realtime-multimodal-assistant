from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable


class TTSError(RuntimeError):
    """Raised when speech synthesis fails."""


class EdgeTTSClient:
    def __init__(
        self,
        voice: str = "zh-CN-XiaoxiaoNeural",
        communicate_factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.voice = voice
        self._communicate_factory = communicate_factory

    async def synthesize_async(
        self, text: str, output_path: str | Path = "runtime/reply.mp3"
    ) -> Path:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        communicate = self._create_communicate(clean_text)
        await communicate.save(str(output))
        return output

    def synthesize(self, text: str, output_path: str | Path = "runtime/reply.mp3") -> Path:
        return asyncio.run(self.synthesize_async(text, output_path))

    def _create_communicate(self, text: str) -> Any:
        if self._communicate_factory is not None:
            return self._communicate_factory(text, self.voice)

        try:
            import edge_tts
        except ImportError as exc:
            raise TTSError(
                "edge-tts is required for EdgeTTSClient. "
                "Install dependencies from requirements.txt."
            ) from exc

        return edge_tts.Communicate(text, self.voice)
