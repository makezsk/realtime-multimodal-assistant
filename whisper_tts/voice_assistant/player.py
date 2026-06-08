from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


class PlaybackError(RuntimeError):
    """Raised when generated speech cannot be played."""


class AudioPlayer:
    def play(self, audio_path: str | Path) -> None:
        audio = Path(audio_path)
        if not audio.exists():
            raise FileNotFoundError(f"Audio file does not exist: {audio}")

        if self._play_with_playsound(audio):
            return
        if self._play_with_system_player(audio):
            return

        raise PlaybackError(
            "Could not play audio. Open the generated file manually: "
            f"{audio}"
        )

    @staticmethod
    def _play_with_playsound(audio: Path) -> bool:
        try:
            from playsound import playsound
        except ImportError:
            return False

        playsound(str(audio))
        return True

    @staticmethod
    def _play_with_system_player(audio: Path) -> bool:
        try:
            if sys.platform.startswith("win"):
                os.startfile(audio)  # type: ignore[attr-defined]
                return True
            if sys.platform == "darwin":
                subprocess.run(["afplay", str(audio)], check=True)
                return True
            subprocess.run(["mpg123", str(audio)], check=True)
            return True
        except (OSError, subprocess.SubprocessError):
            return False
