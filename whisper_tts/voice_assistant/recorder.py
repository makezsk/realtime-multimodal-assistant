from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


class RecordingError(RuntimeError):
    """Raised when microphone recording fails."""


@dataclass
class MicrophoneRecorder:
    seconds: float = 5.0
    sample_rate: int = 16000
    channels: int = 1
    device: str | int | None = None

    def record(self, output_path: str | Path = "runtime/input.wav") -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        try:
            import sounddevice as sd
            import soundfile as sf
        except ImportError as exc:
            raise RecordingError(
                "sounddevice and soundfile are required for microphone recording. "
                "Install dependencies from requirements.txt."
            ) from exc

        device = self._resolve_device(sd)
        sample_rate = self._resolve_sample_rate(sd, device)
        frames = int(self.seconds * sample_rate)
        audio = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=self.channels,
            dtype="int16",
            device=device,
        )
        sd.wait()
        sf.write(str(output), audio, sample_rate, subtype="PCM_16")
        return output

    def _resolve_device(self, sd: Any) -> str | int | None:
        if self.device is not None:
            return self._parse_device(self.device)

        try:
            hostapis = sd.query_hostapis()
            devices = sd.query_devices()
        except Exception:
            return None

        for hostapi in hostapis:
            if hostapi.get("name") != "Windows WASAPI":
                continue
            for device_index in hostapi.get("devices", []):
                device_info = devices[device_index]
                if device_info.get("max_input_channels", 0) > 0:
                    return int(device_index)

        return None

    @staticmethod
    def _parse_device(device: str | int) -> str | int:
        if isinstance(device, int):
            return device
        clean_device = device.strip()
        if clean_device.isdigit():
            return int(clean_device)
        return clean_device

    def _resolve_sample_rate(self, sd: Any, device: str | int | None) -> int:
        try:
            sd.check_input_settings(
                device=device,
                channels=self.channels,
                samplerate=self.sample_rate,
            )
            return self.sample_rate
        except Exception:
            pass

        try:
            device_info = sd.query_devices(device, "input")
            default_rate = int(device_info.get("default_samplerate", self.sample_rate))
            sd.check_input_settings(
                device=device,
                channels=self.channels,
                samplerate=default_rate,
            )
            return default_rate
        except Exception as exc:
            raise RecordingError(
                "No compatible microphone sample rate was found. "
                "Try setting ASSISTANT_INPUT_DEVICE to another input device."
            ) from exc
