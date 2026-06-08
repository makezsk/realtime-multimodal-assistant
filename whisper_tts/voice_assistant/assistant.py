from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

from voice_assistant.asr import VoskASR
from voice_assistant.chat import DeepSeekChatClient
from voice_assistant.config import AssistantConfig
from voice_assistant.player import AudioPlayer
from voice_assistant.recorder import MicrophoneRecorder
from voice_assistant.tts import EdgeTTSClient


class Recorder(Protocol):
    def record(self, output_path: str | Path) -> Path:
        ...


class ASR(Protocol):
    def transcribe(self, audio_path: str | Path) -> str:
        ...


class ChatClient(Protocol):
    def ask(self, user_text: str) -> str:
        ...


class TTSClient(Protocol):
    def synthesize(self, text: str, output_path: str | Path) -> Path:
        ...


class Player(Protocol):
    def play(self, audio_path: str | Path) -> None:
        ...


@dataclass(frozen=True)
class TurnResult:
    user_text: str
    reply_text: str
    input_audio: Path
    reply_audio: Path


class VoiceAssistant:
    def __init__(
        self,
        recorder: Recorder,
        asr: ASR,
        chat: ChatClient,
        tts: TTSClient,
        player: Player,
        runtime_dir: str | Path = "runtime",
    ) -> None:
        self.recorder = recorder
        self.asr = asr
        self.chat = chat
        self.tts = tts
        self.player = player
        self.runtime_dir = Path(runtime_dir)

    @classmethod
    def from_config(cls, config: AssistantConfig) -> "VoiceAssistant":
        return cls(
            recorder=MicrophoneRecorder(
                seconds=config.record_seconds,
                sample_rate=config.sample_rate,
                device=config.input_device,
            ),
            asr=VoskASR(model_path=config.vosk_model_path),
            chat=DeepSeekChatClient(
                api_key=config.deepseek_api_key,
                model=config.deepseek_model,
                base_url=config.deepseek_base_url,
                timeout=config.chat_timeout,
                max_tokens=config.chat_max_tokens,
                system_prompt=(
                    "你是一个中文语音助手，回答要像日常对话。"
                    "每次只说1到3句，优先直接回答，不要长篇解释，"
                    "除非用户明确要求详细展开。"
                ),
            ),
            tts=EdgeTTSClient(voice=config.tts_voice),
            player=AudioPlayer(),
            runtime_dir=config.runtime_dir,
        )

    @classmethod
    def from_env(cls) -> "VoiceAssistant":
        return cls.from_config(AssistantConfig.from_env())

    def run_once(
        self,
        on_transcribed: Callable[[str], None] | None = None,
        on_reply: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> TurnResult:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        turn_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        input_audio = self.runtime_dir / f"input_{turn_id}.wav"
        reply_audio = self.runtime_dir / f"reply_{turn_id}.mp3"

        self._emit_status(on_status, "录音中...")
        recorded_audio = self.recorder.record(input_audio)
        self._emit_status(on_status, "识别中...")
        user_text = self.asr.transcribe(recorded_audio).strip()
        if not user_text:
            raise ValueError("No speech was recognized from the recording.")
        if on_transcribed is not None:
            on_transcribed(user_text)

        self._emit_status(on_status, "思考中...")
        reply_text = self.chat.ask(user_text).strip()
        if not reply_text:
            raise ValueError("The chat service returned an empty reply.")
        if on_reply is not None:
            on_reply(reply_text)

        self._emit_status(on_status, "生成并播放语音...")
        generated_audio = self.tts.synthesize(reply_text, reply_audio)
        self.player.play(generated_audio)
        self._emit_status(on_status, "本轮完成。")
        return TurnResult(
            user_text=user_text,
            reply_text=reply_text,
            input_audio=recorded_audio,
            reply_audio=generated_audio,
        )

    @staticmethod
    def _emit_status(on_status: Callable[[str], None] | None, message: str) -> None:
        if on_status is not None:
            on_status(message)

    def run_forever(self) -> None:
        while True:
            try:
                command = input("\n按 Enter 开始录音，输入 q 退出：").strip().lower()
            except EOFError:
                print("输入结束，已退出。")
                return
            if command in {"q", "quit", "exit"}:
                print("已退出。")
                return

            try:
                self.run_once(
                    on_status=lambda text: print(text),
                    on_transcribed=lambda text: print(f"识别到：{text}"),
                    on_reply=lambda text: print(f"AI回复：{text}"),
                )
            except KeyboardInterrupt:
                print("\n已退出。")
                return
            except Exception as exc:
                print(f"本轮对话失败：{exc}")
                continue
