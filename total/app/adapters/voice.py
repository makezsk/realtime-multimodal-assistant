from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.config import Settings


FALLBACK_REPLY = "我现在连接云端对话有点慢，但语音输出功能是正常的。"


def _reply_audio_name(reply_dir: Path, text: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return reply_dir / f"reply_{stamp}.mp3"


def _disable_environment_proxy(session) -> None:
    if hasattr(session, "trust_env"):
        session.trust_env = False


def _ask_with_fallback(chat, text: str) -> str:
    try:
        return chat.ask(text)
    except Exception:
        return FALLBACK_REPLY


class VoiceAdapter:
    def __init__(self, settings: Settings) -> None:
        settings.install_module_paths()
        from voice_assistant.asr import VoskASR
        from voice_assistant.chat import DeepSeekChatClient
        from voice_assistant.config import AssistantConfig
        from voice_assistant.tts import EdgeTTSClient

        config = AssistantConfig.from_env(dotenv_path=settings.voice_module_dir / ".env")
        self.asr = VoskASR(model_path=settings.vosk_model_path)
        self.chat = DeepSeekChatClient(
            api_key=config.deepseek_api_key,
            model=config.deepseek_model,
            base_url=config.deepseek_base_url,
            timeout=min(config.chat_timeout, settings.chat_fallback_timeout),
            max_tokens=config.chat_max_tokens,
            system_prompt=(
                "你是一个中文实时交互助手。回答要结合给定的身份和画面上下文，"
                "每次只说1到3句，语气自然。"
            ),
        )
        _disable_environment_proxy(self.chat.session)
        self.tts = EdgeTTSClient(voice=config.tts_voice)
        self.reply_dir = settings.reply_dir

    def transcribe(self, audio_path: Path) -> str:
        return self.asr.transcribe(audio_path)

    def reply(self, user_text: str, context_prompt: str) -> str:
        return _ask_with_fallback(self.chat, context_prompt)

    def synthesize(self, reply_text: str) -> Path:
        self.reply_dir.mkdir(parents=True, exist_ok=True)
        output = _reply_audio_name(self.reply_dir, reply_text)
        return self.tts.synthesize(reply_text, output)
