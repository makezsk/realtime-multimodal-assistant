from __future__ import annotations

from voice_assistant import AssistantConfig, ConfigError, VoiceAssistant


def main() -> int:
    try:
        config = AssistantConfig.from_env()
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        print("请复制 .env.example 为 .env，并填写 DEEPSEEK_API_KEY。")
        return 1

    assistant = VoiceAssistant.from_config(config)
    print("轻量级 AI 智能语音助手")
    print(f"TTS 音色：{config.tts_voice}")
    print(f"Vosk 模型：{config.vosk_model_path}")
    assistant.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
