import os

import pytest

from voice_assistant.config import AssistantConfig, ConfigError


def test_config_from_env_uses_portable_defaults(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.delenv("ASSISTANT_TTS_VOICE", raising=False)

    config = AssistantConfig.from_env()

    assert config.deepseek_api_key == "sk-test"
    assert config.deepseek_base_url == "https://api.deepseek.com"
    assert config.deepseek_model == "deepseek-chat"
    assert config.tts_voice == "zh-CN-XiaoxiaoNeural"
    assert config.vosk_model_path.as_posix() == "models/vosk-model-small-cn-0.22"
    assert config.runtime_dir.name == "runtime"


def test_config_from_env_requires_deepseek_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="DEEPSEEK_API_KEY"):
        AssistantConfig.from_env()


def test_config_from_env_allows_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")
    monkeypatch.setenv("ASSISTANT_TTS_VOICE", "zh-CN-XiaoyiNeural")
    monkeypatch.setenv("ASSISTANT_VOSK_MODEL_PATH", "models/custom-vosk")
    monkeypatch.setenv("ASSISTANT_RUNTIME_DIR", os.fspath(tmp_path))

    config = AssistantConfig.from_env()

    assert config.deepseek_base_url == "https://example.test"
    assert config.deepseek_model == "deepseek-reasoner"
    assert config.tts_voice == "zh-CN-XiaoyiNeural"
    assert config.vosk_model_path.as_posix() == "models/custom-vosk"
    assert config.runtime_dir == tmp_path
