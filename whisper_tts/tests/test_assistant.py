from pathlib import Path

import pytest

from voice_assistant.assistant import VoiceAssistant


class FakeRecorder:
    def __init__(self):
        self.paths = []

    def record(self, output_path):
        self.paths.append(output_path)
        Path(output_path).write_text("speech", encoding="utf-8")
        return Path(output_path)


class FakeASR:
    def transcribe(self, audio_path):
        return f"文字:{Path(audio_path).read_text(encoding='utf-8')}"


class FakeChat:
    def __init__(self):
        self.prompts = []

    def ask(self, prompt):
        self.prompts.append(prompt)
        return f"回答:{prompt}"


class FakeTTS:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, output_path):
        self.calls.append((text, Path(output_path)))
        Path(output_path).write_text("audio", encoding="utf-8")
        return Path(output_path)


class FakePlayer:
    def __init__(self):
        self.played = []

    def play(self, audio_path):
        self.played.append(Path(audio_path))


def test_voice_assistant_runs_one_complete_turn(tmp_path):
    recorder = FakeRecorder()
    chat = FakeChat()
    tts = FakeTTS()
    player = FakePlayer()
    assistant = VoiceAssistant(
        recorder=recorder,
        asr=FakeASR(),
        chat=chat,
        tts=tts,
        player=player,
        runtime_dir=tmp_path,
    )

    result = assistant.run_once()

    assert result.user_text == "文字:speech"
    assert result.reply_text == "回答:文字:speech"
    assert recorder.paths == [tmp_path / "input.wav"]
    assert chat.prompts == ["文字:speech"]
    assert tts.calls == [("回答:文字:speech", tmp_path / "reply.mp3")]
    assert player.played == [tmp_path / "reply.mp3"]


def test_voice_assistant_rejects_empty_transcription(tmp_path):
    class EmptyASR:
        def transcribe(self, audio_path):
            return "   "

    assistant = VoiceAssistant(
        recorder=FakeRecorder(),
        asr=EmptyASR(),
        chat=FakeChat(),
        tts=FakeTTS(),
        player=FakePlayer(),
        runtime_dir=tmp_path,
    )

    with pytest.raises(ValueError, match="No speech"):
        assistant.run_once()
