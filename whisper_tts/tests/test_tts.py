from pathlib import Path

from voice_assistant.tts import EdgeTTSClient


class FakeCommunicate:
    calls = []

    def __init__(self, text, voice):
        self.text = text
        self.voice = voice
        FakeCommunicate.calls.append({"text": text, "voice": voice})

    async def save(self, output_path):
        Path(output_path).write_text("audio", encoding="utf-8")


def test_edge_tts_client_uses_xiaoxiao_voice_by_default(tmp_path):
    FakeCommunicate.calls.clear()
    client = EdgeTTSClient(communicate_factory=FakeCommunicate)
    output = tmp_path / "reply.mp3"

    result = client.synthesize("你好", output)

    assert result == output
    assert output.read_text(encoding="utf-8") == "audio"
    assert FakeCommunicate.calls == [
        {"text": "你好", "voice": "zh-CN-XiaoxiaoNeural"}
    ]
