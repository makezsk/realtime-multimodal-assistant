import unittest
from pathlib import Path

from app.orchestrator import Orchestrator
from app.schemas import FaceRegistrationResult, FaceResult, VoiceTurnResult


class FakeFaceAdapter:
    def __init__(self):
        self.registered = []

    def analyze(self, image):
        return [FaceResult(name="ZSK", score=0.91, bbox=[1, 2, 3, 4], is_unknown=False)]

    def register(self, name, image_paths, replace=False):
        self.registered.append((name, image_paths, replace))
        return FaceRegistrationResult(user_name=name, added_count=len(image_paths), skipped_images=[])


class FakeVisionAdapter:
    calls = 0

    def describe(self, image):
        self.calls += 1
        return "a person sitting in front of a computer"


class FakeVoiceAdapter:
    def __init__(self):
        self.last_context = ""
        self.reply_calls = 0

    def transcribe(self, audio_path: Path) -> str:
        return "我现在在做什么"

    def reply(self, user_text: str, context_prompt: str) -> str:
        self.reply_calls += 1
        self.last_context = context_prompt
        return "你正在电脑前和智能助手对话。"

    def synthesize(self, reply_text: str) -> Path:
        return Path("runtime/replies/reply.mp3")


class FakeWeatherAdapter:
    def answer(self, user_text: str):
        if "天气" in user_text:
            return "北京当前天气：晴，气温 26°C。"
        return None


class OrchestratorTest(unittest.TestCase):
    def test_analyze_frame_updates_faces_and_scene(self):
        orchestrator = Orchestrator(
            face_adapter=FakeFaceAdapter(),
            vision_adapter=FakeVisionAdapter(),
            voice_adapter=FakeVoiceAdapter(),
            face_interval_seconds=0,
            vision_interval_seconds=0,
        )

        state = orchestrator.analyze_frame(image=object(), now=100.0)

        self.assertEqual(state.best_identity, "ZSK")
        self.assertEqual(state.faces[0].score, 0.91)
        self.assertEqual(state.scene_description, "a person sitting in front of a computer")

    def test_analyze_frame_can_skip_vision_to_prioritize_identity(self):
        vision = FakeVisionAdapter()
        orchestrator = Orchestrator(
            face_adapter=FakeFaceAdapter(),
            vision_adapter=vision,
            voice_adapter=FakeVoiceAdapter(),
            face_interval_seconds=0,
            vision_interval_seconds=0,
        )

        state = orchestrator.analyze_frame(image=object(), now=100.0, include_vision=False)

        self.assertEqual(state.best_identity, "ZSK")
        self.assertEqual(state.scene_description, "")
        self.assertEqual(vision.calls, 0)

    def test_describe_frame_runs_vision_after_identity_exists(self):
        vision = FakeVisionAdapter()
        orchestrator = Orchestrator(
            face_adapter=FakeFaceAdapter(),
            vision_adapter=vision,
            voice_adapter=FakeVoiceAdapter(),
            face_interval_seconds=0,
            vision_interval_seconds=0,
        )
        orchestrator.analyze_frame(image=object(), now=100.0, include_vision=False)

        state = orchestrator.describe_frame(image=object(), now=101.0)

        self.assertEqual(state.best_identity, "ZSK")
        self.assertEqual(state.scene_description, "a person sitting in front of a computer")
        self.assertEqual(vision.calls, 1)

    def test_voice_turn_uses_multimodal_context(self):
        voice = FakeVoiceAdapter()
        orchestrator = Orchestrator(
            face_adapter=FakeFaceAdapter(),
            vision_adapter=FakeVisionAdapter(),
            voice_adapter=voice,
            face_interval_seconds=0,
            vision_interval_seconds=0,
        )
        orchestrator.analyze_frame(image=object(), now=100.0)

        result = orchestrator.chat_with_audio(Path("input.wav"))

        self.assertIsInstance(result, VoiceTurnResult)
        self.assertEqual(result.user_text, "我现在在做什么")
        self.assertEqual(result.reply_text, "你正在电脑前和智能助手对话。")
        self.assertEqual(result.audio_url, "/runtime/reply.mp3")
        self.assertIn("当前识别到的人：ZSK", voice.last_context)
        self.assertIn("当前画面：a person sitting in front of a computer", voice.last_context)
        self.assertIn("用户语音：我现在在做什么", voice.last_context)

    def test_adapter_failure_preserves_state_and_records_error(self):
        class BrokenVision:
            def describe(self, image):
                raise RuntimeError("model unavailable")

        orchestrator = Orchestrator(
            face_adapter=FakeFaceAdapter(),
            vision_adapter=BrokenVision(),
            voice_adapter=FakeVoiceAdapter(),
            face_interval_seconds=0,
            vision_interval_seconds=0,
        )

        state = orchestrator.analyze_frame(image=object(), now=100.0)

        self.assertEqual(state.best_identity, "ZSK")
        self.assertEqual(state.scene_description, "")
        self.assertEqual(state.errors["vision"], "model unavailable")

    def test_register_face_updates_identity_and_returns_state(self):
        face = FakeFaceAdapter()
        orchestrator = Orchestrator(
            face_adapter=face,
            vision_adapter=FakeVisionAdapter(),
            voice_adapter=FakeVoiceAdapter(),
            face_interval_seconds=0,
            vision_interval_seconds=0,
        )

        result = orchestrator.register_face("Alice", [Path("alice.jpg")], replace=True)

        self.assertEqual(result.user_name, "Alice")
        self.assertEqual(result.added_count, 1)
        self.assertEqual(result.state.best_identity, "Alice")
        self.assertEqual(face.registered, [("Alice", [Path("alice.jpg")], True)])

    def test_voice_turn_answers_weather_without_calling_chat_model(self):
        class WeatherVoice(FakeVoiceAdapter):
            def transcribe(self, audio_path: Path) -> str:
                return "北京的天气如何"

        voice = WeatherVoice()
        orchestrator = Orchestrator(
            face_adapter=FakeFaceAdapter(),
            vision_adapter=FakeVisionAdapter(),
            voice_adapter=voice,
            face_interval_seconds=0,
            vision_interval_seconds=0,
            weather_adapter=FakeWeatherAdapter(),
        )

        result = orchestrator.chat_with_audio(Path("input.wav"))

        self.assertEqual(result.user_text, "北京的天气如何")
        self.assertEqual(result.reply_text, "北京当前天气：晴，气温 26°C。")
        self.assertEqual(voice.reply_calls, 0)

    def test_voice_turn_answers_identity_from_recognized_face_without_calling_chat_model(self):
        class IdentityVoice(FakeVoiceAdapter):
            def transcribe(self, audio_path: Path) -> str:
                return "你知道我是谁吗"

        voice = IdentityVoice()
        orchestrator = Orchestrator(
            face_adapter=FakeFaceAdapter(),
            vision_adapter=FakeVisionAdapter(),
            voice_adapter=voice,
            face_interval_seconds=0,
            vision_interval_seconds=0,
        )
        orchestrator.analyze_frame(image=object(), now=100.0)

        result = orchestrator.chat_with_audio(Path("input.wav"))

        self.assertIn("我认识你", result.reply_text)
        self.assertIn("ZSK", result.reply_text)
        self.assertIn("a person sitting in front of a computer", result.reply_text)
        self.assertNotIn("没有您的身份信息", result.reply_text)
        self.assertEqual(voice.reply_calls, 0)


if __name__ == "__main__":
    unittest.main()
