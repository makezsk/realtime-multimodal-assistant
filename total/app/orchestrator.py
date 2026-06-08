from __future__ import annotations

from pathlib import Path
from time import monotonic, time

from app.adapters.base import FaceAdapterProtocol, VisionAdapterProtocol, VoiceAdapterProtocol, WeatherAdapterProtocol
from app.schemas import AssistantState, FaceRegistrationResult, FaceResult, VoiceTurnResult


class Orchestrator:
    def __init__(
        self,
        face_adapter: FaceAdapterProtocol,
        vision_adapter: VisionAdapterProtocol,
        voice_adapter: VoiceAdapterProtocol,
        face_interval_seconds: float,
        vision_interval_seconds: float,
        weather_adapter: WeatherAdapterProtocol | None = None,
    ) -> None:
        self.face_adapter = face_adapter
        self.vision_adapter = vision_adapter
        self.voice_adapter = voice_adapter
        self.weather_adapter = weather_adapter
        self.face_interval_seconds = face_interval_seconds
        self.vision_interval_seconds = vision_interval_seconds
        self.state = AssistantState()
        self._last_face_at: float | None = None
        self._last_vision_at: float | None = None

    def analyze_frame(self, image, now: float | None = None, include_vision: bool = True) -> AssistantState:
        timestamp = monotonic() if now is None else now
        self.state.status = "analyzing"

        if self._should_run(self._last_face_at, self.face_interval_seconds, timestamp):
            try:
                self.state.faces = self.face_adapter.analyze(image)
                self.state.best_identity = self._choose_identity(self.state.faces)
                self.state.errors.pop("face", None)
            except Exception as exc:
                self.state.errors["face"] = str(exc)
            self._last_face_at = timestamp

        if include_vision:
            self._describe_frame_at(image, timestamp)

        self.state.status = "idle"
        self.state.updated_at = time()
        return self.state

    def describe_frame(self, image, now: float | None = None) -> AssistantState:
        timestamp = monotonic() if now is None else now
        self.state.status = "describing"
        self._describe_frame_at(image, timestamp)
        self.state.status = "idle"
        self.state.updated_at = time()
        return self.state

    def chat_with_audio(self, audio_path: Path) -> VoiceTurnResult:
        self.state.status = "listening"
        user_text = self.voice_adapter.transcribe(audio_path).strip()
        if not user_text:
            self.state.status = "idle"
            raise ValueError("没有识别到有效语音。")

        self.state.user_text = user_text
        self.state.status = "thinking"
        reply_text = self._answer_identity(user_text)
        if reply_text is None:
            reply_text = self._answer_weather(user_text)
        if reply_text is None:
            context_prompt = self._build_context_prompt(user_text)
            reply_text = self.voice_adapter.reply(user_text, context_prompt).strip()
        if not reply_text:
            self.state.status = "idle"
            raise ValueError("AI 回复为空。")

        self.state.reply_text = reply_text
        self.state.status = "speaking"
        reply_audio_path = self.voice_adapter.synthesize(reply_text)
        self.state.status = "idle"
        self.state.updated_at = time()
        return VoiceTurnResult(
            user_text=user_text,
            reply_text=reply_text,
            audio_url=f"/runtime/{Path(reply_audio_path).name}",
            state=self.state,
        )

    def register_face(self, name: str, image_paths: list[Path], replace: bool = False) -> FaceRegistrationResult:
        self.state.status = "registering_face"
        result = self.face_adapter.register(name, image_paths, replace=replace)
        if result.added_count <= 0:
            self.state.status = "idle"
            self.state.updated_at = time()
            raise ValueError("未检测到唯一清晰人脸，请换一张正脸照片。")

        self.state.best_identity = result.user_name
        self.state.errors.pop("face_registration", None)
        self.state.status = "idle"
        self.state.updated_at = time()
        return FaceRegistrationResult(
            user_name=result.user_name,
            added_count=result.added_count,
            skipped_images=result.skipped_images,
            state=self.state,
        )

    def get_state(self) -> AssistantState:
        return self.state

    def _describe_frame_at(self, image, timestamp: float) -> None:
        if not self._should_run(self._last_vision_at, self.vision_interval_seconds, timestamp):
            return

        try:
            self.state.scene_description = self.vision_adapter.describe(image)
            self.state.errors.pop("vision", None)
        except Exception as exc:
            self.state.errors["vision"] = str(exc)
        self._last_vision_at = timestamp

    def _build_context_prompt(self, user_text: str) -> str:
        identity = self.state.best_identity or "未识别到明确身份"
        scene = self.state.scene_description or "暂未获得画面描述"
        return (
            f"当前识别到的人：{identity}。\n"
            f"当前画面：{scene}。\n"
            f"用户语音：{user_text}\n"
            "如果当前识别到的人不是“未识别到明确身份”，必须认为你已经知道对方身份，"
            "不要说没有身份信息，也不要要求用户再告诉你是谁。请结合当前身份和画面，用自然中文简短回答。"
        )

    def _answer_identity(self, user_text: str) -> str | None:
        identity_words = ("我是谁", "你知道我是谁", "认识我", "描述我", "看看我", "说说我")
        if not any(word in user_text for word in identity_words):
            return None

        identity = self.state.best_identity.strip()
        scene = self.state.scene_description.strip()
        if identity:
            if scene:
                return f"我认识你，你是 {identity}。从画面看，{scene}"
            return f"我认识你，你是 {identity}。"
        if scene:
            return f"我还没有识别出你的身份，但我能看到：{scene}"
        return "我现在还没有识别出你的身份，也暂时没有稳定的画面描述。"

    def _answer_weather(self, user_text: str) -> str | None:
        if self.weather_adapter is None:
            return None
        reply = self.weather_adapter.answer(user_text)
        return reply.strip() if reply else None

    @staticmethod
    def _should_run(last_at: float | None, interval: float, now: float) -> bool:
        return last_at is None or now - last_at >= interval

    @staticmethod
    def _choose_identity(faces: list[FaceResult]) -> str:
        known_faces = [face for face in faces if not face.is_unknown and face.name]
        if not known_faces:
            return ""
        return max(known_faces, key=lambda face: face.score).name
