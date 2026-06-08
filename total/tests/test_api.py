import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import AssistantState, FaceRegistrationResult, VoiceTurnResult


class FakeOrchestrator:
    def __init__(self):
        self.last_include_vision = None

    def analyze_frame(self, image, include_vision=True):
        self.last_include_vision = include_vision
        return AssistantState(scene_description="test scene", best_identity="ZSK")

    def describe_frame(self, image):
        return AssistantState(scene_description="test scene", best_identity="ZSK")

    def chat_with_audio(self, audio_path: Path):
        state = AssistantState(user_text="你好", reply_text="你好，我在。")
        return VoiceTurnResult(
            user_text="你好",
            reply_text="你好，我在。",
            audio_url="/runtime/reply.mp3",
            state=state,
        )

    def register_face(self, name, image_paths, replace=False):
        state = AssistantState(best_identity=name)
        return FaceRegistrationResult(
            user_name=name,
            added_count=len(image_paths),
            skipped_images=[],
            state=state,
        )

    def get_state(self):
        return AssistantState(status="idle")


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.old_runtime_dir = os.environ.get("ASSISTANT_RUNTIME_DIR")
        self.runtime_dir = Path(tempfile.gettempdir()) / "total_api_test_runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        os.environ["ASSISTANT_RUNTIME_DIR"] = str(self.runtime_dir)
        app.state.orchestrator = FakeOrchestrator()
        self.client = TestClient(app)

    def tearDown(self):
        if self.old_runtime_dir is None:
            os.environ.pop("ASSISTANT_RUNTIME_DIR", None)
        else:
            os.environ["ASSISTANT_RUNTIME_DIR"] = self.old_runtime_dir

    def test_state_route_returns_json(self):
        response = self.client.get("/api/state")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "idle")

    def test_frame_route_prioritizes_face_without_vision(self):
        response = self.client.post(
            "/api/frame",
            files={"frame": ("frame.jpg", self._jpeg_bytes(), "image/jpeg")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(app.state.orchestrator.last_include_vision)

    def test_vision_frame_route_returns_scene(self):
        response = self.client.post(
            "/api/vision-frame",
            files={"frame": ("frame.jpg", self._jpeg_bytes(), "image/jpeg")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["scene_description"], "test scene")

    def test_voice_turn_route_returns_audio_url(self):
        response = self.client.post(
            "/api/voice-turn",
            files={"audio": ("input.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["audio_url"], "/runtime/reply.mp3")

    def test_register_face_route_returns_registration_result(self):
        response = self.client.post(
            "/api/register-face",
            data={"name": "Alice", "replace": "true"},
            files={"photo": ("alice.jpg", self._jpeg_bytes(), "image/jpeg")},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["user_name"], "Alice")
        self.assertEqual(payload["added_count"], 1)
        self.assertEqual(payload["state"]["best_identity"], "Alice")

    @staticmethod
    def _jpeg_bytes():
        import cv2
        import numpy as np

        image = np.zeros((8, 8, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise RuntimeError("failed to build jpeg fixture")
        return encoded.tobytes()


if __name__ == "__main__":
    unittest.main()
