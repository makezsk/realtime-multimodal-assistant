import os
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import Settings


CONFIG_ENV_KEYS = {
    "FACE_MODULE_DIR": "",
    "VISION_MODULE_DIR": "",
    "VOICE_MODULE_DIR": "",
    "FACE_DATA_DIR": "",
    "VISION_MODEL_PATH": "",
    "VOSK_MODEL_PATH": "",
    "ASSISTANT_RUNTIME_DIR": "",
    "FACE_INTERVAL_SECONDS": "",
    "VISION_INTERVAL_SECONDS": "",
    "HOST": "",
    "PORT": "",
}


class SettingsTest(unittest.TestCase):
    def test_settings_defaults_point_to_sibling_modules(self):
        with patch("app.config.load_dotenv"), patch.dict(os.environ, CONFIG_ENV_KEYS):
            settings = Settings()

            self.assertEqual(settings.project_root.name, "total")
            self.assertEqual(settings.workspace_root, settings.project_root.parent)
            self.assertEqual(settings.face_module_dir, settings.workspace_root / "people_face")
            self.assertEqual(settings.vision_module_dir, settings.workspace_root / "SmolVLM")
            self.assertEqual(settings.voice_module_dir, settings.workspace_root / "whisper_tts")
            self.assertEqual(settings.runtime_dir, settings.project_root / "runtime")
            self.assertEqual(settings.reply_dir, settings.runtime_dir / "replies")
            self.assertEqual(settings.face_threshold, 0.35)
            self.assertEqual(settings.vision_max_side, 256)
            self.assertEqual(settings.vision_max_new_tokens, 24)
            self.assertEqual(settings.chat_fallback_timeout, 12.0)
            self.assertEqual(settings.weather_timeout, 5.0)

    def test_settings_allows_env_path_override(self):
        custom_face = str(Path(__file__).resolve().parents[1] / "custom_face_for_test")
        with patch("app.config.load_dotenv"), patch.dict(os.environ, {"FACE_MODULE_DIR": custom_face}):
            settings = Settings()
            self.assertEqual(str(settings.face_module_dir), custom_face)

    def test_settings_allows_face_threshold_override(self):
        with patch("app.config.load_dotenv"), patch.dict(os.environ, {"FACE_THRESHOLD": "0.4"}):
            settings = Settings()
            self.assertEqual(settings.face_threshold, 0.4)

    def test_settings_allows_vision_speed_overrides(self):
        with patch("app.config.load_dotenv"), patch.dict(
            os.environ,
            {
                "VISION_MAX_SIDE": "320",
                "VISION_MAX_NEW_TOKENS": "16",
            },
        ):
            settings = Settings()
            self.assertEqual(settings.vision_max_side, 320)
            self.assertEqual(settings.vision_max_new_tokens, 16)

    def test_settings_allows_chat_fallback_timeout_override(self):
        with patch("app.config.load_dotenv"), patch.dict(os.environ, {"CHAT_FALLBACK_TIMEOUT": "5"}):
            settings = Settings()
            self.assertEqual(settings.chat_fallback_timeout, 5.0)

    def test_settings_allows_weather_timeout_override(self):
        with patch("app.config.load_dotenv"), patch.dict(os.environ, {"WEATHER_TIMEOUT": "2.5"}):
            settings = Settings()
            self.assertEqual(settings.weather_timeout, 2.5)

    def test_install_module_paths_is_idempotent(self):
        with patch("app.config.load_dotenv"), patch.dict(os.environ, CONFIG_ENV_KEYS):
            settings = Settings()
            original_path = list(__import__("sys").path)
            try:
                settings.install_module_paths()
                settings.install_module_paths()
                face_path = str(settings.face_module_dir)

                self.assertEqual(__import__("sys").path.count(face_path), 1)
            finally:
                __import__("sys").path[:] = original_path


if __name__ == "__main__":
    unittest.main()
