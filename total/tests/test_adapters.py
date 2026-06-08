import unittest
from pathlib import Path

from app.adapters.face import _map_face_result
from app.adapters.vision import _resize_for_vision
from app.adapters.weather import WeatherAdapter, extract_weather_location
from app.adapters.voice import (
    FALLBACK_REPLY,
    _ask_with_fallback,
    _disable_environment_proxy,
    _reply_audio_name,
)


class RawFace:
    user_name = "ZSK"
    score = 0.88
    bbox = [10.2, 20.8, 30.1, 40.9]


class AdapterTest(unittest.TestCase):
    def test_map_face_result_normalizes_existing_result_shape(self):
        result = _map_face_result(RawFace())

        self.assertEqual(result.name, "ZSK")
        self.assertEqual(result.score, 0.88)
        self.assertEqual(result.bbox, [10, 20, 30, 40])
        self.assertFalse(result.is_unknown)

    def test_reply_audio_name_has_mp3_suffix(self):
        path = _reply_audio_name(Path("runtime/replies"), "hello")

        self.assertEqual(path.parent, Path("runtime/replies"))
        self.assertEqual(path.suffix, ".mp3")
        self.assertTrue(path.name.startswith("reply_"))

    def test_resize_for_vision_limits_long_side(self):
        import numpy as np

        image = np.zeros((720, 1280, 3), dtype=np.uint8)

        resized = _resize_for_vision(image, max_side=256)

        self.assertEqual(max(resized.shape[:2]), 256)
        self.assertEqual(resized.shape[2], 3)

    def test_resize_for_vision_keeps_small_images_unchanged(self):
        import numpy as np

        image = np.zeros((120, 160, 3), dtype=np.uint8)

        resized = _resize_for_vision(image, max_side=256)

        self.assertIs(resized, image)

    def test_disable_environment_proxy_turns_off_requests_env_proxy(self):
        class Session:
            trust_env = True

        session = Session()

        _disable_environment_proxy(session)

        self.assertFalse(session.trust_env)

    def test_ask_with_fallback_returns_local_reply_on_chat_error(self):
        class BrokenChat:
            def ask(self, text):
                raise TimeoutError("deepseek timeout")

        reply = _ask_with_fallback(BrokenChat(), "用户问题")

        self.assertEqual(reply, FALLBACK_REPLY)

    def test_extract_weather_location_from_chinese_question(self):
        self.assertEqual(extract_weather_location("北京的天气如何"), "北京")
        self.assertEqual(extract_weather_location("帮我查一下上海今天气温多少"), "上海")
        self.assertIsNone(extract_weather_location("我现在在做什么"))

    def test_weather_adapter_formats_current_weather_reply(self):
        class FakeClient:
            def get(self, url, params=None, timeout=None):
                class Response:
                    def __init__(self, payload):
                        self._payload = payload

                    def raise_for_status(self):
                        return None

                    def json(self):
                        return self._payload

                if "geocoding" in url:
                    return Response({"results": [{"name": "北京", "latitude": 39.9, "longitude": 116.4}]})
                return Response(
                    {
                        "current": {
                            "temperature_2m": 28.4,
                            "apparent_temperature": 30.1,
                            "relative_humidity_2m": 45,
                            "precipitation": 0,
                            "weather_code": 1,
                            "wind_speed_10m": 9.6,
                        },
                        "current_units": {
                            "temperature_2m": "°C",
                            "apparent_temperature": "°C",
                            "relative_humidity_2m": "%",
                            "precipitation": "mm",
                            "wind_speed_10m": "km/h",
                        },
                    }
                )

        adapter = WeatherAdapter(client=FakeClient(), timeout=1)

        reply = adapter.answer("北京的天气如何")

        self.assertIn("北京当前天气", reply)
        self.assertIn("28.4°C", reply)
        self.assertIn("少云", reply)
        self.assertIn("风速 9.6km/h", reply)

    def test_weather_adapter_disables_environment_proxy_for_default_http_client(self):
        adapter = WeatherAdapter(timeout=1)

        self.assertFalse(adapter.client.trust_env)


if __name__ == "__main__":
    unittest.main()
