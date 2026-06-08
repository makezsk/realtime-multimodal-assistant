from __future__ import annotations

import re
from typing import Any


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_WORDS = ("天气", "气温", "温度", "下雨", "降雨", "冷不冷", "热不热", "风大")
QUESTION_FILLERS = (
    "请问",
    "帮我查一下",
    "帮我查",
    "查询",
    "查一下",
    "今天",
    "现在",
    "当前",
    "实时",
    "的",
)
QUESTION_TAILS = ("天气如何", "天气怎么样", "天气", "气温多少", "温度多少", "气温", "温度", "会不会下雨", "下雨吗")


def extract_weather_location(text: str) -> str | None:
    clean = re.sub(r"[，。！？?、,.!]", "", text).strip()
    if not clean or not any(word in clean for word in WEATHER_WORDS):
        return None

    location = clean
    for filler in QUESTION_FILLERS:
        location = location.replace(filler, "")
    for tail in QUESTION_TAILS:
        location = location.replace(tail, "")

    location = location.strip()
    return location or None


def _weather_code_text(code: int | None) -> str:
    if code is None:
        return "天气状况未知"
    if code == 0:
        return "晴"
    if code in {1, 2}:
        return "少云"
    if code == 3:
        return "阴"
    if code in {45, 48}:
        return "有雾"
    if code in {51, 53, 55, 56, 57}:
        return "毛毛雨"
    if code in {61, 63, 65, 66, 67, 80, 81, 82}:
        return "有雨"
    if code in {71, 73, 75, 77, 85, 86}:
        return "有雪"
    if code in {95, 96, 99}:
        return "雷雨"
    return "天气状况未知"


def _fmt(value: Any, unit: str = "") -> str:
    if value is None:
        return "未知"
    return f"{value}{unit}"


class WeatherAdapter:
    def __init__(self, client: Any | None = None, timeout: float = 5.0) -> None:
        if client is None:
            import httpx

            client = httpx.Client(trust_env=False)
        self.client = client
        self.timeout = timeout

    def answer(self, user_text: str) -> str | None:
        location = extract_weather_location(user_text)
        if not location:
            return None

        try:
            place = self._geocode(location)
            weather = self._current_weather(place["latitude"], place["longitude"])
        except Exception:
            return f"我暂时查不到{location}的实时天气，请稍后再试。"

        current = weather.get("current", {})
        units = weather.get("current_units", {})
        temperature = _fmt(current.get("temperature_2m"), units.get("temperature_2m", "°C"))
        feels_like = _fmt(current.get("apparent_temperature"), units.get("apparent_temperature", "°C"))
        humidity = _fmt(current.get("relative_humidity_2m"), units.get("relative_humidity_2m", "%"))
        precipitation = _fmt(current.get("precipitation"), units.get("precipitation", "mm"))
        wind_speed = _fmt(current.get("wind_speed_10m"), units.get("wind_speed_10m", "km/h"))
        weather_text = _weather_code_text(current.get("weather_code"))
        city_name = place.get("name") or location

        return (
            f"{city_name}当前天气：{weather_text}，气温 {temperature}，"
            f"体感 {feels_like}，湿度 {humidity}，降水 {precipitation}，风速 {wind_speed}。"
        )

    def _geocode(self, location: str) -> dict[str, Any]:
        response = self.client.get(
            GEOCODING_URL,
            params={"name": location, "count": 1, "language": "zh", "format": "json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        results = response.json().get("results") or []
        if not results:
            raise ValueError(f"找不到城市：{location}")
        return results[0]

    def _current_weather(self, latitude: float, longitude: float) -> dict[str, Any]:
        response = self.client.get(
            FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": ",".join(
                    [
                        "temperature_2m",
                        "apparent_temperature",
                        "relative_humidity_2m",
                        "precipitation",
                        "weather_code",
                        "wind_speed_10m",
                    ]
                ),
                "timezone": "auto",
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()
