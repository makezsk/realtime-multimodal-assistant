from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class DeepSeekError(RuntimeError):
    """Raised when DeepSeek returns an unusable response."""


@dataclass
class DeepSeekChatClient:
    api_key: str
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com"
    timeout: float = 60.0
    max_tokens: int = 180
    system_prompt: str | None = None
    session: Any | None = None
    history: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if self.session is None:
            try:
                import requests
            except ImportError as exc:
                raise DeepSeekError(
                    "requests is required for DeepSeekChatClient. "
                    "Install dependencies from requirements.txt."
                ) from exc

            self.session = requests.Session()

    def ask(self, user_text: str) -> str:
        clean_text = user_text.strip()
        if not clean_text:
            raise ValueError("Cannot send empty text to DeepSeek.")

        messages = self._build_messages(clean_text)
        response = self.session.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": self.max_tokens,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        reply = self._extract_reply(response.json())

        self.history.append({"role": "user", "content": clean_text})
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self) -> None:
        self.history.clear()

    def _build_messages(self, user_text: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_text})
        return messages

    @staticmethod
    def _extract_reply(payload: dict[str, Any]) -> str:
        try:
            reply = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise DeepSeekError(f"Unexpected DeepSeek response: {payload!r}") from exc

        clean_reply = str(reply).strip()
        if not clean_reply:
            raise DeepSeekError("DeepSeek returned an empty reply.")
        return clean_reply
