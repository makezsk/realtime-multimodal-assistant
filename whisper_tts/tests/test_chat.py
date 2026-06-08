from voice_assistant.chat import DeepSeekChatClient


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.calls = []

    def post(self, url, headers, json, timeout):
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": f"回复：{json['messages'][-1]['content']}",
                        }
                    }
                ]
            }
        )


def test_deepseek_chat_posts_expected_payload_and_returns_reply():
    session = FakeSession()
    client = DeepSeekChatClient(
        api_key="sk-test",
        model="deepseek-chat",
        base_url="https://api.deepseek.com",
        session=session,
    )

    reply = client.ask("你好")

    assert reply == "回复：你好"
    call = session.calls[0]
    assert call["url"] == "https://api.deepseek.com/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-test"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["json"]["model"] == "deepseek-chat"
    assert call["json"]["messages"][-1] == {"role": "user", "content": "你好"}


def test_deepseek_chat_keeps_conversation_history():
    session = FakeSession()
    client = DeepSeekChatClient(
        api_key="sk-test",
        model="deepseek-chat",
        base_url="https://api.deepseek.com",
        session=session,
    )

    client.ask("第一句")
    client.ask("第二句")

    second_messages = session.calls[1]["json"]["messages"]
    assert second_messages[-4:] == [
        {"role": "user", "content": "第一句"},
        {"role": "assistant", "content": "回复：第一句"},
        {"role": "user", "content": "第二句"},
    ]
