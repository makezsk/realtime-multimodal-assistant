from __future__ import annotations

import argparse
import json
import threading
import uuid
import webbrowser
from copy import deepcopy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from voice_assistant import AssistantConfig, ConfigError, VoiceAssistant


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self) -> str:
        job_id = uuid.uuid4().hex
        with self._lock:
            self._jobs[job_id] = {
                "id": job_id,
                "state": "running",
                "events": [],
                "result": None,
                "error": None,
            }
        return job_id

    def add_event(self, job_id: str, message: str) -> None:
        with self._lock:
            self._jobs[job_id]["events"].append(message)

    def complete(self, job_id: str, result: dict[str, str]) -> None:
        with self._lock:
            self._jobs[job_id]["state"] = "done"
            self._jobs[job_id]["result"] = result

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            self._jobs[job_id]["state"] = "error"
            self._jobs[job_id]["error"] = error

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return deepcopy(job) if job is not None else None


class AssistantWebApp:
    def __init__(self, assistant: VoiceAssistant) -> None:
        self.assistant = assistant
        self.jobs = JobStore()

    def start_turn(self) -> str:
        job_id = self.jobs.create()
        thread = threading.Thread(
            target=self._run_turn,
            args=(job_id,),
            daemon=True,
        )
        thread.start()
        return job_id

    def _run_turn(self, job_id: str) -> None:
        try:
            result = self.assistant.run_once(
                on_status=lambda text: self.jobs.add_event(job_id, text),
                on_transcribed=lambda text: self.jobs.add_event(
                    job_id, f"识别到：{text}"
                ),
                on_reply=lambda text: self.jobs.add_event(job_id, f"AI回复：{text}"),
            )
        except Exception as exc:
            self.jobs.fail(job_id, str(exc))
            return

        self.jobs.complete(
            job_id,
            {
                "user_text": result.user_text,
                "reply_text": result.reply_text,
                "input_audio": str(result.input_audio),
                "reply_audio": str(result.reply_audio),
            },
        )


def create_handler(app: AssistantWebApp) -> type[BaseHTTPRequestHandler]:
    class AssistantRequestHandler(BaseHTTPRequestHandler):
        server_version = "VoiceAssistantWeb/1.0"

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self._send_html(INDEX_HTML)
                return
            if path == "/api/health":
                self._send_json({"ok": True})
                return
            if path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                job = app.jobs.get(job_id)
                if job is None:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(job)
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/turn":
                self._discard_body()
                job_id = app.start_turn()
                self._send_json({"job_id": job_id}, HTTPStatus.ACCEPTED)
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _discard_body(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)

        def _send_html(self, html: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(
            self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK
        ) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return AssistantRequestHandler


def run_web_app(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    open_browser: bool = True,
) -> None:
    try:
        config = AssistantConfig.from_env()
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        print("请复制 .env.example 为 .env，并填写 DEEPSEEK_API_KEY。")
        raise SystemExit(1) from exc

    app = AssistantWebApp(VoiceAssistant.from_config(config))
    server = ThreadingHTTPServer((host, port), create_handler(app))
    url = f"http://{host}:{port}/"
    print(f"Web 语音助手已启动：{url}")
    print("按 Ctrl+C 停止服务。")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the web voice assistant.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    run_web_app(args.host, args.port, open_browser=not args.no_browser)
    return 0


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI 语音助手</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f4f7f8;
      --surface: #ffffff;
      --ink: #1f2a2e;
      --muted: #66757b;
      --line: #d7e0e3;
      --accent: #0f7b6c;
      --accent-dark: #0a5f54;
      --danger: #b44935;
      --user: #e9f6f2;
      --assistant: #f7f1e7;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--ink);
      font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif;
    }

    .app {
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr auto;
    }

    header {
      padding: 18px 24px;
      border-bottom: 1px solid var(--line);
      background: var(--surface);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }

    h1 {
      margin: 0;
      font-size: 22px;
      font-weight: 700;
      letter-spacing: 0;
    }

    .status {
      color: var(--muted);
      font-size: 14px;
      min-height: 20px;
      text-align: right;
    }

    main {
      width: min(980px, 100%);
      margin: 0 auto;
      padding: 22px 18px;
      display: grid;
      grid-template-rows: 1fr auto;
      gap: 16px;
    }

    .conversation {
      min-height: 420px;
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      overflow-y: auto;
    }

    .empty {
      color: var(--muted);
      height: 100%;
      min-height: 360px;
      display: grid;
      place-items: center;
      text-align: center;
    }

    .message {
      display: grid;
      gap: 6px;
      margin-bottom: 14px;
      max-width: 82%;
    }

    .message.user { margin-left: auto; }

    .role {
      color: var(--muted);
      font-size: 12px;
    }

    .bubble {
      border-radius: 8px;
      padding: 11px 13px;
      line-height: 1.55;
      word-break: break-word;
      border: 1px solid transparent;
    }

    .user .bubble {
      background: var(--user);
      border-color: #cde9df;
    }

    .assistant .bubble {
      background: var(--assistant);
      border-color: #eadbc5;
    }

    .events {
      min-height: 38px;
      color: var(--muted);
      font-size: 14px;
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .event-pill {
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 5px 10px;
      background: var(--surface);
    }

    footer {
      border-top: 1px solid var(--line);
      background: var(--surface);
      padding: 14px 18px;
    }

    .controls {
      width: min(980px, 100%);
      margin: 0 auto;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }

    .hint {
      color: var(--muted);
      font-size: 14px;
    }

    button {
      appearance: none;
      border: 0;
      border-radius: 8px;
      background: var(--accent);
      color: #fff;
      font-size: 16px;
      font-weight: 700;
      padding: 12px 22px;
      min-width: 132px;
      cursor: pointer;
    }

    button:hover { background: var(--accent-dark); }
    button:disabled {
      background: #9bb7b1;
      cursor: wait;
    }

    .error {
      color: var(--danger);
      font-weight: 600;
    }

    @media (max-width: 620px) {
      header {
        align-items: flex-start;
        flex-direction: column;
      }

      .status { text-align: left; }

      .message { max-width: 100%; }

      .controls {
        align-items: stretch;
        flex-direction: column;
      }

      button { width: 100%; }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <h1>AI 语音助手</h1>
      <div class="status" id="status">空闲</div>
    </header>

    <main>
      <section class="conversation" id="conversation">
        <div class="empty" id="empty">点击开始说话，完成一轮语音对话。</div>
      </section>
      <section class="events" id="events"></section>
    </main>

    <footer>
      <div class="controls">
        <div class="hint">使用本机麦克风录音，回复会通过本机播放器播放。</div>
        <button id="talkButton" type="button">开始说话</button>
      </div>
    </footer>
  </div>

  <script>
    const talkButton = document.getElementById("talkButton");
    const statusEl = document.getElementById("status");
    const eventsEl = document.getElementById("events");
    const conversationEl = document.getElementById("conversation");
    const emptyEl = document.getElementById("empty");
    let currentJobId = null;
    let lastEventCount = 0;

    function setStatus(text, isError = false) {
      statusEl.textContent = text;
      statusEl.className = isError ? "status error" : "status";
    }

    function appendEvent(text) {
      const pill = document.createElement("span");
      pill.className = "event-pill";
      pill.textContent = text;
      eventsEl.appendChild(pill);
    }

    function addMessage(role, text) {
      if (emptyEl) emptyEl.remove();
      const wrapper = document.createElement("article");
      wrapper.className = `message ${role === "你" ? "user" : "assistant"}`;
      const roleEl = document.createElement("div");
      roleEl.className = "role";
      roleEl.textContent = role;
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.textContent = text;
      wrapper.appendChild(roleEl);
      wrapper.appendChild(bubble);
      conversationEl.appendChild(wrapper);
      conversationEl.scrollTop = conversationEl.scrollHeight;
    }

    async function startTurn() {
      talkButton.disabled = true;
      eventsEl.replaceChildren();
      lastEventCount = 0;
      setStatus("准备开始...");
      const response = await fetch("/api/turn", { method: "POST" });
      if (!response.ok) {
        setStatus("启动失败", true);
        talkButton.disabled = false;
        return;
      }
      const data = await response.json();
      currentJobId = data.job_id;
      pollJob();
    }

    async function pollJob() {
      if (!currentJobId) return;
      const response = await fetch(`/api/jobs/${currentJobId}`);
      const job = await response.json();
      if (!response.ok) {
        setStatus(job.error || "任务不存在", true);
        talkButton.disabled = false;
        return;
      }

      job.events.slice(lastEventCount).forEach(appendEvent);
      lastEventCount = job.events.length;
      if (job.events.length) setStatus(job.events[job.events.length - 1]);

      if (job.state === "running") {
        setTimeout(pollJob, 600);
        return;
      }

      if (job.state === "done") {
        addMessage("你", job.result.user_text);
        addMessage("助手", job.result.reply_text);
        setStatus("空闲");
      } else {
        setStatus(job.error || "本轮失败", true);
        appendEvent(job.error || "本轮失败");
      }

      talkButton.disabled = false;
      currentJobId = null;
    }

    talkButton.addEventListener("click", () => {
      startTurn().catch(error => {
        setStatus(error.message || "请求失败", true);
        talkButton.disabled = false;
      });
    });
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
