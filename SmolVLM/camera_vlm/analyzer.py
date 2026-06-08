from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from typing import Callable, Protocol


class Executor(Protocol):
    def submit(self, fn: Callable[[object], str], *args: object) -> Future[str]:
        ...


class FrameAnalyzer:
    """Schedules frame analysis without blocking the camera loop."""

    def __init__(
        self,
        infer: Callable[[object], str],
        interval_seconds: float = 2.0,
        executor: Executor | None = None,
        initial_description: str = "正在分析画面...",
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than 0")

        self._infer = infer
        self._interval_seconds = interval_seconds
        self._executor = executor or ThreadPoolExecutor(max_workers=1)
        self._description = initial_description
        self._last_submit_at: float | None = None
        self._future: Future[str] | None = None
        self._lock = Lock()

    def maybe_submit(self, frame: object, now: float | None = None) -> bool:
        """Submit a frame when the interval has elapsed and no job is active."""
        timestamp = time.monotonic() if now is None else now

        with self._lock:
            self._collect_completed_locked()

            if self._future is not None and not self._future.done():
                return False

            if (
                self._last_submit_at is not None
                and timestamp - self._last_submit_at < self._interval_seconds
            ):
                return False

            self._future = self._executor.submit(self._infer, frame)
            self._last_submit_at = timestamp
            self._collect_completed_locked()
            return True

    def poll_description(self) -> str:
        """Return the latest completed description."""
        with self._lock:
            self._collect_completed_locked()
            return self._description

    def _collect_completed_locked(self) -> None:
        if self._future is None or not self._future.done():
            return

        try:
            description = self._future.result()
        except Exception as exc:  # pragma: no cover - defensive UI fallback
            description = f"视觉理解失败：{exc}"

        self._description = description.strip() or "暂未识别到明确内容"
        self._future = None
