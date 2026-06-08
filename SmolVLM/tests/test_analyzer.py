import unittest


class ImmediateFuture:
    def __init__(self, result):
        self._result = result

    def done(self):
        return True

    def result(self):
        return self._result


class ImmediateExecutor:
    def __init__(self):
        self.submitted = []

    def submit(self, fn, *args):
        self.submitted.append((fn, args))
        return ImmediateFuture(fn(*args))


class PendingFuture:
    def __init__(self):
        self._done = False
        self._result = None

    def done(self):
        return self._done

    def result(self):
        return self._result

    def complete(self, result):
        self._result = result
        self._done = True


class PendingExecutor:
    def __init__(self):
        self.future = PendingFuture()
        self.submitted = []

    def submit(self, fn, *args):
        self.submitted.append((fn, args))
        return self.future


class FrameAnalyzerTests(unittest.TestCase):
    def test_analyzes_first_frame_and_respects_interval(self):
        from camera_vlm.analyzer import FrameAnalyzer

        executor = ImmediateExecutor()
        analyzer = FrameAnalyzer(
            infer=lambda frame: f"看到：{frame}",
            interval_seconds=2.0,
            executor=executor,
        )

        self.assertTrue(analyzer.maybe_submit("frame-1", now=10.0))
        self.assertEqual(analyzer.poll_description(), "看到：frame-1")

        self.assertFalse(analyzer.maybe_submit("frame-2", now=11.0))
        self.assertEqual(len(executor.submitted), 1)

        self.assertTrue(analyzer.maybe_submit("frame-3", now=12.0))
        self.assertEqual(analyzer.poll_description(), "看到：frame-3")

    def test_does_not_queue_new_frame_while_previous_inference_is_running(self):
        from camera_vlm.analyzer import FrameAnalyzer

        executor = PendingExecutor()
        analyzer = FrameAnalyzer(
            infer=lambda frame: f"描述 {frame}",
            interval_seconds=0.1,
            executor=executor,
        )

        self.assertTrue(analyzer.maybe_submit("slow-frame", now=1.0))
        self.assertFalse(analyzer.maybe_submit("new-frame", now=2.0))
        self.assertEqual(analyzer.poll_description(), "正在分析画面...")

        executor.future.complete("描述 slow-frame")

        self.assertEqual(analyzer.poll_description(), "描述 slow-frame")
        self.assertTrue(analyzer.maybe_submit("next-frame", now=2.1))


if __name__ == "__main__":
    unittest.main()
