import unittest

from voice_assistant.web_server import JobStore


class JobStoreTests(unittest.TestCase):
    def test_job_store_tracks_status_events_and_result(self):
        store = JobStore()

        job_id = store.create()
        store.add_event(job_id, "录音中...")
        store.complete(
            job_id,
            {
                "user_text": "你好",
                "reply_text": "你好呀",
                "input_audio": "runtime/input.wav",
                "reply_audio": "runtime/reply.mp3",
            },
        )

        job = store.get(job_id)

        self.assertEqual(job["state"], "done")
        self.assertEqual(job["events"], ["录音中..."])
        self.assertEqual(job["result"]["user_text"], "你好")

    def test_job_store_tracks_errors(self):
        store = JobStore()

        job_id = store.create()
        store.fail(job_id, "麦克风不可用")

        job = store.get(job_id)

        self.assertEqual(job["state"], "error")
        self.assertEqual(job["error"], "麦克风不可用")


if __name__ == "__main__":
    unittest.main()
