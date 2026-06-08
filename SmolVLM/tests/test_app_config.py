import unittest

import numpy as np


class AppConfigTests(unittest.TestCase):
    def test_default_prompt_requests_english_output(self):
        from camera_vlm.smolvlm_client import DEFAULT_PROMPT

        self.assertIn("English", DEFAULT_PROMPT)
        self.assertNotIn("中文", DEFAULT_PROMPT)

    def test_horizontal_flip_corrects_mirrored_frame(self):
        from camera_vlm.app import prepare_frame

        frame = np.array([[[1, 0, 0], [2, 0, 0], [3, 0, 0]]], dtype=np.uint8)

        flipped = prepare_frame(frame, flip_horizontal=True)
        unchanged = prepare_frame(frame, flip_horizontal=False)

        self.assertEqual(flipped[0, 0, 0], 3)
        self.assertEqual(flipped[0, 2, 0], 1)
        self.assertEqual(unchanged[0, 0, 0], 1)
        self.assertEqual(unchanged[0, 2, 0], 3)


if __name__ == "__main__":
    unittest.main()
