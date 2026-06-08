from __future__ import annotations

from app.config import Settings


FAST_VISION_PROMPT = "Describe this camera frame in one short sentence."


def _resize_for_vision(image_bgr, max_side: int):
    height, width = image_bgr.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image_bgr

    import cv2

    scale = max_side / longest
    target_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(image_bgr, target_size, interpolation=cv2.INTER_AREA)


class VisionAdapter:
    def __init__(self, settings: Settings) -> None:
        settings.install_module_paths()
        from camera_vlm.smolvlm_client import SmolVLMClient

        self.max_side = settings.vision_max_side
        self.client = SmolVLMClient(
            model_path=settings.vision_model_path,
            prompt=FAST_VISION_PROMPT,
            max_new_tokens=settings.vision_max_new_tokens,
        )

    def describe(self, image_bgr) -> str:
        import cv2

        image_bgr = _resize_for_vision(image_bgr, self.max_side)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return self.client.describe(image_rgb).strip()
