from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from camera_vlm.analyzer import FrameAnalyzer
from camera_vlm.overlay import draw_chinese_caption
from camera_vlm.smolvlm_client import DEFAULT_PROMPT, SmolVLMClient


def run_camera_app(
    camera_index: int = 0,
    interval_seconds: float = 2.0,
    model_path: str | Path = "models/SmolVLM-256M-Instruct",
    prompt: str = DEFAULT_PROMPT,
    flip_horizontal: bool = True,
    window_name: str = "SmolVLM Camera Understanding",
) -> None:
    client = SmolVLMClient(model_path=model_path, prompt=prompt)
    analyzer = FrameAnalyzer(client.describe, interval_seconds=interval_seconds)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头：{camera_index}")

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_bgr = prepare_frame(frame_bgr, flip_horizontal=flip_horizontal)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            analyzer.maybe_submit(frame_rgb.copy())
            caption = analyzer.poll_description()
            output = draw_chinese_caption(frame_bgr, caption)

            cv2.imshow(window_name, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def prepare_frame(frame_bgr, flip_horizontal: bool = True):
    if flip_horizontal:
        return cv2.flip(frame_bgr, 1)
    return frame_bgr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="实时摄像头 SmolVLM 视觉理解")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--interval", type=float, default=2.0, help="识别间隔秒数")
    parser.add_argument(
        "--model-path",
        default="models/SmolVLM-256M-Instruct",
        help="本地 SmolVLM 模型目录",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="视觉理解提示词")
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="不做水平翻转。如果你的摄像头画面本来就是正常方向，可以打开这个选项。",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_camera_app(
        camera_index=args.camera,
        interval_seconds=args.interval,
        model_path=args.model_path,
        prompt=args.prompt,
        flip_horizontal=not args.no_flip,
    )


if __name__ == "__main__":
    main()
