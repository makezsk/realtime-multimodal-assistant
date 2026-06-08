from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageDraw, ImageFont


FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
]


def draw_chinese_caption(
    frame_bgr: Any,
    text: str,
    font_size: int = 28,
) -> Any:
    """Draw a readable Chinese caption over an OpenCV BGR frame."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image, "RGBA")
    font = _load_font(font_size)

    padding = 14
    max_width = image.width - padding * 2
    lines = _wrap_text(text, draw, font, max_width)
    line_height = font_size + 8
    box_height = padding * 2 + line_height * len(lines)
    top = image.height - box_height

    draw.rectangle((0, top, image.width, image.height), fill=(0, 0, 0, 150))
    y = top + padding
    for line in lines:
        draw.text((padding, y), line, fill=(255, 255, 255, 255), font=font)
        y += line_height

    return cv2.cvtColor(__import__("numpy").array(image), cv2.COLOR_RGB2BGR)


def _load_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), font_size)
    return ImageFont.load_default()


def _wrap_text(
    text: str,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        trial = current + char
        width = draw.textbbox((0, 0), trial, font=font)[2]
        if width <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = char
    if current:
        lines.append(current)
    return lines[-2:] or ["正在分析画面..."]
