from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image


DEFAULT_PROMPT = "Describe this camera frame in one short English sentence."


class SmolVLMClient:
    """Lazy local SmolVLM inference client."""

    def __init__(
        self,
        model_path: str | Path = "models/SmolVLM-256M-Instruct",
        prompt: str = DEFAULT_PROMPT,
        max_new_tokens: int = 64,
        device: str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.device = device
        self._torch: Any | None = None
        self._processor: Any | None = None
        self._model: Any | None = None

    def describe(self, frame_rgb: Any) -> str:
        self._load()
        image = Image.fromarray(frame_rgb)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        prompt = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )
        inputs = self._processor(
            text=prompt,
            images=[image],
            return_tensors="pt",
        ).to(self._model.device)

        with self._torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        text = self._processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0]
        return self._clean(text)

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"模型目录不存在：{self.model_path}。请先运行 python scripts/download_model.py"
            )

        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self._torch = torch
        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if target_device == "cuda" else torch.float32

        self._processor = AutoProcessor.from_pretrained(self.model_path)
        self._model = AutoModelForVision2Seq.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(target_device)
        self._model.eval()

    @staticmethod
    def _clean(text: str) -> str:
        text = " ".join(text.replace("\n", " ").split())
        if "Assistant:" in text:
            text = text.rsplit("Assistant:", 1)[-1].strip()

        prefixes = ("Assistant:", "assistant:", "助手：", "回答：")
        for prefix in prefixes:
            if text.startswith(prefix):
                text = text[len(prefix) :].strip()
        return text or "暂未识别到明确内容"
