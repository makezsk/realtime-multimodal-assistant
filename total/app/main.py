from __future__ import annotations

from dataclasses import asdict, is_dataclass
from functools import partial
from pathlib import Path
from subprocess import CalledProcessError, run
from anyio import to_thread
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.adapters.base import DisabledFaceAdapter, DisabledVisionAdapter, DisabledVoiceAdapter, DisabledWeatherAdapter
from app.adapters.face import FaceAdapter
from app.adapters.vision import VisionAdapter
from app.adapters.weather import WeatherAdapter
from app.adapters.voice import VoiceAdapter
from app.config import Settings
from app.orchestrator import Orchestrator


settings = Settings()
app = FastAPI(title="Realtime Multimodal Assistant")


def to_json(value):
    if is_dataclass(value):
        return asdict(value)
    return value


def build_orchestrator() -> Orchestrator:
    try:
        face_adapter = FaceAdapter(settings)
    except Exception:
        face_adapter = DisabledFaceAdapter()

    try:
        vision_adapter = VisionAdapter(settings)
    except Exception:
        vision_adapter = DisabledVisionAdapter()

    try:
        voice_adapter = VoiceAdapter(settings)
    except Exception:
        voice_adapter = DisabledVoiceAdapter()

    try:
        weather_adapter = WeatherAdapter(timeout=settings.weather_timeout)
    except Exception:
        weather_adapter = DisabledWeatherAdapter()

    return Orchestrator(
        face_adapter=face_adapter,
        vision_adapter=vision_adapter,
        voice_adapter=voice_adapter,
        weather_adapter=weather_adapter,
        face_interval_seconds=settings.face_interval_seconds,
        vision_interval_seconds=settings.vision_interval_seconds,
    )


@app.on_event("startup")
def startup() -> None:
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    settings.reply_dir.mkdir(parents=True, exist_ok=True)
    if not hasattr(app.state, "orchestrator"):
        app.state.orchestrator = build_orchestrator()


def get_orchestrator() -> Orchestrator:
    if not hasattr(app.state, "orchestrator"):
        app.state.orchestrator = build_orchestrator()
    return app.state.orchestrator


async def decode_image_upload(frame: UploadFile):
    import cv2
    import numpy as np

    payload = await frame.read()
    data = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法解码上传的图片帧。")
    return image


async def save_audio_upload(audio: UploadFile) -> Path:
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(audio.filename or "input.webm").suffix.lower() or ".webm"
    input_path = settings.runtime_dir / f"upload_{uuid4().hex}{suffix}"
    input_path.write_bytes(await audio.read())
    return input_path


def _safe_registration_stem(name: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in name.strip())
    return cleaned[:32] or "person"


async def save_face_photo_upload(name: str, photo: UploadFile) -> Path:
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="请输入要注册的人名。")

    suffix = Path(photo.filename or "face.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        suffix = ".jpg"

    upload_dir = settings.runtime_dir / "registered_faces"
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / f"{_safe_registration_stem(clean_name)}_{uuid4().hex}{suffix}"
    path.write_bytes(await photo.read())
    return path


def normalize_audio_file(input_path: Path) -> Path:
    if input_path.suffix.lower() == ".wav":
        return input_path

    output_path = input_path.with_suffix(".wav")
    try:
        run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(input_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail="服务器未安装 ffmpeg，无法转换浏览器录音格式。") from exc
    except CalledProcessError as exc:
        detail = exc.stderr.strip() or "浏览器录音格式转换失败。"
        raise HTTPException(status_code=400, detail=detail) from exc

    return output_path


@app.post("/api/frame")
async def analyze_frame(frame: UploadFile = File(...)):
    image = await decode_image_upload(frame)
    state = get_orchestrator().analyze_frame(image, include_vision=False)
    return to_json(state)


@app.post("/api/vision-frame")
async def describe_frame(frame: UploadFile = File(...)):
    image = await decode_image_upload(frame)
    state = get_orchestrator().describe_frame(image)
    return to_json(state)


@app.post("/api/voice-turn")
async def voice_turn(audio: UploadFile = File(...)):
    try:
        input_path = await save_audio_upload(audio)
        normalized_audio = normalize_audio_file(input_path)
        result = await to_thread.run_sync(get_orchestrator().chat_with_audio, normalized_audio)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return to_json(result)


@app.post("/api/register-face")
async def register_face(
    name: str = Form(...),
    replace: bool = Form(False),
    photo: UploadFile = File(...),
):
    try:
        photo_path = await save_face_photo_upload(name, photo)
        result = await to_thread.run_sync(
            partial(get_orchestrator().register_face, name.strip(), [photo_path], replace=replace)
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return to_json(result)


@app.get("/api/state")
def state():
    return to_json(get_orchestrator().get_state())


@app.get("/runtime/{filename}")
def runtime_file(filename: str):
    path = settings.reply_dir / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="音频文件不存在。")
    return FileResponse(path)


static_dir = Path(__file__).parent / "static"
app.mount("/", StaticFiles(directory=static_dir, html=True, check_dir=False), name="static")
