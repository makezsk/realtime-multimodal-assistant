const video = document.querySelector("#camera");
const capture = document.querySelector("#capture");
const overlay = document.querySelector("#overlay");
const sceneCaption = document.querySelector("#sceneCaption");
const recordButton = document.querySelector("#record");
const player = document.querySelector("#player");
const registerForm = document.querySelector("#registerForm");
const registerButton = document.querySelector("#registerButton");
const registerMessage = document.querySelector("#registerMessage");
const identity = document.querySelector("#identity");
const scene = document.querySelector("#scene");
const transcript = document.querySelector("#transcript");
const reply = document.querySelector("#reply");
const statusText = document.querySelector("#status");

let mediaRecorder = null;
let chunks = [];
let stream = null;
let frameInFlight = false;
let visionInFlight = false;
let latestState = null;

function setStatus(text) {
  statusText.textContent = text;
}

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
  video.srcObject = stream;
  setStatus("摄像头已启动");
}

function updateState(state) {
  latestState = state;
  identity.textContent = state.best_identity || "未识别";
  scene.textContent = state.scene_description || "暂无画面描述";
  sceneCaption.textContent = state.scene_description || "等待画面理解";
  transcript.textContent = state.user_text || "等待录音";
  reply.textContent = state.reply_text || "等待回复";
  setStatus(state.status || "idle");
  drawFaces(state.faces || []);
}

function drawFaces(faces) {
  const ctx = overlay.getContext("2d");
  overlay.width = overlay.clientWidth;
  overlay.height = overlay.clientHeight;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  ctx.strokeStyle = "#24c6a8";
  ctx.fillStyle = "#24c6a8";
  ctx.lineWidth = 2;

  faces.forEach((face) => {
    const scaleX = overlay.width / Math.max(1, video.videoWidth);
    const scaleY = overlay.height / Math.max(1, video.videoHeight);
    const [x1, y1, x2, y2] = face.bbox;
    const left = x1 * scaleX;
    const top = y1 * scaleY;
    const width = Math.max(0, (x2 - x1) * scaleX);
    const height = Math.max(0, (y2 - y1) * scaleY);
    ctx.strokeRect(left, top, width, height);
    ctx.fillText(`${face.name} ${Number(face.score).toFixed(2)}`, left, Math.max(14, top - 4));
  });
}

function captureFrameBlob(maxWidth = video.videoWidth) {
  const scale = Math.min(1, maxWidth / Math.max(1, video.videoWidth));
  capture.width = Math.max(1, Math.round(video.videoWidth * scale));
  capture.height = Math.max(1, Math.round(video.videoHeight * scale));
  const ctx = capture.getContext("2d");
  ctx.save();
  ctx.translate(capture.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, capture.width, capture.height);
  ctx.restore();

  return new Promise((resolve) => {
    capture.toBlob(resolve, "image/jpeg", 0.8);
  });
}

async function postFrame(endpoint, maxWidth) {
  const blob = await captureFrameBlob(maxWidth);
  if (!blob) return null;
  const form = new FormData();
  form.append("frame", blob, "frame.jpg");
  const response = await fetch(endpoint, { method: "POST", body: form });
  if (!response.ok) return null;
  return response.json();
}

async function submitFrame() {
  if (!video.videoWidth || frameInFlight) return;
  frameInFlight = true;
  try {
    const state = await postFrame("/api/frame", 640);
    if (state) updateState(state);
  } catch (error) {
    setStatus(`人脸识别失败：${error.message}`);
  } finally {
    frameInFlight = false;
  }
}

async function submitVisionFrame() {
  if (!video.videoWidth || visionInFlight) return;
  visionInFlight = true;
  sceneCaption.textContent = "正在理解画面...";
  try {
    const state = await postFrame("/api/vision-frame", 320);
    if (state) updateState(state);
  } catch (error) {
    setStatus(`画面理解失败：${error.message}`);
  } finally {
    visionInFlight = false;
  }
}

function startRecording() {
  chunks = [];
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.ondataavailable = (event) => {
    if (event.data.size > 0) chunks.push(event.data);
  };
  mediaRecorder.onstop = uploadRecording;
  mediaRecorder.start();
  recordButton.textContent = "结束录音";
  recordButton.classList.add("recording");
  setStatus("录音中");
}

async function uploadRecording() {
  const blob = new Blob(chunks, { type: mediaRecorder.mimeType || "audio/webm" });
  const form = new FormData();
  form.append("audio", blob, "recording.webm");
  setStatus("识别与生成中");
  const response = await fetch("/api/voice-turn", { method: "POST", body: form });
  if (!response.ok) {
    const error = await response.json();
    setStatus(error.detail || "语音对话失败");
    return;
  }
  const result = await response.json();
  updateState(result.state);
  player.src = result.audio_url;
  await player.play();
}

async function registerFace(event) {
  event.preventDefault();
  const form = new FormData(registerForm);
  const name = String(form.get("name") || "").trim();
  const photo = form.get("photo");
  if (!name || !(photo instanceof File) || photo.size === 0) {
    registerMessage.textContent = "请填写姓名并选择照片";
    return;
  }

  registerButton.disabled = true;
  registerMessage.textContent = "正在注册...";
  setStatus("注册人脸中");

  try {
    const response = await fetch("/api/register-face", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "注册失败");
    }

    updateState(payload.state);
    registerMessage.textContent = `已注册 ${payload.user_name}，新增 ${payload.added_count} 张样本`;
  } catch (error) {
    registerMessage.textContent = error.message;
    setStatus("注册失败");
  } finally {
    registerButton.disabled = false;
  }
}

recordButton.addEventListener("click", () => {
  if (!stream) return;
  if (!mediaRecorder || mediaRecorder.state === "inactive") {
    startRecording();
  } else {
    mediaRecorder.stop();
    recordButton.textContent = "开始录音";
    recordButton.classList.remove("recording");
  }
});

registerForm.addEventListener("submit", registerFace);

startCamera()
  .then(() => {
    setInterval(submitFrame, 900);
    setInterval(submitVisionFrame, 2000);
  })
  .catch((error) => setStatus(`摄像头或麦克风不可用：${error.message}`));
