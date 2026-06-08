# 实时摄像头视觉理解模块

这个项目使用 OpenCV 打开摄像头，按固定间隔截取画面，并用本地 SmolVLM 生成英文画面描述。模型推理在后台线程执行，摄像头窗口会持续刷新。

## 目录

- `camera_vlm/`：实时摄像头、中文字幕叠加、SmolVLM 调用与调度逻辑
- `scripts/download_model.py`：下载模型到项目内 `models/`
- `run_camera.py`：启动入口
- `tests/`：核心非阻塞调度测试

## 安装

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果要使用 CPU 推理，首次生成描述可能较慢；有 NVIDIA GPU 时 PyTorch 会自动优先使用 CUDA。

## 下载模型

```powershell
.\.venv\Scripts\python.exe scripts\download_model.py
```

默认下载：

```text
HuggingFaceTB/SmolVLM-256M-Instruct -> models/SmolVLM-256M-Instruct
```

## 运行

```powershell
.\.venv\Scripts\python.exe run_camera.py --interval 2
```

常用参数：

- `--camera 0`：摄像头编号
- `--interval 2`：每 2 秒识别一次
- `--model-path models/SmolVLM-256M-Instruct`：本地模型目录
- `--prompt "Describe this camera frame in one short English sentence."`：自定义提示词
- `--no-flip`：关闭水平翻转。默认会水平翻转一次，用来校正部分摄像头的镜像画面。

窗口中按 `q` 或 `Esc` 退出。

## 后续扩展

当前结构把摄像头循环、推理调度和模型客户端分开了：

- 接入 DeepSeek：在 `SmolVLMClient.describe()` 后追加文本润色或任务规划
- 接入人脸识别：在 `FrameAnalyzer` 前增加人脸检测模块，或把检测结果拼进 prompt
- 接入语音助手：读取 `FrameAnalyzer.poll_description()` 的结果交给 TTS 或对话系统
