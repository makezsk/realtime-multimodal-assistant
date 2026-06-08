# 轻量级 AI 智能语音助手

这个项目是一个可移植的 Python 语音助手模块，支持：

- 麦克风录音
- Vosk 本地中文语音识别
- DeepSeek API 中文连续对话
- Edge-TTS 语音合成
- 本地播放 AI 回复

默认 TTS 音色是 `zh-CN-XiaoxiaoNeural`。
DeepSeek 默认会按日常对话风格短答，并用 `DEEPSEEK_MAX_TOKENS=180` 限制单次回复长度。

## 目录结构

```text
voice_assistant/
  assistant.py   # 语音助手编排
  config.py      # 环境变量配置
  recorder.py    # 麦克风录音
  asr.py         # Vosk 识别
  chat.py        # DeepSeek 对话
  tts.py         # Edge-TTS 合成
  player.py      # 音频播放
main.py          # 命令行运行入口
web_main.py      # Web 窗口运行入口
```

## 使用方式

1. 创建并激活虚拟环境：

```powershell
python -m venv myvenv
.\myvenv\Scripts\Activate.ps1
```

2. 安装依赖：

```powershell
python -m pip install -r requirements.txt
```

请确认中文 Vosk 模型位于 `models/vosk-model-small-cn-0.22`。

3. 配置 DeepSeek：

```powershell
Copy-Item .env.example .env
```

然后编辑 `.env`，填写：

```text
DEEPSEEK_API_KEY=你的 DeepSeek API Key
```

4. 命令行运行：

```powershell
python main.py
```

按 Enter 开始一次录音，说完后等待识别、回复和播放；输入 `q` 退出。
程序会在终端显示 `录音中...`、`识别中...`、`识别到：...`、`AI回复：...` 等状态。

5. Web 窗口运行：

```powershell
python web_main.py
```

程序会启动本地服务并打开浏览器窗口。点击 `开始说话` 后，会通过本机麦克风录音，页面显示状态、识别文本和 AI 回复，语音回复仍通过本机播放器播放。

## 移植到其他项目

复制以下内容到新项目：

- `voice_assistant/`
- `requirements.txt`
- `.env.example`

然后在新项目里这样调用：

```python
from voice_assistant import VoiceAssistant

assistant = VoiceAssistant.from_env()
assistant.run_once()
```

也可以只复用某个组件，例如：

```python
from voice_assistant.tts import EdgeTTSClient

tts = EdgeTTSClient(voice="zh-CN-XiaoxiaoNeural")
tts.synthesize("你好，我是语音助手。", "reply.mp3")
```

## 注意事项

- `DEEPSEEK_API_KEY` 不要写死到代码里。
- Vosk 模型已经放在 `models/vosk-model-small-cn-0.22` 时不会联网下载语音识别模型。
- 麦克风录音需要系统允许终端或 Python 访问麦克风。
- Windows 上如果遇到 MME 录音错误，程序会优先改用 `Windows WASAPI` 麦克风；也可以运行 `python -m sounddevice` 找到麦克风编号，然后在 `.env` 里设置 `ASSISTANT_INPUT_DEVICE=编号`。
- Windows 会优先调用系统默认播放器播放 MP3；如果没有自动播放，请手动打开 `runtime/reply.mp3`。
