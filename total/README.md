# 基于轻量多模态大模型的实时智能交互助手

本项目是一个 Web 端实时智能交互助手。系统不合并已有三个独立模块源码，而是在 `total` 目录中新增统一后端、总控层和 Web 前端，通过适配器接口调度人脸识别、视觉理解、智能语音对话三个模块。

## 1. 项目目标

系统面向摄像头和麦克风输入，实现以下能力：

- 摄像头实时画面显示
- 人脸身份识别
- 浏览器上传照片注册新人脸
- 当前画面内容理解
- 录音式实时语音对话
- AI 文本回复与语音播放
- 身份、画面、语音三类上下文融合
- 实时天气查询与语音播报

## 2. 系统架构

```text
Web 前端
  |
FastAPI 后端
  |
Orchestrator 总控层
  |
统一适配器接口
  |-- 人脸识别模块 people_face
  |-- 视觉理解模块 SmolVLM
  |-- 智能语音对话模块 whisper_tts
```

设计原则：

- 三个已有模块保持独立，不复制、不合并源码。
- `total` 只负责统一入口、接口封装、状态管理和页面交互。
- 总控层维护统一状态，包括当前身份、画面描述、语音识别文本、AI 回复和错误信息。
- Web 前端只访问 `total` 后端接口，不直接调用任何子模块。

## 3. 三个独立模块的核心技术实现方式

### 3.1 人脸识别模块 people_face

人脸识别模块基于 InsightFace、OpenCV、FAISS、SQLite 和 numpy 实现，核心流程分为“注册”和“识别”两部分。

注册阶段，系统读取用户上传的人脸照片，通过 InsightFace 完成人脸检测、关键点定位、对齐和特征提取。每张有效照片最终会得到一个 512 维 ArcFace embedding。模块要求注册图片中检测到且只检测到一张人脸，如果没有人脸或存在多张人脸，该图片会被跳过。为了提高头像类图片的成功率，原模块在检测不到人脸时会对图片四周补边后再尝试一次。

识别阶段，摄像头帧首先经过 InsightFace 检测出人脸区域，再提取当前人脸的 512 维 embedding。系统会将该 embedding 做 L2 归一化，然后送入 FAISS 向量索引中检索最相似的已注册人脸。由于向量已经归一化，FAISS `IndexFlatIP` 的内积相似度可以等价看作 cosine similarity。若最高相似度低于阈值，则返回 `Unknown`；否则返回对应用户姓名、相似度和人脸框坐标。

数据持久化采用 SQLite 加 FAISS 的组合：SQLite 保存用户、图片路径和原始 embedding，是权威数据源；FAISS 保存向量索引，用于快速相似度检索；pickle 保存 FAISS 下标到用户记录的映射。新增或删除用户后，模块会从 SQLite 重建 FAISS 索引，保证检索结果和数据库一致。

在总项目中，`total/app/adapters/face.py` 只调用原模块公开的 `FaceSystem` API，包括 `recognize_frame()` 和 `register()`，不修改原人脸模块源码。

### 3.2 视觉理解模块 SmolVLM

视觉理解模块使用本地轻量多模态模型 `SmolVLM-256M-Instruct`，通过 Transformers 加载模型和处理器，实现图像到文本的画面描述。

该模块的输入是一帧 RGB 图像。`SmolVLMClient` 会把图像转成 PIL Image，并构造包含图片占位符和文本提示词的多模态对话模板，例如“Describe this camera frame in one short English sentence.”。随后模型执行 `generate()`，输出当前画面的简短自然语言描述。为了适合实时交互，项目会限制输入图片尺寸和最大生成 token 数，降低 CPU 推理延迟。

原视觉模块中还包含 `FrameAnalyzer` 非阻塞调度器。它使用后台线程执行模型推理，摄像头循环不会因为大模型生成而停止刷新；如果上一轮推理还没结束，新帧不会继续堆积，从而避免延迟越来越大。这个思想在总项目中也被保留下来：前端单独以较低频率请求 `/api/vision-frame`，并用 `visionInFlight` 防止重复提交。

设备选择方面，SmolVLM 会优先检测 PyTorch CUDA 是否可用；如果可用则使用 GPU 和 float16 推理，否则退回 CPU 和 float32 推理。当前项目为了保证能在普通电脑上运行，默认按 CPU 可用的方式做了尺寸和 token 优化。

在总项目中，`total/app/adapters/vision.py` 调用原模块 `SmolVLMClient.describe()`，只负责图片缩放、提示词和异常隔离，不合并原视觉模块源码。

### 3.3 智能语音对话模块 whisper_tts

智能语音对话模块由语音识别、对话生成、语音合成和音频播放几部分组成，核心技术包括 Vosk、DeepSeek API、Edge-TTS、sounddevice 和 soundfile。

语音识别部分使用 Vosk 本地中文模型 `vosk-model-small-cn-0.22`。浏览器或麦克风录音会被转换为单声道、16kHz、16-bit PCM WAV 后交给 Vosk。Vosk 使用 KaldiRecognizer 逐块读取音频帧，最终返回中文识别文本。由于识别模型在本地运行，ASR 阶段不依赖网络，适合课堂现场演示。

对话生成部分使用 DeepSeek Chat API。模块会维护对话历史，并把用户文本发送到 `/chat/completions` 接口。总项目在此基础上增加了多模态上下文注入：语音问题发送给对话模型前，会拼接“当前识别到的人”和“当前画面描述”，让回复能够结合身份和视觉场景。

语音合成部分使用 Edge-TTS，默认中文音色为 `zh-CN-XiaoxiaoNeural`。模块将 AI 文本回复合成为 MP3 文件，并由 Web 前端通过 `/runtime/{filename}` 自动播放。原独立语音模块也支持本机播放器播放；在总项目中则改为由浏览器播放生成的音频，更符合 Web 端交互体验。

在总项目中，`total/app/adapters/voice.py` 调用原语音模块的 ASR、DeepSeek 对话和 Edge-TTS 组件，并额外处理 `.env` 路径、代理禁用和音频文件输出位置。

## 4. 目录说明

```text
total/
  run.py                 # 程序入口
  .env                   # 本项目运行时配置
  face_data_clean/       # 总项目使用的干净人脸数据目录
  app/
    main.py              # FastAPI 路由
    orchestrator.py      # 总控层
    schemas.py           # 统一数据结构
    config.py            # 路径和参数配置
    adapters/
      face.py            # 人脸模块适配器
      vision.py          # 视觉理解适配器
      weather.py         # 实时天气查询适配器
      voice.py           # 语音对话适配器
    static/
      index.html         # Web 页面
      app.js             # 摄像头、录音、上传与状态刷新逻辑
      styles.css         # 页面样式
  tests/                 # unittest 测试
  README.md              # 项目说明文档
```

## 5. 核心功能

### 5.1 实时画面与人脸识别

浏览器调用摄像头并定时上传画面帧到 `/api/frame`。后端优先运行人脸识别，返回人脸框、姓名、相似度和当前最佳身份。前端在视频画面上绘制识别框，并在侧边栏显示当前身份。

### 5.2 人脸注册

Web 页面提供“注册人脸”表单，用户填写姓名并上传一张正脸照片。后端接口 `/api/register-face` 会保存上传图片，然后通过 `FaceAdapter.register()` 调用原人脸模块的 `FaceSystem.register()` 完成注册和索引重建。

注册要求：

- 照片中应有且只有一张清晰人脸。
- 默认覆盖同名旧样本，方便课堂演示时重复注册。
- 注册成功后当前身份会立即更新为新姓名。

### 5.3 画面理解

浏览器定时上传较小尺寸的画面到 `/api/vision-frame`。视觉适配器调用轻量多模态模型生成简短画面描述，并显示在视频底部和侧边栏中。

### 5.4 语音对话与 AI 语音回复

用户点击“开始录音”，再次点击结束录音。浏览器将录音发送到 `/api/voice-turn`，后端完成：

1. 语音识别
2. 结合当前身份和画面描述构造上下文
3. 调用对话模型生成回复
4. 调用 TTS 生成语音文件
5. 返回文本和音频地址，前端自动播放

### 5.5 多模态上下文融合

总控层在语音对话时生成上下文提示词：

```text
当前识别到的人：<身份>
当前画面：<画面描述>
用户语音：<语音识别文本>
```

因此 AI 回复不仅依赖语音问题，也会参考当前摄像头画面和识别到的用户身份。

### 5.6 身份确认与人物描述

当用户问“我是谁”“你知道我是谁吗”“你认识我吗”“描述我”等问题时，系统会优先使用人脸识别结果回答，而不是完全交给 DeepSeek 自由生成。

### 5.7 实时天气查询

系统在语音对话链路中加入了天气工具。用户可以直接问：

```text
北京的天气如何
上海今天气温多少
杭州会不会下雨
```

总控层会先判断语音识别文本中是否包含天气、气温、温度、下雨等意图。如果识别为天气问题，系统会提取城市名称，调用 Open-Meteo 的 Geocoding API 将城市转换为经纬度，再调用 Forecast API 获取当前温度、体感温度、湿度、降水、天气代码和风速等实时数据。

天气问题会绕过 DeepSeek 普通聊天接口，直接由天气工具生成中文回答，然后继续使用原来的 Edge-TTS 生成语音。因此天气回答更接近实时数据，不依赖大模型记忆，也减少了编造天气信息的风险。

## 6. 后端接口

| 接口 | 方法 | 作用 |
| --- | --- | --- |
| `/api/frame` | POST | 上传摄像头帧，执行人脸识别 |
| `/api/vision-frame` | POST | 上传摄像头帧，执行画面理解 |
| `/api/register-face` | POST | 上传姓名和照片，注册人脸 |
| `/api/voice-turn` | POST | 上传录音，返回语音识别、AI 回复和音频 URL |
| `/api/state` | GET | 获取当前助手状态 |
| `/runtime/{filename}` | GET | 读取生成的 AI 回复音频 |

天气查询没有单独暴露 Web 按钮，而是集成在 `/api/voice-turn` 的语音对话流程中。

## 7. 运行方法

建议使用已安装好人脸模块依赖的虚拟环境运行总项目：

```powershell
cd D:\A_last_term_projects\total
..\people_face\myenv\Scripts\python.exe run.py
```

浏览器打开：

```text
http://127.0.0.1:8000
```

首次进入页面需要允许摄像头和麦克风权限。

## 8. 配置项

可在 `total/.env` 中覆盖默认路径和参数：

```text
FACE_MODULE_DIR=D:\A_last_term_projects\people_face
VISION_MODULE_DIR=D:\A_last_term_projects\SmolVLM
VOICE_MODULE_DIR=D:\A_last_term_projects\whisper_tts
FACE_DATA_DIR=D:\A_last_term_projects\total\face_data_clean
VISION_MODEL_PATH=D:\A_last_term_projects\SmolVLM\models\SmolVLM-256M-Instruct
VOSK_MODEL_PATH=D:\A_last_term_projects\whisper_tts\models\vosk-model-small-cn-0.22
FACE_THRESHOLD=0.35
VISION_INTERVAL_SECONDS=3
VISION_MAX_SIDE=256
VISION_MAX_NEW_TOKENS=24
CHAT_FALLBACK_TIMEOUT=12
WEATHER_TIMEOUT=5
```

其中：

- `FACE_DATA_DIR` 控制人脸数据库、FAISS 索引和模型目录。当前总项目使用 `total/face_data_clean`，这是从原人脸库安全备份出来的干净数据目录，用来避开原 `people_face/data` 中残留 SQLite journal 导致的 `disk I/O error`。
- `VISION_INTERVAL_SECONDS` 控制画面理解请求间隔，数值越小越实时，但占用越高。
- `VISION_MAX_SIDE` 控制送入视觉模型的图片最长边，数值越小越快，但细节越少。
- `VISION_MAX_NEW_TOKENS` 控制画面描述最大生成长度。默认 `24` 更快；如果描述容易被截断，可以改成 `48`。
- `WEATHER_TIMEOUT` 控制实时天气接口超时时间。默认 `5` 秒，网络异常时会返回“暂时查不到天气”的兜底回答。


## 9. 演示流程

1. 启动后端并打开 Web 页面。
2. 允许摄像头和麦克风权限。
3. 展示实时摄像头画面、人脸框和身份识别结果。
4. 上传一张照片并输入姓名， Web 端注册人脸。
5. 注册后回到摄像头前，观察身份识别结果更新。
6. 等待画面底部出现画面理解描述。
7. 点击录音，提问“我现在在做什么”。
8. 结束录音，等待系统自动播放 AI 语音回复。
9. 再次录音，提问“你知道我是谁吗”，演示身份确认和人物描述。
10. 再次录音，提问“北京的天气如何”，演示实时天气查询和语音播报。

## 10. 当前限制与改进方向

- 视觉理解在 CPU 上会有延迟，可通过更小输入尺寸、减少生成 token 或使用 NVIDIA CUDA 加速改善。
- 浏览器录音需要本机安装 `ffmpeg` 才能转换部分录音格式。
- 人脸注册依赖照片质量，侧脸、模糊、多人照片会被拒绝。
- 当前总项目默认使用 `face_data_clean` 作为人脸数据目录；如果以后要回到原人脸模块数据目录，需要确认原 `people_face/data` 下没有异常的 `faces.sqlite3-journal`。
- 天气查询依赖外部 Open-Meteo 网络接口，离线或网络受限时只能返回兜底提示。
- 后续可增加注册样本管理、删除用户、批量上传、多轮对话记忆和更精细的前端状态提示。
