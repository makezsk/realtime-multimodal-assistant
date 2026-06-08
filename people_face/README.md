# 实时人脸注册与识别系统

这是一个可本地运行、可移植的实时人脸注册与识别模块，基于 InsightFace、OpenCV、FAISS、SQLite、pickle 和 numpy 实现。

项目有两种使用方式：

- 直接作为命令行工具运行：`python main.py ...`
- 作为模块移植到其他项目：`from face_system import FaceSystem, SystemConfig`

核心代码都在 `face_system/` 包中，`main.py` 只是一个很薄的 CLI 入口。

## 功能

- 人脸注册：支持单张图片、多张图片、多用户、重复用户追加或替换
- 人脸检测与对齐：使用 InsightFace 模型包中的检测和对齐能力
- 特征提取：提取 512 维 ArcFace embedding
- 本地向量库：使用 FAISS 保存和检索归一化向量
- 本地数据存储：SQLite 保存用户和原始 embedding，pickle 保存 FAISS 元数据
- 实时识别：OpenCV 调用摄像头，支持多人检测、身份显示、相似度显示
- 陌生人检测：低于阈值时显示 `Unknown`
- 可移植 API：业务项目可以直接调用 `FaceSystem`

## 为什么使用这些技术

| 技术 | 用途 | 选择原因 |
|---|---|---|
| OpenCV | 摄像头读取、窗口显示、画框 | 本地实时视频处理最通用，摄像头兼容性好，移植成本低 |
| InsightFace | 人脸检测、对齐、ArcFace 特征提取 | 集成 RetinaFace/SCRFD 检测和 ArcFace 识别，效果稳定，512 维 embedding 适合人脸比对 |
| RetinaFace/SCRFD | 人脸检测 | 对遮挡、角度、多人场景更稳，比传统 Haar/LBP 检测更适合真实场景 |
| ArcFace | 人脸识别 embedding | 人脸识别经典方案，特征空间区分度高，适合 cosine similarity |
| FAISS | 本地向量检索 | 比手写遍历更适合后续扩展到更多用户和更多照片 |
| SQLite | 用户和 embedding 原始数据 | 单文件数据库，零服务依赖，适合本地应用和教学项目 |
| pickle | FAISS 元数据持久化 | FAISS index 只保存向量，不保存用户信息；pickle 用来保存 index 下标到用户记录的映射 |
| numpy | 数值计算 | embedding 归一化、向量形状校验、cosine similarity 都依赖它 |

系统使用 cosine similarity。实现上会先对 embedding 做 L2 normalize，然后使用 FAISS `IndexFlatIP`。归一化以后，内积等价于 cosine similarity。

## 环境

已验证环境：

- Windows
- Python 3.11.9
- Visual Studio C++ Build Tools 2022
- CPU 推理，`CPUExecutionProvider`

项目虚拟环境：

```powershell
.\myenv\Scripts\python.exe --version
```

如果你已经进入 PyCharm 终端的 `(myenv)`，后续命令里的 `.\myenv\Scripts\python.exe` 可以直接写成 `python`。

## 安装依赖

```powershell
python -m pip install -r requirements.txt
```

Windows 上 `insightface==0.7.3` 需要 C++ 编译环境。如果安装失败，请先安装 Microsoft Visual C++ Build Tools，然后重试：

```powershell
python -m pip install insightface==0.7.3
```

首次初始化 InsightFace 时会自动下载 `buffalo_l` 模型包。默认模型位置：

```text
data/models/models/buffalo_l
```

## 快速开始

注册用户：

```powershell
python main.py register --name ZSK --images .\pohtos\ZSK.jpg .\pohtos\ZSK2.jpg --replace
```

启动摄像头识别：

```powershell
python main.py recognize --camera 0
```

如果识别偏保守，可以降低阈值：

```powershell
python main.py recognize --camera 0 --threshold 0.35
```

如果画面卡顿，可以降低检测尺寸或减少识别频率：

```powershell
python main.py recognize --camera 0 --det-size 320x320 --process-every 8
```

退出实时窗口：按 `q` 或 `Esc`。

## 命令行

列出用户：

```powershell
python main.py list-users
```

重建 FAISS 索引：

```powershell
python main.py rebuild-index
```

删除已注册用户及其所有人脸向量：

```powershell
python main.py delete-user --name ZSK
```

查看识别命令参数：

```powershell
python main.py recognize --help
```

常用参数：

- `--camera`：摄像头编号，默认 `0`
- `--threshold`：识别阈值，默认 `0.45`
- `--det-size`：检测输入尺寸，默认 `640x640`
- `--process-every`：每隔多少帧识别一次，默认 `5`
- `--width` / `--height`：摄像头采集尺寸，默认 `640x480`
- `--no-mirror`：关闭默认镜像预览

默认参数统一在 `face_system/config.py` 的 `SystemConfig` 中维护。

摄像头预览默认是镜像显示，更接近日常自拍/视频会议体验。如果需要原始相机方向：

```powershell
python main.py recognize --no-mirror
```

## 作为模块移植

复制整个 `face_system/` 目录到其他项目，然后这样使用：

```python
import cv2

from face_system import FaceSystem, SystemConfig

config = SystemConfig(
    data_dir="data",
    threshold=0.45,
    process_every=5,
)

system = FaceSystem.from_config(config)
system.register("Alice", ["photos/alice1.jpg", "photos/alice2.jpg"], replace=True)

frame = cv2.imread("photos/alice1.jpg")
results = system.recognize_frame(frame)

for result in results:
    print(result.user_name, result.score, result.bbox)
```

如果你不想使用真实 InsightFace，也可以注入兼容的 engine，方便测试或替换成别的模型：

```python
system = FaceSystem.from_config(config, engine=my_engine)
```

兼容 engine 只需要提供：

```python
def extract_faces(image) -> list[DetectedFace]:
    ...
```

## 模块结构

```text
face_system/
  config.py       默认配置和路径
  system.py       可移植高层 API，推荐外部项目优先使用
  engine.py       InsightFace 后端，负责人脸检测、对齐、embedding 提取
  database.py     SQLite 用户和 embedding 持久化
  vector_store.py FAISS 索引和 pickle 元数据
  registry.py     注册流程
  recognizer.py   单帧识别流程
  camera.py       OpenCV 摄像头循环和实时画框
  models.py       dataclass 数据结构
  utils.py        归一化、读图、绘制工具
main.py           CLI 入口
tests/            快速单元测试
```

推荐外部项目只依赖 `FaceSystem`、`SystemConfig` 和 `models.py` 里的结果对象。其余文件作为内部实现细节。

## 数据文件

默认数据目录是 `data/`：

- `data/faces.sqlite3`：用户、图片路径、原始 embedding
- `data/faiss.index`：FAISS 向量索引
- `data/embeddings.pkl`：FAISS 下标对应的用户元数据
- `data/models/models/buffalo_l`：InsightFace 模型文件

SQLite 是权威数据源。FAISS 索引可以随时通过以下命令从 SQLite 重建：

```powershell
python main.py rebuild-index
```

## 注册规则

注册时每张图片最终必须检测到且只检测到一张脸。检测不到人脸或检测到多张人脸时，该图片会被跳过。

为了适配头像裁剪太紧的图片，注册模块会在第一次检测不到脸时自动给图片四周补边后重试一次。

重复用户规则：

- 默认追加新 embedding
- 使用 `--replace` 替换该用户已有 embedding

删除用户时，系统会同时删除该用户在 SQLite 中的所有 embedding，并自动重建 FAISS 索引：

```powershell
python main.py delete-user --name ZSK
```

## 性能建议

普通 CPU 电脑上，逐帧运行完整 InsightFace 会比较卡，所以系统默认：

- 摄像头每帧刷新
- 每 5 帧执行一次检测和识别

更流畅：

```powershell
python main.py recognize --det-size 320x320 --process-every 8
```

更准确：

```powershell
python main.py recognize --det-size 640x640 --process-every 3
```

阈值建议：

- `0.45`：默认，陌生人检测更保守
- `0.35`：更容易识别成功，但误识别风险更高
- `0.50+`：更严格，适合人脸库质量较高时

## 测试

当前使用标准库 `unittest`：

```powershell
python -m unittest discover -s tests -v
```

说明：当前环境中 `pytest` 初始化曾出现卡住，所以项目测试使用 `unittest` 保持稳定。

## 当前验证状态

已经验证：

- Visual Studio C++ Build Tools 可用
- `insightface==0.7.3` 安装成功
- `buffalo_l` 模型初始化成功
- OpenCV GUI 支持为 `WIN32UI`
- 摄像头 `0` 可读取画面
- `ZSK.jpg` 和 `ZSK2.jpg` 成功注册为 `ZSK`
- 静态图片识别成功
- 单元测试通过

## 开源说明

建议仓库名：

```text
people-face-recognition
```

建议描述：

```text
基于 InsightFace + OpenCV + FAISS 的本地实时人脸注册与识别系统
```

如果发布到 GitHub，推荐不要提交以下内容：

- `myenv/`：本地虚拟环境
- `data/`：本地数据库、模型、向量索引
- `.idea/`：本地 IDE 配置
- `pohtos/` 或其他真实人脸照片目录：包含个人隐私图片

仓库只需要保留源码、测试、README 和依赖文件。其他用户可以按 README 自己安装依赖、注册自己的图片并生成本地数据。
