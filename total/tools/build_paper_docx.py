from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "基于轻量多模态大模型的实时智能交互助手_论文.docx"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(table, top=80, start=120, bottom=80, end=120) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_cell_mar = tbl_pr.find(qn("w:tblCellMar"))
    if tbl_cell_mar is None:
        tbl_cell_mar = OxmlElement("w:tblCellMar")
        tbl_pr.append(tbl_cell_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tbl_cell_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tbl_cell_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_width(table, widths_cm: list[float]) -> None:
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in table.rows:
        for idx, width in enumerate(widths_cm):
            if idx >= len(row.cells):
                continue
            row.cells[idx].width = Cm(width)
            row.cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def style_cell_text(cell, bold=False, color="000000") -> None:
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.space_after = Pt(0)
        for run in paragraph.runs:
            run.font.name = "宋体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            run.font.size = Pt(10.5)
            run.font.bold = bold
            run.font.color.rgb = RGBColor.from_string(color)


def add_paragraph(doc: Document, text: str, style: str = "Normal", align=None):
    paragraph = doc.add_paragraph(text, style=style)
    if align is not None:
        paragraph.alignment = align
    return paragraph


def add_body(doc: Document, text: str):
    paragraph = doc.add_paragraph(style="Normal")
    paragraph.paragraph_format.first_line_indent = Pt(21)
    paragraph.add_run(text)
    return paragraph


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.add_run(item)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Number")
        paragraph.add_run(item)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths_cm: list[float]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_cell_margins(table)
    set_table_width(table, widths_cm)
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = header
        set_cell_shading(cell, "E8EEF5")
        style_cell_text(cell, bold=True, color="0B2545")
    for row_data in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row_data):
            cells[idx].text = value
            style_cell_text(cells[idx])
    doc.add_paragraph()


def configure_styles(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(6)

    for name, size, color, before, after in [
        ("Heading 1", 16, "2E74B5", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = styles[name]
        style.font.name = "黑体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = styles[name]
        style.font.name = "宋体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(10.5)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25


def configure_page(doc: Document) -> None:
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.8)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)


def add_footer(doc: Document) -> None:
    section = doc.sections[0]
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run("基于轻量多模态大模型的实时智能交互助手")


def build() -> None:
    doc = Document()
    configure_page(doc)
    configure_styles(doc)
    add_footer(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(120)
    title.paragraph_format.space_after = Pt(24)
    run = title.add_run("基于轻量多模态大模型的实时智能交互助手的设计与实现")
    run.font.name = "黑体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    run.font.size = Pt(22)
    run.font.bold = True
    run.font.color.rgb = RGBColor.from_string("0B2545")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(80)
    sub = subtitle.add_run("课程设计论文")
    sub.font.name = "宋体"
    sub._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    sub.font.size = Pt(14)

    info_rows = [
        ["项目名称", "实时智能交互助手"],
        ["技术方向", "多模态交互、计算机视觉、语音对话、Web 后端"],
        ["实现方式", "FastAPI 总控层统一调度三个独立模块"],
        ["日期", "2026 年 6 月"],
    ]
    add_table(doc, ["项目", "内容"], info_rows, [4.0, 10.0])

    doc.add_page_break()

    add_paragraph(doc, "摘要", "Heading 1", WD_ALIGN_PARAGRAPH.CENTER)
    add_body(
        doc,
        "随着轻量化多模态模型、语音识别和 Web 实时交互技术的发展，面向普通计算机环境的智能助手逐渐具备了同时理解人、画面和语音的能力。本文设计并实现了一套基于轻量多模态大模型的 Web 端实时智能交互助手。系统在不合并已有模块源码的前提下，将人脸识别模块、视觉理解模块和智能语音对话模块通过统一适配器接入 FastAPI 后端，并由 Orchestrator 总控层负责调度、状态管理和多模态上下文融合。系统支持摄像头实时画面显示、人脸身份识别、浏览器上传照片注册人脸、当前画面内容理解、录音式语音对话、AI 语音回复、身份确认、人物描述以及实时天气查询等功能。"
    )
    add_body(
        doc,
        "在人脸识别方面，系统基于 InsightFace 提取 ArcFace embedding，并使用 FAISS 完成本地向量检索；在视觉理解方面，系统调用本地 SmolVLM-256M-Instruct 模型对摄像头画面生成简短描述；在语音对话方面，系统结合 Vosk 本地中文语音识别、DeepSeek Chat API 和 Edge-TTS 实现从语音输入到语音输出的闭环交互。实验与测试表明，该系统能够在普通 Windows 环境下完成实时画面展示、多模态上下文融合和语音化反馈，具有较好的模块解耦性、可扩展性和演示价值。"
    )
    add_paragraph(doc, "关键词：轻量多模态模型；人脸识别；视觉理解；语音助手；FastAPI；实时交互", "Normal")

    doc.add_page_break()

    add_paragraph(doc, "1 绪论", "Heading 1")
    add_paragraph(doc, "1.1 研究背景", "Heading 2")
    add_body(
        doc,
        "传统语音助手主要依赖语音输入和文本对话，缺少对现实环境和用户身份的感知能力。当用户提出“我是谁”“我现在在做什么”“当前画面里有什么”等问题时，单纯的语言模型无法从真实场景中获得可靠依据。近年来，计算机视觉、自动语音识别、语音合成和多模态大模型快速发展，为构建能够同时感知用户、画面和语音的智能助手提供了技术基础。"
    )
    add_body(
        doc,
        "与此同时，大模型在本地部署和实时交互场景中仍面临算力、延迟、模块耦合和工程集成等问题。为了在课程设计或本地演示场景中实现可运行、可维护、可展示的系统，本文采用轻量模型与模块化架构相结合的方案，将已有的人脸识别、视觉理解和语音对话能力通过统一接口交给总控层调度。"
    )
    add_paragraph(doc, "1.2 研究目标", "Heading 2")
    add_body(
        doc,
        "本文的目标是设计并实现一个 Web 端实时智能交互助手，使系统能够通过摄像头和麦克风获取用户与环境信息，并将身份识别、画面理解和语音对话融合到统一交互流程中。系统强调三个方面：第一，保持已有模块源码独立，不将三个模块强行合并；第二，提供统一的后端总控层，使各模块以适配器方式协同工作；第三，提供可操作的 Web 页面，使用户能够直接完成摄像头预览、人脸注册、语音问答和天气查询等演示。"
    )
    add_paragraph(doc, "1.3 本文结构", "Heading 2")
    add_body(
        doc,
        "本文首先分析系统需求，然后介绍总体架构与关键技术路线；随后分别阐述人脸识别、视觉理解、语音对话、天气查询和多模态融合的实现方式；最后给出系统测试结果，并总结系统特点与后续改进方向。"
    )

    add_paragraph(doc, "2 需求分析", "Heading 1")
    add_paragraph(doc, "2.1 功能需求", "Heading 2")
    add_body(doc, "系统需要面向浏览器用户提供完整的实时交互体验，核心功能包括以下几类：")
    add_bullets(
        doc,
        [
            "摄像头实时画面显示：浏览器端能够调用本机摄像头，并在页面中实时显示画面。",
            "人脸身份识别：后端能够对上传的视频帧进行人脸检测和身份匹配，并返回姓名、相似度和人脸框。",
            "Web 端人脸注册：用户能够输入姓名并上传照片，系统自动提取人脸特征并更新向量索引。",
            "画面内容理解：系统能够对当前画面生成简短语义描述，并作为后续对话上下文。",
            "语音对话与语音回复：用户通过浏览器录音提问，系统识别语音、生成回答并自动播放语音。",
            "多模态上下文融合：系统回答问题时能够同时参考当前身份、画面描述和用户语音。",
            "实时天气查询：用户询问城市天气时，系统调用实时天气接口，避免大模型编造时效性信息。",
        ],
    )
    add_paragraph(doc, "2.2 非功能需求", "Heading 2")
    add_body(
        doc,
        "系统还需要满足一定的工程性要求。首先，已有三个模块应保持独立，避免在总项目中复制或改写其源码；其次，系统应在普通 Windows 开发环境中运行，降低部署难度；再次，后端接口应保持清晰，便于后续增加新的工具型能力；最后，前端交互应尽量直观，适合课堂演示和项目答辩。"
    )

    add_paragraph(doc, "3 总体设计", "Heading 1")
    add_paragraph(doc, "3.1 系统架构", "Heading 2")
    add_body(
        doc,
        "系统采用“Web 前端—FastAPI 后端—Orchestrator 总控层—模块适配器”的分层结构。Web 前端负责摄像头、录音、上传和状态显示；FastAPI 后端提供统一 HTTP 接口；Orchestrator 保存当前状态并决定调用哪个模块；适配器层负责屏蔽各独立模块的内部差异，使总控层只面对统一方法。"
    )
    add_table(
        doc,
        ["层次", "主要职责", "对应文件或模块"],
        [
            ["Web 前端", "显示摄像头画面、绘制人脸框、录音上传、播放音频、注册人脸", "app/static/index.html、app.js、styles.css"],
            ["FastAPI 后端", "提供帧分析、画面理解、语音对话、注册人脸、状态查询等接口", "app/main.py"],
            ["Orchestrator 总控层", "维护统一状态，调度人脸、视觉、语音、天气工具", "app/orchestrator.py"],
            ["适配器层", "以统一接口调用已有模块，避免源码合并", "app/adapters/*.py"],
            ["独立功能模块", "完成具体模型推理和业务能力", "people_face、SmolVLM、whisper_tts"],
        ],
        [2.5, 7.0, 5.0],
    )
    add_paragraph(doc, "3.2 数据流设计", "Heading 2")
    add_body(
        doc,
        "系统的数据流分为三条主线。第一条是视频帧处理流，浏览器定时从 video 元素截取图像并上传到后端，人脸识别接口优先返回身份信息，视觉理解接口以较低频率返回场景描述。第二条是语音对话流，浏览器录音后上传音频，后端将音频转换为适合 Vosk 的 WAV 格式，识别文本后由总控层决定是调用天气工具、身份确认逻辑还是普通对话模型。第三条是人脸注册流，用户上传照片和姓名，后端保存图片并调用人脸模块注册接口，完成 SQLite 与 FAISS 索引更新。"
    )
    add_paragraph(doc, "3.3 模块解耦设计", "Heading 2")
    add_body(
        doc,
        "本项目没有将三个已有模块源码合并到一起，而是在 total 目录中建立适配器。每个适配器只依赖原模块暴露的公开类或函数。例如 FaceAdapter 调用 FaceSystem，VisionAdapter 调用 SmolVLMClient，VoiceAdapter 调用 VoskASR、DeepSeekChatClient 和 EdgeTTSClient。总控层并不关心各模块内部如何加载模型或存储数据，只关心 analyze、describe、transcribe、reply、synthesize 等统一能力。这样的设计降低了模块耦合度，也方便以后替换模型或增加新工具。"
    )

    add_paragraph(doc, "4 关键技术与模块实现", "Heading 1")
    add_paragraph(doc, "4.1 人脸识别与注册模块", "Heading 2")
    add_body(
        doc,
        "人脸识别模块使用 InsightFace 完成人脸检测、关键点定位、对齐和特征提取。注册阶段，系统读取用户上传的人脸图片，并将其中唯一清晰的人脸转化为 512 维 ArcFace embedding。该向量经过 L2 归一化后存入 SQLite，同时加入 FAISS 向量索引。识别阶段，系统对摄像头帧中的人脸提取 embedding，并通过 FAISS IndexFlatIP 进行相似度检索。由于向量已归一化，内积相似度可以等价看作余弦相似度。若最高相似度低于阈值，则返回 Unknown；否则返回用户姓名、人脸框和相似度。"
    )
    add_body(
        doc,
        "为支持 Web 端注册，总项目新增了 /api/register-face 接口。前端上传姓名和照片后，后端保存文件并调用 FaceAdapter.register()，最终由原人脸模块的 FaceSystem.register() 完成注册。由于原人脸数据目录曾出现 SQLite journal 残留导致的 disk I/O error，总项目当前使用 face_data_clean 作为干净人脸数据目录，既保留原有用户 ZSK，也保证后续注册能够正常写入。"
    )
    add_paragraph(doc, "4.2 视觉理解模块", "Heading 2")
    add_body(
        doc,
        "视觉理解模块使用本地 SmolVLM-256M-Instruct 模型。该模型属于轻量多模态模型，可以接收图像和文本提示词，并生成自然语言描述。总项目在调用模型前会将摄像头帧缩放到较小尺寸，减少推理成本；同时通过 VISION_MAX_NEW_TOKENS 控制生成长度，在实时性与描述完整度之间取得平衡。前端使用单独的 /api/vision-frame 请求执行画面理解，并通过 visionInFlight 防止上一轮推理未完成时继续堆积请求。"
    )
    add_paragraph(doc, "4.3 智能语音对话模块", "Heading 2")
    add_body(
        doc,
        "语音对话模块由语音识别、对话生成、语音合成三部分组成。语音识别使用 Vosk 本地中文模型，浏览器录音经 ffmpeg 转换为单声道 16kHz WAV 后交给 Vosk 识别。普通对话调用 DeepSeek Chat API，总控层会把当前身份、画面描述和用户语音拼接成上下文提示词。语音合成使用 Edge-TTS，默认音色为 zh-CN-XiaoxiaoNeural，生成 MP3 后由浏览器自动播放。"
    )
    add_paragraph(doc, "4.4 身份确认与人物描述", "Heading 2")
    add_body(
        doc,
        "在实际测试中，如果完全依赖通用对话模型回答“你知道我是谁吗”，模型可能会忽略人脸识别结果，生成“系统没有您的身份信息”等不符合系统状态的回答。因此总控层新增了确定性身份回答逻辑。当用户问题包含“我是谁”“你知道我是谁”“认识我”“描述我”等意图时，系统优先读取当前 best_identity。如果已识别到 ZSK，则直接回答“我认识你，你是 ZSK”，并结合画面描述进行补充。该逻辑避免了模型幻觉，也提升了演示时的一致性。"
    )
    add_paragraph(doc, "4.5 实时天气查询模块", "Heading 2")
    add_body(
        doc,
        "实时天气属于时效性信息，不能仅依赖大模型记忆。系统新增 WeatherAdapter，先从用户语音中识别天气意图并提取城市名称，再通过 Open-Meteo Geocoding API 获取城市经纬度，最后调用 Forecast API 获取实时温度、体感温度、湿度、降水、天气代码和风速。天气问题会绕过 DeepSeek 普通聊天接口，直接由工具生成中文回答，再交给 Edge-TTS 语音播报。"
    )
    add_table(
        doc,
        ["能力", "实现方式", "设计目的"],
        [
            ["身份确认", "读取 best_identity 与 scene_description，生成确定性回答", "避免对话模型否认已识别身份"],
            ["天气查询", "Open-Meteo Geocoding + Forecast API", "获取实时数据，避免模型编造"],
            ["普通对话", "DeepSeek Chat API + 多模态上下文", "回答开放式问题"],
            ["语音输出", "Edge-TTS 生成 MP3，浏览器播放", "形成完整交互闭环"],
        ],
        [3.0, 6.0, 5.5],
    )

    add_paragraph(doc, "5 系统实现", "Heading 1")
    add_paragraph(doc, "5.1 后端接口实现", "Heading 2")
    add_body(
        doc,
        "后端使用 FastAPI 提供统一接口。/api/frame 用于人脸识别，/api/vision-frame 用于画面理解，/api/register-face 用于人脸注册，/api/voice-turn 用于语音对话，/api/state 用于获取当前助手状态，/runtime/{filename} 用于读取生成的语音文件。接口返回数据统一通过 dataclass 转换为 JSON，使前端能够直接更新身份、画面描述、语音识别文本和 AI 回复。"
    )
    add_paragraph(doc, "5.2 前端交互实现", "Heading 2")
    add_body(
        doc,
        "前端页面由摄像头区域和侧边状态面板组成。摄像头区域显示实时视频、绘制人脸识别框，并在底部显示画面理解结果。侧边面板展示当前身份、画面理解、语音识别、AI 回复和运行状态，同时提供录音按钮和人脸注册表单。录音采用“开始录音—结束录音—自动上传—自动播放回复”的交互方式，便于用户直接完成演示。"
    )
    add_paragraph(doc, "5.3 配置与运行", "Heading 2")
    add_body(
        doc,
        "系统通过 Settings 类读取环境变量和 .env 文件。项目默认位于 D:\\A_last_term_projects\\total，启动时建议使用 people_face 模块的虚拟环境，因为该环境已经包含 InsightFace、FAISS 等人脸识别依赖。运行命令为：cd D:\\A_last_term_projects\\total，然后执行 ..\\people_face\\myenv\\Scripts\\python.exe run.py。浏览器访问 http://127.0.0.1:8000 即可进入系统。"
    )

    add_paragraph(doc, "6 测试与结果分析", "Heading 1")
    add_paragraph(doc, "6.1 单元测试", "Heading 2")
    add_body(
        doc,
        "项目使用 Python 标准库 unittest 编写测试，没有使用 pytest。测试覆盖配置读取、适配器行为、API 路由、总控层调度、天气查询、身份确认、人脸注册和语音对话等关键路径。通过测试可以验证新增功能不会破坏原有的人脸识别、视觉理解和语音对话流程。"
    )
    add_table(
        doc,
        ["测试对象", "测试重点", "结果"],
        [
            ["配置模块", "路径、阈值、视觉生成长度、天气超时等配置读取", "通过"],
            ["适配器模块", "人脸结果映射、天气城市提取、天气格式化、代理禁用", "通过"],
            ["API 模块", "帧上传、视觉帧、语音对话、人脸注册、状态接口", "通过"],
            ["总控层", "多模态上下文、天气分流、身份确认、异常记录", "通过"],
        ],
        [3.0, 8.0, 3.0],
    )
    add_paragraph(doc, "6.2 功能测试", "Heading 2")
    add_body(
        doc,
        "在功能测试中，系统能够正常显示摄像头画面，识别已注册用户 ZSK，并将人脸框绘制在画面上。上传清晰正脸照片后，系统可以完成人脸注册并更新索引。画面理解能够生成当前场景描述，例如人物、眼镜、墙面、桌面等内容。语音对话能够完成从录音、识别、回答到播放的完整流程。当用户询问“你知道我是谁吗”时，系统会直接根据识别结果回答“我认识你，你是 ZSK”；当用户询问“北京的天气如何”时，系统会查询实时天气并播报结果。"
    )
    add_paragraph(doc, "6.3 问题与处理", "Heading 2")
    add_body(
        doc,
        "测试过程中曾出现两个具有代表性的问题。第一，视觉描述在 token 数限制较小时可能出现半句截断，因此可以通过提高 VISION_MAX_NEW_TOKENS 至 48 改善完整度。第二，原人脸数据目录中出现 SQLite journal 残留导致 disk I/O error，项目通过建立 face_data_clean 干净数据目录解决写入问题。上述处理体现了系统在工程集成中的可维护性和可调试性。"
    )

    add_paragraph(doc, "7 结论与展望", "Heading 1")
    add_body(
        doc,
        "本文设计并实现了一套基于轻量多模态大模型的实时智能交互助手。系统通过 FastAPI 后端和 Orchestrator 总控层，将人脸识别、视觉理解、语音对话和天气查询统一到 Web 端交互流程中。相比单一语音助手，该系统能够同时理解用户身份、当前画面和语音问题，并通过语音形式返回结果。系统结构清晰，三个已有模块保持独立，便于后续替换模型或扩展新工具。"
    )
    add_body(
        doc,
        "后续可以从三个方向继续改进。第一，在硬件支持的情况下接入 NVIDIA CUDA，降低 SmolVLM 视觉理解延迟；第二，增加人脸样本管理、用户删除和批量上传能力，使注册流程更完整；第三，引入更稳定的多轮对话记忆和任务规划模块，使助手能够在较长交互中保持上下文一致。总体而言，本系统完成了从多模态感知到实时语音交互的闭环实现，具有较好的课程设计展示价值和继续扩展空间。"
    )

    add_paragraph(doc, "参考文献", "Heading 1")
    refs = [
        "[1] InsightFace. 2D and 3D Face Analysis Project.",
        "[2] Facebook AI Similarity Search. FAISS: A library for efficient similarity search.",
        "[3] Hugging Face. Transformers Documentation and SmolVLM Model Family.",
        "[4] Vosk Speech Recognition Toolkit Documentation.",
        "[5] FastAPI Documentation.",
        "[6] Open-Meteo Weather Forecast API Documentation.",
        "[7] Microsoft Edge-TTS Project Documentation.",
    ]
    for ref in refs:
        doc.add_paragraph(ref, style="Normal")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
