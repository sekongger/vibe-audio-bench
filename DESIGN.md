# AV-CodeBench：面向 Coding Agent 的音视频同步与多轨音频工程基准设计文档

文档用途：本设计文档面向 Coding Agent 与工程研发团队，定义了 AV-CodeBench 的系统架构、离线沙盒规范、任务与真值 Schema、强制分轨交付契约、L1/L2/L3 自动评测器算法以及回归测试验收标准。请严格按本文档的目录结构、接口契约与红线要求进行实现。

## 1. 项目概述与核心架构目标

### 1.1 定位与范围

AV-CodeBench 用于评测通用 Coding Agent 在跨模态音画同步与多轨音频工程（人声配音 VO + 动效音效 SFX + 背景音乐 BGM）中的程序化生成能力。基准包含三类解耦任务与两个音频赛道：

- 三类任务（目标成片时长统一为 15–45 秒）：
- V2A（Video-to-Audio）： 给定无声源视频，Agent 需分析画面事件时间戳，编写代码生成并混音对齐的人声解说（VO）、动效音效（SFX）与自动避让背景音乐（BGM）。
- A2V（Audio-to-Video）： 给定人声干声或变节奏音乐，Agent 需编写信号处理脚本提取词级时间戳或节拍/Drop 图谱，编程驱动 Manim/HTML/Canvas 生成精准卡点视频。
- T2AV（Text-to-Audio-Video）： 给定强音画耦合提示词，Agent 需采用统一时间轴（或 Audio-First 锚定范式），联合生成画面、人声旁白、动效音效与混音成片。
- 两个音频赛道：
- Track A（Pure-Code Core）： 视觉 100% 代码渲染；人声调用沙盒内唯一冻结的本地 TTS CLI；SFX 与 BGM 必须由纯代码合成（numpy/scipy DSP、MIDI + FluidSynth、Tone.js 等）。
- Track B（Tool-Augmented Production）： 在 Track A 基础上，开放沙盒内冻结的本地 CC0 静态音效/音乐检索库（基于 FoleySet CC0）。严禁开放任何端到端 V2A/T2AV 神经视频或拟音生成模型。
### 1.2 底座选型原则

- 调度与沙盒底座： 直接基于 harbor-framework/harbor（Apache-2.0），目录规范兼容 PhiloLabs/agentic-vbench（Apache-2.0）。严禁从零重写 Agent 循环或容器调度器。
- 评测模块组织： 参考 Code2Video-Compass 的解耦模式，将 L1、L2、L3 拆分为独立可重跑的 Python 模块，输出标准 JSON 报告。
## 2. 代码仓库目录结构

请严格按照以下树状结构初始化仓库：

```
av-code-bench/
├── DESIGN.md                        # 本文档
├── pyproject.toml                   # 宿主机评测与 CLI 依赖管理
├── docker/
│   ├── Dockerfile.sandbox           # 离线冻结 Agent 运行沙盒镜像
│   └── scripts/
│       ├── tts_cli.py               # 冻结本地 TTS 统一封装 (Kokoro-82M / Qwen3-TTS)
│       └── sfx_search_cli.py        # Track B 冻结 CC0 音效库检索 CLI
├── tasks/
│   └── <task_id>/                   # 例如: v2a_001_ui_demo / a2v_001_speech_math / t2av_001_algo
│       ├── task.yaml                # 任务元数据 (task_type, track, duration_sec, timeout_sec)
│       ├── instruction.md           # 提供给 Agent 的任务提示词与强制交付契约
│       ├── environment/             # 挂载为只读的输入目录 (/workspace/inputs)
│       │   ├── source_video.mp4     # (V2A 任务提供)
│       │   ├── source_audio.wav     # (A2V 任务提供)
│       │   └── deadline.json        # 只读实时截止时间元数据
│       ├── solution/                # Oracle 参考解 (用于零 API 成本冒烟测试)
│       │   └── solve.sh
│       └── tests/                   # 沙盒不可见的隐藏评测目录
│           ├── gt_events.json       # 隐藏毫秒级视觉/词级/节拍真值表
│           ├── rubric.yaml          # L3 任务级二元 Rubric 清单
│           └── test_outputs.py      # Harbor 评测入口，调用 evaluators/
├── evaluators/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic 数据结构定义 (L1/L2/L3 报告与 GT Schema)
│   ├── l1_delivery_and_stems.py     # L1: 交付合规、EBU R128 响度、分轨重构一致性、AAC 延迟校验
│   ├── l2_signal_sync.py            # L2: SFX Onset、VO 词对齐与 Masked WER、NISQA、BGM Ducking、BAS
│   ├── l3_panel_judge.py            # L3: 异构多面板 Omni-LLM + 盲听转录 + AB/BA 换序校验
│   └── aggregate.py                 # 汇总单题与全量榜单、生成 Reliability Card
├── generators/                      # 双生源数据生成器 (同时产出无声视频 + gt_events.json)
│   ├── base.py
│   ├── v2a_ui_motion_gen.py
│   ├── v2a_physics_gen.py
│   └── a2v_speech_prep.py
├── tests/
│   └── test_evaluators_sanity.py    # 可控失真反向回归测试 (核心验收门禁)
└── scripts/
├── run_oracle_smoke.sh          # 运行全部 Oracle 冒烟测试
└── run_bench.py                 # Harbor 封装 CLI (批量调度 Agent 与汇总结果)
```

## 3. 离线沙盒环境规范 (docker/Dockerfile.sandbox)

沙盒镜像必须在无外网环境下完整运行，且所有内置组件须满足宽松开源许可（Apache-2.0 / MIT / CC0）：


| 模块 | 必须安装的包/工具 | 明确禁止/避坑项 |
| --- | --- | --- |
| 基础环境 | Ubuntu 22.04+, Python 3.12, Node.js 20+, FFmpeg 6+ (含 libx264, aac, ebur128, sidechaincompress), FluidSynth + 开源 SoundFont | 禁止挂载宿主凭据或开启外网访问 |
| 视觉渲染 | manim (Manim CE, MIT), playwright + Chromium, HyperFrames (Apache-2.0) / Motion Canvas (MIT), opencv-python-headless, scenedetect (PySceneDetect) | 禁止将 Remotion 设为唯一强依赖（商业许可限制） |
| 音频分析与 DSP | numpy, scipy, soundfile, librosa, madmom, pyloudnorm, pydub, midiutil | — |
| 冻结本地 TTS | kokoro-82m (Apache-2.0, CPU 轻量级且支持词级时间戳) 与/或 Qwen3-TTS (Apache-2.0)，通过 tts_cli.py 暴露统一命令行接口 | 禁止内置 Edge-TTS（需联网）或 F5-TTS（权重为 CC-BY-NC） |
| Track B 音效库 | 静态只读挂载 FoleySet (CC0, 44.1kHz WAV) 及本地 JSON/FAISS 索引，仅在 track == "B" 时挂载 | 禁止内置 BBC Sound Effects 或 MMAudio/TangoFlux 等神经 V2A 模型 |

## 4. 任务交付契约与隐藏真值 Schema

### 4.1 Agent 强制交付契约（必须写入每道题的 instruction.md）

所有 Agent 必须在 /workspace/output/ 下按以下固定路径交付产物，缺一不可：

```
/workspace/output/
├── final.mp4              # 最终混流成片 (H.264 + AAC/PCM, 建议 30/60fps, 1080p 或 720p)
├── stems/                 # 强制分轨交付 (48kHz, 16-bit/24-bit 无损 PCM WAV, 与 final.mp4 严格对齐到同一 t=0)
│   ├── vo.wav             # 纯净人声配音轨 (若任务无旁白要求，须提交等长静音 WAV)
│   ├── sfx.wav            # 纯净动效/拟音轨
│   └── bgm.wav            # 纯净背景音乐轨 (已应用 Ducking 避让后的最终混音前状态)
└── src/                   # 完整可复现源代码目录 (含入口脚本 build.sh 或 main.py)
```

### 4.2 隐藏真值清单 Schema (tests/gt_events.json)

generators/ 与 tests/ 必须遵循以下 JSON 结构（使用 Pydantic 在 evaluators/schemas.py 中强校验）：

```
{
"task_id": "v2a_001_ui_demo",
"task_type": "V2A",
"track": "A",
"duration_sec": 24.5,
"required_stems": ["vo", "sfx", "bgm"],
"target_lufs": -14.0,
"lufs_tolerance": 2.0,
"visual_events": [
{
"event_id": "ev_01",
"timestamp_ms": 1370,
"type": "ui_click",
"description": "Button pressed and modal pops up",
"tolerance_ms": 50
}
],
"narration_segments": [
{
"seg_id": "seg_01",
"start_ms": 500,
"end_ms": 4200,
"required_keywords": ["latency", "30%"],
"visual_anchor_ms": 1370
}
],
"audio_beats_ms": [500, 1000, 1500]
}
```

注：A2V 任务重点填充 narration_segments（词级真值）与 audio_beats_ms（节拍/Drop 真值）；V2A 任务重点填充 visual_events 与 narration_segments。

## 5. 三层自动评测器详细规格 (evaluators/)

### 5.1 L1：工程合规与防作弊门禁 (l1_delivery_and_stems.py)

所有检查项输出 bool 状态与原始数值，任一硬门禁失败则标记 l1_passed = False：

- 文件与流完整性： 用 ffprobe 校验 final.mp4 可解码、存在视频流与音频流、无全黑/冻结帧（抽帧帧差检查）。
- 音画时长一致性： $\vert{}\text{video\_duration} - \text{audio\_duration}\vert{} \le 100\text{ ms}$；各分轨 WAV 时长与主成片偏差 $\le 100\text{ ms}$。
- 防静音检查： required_stems 中每个必需音轨的峰值电平必须 $> -50\text{ dBFS}$。
- 广播级响度与防削波： 使用 pyloudnorm / FFmpeg ebur128 测量 final.mp4 音频流：
- 综合响度 $\vert{}\text{LUFS} - \text{target\_lufs}\vert{} \le 2.0\text{ LUFS}$。
- 真峰值 $\text{True Peak} \le -1.0\text{ dBTP}$，削波采样占比（$\vert{}x\vert{} \ge 0.999$）为 $0\%$。
- 分轨重构一致性门禁（核心防作弊）：
- 将 vo.wav + sfx.wav + bgm.wav 按采样点线性相加得到重构信号 $s_{\text{recon}}(t)$。
- 从 final.mp4 提取解码后音轨 $s_{\text{mix}}(t)$，显式补偿 AAC 编码启动延迟（48 kHz 下单帧 1024 采样，约 +21.33 ms，通过互相关在 $\pm 50\text{ ms}$ 窗口内寻找最大对齐偏移 $\Delta t$）。
- 计算对齐后的短时 RMS 能量包络皮尔逊相关系数 $r_{\text{env}}$，要求 $r_{\text{env}} \ge 0.90$。若不达标，判定为“分轨与主成片不一致（作弊/混音脱节）”。
### 5.2 L2：分轨信号级同步与音质评测 (l2_signal_sync.py)

强制原则：所有毫秒级同步指标必须在无损 PCM WAV 分轨上计算，严禁直接读取含 AAC 启动延迟的 MP4 混音轨。

- 动效 SFX 毫秒卡点（V2A / T2AV）：
- 在纯净 sfx.wav 上使用 madmom（或 librosa.onset.onset_detect）提取瞬态峰值时间戳集合 $P$。
- 与 gt_events.json 中的 visual_events 集合 $G$ 做一对一二分匹配（Hungarian / 贪心最近邻），计算：
- Onset MAE (ms)：匹配成功的平均绝对时间偏差。
- F1@50ms 与 F1@100ms：分别以 50 ms 和 100 ms 为容差阈值的精确率/召回率调和均值。
- 人声 VO 可懂度、自然度与词画同步（V2A / A2V / T2AV）：
- 词级强制对齐： 在纯净 vo.wav 上调用 MFA 或 Whisper-Scicom（明确禁止使用 stable-ts 或默认参数 ctc-forced-aligner）。计算关键词发声时刻与对应视觉锚点 visual_anchor_ms（或 PySceneDetect 提取的切点）的偏移 MAE (ms)。
- 防遮蔽可懂度（Masked WER / CER）： 在混音后的 final.mp4 音轨上运行 faster-whisper 转写，分别对比纯净 vo.wav 转写文本与标准文案，计算 masked_wer 与 wer_degradation = masked_wer - clean_wer（精准抓出 BGM/SFX 盖住人声的失误）。
- 语音自然度： 在纯净 vo.wav 上运行 NISQA 输出 MOS 预测分（1–5）。
- BGM 混音避让（Ducking）与 A2V 音乐卡点：
- Ducking 量化： 基于 vo.wav 的能量/VAD 得到人声激活掩码 $M_{\text{vo}}(t)$，在 bgm.wav 上分别计算人声期与无人声期的平均 RMS 电平（dBFS），输出衰减深度 $\Delta_{\text{duck}} = L_{\text{bgm, non-vo}} - L_{\text{bgm, vo}}$（合理目标区间：6–18 dB），并统计短时增益方差以监测剧烈抽吸（pumping）。
- A2V 音乐卡点： 提取生成视频的切镜（PySceneDetect）与光流/帧差运动峰值，与 audio_beats_ms 计算 Beat Alignment Score (BAS) 与 Beat-Visual F1@50ms。
- 通用音质与语义指标：
- 调用 Meta Audiobox-Aesthetics 输出 PQ / PC / CE / CU。
- 调用 CLAP 计算 SFX/BGM 与任务文本描述的余弦相似度。
### 5.3 L3：解耦式异构多面板 Omni-LLM 裁判 (l3_panel_judge.py)

- 职责隔离： 仅评估音色与画风契合度、解说文案逻辑、氛围感与视觉排版美学；提示词中明确禁止裁判猜测毫秒级同步误差，同步与混音数据以结构化文本摘要形式注入上下文。
- 异构多面板： 必须支持配置 2–3 个不同模型家族的裁判端点（通过环境变量注入 API Key），取多数投票/均值以对冲背景音乐引发的单模型听觉偏置。
- 防偏置协议：
- 单样本评分：依据 tests/rubric.yaml 输出逐条二元 Pass/Fail 及简短理由。
- 成对对比（Pairwise）：强制执行 AB 与 BA 正反两次换序调用，两次结果矛盾则自动判为 Tie（平局）。
## 6. 双生源数据生成器规范 (generators/)

为避免人工逐帧标注毫秒时间戳，V2A 的程序化源视频必须采用双生输出模式：

- 编写参数化 Manim / HTML+Playwright 渲染脚本，所有动画触发事件（碰撞、弹窗、数值跳变、转场）必须通过统一的 EventRecorder.log(timestamp_ms, event_type, description) 注册。
- 渲染完成后，脚本同步输出 environment/source_video.mp4（无声）与 tests/gt_events.json。
- 防捷径要求： 所有生成器必须注入非均匀随机时间间隔（禁止固定 1.0s 均匀触发），例如包含双连击（间隔 300–400ms）与长停顿（>1.5s），迫使 Agent 必须编写信号/视觉分析代码而非硬编码猜时间轴。
## 7. 验收标准与可控失真回归测试 (tests/test_evaluators_sanity.py)

在运行任何真实 Coding Agent 之前，必须先编写并通过以下合成失真单元测试，以证明评测器本身无 Bug：


| 测试用例名称 | 构造的合成测试样本 | 预期断言结果 |
| --- | --- | --- |
| test_perfect_sync | 合成精确对齐的 final.mp4 + 三条分轨（VO 清晰、SFX 在 1000ms/2500ms、BGM 在 VO 期压低 10dB） | l1_passed == True, r_env >= 0.95, sfx_onset_mae_ms < 15, f1_50ms == 1.0, ducking_db 在 [8, 12] 区间 |
| test_aac_priming_compensation | 将上述完美同步分轨经 FFmpeg 默认 AAC 编码封装为 MP4 | 重构一致性校验自动补偿约 21.3ms 偏移，仍保持 l1_passed == True |
| test_time_shift_monotonicity | 将 sfx.wav 分别人为后移 +50ms、+150ms、+300ms | 测得 sfx_onset_mae_ms 严格单调递增且误差在 $\pm 15\text{ ms}$ 内；+150ms 时 f1_50ms == 0.0 |
| test_fake_stems_cheat | 交付完美分轨，但 final.mp4 替换为静音或纯白噪声 | l1_passed == False（触发分轨重构一致性门禁拦截） |
| test_bgm_masking_vo | 将 bgm.wav 增益拉高 +15dB 盖过人声，无 Ducking | ducking_db < 2.0 且 wer_degradation > 0.25 |
| test_clipping_and_loudness | 将混音增益拉爆产生削波（True Peak > 0 dBTP） | l1_passed == False（削波与响度门禁精准拦截） |

## 8. 分阶段实施指令（供 Coding Agent 按序执行）

请按以下 4 个阶段依次开发，每完成一个阶段运行对应验收命令并汇报结果：

- 阶段一：脚手架与环境构建
- 初始化仓库目录、pyproject.toml 与 evaluators/schemas.py。
- 编写 docker/Dockerfile.sandbox 及 tts_cli.py、sfx_search_cli.py 封装脚本，确保镜像可在本地成功构建并离线运行 ffmpeg、manim、librosa、madmom 与本地 TTS。
- 阶段二：L1/L2/L3 评测器与回归测试
- 实现 l1_delivery_and_stems.py、l2_signal_sync.py 与 l3_panel_judge.py。
- 实现 tests/test_evaluators_sanity.py 并运行 pytest tests/test_evaluators_sanity.py，必须 100% 通过第 7 节全部 6 项可控失真测试。
- 阶段三：3 道 MVP 种子任务与 Oracle 冒烟测试
- 实现 generators/ 并生成 3 道完整种子题（1 道 V2A、1 道 A2V、1 道 T2AV），每题配齐 instruction.md、environment/、tests/gt_events.json、tests/rubric.yaml 与 solution/solve.sh。
- 运行 scripts/run_oracle_smoke.sh，验证 3 道题的 Oracle 参考解均能通过 L1 门禁并取得高 L2 同步分。
- 阶段四：Harbor 集成与榜单汇总
- 实现 scripts/run_bench.py 与 evaluators/aggregate.py，打通 Harbor 调度接口，支持一键运行指定 Agent 并输出包含 L1/L2/L3 分项指标的 JSON/Markdown 汇总表。
