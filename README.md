# voice2text

本项目用于在本地运行 Qwen3-ASR 与 Qwen3-ForcedAligner，实现离线语音转文字、时间戳对齐、实时麦克风/系统音频转写。

文档更新时间：`2026-03-04`

## 1. 项目功能

- 本地 ASR 转写（`Qwen3-ASR-0.6B`）
- 本地 ASR 转写（`Qwen3-ASR-1.7B`）
- ASR + 时间戳（`Qwen3-ASR` + `Qwen3-ForcedAligner`）
- 独立强制对齐（`Qwen3-ForcedAligner-0.6B`）
- 实时转写（`mic`，支持麦克风与系统回录设备）

## 2. 重构后目录结构

```text
voice2text/
├─ qwen3_local_infer.py                 # 运行入口（自动切换到项目 .venv，并分发命令）
├─ requirements.txt                     # 依赖清单
├─ README.md                            # 使用文档
├─ models/
│  ├─ Qwen3-ASR-0.6B/
│  ├─ Qwen3-ASR-1.7B/
│  └─ Qwen3-ForcedAligner-0.6B/
├─ runtime/                             # 运行期文件（自动生成）
│  ├─ microphone_devices.first_run.json # 首次运行设备快照
│  └─ microphone_preferences.json       # 默认输入设备配置
└─ voice2text_core/                     # 核心实现
   ├─ __init__.py
   ├─ bootstrap.py                      # 虚拟环境引导
   ├─ cli.py                            # 参数定义与命令分发
   ├─ paths.py                          # 全局路径常量
   ├─ io_utils.py                       # JSON/文本输出与语言归一化
   ├─ formatters.py                     # ASR/对齐文本输出格式化
   ├─ model_runner.py                   # ASR/对齐模型加载与推理
   ├─ device_manager.py                 # 音频设备查询、去重、默认设备管理
   └─ mic_runner.py                     # 实时音频采集与分段转写
```

说明：`voice2text_core` 内每个文件都有模块说明，每个函数都有 docstring 描述用途。

## 3. 运行方式

### 3.1 自动虚拟环境切换

直接运行入口即可：

```powershell
python qwen3_local_infer.py --help
```

入口脚本会优先重启到项目虚拟环境 Python（按以下顺序查找）：
- `VOICE2TEXT_VENV_PYTHON`（若已设置）
- `.venv/Scripts/python.exe`（Windows）
- `.venv/bin/python`（Linux/macOS）
- `venv/Scripts/python.exe`（Windows）
- `venv/bin/python`（Linux/macOS）

### 3.2 路径环境变量（迁移复用）

以下变量可覆盖默认路径，避免改代码：

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `VOICE2TEXT_ROOT` | 项目根目录 | 全局根路径 |
| `VOICE2TEXT_MODELS_DIR` | `<ROOT>/models` | 模型目录根 |
| `VOICE2TEXT_RUNTIME_DIR` | `<ROOT>/runtime` | 运行期文件目录 |
| `VOICE2TEXT_ASR_17B_DIR` | `<MODELS_DIR>/Qwen3-ASR-1.7B` | 1.7B 模型目录 |
| `VOICE2TEXT_ASR_06B_DIR` | `<MODELS_DIR>/Qwen3-ASR-0.6B` | 0.6B 模型目录 |
| `VOICE2TEXT_ALIGNER_DIR` | `<MODELS_DIR>/Qwen3-ForcedAligner-0.6B` | 对齐模型目录 |
| `VOICE2TEXT_VENV_PYTHON` | 自动探测 | 虚拟环境 Python 解释器路径 |

说明：
- 支持绝对路径与相对路径。
- 相对路径会按 `VOICE2TEXT_ROOT`（或项目根目录）解析。

### 3.3 查看帮助

```powershell
python qwen3_local_infer.py --help
python qwen3_local_infer.py asr --help
python qwen3_local_infer.py align --help
python qwen3_local_infer.py mic --help
```

## 4. 命令与参数

### 4.1 `asr` 命令

示例：

```powershell
python qwen3_local_infer.py asr ^
  --audio "./audio.wav"
```

参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `1.7b` | `0.6b` 或 `1.7b` |
| `--audio` | 必填 | 本地音频路径或 URL |
| `--language` | `Chinese/English/Japanese` | 语言提示；默认按自动识别处理 |
| `--device` | `cuda:0`/`cpu` | CUDA 可用时默认 `cuda:0` |
| `--dtype` | `auto` | `auto/float16/bfloat16/float32` |
| `--max-new-tokens` | `512` | 最大生成 token |
| `--output-format` | `json` | `json` 或 `text` |
| `--return-timestamps` | 关闭 | 开启后联动 ForcedAligner 输出时间戳 |

### 4.2 `align` 命令

示例：

```powershell
python qwen3_local_infer.py align ^
  --audio "./audio.wav" ^
  --text "your reference text" ^
  --language English
```

参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--audio` | 必填 | 本地音频路径或 URL |
| `--text` | 必填 | 待对齐参考文本 |
| `--language` | 必填 | 语言名，如 `Chinese`/`English`/`Japanese` |
| `--device` | `cuda:0`/`cpu` | CUDA 可用时默认 `cuda:0` |
| `--dtype` | `auto` | `auto/float16/bfloat16/float32` |
| `--output-format` | `json` | `json` 或 `text` |

### 4.3 `mic` 命令

示例（实时转写到文件）：

```powershell
python qwen3_local_infer.py mic ^
  --device-index 26 ^
  --output-file "./live_transcript.txt"
```

参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `1.7b` | `0.6b` 延迟更低，`1.7b` 精度更高 |
| `--language` | `Chinese/English/Japanese` | 默认自动识别 |
| `--device` | `cuda:0`/`cpu` | 推理设备 |
| `--dtype` | `auto` | 精度类型 |
| `--max-new-tokens` | `256` | 每段最大 token |
| `--samplerate` | 设备默认值 | 采集采样率（内部会重采样到 16k） |
| `--block-sec` | `0.1` | 回调块时长（秒） |
| `--rms-threshold` | `0.01` | 语音激活阈值 |
| `--min-speech-sec` | `0.25` | 最短语音段时长 |
| `--min-silence-sec` | `0.35` | 静音结束阈值 |
| `--max-segment-sec` | `20.0` | 最长分段时长 |
| `--context-chars` | `160` | 上下文尾部字符数 |
| `--timestamp-mode` | `output` | `output`=输出时本地时间，`segment-start`=音频段起始时间 |
| `--show-timestamp`/`--no-show-timestamp` | 开启 | 是否输出 `[HH:MM:SS]` |
| `--device-index` | 无 | 指定输入设备，并覆盖默认设备 |
| `--list-devices` | 关闭 | 列出去重后的输入+系统音频捕获设备 |
| `--list-all-devices` | 关闭 | 列出全部输入设备（含虚拟/回录） |
| `--output-file` | 无 | 追加写入实时文本结果 |

## 5. 设备管理说明

### 5.1 查看设备

```powershell
python qwen3_local_infer.py mic --list-devices
python qwen3_local_infer.py mic --list-all-devices
```

输出格式固定为：

```text
index:<id>,name:<device_name>
```

`--list-devices`：去重后的推荐设备列表（包含麦克风输入 + 系统音频捕获输入）。

`--list-all-devices`：完整输入设备列表（排查兼容性用）。

### 5.2 默认设备逻辑

- 首次运行 `mic` 时，保存全量输入设备快照到 `runtime/microphone_devices.first_run.json`
- 若没有默认设备且当前终端可交互，会提示输入 `index`
- 选择后写入 `runtime/microphone_preferences.json`
- 后续使用 `--device-index` 会覆盖默认设备配置

## 6. 输出说明（四种核心功能）

### 6.1 ASR（0.6B）

- 支持 `--output-format json|text`
- `text` 模式只输出 `text` 内容

### 6.2 ASR（1.7B）

- 支持 `--output-format json|text`
- `text` 模式只输出 `text` 内容

### 6.3 ASR + 时间戳（`--return-timestamps`）

- 支持 `--output-format json|text`
- `json` 中 `time_stamps.items[]` 含 `text/start_time/end_time`
- `text` 模式仍只输出纯文本

### 6.4 align（强制对齐）

- 支持 `--output-format json|text`
- `json` 中 `items[]` 含 `text/start_time/end_time`
- `text` 模式仅输出拼接后的文本内容

补充：`mic` 命令为行式文本输出，不走 `--output-format`。

- 默认输出：`[HH:MM:SS] 文本`
- `--timestamp-mode output`（默认）：`HH:MM:SS` 为输出时本地时间
- `--timestamp-mode segment-start`：`HH:MM:SS` 为音频段起始时刻（更接近说话发生时间）
- 使用 `--no-show-timestamp`：`文本`
- 配置 `--output-file` 时，会把同样内容追加写入文件

## 7. 典型用法

### 7.1 0.6B 快速转写

```powershell
python qwen3_local_infer.py asr ^
  --model 0.6b ^
  --audio "./demo.wav" ^
  --output-format text
```

### 7.2 1.7B 高精度 + 时间戳

```powershell
python qwen3_local_infer.py asr ^
  --model 1.7b ^
  --audio "./demo.wav" ^
  --return-timestamps ^
  --output-format json
```

### 7.3 监听系统播放音频（回录设备）

```powershell
python qwen3_local_infer.py mic --list-all-devices
python qwen3_local_infer.py mic ^
  --device-index 28 ^
  --output-file "./live_transcript.txt"
```

## 8. 已知限制

- `mic` 为“静音切段 + 快速转写”方案，不是 token 级流式 ASR。
- 某些系统回录设备可能报 `Invalid device [PaErrorCode -9996]`，可尝试：
  - 切换到 `--list-all-devices` 中的其他回录设备
  - 手动指定 `--samplerate` 与设备默认采样率一致

## 9. 参考链接

- ModelScope: https://modelscope.cn/models/Qwen/Qwen3-ASR-1.7B
- GitHub: https://github.com/QwenLM/Qwen3-ASR

## 10. 文档维护规则（随时更新）

以下任一变化发生时，必须同步更新本 README 与 `requirements.txt`：

- 命令参数变化
- 模型目录变化
- 输出格式/字段变化
- 实时转写行为变化
- 依赖版本变化（尤其 `torch`、`flash-attn`、`qwen-asr`、`sounddevice`）

建议维护步骤：

1. 运行 `--help` 校对参数。
2. 至少实跑一条 `asr`、一条 `align`、一条 `mic --list-devices`。
3. 更新 README 对应章节与示例。
4. 更新 `requirements.txt` 的版本说明日期。

