"""CLI parser and command dispatch."""

from __future__ import annotations

import argparse

import torch

from .mic_runner import run_mic_command
from .model_runner import run_align_command, run_asr_command
from .paths import ALIGNER_DIR, ASR_06B_DIR, ASR_17B_DIR


class CliHelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawTextHelpFormatter):
    """Formatter that keeps line breaks and also prints default values."""


def check_models_exist() -> None:
    """Fail fast when required local model directories are missing."""
    missing = [p for p in (ASR_17B_DIR, ASR_06B_DIR, ALIGNER_DIR) if not p.exists()]
    if missing:
        lines = "\n".join(str(p) for p in missing)
        raise SystemExit(f"Missing local model directories:\n{lines}")


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI parser with asr/align/mic subcommands."""
    parser = argparse.ArgumentParser(
        description="Run local Qwen3-ASR and Qwen3-ForcedAligner models.",
        formatter_class=CliHelpFormatter,
        epilog=(
            "Quick config guide:\n"
            "  asr:\n"
            "    --model {0.6b,1.7b}          0.6b 更快，1.7b 更准\n"
            "    --language Chinese/English/Japanese  默认自动识别\n"
            "    --output-format {json,text}  text 仅输出文本内容\n"
            "    --return-timestamps          需要时间戳时开启\n"
            "\n"
            "  mic:\n"
            "    --list-devices               查看推荐输入设备（index:,name:）\n"
            "    --device-index N             指定并覆盖默认输入设备\n"
            "    --show-timestamp/--no-show-timestamp\n"
            "    --rms-threshold              灵敏度：低=更敏感，高=更稳\n"
            "    --block-sec                  更小延迟更低，但 CPU 负担更高\n"
            "    --output-file FILE           追加写入实时文本\n"
            "\n"
            "Run `<command> --help` for detailed options:\n"
            "  qwen3_local_infer.py asr --help\n"
            "  qwen3_local_infer.py mic --help"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    asr_parser = subparsers.add_parser(
        "asr",
        help="Run ASR with local Qwen3-ASR model.",
        description="Offline ASR transcription with local Qwen3-ASR checkpoints.",
        formatter_class=CliHelpFormatter,
        epilog=(
            "ASR tuning notes:\n"
            "  - 默认模型为 1.7b，适合准确率优先。\n"
            "  - 追求速度可改 --model 0.6b。\n"
            "  - 默认语言 Chinese/English/Japanese 代表自动识别。\n"
            "  - --output-format text 只输出 text 字段，便于直接写文件/管道。\n"
            "  - --return-timestamps 会联动本地 ForcedAligner 输出时间戳。"
        ),
    )
    asr_parser.add_argument("--model", choices=["0.6b", "1.7b"], default="1.7b", help="ASR model size.")
    asr_parser.add_argument("--audio", required=True, help="Local audio path or URL.")
    asr_parser.add_argument(
        "--language",
        default="Chinese/English/Japanese",
        help="Language hint. Chinese/English/Japanese means auto detection.",
    )
    asr_parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu", help="Torch device map, e.g. cuda:0 or cpu.")
    asr_parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto", help="Inference dtype.")
    asr_parser.add_argument("--max-new-tokens", type=int, default=512, help="Max generation tokens per sample.")
    asr_parser.add_argument("--output-format", choices=["json", "text"], default="json", help="Output format for ASR results.")
    asr_parser.add_argument("--return-timestamps", action="store_true", help="Enable timestamps by loading local Qwen3-ForcedAligner-0.6B.")
    asr_parser.set_defaults(func=run_asr_command)

    align_parser = subparsers.add_parser("align", help="Run forced alignment with local aligner model.")
    align_parser.add_argument("--audio", required=True, help="Local audio path or URL.")
    align_parser.add_argument("--text", required=True, help="Reference text for alignment.")
    align_parser.add_argument("--language", required=True, help="Language name, e.g. Chinese/English.")
    align_parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    align_parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    align_parser.add_argument("--output-format", choices=["json", "text"], default="json", help="Output format for alignment results.")
    align_parser.set_defaults(func=run_align_command)

    mic_parser = subparsers.add_parser(
        "mic",
        help="Real-time microphone transcription.",
        description="Low-latency segmented transcription from microphone/system-audio input devices.",
        formatter_class=CliHelpFormatter,
        epilog=(
            "MIC tuning notes:\n"
            "  - 先用 --list-devices 查看推荐设备（输出: index:<id>,name:<name>）。\n"
            "  - 第一次可交互选择后会保存默认设备；后续用 --device-index 可切换并覆盖默认值。\n"
            "  - 降低延迟: 调小 --block-sec / --min-silence-sec。\n"
            "  - 提高稳健性: 适当调高 --rms-threshold。\n"
            "  - --no-show-timestamp 可输出纯文本。"
        ),
    )
    mic_parser.add_argument("--model", choices=["0.6b", "1.7b"], default="1.7b", help="ASR model size.")
    mic_parser.add_argument(
        "--language",
        default="Chinese/English/Japanese",
        help="Language hint. Chinese/English/Japanese means auto detection.",
    )
    mic_parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu", help="Torch device map, e.g. cuda:0 or cpu.")
    mic_parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto", help="Inference dtype.")
    mic_parser.add_argument("--max-new-tokens", type=int, default=256, help="Max generation tokens per segment.")
    mic_parser.add_argument("--samplerate", type=int, default=None, help="Input sample rate. If omitted, use selected device default.")
    mic_parser.add_argument("--block-sec", type=float, default=0.1, help="Callback block duration (seconds). Smaller means lower latency.")
    mic_parser.add_argument("--rms-threshold", type=float, default=0.01, help="Voice activity threshold (RMS). Lower = more sensitive.")
    mic_parser.add_argument("--min-speech-sec", type=float, default=0.25, help="Minimum speech segment duration to transcribe.")
    mic_parser.add_argument("--min-silence-sec", type=float, default=0.35, help="Silence duration to close current segment.")
    mic_parser.add_argument("--max-segment-sec", type=float, default=20.0, help="Force flush segment when this duration is reached.")
    mic_parser.add_argument("--context-chars", type=int, default=160, help="Tail characters from history used as ASR context.")
    mic_parser.add_argument(
        "--timestamp-mode",
        choices=["output", "segment-start"],
        default="output",
        help="Timestamp source: output=current local time, segment-start=audio segment start time.",
    )
    mic_parser.add_argument(
        "--show-timestamp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefix each output line with [HH:MM:SS]. Use --no-show-timestamp to disable.",
    )
    mic_parser.add_argument("--device-index", type=int, default=None, help="Input device index. Providing this will replace saved default device.")
    mic_parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List deduped input + system-audio capture devices as: index:<id>,name:<device_name>.",
    )
    mic_parser.add_argument(
        "--list-all-devices",
        action="store_true",
        help="List all input devices (includes virtual/system loopback entries).",
    )
    mic_parser.add_argument("--output-file", default=None, help="Optional txt path for appending realtime transcript lines.")
    mic_parser.set_defaults(func=run_mic_command)

    return parser


def run_cli() -> None:
    """Parse CLI args and dispatch selected command."""
    check_models_exist()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
