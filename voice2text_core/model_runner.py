"""Model loading and inference command handlers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

from .formatters import format_align_text, format_asr_text
from .io_utils import normalize_language, to_jsonable
from .paths import ALIGNER_DIR, ASR_06B_DIR, ASR_17B_DIR


def pick_dtype(dtype_name: str) -> torch.dtype:
    """Map CLI dtype option to torch dtype."""
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


def get_asr_dir(model_size: str) -> Path:
    """Return local checkpoint directory for selected ASR size."""
    return ASR_17B_DIR if model_size == "1.7b" else ASR_06B_DIR


def _asr_load_kwargs(device: str, dtype: torch.dtype, max_new_tokens: int, with_aligner: bool) -> Dict[str, Any]:
    """Build kwargs for Qwen3ASRModel.from_pretrained."""
    kwargs: Dict[str, Any] = {
        "dtype": dtype,
        "max_new_tokens": max_new_tokens,
        "device_map": device if device.startswith("cuda") else "cpu",
    }
    if with_aligner:
        kwargs["forced_aligner"] = str(ALIGNER_DIR)
        kwargs["forced_aligner_kwargs"] = {
            "dtype": dtype,
            "device_map": device if device.startswith("cuda") else "cpu",
        }
    return kwargs


def load_asr_model(
    asr_model_path: Path,
    device: str,
    dtype: torch.dtype,
    max_new_tokens: int,
    with_aligner: bool,
) -> Qwen3ASRModel:
    """Load ASR model for transcription command."""
    return Qwen3ASRModel.from_pretrained(
        str(asr_model_path), **_asr_load_kwargs(device, dtype, max_new_tokens, with_aligner)
    )


def run_asr_command(args: argparse.Namespace) -> None:
    """Run ASR inference and print output in selected format."""
    model = load_asr_model(
        asr_model_path=get_asr_dir(args.model),
        device=args.device,
        dtype=pick_dtype(args.dtype),
        max_new_tokens=args.max_new_tokens,
        with_aligner=args.return_timestamps,
    )

    results = model.transcribe(
        audio=args.audio,
        language=normalize_language(args.language),
        return_time_stamps=args.return_timestamps,
    )

    if args.output_format == "text":
        print(format_asr_text(results))
    else:
        print(json.dumps(to_jsonable(results), ensure_ascii=False, indent=2))


def run_align_command(args: argparse.Namespace) -> None:
    """Run forced alignment and print output in selected format."""
    model = Qwen3ForcedAligner.from_pretrained(
        str(ALIGNER_DIR),
        dtype=pick_dtype(args.dtype),
        device_map=args.device if args.device.startswith("cuda") else "cpu",
    )

    results = model.align(audio=args.audio, text=args.text, language=args.language)

    if args.output_format == "text":
        print(format_align_text(results))
    else:
        print(json.dumps(to_jsonable(results), ensure_ascii=False, indent=2))

