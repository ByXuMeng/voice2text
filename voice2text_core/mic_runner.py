"""Real-time microphone/system-audio transcription runtime."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .device_manager import (
    filter_and_dedupe_devices,
    query_input_devices,
    resolve_device_index,
    save_first_run_snapshot,
)
from .io_utils import append_output_line, normalize_language
from .model_runner import get_asr_dir, load_asr_model, pick_dtype


def _print_device_lines(devices: List[Dict[str, Any]]) -> None:
    """Print device lines as index/name pairs."""
    for d in devices:
        print(f"index:{d['index']},name:{d['name']}")


def run_mic_command(args: argparse.Namespace) -> None:
    """Run low-latency segmented real-time transcription from selected input device."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit("sounddevice is not installed. Run: pip install sounddevice") from exc

    raw_devices = query_input_devices(sd)
    if not raw_devices:
        raise SystemExit("No microphone input devices found.")
    save_first_run_snapshot(raw_devices)
    devices = filter_and_dedupe_devices(raw_devices)

    if args.list_all_devices:
        _print_device_lines(raw_devices)
        return
    if args.list_devices:
        _print_device_lines(devices)
        return

    output_path = Path(args.output_file).resolve() if args.output_file else None
    audio_q: Queue[Tuple[np.ndarray, int]] = Queue()
    transcript_parts: List[str] = []
    target_sr = 16000

    selected_device_index, selected_device_name = resolve_device_index(devices, args.device_index)
    model = load_asr_model(
        asr_model_path=get_asr_dir(args.model),
        device=args.device,
        dtype=pick_dtype(args.dtype),
        max_new_tokens=args.max_new_tokens,
        with_aligner=False,
    )

    if args.samplerate is not None:
        capture_sr = args.samplerate
    else:
        dev = sd.query_devices(selected_device_index, "input")
        capture_sr = int(dev["default_samplerate"])

    stream_started_at = datetime.now()
    captured_samples = 0

    def _format_timestamp_for_sample(sample_index: Optional[int]) -> str:
        """Format HH:MM:SS timestamp from capture timeline (fallback: now)."""
        if sample_index is None:
            return datetime.now().strftime("%H:%M:%S")
        return (stream_started_at + timedelta(seconds=sample_index / capture_sr)).strftime("%H:%M:%S")

    def log_line(text: str, sample_index: Optional[int] = None) -> None:
        """Print runtime transcript line and optionally append to file."""
        if args.show_timestamp:
            if args.timestamp_mode == "segment-start" and sample_index is not None:
                stamp = _format_timestamp_for_sample(sample_index)
            else:
                stamp = datetime.now().strftime("%H:%M:%S")
            line = f"[{stamp}] {text}"
        else:
            line = text
        print(line, flush=True)
        append_output_line(output_path, line)

    def callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        """Audio callback: push current frame into queue."""
        del frames, time_info
        nonlocal captured_samples
        if status:
            print(f"[audio-status] {status}", file=sys.stderr, flush=True)
        frame = indata[:, 0].copy()
        frame_start = captured_samples
        captured_samples += len(frame)
        audio_q.put((frame, frame_start))

    def transcribe_segment(segment: np.ndarray, segment_start_sample: Optional[int]) -> None:
        """Transcribe one segmented chunk and emit plain transcript line."""
        duration_sec = len(segment) / capture_sr
        if duration_sec < args.min_speech_sec:
            return

        pcm = segment.astype(np.float32)
        if capture_sr != target_sr:
            import librosa

            pcm = librosa.resample(pcm, orig_sr=capture_sr, target_sr=target_sr)

        context = " ".join(transcript_parts)[-args.context_chars :] if args.context_chars > 0 else ""
        results = model.transcribe(
            audio=(pcm, target_sr),
            context=context,
            language=normalize_language(args.language),
            return_time_stamps=False,
        )
        text = results[0].text.strip()
        if not text:
            return
        if transcript_parts and text == transcript_parts[-1]:
            return
        transcript_parts.append(text)
        log_line(text, sample_index=segment_start_sample)

    print("Real-time transcription started. Press Ctrl+C to stop.", flush=True)
    print(f"Microphone: [{selected_device_index}] {selected_device_name}", flush=True)
    print(f"Capture sample rate: {capture_sr} Hz | ASR sample rate: {target_sr} Hz", flush=True)
    if output_path is not None:
        print(f"Transcript file: {output_path}", flush=True)

    speaking = False
    segment_frames: List[np.ndarray] = []
    silence_sec = 0.0
    segment_start_sample: Optional[int] = None

    stream_kwargs: Dict[str, Any] = {
        "samplerate": capture_sr,
        "channels": 1,
        "dtype": "float32",
        "blocksize": int(args.block_sec * capture_sr),
        "callback": callback,
        "device": selected_device_index,
    }

    try:
        stream_started_at = datetime.now()
        with sd.InputStream(**stream_kwargs):
            while True:
                try:
                    frame, frame_start_sample = audio_q.get(timeout=0.2)
                except Empty:
                    continue

                frame_sec = len(frame) / capture_sr
                rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
                is_voice = rms >= args.rms_threshold

                if is_voice:
                    if not speaking:
                        speaking = True
                        segment_frames = []
                        silence_sec = 0.0
                        segment_start_sample = frame_start_sample
                    segment_frames.append(frame)
                    silence_sec = 0.0
                elif speaking:
                    segment_frames.append(frame)
                    silence_sec += frame_sec

                if not speaking:
                    continue

                segment_len_sec = sum(len(x) for x in segment_frames) / capture_sr
                segment_too_long = segment_len_sec >= args.max_segment_sec
                segment_ended = silence_sec >= args.min_silence_sec
                if not segment_too_long and not segment_ended:
                    continue

                ending_silence_sec = silence_sec
                segment = np.concatenate(segment_frames, axis=0)
                speaking = False
                segment_frames = []
                silence_sec = 0.0
                transcribe_start_sample = segment_start_sample
                segment_start_sample = None

                if ending_silence_sec > 0:
                    trim = int(ending_silence_sec * capture_sr)
                    if 0 < trim < len(segment):
                        segment = segment[:-trim]

                transcribe_segment(segment, transcribe_start_sample)

    except KeyboardInterrupt:
        if speaking and segment_frames:
            segment = np.concatenate(segment_frames, axis=0)
            transcribe_segment(segment, segment_start_sample)
        print("\nStopped.", flush=True)
    except sd.PortAudioError as exc:
        raise SystemExit(
            f"Failed to open microphone stream: {exc}\n"
            "Try: `mic --list-devices` and set `--device-index` / `--samplerate`."
        ) from exc
