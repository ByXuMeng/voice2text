"""Microphone/system-audio device discovery and default device state."""

from __future__ import annotations

import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from .io_utils import read_json_dict, write_json_dict
from .paths import MIC_DEVICE_SNAPSHOT_FILE, MIC_PREFERENCES_FILE


def query_input_devices(sd_module: Any) -> List[Dict[str, Any]]:
    """Query all input-capable devices from sounddevice."""
    hostapis = sd_module.query_hostapis()
    devices: List[Dict[str, Any]] = []
    for d in sd_module.query_devices():
        if int(d.get("max_input_channels", 0)) <= 0:
            continue
        hostapi_index = int(d["hostapi"])
        hostapi_name = str(hostapis[hostapi_index]["name"]) if 0 <= hostapi_index < len(hostapis) else str(hostapi_index)
        devices.append(
            {
                "index": int(d["index"]),
                "name": str(d["name"]),
                "hostapi": hostapi_index,
                "hostapi_name": hostapi_name,
                "max_input_channels": int(d["max_input_channels"]),
                "default_samplerate": float(d["default_samplerate"]),
            }
        )
    devices.sort(key=lambda x: x["index"])
    return devices


def _normalize_device_name(name: str) -> str:
    """Normalize device name for de-duplication."""
    return " ".join(name.strip().lower().split())


def _hostapi_score(hostapi_name: str) -> int:
    """Rank host API preference for dedup selection."""
    lower = hostapi_name.lower()
    if "wasapi" in lower:
        return 40
    if "wdm-ks" in lower:
        return 30
    if "directsound" in lower:
        return 20
    if "mme" in lower:
        return 10
    return 0


def _device_rank(d: Dict[str, Any]) -> Tuple[int, int, float, int]:
    """Build comparable rank tuple for dedupe pick."""
    return (
        _hostapi_score(str(d.get("hostapi_name", ""))),
        int(d.get("max_input_channels", 0)),
        float(d.get("default_samplerate", 0.0)),
        -int(d.get("index", 0)),
    )


def filter_and_dedupe_devices(raw_devices: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep input/system-audio sources and dedupe same-name entries."""
    best_by_name: Dict[str, Dict[str, Any]] = {}
    for d in raw_devices:
        key = _normalize_device_name(str(d["name"]))
        current = best_by_name.get(key)
        if current is None or _device_rank(d) > _device_rank(current):
            best_by_name[key] = d

    deduped = list(best_by_name.values())
    deduped.sort(key=lambda x: x["index"])
    return deduped


def save_first_run_snapshot(raw_devices: List[Dict[str, Any]]) -> None:
    """Persist first-run full input device snapshot once."""
    if MIC_DEVICE_SNAPSHOT_FILE.exists():
        return
    write_json_dict(
        MIC_DEVICE_SNAPSHOT_FILE,
        {
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "device_count": len(raw_devices),
            "devices": raw_devices,
        },
    )


def _device_map(devices: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """Create index->device mapping."""
    return {int(d["index"]): d for d in devices}


def _select_device_interactive(devices: List[Dict[str, Any]]) -> int:
    """Ask user to select one device index in interactive shell."""
    print("No default microphone is configured. Please choose one device index:")
    for d in devices:
        print(f"  [{d['index']}] {d['name']}")
    while True:
        raw = input("Enter device index: ").strip()
        try:
            idx = int(raw)
        except ValueError:
            print("Invalid number. Try again.")
            continue
        if any(int(d["index"]) == idx for d in devices):
            return idx
        print("Index not found. Try again.")


def resolve_device_index(devices: List[Dict[str, Any]], requested_index: Optional[int]) -> Tuple[int, str]:
    """Resolve runtime input device and update default preference when changed."""
    prefs = read_json_dict(MIC_PREFERENCES_FILE)
    dev_map = _device_map(devices)
    saved_idx = prefs.get("default_input_device_index")
    chosen_idx: Optional[int] = None

    if requested_index is not None:
        if requested_index not in dev_map:
            raise SystemExit(f"Input device index {requested_index} not found. Use `mic --list-devices` first.")
        chosen_idx = requested_index
    elif isinstance(saved_idx, int) and saved_idx in dev_map:
        chosen_idx = saved_idx
    else:
        if not sys.stdin.isatty():
            lines = [f"[{d['index']}] {d['name']}" for d in devices]
            raise SystemExit(
                "No default microphone configured and current session is non-interactive.\n"
                "Please choose a device with `--device-index`.\n"
                + "\n".join(lines)
            )
        chosen_idx = _select_device_interactive(devices)

    chosen = dev_map[chosen_idx]
    if saved_idx != chosen_idx:
        write_json_dict(
            MIC_PREFERENCES_FILE,
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "default_input_device_index": chosen_idx,
                "default_input_device_name": chosen["name"],
            },
        )
        print(f"Default microphone set to [{chosen_idx}] {chosen['name']}", flush=True)
    return chosen_idx, str(chosen["name"])

