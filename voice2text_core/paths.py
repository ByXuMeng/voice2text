"""Project path constants used by runtime modules."""

import os
from pathlib import Path


def _resolve_env_path(env_name: str, default: Path, *, base: Path) -> Path:
    """Resolve path from env override; support relative paths against base."""
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default.resolve()
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (base / candidate).resolve()
    return candidate


_DEFAULT_ROOT = Path(__file__).resolve().parent.parent
ROOT = _resolve_env_path("VOICE2TEXT_ROOT", _DEFAULT_ROOT, base=_DEFAULT_ROOT)
MODELS_DIR = _resolve_env_path("VOICE2TEXT_MODELS_DIR", ROOT / "models", base=ROOT)
RUNTIME_DIR = _resolve_env_path("VOICE2TEXT_RUNTIME_DIR", ROOT / "runtime", base=ROOT)

ASR_17B_DIR = _resolve_env_path("VOICE2TEXT_ASR_17B_DIR", MODELS_DIR / "Qwen3-ASR-1.7B", base=ROOT)
ASR_06B_DIR = _resolve_env_path("VOICE2TEXT_ASR_06B_DIR", MODELS_DIR / "Qwen3-ASR-0.6B", base=ROOT)
ALIGNER_DIR = _resolve_env_path("VOICE2TEXT_ALIGNER_DIR", MODELS_DIR / "Qwen3-ForcedAligner-0.6B", base=ROOT)

MIC_DEVICE_SNAPSHOT_FILE = RUNTIME_DIR / "microphone_devices.first_run.json"
MIC_PREFERENCES_FILE = RUNTIME_DIR / "microphone_preferences.json"
