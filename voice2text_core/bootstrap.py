"""Bootstrap helpers.

This module keeps startup logic lightweight and stdlib-only.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional


def project_root() -> Path:
    """Return repository root path."""
    return Path(__file__).resolve().parent.parent


def _candidate_venv_pythons(root: Path) -> Iterable[Path]:
    """Yield possible venv python executables across platforms."""
    # Highest priority: explicit override for migrated/custom deployments.
    explicit = os.environ.get("VOICE2TEXT_VENV_PYTHON")
    if explicit:
        yield Path(explicit).expanduser()

    # Conventional venv locations.
    yield root / ".venv" / "Scripts" / "python.exe"  # Windows
    yield root / ".venv" / "bin" / "python"  # Linux/macOS
    yield root / "venv" / "Scripts" / "python.exe"  # Windows alt name
    yield root / "venv" / "bin" / "python"  # Linux/macOS alt name


def project_venv_python() -> Optional[Path]:
    """Return the first existing project venv python executable."""
    root = project_root()
    for candidate in _candidate_venv_pythons(root):
        if candidate.exists():
            return candidate
    return None


def ensure_project_venv_python(script_path: Path, argv: List[str]) -> None:
    """Re-launch current command under project .venv python if needed."""
    if os.environ.get("VOICE2TEXT_SKIP_VENV_BOOTSTRAP") == "1":
        return

    venv_python = project_venv_python()
    if venv_python is None:
        return

    try:
        current_python = Path(sys.executable).resolve()
        venv_python_resolved = venv_python.resolve()
    except OSError:
        return

    if current_python == venv_python_resolved:
        return

    child_env = dict(os.environ)
    child_env["VOICE2TEXT_SKIP_VENV_BOOTSTRAP"] = "1"
    result = subprocess.run([str(venv_python_resolved), str(script_path), *argv], env=child_env)
    raise SystemExit(result.returncode)
