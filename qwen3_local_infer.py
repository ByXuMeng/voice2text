"""Project entrypoint.

Responsibilities:
- Ensure the command runs under this project's .venv interpreter when available.
- Delegate all CLI logic to the core package.
"""

from __future__ import annotations

from pathlib import Path
import sys

from voice2text_core.bootstrap import ensure_project_venv_python


def main() -> None:
    """Run bootstrap checks and dispatch CLI commands."""
    ensure_project_venv_python(Path(__file__).resolve(), sys.argv[1:])
    from voice2text_core.cli import run_cli

    run_cli()


if __name__ == "__main__":
    main()
