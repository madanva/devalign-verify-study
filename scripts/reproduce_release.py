"""Reproduce the public human-study analysis and release figures."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).parents[1]
def _run(command: list[str], *, cwd: Path = ROOT) -> None:
    """Run one reproduction step and surface its command on failure."""

    subprocess.run(command, cwd=cwd, check=True)


def reproduce() -> None:
    """Recompute the public analysis and all release figures."""

    _run([sys.executable, "scripts/analyze_human_preference_study_v3.py"])
    _run([sys.executable, "scripts/plot_release_figures.py"])


def main() -> None:
    """Run the complete release reproduction workflow."""

    reproduce()


if __name__ == "__main__":
    main()
