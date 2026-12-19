"""Optional music source separation using the Demucs command-line engine."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


DEFAULT_MODEL = "htdemucs"
EXPECTED_STEMS = ("vocals", "drums", "bass", "other", "guitar", "piano")


def separate_audio(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    device: str | None = None,
    jobs: int | None = None,
) -> dict[str, Path]:
    """Separate a mixed recording into stems using an installed Demucs package.

    Demucs is optional because it downloads a neural model and can require
    substantial RAM/VRAM. The returned mapping contains only stems that exist.
    """
    source = Path(input_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()

    if not source.is_file():
        raise FileNotFoundError(f"Input audio file does not exist: {source}")
    if not model or any(part in model for part in ("/", "\\", "..")):
        raise ValueError("Invalid Demucs model name.")
    if jobs is not None and jobs < 1:
        raise ValueError("jobs must be greater than zero.")

    try:
        import demucs  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Source separation is optional. Install it with: "
            "python -m pip install 'midi-transformer[separation]'"
        ) from exc

    destination.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "demucs.separate",
        "-n", model,
        "-o", str(destination),
        str(source),
    ]
    if device:
        command.extend(["-d", device])
    if jobs:
        command.extend(["-j", str(jobs)])

    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise RuntimeError(f"Could not start Demucs: {exc}") from exc

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "No error details returned.").strip()
        raise RuntimeError(f"Demucs separation failed (exit {result.returncode}): {detail[-3000:]}")

    stem_dir = destination / model / source.stem
    stems = {
        name: stem_dir / f"{name}.wav"
        for name in EXPECTED_STEMS
        if (stem_dir / f"{name}.wav").is_file()
    }
    if not stems:
        raise RuntimeError(
            f"Demucs finished but no expected stems were found under {stem_dir}. "
            "Check the installed Demucs version and selected model."
        )
    return stems
