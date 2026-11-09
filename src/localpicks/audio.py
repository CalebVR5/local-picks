"""Decode analysis windows from audio files with ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000
WINDOW_SECONDS = 10.0
WINDOW_POSITIONS = (0.25, 0.50, 0.75)
_MIN_SECONDS = 1.0


class AudioDecodeError(Exception):
    """A window of audio could not be decoded."""


def window_starts(duration_seconds: float) -> list[float]:
    """Start times for windows centred 25%, 50% and 75% into the track."""
    latest = max(duration_seconds - WINDOW_SECONDS, 0.0)
    return [
        min(max(duration_seconds * position - WINDOW_SECONDS / 2, 0.0), latest)
        for position in WINDOW_POSITIONS
    ]


def decode_window(
    path: Path,
    start_seconds: float,
    seconds: float = WINDOW_SECONDS,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Decode one mono float32 window, at most `seconds` long."""
    command = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-ss", f"{start_seconds:.3f}",
        "-t", f"{seconds:.3f}",
        "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise AudioDecodeError(message or f"ffmpeg exit {result.returncode}")

    samples = np.frombuffer(result.stdout, dtype=np.float32)
    if len(samples) < _MIN_SECONDS * sample_rate:
        raise AudioDecodeError(f"only {len(samples)} samples decoded")
    return samples[: int(seconds * sample_rate)].copy()


def decode_windows(path: Path, duration_seconds: float) -> list[np.ndarray]:
    return [decode_window(path, start) for start in window_starts(duration_seconds)]
