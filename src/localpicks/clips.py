"""30-second preview clips, cut from the middle of each track with ffmpeg.

A clip is cut from the file on the music drive the first time it is played
and cached as a small MP3 on the internal drive, by file hash, so later plays
never touch the drive. Clips stay on this machine: the cache folder is
git-ignored and nothing here uploads anything.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

CLIP_SECONDS = 30.0
BITRATE = "96k"


class ClipUnavailable(Exception):
    """The clip is not cached and cannot be cut now (for example, the drive is not mounted)."""


def clip_path(cache_dir: Path, file_hash: str) -> Path:
    return cache_dir / "clips" / f"{file_hash}.mp3"


def clip_window(duration_seconds: float, seconds: float = CLIP_SECONDS) -> tuple[float, float]:
    """(start, length) of the clip: centred on the middle of the track."""
    length = min(seconds, max(duration_seconds, 0.0)) or seconds
    start = max(0.0, duration_seconds / 2 - length / 2)
    return start, length


def ensure_clip(
    library: Path | None,
    cache_dir: Path,
    file_path: str,
    file_hash: str,
    duration_seconds: float,
) -> Path:
    """Return the cached clip, cutting it first if needed."""
    out = clip_path(cache_dir, file_hash)
    if out.exists():
        return out
    if library is None or not library.is_dir():
        raise ClipUnavailable("Connect the music drive to play this track.")
    source = library / file_path
    if not source.is_file():
        raise ClipUnavailable("The audio file is missing from the music drive.")

    start, length = clip_window(duration_seconds)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem + ".partial.mp3")
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(source),
        "-vn", "-map_metadata", "-1", "-ac", "2", "-ar", "44100",
        "-codec:a", "libmp3lame", "-b:a", BITRATE,
        # half-second fades so the clip does not start or stop with a click
        "-af", f"afade=t=in:d=0.5,afade=t=out:st={max(length - 0.5, 0):.3f}:d=0.5",
        str(partial),
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0 or not partial.exists():
        partial.unlink(missing_ok=True)
        message = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ClipUnavailable(f"Could not cut a clip: {message[-1] if message else 'ffmpeg failed'}")
    os.replace(partial, out)
    return out
