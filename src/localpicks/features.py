"""Handcrafted librosa features and the MFCC baseline."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

ANALYSIS_RATE = 22_050
N_MFCC = 20
SILENCE_RMS = 1e-4

_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Krumhansl-Kessler key profiles.
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


@dataclass(frozen=True)
class AudioFeatures:
    bpm: float
    musical_key: str
    mode: str
    loudness: float
    spectral_centroid: float
    onset_density: float
    harmonic_percussive_ratio: float | None
    mfcc_vector: np.ndarray


def is_silent(window: np.ndarray) -> bool:
    return float(np.sqrt(np.mean(np.square(window)))) < SILENCE_RMS


def _resample(windows: list[np.ndarray], sample_rate: int) -> list[np.ndarray]:
    return [
        librosa.resample(
            window, orig_sr=sample_rate, target_sr=ANALYSIS_RATE, res_type="soxr_hq"
        )
        for window in windows
    ]


def _summarize_mfcc(frames: np.ndarray) -> np.ndarray:
    return np.concatenate([frames.mean(axis=1), frames.var(axis=1)]).astype(np.float32)


def mfcc_vector(windows: list[np.ndarray], sample_rate: int) -> np.ndarray:
    """The MFCC baseline alone, computed exactly as in extract_features."""
    frames = [
        librosa.feature.mfcc(y=window, sr=ANALYSIS_RATE, n_mfcc=N_MFCC)
        for window in _resample(windows, sample_rate)
    ]
    return _summarize_mfcc(np.concatenate(frames, axis=1))


def extract_features(windows: list[np.ndarray], sample_rate: int) -> AudioFeatures:
    """Summarize non-silent windows of one track."""
    resampled = _resample(windows, sample_rate)
    per_window = [_analyse_window(window) for window in resampled]
    all_samples = np.concatenate(resampled)
    mfcc_frames = np.concatenate([item["mfcc"] for item in per_window], axis=1)
    harmonic = sum(item["harmonic"] for item in per_window)
    percussive = sum(item["percussive"] for item in per_window)
    musical_key, mode = estimate_key(sum(item["chroma"] for item in per_window))

    return AudioFeatures(
        bpm=float(np.median([item["bpm"] for item in per_window])),
        musical_key=musical_key,
        mode=mode,
        loudness=float(20 * np.log10(np.sqrt(np.mean(np.square(all_samples))))),
        spectral_centroid=float(np.mean([item["centroid"] for item in per_window])),
        onset_density=float(np.mean([item["onset_density"] for item in per_window])),
        harmonic_percussive_ratio=float(harmonic / percussive) if percussive > 0 else None,
        mfcc_vector=_summarize_mfcc(mfcc_frames),
    )


def estimate_key(chroma: np.ndarray) -> tuple[str, str]:
    """Return the (note, mode) whose key profile best matches a 12-bin chroma."""
    best = ("C", "major")
    best_score = -np.inf
    for mode, profile in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
        for shift, note in enumerate(_NOTES):
            score = np.corrcoef(chroma, np.roll(profile, shift))[0, 1]
            if score > best_score:
                best_score = score
                best = (note, mode)
    return best


def _analyse_window(window: np.ndarray) -> dict:
    envelope = librosa.onset.onset_strength(y=window, sr=ANALYSIS_RATE)
    onsets = librosa.onset.onset_detect(onset_envelope=envelope, sr=ANALYSIS_RATE)
    spectrum = librosa.stft(window)
    harmonic, percussive = librosa.decompose.hpss(spectrum)
    magnitude = np.abs(spectrum)
    return {
        "bpm": float(librosa.feature.tempo(onset_envelope=envelope, sr=ANALYSIS_RATE)[0]),
        "onset_density": len(onsets) / (len(window) / ANALYSIS_RATE),
        "centroid": float(
            librosa.feature.spectral_centroid(S=magnitude, sr=ANALYSIS_RATE).mean()
        ),
        "harmonic": float(np.sum(np.abs(harmonic) ** 2)),
        "percussive": float(np.sum(np.abs(percussive) ** 2)),
        "chroma": librosa.feature.chroma_cqt(y=window, sr=ANALYSIS_RATE).sum(axis=1),
        "mfcc": librosa.feature.mfcc(y=window, sr=ANALYSIS_RATE, n_mfcc=N_MFCC),
    }
