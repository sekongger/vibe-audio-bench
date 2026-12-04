"""Pluggable SFX onset detection backends (librosa built-in + optional madmom plugin)."""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np


class OnsetBackend(Protocol):
    """Interface for lossless stem transient onset detectors."""

    name: str

    def is_available(self) -> bool: ...

    def detect_onsets_ms(self, audio: np.ndarray, sr: int) -> list[float]: ...


def _refine_onset_start_ms(
    audio: np.ndarray,
    sr: int,
    peak_time_sec: float,
    lookback_ms: float = 20.0,
    lookahead_ms: float = 10.0,
) -> float:
    """Refine a spectral-flux onset peak to the true leading energy edge (ms)."""
    n = len(audio)
    center = int(round(peak_time_sec * sr))
    start = max(0, center - int(round(lookback_ms * sr / 1000.0)))
    end = min(n, center + int(round(lookahead_ms * sr / 1000.0)))
    seg = np.abs(audio[start:end])
    if len(seg) == 0:
        return peak_time_sec * 1000.0

    # Smooth absolute envelope with 1.5 ms boxcar to remove single-sample jitter
    win = max(1, int(round(0.0015 * sr)))
    kernel = np.ones(win, dtype=np.float32) / win
    env = np.convolve(seg, kernel, mode="same")
    local_peak = float(np.max(env))
    if local_peak <= 1e-8:
        return peak_time_sec * 1000.0

    threshold = 0.20 * local_peak
    above = np.flatnonzero(env >= threshold)
    if len(above) == 0:
        return peak_time_sec * 1000.0
    first_idx = start + int(above[0])
    return float(first_idx * 1000.0 / sr)


class LibrosaOnsetBackend:
    """High-resolution spectral flux onset detector using librosa (always available)."""

    name = "librosa"

    def is_available(self) -> bool:
        return True

    def detect_onsets_ms(self, audio: np.ndarray, sr: int) -> list[float]:
        import librosa

        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if len(wav) == 0:
            return []

        global_peak = float(np.max(np.abs(wav)))
        if global_peak <= 10 ** (-50.0 / 20.0):
            return []

        hop_length = max(64, int(round(sr * 0.005)))  # ~5 ms frame hop
        n_fft = 1024 if sr >= 32000 else 512

        onset_env = librosa.onset.onset_strength(
            y=wav,
            sr=sr,
            hop_length=hop_length,
            n_fft=n_fft,
            aggregate=np.median,
        )
        if len(onset_env) == 0 or float(np.max(onset_env)) <= 1e-8:
            return []

        norm_env = onset_env / (float(np.max(onset_env)) + 1e-12)
        wait_frames = max(1, int(round(0.060 * sr / hop_length)))  # min 60 ms spacing

        frames = librosa.onset.onset_detect(
            onset_envelope=norm_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            pre_max=3,
            post_max=3,
            pre_avg=5,
            post_avg=5,
            delta=0.18,
            wait=wait_frames,
            units="frames",
        )
        times_sec = librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)

        # Filter quiet noise floor peaks and refine leading edge to <5 ms accuracy
        min_amp = max(10 ** (-45.0 / 20.0), 0.05 * global_peak)
        refined: list[float] = []
        half_win = int(round(0.025 * sr))
        for t in times_sec:
            idx = int(round(float(t) * sr))
            lo = max(0, idx - half_win)
            hi = min(len(wav), idx + half_win)
            if hi <= lo:
                continue
            if float(np.max(np.abs(wav[lo:hi]))) < min_amp:
                continue
            ms = _refine_onset_start_ms(wav, sr, float(t))
            if not refined or (ms - refined[-1]) >= 40.0:
                refined.append(round(ms, 3))
        return refined


class MadmomOnsetBackend:
    """Optional RNN/peak-picking onset detector via madmom."""

    name = "madmom"

    def is_available(self) -> bool:
        try:
            import madmom  # noqa: F401
            from madmom.features.onsets import (  # noqa: F401
                OnsetPeakPickingProcessor,
                RNNOnsetProcessor,
            )

            return True
        except Exception:
            return False

    def detect_onsets_ms(self, audio: np.ndarray, sr: int) -> list[float]:
        import tempfile

        import soundfile as sf
        from madmom.features.onsets import OnsetPeakPickingProcessor, RNNOnsetProcessor

        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if len(wav) == 0 or float(np.max(np.abs(wav))) <= 10 ** (-50.0 / 20.0):
            return []

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, wav, sr, subtype="PCM_16")
            act = RNNOnsetProcessor()(tmp.name)
            proc = OnsetPeakPickingProcessor(threshold=0.35, combine=0.05, fps=100)
            onsets_sec = proc(act)

        return [
            round(float(t) * 1000.0, 3)
            for t in onsets_sec
            if math.isfinite(float(t))
        ]


def get_onset_backend(preferred: str = "auto") -> OnsetBackend:
    """Return requested onset detector ('auto', 'madmom', 'librosa')."""
    if preferred == "madmom":
        backend = MadmomOnsetBackend()
        if backend.is_available():
            return backend
        raise RuntimeError("madmom backend requested but madmom is not installed.")
    if preferred == "librosa":
        return LibrosaOnsetBackend()
    if preferred == "auto":
        madmom_backend = MadmomOnsetBackend()
        if madmom_backend.is_available():
            return madmom_backend
        return LibrosaOnsetBackend()
    raise ValueError(f"Unknown onset backend: {preferred!r}")
