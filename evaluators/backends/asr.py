"""Local offline ASR backend (faster-whisper) for Masked WER & blind VO transcription."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Protocol

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
SPACE_RE = re.compile(r"\s+")


def normalize_transcript(text: str) -> str:
    """Normalize ASR transcript for deterministic WER comparison."""
    cleaned = PUNCT_RE.sub(" ", text.lower())
    cleaned = SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute normalized Word Error Rate via jiwer."""
    import jiwer

    ref = normalize_transcript(reference)
    hyp = normalize_transcript(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    if not hyp:
        return 1.0
    return float(jiwer.wer(ref, hyp))


class ASRBackend(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def transcribe(
        self, audio_path: Path, language: str | None = None
    ) -> tuple[str, list[dict[str, Any]]]: ...


def _resolve_whisper_model_source(model_size: str = "base.en") -> tuple[str, bool]:
    """Return (model_path_or_size, local_files_only)."""
    env_dir = os.environ.get("FASTER_WHISPER_MODEL_DIR")
    if env_dir and Path(env_dir).exists():
        return env_dir, True

    candidates = [
        ROOT_DIR / "cache" / "models" / "faster-whisper" / model_size,
        Path("/opt/models/faster-whisper") / model_size,
        Path("/opt/models/faster-whisper/base.en"),
    ]
    for cand in candidates:
        if cand.exists() and any(cand.iterdir()):
            return str(cand), True

    return model_size, False


class FasterWhisperASRBackend:
    """Offline faster-whisper backend with singleton model caching."""

    name = "faster-whisper"
    _model_cache: dict[tuple[str, str], Any] = {}

    def __init__(self, model_size: str = "base.en", device: str = "auto") -> None:
        self.model_size = model_size
        self.device = device

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except Exception:
            return False

    def _get_model(self) -> Any:
        from faster_whisper import WhisperModel

        source, local_only = _resolve_whisper_model_source(self.model_size)
        cache_key = (source, self.device)
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        # Prefer CPU int8 in small-clip evaluation for deterministic behavior and zero VRAM contention;
        # use CUDA if explicitly requested.
        if self.device.startswith("cuda"):
            try:
                model = WhisperModel(
                    source,
                    device="cuda",
                    compute_type="float16",
                    local_files_only=local_only,
                )
                self._model_cache[cache_key] = model
                return model
            except Exception:
                pass

        model = WhisperModel(
            source,
            device="cpu",
            compute_type="int8",
            local_files_only=local_only,
        )
        self._model_cache[cache_key] = model
        return model

    def transcribe(
        self, audio_path: Path, language: str | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        import math

        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        wav, sr = sf.read(str(audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if int(sr) != 16000:
            g = math.gcd(int(sr), 16000)
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)

        model = self._get_model()
        segments, _info = model.transcribe(
            wav,
            language=language,
            beam_size=3,
            vad_filter=False,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        texts: list[str] = []
        words: list[dict[str, Any]] = []
        for seg in segments:
            if seg.text:
                texts.append(seg.text.strip())
            if seg.words:
                for w in seg.words:
                    words.append(
                        {
                            "word": (w.word or "").strip(),
                            "start_ms": round(float(w.start) * 1000.0, 2),
                            "end_ms": round(float(w.end) * 1000.0, 2),
                            "prob": round(float(getattr(w, "probability", 1.0)), 4),
                        }
                    )
        return " ".join(texts).strip(), words


def get_asr_backend(model_size: str = "base.en", device: str = "auto") -> ASRBackend:
    return FasterWhisperASRBackend(model_size=model_size, device=device)
