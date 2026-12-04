"""Pluggable L2 signal, alignment, speech quality, and audio semantic backends."""

from __future__ import annotations

from evaluators.backends.aligner import (
    FORBIDDEN_ALIGNERS,
    AlignerBackend,
    WordTimestamp,
    get_aligner_backend,
)
from evaluators.backends.asr import (
    ASRBackend,
    FasterWhisperASRBackend,
    compute_wer,
    get_asr_backend,
)
from evaluators.backends.audio_semantics import (
    AestheticsBackend,
    AudioboxAestheticsBackend,
    CLAPBackend,
    SemanticSimBackend,
    get_aesthetics_backend,
    get_semantic_sim_backend,
)
from evaluators.backends.onset import (
    LibrosaOnsetBackend,
    MadmomOnsetBackend,
    OnsetBackend,
    get_onset_backend,
)
from evaluators.backends.speech_quality import (
    NISQABackend,
    SpeechQualityBackend,
    get_speech_quality_backend,
)

__all__ = [
    "FORBIDDEN_ALIGNERS",
    "ASRBackend",
    "AestheticsBackend",
    "AlignerBackend",
    "AudioboxAestheticsBackend",
    "CLAPBackend",
    "FasterWhisperASRBackend",
    "LibrosaOnsetBackend",
    "MadmomOnsetBackend",
    "NISQABackend",
    "OnsetBackend",
    "SemanticSimBackend",
    "SpeechQualityBackend",
    "WordTimestamp",
    "compute_wer",
    "get_aesthetics_backend",
    "get_aligner_backend",
    "get_asr_backend",
    "get_onset_backend",
    "get_semantic_sim_backend",
    "get_speech_quality_backend",
]
