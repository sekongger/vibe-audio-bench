"""Pluggable word-level forced alignment backends (MFA / Whisper-Scicom / Qwen3-ForcedAligner).

Strictly forbids stable-ts and default-parameter ctc-forced-aligner per DESIGN.md §5.2.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

FORBIDDEN_ALIGNERS = frozenset(
    {
        "stable-ts",
        "stable_ts",
        "ctc-forced-aligner",
        "ctc_forced_aligner",
    }
)


@dataclass(frozen=True)
class WordTimestamp:
    """Single aligned word boundary in milliseconds."""

    word: str
    start_ms: float
    end_ms: float


class AlignerBackend(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def align_words(
        self, audio_path: Path, transcript: str, language: str = "en"
    ) -> list[WordTimestamp]: ...


class MFAAlignerBackend:
    """Montreal Forced Aligner (MFA) CLI plugin."""

    name = "mfa"

    def __init__(
        self,
        dictionary: str | None = None,
        acoustic_model: str | None = None,
    ) -> None:
        self.dictionary = dictionary or os.environ.get("MFA_DICTIONARY", "english_us_arpa")
        self.acoustic_model = acoustic_model or os.environ.get(
            "MFA_ACOUSTIC_MODEL", "english_us_arpa"
        )

    def is_available(self) -> bool:
        if shutil.which("mfa") is None:
            return False
        mfa_root = Path(os.environ.get("MFA_ROOT_DIR", Path.home() / "Documents" / "MFA"))
        acoustic_dir = mfa_root / "pretrained_models" / "acoustic"
        return acoustic_dir.exists() and any(acoustic_dir.glob(f"{self.acoustic_model}*"))

    def align_words(
        self, audio_path: Path, transcript: str, language: str = "en"
    ) -> list[WordTimestamp]:
        with tempfile.TemporaryDirectory(prefix="mfa_align_") as tmp:
            tmp_path = Path(tmp)
            corpus = tmp_path / "corpus"
            out = tmp_path / "out"
            corpus.mkdir()
            out.mkdir()
            shutil.copy2(audio_path, corpus / "utt.wav")
            (corpus / "utt.lab").write_text(transcript, encoding="utf-8")

            cmd = [
                "mfa",
                "align",
                "--clean",
                "--single_speaker",
                str(corpus),
                self.dictionary,
                self.acoustic_model,
                str(out),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            tg_path = out / "utt.TextGrid"
            if not tg_path.exists():
                return []
            return _parse_textgrid_words(tg_path)


def _parse_textgrid_words(path: Path) -> list[WordTimestamp]:
    """Minimal dependency-free Praat TextGrid word-tier parser."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    words: list[WordTimestamp] = []
    in_words_tier = False
    xmin: float | None = None
    xmax: float | None = None
    for raw in lines:
        line = raw.strip()
        if 'name = "words"' in line:
            in_words_tier = True
            continue
        if in_words_tier and line.startswith("item ["):
            break
        if not in_words_tier:
            continue
        if line.startswith("xmin ="):
            xmin = float(line.split("=", 1)[1].strip())
        elif line.startswith("xmax ="):
            xmax = float(line.split("=", 1)[1].strip())
        elif line.startswith("text ="):
            token = line.split("=", 1)[1].strip().strip('"').strip()
            if token and xmin is not None and xmax is not None:
                words.append(
                    WordTimestamp(
                        word=token.lower(),
                        start_ms=round(xmin * 1000.0, 2),
                        end_ms=round(xmax * 1000.0, 2),
                    )
                )
            xmin = xmax = None
    return words


class WhisperScicomAlignerBackend:
    """Whisper-Scicom forced aligner plugin (16 ms MAE, 87 languages)."""

    name = "whisper_scicom"

    def is_available(self) -> bool:
        try:
            import whisper_scicom  # noqa: F401

            return True
        except Exception:
            return False

    def align_words(
        self, audio_path: Path, transcript: str, language: str = "en"
    ) -> list[WordTimestamp]:
        import whisper_scicom

        result = whisper_scicom.align(str(audio_path), transcript, language=language)
        return [
            WordTimestamp(
                word=str(w["word"]).strip().lower(),
                start_ms=round(float(w["start"]) * 1000.0, 2),
                end_ms=round(float(w["end"]) * 1000.0, 2),
            )
            for w in result
            if w.get("word")
        ]


class NullAlignerBackend:
    """Explicit placeholder when no approved forced aligner weights are installed."""

    name = "none"

    def is_available(self) -> bool:
        return False

    def align_words(
        self, audio_path: Path, transcript: str, language: str = "en"
    ) -> list[WordTimestamp]:
        raise RuntimeError(
            "No approved word-level forced aligner (MFA / Whisper-Scicom) is installed."
        )


def get_aligner_backend(preferred: str = "auto") -> AlignerBackend:
    """Resolve an approved forced aligner backend; reject forbidden aligners."""
    key = preferred.strip().lower()
    if key in FORBIDDEN_ALIGNERS:
        raise ValueError(
            f"Aligner '{preferred}' is explicitly forbidden by AV-CodeBench specification "
            "(excessive boundary error / fabricated pauses). Use 'mfa' or 'whisper_scicom'."
        )
    if key == "mfa":
        return MFAAlignerBackend()
    if key == "whisper_scicom":
        return WhisperScicomAlignerBackend()
    if key == "auto":
        for cand in (WhisperScicomAlignerBackend(), MFAAlignerBackend()):
            if cand.is_available():
                return cand
        return NullAlignerBackend()
    raise ValueError(f"Unknown aligner backend: {preferred!r}")
