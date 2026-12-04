"""Pluggable speech naturalness (NISQA MOS) backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from evaluators.schemas import MetricResult


class SpeechQualityBackend(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def score_mos(self, vo_wav_path: Path) -> MetricResult: ...


class NISQABackend:
    """Pluggable NISQA MOS (1-5) evaluator for clean vo.wav."""

    name = "nisqa"

    def __init__(self, weights_path: str | None = None) -> None:
        self.weights_path = weights_path or os.environ.get("NISQA_MODEL_PATH")

    def is_available(self) -> bool:
        try:
            import nisqa  # noqa: F401
        except Exception:
            return False
        return bool(self.weights_path and Path(self.weights_path).exists())

    def score_mos(self, vo_wav_path: Path) -> MetricResult:
        if not self.is_available():
            return MetricResult(
                value=None,
                backend=self.name,
                status="skipped_missing_backend",
                detail="Install nisqa and set NISQA_MODEL_PATH to enable MOS scoring.",
            )
        try:
            from nisqa.NISQA_model import nisqaModel

            args = {
                "mode": "predict_file",
                "pretrained_model": self.weights_path,
                "deg": str(vo_wav_path),
                "output_dir": None,
                "num_workers": 0,
                "bs": 1,
                "ms_channel": None,
            }
            model = nisqaModel(args)
            df = model.predict()
            mos = float(df["mos_pred"].iloc[0])
            return MetricResult(value=round(mos, 4), backend=self.name, status="ok")
        except Exception as exc:
            return MetricResult(
                value=None,
                backend=self.name,
                status="error",
                detail=str(exc),
            )


def get_speech_quality_backend() -> SpeechQualityBackend:
    return NISQABackend()
