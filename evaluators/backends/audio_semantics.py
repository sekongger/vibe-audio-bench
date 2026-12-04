"""Pluggable audio aesthetics (Meta Audiobox-Aesthetics) and text-audio CLAP backends."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from evaluators.schemas import MetricResult


class AestheticsBackend(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def score(self, audio_path: Path) -> dict[str, MetricResult]: ...


class SemanticSimBackend(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def similarity(self, audio_path: Path, text: str) -> MetricResult: ...


class AudioboxAestheticsBackend:
    """Pluggable Meta Audiobox-Aesthetics (PQ / PC / CE / CU) evaluator."""

    name = "audiobox_aesthetics"

    def is_available(self) -> bool:
        try:
            import audiobox_aesthetics  # noqa: F401

            return True
        except Exception:
            return False

    def score(self, audio_path: Path) -> dict[str, MetricResult]:
        if not self.is_available():
            skipped = lambda: MetricResult(  # noqa: E731
                value=None,
                backend=self.name,
                status="skipped_missing_backend",
                detail="Install audiobox-aesthetics to enable PQ/PC/CE/CU metrics.",
            )
            return {
                "pq": skipped(),
                "pc": skipped(),
                "ce": skipped(),
                "cu": skipped(),
            }
        try:
            from audiobox_aesthetics.infer import initialize_predictor

            predictor = initialize_predictor()
            preds = predictor.forward([{"path": str(audio_path)}])[0]
            return {
                "pq": MetricResult(value=round(float(preds["PQ"]), 4), backend=self.name, status="ok"),
                "pc": MetricResult(value=round(float(preds["PC"]), 4), backend=self.name, status="ok"),
                "ce": MetricResult(value=round(float(preds["CE"]), 4), backend=self.name, status="ok"),
                "cu": MetricResult(value=round(float(preds["CU"]), 4), backend=self.name, status="ok"),
            }
        except Exception as exc:
            msg = str(exc)
            return {
                k: MetricResult(value=None, backend=self.name, status="error", detail=msg)
                for k in ("pq", "pc", "ce", "cu")
            }


class CLAPBackend:
    """Pluggable LAION-CLAP cosine similarity backend for SFX/BGM text alignment."""

    name = "clap"

    def __init__(self, checkpoint_path: str | None = None) -> None:
        self.checkpoint_path = checkpoint_path or os.environ.get("CLAP_MODEL_PATH")

    def is_available(self) -> bool:
        try:
            import laion_clap  # noqa: F401
        except Exception:
            return False
        return bool(self.checkpoint_path and Path(self.checkpoint_path).exists())

    def similarity(self, audio_path: Path, text: str) -> MetricResult:
        if not text.strip():
            return MetricResult(
                value=None,
                backend=self.name,
                status="skipped_not_applicable",
                detail="No target text description provided.",
            )
        if not self.is_available():
            return MetricResult(
                value=None,
                backend=self.name,
                status="skipped_missing_backend",
                detail="Install laion-clap and set CLAP_MODEL_PATH to enable CLAP similarity.",
            )
        try:
            import laion_clap
            import numpy as np

            model = laion_clap.CLAP_Module(enable_fusion=False)
            model.load_ckpt(self.checkpoint_path)
            a_emb = model.get_audio_embedding_from_filelist([str(audio_path)], use_tensor=False)[0]
            t_emb = model.get_text_embedding([text], use_tensor=False)[0]
            denom = float(np.linalg.norm(a_emb) * np.linalg.norm(t_emb)) + 1e-12
            cos = float(np.dot(a_emb, t_emb) / denom)
            return MetricResult(value=round(cos, 4), backend=self.name, status="ok")
        except Exception as exc:
            return MetricResult(value=None, backend=self.name, status="error", detail=str(exc))


def get_aesthetics_backend() -> AestheticsBackend:
    return AudioboxAestheticsBackend()


def get_semantic_sim_backend() -> SemanticSimBackend:
    return CLAPBackend()
