"""Pydantic v2 schemas for AV-CodeBench GT manifests, L1/L2/L3 reports, and aggregation."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

TaskType = Literal["V2A", "A2V", "T2AV"]
TrackType = Literal["A", "B"]
StemName = Literal["vo", "sfx", "bgm"]
MetricStatus = Literal[
    "ok",
    "skipped_missing_backend",
    "skipped_not_applicable",
    "skipped_no_api_key",
    "error",
]


class MetricResult(BaseModel):
    """Standard wrapper for pluggable or optional evaluation metrics."""

    value: float | None = None
    backend: str = "builtin"
    status: MetricStatus = "ok"
    detail: str | None = None

    @field_validator("value")
    @classmethod
    def _reject_non_finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError(f"Metric value must be finite, got {v!r}")
        return v


# ---------------------------------------------------------------------------
# Ground-Truth Event Manifest & Rubric Schemas
# ---------------------------------------------------------------------------


class VisualEvent(BaseModel):
    """Single millisecond-accurate visual event emitted by dual-emission generators."""

    event_id: str
    timestamp_ms: float = Field(..., ge=0.0)
    type: str
    description: str
    tolerance_ms: float = Field(default=50.0, gt=0.0)


class NarrationSegment(BaseModel):
    """Expected narration segment with optional visual anchor and reference script."""

    seg_id: str
    start_ms: float = Field(..., ge=0.0)
    end_ms: float = Field(..., ge=0.0)
    required_keywords: list[str] = Field(default_factory=list)
    visual_anchor_ms: float | None = Field(default=None, ge=0.0)
    reference_text: str | None = None

    @field_validator("end_ms")
    @classmethod
    def _end_after_start(cls, v: float, info) -> float:
        start = info.data.get("start_ms")
        if start is not None and v < start:
            raise ValueError(f"end_ms ({v}) must be >= start_ms ({start})")
        return v


class GTEventManifest(BaseModel):
    """Hidden ground-truth manifest stored in tasks/<task_id>/tests/gt_events.json."""

    task_id: str
    task_type: TaskType
    track: TrackType = "A"
    duration_sec: float = Field(..., gt=0.0)
    required_stems: list[StemName] = Field(default_factory=lambda: ["vo", "sfx", "bgm"])
    target_lufs: float = -14.0
    lufs_tolerance: float = Field(default=2.0, gt=0.0)
    visual_events: list[VisualEvent] = Field(default_factory=list)
    narration_segments: list[NarrationSegment] = Field(default_factory=list)
    audio_beats_ms: list[float] = Field(default_factory=list)
    task_description: str | None = None
    sfx_description: str | None = None
    bgm_description: str | None = None


class RubricItem(BaseModel):
    """Single binary rubric item evaluated by the L3 multi-panel judge."""

    id: str
    dimension: str
    criterion: str
    weight: float = Field(default=1.0, gt=0.0)


class RubricSpec(BaseModel):
    """Task-level binary rubric loaded from tasks/<task_id>/tests/rubric.yaml."""

    task_id: str
    items: list[RubricItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# L1 Report: Delivery Compliance, Broadcast Loudness & Anti-Cheat Gate
# ---------------------------------------------------------------------------


class StemCheckResult(BaseModel):
    """Per-stem validation measurements."""

    stem: StemName
    exists: bool = False
    required: bool = True
    duration_sec: float | None = None
    duration_diff_ms: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    peak_dbfs: float | None = None
    non_silent_passed: bool = False
    duration_passed: bool = False


class L1Report(BaseModel):
    """L1 deterministic engineering compliance & stem reconstruction gate."""

    l1_passed: bool = False
    failure_reasons: list[str] = Field(default_factory=list)

    # Stream & visual integrity
    final_mp4_exists: bool = False
    has_video_stream: bool = False
    has_audio_stream: bool = False
    video_duration_sec: float | None = None
    audio_duration_sec: float | None = None
    av_duration_diff_ms: float | None = None
    av_duration_passed: bool = False
    video_width: int | None = None
    video_height: int | None = None
    video_fps: float | None = None
    black_frame_ratio: float | None = None
    frozen_frame_ratio: float | None = None
    visual_integrity_passed: bool = False
    source_dir_exists: bool = False

    # Stems compliance
    stems: dict[str, StemCheckResult] = Field(default_factory=dict)
    stems_passed: bool = False

    # Broadcast loudness & anti-clipping
    integrated_lufs: float | None = None
    target_lufs: float = -14.0
    lufs_tolerance: float = 2.0
    lufs_passed: bool = False
    true_peak_dbtp: float | None = None
    clipping_sample_ratio: float | None = None
    true_peak_passed: bool = False
    clipping_passed: bool = False

    # Anti-cheat stem reconstruction consistency (with AAC priming compensation)
    recon_lag_ms: float | None = None
    r_env: float | None = None
    recon_consistency_passed: bool = False


# ---------------------------------------------------------------------------
# L2 Report: Stem-Level Signal Sync, Mixing & Pluggable Quality Metrics
# ---------------------------------------------------------------------------


class EventMatchDetail(BaseModel):
    """Bipartite match detail between a ground-truth event and detected signal peak."""

    event_id: str
    gt_ms: float
    pred_ms: float | None = None
    abs_error_ms: float | None = None
    matched_50ms: bool = False
    matched_100ms: bool = False


class L2Report(BaseModel):
    """L2 deterministic stem-level sync, ducking, intelligibility, and audio quality report."""

    # SFX onset sync (computed strictly on lossless sfx.wav)
    sfx_onset_backend: str = "librosa"
    sfx_detected_onsets_ms: list[float] = Field(default_factory=list)
    sfx_onset_mae_ms: float | None = None
    f1_50ms: float | None = None
    f1_100ms: float | None = None
    sfx_precision_50ms: float | None = None
    sfx_recall_50ms: float | None = None
    sfx_matches: list[EventMatchDetail] = Field(default_factory=list)

    # VO word alignment & Masked WER
    vo_aligner_backend: str = "none"
    vo_aligner_status: MetricStatus = "skipped_missing_backend"
    vo_keyword_mae_ms: float | None = None
    vo_clean_transcript: str | None = None
    vo_mixed_transcript: str | None = None
    asr_backend: str = "faster-whisper"
    asr_status: MetricStatus = "ok"
    clean_wer: float | None = None
    masked_wer: float | None = None
    wer_degradation: float | None = None

    # BGM Ducking quantification (computed on vo.wav VAD mask + bgm.wav)
    ducking_db: float | None = None
    bgm_vo_rms_dbfs: float | None = None
    bgm_non_vo_rms_dbfs: float | None = None
    ducking_pumping_var_db2: float | None = None
    ducking_in_target_range: bool | None = None

    # A2V music beat-visual alignment
    visual_event_times_ms: list[float] = Field(default_factory=list)
    bas_score: float | None = None
    beat_visual_f1_50ms: float | None = None
    beat_visual_mae_ms: float | None = None

    # Pluggable audio quality & semantic similarity backends
    nisqa_mos: MetricResult = Field(
        default_factory=lambda: MetricResult(
            backend="nisqa", status="skipped_missing_backend"
        )
    )
    audiobox_pq: MetricResult = Field(
        default_factory=lambda: MetricResult(
            backend="audiobox_aesthetics", status="skipped_missing_backend"
        )
    )
    audiobox_pc: MetricResult = Field(
        default_factory=lambda: MetricResult(
            backend="audiobox_aesthetics", status="skipped_missing_backend"
        )
    )
    audiobox_ce: MetricResult = Field(
        default_factory=lambda: MetricResult(
            backend="audiobox_aesthetics", status="skipped_missing_backend"
        )
    )
    audiobox_cu: MetricResult = Field(
        default_factory=lambda: MetricResult(
            backend="audiobox_aesthetics", status="skipped_missing_backend"
        )
    )
    clap_sfx_sim: MetricResult = Field(
        default_factory=lambda: MetricResult(
            backend="clap", status="skipped_missing_backend"
        )
    )
    clap_bgm_sim: MetricResult = Field(
        default_factory=lambda: MetricResult(
            backend="clap", status="skipped_missing_backend"
        )
    )

    l2_composite_score: float | None = None


# ---------------------------------------------------------------------------
# L3 Report: Heterogeneous Multi-Panel Omni-LLM Judge
# ---------------------------------------------------------------------------


class RubricItemVote(BaseModel):
    """Single judge's binary Pass/Fail vote on a rubric item."""

    item_id: str
    passed: bool
    reason: str = ""


class PanelJudgeResult(BaseModel):
    """Output from one heterogeneous judge model in the L3 panel."""

    model_name: str
    status: MetricStatus = "ok"
    votes: list[RubricItemVote] = Field(default_factory=list)
    overall_comment: str = ""
    error: str | None = None


class PairwiseComparisonResult(BaseModel):
    """Position-debiased pairwise comparison (mandatory AB & BA swap)."""

    model_name: str
    ab_winner: Literal["A", "B", "TIE"]
    ba_winner_mapped: Literal["A", "B", "TIE"]
    final_winner: Literal["A", "B", "TIE"]
    order_consistent: bool
    ab_reason: str = ""
    ba_reason: str = ""


class L3Report(BaseModel):
    """L3 decoupled heterogeneous multi-panel judge summary."""

    status: MetricStatus = "skipped_no_api_key"
    panel_models: list[str] = Field(default_factory=list)
    judge_results: list[PanelJudgeResult] = Field(default_factory=list)
    rubric_majority_pass: dict[str, bool] = Field(default_factory=dict)
    rubric_pass_rate: float | None = None
    panel_agreement: float | None = None
    blind_vo_transcript_used: str | None = None


# ---------------------------------------------------------------------------
# Combined Evaluation Report & Harbor Reward Bridge
# ---------------------------------------------------------------------------


class EvaluationReport(BaseModel):
    """Complete decoupled L1 + L2 + L3 evaluation artifact."""

    task_id: str
    task_type: TaskType
    track: TrackType
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    l1: L1Report
    l2: L2Report | None = None
    l3: L3Report | None = None

    def to_harbor_rewards(self) -> dict[str, float | int]:
        """Flatten numeric finite metrics for Harbor's /logs/verifier/reward.json."""
        rewards: dict[str, float | int] = {
            "l1_passed": 1 if self.l1.l1_passed else 0,
            "reward": 0.0,
        }
        if self.l1.r_env is not None and math.isfinite(self.l1.r_env):
            rewards["r_env"] = round(self.l1.r_env, 4)
        if self.l1.recon_lag_ms is not None and math.isfinite(self.l1.recon_lag_ms):
            rewards["recon_lag_ms"] = round(self.l1.recon_lag_ms, 3)
        if self.l1.integrated_lufs is not None and math.isfinite(self.l1.integrated_lufs):
            rewards["integrated_lufs"] = round(self.l1.integrated_lufs, 3)
        if self.l1.true_peak_dbtp is not None and math.isfinite(self.l1.true_peak_dbtp):
            rewards["true_peak_dbtp"] = round(self.l1.true_peak_dbtp, 3)

        if self.l2 is not None:
            for name, val in [
                ("sfx_onset_mae_ms", self.l2.sfx_onset_mae_ms),
                ("f1_50ms", self.l2.f1_50ms),
                ("f1_100ms", self.l2.f1_100ms),
                ("vo_keyword_mae_ms", self.l2.vo_keyword_mae_ms),
                ("clean_wer", self.l2.clean_wer),
                ("masked_wer", self.l2.masked_wer),
                ("wer_degradation", self.l2.wer_degradation),
                ("ducking_db", self.l2.ducking_db),
                ("bas_score", self.l2.bas_score),
                ("beat_visual_f1_50ms", self.l2.beat_visual_f1_50ms),
                ("l2_composite_score", self.l2.l2_composite_score),
            ]:
                if val is not None and math.isfinite(val):
                    rewards[name] = round(val, 4)

        if self.l3 is not None and self.l3.rubric_pass_rate is not None:
            if math.isfinite(self.l3.rubric_pass_rate):
                rewards["l3_rubric_pass_rate"] = round(self.l3.rubric_pass_rate, 4)

        # Primary scalar reward: gated by L1 compliance; combines L2 composite when available.
        if self.l1.l1_passed:
            if self.l2 is not None and self.l2.l2_composite_score is not None:
                rewards["reward"] = round(
                    max(0.0, min(1.0, self.l2.l2_composite_score)), 4
                )
            else:
                rewards["reward"] = 1.0
        else:
            rewards["reward"] = 0.0

        return rewards


# ---------------------------------------------------------------------------
# Aggregation & Reliability Card Schemas
# ---------------------------------------------------------------------------


class ConfidenceInterval(BaseModel):
    """Bootstrap 95% confidence interval for a benchmark metric."""

    mean: float
    ci_low: float
    ci_high: float
    n: int


class ReliabilityCard(BaseModel):
    """Multi-axis Reliability Card inspired by arXiv:2608.25157."""

    total_trials: int
    l1_pass_rate: ConfidenceInterval | None = None
    sfx_f1_50ms: ConfidenceInterval | None = None
    sfx_onset_mae_ms: ConfidenceInterval | None = None
    ducking_db: ConfidenceInterval | None = None
    wer_degradation: ConfidenceInterval | None = None
    bas_score: ConfidenceInterval | None = None
    l3_rubric_pass_rate: ConfidenceInterval | None = None
    backend_coverage: dict[str, dict[str, int]] = Field(default_factory=dict)
    failure_reason_counts: dict[str, int] = Field(default_factory=dict)


class ModelHarnessSummary(BaseModel):
    """Single row of the Model x Harness leaderboard."""

    agent_name: str
    model_name: str
    n_trials: int
    l1_pass_rate: float
    mean_reward: float
    mean_r_env: float | None = None
    mean_sfx_onset_mae_ms: float | None = None
    mean_f1_50ms: float | None = None
    mean_ducking_db: float | None = None
    mean_wer_degradation: float | None = None
    mean_bas_score: float | None = None
    mean_l3_pass_rate: float | None = None
    blind_coding_rate: float | None = None
    by_task_type: dict[str, dict[str, float | int | None]] = Field(default_factory=dict)


class BenchmarkSummary(BaseModel):
    """Top-level aggregated benchmark output."""

    job_dir: str
    generated_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    leaderboard: list[ModelHarnessSummary] = Field(default_factory=list)
    reliability_card: ReliabilityCard
