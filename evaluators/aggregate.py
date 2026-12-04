"""Aggregate Harbor trial results into Model x Harness leaderboards and Reliability Cards."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from evaluators.schemas import (
    BenchmarkSummary,
    ConfidenceInterval,
    EvaluationReport,
    ModelHarnessSummary,
    ReliabilityCard,
)

ANALYSIS_TOOL_RE = re.compile(
    r"\b(librosa|madmom|cv2|scenedetect|ffprobe|soundfile|pyloudnorm|tts_cli)\b",
    flags=re.IGNORECASE,
)


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return ConfidenceInterval(
            mean=round(mean_val, 4),
            ci_low=round(mean_val, 4),
            ci_high=round(mean_val, 4),
            n=1,
        )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return ConfidenceInterval(
        mean=round(mean_val, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        n=len(clean),
    )


def _mean_or_none(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(float(np.mean(clean)), 4) if clean else None


def _detect_blind_coding(trial_dir: Path) -> bool | None:
    """Inspect Harbor ATIF trajectory if present; True if agent ran no signal/CV analysis tools."""
    traj_path = trial_dir / "agent" / "trajectory.json"
    if not traj_path.is_file():
        return None
    try:
        text = traj_path.read_text(encoding="utf-8", errors="ignore")
        return ANALYSIS_TOOL_RE.search(text) is None
    except Exception:
        return None


def _load_trial_record(trial_dir: Path) -> dict[str, Any] | None:
    report_path = trial_dir / "verifier" / "report.json"
    harbor_result_path = trial_dir / "result.json"
    if not report_path.is_file() and not harbor_result_path.is_file():
        return None

    agent_name = "unknown"
    model_name = "none"
    task_name = trial_dir.name
    reward = 0.0

    if harbor_result_path.is_file():
        try:
            hdata = json.loads(harbor_result_path.read_text(encoding="utf-8"))
            task_name = str(hdata.get("task_name") or task_name)
            ainfo = hdata.get("agent_info") or {}
            agent_name = str(ainfo.get("name") or agent_name)
            minfo = ainfo.get("model_info") or {}
            if isinstance(minfo, dict) and minfo.get("name"):
                provider = minfo.get("provider")
                model_name = f"{provider}/{minfo['name']}" if provider else str(minfo["name"])
            else:
                cfg_agent = (hdata.get("config") or {}).get("agent") or {}
                if cfg_agent.get("model_name"):
                    model_name = str(cfg_agent["model_name"])
            vres = hdata.get("verifier_result") or {}
            rewards = vres.get("rewards") or {}
            if isinstance(rewards, dict) and "reward" in rewards:
                reward = float(rewards["reward"])
        except Exception:
            pass

    report: EvaluationReport | None = None
    if report_path.is_file():
        try:
            report = EvaluationReport.model_validate_json(report_path.read_text(encoding="utf-8"))
            rewards = report.to_harbor_rewards()
            reward = float(rewards.get("reward", reward))
        except Exception:
            report = None

    return {
        "trial_dir": str(trial_dir),
        "task_name": task_name,
        "agent_name": agent_name,
        "model_name": model_name,
        "reward": reward,
        "report": report,
        "blind_coding": _detect_blind_coding(trial_dir),
    }


def discover_trial_dirs(job_dir: Path) -> list[Path]:
    """Find Harbor trial subdirectories containing verifier/report.json or result.json."""
    job_dir = Path(job_dir)
    if (job_dir / "verifier" / "report.json").is_file() or (job_dir / "result.json").is_file():
        # Single trial directory passed directly
        if not any(
            (child / "verifier" / "report.json").is_file()
            for child in job_dir.iterdir()
            if child.is_dir()
        ):
            return [job_dir]

    trials: list[Path] = []
    for child in sorted(job_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "verifier" / "report.json").is_file() or (child / "result.json").is_file():
            trials.append(child)
    return trials


def aggregate_job(job_dir: Path) -> BenchmarkSummary:
    """Aggregate all trials inside a Harbor job directory into BenchmarkSummary."""
    job_dir = Path(job_dir).resolve()
    trial_dirs = discover_trial_dirs(job_dir)
    records = [rec for td in trial_dirs if (rec := _load_trial_record(td)) is not None]

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(rec["agent_name"], rec["model_name"])].append(rec)

    leaderboard: list[ModelHarnessSummary] = []
    for (agent_name, model_name), group in sorted(grouped.items()):
        l1_flags = [
            1.0 if (r["report"] is not None and r["report"].l1.l1_passed) else 0.0 for r in group
        ]
        rewards = [float(r["reward"]) for r in group]
        r_envs = [r["report"].l1.r_env for r in group if r["report"] is not None]
        sfx_maes = [
            r["report"].l2.sfx_onset_mae_ms
            for r in group
            if r["report"] is not None and r["report"].l2 is not None
        ]
        f1_50s = [
            r["report"].l2.f1_50ms
            for r in group
            if r["report"] is not None and r["report"].l2 is not None
        ]
        ducks = [
            r["report"].l2.ducking_db
            for r in group
            if r["report"] is not None and r["report"].l2 is not None
        ]
        wer_degs = [
            r["report"].l2.wer_degradation
            for r in group
            if r["report"] is not None and r["report"].l2 is not None
        ]
        bass = [
            r["report"].l2.bas_score
            for r in group
            if r["report"] is not None and r["report"].l2 is not None
        ]
        l3_rates = [
            r["report"].l3.rubric_pass_rate
            for r in group
            if r["report"] is not None and r["report"].l3 is not None
        ]
        blind_vals = [1.0 if r["blind_coding"] else 0.0 for r in group if r["blind_coding"] is not None]

        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in group:
            tt = r["report"].task_type if r["report"] is not None else "UNKNOWN"
            by_type[tt].append(r)

        by_type_summary: dict[str, dict[str, float | int | None]] = {}
        for tt, sub in sorted(by_type.items()):
            sub_l1 = [1.0 if (x["report"] and x["report"].l1.l1_passed) else 0.0 for x in sub]
            by_type_summary[tt] = {
                "n": len(sub),
                "l1_pass_rate": round(float(np.mean(sub_l1)), 4),
                "mean_reward": round(float(np.mean([x["reward"] for x in sub])), 4),
                "mean_f1_50ms": _mean_or_none(
                    [x["report"].l2.f1_50ms for x in sub if x["report"] and x["report"].l2]
                ),
                "mean_bas_score": _mean_or_none(
                    [x["report"].l2.bas_score for x in sub if x["report"] and x["report"].l2]
                ),
            }

        leaderboard.append(
            ModelHarnessSummary(
                agent_name=agent_name,
                model_name=model_name,
                n_trials=len(group),
                l1_pass_rate=round(float(np.mean(l1_flags)), 4) if l1_flags else 0.0,
                mean_reward=round(float(np.mean(rewards)), 4) if rewards else 0.0,
                mean_r_env=_mean_or_none(r_envs),
                mean_sfx_onset_mae_ms=_mean_or_none(sfx_maes),
                mean_f1_50ms=_mean_or_none(f1_50s),
                mean_ducking_db=_mean_or_none(ducks),
                mean_wer_degradation=_mean_or_none(wer_degs),
                mean_bas_score=_mean_or_none(bass),
                mean_l3_pass_rate=_mean_or_none(l3_rates),
                blind_coding_rate=_mean_or_none(blind_vals),
                by_task_type=by_type_summary,
            )
        )

    leaderboard.sort(key=lambda row: (-row.mean_reward, -row.l1_pass_rate))

    # Build Multi-Axis Reliability Card across all trials
    all_reports = [r["report"] for r in records if r["report"] is not None]
    fail_counts: Counter[str] = Counter()
    backend_cov: dict[str, Counter[str]] = defaultdict(Counter)

    for rep in all_reports:
        for reason in rep.l1.failure_reasons:
            fail_counts[reason.split("(", 1)[0]] += 1
        if rep.l2 is not None:
            backend_cov["sfx_onset"][rep.l2.sfx_onset_backend] += 1
            backend_cov["asr"][f"{rep.l2.asr_backend}:{rep.l2.asr_status}"] += 1
            backend_cov["vo_aligner"][f"{rep.l2.vo_aligner_backend}:{rep.l2.vo_aligner_status}"] += 1
            backend_cov["nisqa"][rep.l2.nisqa_mos.status] += 1
            backend_cov["audiobox"][rep.l2.audiobox_pq.status] += 1
            backend_cov["clap_sfx"][rep.l2.clap_sfx_sim.status] += 1
        if rep.l3 is not None:
            backend_cov["l3_panel"][rep.l3.status] += 1

    card = ReliabilityCard(
        total_trials=len(records),
        l1_pass_rate=bootstrap_ci([1.0 if rep.l1.l1_passed else 0.0 for rep in all_reports]),
        sfx_f1_50ms=bootstrap_ci(
            [rep.l2.f1_50ms for rep in all_reports if rep.l2 and rep.l2.f1_50ms is not None]
        ),
        sfx_onset_mae_ms=bootstrap_ci(
            [
                rep.l2.sfx_onset_mae_ms
                for rep in all_reports
                if rep.l2 and rep.l2.sfx_onset_mae_ms is not None
            ]
        ),
        ducking_db=bootstrap_ci(
            [rep.l2.ducking_db for rep in all_reports if rep.l2 and rep.l2.ducking_db is not None]
        ),
        wer_degradation=bootstrap_ci(
            [
                rep.l2.wer_degradation
                for rep in all_reports
                if rep.l2 and rep.l2.wer_degradation is not None
            ]
        ),
        bas_score=bootstrap_ci(
            [rep.l2.bas_score for rep in all_reports if rep.l2 and rep.l2.bas_score is not None]
        ),
        l3_rubric_pass_rate=bootstrap_ci(
            [
                rep.l3.rubric_pass_rate
                for rep in all_reports
                if rep.l3 and rep.l3.rubric_pass_rate is not None
            ]
        ),
        backend_coverage={k: dict(v) for k, v in backend_cov.items()},
        failure_reason_counts=dict(fail_counts),
    )

    return BenchmarkSummary(
        job_dir=str(job_dir),
        leaderboard=leaderboard,
        reliability_card=card,
    )


def format_summary_markdown(summary: BenchmarkSummary) -> str:
    """Render BenchmarkSummary into a GitHub-flavored Markdown leaderboard + Reliability Card."""
    def _fmt(v: float | None, suffix: str = "") -> str:
        return "—" if v is None else f"{v:.3f}{suffix}"

    lines = [
        "# AV-CodeBench Evaluation Summary",
        "",
        f"- **Job Directory**: `{summary.job_dir}`",
        f"- **Generated (UTC)**: `{summary.generated_at_utc}`",
        f"- **Total Trials**: `{summary.reliability_card.total_trials}`",
        "",
        "## Leaderboard (Model × Harness)",
        "",
        "| Agent (Harness) | Model | N | L1 Pass | Reward | r_env | SFX MAE (ms) | F1@50ms | Ducking (dB) | WER Deg | BAS | L3 Pass |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.leaderboard:
        lines.append(
            f"| `{row.agent_name}` | `{row.model_name}` | {row.n_trials} | "
            f"{row.l1_pass_rate * 100:.1f}% | {row.mean_reward:.3f} | "
            f"{_fmt(row.mean_r_env)} | {_fmt(row.mean_sfx_onset_mae_ms)} | "
            f"{_fmt(row.mean_f1_50ms)} | {_fmt(row.mean_ducking_db)} | "
            f"{_fmt(row.mean_wer_degradation)} | {_fmt(row.mean_bas_score)} | "
            f"{_fmt(row.mean_l3_pass_rate)} |"
        )

    lines.extend(["", "## Multi-Axis Reliability Card (95% Bootstrap CI)", ""])
    lines.append("| Metric Axis | N | Mean | 95% CI |")
    lines.append("| :--- | ---: | ---: | :--- |")

    card = summary.reliability_card
    for label, ci in [
        ("L1 Gate Pass Rate", card.l1_pass_rate),
        ("SFX F1@50ms", card.sfx_f1_50ms),
        ("SFX Onset MAE (ms)", card.sfx_onset_mae_ms),
        ("BGM Ducking Depth (dB)", card.ducking_db),
        ("Masked WER Degradation", card.wer_degradation),
        ("A2V Beat Alignment Score (BAS)", card.bas_score),
        ("L3 Rubric Pass Rate", card.l3_rubric_pass_rate),
    ]:
        if ci is None:
            lines.append(f"| {label} | 0 | — | — |")
        else:
            lines.append(f"| {label} | {ci.n} | {ci.mean:.4f} | [{ci.ci_low:.4f}, {ci.ci_high:.4f}] |")

    if card.backend_coverage:
        lines.extend(["", "### Backend Status Coverage", ""])
        for bname, counts in sorted(card.backend_coverage.items()):
            desc = ", ".join(f"`{k}`: {v}" for k, v in sorted(counts.items()))
            lines.append(f"- **{bname}**: {desc}")

    if card.failure_reason_counts:
        lines.extend(["", "### L1 Failure Breakdown", ""])
        for reason, cnt in sorted(card.failure_reason_counts.items(), key=lambda x: -x[1]):
            lines.append(f"- `{reason}`: {cnt}")

    lines.append("")
    return "\n".join(lines)


def write_summary_files(job_dir: Path) -> tuple[BenchmarkSummary, Path, Path]:
    summary = aggregate_job(job_dir)
    json_path = Path(job_dir) / "summary.json"
    md_path = Path(job_dir) / "summary.md"
    json_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_summary_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path
