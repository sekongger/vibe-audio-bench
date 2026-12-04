"""Unit tests for dual-emission generators, anti-shortcut schedule, and job aggregation."""

from __future__ import annotations

import json
from pathlib import Path

from evaluators.aggregate import aggregate_job, format_summary_markdown
from evaluators.schemas import EvaluationReport, GTEventManifest, L1Report, L2Report
from generators.base import EventRecorder, generate_non_uniform_schedule


def test_non_uniform_schedule_anti_shortcut() -> None:
    times = generate_non_uniform_schedule(duration_sec=20.0, n_events=7, seed=42)
    assert len(times) == 7
    gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    # Must contain a double-tap burst (<= 410 ms) and a long pause (>= 1500 ms)
    assert any(280.0 <= g <= 410.0 for g in gaps), f"Missing double-tap in gaps: {gaps}"
    assert any(g >= 1500.0 for g in gaps), f"Missing long pause in gaps: {gaps}"
    # Must NOT be uniform 1.0s spacing
    assert max(gaps) - min(gaps) > 1000.0


def test_event_recorder_sorting() -> None:
    rec = EventRecorder()
    rec.log(2500.0, "second", "later event")
    rec.log(1000.0, "first", "earlier event")
    events = rec.to_events()
    assert [e.timestamp_ms for e in events] == [1000.0, 2500.0]


def test_generated_mvp_tasks_valid() -> None:
    root = Path(__file__).resolve().parent.parent / "tasks"
    for task_id, expected_type in [
        ("v2a_001_ui_demo", "V2A"),
        ("a2v_001_speech_math", "A2V"),
        ("t2av_001_algo", "T2AV"),
    ]:
        tdir = root / task_id
        assert (tdir / "task.toml").is_file()
        assert (tdir / "task.yaml").is_file()
        assert (tdir / "instruction.md").is_file()
        assert (tdir / "environment" / "Dockerfile").is_file()
        assert (tdir / "environment" / "inputs" / "deadline.json").is_file()
        assert (tdir / "solution" / "solve.sh").is_file()
        assert (tdir / "tests" / "Dockerfile").is_file()
        assert (tdir / "tests" / "test.sh").is_file()
        assert (tdir / "tests" / "test_outputs.py").is_file()
        assert (tdir / "tests" / "rubric.yaml").is_file()

        from harbor.models.task.task import Task

        assert Task.is_valid_dir(tdir), f"{task_id} failed Harbor Task.is_valid_dir validation"

        gt = GTEventManifest.model_validate_json(
            (tdir / "tests" / "gt_events.json").read_text(encoding="utf-8")
        )
        assert gt.task_type == expected_type
        assert 15.0 <= gt.duration_sec <= 45.0


def test_aggregate_job_and_reliability_card(tmp_path: Path) -> None:
    job_dir = tmp_path / "job_demo"
    for idx, (tid, ttype, passed, f1, duck) in enumerate(
        [
            ("v2a_001_ui_demo", "V2A", True, 0.95, 10.2),
            ("t2av_001_algo", "T2AV", True, 0.90, 9.8),
            ("v2a_002_fail", "V2A", False, 0.20, 1.0),
        ]
    ):
        tdir = job_dir / f"{tid}__{idx}"
        (tdir / "verifier").mkdir(parents=True)
        rep = EvaluationReport(
            task_id=tid,
            task_type=ttype,  # type: ignore[arg-type]
            track="A",
            l1=L1Report(
                l1_passed=passed,
                r_env=0.97 if passed else 0.25,
                failure_reasons=[] if passed else ["stem_recon_mismatch(r_env=0.25<0.90)"],
            ),
            l2=L2Report(
                f1_50ms=f1,
                sfx_onset_mae_ms=12.0 if passed else 180.0,
                ducking_db=duck,
                l2_composite_score=f1,
            ),
        )
        (tdir / "verifier" / "report.json").write_text(
            rep.model_dump_json(indent=2), encoding="utf-8"
        )
        (tdir / "result.json").write_text(
            json.dumps(
                {
                    "task_name": f"av-code-bench/{tid}",
                    "agent_info": {"name": "oracle", "model_info": {"name": "oracle"}},
                    "verifier_result": {"rewards": rep.to_harbor_rewards()},
                }
            ),
            encoding="utf-8",
        )

    summary = aggregate_job(job_dir)
    assert len(summary.leaderboard) == 1
    row = summary.leaderboard[0]
    assert row.n_trials == 3
    assert abs(row.l1_pass_rate - (2.0 / 3.0)) < 1e-3
    assert summary.reliability_card.total_trials == 3
    assert summary.reliability_card.failure_reason_counts == {"stem_recon_mismatch": 1}

    md = format_summary_markdown(summary)
    assert "AV-CodeBench Evaluation Summary" in md
    assert "Multi-Axis Reliability Card" in md
