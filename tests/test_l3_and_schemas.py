"""Unit tests for Pydantic schemas, forbidden aligner guardrails, and L3 panel/AB-BA logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluators.backends.aligner import get_aligner_backend
from evaluators.l3_panel_judge import compare_pairwise_debiased, evaluate_l3
from evaluators.schemas import (
    EvaluationReport,
    GTEventManifest,
    L1Report,
    L2Report,
    RubricItem,
    RubricSpec,
)


def test_forbidden_aligners_rejected() -> None:
    for bad in ("stable-ts", "stable_ts", "ctc-forced-aligner", "ctc_forced_aligner"):
        with pytest.raises(ValueError, match="explicitly forbidden"):
            get_aligner_backend(bad)


def test_harbor_reward_gating() -> None:
    report_fail = EvaluationReport(
        task_id="t1",
        task_type="V2A",
        track="A",
        l1=L1Report(l1_passed=False, r_env=0.42),
        l2=L2Report(f1_50ms=0.95, l2_composite_score=0.95),
    )
    rewards_fail = report_fail.to_harbor_rewards()
    assert rewards_fail["l1_passed"] == 0
    assert rewards_fail["reward"] == 0.0

    report_pass = EvaluationReport(
        task_id="t1",
        task_type="V2A",
        track="A",
        l1=L1Report(l1_passed=True, r_env=0.98, integrated_lufs=-14.1, true_peak_dbtp=-1.6),
        l2=L2Report(f1_50ms=0.9, l2_composite_score=0.88),
    )
    rewards_pass = report_pass.to_harbor_rewards()
    assert rewards_pass["l1_passed"] == 1
    assert rewards_pass["reward"] == 0.88
    assert rewards_pass["r_env"] == 0.98


def test_gt_manifest_validation() -> None:
    gt = GTEventManifest(
        task_id="v2a_001_ui_demo",
        task_type="V2A",
        track="A",
        duration_sec=20.0,
        required_stems=["vo", "sfx", "bgm"],
    )
    assert gt.target_lufs == -14.0
    assert gt.lufs_tolerance == 2.0


def test_l3_panel_majority_vote(tmp_path: Path) -> None:
    rubric = RubricSpec(
        task_id="v2a_001_ui_demo",
        items=[
            RubricItem(id="r1", dimension="narration", criterion="Clear script logic", weight=1.0),
            RubricItem(id="r2", dimension="aesthetics", criterion="Clean typography", weight=1.0),
        ],
    )
    l1 = L1Report(l1_passed=True, integrated_lufs=-14.0, r_env=0.97)
    l2 = L2Report(vo_clean_transcript="Hello world.", f1_50ms=1.0, ducking_db=10.5)

    # 3 heterogeneous mock judges: r1 gets 2/3 pass -> True; r2 gets 1/3 pass -> False
    responses = {
        "family-a/judge": json.dumps(
            {
                "votes": [
                    {"item_id": "r1", "passed": True, "reason": "clear"},
                    {"item_id": "r2", "passed": True, "reason": "clean"},
                ],
                "overall_comment": "good",
            }
        ),
        "family-b/judge": json.dumps(
            {
                "votes": [
                    {"item_id": "r1", "passed": True, "reason": "logical"},
                    {"item_id": "r2", "passed": False, "reason": "crowded"},
                ],
                "overall_comment": "ok",
            }
        ),
        "family-c/judge": json.dumps(
            {
                "votes": [
                    {"item_id": "r1", "passed": False, "reason": "rushed"},
                    {"item_id": "r2", "passed": False, "reason": "overlap"},
                ],
                "overall_comment": "needs polish",
            }
        ),
    }

    def mock_caller(model: str, sys_p: str, usr_p: str, imgs: list[str]) -> str:
        assert "MUST NOT guess" in sys_p
        assert "Hello world." in usr_p
        return responses[model]

    res = evaluate_l3(
        tmp_path,
        rubric,
        l1,
        l2,
        panel_models=list(responses.keys()),
        caller=mock_caller,
    )
    assert res.status == "ok"
    assert res.rubric_majority_pass == {"r1": True, "r2": False}
    assert res.rubric_pass_rate == 0.5
    assert res.panel_agreement is not None and abs(res.panel_agreement - (2.0 / 3.0)) < 1e-3


def test_l3_pairwise_ab_ba_debiasing() -> None:
    rubric = RubricSpec(
        task_id="v2a_001_ui_demo",
        items=[RubricItem(id="r1", dimension="narration", criterion="Clear script logic")],
    )

    call_idx = {"consistent": 0, "biased": 0}

    def mock_caller(model: str, sys_p: str, usr_p: str, imgs: list[str]) -> str:
        if model == "consistent-judge":
            # In AB call prefers A; in BA call (swapped) prefers B -> consistent winner is A
            call_idx["consistent"] += 1
            winner = "A" if call_idx["consistent"] == 1 else "B"
            return json.dumps({"winner": winner, "reason": "truly better"})
        # Position-biased judge always picks first candidate "A" in both AB and BA -> must become TIE
        call_idx["biased"] += 1
        return json.dumps({"winner": "A", "reason": "first position bias"})

    results = compare_pairwise_debiased(
        "Summary A",
        "Summary B",
        rubric,
        panel_models=["consistent-judge", "biased-judge"],
        caller=mock_caller,
    )
    assert len(results) == 2
    assert results[0].order_consistent is True
    assert results[0].final_winner == "A"
    assert results[1].order_consistent is False
    assert results[1].final_winner == "TIE"
