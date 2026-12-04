#!/usr/bin/env python3
"""Harbor verifier entry point for AV-CodeBench tasks (runs inside separate verifier container)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from evaluators.l1_delivery_and_stems import evaluate_l1
from evaluators.l2_signal_sync import evaluate_l2
from evaluators.l3_panel_judge import evaluate_l3, load_rubric
from evaluators.schemas import EvaluationReport, GTEventManifest

TESTS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("AVBENCH_OUTPUT_DIR", "/workspace/output"))
VERIFIER_LOG_DIR = Path(os.environ.get("AVBENCH_VERIFIER_LOG_DIR", "/logs/verifier"))


def main() -> int:
    VERIFIER_LOG_DIR.mkdir(parents=True, exist_ok=True)
    gt = GTEventManifest.model_validate_json(
        (TESTS_DIR / "gt_events.json").read_text(encoding="utf-8")
    )
    rubric_path = TESTS_DIR / "rubric.yaml"
    rubric = load_rubric(rubric_path) if rubric_path.is_file() else None

    l1 = evaluate_l1(OUTPUT_DIR, gt)
    l2 = evaluate_l2(
        OUTPUT_DIR,
        gt,
        run_asr=True,
        run_optional_plugins=True,
    )
    l3 = (
        evaluate_l3(OUTPUT_DIR, rubric, l1, l2)
        if rubric is not None
        else None
    )

    report = EvaluationReport(
        task_id=gt.task_id,
        task_type=gt.task_type,
        track=gt.track,
        l1=l1,
        l2=l2,
        l3=l3,
    )
    rewards = report.to_harbor_rewards()

    (VERIFIER_LOG_DIR / "report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    (VERIFIER_LOG_DIR / "reward.json").write_text(
        json.dumps(rewards, indent=2), encoding="utf-8"
    )

    print(
        f"[AV-CodeBench Verifier] task={gt.task_id} l1_passed={l1.l1_passed} "
        f"r_env={l1.r_env} lufs={l1.integrated_lufs} "
        f"sfx_mae={l2.sfx_onset_mae_ms} f1_50ms={l2.f1_50ms} "
        f"ducking_db={l2.ducking_db} bas={l2.bas_score} reward={rewards['reward']}"
    )
    if not l1.l1_passed:
        print(f"[AV-CodeBench Verifier] L1 failures: {l1.failure_reasons}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
