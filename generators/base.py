"""Core dual-emission generator primitives, anti-shortcut scheduler, and Harbor 1.3 task writer."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from evaluators.schemas import GTEventManifest, RubricSpec, VisualEvent

DELIVERY_CONTRACT_MD = """
## Mandatory Delivery Contract (Strictly Enforced by L1 Gate)

You MUST write all final artifacts under `/workspace/output/` with the exact layout below:

```text
/workspace/output/
├── final.mp4              # Final muxed video (H.264 + AAC/PCM, 30 or 60fps, 720p/1080p)
├── stems/                 # Mandatory lossless stems (48 kHz, 16-bit/24-bit PCM WAV, aligned to t=0)
│   ├── vo.wav             # Clean voice-over track (equal-length silent WAV if task requires no VO)
│   ├── sfx.wav            # Clean sound effects / foley track
│   └── bgm.wav            # Clean background music track (post-ducking state prior to final sum)
└── src/                   # Full reproducible source code (including build.sh or main.py)
```

### Engineering & Anti-Cheat Requirements
1. **Loudness & Headroom**: Final `final.mp4` audio must meet EBU R128 `-14.0 ± 2.0 LUFS`, `True Peak <= -1.0 dBTP`, and `0%` clipped samples (`|x| >= 0.999`).
2. **Duration Lock**: `|video_duration - audio_duration| <= 100 ms`, and every stem WAV duration must match `final.mp4` within `100 ms`.
3. **Stem Reconstruction Consistency**: The linear sum `vo.wav + sfx.wav + bgm.wav` MUST reconstruct the `final.mp4` audio envelope (`r_env >= 0.90` after AAC priming compensation). Do NOT submit fake or unmixed stems.
4. **Offline Sandbox Rules**: Use `/usr/local/bin/tts_cli` (frozen local Qwen3-TTS) for speech synthesis. In Track A, all SFX and BGM must be synthesized purely via code (numpy/scipy DSP, MIDI + FluidSynth, Tone.js, etc.).
""".strip()


STANDARD_TEST_OUTPUTS_PY = '''#!/usr/bin/env python3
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
'''


STANDARD_TEST_SH = """#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python /tests/test_outputs.py
"""


@dataclass
class EventRecorder:
    """Dual-emission event logger capturing exact millisecond ground-truth events during rendering."""

    _events: list[VisualEvent] = field(default_factory=list)

    def log(
        self,
        timestamp_ms: float,
        event_type: str,
        description: str,
        *,
        tolerance_ms: float = 50.0,
        event_id: str | None = None,
    ) -> VisualEvent:
        eid = event_id or f"ev_{len(self._events) + 1:02d}"
        ev = VisualEvent(
            event_id=eid,
            timestamp_ms=round(float(timestamp_ms), 3),
            type=event_type,
            description=description,
            tolerance_ms=tolerance_ms,
        )
        self._events.append(ev)
        return ev

    def to_events(self) -> list[VisualEvent]:
        return sorted(self._events, key=lambda e: e.timestamp_ms)


def generate_non_uniform_schedule(
    duration_sec: float = 20.0,
    n_events: int = 7,
    seed: int = 42,
) -> list[float]:
    """Generate anti-shortcut non-uniform event timestamps (ms).

    Guarantees:
    - No uniform 1.0s grid
    - At least one double-tap burst (300-400 ms spacing)
    - At least one long pause (> 1500 ms spacing)
    """
    if n_events < 4:
        raise ValueError("n_events must be >= 4 to include double-tap and long pause.")

    rng = random.Random(seed)
    start_ms = 1400.0
    end_ms = duration_sec * 1000.0 - 1800.0
    span_ms = end_ms - start_ms

    # Build explicit anti-shortcut intervals: one double-tap (320-380ms), one long pause (2200-2900ms),
    # and varied irregular intervals in between.
    double_tap_gap = rng.uniform(320.0, 380.0)
    long_pause_gap = rng.uniform(2200.0, 2900.0)
    remaining_gaps = n_events - 1 - 2
    raw_weights = [rng.uniform(0.65, 1.85) for _ in range(remaining_gaps)]
    budget = max(800.0 * remaining_gaps, span_ms - double_tap_gap - long_pause_gap)
    scale = budget / sum(raw_weights)
    other_gaps = [max(650.0, w * scale) for w in raw_weights]

    gaps = other_gaps[:]
    insert_dt = rng.randint(1, len(gaps))
    gaps.insert(insert_dt, double_tap_gap)
    insert_lp = rng.randint(0, len(gaps))
    gaps.insert(insert_lp, long_pause_gap)

    # Normalize gently if total exceeds span
    total = sum(gaps)
    if total > span_ms:
        # Preserve double-tap and long pause; compress other gaps
        excess = total - span_ms
        adjustable = [i for i, g in enumerate(gaps) if g not in (double_tap_gap, long_pause_gap)]
        adj_sum = sum(gaps[i] for i in adjustable)
        if adj_sum > excess + 400.0 * len(adjustable):
            for i in adjustable:
                gaps[i] -= excess * (gaps[i] / adj_sum)

    times = [round(start_ms, 1)]
    cur = start_ms
    for g in gaps:
        cur += g
        times.append(round(cur, 1))
    return times


def write_harbor_task_scaffold(
    task_dir: Path,
    *,
    gt: GTEventManifest,
    rubric: RubricSpec,
    task_prompt_md: str,
    solve_sh: str,
    timeout_sec: float = 900.0,
    verifier_timeout_sec: float = 300.0,
    agent_gpus: int = 1,
    verifier_network_mode: str = "public",
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Create a complete Harbor 1.3 + DESIGN.md compliant task directory."""
    task_dir = Path(task_dir)
    env_inputs_dir = task_dir / "environment" / "inputs"
    sol_dir = task_dir / "solution"
    tests_dir = task_dir / "tests"
    env_inputs_dir.mkdir(parents=True, exist_ok=True)
    sol_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read-only deadline metadata in /workspace/inputs/deadline.json
    (env_inputs_dir / "deadline.json").write_text(
        json.dumps(
            {
                "task_id": gt.task_id,
                "task_type": gt.task_type,
                "track": gt.track,
                "target_duration_sec": gt.duration_sec,
                "agent_timeout_sec": timeout_sec,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Thin environment/Dockerfile (reuses prebuilt av-code-bench-sandbox:latest)
    (task_dir / "environment" / "Dockerfile").write_text(
        "FROM av-code-bench-sandbox:latest\n"
        "COPY --chmod=444 inputs/ /workspace/inputs/\n",
        encoding="utf-8",
    )

    # 3. Thin tests/Dockerfile (reuses prebuilt av-code-bench-verifier:latest & bundles hidden tests)
    (tests_dir / "Dockerfile").write_text(
        "FROM av-code-bench-verifier:latest\n"
        "COPY . /tests/\n"
        "RUN chmod +x /tests/test.sh /tests/test_outputs.py\n",
        encoding="utf-8",
    )

    # 4. Hidden ground-truth manifest, rubric, verifier entrypoints
    (tests_dir / "gt_events.json").write_text(
        gt.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (tests_dir / "rubric.yaml").write_text(
        yaml.safe_dump(rubric.model_dump(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (tests_dir / "test_outputs.py").write_text(STANDARD_TEST_OUTPUTS_PY, encoding="utf-8")
    test_sh_path = tests_dir / "test.sh"
    test_sh_path.write_text(STANDARD_TEST_SH, encoding="utf-8")
    test_sh_path.chmod(0o755)

    # 5. Oracle reference solution
    solve_path = sol_dir / "solve.sh"
    solve_path.write_text(solve_sh, encoding="utf-8")
    solve_path.chmod(0o755)

    # 6. instruction.md (prompt + mandatory delivery contract)
    full_instruction = f"{task_prompt_md.strip()}\n\n{DELIVERY_CONTRACT_MD}\n"
    (task_dir / "instruction.md").write_text(full_instruction, encoding="utf-8")

    # 7. task.yaml (DESIGN.md metadata mirror)
    task_meta = {
        "task_id": gt.task_id,
        "task_type": gt.task_type,
        "track": gt.track,
        "duration_sec": gt.duration_sec,
        "timeout_sec": timeout_sec,
        "required_stems": list(gt.required_stems),
        **(extra_metadata or {}),
    }
    (task_dir / "task.yaml").write_text(
        yaml.safe_dump(task_meta, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # 8. Harbor 1.3 authoritative task.toml
    task_toml = f'''schema_version = "1.3"

artifacts = ["/workspace/output"]

[task]
name = "av-code-bench/{gt.task_id}"
description = "{gt.task_type} Track {gt.track} audio-visual synchronization task ({gt.duration_sec:.1f}s)."
authors = [{{ name = "AV-CodeBench" }}]
keywords = ["audio-visual", "synchronization", "{gt.task_type.lower()}", "track-{gt.track.lower()}"]

[metadata]
task_id = "{gt.task_id}"
task_type = "{gt.task_type}"
track = "{gt.track}"
duration_sec = {gt.duration_sec}
difficulty = "medium"
category = "av-sync"
tags = ["{gt.task_type}", "Track-{gt.track}"]

[agent]
timeout_sec = {float(timeout_sec)}

[environment]
network_mode = "no-network"
build_timeout_sec = 600.0
cpus = 4
memory_mb = 8192
storage_mb = 20480
gpus = {agent_gpus}
mcp_servers = []

[verifier]
timeout_sec = {float(verifier_timeout_sec)}
environment_mode = "separate"

[verifier.environment]
network_mode = "{verifier_network_mode}"
build_timeout_sec = 600.0
cpus = 4
memory_mb = 8192
storage_mb = 20480
gpus = 0
mcp_servers = []

[verifier.env]

[environment.env]

[solution.env]
'''
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")
    return task_dir
