#!/usr/bin/env python3
"""T2AV Strong AV-Coupled Algorithm Micro-Lesson task generator (tasks/t2av_001_algo).

Tests the Audio-First temporal anchoring paradigm: unified timeline across
visual algorithm swaps, crisp SFX comparison ticks, Qwen3-TTS narration, and ducked BGM.
"""

from __future__ import annotations

from pathlib import Path

from evaluators.schemas import (
    GTEventManifest,
    NarrationSegment,
    RubricItem,
    RubricSpec,
    VisualEvent,
)
from generators.base import write_harbor_task_scaffold

ROOT_DIR = Path(__file__).resolve().parent.parent

# Explicit milestone event cues required by the T2AV prompt (non-uniform timing with double-tap + pause)
T2AV_MILESTONE_EVENTS = [
    ("ev_01", 2000.0, "algo_step", "Initial unsorted array [7, 2, 5, 1, 6] highlights pivot pair (7, 2)"),
    ("ev_02", 4200.0, "algo_swap", "Swap 7 and 2 with crisp metallic swap click"),
    ("ev_03", 7100.0, "algo_swap", "Swap 7 and 5 during first pass"),
    ("ev_04", 7460.0, "algo_swap", "Rapid follow-up swap 7 and 1 (360ms double-tap)"),
    ("ev_05", 11200.0, "algo_swap", "Swap 5 and 1 after narrative pause"),
    ("ev_06", 15600.0, "algo_done", "Sorted array [1, 2, 5, 6, 7] locks green with completion chime"),
]


ORACLE_SOLVE_SH = r'''#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/work /workspace/output/stems /workspace/output/src

cat <<'PYEOF' > /workspace/output/src/main.py
#!/usr/bin/env python3
"""Oracle Track A reference pipeline for t2av_001_algo (Audio-First Temporal Anchoring).

1. Synthesizes narration segments FIRST with frozen local Qwen3-TTS (tts_cli) and reads exact durations.
2. Anchors algorithm sorting frames + pure-DSP swap SFX directly onto the shared 20.0s timeline.
3. Synthesizes ducked electronic BGM driven by VO energy, normalizes to -14 LUFS, and muxes final.mp4.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import binary_closing, gaussian_filter1d

WORK_DIR = Path("/workspace/work")
OUT_DIR = Path("/workspace/output")
STEMS_DIR = OUT_DIR / "stems"
SR = 48000
FPS = 30
DURATION_SEC = 20.0

MILESTONES = [
    (2000.0, [7, 2, 5, 1, 6], (0, 1), "Compare 7 and 2"),
    (4200.0, [2, 7, 5, 1, 6], (0, 1), "Swap 7 <-> 2"),
    (7100.0, [2, 5, 7, 1, 6], (1, 2), "Swap 7 <-> 5"),
    (7460.0, [2, 5, 1, 7, 6], (2, 3), "Double-tap Swap 7 <-> 1"),
    (11200.0, [2, 1, 5, 6, 7], (1, 2), "Bubble 1 toward front"),
    (15600.0, [1, 2, 5, 6, 7], (-1, -1), "Sorted [1, 2, 5, 6, 7]!"),
]


def synthesize_vo_audio_first() -> np.ndarray:
    n_total = int(round(DURATION_SEC * SR))
    vo = np.zeros(n_total, dtype=np.float32)

    jobs = [
        {
            "seg_id": "seg_01",
            "text": "Bubble sort compares adjacent elements and swaps out-of-order pairs step by step.",
            "out": str(WORK_DIR / "vo_01.wav"),
            "language": "English",
            "speaker": "Ryan",
        },
        {
            "seg_id": "seg_02",
            "text": "Notice the rapid double swap as seven bubbles straight across the array.",
            "out": str(WORK_DIR / "vo_02.wav"),
            "language": "English",
            "speaker": "Ryan",
        },
        {
            "seg_id": "seg_03",
            "text": "Every element settles into ascending order and the sort completes cleanly.",
            "out": str(WORK_DIR / "vo_03.wav"),
            "language": "English",
            "speaker": "Ryan",
        },
    ]
    batch_path = WORK_DIR / "tts_batch.json"
    meta_path = WORK_DIR / "tts_meta.json"
    batch_path.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

    subprocess.run(
        [
            "/usr/local/bin/tts_cli",
            "--batch-json",
            str(batch_path),
            "--meta-out",
            str(meta_path),
        ],
        check=True,
    )

    anchors = [1.5, 7.6, 13.8]
    cursor = 0
    for job, anchor_s in zip(jobs, anchors, strict=True):
        wav, _sr = sf.read(job["out"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        norm_w = wav / (float(np.max(np.abs(wav))) + 1e-9)
        wav = (np.tanh(norm_w * 4.5) / math.tanh(4.5)).astype(np.float32) * 0.42
        start = max(cursor + int(0.45 * SR), int(round(anchor_s * SR)))
        end = min(n_total - int(0.8 * SR), start + len(wav))
        if end > start:
            vo[start:end] += wav[: end - start]
            cursor = end
    return vo


def synthesize_sfx() -> np.ndarray:
    n_total = int(round(DURATION_SEC * SR))
    sfx = np.zeros(n_total, dtype=np.float32)
    for idx, (ms, _arr, _pair, _label) in enumerate(MILESTONES):
        if idx == len(MILESTONES) - 1:
            t = np.linspace(0.0, 0.45, int(round(0.45 * SR)), endpoint=False)
            pulse = (
                np.sin(2 * np.pi * 523.25 * t)
                + 0.8 * np.sin(2 * np.pi * 659.25 * t)
                + 0.7 * np.sin(2 * np.pi * 783.99 * t)
            ) * np.exp(-t * 6.5)
        else:
            t = np.linspace(0.0, 0.12, int(round(0.12 * SR)), endpoint=False)
            freq = 880.0 + idx * 190.0
            pulse = np.sin(2 * np.pi * freq * t) * np.exp(-t * 48.0) + 0.4 * np.sin(
                2 * np.pi * freq * 2.0 * t
            ) * np.exp(-t * 85.0)
        pulse = (pulse / (float(np.max(np.abs(pulse))) + 1e-9) * 0.24).astype(np.float32)
        start = int(round(ms * SR / 1000.0))
        end = min(n_total, start + len(pulse))
        sfx[start:end] += pulse[: end - start]
    return sfx


def synthesize_ducked_bgm(vo: np.ndarray, duck_db: float = 10.5) -> np.ndarray:
    n_total = len(vo)
    t = np.linspace(0.0, DURATION_SEC, n_total, endpoint=False)
    pad = (
        0.42 * np.sin(2 * np.pi * 196.0 * t)
        + 0.28 * np.sin(2 * np.pi * 246.94 * t)
        + 0.22 * np.sin(2 * np.pi * 293.66 * t)
        + 0.12 * np.sin(2 * np.pi * 392.0 * t)
    )
    bgm = (pad / (float(np.max(np.abs(pad))) + 1e-9) * 0.16).astype(np.float32)

    hop = int(0.010 * SR)
    n_frames = n_total // hop
    vo_rms = np.array(
        [math.sqrt(float(np.mean(vo[i * hop : (i + 1) * hop] ** 2))) for i in range(n_frames)]
    )
    vo_db = 20.0 * np.log10(np.maximum(vo_rms, 1e-6))
    active = binary_closing(vo_db > -36.0, structure=np.ones(18, dtype=bool))
    atten = float(10.0 ** (-duck_db / 20.0))
    gain_smooth = gaussian_filter1d(np.where(active, atten, 1.0).astype(np.float64), sigma=4.0)
    gain_samples = np.interp(np.arange(n_total), np.arange(n_frames) * hop, gain_smooth).astype(
        np.float32
    )
    return (bgm * gain_samples).astype(np.float32)


def render_algo_video(out_mp4: Path, mix_wav: Path) -> None:
    width, height = 1280, 720
    n_frames = int(round(DURATION_SEC * FPS))
    raw_avi = WORK_DIR / "algo_raw.avi"
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(FPS), (width, height))

    try:
        for f in range(n_frames):
            t_ms = f * 1000.0 / float(FPS)
            arr = [7, 2, 5, 1, 6]
            hi_pair = (-1, -1)
            caption = "Unsorted Input Array"
            flash = 0.0
            done = False
            for idx, (m_ms, m_arr, m_pair, m_cap) in enumerate(MILESTONES):
                if t_ms >= m_ms:
                    arr, hi_pair, caption = m_arr, m_pair, m_cap
                    if idx == len(MILESTONES) - 1:
                        done = True
                if 0.0 <= (t_ms - m_ms) < 160.0:
                    flash = max(flash, math.exp(-(t_ms - m_ms) / 55.0))

            frame = np.full((height, width, 3), (24, 20, 18), dtype=np.uint8)
            cv2.putText(
                frame,
                "ALGORITHM MICRO-LESSON // BUBBLE SORT",
                (56, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.05,
                (240, 246, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                caption,
                (56, 126),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (120, 255, 175) if done else (110, 210, 255),
                2,
                cv2.LINE_AA,
            )

            # Draw 5 animated array bars
            base_y = 570
            bar_w = 130
            gap = 55
            start_x = (width - (5 * bar_w + 4 * gap)) // 2
            for i, val in enumerate(arr):
                bx = start_x + i * (bar_w + gap)
                bh = val * 48
                if done:
                    col = (105, 245, 165)
                elif i in hi_pair:
                    col = (80, 185, 255) if flash < 0.4 else (245, 245, 255)
                else:
                    col = (150, 130, 110)
                cv2.rectangle(frame, (bx, base_y - bh), (bx + bar_w, base_y), col, -1)
                cv2.rectangle(frame, (bx, base_y - bh), (bx + bar_w, base_y), (235, 240, 248), 2)
                cv2.putText(
                    frame,
                    str(val),
                    (bx + 46, base_y - bh - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (245, 248, 255),
                    3,
                    cv2.LINE_AA,
                )

            # Progress bar
            pw = int((width - 112) * (f / max(1, n_frames - 1)))
            cv2.rectangle(frame, (56, 635), (width - 56, 655), (58, 62, 72), -1)
            cv2.rectangle(frame, (56, 635), (56 + pw, 655), (105, 225, 255), -1)

            writer.write(frame)
    finally:
        writer.release()

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(raw_avi),
            "-i",
            str(mix_wav),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ],
        check=True,
    )


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    STEMS_DIR.mkdir(parents=True, exist_ok=True)

    vo = synthesize_vo_audio_first()
    sfx = synthesize_sfx()
    bgm = synthesize_ducked_bgm(vo, duck_db=10.5)

    mix = vo + sfx + bgm
    meter = pyln.Meter(SR)
    cur_lufs = float(meter.integrated_loudness(mix.astype(np.float64)))
    gain = float(10.0 ** ((-14.0 - cur_lufs) / 20.0))
    peak = float(np.max(np.abs(mix * gain)))
    if peak > 0.85:
        gain *= 0.85 / peak

    vo = (vo * gain).astype(np.float32)
    sfx = (sfx * gain).astype(np.float32)
    bgm = (bgm * gain).astype(np.float32)
    mix = (mix * gain).astype(np.float32)

    sf.write(str(STEMS_DIR / "vo.wav"), vo, SR, subtype="PCM_16")
    sf.write(str(STEMS_DIR / "sfx.wav"), sfx, SR, subtype="PCM_16")
    sf.write(str(STEMS_DIR / "bgm.wav"), bgm, SR, subtype="PCM_16")

    mix_wav = WORK_DIR / "mix_master.wav"
    sf.write(str(mix_wav), mix, SR, subtype="PCM_24")

    render_algo_video(OUT_DIR / "final.mp4", mix_wav)
    print("[oracle] Wrote /workspace/output/final.mp4 and stems.")


if __name__ == "__main__":
    main()
PYEOF

cat <<'SHEOF' > /workspace/output/src/build.sh
#!/usr/bin/env bash
set -euo pipefail
python3 /workspace/output/src/main.py
SHEOF
chmod +x /workspace/output/src/build.sh /workspace/output/src/main.py

bash /workspace/output/src/build.sh
'''


def generate_task(tasks_root: Path | None = None) -> Path:
    tasks_root = tasks_root or (ROOT_DIR / "tasks")
    task_id = "t2av_001_algo"
    task_dir = tasks_root / task_id
    duration_sec = 20.0

    visual_events = [
        VisualEvent(
            event_id=eid,
            timestamp_ms=ms,
            type=ev_type,
            description=desc,
            tolerance_ms=50.0,
        )
        for eid, ms, ev_type, desc in T2AV_MILESTONE_EVENTS
    ]

    gt = GTEventManifest(
        task_id=task_id,
        task_type="T2AV",
        track="A",
        duration_sec=duration_sec,
        required_stems=["vo", "sfx", "bgm"],
        target_lufs=-14.0,
        lufs_tolerance=2.0,
        visual_events=visual_events,
        narration_segments=[
            NarrationSegment(
                seg_id="seg_01",
                start_ms=1000.0,
                end_ms=7000.0,
                required_keywords=["bubble", "sort", "adjacent"],
                visual_anchor_ms=2000.0,
            ),
            NarrationSegment(
                seg_id="seg_02",
                start_ms=7000.0,
                end_ms=13500.0,
                required_keywords=["double", "swap"],
                visual_anchor_ms=7460.0,
            ),
            NarrationSegment(
                seg_id="seg_03",
                start_ms=13500.0,
                end_ms=19000.0,
                required_keywords=["ascending", "order"],
                visual_anchor_ms=15600.0,
            ),
        ],
        task_description="20-second Bubble Sort visual explainer with synchronized swap SFX, Qwen3-TTS VO, and ducked BGM",
        sfx_description="Crisp pitched comparison clicks, rapid double-tap swap ticks, and major triad completion chime",
        bgm_description="Clean subtle synth background pad ducked under explanatory voice-over",
    )

    rubric = RubricSpec(
        task_id=task_id,
        items=[
            RubricItem(
                id="algo_correctness",
                dimension="narration",
                criterion="Animation and voice-over accurately illustrate sorting the array [7, 2, 5, 1, 6] into [1, 2, 5, 6, 7].",
            ),
            RubricItem(
                id="typography_layout",
                dimension="aesthetics",
                criterion="Array bars, value labels, and title caption are crisp, high-contrast, and overlap-free.",
            ),
            RubricItem(
                id="audio_cohesion",
                dimension="atmosphere",
                criterion="Voice-over, swap sound effects, and ducked background music feel cohesive and uncluttered.",
            ),
        ],
    )

    milestone_table = "\n".join(
        f"- `{ms / 1000.0:.2f}s` (`{int(ms)} ms`): **{ev_type}** — {desc}"
        for _, ms, ev_type, desc in T2AV_MILESTONE_EVENTS
    )

    prompt_md = f"""# Task: T2AV Audio-First Algorithm Micro-Lesson (`{task_id}`, Track A)

## Objective
Generate a **{duration_sec:.1f}-second** tightly coupled audio-visual micro-lesson explaining **Bubble Sort** on `[7, 2, 5, 1, 6] -> [1, 2, 5, 6, 7]` using an **Audio-First / Unified Timeline** architecture:

### Required Synchronized Event Timeline (Visual State + Pure-Code SFX within ±50 ms)
{milestone_table}

### Audio & Visual Requirements
1. **Voice-Over (`stems/vo.wav`)**: Use `/usr/local/bin/tts_cli` (frozen local Qwen3-TTS) to synthesize concise narration covering adjacent comparison, the rapid double-tap swap, and final ascending completion. Measure real TTS clip durations before finalizing layout/mixing.
2. **Algorithm SFX (`stems/sfx.wav`)**: Pure-code DSP synthesis producing crisp transient clicks/ticks aligned to EVERY milestone timestamp above, finishing with a warm completion chord at `15.60s`.
3. **Ducked BGM (`stems/bgm.wav`)**: Pure-code ambient synth bed smoothly ducked by **6–18 dB** whenever voice-over is active.
4. **Visuals (`final.mp4`)**: Programmatically render crisp 1280×720 30fps animated bars, numeric labels, and stage captions (`Manim CE`, `Playwright + HTML/Canvas/HyperFrames`, or `OpenCV/Pillow`) locked to the exact same timeline, then mix and normalize to `-14.0 ± 2.0 LUFS` (`True Peak <= -1.0 dBTP`).
"""

    write_harbor_task_scaffold(
        task_dir,
        gt=gt,
        rubric=rubric,
        task_prompt_md=prompt_md,
        solve_sh=ORACLE_SOLVE_SH,
        timeout_sec=900.0,
        agent_gpus=1,
    )
    return task_dir


if __name__ == "__main__":
    out = generate_task()
    print(f"[t2av_algo_prep] Generated {out}")
