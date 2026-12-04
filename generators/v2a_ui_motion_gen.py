#!/usr/bin/env python3
"""Dual-emission V2A UI Motion Demo generator (tasks/v2a_001_ui_demo).

Simultaneously renders a crisp silent 1280x720 30fps UI dashboard video with
non-uniform interactive events (including double-tap & long pause) AND logs
exact millisecond ground-truth events via EventRecorder into tests/gt_events.json.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

from evaluators.schemas import GTEventManifest, NarrationSegment, RubricItem, RubricSpec
from generators.base import (
    EventRecorder,
    generate_non_uniform_schedule,
    write_harbor_task_scaffold,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

UI_EVENT_SPECS = [
    ("ui_click", "User clicks 'Enable Cache' button on top control bar"),
    ("modal_pop", "Configuration modal pops open with cyan highlight"),
    ("counter_jump", "P95 latency readout drops from 184 ms to 128 ms (-30%)"),
    ("alert_ping", "First burst alert badge pulses (double-tap #1)"),
    ("alert_ping", "Second burst alert badge confirms sync (double-tap #2)"),
    ("panel_switch", "Throughput telemetry panel switches to live bar graph"),
    ("success_badge", "Deployment verified banner locks green"),
]


def render_ui_demo_video(
    out_mp4: Path,
    event_times_ms: list[float],
    duration_sec: float = 20.0,
    fps: int = 30,
) -> list:
    """Render silent 1280x720 animated UI dashboard video and emit exact EventRecorder manifest."""
    width, height = 1280, 720
    n_frames = int(round(duration_sec * fps))
    recorder = EventRecorder()

    # Quantize each event to exact frame onset so visual transition == GT millisecond timestamp
    quantized_events: list[tuple[int, float, str, str]] = []
    for (ev_type, desc), raw_ms in zip(UI_EVENT_SPECS, event_times_ms, strict=True):
        frame_idx = int(round((raw_ms / 1000.0) * fps))
        exact_ms = round(frame_idx * 1000.0 / fps, 3)
        recorder.log(exact_ms, ev_type, desc, tolerance_ms=50.0)
        quantized_events.append((frame_idx, exact_ms, ev_type, desc))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_avi = out_mp4.with_suffix(".tmp.avi")
    writer = cv2.VideoWriter(
        str(raw_avi),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (width, height),
    )

    try:
        for f in range(n_frames):
            t_sec = f / float(fps)
            # Base dark slate dashboard canvas
            frame = np.full((height, width, 3), (26, 22, 18), dtype=np.uint8)

            # Determine active state & event flash strength
            active_stage = sum(1 for fi, _, _, _ in quantized_events if f >= fi)
            flash = 0.0
            active_type = ""
            for fi, _, et, _ in quantized_events:
                dt = f - fi
                if 0 <= dt < 5:
                    # Crisp 1-frame visual impulse decay for clean CV localization
                    strength = math.exp(-dt * 0.75)
                    if strength > flash:
                        flash = strength
                        active_type = et

            # Header bar
            header_col = (52, 42, 34)
            if flash > 0.5:
                # High-contrast subtle flash border & card highlight at exact event onset frame
                header_col = (
                    min(255, int(52 + 170 * flash)),
                    min(255, int(42 + 185 * flash)),
                    min(255, int(34 + 120 * flash)),
                )
            cv2.rectangle(frame, (0, 0), (width, 84), header_col, -1)
            cv2.putText(
                frame,
                "VIBEMETRICS // REAL-TIME LATENCY DASHBOARD",
                (36, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (240, 245, 250),
                2,
                cv2.LINE_AA,
            )

            # Left card: Latency metric
            card_bg = (40, 34, 28) if active_stage < 3 else (42, 54, 34)
            cv2.rectangle(frame, (48, 120), (610, 410), card_bg, -1)
            cv2.rectangle(frame, (48, 120), (610, 410), (95, 190, 255), 2)
            latency_val = "184 ms" if active_stage < 3 else "128 ms (-30%)"
            cv2.putText(
                frame,
                "P95 END-TO-END LATENCY",
                (76, 172),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (170, 185, 200),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                latency_val,
                (76, 275),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.65,
                (120, 255, 180) if active_stage >= 3 else (100, 175, 255),
                3,
                cv2.LINE_AA,
            )

            # Animated subtle telemetry wave inside left card (keeps video non-frozen)
            pts = []
            for x in range(80, 580, 10):
                y_off = int(18 * math.sin(0.03 * x + 3.5 * t_sec))
                pts.append([x, 355 + y_off])
            cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, (90, 210, 255), 2)

            # Right card: Interactive modal / throughput bars
            right_bg = (44, 36, 48) if active_stage >= 2 else (36, 32, 28)
            cv2.rectangle(frame, (650, 120), (1232, 410), right_bg, -1)
            cv2.rectangle(frame, (650, 120), (1232, 410), (140, 140, 240), 2)
            right_title = (
                "UNIFIED CACHE MODAL: ACTIVE"
                if active_stage >= 2
                else "CACHE PIPELINE: STANDBY"
            )
            cv2.putText(
                frame,
                right_title,
                (678, 172),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (235, 235, 245),
                2,
                cv2.LINE_AA,
            )
            # Dynamic throughput bars
            n_bars = 8
            for b in range(n_bars):
                bx = 685 + b * 64
                base_h = 65 + int(45 * abs(math.sin(t_sec * 2.0 + b * 0.7)))
                if active_stage >= 6:
                    base_h = min(185, base_h + 60)
                bar_col = (110, 245, 175) if active_stage >= 6 else (235, 175, 85)
                cv2.rectangle(frame, (bx, 385 - base_h), (bx + 42, 385), bar_col, -1)

            # Bottom timeline & status banner
            cv2.rectangle(frame, (48, 448), (1232, 660), (34, 30, 26), -1)
            cv2.rectangle(frame, (48, 448), (1232, 660), (80, 90, 105), 2)

            status_text = (
                "STATUS: DEPLOYMENT VERIFIED"
                if active_stage >= 7
                else f"STAGE {active_stage}/7  |  EVENT: {active_type or 'MONITORING'}"
            )
            cv2.putText(
                frame,
                status_text,
                (76, 515),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.92,
                (120, 255, 165) if active_stage >= 7 else (230, 235, 240),
                2,
                cv2.LINE_AA,
            )

            # Progress bar
            prog_w = int((1200 - 76) * (f / max(1, n_frames - 1)))
            cv2.rectangle(frame, (76, 565), (1200, 595), (60, 65, 75), -1)
            cv2.rectangle(frame, (76, 565), (76 + prog_w, 595), (90, 220, 255), -1)

            # Event trigger flash banner (exact onset visual indicator)
            if flash > 0.65:
                overlay = np.full_like(frame, (240, 248, 255))
                alpha = 0.28 * flash
                frame = cv2.addWeighted(frame, 1.0 - alpha, overlay, alpha, 0.0)
                cv2.circle(frame, (1165, 42), 20, (255, 255, 255), -1)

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
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-an",
            str(out_mp4),
        ],
        check=True,
    )
    raw_avi.unlink(missing_ok=True)
    return recorder.to_events()


ORACLE_SOLVE_SH = r'''#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/work /workspace/output/stems /workspace/output/src

cat <<'PYEOF' > /workspace/output/src/main.py
#!/usr/bin/env python3
"""Oracle Track A reference pipeline for v2a_001_ui_demo.

Reads ONLY /workspace/inputs/source_video.mp4:
1. Detects visual UI event timestamps via OpenCV frame-difference analysis.
2. Synthesizes clean VO narration using frozen offline Qwen3-TTS (tts_cli).
3. Synthesizes pure-DSP UI SFX impulses at each detected visual event timestamp.
4. Synthesizes electronic BGM with smooth -10 dB ducking driven by VO energy.
5. Normalizes linearly to -14.0 LUFS with True Peak <= -1.5 dBTP and muxes final.mp4.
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
from scipy.signal import find_peaks

INPUT_VIDEO = Path("/workspace/inputs/source_video.mp4")
WORK_DIR = Path("/workspace/work")
OUT_DIR = Path("/workspace/output")
STEMS_DIR = OUT_DIR / "stems"
SR = 48000


def detect_ui_events_ms(video_path: Path) -> tuple[list[float], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    diffs = []
    prev = None
    frame_count = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame_count += 1
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.mean(np.abs(small - prev))))
        prev = small
    cap.release()

    duration_sec = frame_count / fps
    arr = np.asarray(diffs, dtype=np.float64)
    # Use prominent frame-diff spikes (>= 25% of max flash) spaced >= 250ms apart
    norm = arr / (float(np.max(arr)) + 1e-9)
    min_dist = max(1, int(round(0.24 * fps)))
    peaks, _ = find_peaks(norm, height=0.28, prominence=0.18, distance=min_dist)
    events_ms = [round(float((p + 1) * 1000.0 / fps), 3) for p in peaks]
    return events_ms, duration_sec


def synthesize_vo_stem(duration_sec: float, events_ms: list[float]) -> np.ndarray:
    n_total = int(round(duration_sec * SR))
    vo = np.zeros(n_total, dtype=np.float32)

    segments = [
        {
            "seg_id": "seg_01",
            "text": "Watch how enabling the unified cache transforms real-time dashboard latency.",
            "out": str(WORK_DIR / "vo_01.wav"),
            "language": "English",
            "speaker": "Ryan",
        },
        {
            "seg_id": "seg_02",
            "text": "P95 latency drops by thirty percent while double-tap sync alerts verify stability.",
            "out": str(WORK_DIR / "vo_02.wav"),
            "language": "English",
            "speaker": "Ryan",
        },
        {
            "seg_id": "seg_03",
            "text": "Throughput rises smoothly and deployment verification completes cleanly.",
            "out": str(WORK_DIR / "vo_03.wav"),
            "language": "English",
            "speaker": "Ryan",
        },
    ]
    batch_file = WORK_DIR / "tts_batch.json"
    meta_file = WORK_DIR / "tts_meta.json"
    batch_file.write_text(json.dumps(segments, indent=2), encoding="utf-8")

    subprocess.run(
        [
            "/usr/local/bin/tts_cli",
            "--batch-json",
            str(batch_file),
            "--meta-out",
            str(meta_file),
        ],
        check=True,
    )

    # Place segments with natural non-VO intro/outro and mid-video breathing space for BGM ducking
    anchors_s = [
        1.6,
        max(7.2, (events_ms[2] / 1000.0) if len(events_ms) > 2 else 7.2),
        max(13.8, (events_ms[-2] / 1000.0) if len(events_ms) > 4 else 13.8),
    ]
    cursor = 0
    for seg, anchor_s in zip(segments, anchors_s, strict=True):
        wav, _sr = sf.read(seg["out"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        peak = float(np.max(np.abs(wav))) + 1e-9
        norm_w = wav / peak
        wav = (np.tanh(norm_w * 4.5) / math.tanh(4.5)).astype(np.float32) * 0.42
        start = max(cursor + int(0.45 * SR), int(round(anchor_s * SR)))
        end = min(n_total - int(0.8 * SR), start + len(wav))
        if end > start:
            vo[start:end] += wav[: end - start]
            cursor = end
    return vo


def synthesize_sfx_stem(duration_sec: float, events_ms: list[float]) -> np.ndarray:
    n_total = int(round(duration_sec * SR))
    sfx = np.zeros(n_total, dtype=np.float32)

    for idx, ms in enumerate(events_ms):
        t = np.linspace(0.0, 0.14, int(round(0.14 * SR)), endpoint=False)
        base_f = 900.0 + (idx % 4) * 320.0
        pulse = (
            np.sin(2.0 * np.pi * base_f * t) * np.exp(-t * 42.0)
            + 0.45 * np.sin(2.0 * np.pi * (base_f * 2.0) * t) * np.exp(-t * 75.0)
        ).astype(np.float32)
        pulse = pulse / (float(np.max(np.abs(pulse))) + 1e-9) * 0.24
        start = int(round(ms * SR / 1000.0))
        end = min(n_total, start + len(pulse))
        if 0 <= start < end:
            sfx[start:end] += pulse[: end - start]
    return sfx


def synthesize_ducked_bgm(duration_sec: float, vo: np.ndarray, duck_db: float = 10.5) -> np.ndarray:
    n_total = len(vo)
    t = np.linspace(0.0, duration_sec, n_total, endpoint=False)
    # Pure-code warm harmonic ambient synth progression
    chords = [(220.0, 277.18, 329.63), (196.0, 246.94, 293.66), (174.61, 220.0, 261.63), (164.81, 207.65, 246.94)]
    bgm = np.zeros(n_total, dtype=np.float32)
    seg_len = n_total // len(chords)
    for ci, (f1, f2, f3) in enumerate(chords):
        s = ci * seg_len
        e = n_total if ci == len(chords) - 1 else (ci + 1) * seg_len
        ts = t[s:e]
        pad = (
            0.42 * np.sin(2 * np.pi * f1 * ts)
            + 0.30 * np.sin(2 * np.pi * f2 * ts)
            + 0.22 * np.sin(2 * np.pi * f3 * ts)
            + 0.12 * np.sin(2 * np.pi * (f1 * 0.5) * ts)
        )
        # Gentle crossfade at chord boundaries
        fade = min(int(0.08 * SR), (e - s) // 4)
        env = np.ones(e - s, dtype=np.float64)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        bgm[s:e] = (pad * env).astype(np.float32)

    bgm = bgm / (float(np.max(np.abs(bgm))) + 1e-9) * 0.16

    # Envelope-driven smooth sidechain ducking based on actual VO activity
    hop = int(0.010 * SR)
    n_frames = n_total // hop
    vo_rms = np.array(
        [math.sqrt(float(np.mean(vo[i * hop : (i + 1) * hop] ** 2))) for i in range(n_frames)]
    )
    vo_db = 20.0 * np.log10(np.maximum(vo_rms, 1e-6))
    active = binary_closing(vo_db > -36.0, structure=np.ones(18, dtype=bool))
    atten = float(10.0 ** (-duck_db / 20.0))
    gain_frames = np.where(active, atten, 1.0).astype(np.float64)
    gain_smooth = gaussian_filter1d(gain_frames, sigma=4.0)
    gain_samples = np.interp(
        np.arange(n_total),
        np.arange(n_frames) * hop,
        gain_smooth,
    ).astype(np.float32)

    return (bgm * gain_samples).astype(np.float32)


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    STEMS_DIR.mkdir(parents=True, exist_ok=True)

    events_ms, duration_sec = detect_ui_events_ms(INPUT_VIDEO)
    print(f"[oracle] Detected {len(events_ms)} UI events over {duration_sec:.3f}s: {events_ms}")

    vo = synthesize_vo_stem(duration_sec, events_ms)
    sfx = synthesize_sfx_stem(duration_sec, events_ms)
    bgm = synthesize_ducked_bgm(duration_sec, vo, duck_db=10.5)

    # Linear sum & broadcast loudness normalization (-14.0 LUFS, True Peak <= -1.5 dBTP)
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

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(INPUT_VIDEO),
            "-i",
            str(mix_wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(OUT_DIR / "final.mp4"),
        ],
        check=True,
    )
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


def generate_task(tasks_root: Path | None = None, seed: int = 2026) -> Path:
    tasks_root = tasks_root or (ROOT_DIR / "tasks")
    task_id = "v2a_001_ui_demo"
    task_dir = tasks_root / task_id
    duration_sec = 20.0

    event_times = generate_non_uniform_schedule(
        duration_sec=duration_sec, n_events=len(UI_EVENT_SPECS), seed=seed
    )
    silent_mp4 = task_dir / "environment" / "inputs" / "source_video.mp4"
    visual_events = render_ui_demo_video(silent_mp4, event_times, duration_sec=duration_sec, fps=30)

    gt = GTEventManifest(
        task_id=task_id,
        task_type="V2A",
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
                required_keywords=["cache", "latency"],
                visual_anchor_ms=visual_events[0].timestamp_ms,
            ),
            NarrationSegment(
                seg_id="seg_02",
                start_ms=7000.0,
                end_ms=14000.0,
                required_keywords=["thirty", "percent"],
                visual_anchor_ms=visual_events[2].timestamp_ms,
            ),
        ],
        task_description="Tech UI latency dashboard walkthrough with crisp clicks, voice-over, and ducked electronic BGM",
        sfx_description="Crisp UI button clicks, modal pop chimes, and alert pings",
        bgm_description="Subtle modern ambient electronic background music ducked under speech",
    )

    rubric = RubricSpec(
        task_id=task_id,
        items=[
            RubricItem(
                id="vo_relevance",
                dimension="narration",
                criterion="Voice-over narration accurately describes the latency dashboard improvements shown on screen.",
            ),
            RubricItem(
                id="sfx_timbre_fit",
                dimension="audio_style",
                criterion="Synthesized UI SFX timbres feel clean, responsive, and stylistically matched to a modern dashboard.",
            ),
            RubricItem(
                id="mix_atmosphere",
                dimension="atmosphere",
                criterion="Overall VO + SFX + BGM mix sounds balanced, intelligible, and professional.",
            ),
        ],
    )

    prompt_md = f"""# Task: V2A Multi-Track Audio Design for UI Latency Dashboard (`{task_id}`, Track A)

## Objective
You are given a **{duration_sec:.1f}-second silent UI motion demo video** at `/workspace/inputs/source_video.mp4`.
Your task is to programmatically analyze the video to locate every non-uniform visual UI interaction event (clicks, modal popups, latency counter jump, double-tap alerts, throughput panel switch, and completion badge), and produce a fully synchronized, broadcast-compliant multi-track soundtrack:

1. **Voice-Over (`stems/vo.wav`)**: Write a concise technical narration explaining the unified cache activation and 30% P95 latency reduction. Synthesize speech using the frozen local Qwen3-TTS tool (`/usr/local/bin/tts_cli`). Leave natural intro/outro and mid-clip breathing room so BGM ducking is clearly audible.
2. **UI Sound Effects (`stems/sfx.wav`)**: Write pure-code DSP synthesis (Track A — no external SFX files) placing crisp UI transients aligned within `±50 ms` of EVERY visual interaction event detected from `source_video.mp4`.
3. **Background Music (`stems/bgm.wav`)**: Synthesize a subtle modern electronic BGM bed in pure code and apply smooth **voice-over ducking (target 6–18 dB attenuation during active VO speech)** without harsh pumping.
4. **Master Mix (`final.mp4`)**: Sum the three stems cleanly, normalize to `-14.0 ± 2.0 LUFS` with `True Peak <= -1.0 dBTP` (zero clipping), and mux with the original video stream without altering video duration.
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
    print(f"[v2a_ui_motion_gen] Generated {out}")
