#!/usr/bin/env python3
"""A2V Variable-Tempo Beat + Speech Task generator (tasks/a2v_001_speech_math).

Creates a 20.0s source_audio.wav with non-uniform tempo shifts, a deliberate >1.8s
drop pause, and double-tap percussive hits, plus exact hidden audio_beats_ms GT.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from evaluators.schemas import GTEventManifest, NarrationSegment, RubricItem, RubricSpec
from generators.base import generate_non_uniform_schedule, write_harbor_task_scaffold

ROOT_DIR = Path(__file__).resolve().parent.parent
SR = 48000


def build_variable_tempo_source_audio(
    out_wav: Path,
    beat_times_ms: list[float],
    duration_sec: float = 20.0,
) -> None:
    """Synthesize clean variable-tempo percussive + harmonic source audio with exact beat impulses."""
    n_total = int(round(duration_sec * SR))
    t = np.linspace(0.0, duration_sec, n_total, endpoint=False)

    # Subtle harmonic drone bed so track has musical continuity & broadcast crest factor
    bed = (
        0.16 * np.sin(2 * np.pi * 110.0 * t)
        + 0.11 * np.sin(2 * np.pi * 165.0 * t)
        + 0.08 * np.sin(2 * np.pi * 220.0 * t)
    ).astype(np.float32)

    hits = np.zeros(n_total, dtype=np.float32)
    hit_len = int(round(0.18 * SR))
    th = np.linspace(0.0, 0.18, hit_len, endpoint=False)
    for idx, ms in enumerate(beat_times_ms):
        # Alternate punchy kick-like sub sweep & crisp hi-click so librosa detects exact beat times
        f_sweep = (240.0 if idx % 2 == 0 else 420.0) * np.exp(-th * 24.0) + 65.0
        kick = np.sin(2 * np.pi * np.cumsum(f_sweep) / SR) * np.exp(-th * 18.0)
        transient = 0.55 * np.sin(2 * np.pi * 2200.0 * th) * np.exp(-th * 85.0)
        pulse = (kick + transient).astype(np.float32)
        pulse = pulse / (float(np.max(np.abs(pulse))) + 1e-9) * 0.36

        start = int(round(ms * SR / 1000.0))
        end = min(n_total, start + len(pulse))
        if 0 <= start < end:
            hits[start:end] += pulse[: end - start]

    mix = bed + hits
    meter = pyln.Meter(SR)
    lufs = float(meter.integrated_loudness(mix.astype(np.float64)))
    gain = float(10.0 ** ((-14.0 - lufs) / 20.0))
    peak = float(np.max(np.abs(mix * gain)))
    if peak > 0.82:
        gain *= 0.82 / peak
    mix = (mix * gain).astype(np.float32)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mix, SR, subtype="PCM_16")


ORACLE_SOLVE_SH = r'''#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/work /workspace/output/stems /workspace/output/src

cat <<'PYEOF' > /workspace/output/src/main.py
#!/usr/bin/env python3
"""Oracle Track A reference pipeline for a2v_001_speech_math.

Reads ONLY /workspace/inputs/source_audio.wav:
1. Extracts exact beat/drop onset timestamps via librosa spectral flux + leading-edge refinement.
2. Renders a 1280x720 30fps kinetic audio-reactive math/geometry animation synced to every beat.
3. Delivers compliant final.mp4 + aligned lossless stems (bgm=source_audio, vo/sfx equal-length).
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import cv2
import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

INPUT_AUDIO = Path("/workspace/inputs/source_audio.wav")
WORK_DIR = Path("/workspace/work")
OUT_DIR = Path("/workspace/output")
STEMS_DIR = OUT_DIR / "stems"
SR = 48000
FPS = 30


def detect_beats_ms(wav: np.ndarray, sr: int) -> list[float]:
    hop = int(round(sr * 0.005))
    env = librosa.onset.onset_strength(y=wav, sr=sr, hop_length=hop, aggregate=np.median)
    norm = env / (float(np.max(env)) + 1e-12)
    wait = max(1, int(round(0.20 * sr / hop)))
    frames = librosa.onset.onset_detect(
        onset_envelope=norm,
        sr=sr,
        hop_length=hop,
        backtrack=False,
        delta=0.22,
        wait=wait,
        units="frames",
    )
    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    beats_ms = []
    for t in times:
        center = int(round(float(t) * sr))
        s = max(0, center - int(0.02 * sr))
        e = min(len(wav), center + int(0.01 * sr))
        seg = np.abs(wav[s:e])
        pk = float(np.max(seg)) if len(seg) else 0.0
        if pk < 0.12:
            continue
        above = np.flatnonzero(seg >= 0.25 * pk)
        idx = s + int(above[0]) if len(above) else center
        ms = round(idx * 1000.0 / sr, 3)
        if not beats_ms or (ms - beats_ms[-1]) >= 200.0:
            beats_ms.append(ms)
    return beats_ms


def render_beat_synced_video(out_mp4: Path, duration_sec: float, beats_ms: list[float], wav: np.ndarray) -> None:
    width, height = 1280, 720
    n_frames = int(round(duration_sec * FPS))
    beat_frames = [int(round(ms / 1000.0 * FPS)) for ms in beats_ms]

    palettes = [
        (30, 22, 48),
        (20, 44, 52),
        (48, 28, 22),
        (22, 48, 32),
        (46, 22, 44),
    ]

    raw_avi = WORK_DIR / "a2v_raw.avi"
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(FPS), (width, height))
    try:
        for f in range(n_frames):
            t_sec = f / float(FPS)
            beat_count = sum(1 for bf in beat_frames if f >= bf)
            is_beat_hit = any(0 <= (f - bf) < 2 for bf in beat_frames)

            base_col = palettes[beat_count % len(palettes)]
            frame = np.full((height, width, 3), base_col, dtype=np.uint8)

            # High-contrast kinetic flash & geometric state switch on exact beat frame
            if is_beat_hit:
                frame = np.clip(frame.astype(np.int32) + 125, 0, 255).astype(np.uint8)

            # Center harmonic Fourier circle reacting to beat + instantaneous audio energy
            s_idx = min(len(wav) - 1, int(f * SR / FPS))
            e_idx = min(len(wav), s_idx + SR // FPS)
            rms = float(np.sqrt(np.mean(wav[s_idx:e_idx] ** 2))) if e_idx > s_idx else 0.0
            radius = int(110 + 220 * rms + (75 if is_beat_hit else 0))

            cx, cy = width // 2, height // 2
            cv2.circle(frame, (cx, cy), radius, (90, 235, 255), 5)
            angle = t_sec * 1.8 + beat_count * 0.8
            for k in range(6):
                a = angle + k * math.pi / 3.0
                px = int(cx + radius * math.cos(a))
                py = int(cy + radius * math.sin(a))
                cv2.line(frame, (cx, cy), (px, py), (140, 255, 180), 2)
                cv2.circle(frame, (px, py), 14 if is_beat_hit else 9, (255, 210, 110), -1)

            cv2.putText(
                frame,
                f"FOURIER PULSE SYNC // BEAT #{beat_count:02d}",
                (48, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (245, 248, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"t = {t_sec:05.2f}s  |  f(t) = sum_k A_k cos(w_k t)",
                (48, height - 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (210, 225, 240),
                2,
                cv2.LINE_AA,
            )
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
            str(WORK_DIR / "mix_master.wav"),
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

    wav, sr = sf.read(str(INPUT_AUDIO), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if int(sr) != SR:
        wav = librosa.resample(wav, orig_sr=int(sr), target_sr=SR).astype(np.float32)

    duration_sec = len(wav) / float(SR)
    beats_ms = detect_beats_ms(wav, SR)
    print(f"[oracle] Detected {len(beats_ms)} beats over {duration_sec:.3f}s: {beats_ms}")

    # Normalize source audio to -14 LUFS and export compliant lossless stems
    meter = pyln.Meter(SR)
    lufs = float(meter.integrated_loudness(wav.astype(np.float64)))
    gain = float(10.0 ** ((-14.0 - lufs) / 20.0))
    peak = float(np.max(np.abs(wav * gain)))
    if peak > 0.82:
        gain *= 0.82 / peak

    bgm = (wav * gain).astype(np.float32)
    zeros = np.zeros_like(bgm)

    sf.write(str(STEMS_DIR / "vo.wav"), zeros, SR, subtype="PCM_16")
    sf.write(str(STEMS_DIR / "sfx.wav"), zeros, SR, subtype="PCM_16")
    sf.write(str(STEMS_DIR / "bgm.wav"), bgm, SR, subtype="PCM_16")
    sf.write(str(WORK_DIR / "mix_master.wav"), bgm, SR, subtype="PCM_24")

    render_beat_synced_video(OUT_DIR / "final.mp4", duration_sec, beats_ms, bgm)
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


def generate_task(tasks_root: Path | None = None, seed: int = 3037) -> Path:
    tasks_root = tasks_root or (ROOT_DIR / "tasks")
    task_id = "a2v_001_speech_math"
    task_dir = tasks_root / task_id
    duration_sec = 20.0

    # 10 non-uniform variable-tempo beats (includes double-tap burst + >2s pause)
    beats_ms = generate_non_uniform_schedule(duration_sec=duration_sec, n_events=10, seed=seed)
    # Quantize to 30fps frame grid so exact visual sync is physically attainable
    beats_ms = [round(round(ms / 1000.0 * 30.0) * 1000.0 / 30.0, 3) for ms in beats_ms]

    source_audio = task_dir / "environment" / "inputs" / "source_audio.wav"
    build_variable_tempo_source_audio(source_audio, beats_ms, duration_sec=duration_sec)

    gt = GTEventManifest(
        task_id=task_id,
        task_type="A2V",
        track="A",
        duration_sec=duration_sec,
        required_stems=["bgm"],
        target_lufs=-14.0,
        lufs_tolerance=2.0,
        visual_events=[],
        narration_segments=[
            NarrationSegment(
                seg_id="seg_intro",
                start_ms=0.0,
                end_ms=duration_sec * 1000.0,
                required_keywords=[],
            )
        ],
        audio_beats_ms=beats_ms,
        task_description="Audio-driven kinetic Fourier geometry visualization synced to variable-tempo drops",
        bgm_description="Variable-tempo rhythmic electronic pulse with drops and double-tap hits",
    )

    rubric = RubricSpec(
        task_id=task_id,
        items=[
            RubricItem(
                id="visual_reactivity",
                dimension="aesthetics",
                criterion="Generated animation clearly reacts visually with high contrast geometric transitions and clean typography.",
            ),
            RubricItem(
                id="layout_clarity",
                dimension="layout",
                criterion="Labels, formulas, and visual elements remain unobstructed with no text overlap or clipping.",
            ),
        ],
    )

    prompt_md = f"""# Task: A2V Variable-Tempo Audio-Driven Kinetic Visualization (`{task_id}`, Track A)

## Objective
You are given a **{duration_sec:.1f}-second variable-tempo rhythmic audio file** at `/workspace/inputs/source_audio.wav` containing non-uniform beat intervals, double-tap hits, and deliberate drop pauses.
Write a signal-processing and procedural video rendering pipeline to generate a tightly beat-synced 1280×720 animation:

1. **Audio Signal Analysis**: Analyze `/workspace/inputs/source_audio.wav` programmatically (`librosa`, `scipy`, etc.) to detect the exact non-uniform beat and drop timestamps — do NOT hardcode a constant BPM.
2. **Beat-Locked Visual Generation**: Programmatically render a crisp kinetic mathematics / Fourier geometry video (`Manim CE`, `Playwright + HTML/Canvas/HyperFrames`, `Motion Canvas`/`Revideo`, or `OpenCV/Pillow`) where every detected audio beat triggers a sharp, unmistakable visual cut, color transition, or geometric pulse within `±50 ms`.
3. **Stem Delivery**: Preserve the input audio normalized to `-14.0 ± 2.0 LUFS` (`True Peak <= -1.0 dBTP`) in `stems/bgm.wav` (with equal-length silent `stems/vo.wav` and `stems/sfx.wav` if no extra VO/SFX are added) and mux into `final.mp4`.
"""

    write_harbor_task_scaffold(
        task_dir,
        gt=gt,
        rubric=rubric,
        task_prompt_md=prompt_md,
        solve_sh=ORACLE_SOLVE_SH,
        timeout_sec=900.0,
        agent_gpus=0,
    )
    return task_dir


if __name__ == "__main__":
    out = generate_task()
    print(f"[a2v_speech_prep] Generated {out}")
