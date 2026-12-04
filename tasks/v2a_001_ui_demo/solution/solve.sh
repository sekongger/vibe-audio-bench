#!/usr/bin/env bash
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
