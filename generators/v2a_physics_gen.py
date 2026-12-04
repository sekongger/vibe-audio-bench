#!/usr/bin/env python3
"""Dual-emission V2A 2D Elastic Physics Collision generator (reusable template)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from evaluators.schemas import VisualEvent
from generators.base import EventRecorder


def render_physics_collision_video(
    out_mp4: Path,
    duration_sec: float = 18.0,
    fps: int = 30,
    seed: int = 101,
) -> list[VisualEvent]:
    """Simulate elastic wall/puck impacts and emit silent MP4 + exact millisecond collision events."""
    rng = np.random.default_rng(seed)
    width, height = 1280, 720
    radius = 34.0
    n_frames = int(round(duration_sec * fps))
    recorder = EventRecorder()

    pos = np.array([260.0, 240.0], dtype=np.float64)
    vel = np.array([rng.uniform(410.0, 520.0), rng.uniform(290.0, 420.0)], dtype=np.float64)
    dt = 1.0 / float(fps)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_avi = out_mp4.with_suffix(".tmp.avi")
    writer = cv2.VideoWriter(
        str(raw_avi),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (width, height),
    )

    last_impact_ms = -500.0
    try:
        for f in range(n_frames):
            t_ms = f * 1000.0 / float(fps)
            pos += vel * dt
            impact = False
            wall = ""

            if pos[0] - radius <= 60.0:
                pos[0] = 60.0 + radius
                vel[0] = abs(vel[0]) * rng.uniform(0.94, 1.05)
                impact, wall = True, "left_wall"
            elif pos[0] + radius >= width - 60.0:
                pos[0] = width - 60.0 - radius
                vel[0] = -abs(vel[0]) * rng.uniform(0.94, 1.05)
                impact, wall = True, "right_wall"

            if pos[1] - radius <= 60.0:
                pos[1] = 60.0 + radius
                vel[1] = abs(vel[1]) * rng.uniform(0.94, 1.05)
                impact, wall = True, "top_wall"
            elif pos[1] + radius >= height - 60.0:
                pos[1] = height - 60.0 - radius
                vel[1] = -abs(vel[1]) * rng.uniform(0.94, 1.05)
                impact, wall = True, "bottom_wall"

            if impact and (t_ms - last_impact_ms) >= 220.0:
                recorder.log(t_ms, "elastic_impact", f"Puck hits {wall}", tolerance_ms=50.0)
                last_impact_ms = t_ms

            frame = np.full((height, width, 3), (20, 24, 32), dtype=np.uint8)
            border_col = (255, 220, 120) if impact else (90, 140, 210)
            cv2.rectangle(frame, (60, 60), (width - 60, height - 60), border_col, 6 if impact else 3)
            cv2.circle(
                frame,
                (int(round(pos[0])), int(round(pos[1]))),
                int(radius),
                (110, 255, 195) if impact else (90, 200, 255),
                -1,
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
