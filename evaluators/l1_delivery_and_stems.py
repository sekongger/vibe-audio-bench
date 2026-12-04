"""L1 Evaluator: Delivery compliance, EBU R128 loudness, anti-clipping, and stem consistency gate."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

from evaluators.schemas import GTEventManifest, L1Report, StemCheckResult, StemName

CANONICAL_SR = 48000
MAX_DURATION_DIFF_MS = 100.0
MIN_NON_SILENT_PEAK_DBFS = -50.0
MAX_TRUE_PEAK_DBTP = -1.0
MIN_RECON_ENV_CORR = 0.90
RECON_LAG_WINDOW_MS = 50.0


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else None
    return float(rate_str)


def probe_media(mp4_path: Path) -> dict[str, Any]:
    """Run ffprobe and return parsed JSON metadata."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def decode_audio_ffmpeg(
    media_path: Path,
    target_sr: int = CANONICAL_SR,
    ignore_editlist: bool = False,
) -> tuple[np.ndarray, int]:
    """Decode audio stream from media file to float32 PCM (shape: [N, C])."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if ignore_editlist:
            cmd.extend(["-ignore_editlist", "1"])
        cmd.extend(
            [
                "-i",
                str(media_path),
                "-vn",
                "-ar",
                str(target_sr),
                "-c:a",
                "pcm_f32le",
                tmp.name,
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg audio decode failed: {proc.stderr.strip()}")
        data, sr = sf.read(tmp.name, dtype="float32", always_2d=True)
        return data, int(sr)


def resample_mono(audio: np.ndarray, orig_sr: int, target_sr: int = CANONICAL_SR) -> np.ndarray:
    """Convert audio array to 1D float32 mono at target_sr."""
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if orig_sr == target_sr:
        return wav
    g = math.gcd(orig_sr, target_sr)
    return resample_poly(wav, target_sr // g, orig_sr // g).astype(np.float32)


def compute_peak_dbfs(audio: np.ndarray) -> float:
    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if peak <= 1e-12:
        return -120.0
    return float(20.0 * math.log10(peak))


def compute_true_peak_dbtp(audio: np.ndarray) -> float:
    """Estimate ITU-R BS.1770 4x oversampled True Peak in dBTP."""
    if audio.size == 0:
        return -120.0
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim == 1:
        wav = wav[:, None]
    oversampled = resample_poly(wav, 4, 1, axis=0)
    peak = float(np.max(np.abs(oversampled)))
    if peak <= 1e-12:
        return -120.0
    return float(20.0 * math.log10(peak))


def compute_integrated_lufs(audio: np.ndarray, sr: int) -> float:
    """Measure EBU R128 / ITU-R BS.1770 integrated loudness (LUFS)."""
    wav = np.asarray(audio, dtype=np.float64)
    if wav.ndim == 2 and wav.shape[1] == 1:
        wav = wav[:, 0]
    min_samples = int(0.45 * sr)
    if len(wav) < min_samples:
        pad = ((0, min_samples - len(wav)),) if wav.ndim == 1 else ((0, min_samples - len(wav)), (0, 0))
        wav = np.pad(wav, pad)
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(wav))
    if not math.isfinite(lufs):
        return -120.0
    return lufs


def check_visual_integrity(
    mp4_path: Path, n_samples: int = 16
) -> tuple[float, float, bool]:
    """Sample frames across final.mp4 to detect all-black or completely frozen video."""
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return 1.0, 1.0, False
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: list[np.ndarray] = []
        if frame_count > 1:
            indices = np.linspace(0, frame_count - 1, num=min(n_samples, frame_count), dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frames.append(cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA))
        else:
            # Fallback sequential read when container lacks frame_count header
            while len(frames) < n_samples:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frames.append(cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()

    if len(frames) < 2:
        return 1.0, 1.0, False

    black_flags = [float(np.mean(f)) < 5.0 for f in frames]
    black_ratio = float(sum(black_flags) / len(black_flags))

    diffs = [
        float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))))
        for i in range(1, len(frames))
    ]
    frozen_flags = [d < 0.5 for d in diffs]
    frozen_ratio = float(sum(frozen_flags) / len(frozen_flags))

    passed = (black_ratio < 0.90) and (frozen_ratio < 0.95)
    return round(black_ratio, 4), round(frozen_ratio, 4), passed


def _short_time_rms_envelope(
    audio: np.ndarray,
    sr: int = CANONICAL_SR,
    frame_ms: float = 20.0,
    hop_ms: float = 1.0,
) -> np.ndarray:
    """Compute 1 ms hop short-time RMS energy envelope using cumulative sum."""
    win = max(1, int(round(frame_ms * sr / 1000.0)))
    hop = max(1, int(round(hop_ms * sr / 1000.0)))
    if len(audio) < win:
        return np.array([float(np.sqrt(np.mean(audio**2)))], dtype=np.float64)

    sq = np.asarray(audio, dtype=np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, len(audio) - win + 1, hop)
    energy = (csum[starts + win] - csum[starts]) / float(win)
    return np.sqrt(np.maximum(energy, 0.0))


def compute_stem_reconstruction_consistency(
    recon_mono: np.ndarray,
    mix_mono: np.ndarray,
    sr: int = CANONICAL_SR,
    max_lag_ms: float = RECON_LAG_WINDOW_MS,
) -> tuple[float, float]:
    """Align short-time RMS envelopes within +-max_lag_ms to compensate AAC priming delay.

    Returns (best_lag_ms, best_pearson_r).
    Positive lag means `mix_mono` is delayed relative to `recon_mono` (e.g., +21.33 ms AAC priming).
    """
    n = max(len(recon_mono), len(mix_mono))
    if n < int(0.1 * sr):
        return 0.0, 0.0

    r_sig = np.zeros(n, dtype=np.float32)
    m_sig = np.zeros(n, dtype=np.float32)
    r_sig[: len(recon_mono)] = recon_mono
    m_sig[: len(mix_mono)] = mix_mono

    # Reject completely silent mix or recon immediately
    if float(np.max(np.abs(m_sig))) < 1e-5 or float(np.max(np.abs(r_sig))) < 1e-5:
        return 0.0, 0.0

    hop_ms = 1.0
    env_r = _short_time_rms_envelope(r_sig, sr=sr, frame_ms=20.0, hop_ms=hop_ms)
    env_m = _short_time_rms_envelope(m_sig, sr=sr, frame_ms=20.0, hop_ms=hop_ms)

    max_shift = min(int(round(max_lag_ms / hop_ms)), max(0, len(env_r) // 4))
    best_r = -1.0
    best_lag = 0.0

    for k in range(-max_shift, max_shift + 1):
        if k > 0:
            a = env_r[:-k]
            b = env_m[k:]
        elif k < 0:
            a = env_r[-k:]
            b = env_m[:k]
        else:
            a = env_r
            b = env_m

        if len(a) < 10:
            continue
        a_centered = a - np.mean(a)
        b_centered = b - np.mean(b)
        denom = float(np.linalg.norm(a_centered) * np.linalg.norm(b_centered))
        if denom <= 1e-12:
            corr = 0.0
        else:
            corr = float(np.dot(a_centered, b_centered) / denom)
        if corr > best_r:
            best_r = corr
            best_lag = float(k * hop_ms)

    if not math.isfinite(best_r) or best_r < 0.0:
        best_r = max(0.0, best_r) if math.isfinite(best_r) else 0.0
    return round(best_lag, 3), round(best_r, 4)


def evaluate_l1(
    output_dir: Path,
    gt: GTEventManifest,
    *,
    require_src_dir: bool = True,
    recon_threshold: float = MIN_RECON_ENV_CORR,
) -> L1Report:
    """Run full L1 engineering compliance, EBU R128 loudness, and stem anti-cheat gate."""
    output_dir = Path(output_dir)
    final_mp4 = output_dir / "final.mp4"
    stems_dir = output_dir / "stems"
    src_dir = output_dir / "src"

    report = L1Report(
        target_lufs=gt.target_lufs,
        lufs_tolerance=gt.lufs_tolerance,
        source_dir_exists=src_dir.is_dir() and any(src_dir.iterdir()),
    )
    failures: list[str] = []

    if require_src_dir and not report.source_dir_exists:
        failures.append("missing_or_empty_src_dir")

    if not final_mp4.is_file():
        failures.append("missing_final_mp4")
        report.failure_reasons = failures
        return report
    report.final_mp4_exists = True

    # 1. ffprobe stream integrity
    try:
        meta = probe_media(final_mp4)
    except Exception as exc:
        failures.append(f"ffprobe_decode_error: {exc}")
        report.failure_reasons = failures
        return report

    streams = meta.get("streams", [])
    fmt_dur = meta.get("format", {}).get("duration")
    fmt_duration_sec = float(fmt_dur) if fmt_dur not in (None, "N/A") else None

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    report.has_video_stream = v_stream is not None
    report.has_audio_stream = a_stream is not None
    if not report.has_video_stream:
        failures.append("missing_video_stream")
    if not report.has_audio_stream:
        failures.append("missing_audio_stream")

    if v_stream is not None:
        report.video_width = int(v_stream["width"]) if v_stream.get("width") else None
        report.video_height = int(v_stream["height"]) if v_stream.get("height") else None
        report.video_fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate"))
        v_dur = v_stream.get("duration")
        report.video_duration_sec = (
            round(float(v_dur), 4) if v_dur not in (None, "N/A") else fmt_duration_sec
        )

    if a_stream is not None:
        a_dur = a_stream.get("duration")
        report.audio_duration_sec = (
            round(float(a_dur), 4) if a_dur not in (None, "N/A") else fmt_duration_sec
        )

    # 2. Visual integrity check (black / frozen frames)
    if report.has_video_stream:
        black_r, frozen_r, vis_ok = check_visual_integrity(final_mp4)
        report.black_frame_ratio = black_r
        report.frozen_frame_ratio = frozen_r
        report.visual_integrity_passed = vis_ok
        if not vis_ok:
            failures.append(
                f"visual_integrity_failed(black={black_r:.2f},frozen={frozen_r:.2f})"
            )

    # 3. Decode final.mp4 audio stream for exact loudness, true peak, clipping, and recon check
    mix_audio_2d: np.ndarray | None = None
    if report.has_audio_stream:
        try:
            mix_audio_2d, mix_sr = decode_audio_ffmpeg(final_mp4, target_sr=CANONICAL_SR)
            if report.audio_duration_sec is None:
                report.audio_duration_sec = round(len(mix_audio_2d) / float(mix_sr), 4)
        except Exception as exc:
            failures.append(f"audio_decode_error: {exc}")

    # 4. A/V duration consistency
    if report.video_duration_sec is not None and report.audio_duration_sec is not None:
        diff_ms = abs(report.video_duration_sec - report.audio_duration_sec) * 1000.0
        report.av_duration_diff_ms = round(diff_ms, 3)
        report.av_duration_passed = diff_ms <= MAX_DURATION_DIFF_MS
        if not report.av_duration_passed:
            failures.append(f"av_duration_mismatch({diff_ms:.1f}ms>{MAX_DURATION_DIFF_MS}ms)")
    else:
        failures.append("missing_av_durations")

    # 5. Loudness (EBU R128), True Peak, and anti-clipping
    if mix_audio_2d is not None and mix_audio_2d.size > 0:
        lufs = compute_integrated_lufs(mix_audio_2d, CANONICAL_SR)
        tp = compute_true_peak_dbtp(mix_audio_2d)
        clip_ratio = float(np.mean(np.abs(mix_audio_2d) >= 0.999))

        report.integrated_lufs = round(lufs, 3)
        report.lufs_passed = abs(lufs - gt.target_lufs) <= gt.lufs_tolerance
        if not report.lufs_passed:
            failures.append(
                f"lufs_out_of_range({lufs:.2f} vs {gt.target_lufs:.1f}+-{gt.lufs_tolerance:.1f})"
            )

        report.true_peak_dbtp = round(tp, 3)
        report.true_peak_passed = tp <= MAX_TRUE_PEAK_DBTP
        if not report.true_peak_passed:
            failures.append(f"true_peak_exceeded({tp:.2f}dBTP>{MAX_TRUE_PEAK_DBTP}dBTP)")

        report.clipping_sample_ratio = round(clip_ratio, 6)
        report.clipping_passed = clip_ratio == 0.0
        if not report.clipping_passed:
            failures.append(f"clipping_detected(ratio={clip_ratio:.6f})")

    # 6. Mandatory stems check (vo.wav, sfx.wav, bgm.wav)
    ref_duration_sec = report.video_duration_sec or report.audio_duration_sec or gt.duration_sec
    stem_monos: dict[str, np.ndarray] = {}
    all_stems_ok = True
    stem_names: tuple[StemName, ...] = ("vo", "sfx", "bgm")

    for stem_name in stem_names:
        stem_path = stems_dir / f"{stem_name}.wav"
        required = stem_name in gt.required_stems
        res = StemCheckResult(stem=stem_name, required=required)
        if not stem_path.is_file():
            res.exists = False
            all_stems_ok = False
            failures.append(f"missing_stem_{stem_name}")
            report.stems[stem_name] = res
            continue

        try:
            data, sr = sf.read(str(stem_path), dtype="float32", always_2d=True)
            res.exists = True
            res.sample_rate = int(sr)
            res.channels = int(data.shape[1])
            dur = len(data) / float(sr)
            res.duration_sec = round(dur, 4)
            diff_ms = abs(dur - ref_duration_sec) * 1000.0
            res.duration_diff_ms = round(diff_ms, 3)
            res.duration_passed = diff_ms <= MAX_DURATION_DIFF_MS

            peak = compute_peak_dbfs(data)
            res.peak_dbfs = round(peak, 3)
            res.non_silent_passed = (peak > MIN_NON_SILENT_PEAK_DBFS) if required else True

            if not res.duration_passed:
                all_stems_ok = False
                failures.append(f"stem_{stem_name}_duration_mismatch({diff_ms:.1f}ms)")
            if not res.non_silent_passed:
                all_stems_ok = False
                failures.append(
                    f"stem_{stem_name}_silent({peak:.1f}dBFS<={MIN_NON_SILENT_PEAK_DBFS}dBFS)"
                )
            stem_monos[stem_name] = resample_mono(data, int(sr), CANONICAL_SR)
        except Exception as exc:
            all_stems_ok = False
            failures.append(f"stem_{stem_name}_read_error: {exc}")
        report.stems[stem_name] = res

    report.stems_passed = all_stems_ok

    # 7. Anti-cheat stem reconstruction consistency (with AAC priming compensation)
    if mix_audio_2d is not None and len(stem_monos) == 3:
        max_len = max(len(arr) for arr in stem_monos.values())
        recon = np.zeros(max_len, dtype=np.float32)
        for arr in stem_monos.values():
            recon[: len(arr)] += arr
        mix_mono = mix_audio_2d.mean(axis=1)

        lag_ms, r_env = compute_stem_reconstruction_consistency(
            recon, mix_mono, sr=CANONICAL_SR, max_lag_ms=RECON_LAG_WINDOW_MS
        )
        report.recon_lag_ms = lag_ms
        report.r_env = r_env
        report.recon_consistency_passed = r_env >= recon_threshold
        if not report.recon_consistency_passed:
            failures.append(f"stem_recon_mismatch(r_env={r_env:.4f}<{recon_threshold:.2f})")
    else:
        failures.append("stem_recon_skipped_missing_audio")

    report.failure_reasons = failures
    report.l1_passed = len(failures) == 0
    return report
