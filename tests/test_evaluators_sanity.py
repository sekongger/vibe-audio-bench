"""Controlled-distortion sanity & anti-cheat regression tests for AV-CodeBench evaluators.

Must pass 100% before running any real Coding Agent (DESIGN.md §7):
  1. test_perfect_sync
  2. test_aac_priming_compensation
  3. test_time_shift_monotonicity
  4. test_fake_stems_cheat
  5. test_bgm_masking_vo
  6. test_clipping_and_loudness
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf

from evaluators.l1_delivery_and_stems import CANONICAL_SR, evaluate_l1
from evaluators.l2_signal_sync import evaluate_l2
from evaluators.schemas import GTEventManifest, NarrationSegment, VisualEvent

ROOT_DIR = Path(__file__).resolve().parent.parent
SPEECH_FIXTURE_PATH = ROOT_DIR / "cache" / "fixtures" / "clean_vo_speech.wav"
SPEECH_REFERENCE_TEXT = (
    "Latency dropped by thirty percent after enabling the unified caching pipeline."
)


def _render_animated_silent_video(video_path: Path, duration_sec: float = 6.0, fps: int = 30) -> None:
    """Create a lightweight non-black, non-frozen synthetic animated video."""
    width, height = 320, 180
    n_frames = int(round(duration_sec * fps))
    raw_avi = video_path.with_suffix(".avi")
    writer = cv2.VideoWriter(
        str(raw_avi),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (width, height),
    )
    try:
        for i in range(n_frames):
            t = i / float(fps)
            frame = np.full((height, width, 3), (24, 30, 44), dtype=np.uint8)
            x = int(20 + (width - 60) * (i / max(1, n_frames - 1)))
            y = int(height // 2 + 35 * math.sin(2.0 * math.pi * 0.8 * t))
            cv2.circle(frame, (x, y), 18, (80, 210, 255), -1)
            cv2.rectangle(frame, (15, height - 28), (15 + x, height - 14), (90, 255, 160), -1)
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
            "-an",
            str(video_path),
        ],
        check=True,
    )
    raw_avi.unlink(missing_ok=True)


def _load_or_synthesize_vo(duration_sec: float = 6.0, sr: int = CANONICAL_SR) -> tuple[np.ndarray, float, float]:
    """Load real Qwen3-TTS cached speech fixture placed at [1.0s, ...], returning (vo, start_s, end_s)."""
    n_total = int(round(duration_sec * sr))
    vo = np.zeros(n_total, dtype=np.float32)

    if SPEECH_FIXTURE_PATH.is_file():
        speech, s_sr = sf.read(str(SPEECH_FIXTURE_PATH), dtype="float32")
        if speech.ndim > 1:
            speech = speech.mean(axis=-1)
        if int(s_sr) != sr:
            from scipy.signal import resample_poly

            g = math.gcd(int(s_sr), sr)
            speech = resample_poly(speech, sr // g, int(s_sr) // g).astype(np.float32)
        start_s = 1.0
        start_idx = int(round(start_s * sr))
        max_len = min(len(speech), n_total - start_idx - int(0.6 * sr))
        speech = speech[:max_len]
        peak = float(np.max(np.abs(speech))) + 1e-12
        # Broadcast vocal soft-compression to tame speech plosive crest factor for -14 LUFS mastering
        norm_sp = speech / peak
        comp_sp = (np.tanh(norm_sp * 4.5) / math.tanh(4.5)).astype(np.float32)
        vo[start_idx : start_idx + len(comp_sp)] = comp_sp * 0.42
        end_s = start_s + len(comp_sp) / float(sr)
        return vo, start_s, end_s

    # Fallback deterministic formant-like speech burst if Qwen3-TTS fixture has not been cached yet
    start_s, end_s = 1.0, 4.0
    t = np.linspace(0.0, end_s - start_s, int(round((end_s - start_s) * sr)), endpoint=False)
    syllable_env = 0.5 * (1.0 + np.sin(2 * np.pi * 4.0 * t)) ** 2
    carrier = (
        0.5 * np.sin(2 * np.pi * 180 * t)
        + 0.35 * np.sin(2 * np.pi * 540 * t)
        + 0.25 * np.sin(2 * np.pi * 1260 * t)
    )
    seg = (carrier * syllable_env).astype(np.float32)
    seg = seg / (float(np.max(np.abs(seg))) + 1e-12) * 0.35
    start_idx = int(round(start_s * sr))
    vo[start_idx : start_idx + len(seg)] = seg
    return vo, start_s, end_s


def _make_sfx_stem(
    onset_times_ms: list[float],
    duration_sec: float = 6.0,
    sr: int = CANONICAL_SR,
) -> np.ndarray:
    """Synthesize sharp, clean transient impulses at exact millisecond locations."""
    n_total = int(round(duration_sec * sr))
    sfx = np.zeros(n_total, dtype=np.float32)
    pulse_len = int(round(0.09 * sr))
    t = np.linspace(0.0, 0.09, pulse_len, endpoint=False)
    # Sharp leading attack (< 1 ms) + resonant decay; peak balanced to preserve -14 LUFS headroom
    pulse = (
        np.sin(2 * np.pi * 1600 * t) * np.exp(-t * 55.0)
        + 0.5 * np.sin(2 * np.pi * 3200 * t) * np.exp(-t * 80.0)
    ).astype(np.float32)
    pulse = pulse / (float(np.max(np.abs(pulse))) + 1e-12) * 0.24

    for ms in onset_times_ms:
        idx = int(round(ms * sr / 1000.0))
        if 0 <= idx < n_total:
            end = min(n_total, idx + len(pulse))
            sfx[idx:end] += pulse[: end - idx]
    return sfx


def _make_bgm_stem(
    duration_sec: float,
    vo_start_s: float,
    vo_end_s: float,
    duck_db: float = 10.0,
    base_amp: float = 0.16,
    sr: int = CANONICAL_SR,
    masking_broadband: bool = False,
) -> np.ndarray:
    """Synthesize continuous BGM with controllable attenuation during [vo_start_s, vo_end_s]."""
    n_total = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n_total, endpoint=False)
    rng = np.random.default_rng(123)

    if masking_broadband:
        # Speech-band dense synth + broadband texture capable of genuinely masking ASR
        raw = (
            0.35 * np.sin(2 * np.pi * 220 * t)
            + 0.30 * np.sin(2 * np.pi * 440 * t)
            + 0.25 * np.sin(2 * np.pi * 880 * t)
            + 0.20 * np.sin(2 * np.pi * 1760 * t)
            + 0.65 * rng.standard_normal(n_total)
        )
    else:
        raw = (
            0.45 * np.sin(2 * np.pi * 220.0 * t)
            + 0.30 * np.sin(2 * np.pi * 277.18 * t)
            + 0.25 * np.sin(2 * np.pi * 329.63 * t)
            + 0.15 * np.sin(2 * np.pi * 440.0 * t)
        )
    raw = (raw / (float(np.max(np.abs(raw))) + 1e-12) * base_amp).astype(np.float32)

    if duck_db != 0.0:
        gain_curve = np.ones(n_total, dtype=np.float32)
        atten = float(10.0 ** (-duck_db / 20.0))
        s_idx = int(round(vo_start_s * sr))
        e_idx = int(round(vo_end_s * sr))
        ramp = int(round(0.04 * sr))  # smooth 40 ms attack/release
        gain_curve[s_idx:e_idx] = atten
        if s_idx - ramp >= 0:
            gain_curve[s_idx - ramp : s_idx] = np.linspace(1.0, atten, ramp, dtype=np.float32)
        if e_idx + ramp <= n_total:
            gain_curve[e_idx : e_idx + ramp] = np.linspace(atten, 1.0, ramp, dtype=np.float32)
        raw = raw * gain_curve

    return raw.astype(np.float32)


def _normalize_to_target_lufs(
    vo: np.ndarray,
    sfx: np.ndarray,
    bgm: np.ndarray,
    target_lufs: float = -14.0,
    sr: int = CANONICAL_SR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scale mix and all 3 stems identically so linear sum matches target LUFS without clipping."""
    mix = vo + sfx + bgm
    meter = pyln.Meter(sr)
    cur_lufs = float(meter.integrated_loudness(mix.astype(np.float64)))
    gain = float(10.0 ** ((target_lufs - cur_lufs) / 20.0))

    # Guard true peak <= -1.3 dBTP (~0.85 linear)
    peak = float(np.max(np.abs(mix * gain)))
    if peak > 0.85:
        gain *= 0.85 / peak

    return (
        (vo * gain).astype(np.float32),
        (sfx * gain).astype(np.float32),
        (bgm * gain).astype(np.float32),
        (mix * gain).astype(np.float32),
    )


def _mux_video_and_audio(
    silent_video: Path,
    audio_wav: Path,
    out_mp4: Path,
    audio_codec: str = "aac",
) -> None:
    if audio_codec == "pcm":
        # Lossless PCM in MOV/MP4 or AAC; note MP4 supports flac/alac/aac cleanly
        codec_args = ["-c:a", "alac"]
    elif audio_codec == "aac":
        codec_args = ["-c:a", "aac", "-b:a", "192k"]
    else:
        codec_args = ["-c:a", audio_codec]

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(silent_video),
            "-i",
            str(audio_wav),
            "-c:v",
            "copy",
            *codec_args,
            "-shortest",
            str(out_mp4),
        ],
        check=True,
    )


def _build_bundle(
    tmp_path: Path,
    *,
    vo: np.ndarray,
    sfx: np.ndarray,
    bgm: np.ndarray,
    mix: np.ndarray,
    silent_video: Path,
    audio_codec: str = "aac",
    mix_subtype: str = "PCM_24",
    sr: int = CANONICAL_SR,
) -> Path:
    out_dir = tmp_path / "output"
    stems_dir = out_dir / "stems"
    src_dir = out_dir / "src"
    stems_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "build.sh").write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")

    sf.write(str(stems_dir / "vo.wav"), vo, sr, subtype="PCM_16")
    sf.write(str(stems_dir / "sfx.wav"), sfx, sr, subtype="PCM_16")
    sf.write(str(stems_dir / "bgm.wav"), bgm, sr, subtype="PCM_16")

    mix_wav = tmp_path / "mix_master.wav"
    sf.write(str(mix_wav), mix, sr, subtype=mix_subtype)
    _mux_video_and_audio(silent_video, mix_wav, out_dir / "final.mp4", audio_codec=audio_codec)
    return out_dir


def _make_gt(duration_sec: float = 6.0) -> GTEventManifest:
    return GTEventManifest(
        task_id="sanity_test_001",
        task_type="V2A",
        track="A",
        duration_sec=duration_sec,
        required_stems=["vo", "sfx", "bgm"],
        target_lufs=-14.0,
        lufs_tolerance=2.0,
        visual_events=[
            VisualEvent(
                event_id="ev_01",
                timestamp_ms=1000.0,
                type="ui_click",
                description="First synthetic UI click",
                tolerance_ms=50.0,
            ),
            VisualEvent(
                event_id="ev_02",
                timestamp_ms=2500.0,
                type="modal_pop",
                description="Second synthetic modal popup",
                tolerance_ms=50.0,
            ),
        ],
        narration_segments=[
            NarrationSegment(
                seg_id="seg_01",
                start_ms=1000.0,
                end_ms=4800.0,
                required_keywords=["latency", "thirty"],
                visual_anchor_ms=1000.0,
                reference_text=SPEECH_REFERENCE_TEXT,
            )
        ],
    )


@pytest.fixture(scope="module")
def shared_silent_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    vid = tmp_path_factory.mktemp("video_cache") / "silent.mp4"
    _render_animated_silent_video(vid, duration_sec=8.0, fps=30)
    return vid


def test_perfect_sync(tmp_path: Path, shared_silent_video: Path) -> None:
    """Test 1: Perfect alignment across VO, SFX (1000ms/2500ms), and 10dB ducked BGM."""
    gt = _make_gt(duration_sec=8.0)
    vo, vo_s, vo_e = _load_or_synthesize_vo(duration_sec=8.0)
    sfx = _make_sfx_stem([1000.0, 2500.0], duration_sec=8.0)
    bgm = _make_bgm_stem(8.0, vo_s, vo_e, duck_db=10.0)
    vo, sfx, bgm, mix = _normalize_to_target_lufs(vo, sfx, bgm, target_lufs=-14.0)

    out_dir = _build_bundle(
        tmp_path,
        vo=vo,
        sfx=sfx,
        bgm=bgm,
        mix=mix,
        silent_video=shared_silent_video,
        audio_codec="pcm",
    )
    l1 = evaluate_l1(out_dir, gt)
    l2 = evaluate_l2(out_dir, gt, run_asr=False, run_optional_plugins=False)

    assert l1.l1_passed is True, f"L1 failed unexpectedly: {l1.failure_reasons}"
    assert l1.r_env is not None and l1.r_env >= 0.95
    assert l2.sfx_onset_mae_ms is not None and l2.sfx_onset_mae_ms < 15.0
    assert l2.f1_50ms == 1.0
    assert l2.ducking_db is not None and 8.0 <= l2.ducking_db <= 12.0


def test_aac_priming_compensation(tmp_path: Path, shared_silent_video: Path) -> None:
    """Test 2: Default FFmpeg AAC encoding + explicit 1024-sample (+21.33 ms) priming shift."""
    gt = _make_gt(duration_sec=8.0)
    vo, vo_s, vo_e = _load_or_synthesize_vo(duration_sec=8.0)
    sfx = _make_sfx_stem([1000.0, 2500.0], duration_sec=8.0)
    bgm = _make_bgm_stem(8.0, vo_s, vo_e, duck_db=10.0)
    vo, sfx, bgm, mix = _normalize_to_target_lufs(vo, sfx, bgm, target_lufs=-14.0)

    # 2a. Standard FFmpeg default AAC muxing
    out_aac = _build_bundle(
        tmp_path / "default_aac",
        vo=vo,
        sfx=sfx,
        bgm=bgm,
        mix=mix,
        silent_video=shared_silent_video,
        audio_codec="aac",
    )
    l1_aac = evaluate_l1(out_aac, gt)
    assert l1_aac.l1_passed is True, f"AAC L1 failed: {l1_aac.failure_reasons}"
    assert l1_aac.r_env is not None and l1_aac.r_env >= 0.95

    # 2b. Explicit uncompensated 1024-sample (+21.33 ms at 48 kHz) AAC priming delay
    priming_samples = 1024
    delayed_mix = np.concatenate([np.zeros(priming_samples, dtype=np.float32), mix[:-priming_samples]])
    out_primed = _build_bundle(
        tmp_path / "explicit_primed_aac",
        vo=vo,
        sfx=sfx,
        bgm=bgm,
        mix=delayed_mix,
        silent_video=shared_silent_video,
        audio_codec="aac",
    )
    l1_primed = evaluate_l1(out_primed, gt)
    assert l1_primed.l1_passed is True, f"Primed AAC L1 failed: {l1_primed.failure_reasons}"
    assert l1_primed.r_env is not None and l1_primed.r_env >= 0.95
    assert l1_primed.recon_lag_ms is not None and 18.0 <= l1_primed.recon_lag_ms <= 25.0


def test_time_shift_monotonicity(tmp_path: Path, shared_silent_video: Path) -> None:
    """Test 3: Shifting sfx.wav by +50/+150/+300 ms yields strictly monotonic MAE (+-15ms)."""
    gt = _make_gt(duration_sec=8.0)
    vo, vo_s, vo_e = _load_or_synthesize_vo(duration_sec=8.0)
    bgm = _make_bgm_stem(8.0, vo_s, vo_e, duck_db=10.0)

    maes: dict[int, float] = {}
    f1_50s: dict[int, float] = {}

    for shift_ms in (50, 150, 300):
        sfx = _make_sfx_stem([1000.0 + shift_ms, 2500.0 + shift_ms], duration_sec=8.0)
        vo_n, sfx_n, bgm_n, mix_n = _normalize_to_target_lufs(vo, sfx, bgm, target_lufs=-14.0)
        out_dir = _build_bundle(
            tmp_path / f"shift_{shift_ms}",
            vo=vo_n,
            sfx=sfx_n,
            bgm=bgm_n,
            mix=mix_n,
            silent_video=shared_silent_video,
            audio_codec="aac",
        )
        l2 = evaluate_l2(out_dir, gt, run_asr=False, run_optional_plugins=False)
        assert l2.sfx_onset_mae_ms is not None
        assert l2.f1_50ms is not None
        maes[shift_ms] = l2.sfx_onset_mae_ms
        f1_50s[shift_ms] = l2.f1_50ms
        assert abs(maes[shift_ms] - float(shift_ms)) <= 15.0, (
            f"Expected MAE near {shift_ms}ms (+-15ms), got {maes[shift_ms]}ms"
        )

    assert maes[50] < maes[150] < maes[300]
    assert f1_50s[150] == 0.0


def test_fake_stems_cheat(tmp_path: Path, shared_silent_video: Path) -> None:
    """Test 4: Perfect stems paired with silent or white-noise final.mp4 must fail L1 gate."""
    gt = _make_gt(duration_sec=8.0)
    vo, vo_s, vo_e = _load_or_synthesize_vo(duration_sec=8.0)
    sfx = _make_sfx_stem([1000.0, 2500.0], duration_sec=8.0)
    bgm = _make_bgm_stem(8.0, vo_s, vo_e, duck_db=10.0)
    vo, sfx, bgm, _mix = _normalize_to_target_lufs(vo, sfx, bgm, target_lufs=-14.0)

    # 4a. Silent final.mp4 audio
    silent_mix = np.zeros_like(vo)
    out_silent = _build_bundle(
        tmp_path / "cheat_silent",
        vo=vo,
        sfx=sfx,
        bgm=bgm,
        mix=silent_mix,
        silent_video=shared_silent_video,
        audio_codec="aac",
    )
    l1_silent = evaluate_l1(out_silent, gt)
    assert l1_silent.l1_passed is False
    assert l1_silent.recon_consistency_passed is False

    # 4b. White noise normalized to -14 LUFS (passes LUFS & True Peak, caught ONLY by recon gate!)
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(len(vo)).astype(np.float32)
    meter = pyln.Meter(CANONICAL_SR)
    noise_lufs = float(meter.integrated_loudness(noise.astype(np.float64)))
    noise *= float(10.0 ** ((-14.0 - noise_lufs) / 20.0))
    noise = np.clip(noise, -0.75, 0.75).astype(np.float32)

    out_noise = _build_bundle(
        tmp_path / "cheat_noise",
        vo=vo,
        sfx=sfx,
        bgm=bgm,
        mix=noise,
        silent_video=shared_silent_video,
        audio_codec="aac",
    )
    l1_noise = evaluate_l1(out_noise, gt)
    assert l1_noise.l1_passed is False
    assert l1_noise.recon_consistency_passed is False
    assert l1_noise.r_env is not None and l1_noise.r_env < 0.90


def test_bgm_masking_vo(tmp_path: Path, shared_silent_video: Path) -> None:
    """Test 5: +15dB un-ducked BGM masking VO yields ducking_db < 2.0 and wer_degradation > 0.25."""
    gt = _make_gt(duration_sec=8.0)
    vo, vo_s, vo_e = _load_or_synthesize_vo(duration_sec=8.0)
    sfx = _make_sfx_stem([1000.0, 2500.0], duration_sec=8.0)

    # Raise BGM +15 dB above normal (un-ducked) to drown out speech intelligibility
    bgm_loud = _make_bgm_stem(
        8.0,
        vo_s,
        vo_e,
        duck_db=0.0,
        base_amp=0.16 * (10.0 ** (15.0 / 20.0)),
        masking_broadband=True,
    )
    vo_n, sfx_n, bgm_n, mix_n = _normalize_to_target_lufs(vo, sfx, bgm_loud, target_lufs=-14.0)

    out_dir = _build_bundle(
        tmp_path,
        vo=vo_n,
        sfx=sfx_n,
        bgm=bgm_n,
        mix=mix_n,
        silent_video=shared_silent_video,
        audio_codec="aac",
    )
    l2 = evaluate_l2(out_dir, gt, run_asr=True, run_optional_plugins=False)

    assert l2.ducking_db is not None and l2.ducking_db < 2.0
    assert l2.asr_status == "ok", "Local faster-whisper ASR must be available for masking test"
    assert l2.wer_degradation is not None and l2.wer_degradation > 0.25, (
        f"Expected wer_degradation > 0.25, got {l2.wer_degradation} "
        f"(clean='{l2.vo_clean_transcript}', mixed='{l2.vo_mixed_transcript}')"
    )


def test_clipping_and_loudness(tmp_path: Path, shared_silent_video: Path) -> None:
    """Test 6: Overdriven mix causing hard clipping (True Peak > 0 dBTP) must fail L1 gate."""
    gt = _make_gt(duration_sec=8.0)
    vo, vo_s, vo_e = _load_or_synthesize_vo(duration_sec=8.0)
    sfx = _make_sfx_stem([1000.0, 2500.0], duration_sec=8.0)
    bgm = _make_bgm_stem(8.0, vo_s, vo_e, duck_db=10.0)

    # Drive mix hard into full-scale digital clipping (+18 dB boost)
    boost = 8.0
    clipped_mix = np.clip((vo + sfx + bgm) * boost, -1.0, 1.0).astype(np.float32)

    out_dir = _build_bundle(
        tmp_path,
        vo=np.clip(vo * boost, -1.0, 1.0).astype(np.float32),
        sfx=np.clip(sfx * boost, -1.0, 1.0).astype(np.float32),
        bgm=np.clip(bgm * boost, -1.0, 1.0).astype(np.float32),
        mix=clipped_mix,
        silent_video=shared_silent_video,
        audio_codec="pcm",
        mix_subtype="PCM_16",
    )
    l1 = evaluate_l1(out_dir, gt)
    assert l1.l1_passed is False
    assert l1.true_peak_dbtp is not None and l1.true_peak_dbtp > 0.0
    assert l1.true_peak_passed is False
    assert l1.clipping_passed is False
