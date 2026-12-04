"""L2 Evaluator: Stem-level signal sync, Masked WER, BGM Ducking, BAS, and pluggable audio quality.

Core invariant: ALL millisecond-precision onset, word alignment, and ducking
metrics are computed strictly on lossless PCM WAV stems (never on AAC-primed MP4).
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy.ndimage import binary_closing, binary_dilation, binary_erosion
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from evaluators.backends import (
    compute_wer,
    get_aesthetics_backend,
    get_aligner_backend,
    get_asr_backend,
    get_onset_backend,
    get_semantic_sim_backend,
    get_speech_quality_backend,
)
from evaluators.l1_delivery_and_stems import (
    CANONICAL_SR,
    compute_peak_dbfs,
    decode_audio_ffmpeg,
    resample_mono,
)
from evaluators.schemas import EventMatchDetail, GTEventManifest, L2Report


def match_events_bipartite(
    gt_times_ms: list[float],
    pred_times_ms: list[float],
    event_ids: list[str] | None = None,
    max_assign_ms: float = 1000.0,
) -> tuple[float | None, float, float, float, float, list[EventMatchDetail]]:
    """Hungarian one-to-one bipartite matching between GT timestamps and predicted peaks.

    Returns:
        (mae_ms, f1_50ms, f1_100ms, precision_50ms, recall_50ms, match_details)
    """
    n_gt = len(gt_times_ms)
    n_pred = len(pred_times_ms)
    ids = event_ids or [f"ev_{i + 1:02d}" for i in range(n_gt)]

    if n_gt == 0:
        return None, 0.0, 0.0, 0.0, 0.0, []
    if n_pred == 0:
        details = [
            EventMatchDetail(event_id=ids[i], gt_ms=float(gt_times_ms[i]))
            for i in range(n_gt)
        ]
        return None, 0.0, 0.0, 0.0, 0.0, details

    cost = np.abs(
        np.asarray(gt_times_ms, dtype=np.float64)[:, None]
        - np.asarray(pred_times_ms, dtype=np.float64)[None, :]
    )
    row_ind, col_ind = linear_sum_assignment(cost)

    assigned: dict[int, tuple[float, float]] = {}
    for r, c in zip(row_ind, col_ind, strict=True):
        err = float(cost[r, c])
        if err <= max_assign_ms:
            assigned[int(r)] = (float(pred_times_ms[c]), err)

    details: list[EventMatchDetail] = []
    errors: list[float] = []
    tp_50 = 0
    tp_100 = 0
    for i in range(n_gt):
        if i in assigned:
            pred_ms, err = assigned[i]
            m50 = err <= 50.0
            m100 = err <= 100.0
            if m50:
                tp_50 += 1
            if m100:
                tp_100 += 1
            errors.append(err)
            details.append(
                EventMatchDetail(
                    event_id=ids[i],
                    gt_ms=round(float(gt_times_ms[i]), 3),
                    pred_ms=round(pred_ms, 3),
                    abs_error_ms=round(err, 3),
                    matched_50ms=m50,
                    matched_100ms=m100,
                )
            )
        else:
            details.append(
                EventMatchDetail(event_id=ids[i], gt_ms=round(float(gt_times_ms[i]), 3))
            )

    mae = round(float(np.mean(errors)), 3) if errors else None

    def _prf(tp: int) -> tuple[float, float, float]:
        p = tp / float(n_pred) if n_pred > 0 else 0.0
        r = tp / float(n_gt) if n_gt > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return round(p, 4), round(r, 4), round(f1, 4)

    p50, r50, f1_50 = _prf(tp_50)
    _, _, f1_100 = _prf(tp_100)
    return mae, f1_50, f1_100, p50, r50, details


def compute_bgm_ducking(
    vo_mono: np.ndarray,
    bgm_mono: np.ndarray,
    sr: int = CANONICAL_SR,
) -> tuple[float | None, float | None, float | None, float | None, bool | None]:
    """Quantify BGM attenuation depth during active VO speech regions.

    Returns:
        (ducking_db, bgm_vo_rms_dbfs, bgm_non_vo_rms_dbfs, pumping_var_db2, in_target_range)
    """
    n = min(len(vo_mono), len(bgm_mono))
    if n < int(0.5 * sr):
        return None, None, None, None, None

    vo = vo_mono[:n]
    bgm = bgm_mono[:n]
    if compute_peak_dbfs(vo) <= -50.0 or compute_peak_dbfs(bgm) <= -50.0:
        return None, None, None, None, None

    frame_len = int(round(0.020 * sr))  # 20 ms
    hop_len = int(round(0.010 * sr))  # 10 ms
    n_frames = (n - frame_len) // hop_len + 1
    if n_frames < 20:
        return None, None, None, None, None

    vo_sq = vo.astype(np.float64) ** 2
    bgm_sq = bgm.astype(np.float64) ** 2
    cs_vo = np.concatenate(([0.0], np.cumsum(vo_sq)))
    cs_bgm = np.concatenate(([0.0], np.cumsum(bgm_sq)))
    starts = np.arange(n_frames) * hop_len

    e_vo = (cs_vo[starts + frame_len] - cs_vo[starts]) / float(frame_len)
    e_bgm = (cs_bgm[starts + frame_len] - cs_bgm[starts]) / float(frame_len)

    vo_db = 10.0 * np.log10(np.maximum(e_vo, 1e-12))
    vo_peak_db = float(np.percentile(vo_db, 98))
    vad_thresh = max(-42.0, vo_peak_db - 28.0)

    raw_vo_mask = vo_db > vad_thresh
    # Close tiny inter-syllable gaps (< 120 ms) so continuous phrases form clean VO spans
    closed_vo = binary_closing(raw_vo_mask, structure=np.ones(12, dtype=bool))
    # Erode active mask by 30 ms & dilate exclusion buffer by 80 ms to avoid attack/release ramp blur
    vo_core = binary_erosion(closed_vo, structure=np.ones(3, dtype=bool))
    if not np.any(vo_core):
        vo_core = closed_vo
    non_vo_mask = ~binary_dilation(closed_vo, structure=np.ones(8, dtype=bool))

    # Ignore completely silent head/tail padding in non-VO bgm measurement
    bgm_db = 10.0 * np.log10(np.maximum(e_bgm, 1e-12))
    non_vo_active = non_vo_mask & (bgm_db > -65.0)
    if int(np.sum(vo_core)) < 5 or int(np.sum(non_vo_active)) < 5:
        return None, None, None, None, None

    bgm_vo_db = float(10.0 * np.log10(float(np.mean(e_bgm[vo_core])) + 1e-12))
    bgm_non_vo_db = float(10.0 * np.log10(float(np.mean(e_bgm[non_vo_active])) + 1e-12))
    ducking_db = bgm_non_vo_db - bgm_vo_db
    pumping_var = float(np.var(bgm_db[vo_core]))
    in_range = 6.0 <= ducking_db <= 18.0
    return (
        round(ducking_db, 3),
        round(bgm_vo_db, 3),
        round(bgm_non_vo_db, 3),
        round(pumping_var, 4),
        in_range,
    )


def extract_visual_event_times_ms(mp4_path: Path) -> list[float]:
    """Extract visual shot cuts (PySceneDetect) and frame-difference motion peaks (OpenCV)."""
    events_ms: list[float] = []

    # 1. PySceneDetect ContentDetector cuts
    try:
        from scenedetect import ContentDetector, detect

        scenes = detect(str(mp4_path), ContentDetector(threshold=18.0), show_progress=False)
        for idx, (start_tc, _end_tc) in enumerate(scenes):
            if idx == 0:
                continue
            events_ms.append(float(start_tc.get_seconds() * 1000.0))
    except Exception:
        pass

    # 2. OpenCV frame-difference motion peaks (catches beat flashes, pulses, Manim/HTML transitions)
    cap = cv2.VideoCapture(str(mp4_path))
    if cap.isOpened():
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            diffs: list[float] = []
            prev: np.ndarray | None = None
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(
                    np.float32
                )
                if prev is not None:
                    diffs.append(float(np.mean(np.abs(small - prev))))
                prev = small

            if len(diffs) >= 5:
                arr = np.asarray(diffs, dtype=np.float64)
                max_val = float(np.max(arr))
                if max_val > 1.0:
                    norm = arr / max_val
                    min_dist = max(1, int(round(0.15 * fps)))  # min 150 ms between peaks
                    peaks, _ = find_peaks(norm, height=0.25, prominence=0.12, distance=min_dist)
                    for p in peaks:
                        # diff[p] is transition from frame p -> p+1
                        events_ms.append(float((p + 1) * 1000.0 / fps))
        finally:
            cap.release()

    if not events_ms:
        return []

    events_ms.sort()
    merged: list[float] = [round(events_ms[0], 3)]
    for t in events_ms[1:]:
        if t - merged[-1] >= 45.0:
            merged.append(round(t, 3))
    return merged


def compute_beat_alignment_score(
    beat_times_ms: list[float],
    visual_times_ms: list[float],
    sigma_ms: float = 100.0,
) -> tuple[float | None, float | None, float | None]:
    """Compute BAS, Beat-Visual F1@50ms, and Beat-Visual MAE (ms)."""
    if not beat_times_ms:
        return None, None, None
    if not visual_times_ms:
        return 0.0, 0.0, None

    beats = np.asarray(beat_times_ms, dtype=np.float64)
    vis = np.asarray(visual_times_ms, dtype=np.float64)
    dists = np.min(np.abs(beats[:, None] - vis[None, :]), axis=1)
    bas = float(np.mean(np.exp(-(dists**2) / (2.0 * (sigma_ms**2)))))

    mae, f1_50, _, _, _, _ = match_events_bipartite(beat_times_ms, visual_times_ms)
    return round(bas, 4), f1_50, mae


def _compute_keyword_mae_ms(
    gt: GTEventManifest,
    aligned_words: list,
) -> float | None:
    anchors = [seg for seg in gt.narration_segments if seg.visual_anchor_ms is not None and seg.required_keywords]
    if not anchors or not aligned_words:
        return None

    errors: list[float] = []
    for seg in anchors:
        anchor_ms = float(seg.visual_anchor_ms)  # type: ignore[arg-type]
        for kw in seg.required_keywords:
            kw_low = kw.lower().strip()
            candidates = [w.start_ms for w in aligned_words if kw_low in w.word.lower()]
            if candidates:
                best_err = min(abs(c - anchor_ms) for c in candidates)
                errors.append(float(best_err))
    return round(float(np.mean(errors)), 3) if errors else None


def evaluate_l2(
    output_dir: Path,
    gt: GTEventManifest,
    *,
    onset_backend_name: str = "auto",
    aligner_backend_name: str = "auto",
    whisper_model_size: str = "base.en",
    run_asr: bool = True,
    run_optional_plugins: bool = True,
) -> L2Report:
    """Run L2 stem-level signal sync, Masked WER, BGM Ducking, BAS, and pluggable metrics."""
    output_dir = Path(output_dir)
    final_mp4 = output_dir / "final.mp4"
    stems_dir = output_dir / "stems"
    vo_path = stems_dir / "vo.wav"
    sfx_path = stems_dir / "sfx.wav"
    bgm_path = stems_dir / "bgm.wav"

    onset_backend = get_onset_backend(onset_backend_name)
    aligner_backend = get_aligner_backend(aligner_backend_name)

    report = L2Report(
        sfx_onset_backend=onset_backend.name,
        vo_aligner_backend=aligner_backend.name,
        vo_aligner_status="ok" if aligner_backend.is_available() else "skipped_missing_backend",
    )

    # 1. SFX onset millisecond sync (strictly on lossless sfx.wav)
    if sfx_path.is_file():
        sfx_raw, sfx_sr = sf.read(str(sfx_path), dtype="float32", always_2d=True)
        sfx_mono = resample_mono(sfx_raw, int(sfx_sr), CANONICAL_SR)
        detected_onsets = onset_backend.detect_onsets_ms(sfx_mono, CANONICAL_SR)
        report.sfx_detected_onsets_ms = detected_onsets

        if gt.visual_events:
            gt_ms = [ev.timestamp_ms for ev in gt.visual_events]
            gt_ids = [ev.event_id for ev in gt.visual_events]
            mae, f1_50, f1_100, p50, r50, matches = match_events_bipartite(
                gt_ms, detected_onsets, event_ids=gt_ids
            )
            report.sfx_onset_mae_ms = mae
            report.f1_50ms = f1_50
            report.f1_100ms = f1_100
            report.sfx_precision_50ms = p50
            report.sfx_recall_50ms = r50
            report.sfx_matches = matches

    # 2. BGM Ducking quantification (lossless vo.wav VAD mask + bgm.wav)
    vo_mono: np.ndarray | None = None
    if vo_path.is_file():
        vo_raw, vo_sr = sf.read(str(vo_path), dtype="float32", always_2d=True)
        vo_mono = resample_mono(vo_raw, int(vo_sr), CANONICAL_SR)

    if vo_mono is not None and bgm_path.is_file():
        bgm_raw, bgm_sr = sf.read(str(bgm_path), dtype="float32", always_2d=True)
        bgm_mono = resample_mono(bgm_raw, int(bgm_sr), CANONICAL_SR)
        duck_db, vo_db, non_vo_db, pump_var, in_range = compute_bgm_ducking(
            vo_mono, bgm_mono, sr=CANONICAL_SR
        )
        report.ducking_db = duck_db
        report.bgm_vo_rms_dbfs = vo_db
        report.bgm_non_vo_rms_dbfs = non_vo_db
        report.ducking_pumping_var_db2 = pump_var
        report.ducking_in_target_range = in_range

    # 3. Masked WER (faster-whisper on clean vo.wav vs mixed final.mp4 audio) & Forced Alignment
    mix_tmp_wav: Path | None = None
    with tempfile.TemporaryDirectory(prefix="avbench_l2_") as tmp_dir:
        if final_mp4.is_file():
            try:
                mix_2d, mix_sr = decode_audio_ffmpeg(final_mp4, target_sr=CANONICAL_SR)
                mix_tmp_wav = Path(tmp_dir) / "mix_48k.wav"
                sf.write(str(mix_tmp_wav), mix_2d.mean(axis=1), mix_sr, subtype="PCM_16")
            except Exception:
                mix_tmp_wav = None

        vo_has_speech = vo_mono is not None and compute_peak_dbfs(vo_mono) > -50.0
        if run_asr and vo_has_speech and vo_path.is_file():
            asr = get_asr_backend(model_size=whisper_model_size)
            report.asr_backend = asr.name
            if asr.is_available():
                try:
                    clean_text, _clean_words = asr.transcribe(vo_path)
                    report.vo_clean_transcript = clean_text

                    ref_parts = [
                        seg.reference_text.strip()
                        for seg in gt.narration_segments
                        if seg.reference_text and seg.reference_text.strip()
                    ]
                    ref_text = " ".join(ref_parts).strip()

                    if mix_tmp_wav is not None and mix_tmp_wav.is_file():
                        mixed_text, _ = asr.transcribe(mix_tmp_wav)
                        report.vo_mixed_transcript = mixed_text
                        if ref_text:
                            clean_w = compute_wer(ref_text, clean_text)
                            masked_w = compute_wer(ref_text, mixed_text)
                            report.clean_wer = round(clean_w, 4)
                            report.masked_wer = round(masked_w, 4)
                            report.wer_degradation = round(masked_w - clean_w, 4)
                        else:
                            report.clean_wer = 0.0
                            masked_w = compute_wer(clean_text, mixed_text)
                            report.masked_wer = round(masked_w, 4)
                            report.wer_degradation = round(masked_w, 4)
                    report.asr_status = "ok"
                except Exception:
                    report.asr_status = "error"
            else:
                report.asr_status = "skipped_missing_backend"
        else:
            report.asr_status = "skipped_not_applicable"

        # Pluggable word-level forced aligner (MFA / Whisper-Scicom)
        if vo_has_speech and vo_path.is_file() and aligner_backend.is_available():
            align_text = report.vo_clean_transcript or " ".join(
                s.reference_text for s in gt.narration_segments if s.reference_text
            )
            if align_text.strip():
                try:
                    aligned_words = aligner_backend.align_words(vo_path, align_text)
                    report.vo_keyword_mae_ms = _compute_keyword_mae_ms(gt, aligned_words)
                    report.vo_aligner_status = "ok"
                except Exception:
                    report.vo_aligner_status = "error"

        # 4. A2V Beat-Visual alignment (BAS & Beat-Visual F1@50ms)
        if gt.audio_beats_ms and final_mp4.is_file():
            vis_events = extract_visual_event_times_ms(final_mp4)
            report.visual_event_times_ms = vis_events
            bas, beat_f1, beat_mae = compute_beat_alignment_score(
                gt.audio_beats_ms, vis_events
            )
            report.bas_score = bas
            report.beat_visual_f1_50ms = beat_f1
            report.beat_visual_mae_ms = beat_mae

        # 5. Pluggable Speech Quality (NISQA), Audiobox-Aesthetics, and CLAP
        if run_optional_plugins:
            sq = get_speech_quality_backend()
            if vo_has_speech and vo_path.is_file():
                report.nisqa_mos = sq.score_mos(vo_path)
            else:
                report.nisqa_mos.status = "skipped_not_applicable"

            aes = get_aesthetics_backend()
            if mix_tmp_wav is not None and mix_tmp_wav.is_file():
                aes_scores = aes.score(mix_tmp_wav)
                report.audiobox_pq = aes_scores["pq"]
                report.audiobox_pc = aes_scores["pc"]
                report.audiobox_ce = aes_scores["ce"]
                report.audiobox_cu = aes_scores["cu"]

            clap = get_semantic_sim_backend()
            if sfx_path.is_file() and gt.sfx_description:
                report.clap_sfx_sim = clap.similarity(sfx_path, gt.sfx_description)
            else:
                report.clap_sfx_sim.status = "skipped_not_applicable"
            if bgm_path.is_file() and gt.bgm_description:
                report.clap_bgm_sim = clap.similarity(bgm_path, gt.bgm_description)
            else:
                report.clap_bgm_sim.status = "skipped_not_applicable"

    # 6. Composite deterministic L2 score (0.0 - 1.0)
    components: list[float] = []
    if report.f1_50ms is not None:
        components.append(float(report.f1_50ms))
    if report.ducking_db is not None:
        # Full credit inside [6, 18] dB; smooth decay outside
        if 6.0 <= report.ducking_db <= 18.0:
            duck_score = 1.0
        elif report.ducking_db < 6.0:
            duck_score = max(0.0, report.ducking_db / 6.0)
        else:
            duck_score = max(0.0, 1.0 - (report.ducking_db - 18.0) / 12.0)
        components.append(duck_score)
    if report.wer_degradation is not None:
        components.append(max(0.0, min(1.0, 1.0 - max(0.0, report.wer_degradation))))
    if report.bas_score is not None:
        components.append(float(report.bas_score))
    if report.beat_visual_f1_50ms is not None:
        components.append(float(report.beat_visual_f1_50ms))

    if components and all(math.isfinite(c) for c in components):
        report.l2_composite_score = round(float(np.mean(components)), 4)

    return report
