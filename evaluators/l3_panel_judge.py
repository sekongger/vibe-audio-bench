"""L3 Evaluator: Decoupled Heterogeneous Multi-Panel Omni-LLM Judge with AB/BA Order Debiasing.

Strict Role Isolation (DESIGN.md §5.3):
- Evaluates ONLY timbre/style alignment, narration logic, atmosphere, and visual layout aesthetics.
- Explicitly FORBIDS estimating millisecond synchronization offsets, LUFS, clipping, or ducking dB.
- Injects structured L1/L2 telemetry and blind clean-stem VO transcript into context.
- Pairwise mode enforces mandatory AB & BA swapped calls; contradictions become TIE.
"""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import cv2
import yaml

from evaluators.schemas import (
    L1Report,
    L2Report,
    L3Report,
    PairwiseComparisonResult,
    PanelJudgeResult,
    RubricItemVote,
    RubricSpec,
)

SINGLE_SYSTEM_PROMPT = """You are an audio-visual creative & editorial critic on a heterogeneous evaluation panel for AV-CodeBench.
CRITICAL ROLE ISOLATION RULES:
1. You MUST NOT guess, estimate, or score millisecond-level audio-visual sync offsets, LUFS loudness, clipping, or BGM ducking dB by ear. Those deterministic signal metrics are ALREADY measured by L1/L2 probes and provided below as authoritative ground truth.
2. Evaluate ONLY the rubric items provided: narration script clarity/logic, timbre-to-visual style coherence, atmosphere, and visual layout/typography aesthetics.
3. Return STRICT JSON only (no markdown fences) matching:
{
  "votes": [{"item_id": "<id>", "passed": true|false, "reason": "<brief 1-sentence reason>"}],
  "overall_comment": "<brief overall comment>"
}"""

PAIRWISE_SYSTEM_PROMPT = """You are comparing two audio-visual outputs (Candidate A vs Candidate B) on narrative coherence, visual layout aesthetics, and timbre/atmosphere fit.
CRITICAL ROLE ISOLATION RULES:
1. Do NOT guess millisecond-level sync offsets; rely on the provided L1/L2 structured telemetry.
2. Ignore position order; judge strictly on quality and rubric adherence.
3. Return STRICT JSON only (no markdown fences) matching:
{"winner": "A"|"B"|"TIE", "reason": "<brief 1-2 sentence justification>"}"""


JudgeCaller = Callable[[str, str, str, list[str]], str]


def load_rubric(rubric_path: Path) -> RubricSpec:
    data = yaml.safe_load(rubric_path.read_text(encoding="utf-8"))
    return RubricSpec.model_validate(data)


def extract_keyframe_data_uris(mp4_path: Path, n_frames: int = 6) -> list[str]:
    """Extract evenly spaced JPEG keyframes from final.mp4 as base64 data URIs."""
    if not mp4_path.is_file():
        return []
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return []
    uris: list[str] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return []
        indices = [int(round(i * (total - 1) / max(1, n_frames - 1))) for i in range(n_frames)]
        for idx in sorted(set(indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640.0 / w
                frame = cv2.resize(frame, (640, int(round(h * scale))))
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_enc:
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                uris.append(f"data:image/jpeg;base64,{b64}")
    finally:
        cap.release()
    return uris


def _format_signal_summary(l1: L1Report, l2: L2Report | None) -> str:
    summary: dict[str, Any] = {
        "l1_passed": l1.l1_passed,
        "integrated_lufs": l1.integrated_lufs,
        "true_peak_dbtp": l1.true_peak_dbtp,
        "r_env": l1.r_env,
        "recon_lag_ms": l1.recon_lag_ms,
    }
    if l2 is not None:
        summary.update(
            {
                "sfx_onset_mae_ms": l2.sfx_onset_mae_ms,
                "f1_50ms": l2.f1_50ms,
                "ducking_db": l2.ducking_db,
                "wer_degradation": l2.wer_degradation,
                "bas_score": l2.bas_score,
                "beat_visual_f1_50ms": l2.beat_visual_f1_50ms,
            }
        )
    return json.dumps(summary, ensure_ascii=False, indent=2)


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def _default_litellm_caller(
    model_name: str, system_prompt: str, user_text: str, image_uris: list[str]
) -> str:
    import litellm

    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for uri in image_uris:
        content.append({"type": "image_url", "image_url": {"url": uri}})

    resp = litellm.completion(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        temperature=0.0,
        timeout=90,
    )
    return str(resp.choices[0].message.content or "")


def resolve_panel_models(explicit_models: list[str] | None = None) -> list[str]:
    """Read heterogeneous panel model list from argument or AVBENCH_JUDGE_MODELS env var."""
    if explicit_models is not None:
        return [m.strip() for m in explicit_models if m.strip()]
    raw = os.environ.get("AVBENCH_JUDGE_MODELS", "").strip()
    if not raw:
        return []
    return [m.strip() for m in raw.split(",") if m.strip()]


def evaluate_l3(
    output_dir: Path,
    rubric: RubricSpec,
    l1: L1Report,
    l2: L2Report | None = None,
    *,
    panel_models: list[str] | None = None,
    caller: JudgeCaller | None = None,
    n_keyframes: int = 6,
) -> L3Report:
    """Evaluate single candidate against binary rubric using a heterogeneous multi-panel."""
    models = resolve_panel_models(panel_models)
    if not models:
        return L3Report(
            status="skipped_no_api_key",
            panel_models=[],
            blind_vo_transcript_used=l2.vo_clean_transcript if l2 else None,
        )

    invoke = caller or _default_litellm_caller
    keyframes = extract_keyframe_data_uris(Path(output_dir) / "final.mp4", n_frames=n_keyframes)
    transcript = (l2.vo_clean_transcript if l2 and l2.vo_clean_transcript else "(no transcript)")
    signal_summary = _format_signal_summary(l1, l2)

    rubric_lines = "\n".join(
        f"- [{item.id}] ({item.dimension}): {item.criterion}" for item in rubric.items
    )
    user_prompt = (
        f"Task ID: {rubric.task_id}\n\n"
        f"Authoritative L1/L2 Signal Telemetry (DO NOT re-estimate sync by ear):\n{signal_summary}\n\n"
        f"Blind Clean-Stem VO Transcript:\n{transcript}\n\n"
        f"Binary Rubric Items:\n{rubric_lines}\n"
    )

    judge_results: list[PanelJudgeResult] = []
    valid_item_ids = {item.id for item in rubric.items}

    for model_name in models:
        try:
            raw = invoke(model_name, SINGLE_SYSTEM_PROMPT, user_prompt, keyframes)
            parsed = _extract_json_block(raw)
            votes = []
            for v in parsed.get("votes", []):
                iid = str(v.get("item_id", ""))
                if iid in valid_item_ids:
                    votes.append(
                        RubricItemVote(
                            item_id=iid,
                            passed=bool(v.get("passed", False)),
                            reason=str(v.get("reason", "")),
                        )
                    )
            judge_results.append(
                PanelJudgeResult(
                    model_name=model_name,
                    status="ok",
                    votes=votes,
                    overall_comment=str(parsed.get("overall_comment", "")),
                )
            )
        except Exception as exc:
            judge_results.append(
                PanelJudgeResult(
                    model_name=model_name,
                    status="error",
                    error=str(exc),
                )
            )

    ok_judges = [jr for jr in judge_results if jr.status == "ok"]
    if not ok_judges:
        return L3Report(
            status="error",
            panel_models=models,
            judge_results=judge_results,
            blind_vo_transcript_used=l2.vo_clean_transcript if l2 else None,
        )

    majority_pass: dict[str, bool] = {}
    agreements: list[float] = []
    for item in rubric.items:
        item_votes = [
            v.passed for jr in ok_judges for v in jr.votes if v.item_id == item.id
        ]
        if not item_votes:
            majority_pass[item.id] = False
            continue
        pass_count = sum(1 for x in item_votes if x)
        fail_count = len(item_votes) - pass_count
        majority_pass[item.id] = pass_count > fail_count
        agreements.append(max(pass_count, fail_count) / float(len(item_votes)))

    total_weight = sum(item.weight for item in rubric.items)
    passed_weight = sum(
        item.weight for item in rubric.items if majority_pass.get(item.id, False)
    )
    pass_rate = round(passed_weight / total_weight, 4) if total_weight > 0 else 0.0
    panel_agree = round(sum(agreements) / len(agreements), 4) if agreements else None

    return L3Report(
        status="ok",
        panel_models=models,
        judge_results=judge_results,
        rubric_majority_pass=majority_pass,
        rubric_pass_rate=pass_rate,
        panel_agreement=panel_agree,
        blind_vo_transcript_used=l2.vo_clean_transcript if l2 else None,
    )


def _parse_winner(raw: str) -> tuple[Literal["A", "B", "TIE"], str]:
    parsed = _extract_json_block(raw)
    w = str(parsed.get("winner", "TIE")).strip().upper()
    if w not in ("A", "B", "TIE"):
        w = "TIE"
    return w, str(parsed.get("reason", ""))  # type: ignore[return-value]


def compare_pairwise_debiased(
    candidate_a_summary: str,
    candidate_b_summary: str,
    rubric: RubricSpec,
    *,
    panel_models: list[str],
    caller: JudgeCaller | None = None,
    images_a: list[str] | None = None,
    images_b: list[str] | None = None,
) -> list[PairwiseComparisonResult]:
    """Mandatory AB & BA order-swapped pairwise comparison; contradictions resolve to TIE."""
    invoke = caller or _default_litellm_caller
    rubric_lines = "\n".join(
        f"- [{item.id}] ({item.dimension}): {item.criterion}" for item in rubric.items
    )
    imgs_a = images_a or []
    imgs_b = images_b or []

    prompt_ab = (
        f"Task ID: {rubric.task_id}\nRubric:\n{rubric_lines}\n\n"
        f"--- Candidate A ---\n{candidate_a_summary}\n\n"
        f"--- Candidate B ---\n{candidate_b_summary}\n"
    )
    prompt_ba = (
        f"Task ID: {rubric.task_id}\nRubric:\n{rubric_lines}\n\n"
        f"--- Candidate A ---\n{candidate_b_summary}\n\n"
        f"--- Candidate B ---\n{candidate_a_summary}\n"
    )

    swap_map: dict[Literal["A", "B", "TIE"], Literal["A", "B", "TIE"]] = {
        "A": "B",
        "B": "A",
        "TIE": "TIE",
    }

    results: list[PairwiseComparisonResult] = []
    for model_name in panel_models:
        raw_ab = invoke(model_name, PAIRWISE_SYSTEM_PROMPT, prompt_ab, [*imgs_a, *imgs_b])
        ab_winner, ab_reason = _parse_winner(raw_ab)

        raw_ba = invoke(model_name, PAIRWISE_SYSTEM_PROMPT, prompt_ba, [*imgs_b, *imgs_a])
        ba_raw_winner, ba_reason = _parse_winner(raw_ba)
        ba_mapped = swap_map[ba_raw_winner]

        consistent = ab_winner == ba_mapped
        final_winner: Literal["A", "B", "TIE"] = ab_winner if consistent else "TIE"
        results.append(
            PairwiseComparisonResult(
                model_name=model_name,
                ab_winner=ab_winner,
                ba_winner_mapped=ba_mapped,
                final_winner=final_winner,
                order_consistent=consistent,
                ab_reason=ab_reason,
                ba_reason=ba_reason,
            )
        )
    return results
