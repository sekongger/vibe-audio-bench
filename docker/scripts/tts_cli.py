#!/usr/bin/env python3
"""Frozen offline local TTS CLI wrapper for AV-CodeBench (Qwen3-TTS, Apache-2.0).

Strictly enforces offline execution (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)
and outputs 48 kHz 16-bit PCM WAV files plus exact duration metadata JSON for
Audio-First temporal anchoring.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

# Hard offline guardrails before importing HuggingFace / Transformers / Qwen-TTS
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEFAULT_MODEL_PATH = os.environ.get(
    "QWEN3_TTS_MODEL_PATH",
    "/opt/models/qwen3-tts/Qwen3-TTS-12Hz-0.6B-CustomVoice",
)
DEFAULT_SAMPLE_RATE = 48000


def _resample_audio(audio: Any, orig_sr: int, target_sr: int) -> Any:
    import numpy as np
    from scipy.signal import resample_poly

    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if orig_sr == target_sr:
        return wav
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    resampled = resample_poly(wav, up, down).astype(np.float32)
    return resampled


def _peak_dbfs(wav: Any) -> float:
    import numpy as np

    peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
    if peak <= 1e-12:
        return -120.0
    return float(20.0 * math.log10(peak))


def _select_device(requested: str) -> tuple[str, Any]:
    import torch

    if requested != "auto":
        use_cuda = requested.startswith("cuda") and torch.cuda.is_available()
        return requested, (torch.bfloat16 if use_cuda else torch.float32)

    if torch.cuda.is_available():
        best_idx = -1
        best_free_bytes = -1
        for idx in range(torch.cuda.device_count()):
            try:
                free_b, _total_b = torch.cuda.mem_get_info(idx)
                if free_b > best_free_bytes:
                    best_free_bytes = free_b
                    best_idx = idx
            except Exception:
                continue
        # Require at least 3.5 GiB free VRAM for Qwen3-TTS bf16 inference; else fall back to CPU
        if best_idx >= 0 and best_free_bytes >= int(3.5 * (1024**3)):
            return f"cuda:{best_idx}", torch.bfloat16
    return "cpu", torch.float32


def _load_model(model_path: str, device: str) -> Any:
    from qwen_tts import Qwen3TTSModel

    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Frozen Qwen3-TTS model directory not found at '{resolved}'. "
            "Ensure QWEN3_TTS_MODEL_PATH points to a pre-cached local model."
        )

    target_device, dtype = _select_device(device)
    use_cuda = target_device.startswith("cuda")

    kwargs: dict[str, Any] = {
        "device_map": target_device,
        "local_files_only": True,
    }
    if use_cuda:
        try:
            import flash_attn  # noqa: F401

            kwargs["attn_implementation"] = "flash_attention_2"
        except Exception:
            kwargs["attn_implementation"] = "sdpa"

    sig = inspect.signature(Qwen3TTSModel.from_pretrained)
    if "dtype" in sig.parameters:
        kwargs["dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype

    try:
        return Qwen3TTSModel.from_pretrained(str(resolved), **kwargs)
    except TypeError:
        kwargs.pop("local_files_only", None)
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        return Qwen3TTSModel.from_pretrained(str(resolved), **kwargs)


def _resolve_speaker(model: Any, requested: str | None, language: str) -> str:
    supported: list[str] = []
    if hasattr(model, "get_supported_speakers"):
        try:
            supported = list(model.get_supported_speakers())
        except Exception:
            supported = []

    default_choice = "Vivian" if language.lower().startswith(("zh", "chi")) else "Ryan"
    candidate = requested or default_choice
    if not supported:
        return candidate

    lower_map = {s.lower(): s for s in supported}
    if candidate.lower() in lower_map:
        return lower_map[candidate.lower()]
    if default_choice.lower() in lower_map:
        return lower_map[default_choice.lower()]
    return supported[0]


def _synthesize_one(
    model: Any,
    text: str,
    language: str,
    speaker: str | None,
    instruct: str | None,
    out_path: Path,
    target_sr: int,
    model_path: str,
    seg_id: str | None = None,
) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    resolved_speaker = _resolve_speaker(model, speaker, language)
    gen_kwargs: dict[str, Any] = {
        "text": text,
        "language": language,
        "speaker": resolved_speaker,
    }
    if instruct:
        sig = inspect.signature(model.generate_custom_voice)
        if "instruct" in sig.parameters:
            gen_kwargs["instruct"] = instruct
        elif "instructions" in sig.parameters:
            gen_kwargs["instructions"] = instruct

    wavs, orig_sr = model.generate_custom_voice(**gen_kwargs)
    raw_wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    wav_48k = _resample_audio(raw_wav, int(orig_sr), target_sr)

    # Gentle peak guard to avoid accidental digital clipping on raw TTS output
    peak = float(np.max(np.abs(wav_48k))) if len(wav_48k) > 0 else 0.0
    if peak > 0.95:
        wav_48k = (wav_48k * (0.95 / peak)).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav_48k, target_sr, subtype="PCM_16")

    duration_sec = float(len(wav_48k) / target_sr)
    meta: dict[str, Any] = {
        "seg_id": seg_id,
        "text": text,
        "wav_path": str(out_path.resolve()),
        "duration_sec": round(duration_sec, 6),
        "duration_ms": round(duration_sec * 1000.0, 3),
        "sample_rate": target_sr,
        "orig_sample_rate": int(orig_sr),
        "num_samples": int(len(wav_48k)),
        "peak_dbfs": round(_peak_dbfs(wav_48k), 3),
        "speaker": resolved_speaker,
        "language": language,
        "model_path": str(model_path),
    }
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen offline Qwen3-TTS CLI for AV-CodeBench."
    )
    parser.add_argument("--text", type=str, help="Text to synthesize.")
    parser.add_argument("--text-file", type=Path, help="Read text to synthesize from a file.")
    parser.add_argument(
        "--batch-json",
        type=Path,
        help=(
            "JSON list of synthesis jobs: "
            '[{"seg_id": "s1", "text": "...", "out": "/path/s1.wav", '
            '"language": "English", "speaker": "Ryan", "instruct": "..."}]'
        ),
    )
    parser.add_argument("--out", type=Path, help="Output WAV file path (single mode).")
    parser.add_argument(
        "--meta-out",
        type=Path,
        help="Optional output path for JSON metadata (duration_sec, peak_dbfs, etc.).",
    )
    parser.add_argument("--language", type=str, default="English", help="Language name.")
    parser.add_argument("--speaker", type=str, default=None, help="Preset CustomVoice speaker.")
    parser.add_argument("--instruct", type=str, default=None, help="Optional voice style prompt.")
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="Target output PCM WAV sample rate (default: 48000).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Local frozen Qwen3-TTS model directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: auto, cuda:0, cpu.",
    )
    parser.add_argument(
        "--list-speakers",
        action="store_true",
        help="Print supported speakers and languages as JSON and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model = _load_model(args.model_path, args.device)

    if args.list_speakers:
        info = {
            "model_path": args.model_path,
            "speakers": list(model.get_supported_speakers())
            if hasattr(model, "get_supported_speakers")
            else [],
            "languages": list(model.get_supported_languages())
            if hasattr(model, "get_supported_languages")
            else [],
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if args.batch_json:
        jobs = json.loads(args.batch_json.read_text(encoding="utf-8"))
        if not isinstance(jobs, list) or not jobs:
            raise ValueError("--batch-json must contain a non-empty JSON list.")
        results = []
        for idx, job in enumerate(jobs):
            text = job["text"]
            out_path = Path(job["out"])
            meta = _synthesize_one(
                model=model,
                text=text,
                language=job.get("language", args.language),
                speaker=job.get("speaker", args.speaker),
                instruct=job.get("instruct", args.instruct),
                out_path=out_path,
                target_sr=int(job.get("sample_rate", args.sample_rate)),
                model_path=args.model_path,
                seg_id=job.get("seg_id", f"seg_{idx + 1:02d}"),
            )
            results.append(meta)
        payload = {"segments": results}
        if args.meta_out:
            args.meta_out.parent.mkdir(parents=True, exist_ok=True)
            args.meta_out.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    text = args.text
    if args.text_file:
        text = args.text_file.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Provide --text, --text-file, or --batch-json.")
    if not args.out:
        raise ValueError("Provide --out when running in single synthesis mode.")

    meta = _synthesize_one(
        model=model,
        text=text,
        language=args.language,
        speaker=args.speaker,
        instruct=args.instruct,
        out_path=args.out,
        target_sr=args.sample_rate,
        model_path=args.model_path,
    )
    if args.meta_out:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_out.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[tts_cli] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
