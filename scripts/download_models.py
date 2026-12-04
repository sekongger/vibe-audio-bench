#!/usr/bin/env python3
"""Pre-download frozen offline models and build seed Track B CC0 SFX index.

Run on the host (with network access) once before building images or launching
offline Harbor trials:
  uv run python scripts/download_models.py --all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "cache"

DEFAULT_QWEN_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
DEFAULT_WHISPER_SIZE = "base.en"


def _download_modelscope_repo(repo_id: str, target_dir: Path) -> None:
    """Fast direct download of all files in a ModelScope repo using standard HTTPS."""
    import requests

    session = requests.Session()
    session.trust_env = False  # Direct domestic connection to modelscope.cn without slow proxy
    api_url = f"https://modelscope.cn/api/v1/models/{repo_id}/repo/files?Recursive=True"
    resp = session.get(api_url, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    files = (payload.get("Data") or {}).get("Files") or []
    if not files:
        raise RuntimeError(f"ModelScope returned no files for {repo_id}")

    for entry in files:
        if entry.get("Type") != "blob":
            continue
        rel_path = entry["Path"]
        expected_size = int(entry.get("Size") or 0)
        dest = target_dir / rel_path
        if dest.is_file() and expected_size > 0 and dest.stat().st_size == expected_size:
            print(f"  [skip] {rel_path} ({expected_size / 1e6:.1f} MB)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://modelscope.cn/models/{repo_id}/resolve/master/{rel_path}"
        print(f"  [get]  {rel_path} ({expected_size / 1e6:.1f} MB) ...", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with session.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        tmp.replace(dest)


def download_qwen3_tts(repo_id: str = DEFAULT_QWEN_REPO, source: str = "auto") -> Path:
    model_name = repo_id.split("/")[-1]
    target_dir = CACHE_DIR / "models" / "qwen3-tts" / model_name
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download_models] Downloading {repo_id} -> {target_dir} (source={source})")

    if source in ("auto", "modelscope"):
        try:
            _download_modelscope_repo(repo_id, target_dir)
            print(f"[download_models] Ready (ModelScope): {target_dir}")
            return target_dir
        except Exception as exc:
            if source == "modelscope":
                raise
            print(f"[download_models] ModelScope fallback to HuggingFace ({exc})")

    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo_id, local_dir=str(target_dir))
    print(f"[download_models] Ready (HF): {target_dir}")
    return target_dir


def download_faster_whisper(model_size: str = DEFAULT_WHISPER_SIZE) -> Path:
    target_dir = CACHE_DIR / "models" / "faster-whisper" / model_size
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download_models] Downloading faster-whisper '{model_size}' -> {target_dir}")
    # Try ModelScope mirror of Systran/faster-whisper-<size> first for high-speed domestic fetch
    ms_repo = f"Systran/faster-whisper-{model_size}"
    try:
        _download_modelscope_repo(ms_repo, target_dir)
        print(f"[download_models] Ready (ModelScope): {target_dir}")
        return target_dir
    except Exception:
        pass

    from faster_whisper.utils import download_model

    download_model(model_size, output_dir=str(target_dir))
    print(f"[download_models] Ready: {target_dir}")
    return target_dir


def build_seed_cc0_sfx_library(target_dir: Path | None = None) -> Path:
    """Create a small CC0 procedural SFX seed library matching FoleySet index schema.

    Can be replaced or augmented with the full 10,000-clip FoleySet CC0 dataset via
    `--index-foleyset <dir>`.
    """
    lib_dir = target_dir or (CACHE_DIR / "assets" / "sfx")
    clips_dir = lib_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    sr = 48000
    rng = np.random.default_rng(42)

    def _save(name: str, wav: np.ndarray) -> tuple[str, float]:
        peak = float(np.max(np.abs(wav))) + 1e-12
        wav = (wav / peak * 0.8).astype(np.float32)
        rel = f"clips/{name}.wav"
        sf.write(str(lib_dir / rel), wav, sr, subtype="PCM_16")
        return rel, round(float(len(wav) / sr), 4)

    items = []

    # 1. Crisp UI click
    t = np.linspace(0, 0.08, int(sr * 0.08), endpoint=False)
    click = np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 75) + 0.35 * np.sin(
        2 * np.pi * 3400 * t
    ) * np.exp(-t * 110)
    rel, dur = _save("ui_click_crisp", click)
    items.append(
        {
            "id": "cc0_ui_click_01",
            "category": "ui",
            "subcategory": "click",
            "description": "Crisp short UI button click transient",
            "tags": ["ui", "button", "click", "tap", "interface"],
            "duration_sec": dur,
            "sample_rate": sr,
            "license": "CC0",
            "rel_path": rel,
        }
    )

    # 2. Modal popup chime
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
    freq = np.linspace(520, 1040, len(t))
    pop = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t * 16)
    rel, dur = _save("ui_modal_pop", pop)
    items.append(
        {
            "id": "cc0_ui_pop_01",
            "category": "ui",
            "subcategory": "popup",
            "description": "Rising modal popup chime notification",
            "tags": ["ui", "modal", "popup", "open", "chime"],
            "duration_sec": dur,
            "sample_rate": sr,
            "license": "CC0",
            "rel_path": rel,
        }
    )

    # 3. Alert double ping
    t = np.linspace(0, 0.18, int(sr * 0.18), endpoint=False)
    ping = np.sin(2 * np.pi * 1320 * t) * np.exp(-t * 28) + 0.5 * np.sin(
        2 * np.pi * 2640 * t
    ) * np.exp(-t * 36)
    rel, dur = _save("ui_alert_ping", ping)
    items.append(
        {
            "id": "cc0_ui_alert_01",
            "category": "ui",
            "subcategory": "alert",
            "description": "Sharp high alert notification ping",
            "tags": ["alert", "notification", "ping", "warning", "ui"],
            "duration_sec": dur,
            "sample_rate": sr,
            "license": "CC0",
            "rel_path": rel,
        }
    )

    # 4. Transition whoosh
    t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False)
    noise = rng.standard_normal(len(t))
    env = np.sin(np.pi * t / 0.35) ** 2
    kernel = np.hanning(31)
    kernel /= kernel.sum()
    whoosh = np.convolve(noise, kernel, mode="same") * env
    rel, dur = _save("transition_whoosh", whoosh)
    items.append(
        {
            "id": "cc0_whoosh_01",
            "category": "transition",
            "subcategory": "whoosh",
            "description": "Soft filtered air whoosh slide transition",
            "tags": ["whoosh", "swoosh", "transition", "slide", "swipe"],
            "duration_sec": dur,
            "sample_rate": sr,
            "license": "CC0",
            "rel_path": rel,
        }
    )

    # 5. Physics collision impact thud
    t = np.linspace(0, 0.22, int(sr * 0.22), endpoint=False)
    f_sweep = 160 * np.exp(-t * 18) + 55
    thud = np.sin(2 * np.pi * np.cumsum(f_sweep) / sr) * np.exp(-t * 16)
    rel, dur = _save("physics_impact_thud", thud)
    items.append(
        {
            "id": "cc0_impact_01",
            "category": "physics",
            "subcategory": "impact",
            "description": "Elastic collision low impact thud",
            "tags": ["collision", "impact", "thud", "bounce", "hit", "physics"],
            "duration_sec": dur,
            "sample_rate": sr,
            "license": "CC0",
            "rel_path": rel,
        }
    )

    # 6. Counter / metric tick
    t = np.linspace(0, 0.05, int(sr * 0.05), endpoint=False)
    tick = np.sin(2 * np.pi * 2400 * t) * np.exp(-t * 110)
    rel, dur = _save("data_counter_tick", tick)
    items.append(
        {
            "id": "cc0_tick_01",
            "category": "data",
            "subcategory": "tick",
            "description": "Crisp numeric counter tick for chart or algorithm step",
            "tags": ["tick", "counter", "number", "step", "swap", "data"],
            "duration_sec": dur,
            "sample_rate": sr,
            "license": "CC0",
            "rel_path": rel,
        }
    )

    # 7. Success chord
    t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False)
    chord = (
        np.sin(2 * np.pi * 523.25 * t)
        + 0.8 * np.sin(2 * np.pi * 659.25 * t)
        + 0.7 * np.sin(2 * np.pi * 783.99 * t)
    ) * np.exp(-t * 5.0)
    rel, dur = _save("ui_success_chord", chord)
    items.append(
        {
            "id": "cc0_success_01",
            "category": "ui",
            "subcategory": "success",
            "description": "Warm major triad completion chime",
            "tags": ["success", "complete", "done", "chord", "chime"],
            "duration_sec": dur,
            "sample_rate": sr,
            "license": "CC0",
            "rel_path": rel,
        }
    )

    index_path = lib_dir / "index.json"
    index_path.write_text(
        json.dumps({"license": "CC0-1.0", "source": "av-code-bench-seed", "items": items}, indent=2),
        encoding="utf-8",
    )
    print(f"[download_models] Built seed CC0 SFX library ({len(items)} clips) -> {lib_dir}")
    return lib_dir


def index_foleyset_directory(foleyset_dir: Path, out_dir: Path | None = None) -> Path:
    """Index an unpacked local FoleySet CC0 directory into standard index.json format."""
    target = out_dir or foleyset_dir
    items = []
    for wav_path in sorted(foleyset_dir.rglob("*.wav")):
        rel = wav_path.relative_to(foleyset_dir).as_posix()
        parts = wav_path.relative_to(foleyset_dir).parts
        category = parts[0] if len(parts) > 1 else "foley"
        subcategory = parts[1] if len(parts) > 2 else wav_path.stem
        info = sf.info(str(wav_path))
        items.append(
            {
                "id": wav_path.stem,
                "category": category,
                "subcategory": subcategory,
                "description": f"{category} {subcategory} {wav_path.stem.replace('_', ' ')}",
                "tags": [category, subcategory, *wav_path.stem.split("_")],
                "duration_sec": round(float(info.duration), 4),
                "sample_rate": int(info.samplerate),
                "license": "CC0",
                "rel_path": rel,
            }
        )
    index_path = target / "index.json"
    index_path.write_text(
        json.dumps({"license": "CC0-1.0", "source": "FoleySet", "items": items}, indent=2),
        encoding="utf-8",
    )
    print(f"[download_models] Indexed {len(items)} FoleySet CC0 clips -> {index_path}")
    return index_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare offline models and assets for AV-CodeBench.")
    parser.add_argument("--all", action="store_true", help="Download all default MVP models & seed SFX.")
    parser.add_argument("--qwen-tts", action="store_true", help="Download Qwen3-TTS weights.")
    parser.add_argument("--qwen-repo", type=str, default=DEFAULT_QWEN_REPO)
    parser.add_argument("--whisper", action="store_true", help="Download faster-whisper weights.")
    parser.add_argument("--whisper-size", type=str, default=DEFAULT_WHISPER_SIZE)
    parser.add_argument("--seed-sfx", action="store_true", help="Build Track B CC0 seed SFX library.")
    parser.add_argument(
        "--index-foleyset",
        type=Path,
        default=None,
        help="Build index.json for an existing unpacked FoleySet CC0 directory.",
    )
    args = parser.parse_args()

    if args.all or args.qwen_tts:
        download_qwen3_tts(args.qwen_repo)
    if args.all or args.whisper:
        download_faster_whisper(args.whisper_size)
    if args.all or args.seed_sfx:
        build_seed_cc0_sfx_library()
    if args.index_foleyset:
        index_foleyset_directory(args.index_foleyset)

    if not any([args.all, args.qwen_tts, args.whisper, args.seed_sfx, args.index_foleyset]):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
