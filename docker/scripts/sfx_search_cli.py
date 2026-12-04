#!/usr/bin/env python3
"""Frozen Track B CC0 SFX/Music offline retrieval CLI for AV-CodeBench.

Operates strictly against a read-only local CC0 library mounted at
SFX_LIBRARY_DIR (default: /workspace/assets/sfx). In Track A tasks, this
directory is not mounted and the CLI exits with an informative error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_SFX_DIR = os.environ.get("SFX_LIBRARY_DIR", "/workspace/assets/sfx")
TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _load_index(library_dir: Path) -> list[dict[str, Any]]:
    index_path = library_dir / "index.json"
    if not library_dir.exists() or not index_path.exists():
        raise FileNotFoundError(
            f"Track B CC0 SFX library not mounted at '{library_dir}'. "
            "In Track A tasks, SFX and BGM must be synthesized purely via code."
        )
    data = json.loads(index_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "items" in data:
        return list(data["items"])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported index.json format at '{index_path}'.")


def _bm25_search(
    items: list[dict[str, Any]],
    query: str,
    category: str | None = None,
    max_duration_sec: float | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    filtered = []
    for item in items:
        if category and item.get("category", "").lower() != category.lower():
            continue
        dur = item.get("duration_sec")
        if max_duration_sec is not None and dur is not None and float(dur) > max_duration_sec:
            continue
        filtered.append(item)

    if not filtered:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return filtered[:top_k]

    docs = []
    df: Counter[str] = Counter()
    for item in filtered:
        blob = " ".join(
            [
                str(item.get("id", "")),
                str(item.get("category", "")),
                str(item.get("subcategory", "")),
                str(item.get("description", "")),
                " ".join(str(t) for t in item.get("tags", [])),
            ]
        )
        toks = _tokenize(blob)
        docs.append(toks)
        for tok in set(toks):
            df[tok] += 1

    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n_docs, 1)
    k1, b = 1.5, 0.75

    scored: list[tuple[float, dict[str, Any]]] = []
    for item, doc in zip(filtered, docs, strict=True):
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            num = tf[q] * (k1 + 1.0)
            den = tf[q] + k1 * (1.0 - b + b * dl / max(avgdl, 1e-6))
            score += idf * (num / den)
        if score > 0.0:
            enriched = dict(item)
            enriched["score"] = round(score, 4)
            scored.append((score, enriched))

    scored.sort(key=lambda x: (-x[0], x[1].get("id", "")))
    return [item for _, item in scored[:top_k]]


def _export_clip(
    library_dir: Path,
    items: list[dict[str, Any]],
    clip_id: str,
    out_path: Path,
    target_sr: int,
) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    match = next((it for it in items if it.get("id") == clip_id), None)
    if match is None:
        raise KeyError(f"Clip id '{clip_id}' not found in CC0 SFX index.")

    src = library_dir / match["rel_path"]
    if not src.exists():
        raise FileNotFoundError(f"Clip file missing at '{src}'.")

    wav, orig_sr = sf.read(str(src), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if int(orig_sr) != target_sr:
        g = math.gcd(int(orig_sr), target_sr)
        wav = resample_poly(wav, target_sr // g, int(orig_sr) // g).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, target_sr, subtype="PCM_16")
    return {
        "id": clip_id,
        "out_path": str(out_path.resolve()),
        "sample_rate": target_sr,
        "duration_sec": round(float(len(wav) / target_sr), 6),
        "license": match.get("license", "CC0"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track B offline CC0 SFX/Music retrieval CLI (FoleySet compatible)."
    )
    parser.add_argument(
        "--library-dir",
        type=Path,
        default=Path(DEFAULT_SFX_DIR),
        help="Read-only CC0 SFX library directory.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="Search clips by text query / category.")
    p_search.add_argument("--query", "-q", type=str, required=True)
    p_search.add_argument("--category", "-c", type=str, default=None)
    p_search.add_argument("--max-duration", type=float, default=None)
    p_search.add_argument("--top-k", "-k", type=int, default=5)

    p_export = sub.add_parser("export", help="Export a clip by id to a 48kHz PCM WAV.")
    p_export.add_argument("--id", required=True)
    p_export.add_argument("--out", type=Path, required=True)
    p_export.add_argument("--sample-rate", type=int, default=48000)

    sub.add_parser("list-categories", help="List available categories and clip counts.")

    args = parser.parse_args(argv)
    items = _load_index(args.library_dir)

    if args.cmd == "list-categories":
        counts = Counter(it.get("category", "uncategorized") for it in items)
        print(json.dumps({"total_clips": len(items), "categories": dict(counts)}, indent=2))
        return 0

    if args.cmd == "search":
        hits = _bm25_search(
            items,
            query=args.query,
            category=args.category,
            max_duration_sec=args.max_duration,
            top_k=args.top_k,
        )
        print(json.dumps({"query": args.query, "hits": hits}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "export":
        info = _export_clip(args.library_dir, items, args.id, args.out, args.sample_rate)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[sfx_search_cli] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
