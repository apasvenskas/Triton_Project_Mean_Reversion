"""
Export cached Phase 2 Gemini catalyst scores into a compact JSON lookup for QuantConnect ObjectStore.

Run locally from the repository root:
    python quantconnect/export_objectstore.py

This reads:
    data/cache/gemini_catalyst_scores.parquet
    data/cache/news_candidates.parquet

And writes:
    quantconnect/trident_gemini_scores.json

Upload `quantconnect/trident_gemini_scores.json` to your QuantConnect Organization -> Object Store
under the key `trident_gemini_scores.json` (or upload it directly alongside `main.py` in QC Cloud).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_CACHE = ROOT / "data" / "cache" / "gemini_catalyst_scores.parquet"
DEFAULT_NEWS_CACHE = ROOT / "data" / "cache" / "news_candidates.parquet"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "trident_gemini_scores.json"


def build_scores_lookup(
    gemini_path: Path = DEFAULT_GEMINI_CACHE,
    news_path: Path = DEFAULT_NEWS_CACHE,
) -> dict:
    """Build a {(symbol, entry_ts_utc): score_dict} lookup keyed as 'SYMBOL|YYYY-MM-DDTHH:MM:00Z'."""
    if not gemini_path.is_file():
        raise FileNotFoundError(f"Gemini score cache not found: {gemini_path}")

    gem = pd.read_parquet(gemini_path)
    news_counts = {}
    if news_path.is_file():
        news = pd.read_parquet(news_path)
        for row in news.itertuples(index=False):
            ts_iso = pd.Timestamp(row.entry_ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            news_counts[(str(row.symbol).upper(), ts_iso)] = int(getattr(row, "news_count", 1) or 1)

    records = {}
    for row in gem.itertuples(index=False):
        sym = str(row.symbol).upper()
        ts_iso = pd.Timestamp(row.entry_ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        key = f"{sym}|{ts_iso}"
        records[key] = {
            "n_articles": news_counts.get((sym, ts_iso), 1),
            "catalyst_type": str(row.catalyst_type),
            "sentiment_score": round(float(row.sentiment_score), 6),
            "materiality_score": round(float(row.materiality_score), 6),
            "novelty_score": round(float(row.novelty_score), 6),
            "is_oversold_overreaction": round(float(row.is_oversold_overreaction), 6),
            "is_structural_thesis_break": bool(row.is_structural_thesis_break),
        }

    return {
        "schema_version": 1,
        "prompt_version": "v1",
        "count": len(records),
        "scores": records,
    }


def main() -> int:
    payload = build_scores_lookup()
    DEFAULT_OUTPUT.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    size_kb = DEFAULT_OUTPUT.stat().st_size / 1024.0
    print(f"Exported {payload['count']} cached Gemini catalyst scores -> {DEFAULT_OUTPUT} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
