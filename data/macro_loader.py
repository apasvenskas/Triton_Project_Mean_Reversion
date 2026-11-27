"""
Project Trident v3 - long-history macro & VIX term-structure loader for statistical regime training.

Reads local SPY_1D + vix_daily caches cleanly and optionally augments pre-2018-10 SPY + CBOE VIX term structure
(^VIX, ^VIX3M, ^VIX6M, ^VIX9D from 2007-01-01) via yfinance into version_3/data/cache/macro_regime.parquet.
Never writes outside version_3/ and always degrades deterministically to offline fallback when network is absent
or offline=True with no cached macro file.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("trident")
TZ_ET = "America/New_York"


def _norm_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ_ET).tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def _extract_vix_series(vix_daily: Optional[pd.DataFrame]) -> pd.Series:
    if vix_daily is None or vix_daily.empty:
        return pd.Series(dtype=float)
    vn = _norm_df(vix_daily)
    col = "vix_level" if "vix_level" in vn.columns else ("vix_close" if "vix_close" in vn.columns else "close")
    if col not in vn.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(vn[col], errors="coerce").dropna()


def _fetch_yfinance_macro(start: str, end: str) -> Optional[dict]:
    try:
        import yfinance as yf
    except Exception as exc:
        logger.warning("yfinance unavailable for macro regime download: %s", exc)
        return None
    end_dl = (pd.Timestamp(end) + pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    try:
        spy = yf.download("SPY", start=start, end=end_dl, progress=False, auto_adjust=True)
        vix_raw = yf.download(["^VIX", "^VIX3M", "^VIX6M", "^VIX9D"], start=start, end=end_dl,
                              progress=False, auto_adjust=False)
    except Exception as exc:
        logger.warning("macro yfinance fetch failed (%s) - using offline fallback", exc)
        return None
    if spy is None or spy.empty:
        return None

    spy = _norm_df(spy)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = [str(c[0]).lower() for c in spy.columns]
    else:
        spy.columns = [str(c).lower() for c in spy.columns]
    req = [c for c in ("open", "high", "low", "close") if c in spy.columns]
    if len(req) < 4:
        return None
    spy = spy.dropna(subset=["open", "high", "low", "close"])

    vix_map: Dict[str, pd.Series] = {}
    if vix_raw is not None and not vix_raw.empty:
        vix_raw = _norm_df(vix_raw)
        if isinstance(vix_raw.columns, pd.MultiIndex) and "Close" in vix_raw.columns.get_level_values(0):
            cl = vix_raw["Close"]
            for sym, col_out in (("^VIX", "vix"), ("^VIX3M", "vix3m"), ("^VIX6M", "vix6m"), ("^VIX9D", "vix9d")):
                if sym in cl.columns:
                    vix_map[col_out] = pd.to_numeric(cl[sym], errors="coerce").dropna()
    return {"spy": spy, "vix_map": vix_map}


def _splice_spy_and_vix(
    yf_spy: Optional[pd.DataFrame],
    vix_map: Dict[str, pd.Series],
    spy_d1: pd.DataFrame,
    vix_daily: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, dict]:
    d1 = _norm_df(spy_d1)
    d1_ohlcv = d1[[c for c in ("open", "high", "low", "close", "volume") if c in d1.columns]].astype(float)
    d1_start = d1_ohlcv.index.min()

    if yf_spy is not None and not yf_spy.empty:
        yf = _norm_df(yf_spy)
        overlap = yf.index.intersection(d1_ohlcv.index)
        if len(overlap) > 0:
            anc = overlap[0]
            scale = float(d1_ohlcv.loc[anc, "close"]) / float(yf.loc[anc, "close"])
            pre = yf.loc[yf.index < d1_start].copy()
            for col in ("open", "high", "low", "close"):
                pre[col] = pre[col].astype(float) * scale
            if "volume" not in pre.columns:
                pre["volume"] = np.nan
            ohlcv = pd.concat([pre[d1_ohlcv.columns], d1_ohlcv], axis=0).sort_index()
        else:
            ohlcv = d1_ohlcv.copy()
        source = "yfinance_spliced"
    else:
        ohlcv = d1_ohlcv.copy()
        source = "offline_fallback"

    out = ohlcv.copy()
    cal = out.index
    v_loc = _extract_vix_series(vix_daily)

    yf_vix = vix_map.get("vix", pd.Series(dtype=float)).reindex(cal).ffill(limit=3)
    if len(v_loc):
        v_re = v_loc.reindex(cal).ffill(limit=3)
        out["vix"] = v_re.combine_first(yf_vix)
    else:
        out["vix"] = yf_vix

    for name in ("vix3m", "vix6m", "vix9d"):
        s = vix_map.get(name, pd.Series(dtype=float))
        out[name] = s.reindex(cal).ffill(limit=3) if len(s) else np.nan

    out = out.dropna(subset=["open", "high", "low", "close", "vix"]).sort_index()
    meta = {
        "source": source,
        "start": str(out.index.min().date()) if len(out) else None,
        "end": str(out.index.max().date()) if len(out) else None,
        "rows": int(len(out)),
        "spy_d1_start": str(d1_start.date()),
        "has_vix3m": bool(out["vix3m"].notna().sum() >= 63),
        "has_vix6m": bool(out["vix6m"].notna().sum() >= 63),
        "has_vix9d": bool(out["vix9d"].notna().sum() >= 63),
    }
    return out, meta


def load_or_fetch_macro_regime(
    cache_path: Path,
    spy_d1: pd.DataFrame,
    vix_daily: Optional[pd.DataFrame] = None,
    start: str = "2007-01-01",
    end: Optional[str] = "2026-10-30",
    offline: bool = False,
    refresh: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """Load cached long-history macro dataframe or fetch via yfinance (fallback cleanly when offline).

    Strict causality guarantee:
    - Any dates on or after `spy_d1.index.min()` overwrite OHLCV with caller's `spy_d1` bars (so mutation tests on
      `d1` after `t` never leak cached future bars and match backtest bars identically).
    - If `vix_daily` is provided, caller's `vix_daily` updates matching dates identically.
    - Returns dataframe truncated strictly to `<= pd.Timestamp(end)` when `end` is set.
    """
    cache_path = Path(cache_path)
    meta_path = cache_path.with_name("macro_regime_meta.json")
    d1 = _norm_df(spy_d1)
    d1_start = d1.index.min()

    base: Optional[pd.DataFrame] = None
    meta: dict = {}
    if cache_path.is_file() and not refresh:
        base = _norm_df(pd.read_parquet(cache_path))
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text())
            except Exception:
                meta = {}
    elif not offline:
        dl_end = end or "2026-11-15"
        dl = _fetch_yfinance_macro(start=start, end=dl_end)
        if dl is not None:
            base, meta = _splice_spy_and_vix(dl["spy"], dl["vix_map"], d1, vix_daily)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            base.to_parquet(cache_path)
            meta_path.write_text(json.dumps(meta, indent=2))
            logger.info("wrote macro regime cache (%s -> %s, %d rows, has_vix3m=%s) -> %s",
                        meta["start"], meta["end"], meta["rows"], meta["has_vix3m"], cache_path)

    if base is None:
        base, meta = _splice_spy_and_vix(None, {}, d1, vix_daily)
        if not meta_path.is_file() and not offline:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, indent=2))

    # Overlay caller's current spy_d1 & vix_daily cleanly so causality tests / bar mutations propagate strictly
    out = base.copy()
    if not d1.empty:
        pre = out.loc[out.index < d1_start].copy()
        d1_cols = [c for c in ("open", "high", "low", "close", "volume") if c in d1.columns]
        post = pd.DataFrame(index=d1.index)
        for c in out.columns:
            post[c] = d1[c].astype(float) if c in d1_cols else out[c].reindex(d1.index).astype(float)
        if not pre.empty:
            out = pd.concat([pre[out.columns], post[out.columns]], axis=0).sort_index()
        else:
            out = post
    v_loc = _extract_vix_series(vix_daily)
    if not v_loc.empty:
        common = out.index.intersection(v_loc.index)
        if len(common):
            out.loc[common, "vix"] = v_loc.loc[common].to_numpy(float)

    if end is not None:
        cut = pd.Timestamp(end).normalize()
        out = out.loc[out.index <= cut].copy()
    out = out.dropna(subset=["open", "high", "low", "close", "vix"])
    meta = dict(meta)
    meta["has_vix3m"] = bool("vix3m" in out.columns and out["vix3m"].notna().sum() >= 63)
    meta["end_sliced"] = str(out.index.max().date()) if len(out) else None
    meta["rows_sliced"] = int(len(out))
    return out, meta
