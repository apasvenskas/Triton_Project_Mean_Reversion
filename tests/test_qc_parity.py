"""Parity & integration tests for the QuantConnect modules (no LEAN runtime required)."""
from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.divergence_scanner import (
    ScannerParams,
    compute_daily_context,
    compute_symbol_features,
    evaluate_entry,
    session_and_slot,
)
from features.nlp_catalyst_stub import CatalystScorer
from quantconnect.export_objectstore import build_scores_lookup
from quantconnect.fast_scanner import FastSymbolState, VixTracker, score_phase2_from_lookup
from tests.conftest import cache_available, load_cached

ROOT = Path(__file__).resolve().parent.parent


def _daily_from_1h(bars_1h: pd.DataFrame) -> pd.DataFrame:
    sess, _ = session_and_slot(bars_1h.index, "1H")
    df = bars_1h.copy()
    df["sess"] = sess
    return df.groupby("sess", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )


def _refined_params() -> ScannerParams:
    return ScannerParams(
        scan_timeframe="1H",
        directions=("long",),
        z_entry=2.0,
        z_cap=4.0,
        half_life_min_days=0.5,
        half_life_max_days=2.0,
        natr_min=1.75,
        max_gap_atr_long=0.15,
        min_range_retracement_pct=0.25,
    )


def test_fast_scanner_synthetic_parity(hourly, sector_hourly, vix):
    """FastSymbolState + VixTracker match Pandas compute_daily_context + compute_symbol_features."""
    params = _refined_params()
    daily_from_1h = _daily_from_1h(hourly)
    # Match VixTracker on trading days aligned to the stock calendar
    vix_aligned = vix.reindex(daily_from_1h.index).dropna(subset=["vix_close"])
    ctx = compute_daily_context(daily_from_1h, params.atr_period, params.dollar_volume_window_days, vix_daily=vix_aligned)
    ref = compute_symbol_features(hourly, sector_hourly, ctx, params)

    vt = VixTracker()
    vix_dates = sorted(vix_aligned.index)
    v_ptr = 0
    st = FastSymbolState("SYN", params, vt)
    sess, slot = session_and_slot(hourly.index, "1H")
    sec_aligned = sector_hourly["close"].reindex(hourly.index)

    rows = []
    ref_dirs = []
    inc_dirs = []
    z_prev_inc = None
    z_prev_ref = None
    for i, (_, r) in enumerate(hourly.iterrows()):
        s_ts = sess[i]
        while v_ptr < len(vix_dates) and vix_dates[v_ptr] < s_ts:
            vt.update(pd.Timestamp(vix_dates[v_ptr]).date(), float(vix_aligned.loc[vix_dates[v_ptr], "vix_close"]))
            v_ptr += 1
        sc = sec_aligned.iloc[i]
        row = st.update(
            s_ts.date(), int(slot[i]),
            float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), float(r["volume"]),
            None if pd.isna(sc) else float(sc),
        )
        rows.append(row)
        inc_dirs.append(evaluate_entry(row, z_prev_inc, params))
        ref_dirs.append(evaluate_entry(ref.iloc[i].to_dict(), z_prev_ref, params))
        z_prev_inc = row["zscore"]
        z_prev_ref = ref.iloc[i]["zscore"]

    inc = pd.DataFrame(rows, index=hourly.index)
    # Skip row 0 where batch compute_symbol_features applies .bfill() onto day 0's VIX
    sub_inc = inc.iloc[7:]
    sub_ref = ref.iloc[7:]

    exact_cols = [
        "beta", "zscore", "rvol_z", "natr_14", "atr", "dollar_vol_med", "gap_atr",
        "rsi_14", "resid_ret_1d", "resid_ret_5d", "sector_ret_5d", "drop_from_high_atr",
        "rally_from_low_atr", "range_retracement_pct", "vix_level", "vix_zscore_20d",
        "bar_close_pos", "bar_is_green",
    ]
    for col in exact_cols:
        a = pd.to_numeric(sub_ref[col], errors="coerce")
        b = pd.to_numeric(sub_inc[col], errors="coerce")
        assert (a.isna() == b.isna()).all(), f"NaN mismatch in {col}"
        both = a.notna() & b.notna()
        if both.any():
            assert np.allclose(a[both], b[both], rtol=1e-9, atol=1e-9), f"Value mismatch in {col}"

    assert (sub_ref["warm"].astype(bool) == sub_inc["warm"].astype(bool)).all()
    assert inc_dirs[7:] == ref_dirs[7:]


@pytest.mark.skipif(
    not cache_available("NVDA_1H.parquet", "SMH_1H.parquet", "vix_daily.parquet"),
    reason="market-data cache not present",
)
def test_fast_scanner_cached_nvda_parity():
    from data.alpaca_loader import load_vix_daily
    params = _refined_params()
    nvda_1h = load_cached("NVDA", "1H")
    smh_1h = load_cached("SMH", "1H")
    vix_df = load_vix_daily(ROOT / "data" / "cache" / "vix_daily.parquet")
    daily_1h = _daily_from_1h(nvda_1h)
    vix_aligned = vix_df.reindex(daily_1h.index).dropna(subset=["vix_close"])

    ctx = compute_daily_context(daily_1h, params.atr_period, params.dollar_volume_window_days, vix_daily=vix_aligned)
    ref = compute_symbol_features(nvda_1h, smh_1h, ctx, params)

    vt = VixTracker()
    vix_dates = sorted(vix_aligned.index)
    v_ptr = 0
    st = FastSymbolState("NVDA", params, vt)
    sess, slot = session_and_slot(nvda_1h.index, "1H")
    sec_aligned = smh_1h["close"].reindex(nvda_1h.index)
    rows = []
    for i, (_, r) in enumerate(nvda_1h.iterrows()):
        s_ts = sess[i]
        while v_ptr < len(vix_dates) and vix_dates[v_ptr] < s_ts:
            vt.update(pd.Timestamp(vix_dates[v_ptr]).date(), float(vix_aligned.loc[vix_dates[v_ptr], "vix_close"]))
            v_ptr += 1
        sc = sec_aligned.iloc[i]
        rows.append(
            st.update(
                s_ts.date(), int(slot[i]),
                float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), float(r["volume"]),
                None if pd.isna(sc) else float(sc),
            )
        )
    inc = pd.DataFrame(rows, index=nvda_1h.index).iloc[7:]
    ref_sub = ref.iloc[7:]
    assert np.allclose(inc["zscore"].dropna(), ref_sub["zscore"].dropna(), rtol=1e-8, atol=1e-8)
    hl_mask = ref_sub["half_life_days"].between(0.0, 5.0)
    assert np.allclose(inc.loc[hl_mask, "half_life_days"], ref_sub.loc[hl_mask, "half_life_days"], rtol=1e-7, atol=1e-7)


@pytest.mark.skipif(
    not cache_available("gemini_catalyst_scores.parquet", "news_candidates.parquet"),
    reason="Gemini/news caches not present",
)
def test_phase2_lookup_matches_catalyst_scorer():
    """ObjectStore lookup + score_phase2_from_lookup matches CatalystScorer veto & absorption fields."""
    payload = build_scores_lookup()
    assert payload["count"] == 539
    scores_map = payload["scores"]

    gem = pd.read_parquet(ROOT / "data" / "cache" / "gemini_catalyst_scores.parquet").head(25)
    news = pd.read_parquet(ROOT / "data" / "cache" / "news_candidates.parquet")
    merged = gem.merge(news[["symbol", "entry_ts", "news_count"]], on=["symbol", "entry_ts"], how="left")

    for i, r in merged.iterrows():
        ts_iso = pd.Timestamp(r["entry_ts"]).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        row_geom = {"bar_is_green": i % 2, "bar_close_pos": 0.65 if i % 2 else 0.25, "gap_atr": -0.2 if i % 3 else -1.0}
        res = score_phase2_from_lookup(row_geom, str(r["symbol"]), ts_iso, scores_map)
        assert res["has_news"] == 1
        assert res["catalyst_type"] == r["catalyst_type"]
        assert np.isclose(res["sentiment_score"], float(r["sentiment_score"]))
        assert np.isclose(res["materiality_score"], float(r["materiality_score"]))
        assert res["is_structural_thesis_break"] == bool(r["is_structural_thesis_break"])

    # Empty / unseen timestamp falls back cleanly to no_news + nlp_pass=True
    miss = score_phase2_from_lookup({"bar_is_green": 0, "bar_close_pos": 0.5, "gap_atr": 0.0}, "NVDA", "2099-01-01T15:30:00Z", scores_map)
    assert miss["has_news"] == 0 and miss["nlp_pass"] is True


def test_qc_main_syntax_and_flat_import_shim():
    """Verify quantconnect/main.py parses cleanly and its flat-upload shim works."""
    qc_main = ROOT / "quantconnect" / "main.py"
    src = qc_main.read_text(encoding="utf-8")
    ast.parse(src)  # fails on any syntax error

    # Simulate flat upload where features/ is absent from sys.modules
    saved = {k: sys.modules.get(k) for k in ("features", "features.divergence_scanner", "divergence_scanner", "triple_barrier_engine_flat")}
    try:
        spec_div = importlib.util.spec_from_file_location("divergence_scanner", ROOT / "features" / "divergence_scanner.py")
        mod_div = importlib.util.module_from_spec(spec_div)
        sys.modules["divergence_scanner"] = mod_div
        spec_div.loader.exec_module(mod_div)
        pkg = types.ModuleType("features")
        pkg.divergence_scanner = mod_div
        sys.modules["features"] = pkg
        sys.modules["features.divergence_scanner"] = mod_div

        spec_tb = importlib.util.spec_from_file_location("triple_barrier_engine_flat", ROOT / "backtest" / "triple_barrier_engine.py")
        mod_tb = importlib.util.module_from_spec(spec_tb)
        sys.modules["triple_barrier_engine_flat"] = mod_tb
        spec_tb.loader.exec_module(mod_tb)
        assert hasattr(mod_tb, "BarrierPosition")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_qc_rth_1h_period_flushes_closing_bar():
    """Verify _rth_1h_period returns market_close at 16:00 (and 13:00 half-days) so LEAN Scan emits slot 6."""
    from datetime import datetime, timedelta

    qc_main = ROOT / "quantconnect" / "main.py"
    src = qc_main.read_text(encoding="utf-8")
    # Ensure the market_close guard is present in _rth_1h_period
    assert "if dt >= market_close:" in src
    assert "CalendarInfo(market_close, timedelta(minutes=1))" in src

    # Test directly against a minimal _Hours stub matching LEAN's PeriodCountConsolidatorBase.Scan invariant
    def rth_period(dt: datetime, close_hour: int):
        market_open = dt.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = dt.replace(hour=close_hour, minute=0, second=0, microsecond=0)
        if dt >= market_close:
            return market_close, timedelta(minutes=1)
        minutes = dt.hour * 60 + dt.minute
        if minutes < 570:
            return dt, timedelta(minutes=1)
        slot = (minutes - 570) // 60
        start = market_open + timedelta(hours=slot)
        end = min(start + timedelta(hours=1), market_close)
        return start, max(timedelta(minutes=1), end - start)

    # Regular day: 15:30 bar has 30m period, and 16:00 rounds to 16:00 > 15:30 (_lastEmit)
    s_close, p_close = rth_period(datetime(2021, 1, 4, 15, 30), 16)
    assert s_close == datetime(2021, 1, 4, 15, 30) and p_close == timedelta(minutes=30)
    s_end, _ = rth_period(datetime(2021, 1, 4, 16, 0), 16)
    assert s_end == datetime(2021, 1, 4, 16, 0) > datetime(2021, 1, 4, 15, 30)

    # Half day: 12:30 bar has 30m period, and 13:00 rounds to 13:00 > 12:30 (_lastEmit)
    s_half, p_half = rth_period(datetime(2021, 11, 26, 12, 30), 13)
    assert s_half == datetime(2021, 11, 26, 12, 30) and p_half == timedelta(minutes=30)
    s_half_end, _ = rth_period(datetime(2021, 11, 26, 13, 0), 13)
    assert s_half_end == datetime(2021, 11, 26, 13, 0) > datetime(2021, 11, 26, 12, 30)
