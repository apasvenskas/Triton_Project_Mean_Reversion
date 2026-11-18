"""Zero look-ahead: every long-horizon feature on a bar depends only on data that existed at that bar,
an intraday bar sees the PRIOR session's daily context, and extra daily warm-up cannot move Sleeve 1."""
import numpy as np
import pandas as pd
import pytest

from features.divergence_scanner import (AUX_EVENT_COLUMNS, FEATURE_COLUMNS, LONGTERM_CTX_COLUMNS,
                                         LONGTERM_FEATURE_COLUMNS, LT_MIN_PERIODS, SWING_COLUMNS, ScannerParams,
                                         compute_daily_context, compute_symbol_features, long_term_structure,
                                         vix_stress_features)

CORE = ["atr", "natr_14", "dollar_vol_med", "gap_atr", "vix_level", "vix_zscore_20d"]
P1H = ScannerParams(scan_timeframe="1H", min_dollar_volume=1e6)
P1D = ScannerParams(scan_timeframe="1D", min_dollar_volume=1e6)


def same(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())


@pytest.mark.parametrize("t", [70, 251, 252, 400, 503, 504, 650, 899])
def test_daily_context_is_causal(daily, vix, t):
    """Row t of the context is identical whether or not the bars after t exist."""
    full = compute_daily_context(daily, vix_daily=vix)
    cut = compute_daily_context(daily.iloc[:t + 1], vix_daily=vix.iloc[:t + 1])
    for col in CORE + LONGTERM_CTX_COLUMNS:
        assert same(full[col].iloc[t], cut[col].iloc[-1]), col


def test_long_term_structure_definitions(daily):
    lt = long_term_structure(daily, peak_lookback_days=504)
    t = 600
    w252, w504 = daily.iloc[t - 251:t + 1], daily.iloc[t - 503:t + 1]
    c = daily["close"].iloc[t]
    assert lt["peak_252d"].iloc[t] == w252["high"].max() and lt["peak_504d"].iloc[t] == w504["high"].max()
    assert lt["low_252d"].iloc[t] == w252["low"].min()
    assert lt["drawdown_from_peak_252d"].iloc[t] == pytest.approx(c / w252["high"].max() - 1.0)
    assert lt["drawdown_from_peak_504d"].iloc[t] == pytest.approx(c / w504["high"].max() - 1.0)
    assert lt["rebound_from_52w_low"].iloc[t] == pytest.approx(c / w252["low"].min() - 1.0)
    assert lt["days_since_peak_252d"].iloc[t] == 251 - int(np.argmax(w252["high"].to_numpy()))
    assert lt["lt_swing_peak"].iloc[t] == lt["peak_504d"].iloc[t]
    assert lt["lt_hist_days"].iloc[t] == t + 1
    assert lt["drawdown_from_peak_252d"].max() <= 0.0 and lt["rebound_from_52w_low"].min() >= 0.0
    # rolling extremes report from LT_MIN_PERIODS sessions, and nothing is NaN / inf after that
    assert lt["peak_252d"].iloc[:LT_MIN_PERIODS - 1].isna().all()
    assert np.isfinite(lt.iloc[LT_MIN_PERIODS - 1:].to_numpy()).all()
    # peak_lookback_days = 0 -> all-time (cumulative) peak
    cum = long_term_structure(daily, peak_lookback_days=0)
    assert cum["lt_swing_peak"].iloc[t] == daily["high"].iloc[:t + 1].max()
    assert (cum["lt_swing_peak"].dropna().diff().dropna() >= 0).all()


def test_vix_stress_definitions(vix):
    s = vix_stress_features(vix["vix_level"], vix["vix_high"])
    t = 440
    assert s["vix_rolling_max_20d"].iloc[t] == vix["vix_high"].iloc[t - 19:t + 1].max()
    assert s["vix_close_max_20d"].iloc[t] == vix["vix_level"].iloc[t - 19:t + 1].max()
    win = vix["vix_level"].iloc[t - 251:t + 1]
    assert s["vix_pct_252d"].iloc[t] == pytest.approx(win.rank(pct=True).iloc[-1])
    assert set(s["vix_regime"].unique()) <= {0.0, 1.0, 2.0, 3.0, 4.0}
    lvl = vix["vix_level"]
    assert ((s["vix_regime"] == 4.0) == (lvl >= 50.0)).all() and ((s["vix_regime"] == 0.0) == (lvl < 20.0)).all()
    curl = (lvl < lvl.shift(1)) & (lvl < vix["vix_high"].rolling(5, min_periods=1).max())
    assert (s["vix_curl_down"] == curl.astype(float)).all()
    assert (s["vix_peak_reversal"] == (curl & (s["vix_rolling_max_20d"] >= 50.0)).astype(float)).all()
    assert s["vix_peak_reversal"].sum() > 0
    assert s["vix_pct_252d"].iloc[:125].isna().all() and s["vix_pct_252d"].iloc[125:].between(0, 1).all()


def test_intraday_bars_see_only_the_prior_session(daily, sector_daily, hourly, sector_hourly, vix):
    """1H scan: the long-horizon columns on session D equal the daily context of session D-1 ..."""
    ctx = compute_daily_context(daily, vix_daily=vix)
    f = compute_symbol_features(hourly, sector_hourly, ctx, P1H)
    sessions = daily.index
    for k in (300, 430, 431, 600):
        rows = f[f["session"] == sessions[k]]
        assert len(rows) == 7
        for col in LONGTERM_CTX_COLUMNS:
            assert (rows[col] == ctx[col].iloc[k - 1]).all(), col
    # ... and therefore do not move when session D's own daily bar (and everything after it) is rewritten
    k = 430
    shocked, shocked_vix = daily.copy(), vix.copy()
    shocked.iloc[k:, :4] *= 3.0
    shocked_vix.iloc[k:] = shocked_vix.iloc[k:] * 4.0
    f2 = compute_symbol_features(hourly, sector_hourly, compute_daily_context(shocked, vix_daily=shocked_vix), P1H)
    before = f["session"] <= sessions[k]
    for col in LONGTERM_CTX_COLUMNS + ["atr", "natr_14", "vix_level"]:
        assert same(f.loc[before, col], f2.loc[before, col]), col
    assert not same(f.loc[~before, "drawdown_from_peak_252d"], f2.loc[~before, "drawdown_from_peak_252d"])


def test_daily_bars_use_their_own_completed_session(daily, sector_daily, vix):
    ctx = compute_daily_context(daily, vix_daily=vix)
    f = compute_symbol_features(daily, sector_daily, ctx, P1D)
    for col in LONGTERM_CTX_COLUMNS:
        assert same(f[col], ctx[col]), col
    sma = daily["close"].rolling(10, min_periods=10).mean()
    assert same(f["close_vs_sma"], daily["close"] / sma - 1.0)


@pytest.mark.parametrize("tf", ["1H", "1D"])
def test_feature_panel_is_truncation_invariant(tf, daily, sector_daily, hourly, sector_hourly, vix):
    """Every exported column on the last bar of a truncated history equals the same bar of the full history."""
    params = P1H if tf == "1H" else P1D
    bars, sector = (hourly, sector_hourly) if tf == "1H" else (daily, sector_daily)
    full = compute_symbol_features(bars, sector, compute_daily_context(daily, vix_daily=vix), params)
    cols = FEATURE_COLUMNS + SWING_COLUMNS + AUX_EVENT_COLUMNS
    for day_i in (350, 445, 700):
        n_bars = (day_i + 1) * params.bars_per_day
        d_cut, v_cut = daily.iloc[:day_i + 1], vix.iloc[:day_i + 1]
        cut = compute_symbol_features(bars.iloc[:n_bars], sector.iloc[:n_bars],
                                      compute_daily_context(d_cut, vix_daily=v_cut), params)
        for col in cols:
            assert same(full[col].iloc[n_bars - 1], cut[col].iloc[-1]), (tf, day_i, col)


def test_no_nan_or_inf_after_warmup(daily, sector_daily, hourly, sector_hourly, vix):
    for params, bars, sector in ((P1H, hourly, sector_hourly), (P1D, daily, sector_daily)):
        f = compute_symbol_features(bars, sector, compute_daily_context(daily, vix_daily=vix), params)
        warm = f[f["lt_hist_days"] >= LT_MIN_PERIODS + 1]
        assert len(warm) > 0.8 * len(f)
        vals = warm[LONGTERM_FEATURE_COLUMNS + ["lt_swing_peak", "drawdown_from_lt_peak"]].to_numpy(dtype=float)
        assert np.isfinite(vals).all()


def test_extra_daily_warmup_cannot_move_the_tactical_sleeve(daily, vix):
    """core_start pins ATR / NATR / gap / dollar volume / VIX level to the short window, bit for bit."""
    start = daily.index[300]
    short = compute_daily_context(daily.loc[start:], vix_daily=vix)
    long_ = compute_daily_context(daily, vix_daily=vix, core_start=start)
    for col in CORE:
        assert same(short[col], long_.loc[start:, col]), col
        assert long_.loc[:daily.index[299], col].isna().all()
    # without core_start the Wilder ATR seed moves (this is exactly what the argument protects against)
    unpinned = compute_daily_context(daily, vix_daily=vix)
    assert not same(short["atr"].iloc[:60], unpinned.loc[start:, "atr"].iloc[:60])
    # the long-term columns, by contrast, DO use the longer history
    assert long_.loc[start, "lt_hist_days"] == 301 and short.loc[start, "lt_hist_days"] == 1
    assert np.isfinite(long_.loc[start, "drawdown_from_peak_252d"]) and np.isnan(short.loc[start, "drawdown_from_peak_252d"])


def test_realised_vol_fallback_without_vix(daily):
    ctx = compute_daily_context(daily)
    assert np.isfinite(ctx[["vix_high", "vix_rolling_max_20d", "vix_pct_252d", "vix_regime"]].to_numpy()).all()
