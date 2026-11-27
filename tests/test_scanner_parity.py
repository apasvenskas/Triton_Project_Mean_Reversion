"""Scalar evaluate_entry == vectorised entry_direction_vectorized for every signal mode / overlay,
and the existing profiles are untouched by the dual-sleeve fields."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

import config
from features.divergence_scanner import (ScannerParams, apply_signal_cooldown, compute_daily_context,
                                         compute_symbol_features, entry_direction_vectorized, evaluate_entry,
                                         generate_candidates)
from tests.conftest import cache_available, load_cached

OVERLAY_DEFAULTS = dict(signal_mode="zscore", max_drawdown_from_peak=None, min_drawdown_from_peak=None,
                        peak_lookback_days=504, vix_min_level=None, vix_use_intraday_high=False,
                        require_vix_reversal=False, vix_max_for_entry=None, require_trend_stabilization=False,
                        stabilization_sma_bars=10, signal_cooldown_days=0)


def scalar_directions(f: pd.DataFrame, params: ScannerParams) -> np.ndarray:
    """What a live loop would do: one bar at a time, carrying only z_prev and the last signal's session."""
    out = np.zeros(len(f), dtype=np.int64)
    sess = pd.factorize(pd.DatetimeIndex(f["session"].to_numpy()), sort=True)[0]
    z_prev, last = None, None
    for i, row in enumerate(f.to_dict("records")):
        since = None if last is None else int(sess[i] - last)
        d = evaluate_entry(row, z_prev, params, sessions_since_signal=since)
        if d != 0:
            last = sess[i]
        out[i] = d
        z_prev = row["zscore"]
    return out


def panel(bars, sector, daily, vix, params):
    ctx = compute_daily_context(daily, params.atr_period, params.dollar_volume_window_days, vix_daily=vix,
                                peak_lookback_days=params.peak_lookback_days)
    return compute_symbol_features(bars, sector, ctx, params)


BASE = dict(min_dollar_volume=1e6, natr_min=0.0, natr_max=50.0, half_life_max_days=50.0)
ZSCORE_SETS = {
    "plain": dict(z_entry=1.0),
    "level_capped": dict(z_entry=1.0, trigger="level", z_cap=3.0, max_gap_atr_long=0.5, min_gap_atr_short=-0.5,
                         min_range_retracement_pct=0.2, rvol_z_min=-2.0, rvol_z_max=3.0),
    "crisis_guard": dict(z_entry=1.0, vix_max_for_entry=30.0),
    "crisis_guard_intraday": dict(z_entry=1.0, vix_max_for_entry=35.0, vix_use_intraday_high=True),
    "all_overlays_cooldown": dict(z_entry=0.8, trigger="level", max_drawdown_from_peak=-0.10, min_drawdown_from_peak=-0.90,
                                  vix_min_level=20.0, vix_max_for_entry=60.0, require_trend_stabilization=True,
                                  signal_cooldown_days=7),
    "long_only_cooldown": dict(z_entry=1.0, directions=("long",), signal_cooldown_days=3),
}
CAPITULATION_SETS = {
    "drawdown": dict(max_drawdown_from_peak=-0.45),
    "drawdown_floor_stab_cool": dict(max_drawdown_from_peak=-0.40, min_drawdown_from_peak=-0.70,
                                     require_trend_stabilization=True, signal_cooldown_days=20),
    "drawdown_alltime_peak": dict(max_drawdown_from_peak=-0.45, peak_lookback_days=0, signal_cooldown_days=40),
    "vix_close": dict(vix_min_level=40.0),
    "vix_high_cool": dict(vix_min_level=50.0, vix_use_intraday_high=True, signal_cooldown_days=40),
    "vix_reversal": dict(vix_min_level=50.0, vix_use_intraday_high=True, require_vix_reversal=True, signal_cooldown_days=40),
    "vix_reversal_close": dict(vix_min_level=35.0, require_vix_reversal=True, signal_cooldown_days=20),
    "both_triggers": dict(vix_min_level=35.0, max_drawdown_from_peak=-0.30, signal_cooldown_days=10),
}


@pytest.mark.parametrize("name", sorted(ZSCORE_SETS))
@pytest.mark.parametrize("tf", ["1H", "1D"])
def test_zscore_mode_parity(name, tf, daily, sector_daily, hourly, sector_hourly, vix):
    params = ScannerParams(scan_timeframe=tf, **{**BASE, **ZSCORE_SETS[name]})
    bars, sector = (hourly, sector_hourly) if tf == "1H" else (daily, sector_daily)
    f = panel(bars, sector, daily, vix, params)
    vec = entry_direction_vectorized(f, params).to_numpy()
    assert np.array_equal(vec, scalar_directions(f, params))
    assert (vec != 0).sum() > 0, "parity on an empty signal set proves nothing"


@pytest.mark.parametrize("name", sorted(CAPITULATION_SETS))
@pytest.mark.parametrize("tf", ["1H", "1D"])
def test_capitulation_mode_parity(name, tf, daily, sector_daily, hourly, sector_hourly, vix):
    params = ScannerParams(scan_timeframe=tf, signal_mode="capitulation", directions=("long",),
                           **{**BASE, **CAPITULATION_SETS[name]})
    bars, sector = (hourly, sector_hourly) if tf == "1H" else (daily, sector_daily)
    f = panel(bars, sector, daily, vix, params)
    vec = entry_direction_vectorized(f, params).to_numpy()
    assert np.array_equal(vec, scalar_directions(f, params))
    assert (vec != 0).sum() > 0
    assert set(np.unique(vec)) <= {0, 1}, "capitulation mode is long-only"


def test_parity_with_missing_inputs(daily, sector_daily, vix):
    """NaN / inf in an enabled filter's input must fail in both twins (not pass in one of them)."""
    params = ScannerParams(scan_timeframe="1D", signal_mode="capitulation", directions=("long",),
                           max_drawdown_from_peak=-0.30, vix_min_level=20.0, require_trend_stabilization=True, **BASE)
    f = panel(daily, sector_daily, daily, vix, params).copy()
    rng = np.random.default_rng(5)
    for col in ("drawdown_from_lt_peak", "vix_level", "close_vs_sma", "atr", "natr_14", "dollar_vol_med"):
        f.loc[f.index[rng.choice(len(f), 40, replace=False)], col] = np.nan
        f.loc[f.index[rng.choice(len(f), 10, replace=False)], col] = np.inf
    assert np.array_equal(entry_direction_vectorized(f, params).to_numpy(), scalar_directions(f, params))


def test_cooldown_spacing_and_causality(daily, sector_daily, vix):
    params = ScannerParams(scan_timeframe="1D", signal_mode="capitulation", directions=("long",),
                           max_drawdown_from_peak=-0.30, signal_cooldown_days=25, **BASE)
    f = panel(daily, sector_daily, daily, vix, params)
    d = entry_direction_vectorized(f, params)
    pos = np.flatnonzero(d.to_numpy() != 0)
    assert len(pos) >= 3 and (np.diff(pos) >= 25).all()
    # causal: truncating the panel never changes the signals that were already decided
    cut = pos[2] + 1
    assert np.array_equal(entry_direction_vectorized(f.iloc[:cut], params).to_numpy(), d.to_numpy()[:cut])
    raw = pd.Series([1, 1, 0, 1, 1, 1], index=range(6))
    sess = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"]))
    assert apply_signal_cooldown(raw, sess, 3).tolist() == [1, 0, 0, 1, 0, 0]
    assert apply_signal_cooldown(raw, sess, 0).tolist() == raw.tolist()


def test_existing_profiles_untouched():
    for name in ("base", "refined"):
        p = config.SCANNER_PROFILES[name]
        for field, default in OVERLAY_DEFAULTS.items():
            assert getattr(p, field) == default, f"{name}.{field} changed"
        assert not p.has_overlays and p.scan_timeframe == "1H"
    r = config.SCANNER_PROFILES["refined"]
    assert (r.directions, r.z_entry, r.z_cap, r.half_life_min_days, r.half_life_max_days, r.natr_min,
            r.max_gap_atr_long, r.min_range_retracement_pct) == (("long",), 2.0, 4.0, 0.5, 2.0, 1.75, 0.15, 0.25)
    assert config.NLP_PROMPT_VERSION == "v1" and config.WARMUP_CALENDAR_DAYS == 160
    assert config.PORTFOLIO.active is False and config.ML_EXTRA_FEATURES == ()


def test_sleeve2_profiles_and_validation():
    etf, stock = config.SCANNER_PROFILES["capitulation_etf"], config.SCANNER_PROFILES["capitulation_stock"]
    for p in (etf, stock):
        assert p.scan_timeframe == "1D" and p.signal_mode == "capitulation" and p.directions == ("long",)
        assert 20 <= p.signal_cooldown_days <= 60
    assert etf.vix_min_level == 50.0 and etf.max_drawdown_from_peak is None
    assert stock.max_drawdown_from_peak == -0.45 and stock.vix_min_level is None and stock.peak_lookback_days == 504
    with pytest.raises(ValueError):
        ScannerParams(signal_mode="capitulation", directions=("long",))                 # no trigger
    with pytest.raises(ValueError):
        ScannerParams(signal_mode="capitulation", vix_min_level=50.0)                   # not long-only
    with pytest.raises(ValueError):
        ScannerParams(require_vix_reversal=True)                                        # reversal without a level
    with pytest.raises(ValueError):
        ScannerParams(max_drawdown_from_peak=0.45)                                      # sign error
    with pytest.raises(ValueError):
        ScannerParams(max_drawdown_from_peak=-0.5, min_drawdown_from_peak=-0.3)         # empty band


def test_candidates_enter_next_session_on_daily_scan(daily, sector_daily, vix):
    params = dataclasses.replace(config.SCANNER_PROFILES["capitulation_stock"], min_dollar_volume=1e6)
    f = panel(daily, sector_daily, daily, vix, params)
    ev = generate_candidates("SYN", f, params)
    assert len(ev) > 0 and (ev["entry_slot"] == 0).all()
    assert (pd.to_datetime(ev["entry_session"]) > pd.to_datetime(ev["signal_session"])).all()
    assert (ev["drawdown_from_lt_peak"] <= -0.45).all() and (ev["close_vs_sma"] > 0).all()
    for col in ("lt_swing_peak", "drawdown_from_peak_504d", "vix_regime", "lt_hist_days"):
        assert col in ev.columns and np.isfinite(ev[col]).all()


@pytest.mark.skipif(not cache_available("NVDA_1H.parquet", "NVDA_1D.parquet", "SMH_1H.parquet", "SMH_1D.parquet",
                                        "SPY_1D.parquet", "vix_daily.parquet"), reason="market-data cache not present")
@pytest.mark.parametrize("profile,tf", [("refined", "1H"), ("base", "1H"), ("capitulation_stock", "1D"),
                                        ("capitulation_etf", "1D")])
def test_parity_on_cached_bars(profile, tf):
    from data.alpaca_loader import load_vix_daily
    params = config.SCANNER_PROFILES[profile]
    vix = load_vix_daily(config.VIX_CACHE_FILE, read_fallback=config.SHARED_CACHE_DIR / "vix_daily.parquet")
    sym, sec = ("SPY", "SPY") if profile == "capitulation_etf" else ("NVDA", "SMH")
    d = load_cached(sym, "1D")
    f = panel(load_cached(sym, tf), load_cached(sec, tf), d, vix, params)
    for p in (params, dataclasses.replace(params, vix_max_for_entry=40.0, signal_cooldown_days=5)):
        if p.vix_min_level is not None:
            p = dataclasses.replace(p, vix_max_for_entry=None)
        vec = entry_direction_vectorized(f, p).to_numpy()
        assert np.array_equal(vec, scalar_directions(f, p))
    assert (entry_direction_vectorized(f, params) != 0).sum() > 0
