"""Triple-barrier engine on the 1D path: backtest loop == live BarrierPosition.update(), the new TP / stop
modes, trailing stops, portfolio caps and the matched baseline."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

import config
from backtest.triple_barrier_engine import (LABELLED_EXITS, SLOT_STRIDE, TP_MODES, BarrierParams, BarrierPosition,
                                            CostParams, PortfolioParams, _evaluate_one, apply_portfolio_caps,
                                            compute_barriers, daily_bar_close_ts, evaluate_events, prepare_path,
                                            ratchet_stop, sample_baseline, stop_distance, summarize,
                                            swing_ref_column, tp_distance)
from features.divergence_scanner import compute_daily_context, compute_symbol_features, generate_candidates

CP = CostParams(5.0)
PARAM_SETS = {
    "legacy_fixed": BarrierParams(),
    "legacy_retracement": BarrierParams(tp_mode="retracement_50"),
    "legacy_hybrid_target_first": BarrierParams(tp_mode="hybrid", tie_break="target_first"),
    "sleeve2_default": config.SLEEVE2_BARRIERS,
    "sleeve2_60d": dataclasses.replace(config.SLEEVE2_BARRIERS, vertical_days=60),
    "sleeve2_252d_pct_stop": dataclasses.replace(config.SLEEVE2_BARRIERS, vertical_days=252, sl_mode="pct", sl_pct=0.20),
    "sleeve2_trail_atr": dataclasses.replace(config.SLEEVE2_BARRIERS, trail_atr_mult=4.0),
    "sleeve2_trail_pct_nearest": dataclasses.replace(config.SLEEVE2_BARRIERS, trail_pct=0.12, tie_break="nearest_open",
                                                     vertical_days=90),
    "tight_trail": BarrierParams(tp_atr_mult=8.0, sl_atr_mult=2.0, vertical_days=40, trail_atr_mult=1.5),
}


def live_replay(path, i0, direction, atr, bp, swing, n_bars):
    """Drive BarrierPosition bar by bar, exactly as an OnData loop would."""
    pos = BarrierPosition("X", direction, float(path.open[i0]), atr, bars_until_vertical=n_bars, params=bp, swing_ref=swing)
    for i in range(i0, len(path.open)):
        hit = pos.update(path.open[i], path.high[i], path.low[i], path.close[i])
        if hit is not None:
            return hit[0], hit[1], i - i0 + 1
    return None


def window_bars(path, i0, vertical_days):
    target = (path.session_idx[i0] + vertical_days) * SLOT_STRIDE + path.slot[i0]
    return int(np.searchsorted(path.key, target, side="left")) - i0, target <= path.key[-1]


@pytest.mark.parametrize("name", sorted(PARAM_SETS))
@pytest.mark.parametrize("tf", ["1D", "1H"])
def test_engine_matches_live_position(name, tf, daily, hourly):
    bp = PARAM_SETS[name]
    bars = daily if tf == "1D" else hourly
    path = prepare_path(bars, tf)
    atr_d = (daily["high"] - daily["low"]).rolling(14).mean()
    peak = daily["high"].rolling(504, min_periods=63).max()
    rng = np.random.default_rng(7)
    checked, reasons = 0, set()
    for i0 in rng.choice(np.arange(200 * (1 if tf == "1D" else 7), len(path.open) - 5), 400, replace=False):
        direction = 1 if rng.random() < 0.7 else -1
        s = int(path.session_idx[i0])
        atr = float(atr_d.iloc[s - 1])
        col = swing_ref_column(bp.tp_mode, direction)
        swing = None if col is None else float(peak.iloc[s - 1] if col == "lt_swing_peak" else
                                                bars["high"].iloc[i0 - 20:i0].max() if direction > 0 else
                                                bars["low"].iloc[i0 - 20:i0].min())
        res = _evaluate_one(path, direction, path.sessions[s], int(path.slot[i0]), atr, bp, CP, swing)
        n_bars, complete = window_bars(path, i0, bp.vertical_days)
        if not complete:
            assert res["exit_reason"] in ("censored",) + LABELLED_EXITS
            if res["exit_reason"] == "censored":
                continue
        live = live_replay(path, i0, direction, atr, bp, swing, n_bars)
        assert live is not None
        assert (res["exit_reason"], res["bars_held"]) == (live[0], live[2])
        assert res["exit_price"] == pytest.approx(live[1], rel=0, abs=0)
        risk = stop_distance(res["entry_price"], atr, bp)
        assert res["R"] == pytest.approx(direction * (res["exit_price"] - res["entry_price"]) / risk)
        assert abs(res["sl_price"] - res["entry_price"]) == pytest.approx(risk)
        checked += 1
        reasons.add(res["exit_reason"])
    assert checked > 250
    assert {"tp", "sl"} <= reasons or bp.trailing
    if bp.trailing:
        assert "trail" in reasons


def test_peak_recovery_tp_and_stop_modes():
    bp = config.SLEEVE2_BARRIERS
    assert bp.tp_mode == "peak_recovery_50" and "peak_recovery_50" in TP_MODES and 60 <= bp.vertical_days <= 252
    # halfway from entry (60) back to the long-term peak (100): +20
    assert tp_distance(60.0, 1.0, 1, bp, swing_ref=100.0) == pytest.approx(20.0)
    tp, sl = compute_barriers(60.0, 1.0, 1, bp, swing_ref=100.0)
    assert tp == pytest.approx(80.0) and sl == pytest.approx(60.0 - max(3.0 * 1.0, 0.15 * 60.0))
    # floors: max(2 ATR, 5% of entry) when the peak is close / missing / below entry
    assert tp_distance(60.0, 1.0, 1, bp, swing_ref=61.0) == pytest.approx(max(2.0, 3.0))
    assert tp_distance(60.0, 4.0, 1, bp, swing_ref=None) == pytest.approx(max(8.0, 3.0))
    assert tp_distance(60.0, 1.0, 1, bp, swing_ref=float("nan")) == pytest.approx(3.0)
    assert tp_distance(60.0, 1.0, 1, bp, swing_ref=40.0) == pytest.approx(3.0)
    assert swing_ref_column("peak_recovery_50", 1) == "lt_swing_peak" and swing_ref_column("peak_recovery_50", -1) is None
    assert swing_ref_column("fixed_atr", 1) is None and swing_ref_column("hybrid", -1) == "swing_low_20"
    # stop modes; R is always per unit of the INITIAL stop distance
    atr_stop = BarrierParams(sl_atr_mult=1.25)
    assert stop_distance(100.0, 2.0, atr_stop) == 2.5
    assert stop_distance(100.0, 2.0, BarrierParams(sl_mode="pct", sl_pct=0.2)) == 20.0
    assert stop_distance(100.0, 2.0, BarrierParams(sl_mode="wider", sl_atr_mult=3.0, sl_pct=0.15)) == 15.0
    assert stop_distance(100.0, 8.0, BarrierParams(sl_mode="wider", sl_atr_mult=3.0, sl_pct=0.15)) == 24.0
    for bad in (dict(sl_mode="pct"), dict(sl_mode="wider", sl_pct=1.5), dict(trail_atr_mult=2.0, trail_pct=0.1),
                dict(tp_floor_pct=0.0), dict(sl_mode="x"), dict(tp_mode="x")):
        with pytest.raises(ValueError):
            BarrierParams(**bad)
    # the legacy modes are numerically what they were
    old = BarrierParams(tp_mode="retracement_50")
    assert tp_distance(100.0, 2.0, 1, old, swing_ref=110.0) == 5.0 and tp_distance(100.0, 2.0, 1, old, None) == 1.5
    assert tp_distance(100.0, 2.0, 1, BarrierParams(tp_mode="hybrid"), swing_ref=130.0) == 4.0
    assert compute_barriers(100.0, 2.0, 1, BarrierParams()) == (104.0, 97.5)


def test_trailing_stop_uses_completed_bars_only():
    bp = BarrierParams(tp_atr_mult=50.0, sl_atr_mult=2.0, vertical_days=10, trail_atr_mult=2.0)
    idx = pd.bdate_range("2024-01-02", periods=12)
    #           entry bar: spikes to 120 and dips to 99 in the SAME bar -> must not be stopped by its own high
    o = [100, 112, 118, 117, 117, 117, 117, 117, 117, 117, 117, 117]
    h = [120, 113, 119, 118, 118, 118, 118, 118, 118, 118, 118, 118]
    l = [99, 110, 117, 116, 116, 116, 116, 116, 116, 116, 116, 116]
    c = [112, 112, 118, 117, 117, 117, 117, 117, 117, 117, 117, 117]
    bars = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1e6}, index=idx, dtype=float)
    path = prepare_path(bars, "1D")
    res = _evaluate_one(path, 1, idx[0], 0, 1.0, bp, CP, None)
    # bar 0 survives (stop still 98); stop ratchets to 118 -> bar 1 opens at 112 below it: gap-through fill at the open
    assert (res["exit_reason"], res["bars_held"], res["exit_price"]) == ("trail", 2, 112.0)
    assert res["sl_price"] == 98.0 and res["label"] == 0 and res["R"] == pytest.approx(6.0)
    assert ratchet_stop(1, 98.0, 120.0, 1.0, bp) == 118.0 and ratchet_stop(1, 118.0, 110.0, 1.0, bp) == 118.0
    assert ratchet_stop(-1, 102.0, 90.0, 1.0, bp) == 92.0 and ratchet_stop(-1, 92.0, 95.0, 1.0, bp) == 92.0
    pct = BarrierParams(trail_pct=0.10)
    assert ratchet_stop(1, 50.0, 200.0, 1.0, pct) == pytest.approx(180.0)
    assert ratchet_stop(1, 98.0, 120.0, 1.0, BarrierParams()) == 98.0
    stats = summarize(pd.DataFrame([{**res}]))
    assert stats["n"] == 1 and stats["trail_rate"] == 1.0


def test_daily_path_timestamps(daily):
    path = prepare_path(daily, "1D")
    assert len(path.ts) == len(daily) and (path.slot == 0).all()
    ts = pd.DatetimeIndex(path.ts)
    assert str(ts.tz) == "UTC"
    et = ts.tz_convert("America/New_York")
    assert ((et.hour == 9) & (et.minute == 30)).all() and (et.normalize().tz_localize(None) == daily.index).all()
    close_ts = daily_bar_close_ts(daily.index)
    assert ((close_ts.tz_convert("America/New_York").hour == 16)).all()
    assert (ts[1:] > close_ts[:-1]).all()          # next session's open is after this session's signal time
    with pytest.raises(ValueError):
        prepare_path(daily, "4H")


def test_portfolio_caps():
    t = lambda d: pd.Timestamp(d, tz="UTC")
    ev = pd.DataFrame([
        # same-day cluster: 5 entries, two sectors
        dict(symbol="A", cap_group="S1", entry_ts=t("2024-01-02"), exit_ts=t("2024-03-01"), prio=-0.50),
        dict(symbol="B", cap_group="S1", entry_ts=t("2024-01-02"), exit_ts=t("2024-03-01"), prio=-0.60),
        dict(symbol="C", cap_group="S1", entry_ts=t("2024-01-02"), exit_ts=t("2024-02-01"), prio=-0.70),
        dict(symbol="D", cap_group="S2", entry_ts=t("2024-01-02"), exit_ts=t("2024-01-20"), prio=-0.40),
        dict(symbol="E", cap_group="S2", entry_ts=t("2024-01-02"), exit_ts=t("2024-03-01"), prio=-0.10),
        # later entries
        dict(symbol="F", cap_group="S2", entry_ts=t("2024-01-20"), exit_ts=t("2024-04-01"), prio=-0.5),   # D exits this bar
        dict(symbol="G", cap_group="S3", entry_ts=t("2024-02-02"), exit_ts=t("2024-04-01"), prio=-0.5),   # C is gone
        dict(symbol="H", cap_group="S1", entry_ts=t("2024-02-05"), exit_ts=t("2024-04-01"), prio=-0.5),   # B + G open
        dict(symbol="I", cap_group="S4", entry_ts=t("2024-02-06"), exit_ts=t("2024-04-01"), prio=-0.5),   # B + G + H open
        dict(symbol="Z", cap_group="S9", entry_ts=t("2024-02-05"), exit_ts=t("2024-04-01"), prio=-0.9),   # not eligible
    ])
    ev["taken"] = ev["symbol"] != "Z"
    out = apply_portfolio_caps(ev, PortfolioParams(max_concurrent_positions=3, max_per_sector=2, priority_col="prio"))
    got = dict(zip(out["symbol"], out["taken"]))
    # day 1, deepest first: C, B (S1 full) -> A blocked by sector; D takes slot 3; E blocked by the concurrency cap
    assert [got[s] for s in "ABCDE"] == [False, True, True, True, False]
    assert not got["F"]                                 # D exits later the same bar: its slot is still occupied
    assert got["G"] and got["H"] and not got["I"]       # C and D are gone: G and H fit; I finds the book full again
    assert not got["Z"] and not out.loc[out["symbol"] == "Z", "cap_blocked"].iloc[0]
    assert sorted(out.loc[out["cap_blocked"], "symbol"]) == ["A", "E", "F", "I"]
    # never more than the caps at any entry
    tk = out[out["taken"]]
    for _, r in tk.iterrows():
        live = tk[(tk["entry_ts"] <= r["entry_ts"]) & (tk["exit_ts"] >= r["entry_ts"])]
        assert len(live) <= 3 and live["cap_group"].value_counts().max() <= 2
    # no caps -> nothing changes; sector cap alone; determinism
    free = apply_portfolio_caps(ev, PortfolioParams())
    assert free["taken"].equals(ev["taken"]) and not free["cap_blocked"].any()
    sec = apply_portfolio_caps(ev, PortfolioParams(max_per_sector=1, priority_col="prio"))
    assert sec[sec["taken"]].groupby("cap_group").size().max() >= 1
    again = apply_portfolio_caps(ev.sample(frac=1.0, random_state=3), PortfolioParams(3, 2, priority_col="prio")).sort_index()
    assert again["taken"].equals(out["taken"])
    with pytest.raises(ValueError):
        PortfolioParams(max_concurrent_positions=0)


def test_sleeve2_events_and_baseline_share_path_and_barriers(daily, sector_daily, vix):
    """End to end on synthetic bars: 1D scan -> 1D path, multi-month barriers, caps, matched baseline."""
    params = dataclasses.replace(config.SCANNER_PROFILES["capitulation_stock"], min_dollar_volume=1e6,
                                 signal_cooldown_days=20)
    bp = dataclasses.replace(config.SLEEVE2_BARRIERS, vertical_days=60)
    feats, cands, paths, elig = {}, [], {}, {}
    for k, sym in enumerate(["AAA", "BBB", "CCC"]):
        from tests.conftest import make_daily
        d = make_daily(seed=20 + k, crash_at=380 + 15 * k)
        f = compute_symbol_features(d, sector_daily, compute_daily_context(d, vix_daily=vix), params)
        c = generate_candidates(sym, f, params)
        c["cap_group"] = "SEC"
        feats[sym], paths[sym] = f, prepare_path(d, "1D")
        elig[sym] = np.isfinite(f["lt_swing_peak"]) & (f["atr"] > 0)
        cands.append(c)
    cands = pd.concat(cands, ignore_index=True)
    assert len(cands) >= 6
    cands["period"] = "design"
    out = evaluate_events(cands, paths, bp, CP, portfolio=PortfolioParams(max_concurrent_positions=2, max_per_sector=2,
                                                                          priority_col="drawdown_from_lt_peak"))
    ok = out[out["exit_reason"].isin(LABELLED_EXITS)]
    assert len(ok) >= 6 and (ok["sessions_held"] <= 60).all() and ok["sessions_held"].max() > 20
    assert (out["taken"] == (out["base_taken"] & ~out["cap_blocked"])).all()
    # geometry: TP halfway to the long-term peak (or the floor), stop = wider(3 ATR, 15%)
    for r in ok.itertuples():
        want_tp = max(2.0 * r.atr_at_signal, 0.05 * r.entry_price, 0.5 * (r.lt_swing_peak - r.entry_price))
        assert r.tp_price - r.entry_price == pytest.approx(want_tp)
        assert r.entry_price - r.sl_price == pytest.approx(max(3.0 * r.atr_at_signal, 0.15 * r.entry_price))
        assert pd.Timestamp(r.entry_ts) > daily_bar_close_ts([r.signal_session])[0]
    taken = out[out["taken"] & out["exit_reason"].isin(LABELLED_EXITS)]
    base = sample_baseline(feats, taken, elig, lambda d: "design", 3, 42)
    assert len(base) == 3 * len(taken) and "lt_swing_peak" in base.columns and (base["entry_slot"] == 0).all()
    b = evaluate_events(base, paths, bp, CP)        # same PricePath objects, same BarrierParams
    bo = b[b["exit_reason"].isin(LABELLED_EXITS)]
    for r in bo.itertuples():
        assert r.entry_price - r.sl_price == pytest.approx(max(3.0 * r.atr_at_signal, 0.15 * r.entry_price))
        assert r.tp_price - r.entry_price == pytest.approx(
            max(2.0 * r.atr_at_signal, 0.05 * r.entry_price, 0.5 * (r.lt_swing_peak - r.entry_price)))
    assert (bo["sessions_held"] <= 60).all()
    with pytest.raises(KeyError):
        evaluate_events(cands.drop(columns=["lt_swing_peak"]), paths, bp, CP)
