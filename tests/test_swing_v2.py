"""Swing v2: milestone partials + armed trailing stop (backtest == live, hand-checked fills, exact costs),
the bar-by-bar portfolio simulator (R <-> $ identity, no forward peeking, T-bill / SPY-core accounting,
leverage cap) and the refined_swing_v2 profile's isolation from the Sleeve 1 files."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

import config
from backtest.portfolio_sim import (TB3MS_MONTHLY, PortfolioSimParams, equity_metrics, scorecard,
                                    simulate_portfolio, tbill_apy_for)
from backtest.triple_barrier_engine import (LABELLED_EXITS, BarrierParams, BarrierPosition, CostParams, _evaluate_one,
                                            evaluate_events, prepare_path, stop_distance, swing_ref_column)
from tests.conftest import cache_available, make_daily, make_hourly
from tests.test_barrier_engine import window_bars

CP = CostParams(5.0)
CP_EXACT = CostParams(5.0, exit_cost_on_fill=True)
EXT_SETS = {
    "ms_25_50_25_breakeven": BarrierParams(sl_atr_mult=2.0, vertical_days=15,
                                           tp_milestones=((1.0, .25), (2.0, .5), (3.0, .25))),
    "ms_ladder_runner_armed_trail": BarrierParams(sl_atr_mult=1.5, vertical_days=20, milestone_stop="ladder",
                                                  tp_milestones=((1.0, .33), (2.0, .33)), trail_atr_mult=1.5,
                                                  trail_arm_atr=2.0),
    "ms_target_first": BarrierParams(sl_atr_mult=1.25, vertical_days=10, tie_break="target_first",
                                     tp_milestones=((0.75, .5), (1.5, .5))),
    "ms_nearest_open_no_step": BarrierParams(sl_atr_mult=1.25, vertical_days=10, tie_break="nearest_open",
                                             milestone_stop="none", tp_milestones=((1.0, .5), (2.5, .5))),
    "armed_trail_only": BarrierParams(sl_atr_mult=2.5, tp_atr_mult=3.0, vertical_days=20, trail_atr_mult=1.0,
                                      trail_arm_atr=1.0),
    "armed_trail_pct_hybrid": BarrierParams(sl_atr_mult=1.5, tp_mode="hybrid", vertical_days=15, trail_pct=0.03,
                                            trail_arm_atr=0.75),
    "runner_only_trail": BarrierParams(sl_atr_mult=1.25, vertical_days=15, tp_milestones=((2.0, .5),),
                                       trail_atr_mult=1.0, trail_arm_atr=2.0),
}


def live_replay_ext(path, i0, direction, atr, bp, swing, n_bars):
    pos = BarrierPosition("X", direction, float(path.open[i0]), atr, bars_until_vertical=n_bars, params=bp,
                          swing_ref=swing)
    for i in range(i0, len(path.open)):
        hit = pos.update(path.open[i], path.high[i], path.low[i], path.close[i])
        if hit is not None:
            return pos, hit, i - i0 + 1
    return pos, None, None


@pytest.mark.parametrize("name", sorted(EXT_SETS))
@pytest.mark.parametrize("tf", ["1D", "1H"])
def test_extended_engine_matches_live_position(name, tf, daily, hourly):
    bp = EXT_SETS[name]
    assert bp.extended
    bars = daily if tf == "1D" else hourly
    path = prepare_path(bars, tf)
    atr_d = (daily["high"] - daily["low"]).rolling(14).mean()
    rng = np.random.default_rng(11)
    checked, reasons, partial_trades = 0, set(), 0
    for i0 in rng.choice(np.arange(200 * (1 if tf == "1D" else 7), len(path.open) - 5), 400, replace=False):
        direction = 1 if rng.random() < 0.7 else -1
        s = int(path.session_idx[i0])
        atr = float(atr_d.iloc[s - 1])
        col = swing_ref_column(bp.tp_mode, direction)
        swing = None if col is None else float(bars["high"].iloc[i0 - 20:i0].max() if direction > 0
                                                else bars["low"].iloc[i0 - 20:i0].min())
        res = _evaluate_one(path, direction, path.sessions[s], int(path.slot[i0]), atr, bp, CP_EXACT, swing)
        n_bars, complete = window_bars(path, i0, bp.vertical_days)
        if res["exit_reason"] == "censored":
            assert not complete
            continue
        pos, hit, held = live_replay_ext(path, i0, direction, atr, bp, swing, n_bars)
        assert hit is not None
        legs = json.loads(res["exit_legs"])
        # every leg (reason, price, fraction), the final reason, bars held and the blended exit agree exactly
        assert [(r, round(p, 6), round(f, 6)) for _, r, p, f in legs] == \
               [(r, round(p, 6), round(f, 6)) for r, p, f in pos.fills]
        assert (res["exit_reason"], res["bars_held"]) == (hit[0], held)
        assert res["exit_price"] == pytest.approx(pos.blended_exit_price, abs=1e-9)
        assert sum(f for *_, f in legs) == pytest.approx(1.0)
        risk = stop_distance(res["entry_price"], atr, bp)
        assert res["R"] == pytest.approx(sum(f * direction * (p - res["entry_price"]) / risk for _, _, p, f in legs))
        cost = CP_EXACT.per_side * (1 + sum(f * p for _, _, p, f in legs) / res["entry_price"])
        assert res["net_R"] == pytest.approx(res["R"] - cost * res["entry_price"] / risk)
        assert res["exit_reason"] in LABELLED_EXITS
        # legs are booked in time order and never before entry
        assert [pd.Timestamp(t) for t, *_ in legs] == sorted(pd.Timestamp(t) for t, *_ in legs)
        assert pd.Timestamp(legs[0][0]) >= res["entry_ts"]
        partial_trades += len(legs) > 1
        checked += 1
        reasons.add(res["exit_reason"])
    assert checked > 250
    if bp.tp_milestones is not None:
        assert partial_trades > 10
    assert "sl" in reasons


def _bars(o, h, l, c, start="2024-01-02"):
    idx = pd.bdate_range(start, periods=len(o))
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1e6}, index=idx, dtype=float), idx


def test_milestones_breakeven_step_hand_checked():
    bp = BarrierParams(sl_atr_mult=2.0, vertical_days=10, tp_milestones=((1, .25), (2, .5), (3, .25)))
    bars, idx = _bars([100, 100.5, 101.5, 100.2] + [99.5] * 8, [101.2, 101, 102.3, 100.5] + [100] * 8,
                      [99.5, 100.1, 101, 99.8] + [99] * 8, [100.5, 100.8, 101.6, 100.1] + [99.6] * 8)
    r = _evaluate_one(prepare_path(bars, "1D"), 1, idx[0], 0, 1.0, bp, CP, None)
    legs = [(x[1], x[2], x[3]) for x in json.loads(r["exit_legs"])]
    # tp1 on bar 0 -> stop to 100 from bar 1; tp2 on bar 2; bar 3 dips to 99.8 -> remaining 25% at breakeven
    assert legs == [("tp1", 101.0, 0.25), ("tp2", 102.0, 0.5), ("trail", 100.0, 0.25)]
    assert (r["exit_reason"], r["bars_held"], r["milestones_hit"]) == ("trail", 4, 2)
    assert r["R"] == pytest.approx(0.625) and r["net_R"] == pytest.approx(0.625 - 0.001 * 100 / 2.0)
    assert r["exit_price"] == pytest.approx(101.25) and r["sl_price"] == 98.0 and r["tp_price"] == 103.0


def test_milestone_fill_does_not_move_stop_within_the_same_bar_and_stop_first_tie():
    bp = BarrierParams(sl_atr_mult=1.0, vertical_days=10, tp_milestones=((1.0, .5), (2.0, .5)))
    # bar 0 hits tp1 (101) AND the original stop (99): stop_first -> whole position at 99, no milestone
    bars, idx = _bars([100, 100, 100], [101.5, 100, 100], [98.8, 100, 100], [100, 100, 100])
    r = _evaluate_one(prepare_path(bars, "1D"), 1, idx[0], 0, 1.0, bp, CP, None)
    assert json.loads(r["exit_legs"]) == [[pd.Timestamp(r["entry_ts"]).isoformat(), "sl", 99.0, 1.0]]
    # target_first books tp1, then the remainder at the ORIGINAL stop (the breakeven step is next-bar only)
    r2 = _evaluate_one(prepare_path(bars, "1D"), 1, idx[0], 0, 1.0, dataclasses.replace(bp, tie_break="target_first"),
                       CP, None)
    assert [(x[1], x[2], x[3]) for x in json.loads(r2["exit_legs"])] == [("tp1", 101.0, 0.5), ("sl", 99.0, 0.5)]
    # gap up through both milestones at the open: both fill at the open
    bars3, idx3 = _bars([100, 103, 103], [100.5, 103.5, 103], [99.6, 102.8, 103], [100.2, 103, 103])
    r3 = _evaluate_one(prepare_path(bars3, "1D"), 1, idx3[0], 0, 1.0, bp, CP, None)
    assert [(x[1], x[2], x[3]) for x in json.loads(r3["exit_legs"])] == [("tp1", 103.0, 0.5), ("tp", 103.0, 0.5)]
    assert r3["exit_reason"] == "tp" and r3["label"] == 1


def test_ladder_stop_rule():
    bp = BarrierParams(sl_atr_mult=2.0, vertical_days=10, milestone_stop="ladder",
                       tp_milestones=((1, .25), (2, .25), (3, .25)))
    # tp1 bar 0, tp2 bar 1 -> stop = tp1 price (101) from bar 2; bar 2 trades down to 100.9 -> runner + rest at 101
    bars, idx = _bars([100, 101.2, 101.6, 100], [101.1, 102.1, 101.8, 100], [99.9, 101.0, 100.9, 100],
                      [101, 101.9, 101.2, 100])
    r = _evaluate_one(prepare_path(bars, "1D"), 1, idx[0], 0, 1.0, bp, CP, None)
    assert [(x[1], x[2], x[3]) for x in json.loads(r["exit_legs"])] == [("tp1", 101.0, .25), ("tp2", 102.0, .25),
                                                                       ("trail", 101.0, .5)]


def test_armed_trailing_stop_waits_for_mfe():
    bp = BarrierParams(sl_atr_mult=2.0, tp_atr_mult=10.0, vertical_days=20, trail_atr_mult=1.0, trail_arm_atr=1.5)
    # best price 101.4 (< +1.5 ATR): an un-armed trail would sit at 100.4 and stop bar 2 at 100.4; armed one does not
    o = [100, 101, 100.6, 100.5, 101.5, 101.4, 101]
    h = [101.4, 101.2, 100.8, 101.6, 102.0, 101.5, 101]
    l = [99.9, 100.5, 100.3, 100.4, 101.3, 100.9, 101]
    c = [101, 100.6, 100.5, 101.5, 101.4, 101.0, 101]
    bars, idx = _bars(o + [101] * 20, h + [101] * 20, l + [101] * 20, c + [101] * 20)
    path = prepare_path(bars, "1D")
    r = _evaluate_one(path, 1, idx[0], 0, 1.0, bp, CP, None)
    # bar 4 high 102.0 arms it (+2.0 >= 1.5) -> stop 101.0 for bar 5, whose low 100.9 takes it out at 101.0
    assert (r["exit_reason"], r["bars_held"], r["exit_price"]) == ("trail", 6, 101.0)
    legacy = _evaluate_one(path, 1, idx[0], 0, 1.0, dataclasses.replace(bp, trail_arm_atr=None), CP, None)
    assert (legacy["exit_reason"], legacy["bars_held"], legacy["exit_price"]) == ("trail", 3, 100.4)
    with pytest.raises(ValueError):
        BarrierParams(trail_arm_atr=1.0)                         # needs a trailing distance
    for bad in (((1.0, .6), (2.0, .6)), ((2.0, .5), (1.0, .5)), ((0.0, .5),), ()):
        with pytest.raises(ValueError):
            BarrierParams(tp_milestones=bad)


def test_legacy_params_take_the_legacy_loop_and_costs_are_unchanged(daily):
    path = prepare_path(daily, "1D")
    assert not BarrierParams().extended and not config.BARRIERS.extended
    r = _evaluate_one(path, 1, path.sessions[300], 0, 2.0, BarrierParams(), CP, None)
    assert "exit_legs" not in r                                   # legacy outcome schema
    assert r["net_R"] == pytest.approx(r["R"] - CP.round_trip * r["entry_price"] / (1.25 * 2.0))
    exact = _evaluate_one(path, 1, path.sessions[300], 0, 2.0, BarrierParams(), CP_EXACT, None)
    assert exact["net_R"] == pytest.approx(
        exact["R"] - CP.per_side * (r["entry_price"] + r["exit_price"]) / (1.25 * 2.0))


# --------------------------------------------------------------------------------------
# Portfolio simulator
# --------------------------------------------------------------------------------------
def _sim_universe(n_sym=4, n_days=260, seed=3):
    """Synthetic 1H paths (SPY + n_sym stocks) and labelled candidates from the real engine."""
    spy_d = make_daily(n=n_days, seed=seed, crash_at=120, crash_len=20, crash_depth=0.15, vol=0.009)
    spy_d.index = pd.bdate_range("2023-01-03", periods=n_days)
    paths = {"SPY": prepare_path(make_hourly(spy_d, seed=seed), "1H")}
    rows = []
    rng = np.random.default_rng(seed)
    for k in range(n_sym):
        d = make_daily(n=n_days, seed=seed + 10 + k, crash_at=100 + 10 * k, crash_len=25, crash_depth=0.3)
        d.index = spy_d.index
        sym = f"S{k}"
        paths[sym] = prepare_path(make_hourly(d, seed=seed + 20 + k), "1H")
        atr = (d["high"] - d["low"]).rolling(14).mean()
        for s in rng.choice(np.arange(30, n_days - 30), 14, replace=False):
            rows.append({"symbol": sym, "direction": 1, "entry_session": d.index[s], "entry_slot": int(rng.integers(0, 7)),
                         "atr_at_signal": float(atr.iloc[s - 1]), "period": "design", "nlp_pass": True,
                         "size_mult": float(rng.choice([0.75, 1.0, 1.25])), "cap_group": f"G{k % 2}",
                         "zscore": -2.5})
    return paths, pd.DataFrame(rows)


@pytest.fixture(scope="module")
def sim_world():
    paths, cands = _sim_universe()
    bp = BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=10)
    ev = evaluate_events(cands, {k: v for k, v in paths.items() if k != "SPY"}, bp, CP_EXACT)
    return paths, ev


def test_sim_dollar_pnl_equals_net_R_times_risk(sim_world):
    paths, ev = sim_world
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)]
    assert len(tk) > 20
    res = simulate_portfolio(tk, paths, paths["SPY"], PortfolioSimParams(risk_pct=0.01), CP_EXACT)
    t = res.trades
    implied = t["pnl_usd"] / (0.01 * t["equity_at_entry"] * t["size_mult"])
    assert np.allclose(implied, t["net_R"], atol=1e-9)
    # idle none and no leverage above 1x: end equity = start + sum of trade P&L exactly
    if res.gross_lev.max() <= 1.0:
        assert res.equity.iloc[-1] == pytest.approx(100_000 + t["pnl_usd"].sum())
    sc = scorecard(res, paths["SPY"])
    assert sc["trades"]["n"] == len(tk) and 0 <= sc["exposure"]["pct_hours_flat"] <= 100


def test_sim_is_causal_no_forward_peeking(sim_world):
    """Rewriting every price AFTER a cut-off (and the trades that start after it) cannot move equity or any
    sizing decision before the cut-off."""
    paths, ev = sim_world
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
    sim = PortfolioSimParams(risk_pct=0.01, idle="tbill", max_gross_leverage=1.5)
    base = simulate_portfolio(tk, paths, paths["SPY"], sim, CP_EXACT)
    cut = base.equity.index[len(base.equity) // 2]
    future = {}
    for sym, p in paths.items():
        q = dataclasses.replace(p, open=p.open.copy(), high=p.high.copy(), low=p.low.copy(), close=p.close.copy())
        m = pd.DatetimeIndex(pd.to_datetime(p.ts, utc=True)) > cut
        for arr in (q.open, q.high, q.low, q.close):
            arr[m] *= 1.37
        future[sym] = q
    tk2 = tk.copy()
    late = pd.to_datetime(tk2["entry_ts"], utc=True) > cut
    tk2.loc[late, "net_R"] = -1.0                       # outcomes of trades entered after the cut are rewritten too
    tk2.loc[late, "exit_price"] = tk2.loc[late, "sl_price"]
    alt = simulate_portfolio(tk2, future, future["SPY"], sim, CP_EXACT)
    before = base.equity.index <= cut
    open_at_cut = (pd.to_datetime(tk["entry_ts"], utc=True) <= cut) & (pd.to_datetime(tk["exit_ts"], utc=True) > cut)
    # bars up to the cut: identical equity unless a position open across the cut is marked on a rewritten bar
    first_rewritten = min((pd.Timestamp(pd.to_datetime(p.ts, utc=True)[pd.to_datetime(p.ts, utc=True) > cut][0])
                           for p in paths.values()))
    strict = base.equity.index < first_rewritten
    assert np.allclose(base.equity[strict], alt.equity[strict])
    e = (pd.to_datetime(base.trades["entry_ts"], utc=True) <= cut).to_numpy()   # sim trades are in entry order
    assert e.sum() > 5 and (base.trades["symbol"].to_numpy() == alt.trades["symbol"].to_numpy()).all()
    assert np.allclose(base.trades.loc[e, "shares"], alt.trades.loc[e, "shares"])          # same sizing decisions
    assert not np.allclose(base.trades.loc[~e, "shares"], alt.trades.loc[~e, "shares"])    # (the test has teeth)
    assert before.sum() > 100 and open_at_cut.sum() >= 0


def test_tbill_sweep_and_flat_override(sim_world):
    paths, ev = sim_world
    none = ev.iloc[:0]
    t0, t1 = "2023-03-01", "2023-06-30 23:59"
    res = simulate_portfolio(none, paths, paths["SPY"], PortfolioSimParams(idle="tbill"), CP, start=t0, end=t1)
    sess = res.daily_equity.index
    expect = 100_000.0
    for a, b in zip(sess[:-1], sess[1:]):
        expect *= 1 + tbill_apy_for(a) * (b - a).days / 365.0
    assert res.daily_equity.iloc[-1] == pytest.approx(expect, rel=1e-12)
    assert tbill_apy_for(pd.Timestamp("2021-06-15")) == TB3MS_MONTHLY["2021-06"] / 100
    flat = simulate_portfolio(none, paths, paths["SPY"], PortfolioSimParams(idle="tbill", tbill_apy=0.045), CP,
                              start=t0, end=t1)
    expect_flat = 100_000.0
    for a, b in zip(sess[:-1], sess[1:]):
        expect_flat *= 1 + 0.045 * (b - a).days / 365.0
    assert flat.daily_equity.iloc[-1] == pytest.approx(expect_flat, rel=1e-12)
    plain = simulate_portfolio(none, paths, paths["SPY"], PortfolioSimParams(idle="none"), CP, start=t0, end=t1)
    assert (plain.equity == 100_000.0).all()


def test_spy_core_tracks_spy_and_rotates_out_for_signals(sim_world):
    paths, ev = sim_world
    spy = paths["SPY"]
    t0, t1 = "2023-02-01", "2023-11-30 23:59"
    res = simulate_portfolio(ev.iloc[:0], paths, spy, PortfolioSimParams(idle="spy_core", spy_cost_bps_per_side=1.0),
                             CP, start=t0, end=t1)
    ts = pd.DatetimeIndex(pd.to_datetime(spy.ts, utc=True))
    m = (ts >= pd.Timestamp(t0, tz="UTC")) & (ts <= pd.Timestamp(t1, tz="UTC"))
    bh = 100_000 * spy.close[m] / spy.open[m][0] - 100_000 * 1e-4      # all-in at the first open, minus the 1 bp fee
    assert np.allclose(res.equity.to_numpy(), bh, rtol=0, atol=1.0)     # (+ cents of margin on the fee's overdraft)
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)]
    res2 = simulate_portfolio(tk, paths, spy, PortfolioSimParams(idle="spy_core"), CP_EXACT)
    assert (res2.spy_weight <= 1.005).all()       # never levered into SPY (targets use the prior close: open gaps drift it)
    busy = res2.n_open > 0
    assert res2.spy_weight[busy].mean() < res2.spy_weight[~busy].mean()  # sold down while signals are on


def test_spy_overlay_holds_full_spy_and_finances_the_sleeve(sim_world):
    paths, ev = sim_world
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)]
    res = simulate_portfolio(tk, paths, paths["SPY"], PortfolioSimParams(idle="spy_overlay"), CP_EXACT)
    busy = res.n_open > 0
    # unlike spy_core, SPY stays ~100% of equity while tactical positions are open, so the sleeve is financed
    assert res.spy_weight[busy].mean() > 0.95 and (res.spy_weight <= 1.05).all()
    assert res.interest < 0                                   # margin paid on the overlay
    core = simulate_portfolio(tk, paths, paths["SPY"], PortfolioSimParams(idle="spy_core"), CP_EXACT)
    assert core.spy_weight[busy].mean() < res.spy_weight[busy].mean()


def test_leverage_cap_limits_gross_exposure(sim_world):
    paths, ev = sim_world
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)]
    res = simulate_portfolio(tk, paths, paths["SPY"], PortfolioSimParams(risk_pct=0.05, max_gross_leverage=1.0), CP_EXACT)
    # at entry the cap holds exactly (marks can drift above it afterwards); scaled entries are recorded
    t = res.trades[~res.trades["skipped"]]
    assert (t["lev_scale"] < 1).any() and (t["gross_lev_at_entry"] <= 1.0 + 1e-9).all()
    free = simulate_portfolio(tk, paths, paths["SPY"], PortfolioSimParams(risk_pct=0.05), CP_EXACT)
    assert free.trades["gross_lev_at_entry"].max() > 1.0                # the cap was binding
    m = equity_metrics(res.daily_equity, res.equity, start_capital=100_000)
    assert {"cagr_pct", "max_dd_pct", "sharpe", "sortino", "calmar", "return_over_maxdd"} <= set(m)


# --------------------------------------------------------------------------------------
# Profile isolation (real cache)
# --------------------------------------------------------------------------------------
NEEDED = ["SPY_1H.parquet", "SPY_1D.parquet", "NVDA_1H.parquet", "vix_daily.parquet",
          "news_candidates.parquet", "gemini_catalyst_scores.parquet"]


@pytest.mark.slow
@pytest.mark.skipif(not cache_available(*NEEDED), reason="full market-data cache not present")
def test_swing_v2_profile_is_isolated_and_leak_free(tmp_path, monkeypatch):
    import main
    from features.nlp_catalyst_stub import CatalystScorer
    monkeypatch.setattr(config, "SIGNALS_DIR", tmp_path)
    monkeypatch.setattr(CatalystScorer, "_call_gemini", lambda self, payload: (_ for _ in ()).throw(
        AssertionError("swing v2 made a Gemini call")))
    assert main.main(["--offline", "--verify-ready", "--profile", "refined_swing_v2"]) == 0
    assert not (tmp_path / "phase2_nlp_events.csv").exists() and not (tmp_path / "phase3_ml_events.csv").exists()
    s = json.loads((tmp_path / "refined_swing_v2_summary.json").read_text())
    assert s["run"]["use_ml"] is False and s["run"]["barriers"]["vertical_days"] == 15
    assert s["run"]["portfolio"]["max_per_sector"] == 1 and s["funnel"]["candidates"] == 921
    assert {"design", "holdout", "full"} <= set(s["portfolio_sim"]) and "20bps_rt" in s["cost_stress"]
    ev = pd.read_csv(tmp_path / "refined_swing_v2_events.csv")
    assert (pd.to_datetime(ev["entry_ts"]) > pd.to_datetime(ev["signal_ts"])).all()
    tk = ev[ev["taken"]]
    # one position per sector bucket at every entry
    t = tk.assign(e=pd.to_datetime(tk["entry_ts"]), x=pd.to_datetime(tk["exit_ts"]))
    for r in t.itertuples():
        live = t[(t["e"] <= r.e) & (t["x"] >= r.e)]
        assert live["cap_group"].value_counts().max() <= 1 and len(live) <= 8
