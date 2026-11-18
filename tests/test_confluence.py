"""Confluence sleeves (gap_pead / panic_hammer), the shared-pool multi-sleeve book, point-in-time universe files and
missing-key robustness."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

import config
from backtest.portfolio_sim import (PortfolioSimParams, combine_sleeves, restate_costs, simulate_portfolio,
                                    sleeve_attribution)
from backtest.triple_barrier_engine import LABELLED_EXITS, BarrierParams, PortfolioParams, evaluate_events
from data.alpaca_loader import load_universe_file, universe_is_point_in_time, universe_member_mask
from features.divergence_scanner import (ScannerParams, compute_daily_context, compute_symbol_features,
                                         entry_direction_vectorized, generate_candidates)
from tests.conftest import cache_available, make_daily
from tests.test_scanner_parity import scalar_directions
from tests.test_swing_v2 import CP_EXACT, _sim_universe

RELAXED = dict(scan_timeframe="1D", natr_min=0.0, natr_max=50.0, min_dollar_volume=1e6, min_price=None,
               signal_cooldown_days=0)
GAP_SETS = {
    "default": dict(),
    "loose_no_green": dict(gap_atr_min=1.0, vol_surge_min=1.5, require_green_bar=False),
    "short_breakdown": dict(confluence_side="short", directions=("short",), gap_atr_min=1.0, vol_surge_min=1.5),
    "cooldown_floor": dict(gap_atr_min=1.0, vol_surge_min=1.5, signal_cooldown_days=10, min_price=60.0),
}
PANIC_SETS = {
    "default": dict(mkt_stress_drop=-0.03, washout_drop=-0.04, hammer_close_pos_min=0.5),
    "tight": dict(mkt_stress_drop=-0.04, washout_drop=-0.06, hammer_close_pos_min=0.6, washout_lookback_days=5),
    "cooldown": dict(mkt_stress_drop=-0.02, washout_drop=-0.03, hammer_close_pos_min=0.4, signal_cooldown_days=5),
}


def gappy_daily(seed=5, n=700, n_events=40):
    """make_daily + injected opening gaps (both signs) with volume surges, so gap_pead actually fires."""
    d = make_daily(n=n, seed=seed, crash_at=350, crash_len=30, crash_depth=0.4)
    rng = np.random.default_rng(seed + 100)
    atr = (d["high"] - d["low"]).rolling(14).mean().bfill()
    for i in rng.choice(np.arange(40, n - 5), n_events, replace=False):
        sign = 1.0 if rng.random() < 0.6 else -1.0
        prev_c = d["close"].iloc[i - 1]
        o = prev_c + sign * rng.uniform(1.0, 3.0) * atr.iloc[i - 1]
        c = o * (1.0 + sign * abs(rng.normal(0.01, 0.01))) if rng.random() < 0.75 else o * (1 - sign * 0.01)
        d.iloc[i, d.columns.get_loc("open")] = o
        d.iloc[i, d.columns.get_loc("close")] = c
        d.iloc[i, d.columns.get_loc("high")] = max(o, c) * 1.004
        d.iloc[i, d.columns.get_loc("low")] = min(o, c) * 0.996
        d.iloc[i, d.columns.get_loc("volume")] *= rng.uniform(1.2, 4.0)
    for i in range(356, 380, 3):            # hammers inside the crash: same close, low open/low, close near the high
        c = d["close"].iloc[i]
        d.iloc[i, d.columns.get_loc("open")] = c * 0.985
        d.iloc[i, d.columns.get_loc("low")] = c * 0.965
        d.iloc[i, d.columns.get_loc("high")] = c * 1.002
    return d


@pytest.fixture(scope="module")
def world():
    stock = gappy_daily()
    sector = make_daily(n=len(stock), seed=21, crash_at=350, crash_len=30, crash_depth=0.25, vol=0.010)
    market = make_daily(n=len(stock), seed=31, crash_at=350, crash_len=30, crash_depth=0.30, vol=0.009)
    sector.index = market.index = stock.index
    return stock, sector, market


def confluence_panel(stock, sector, market, params):
    ctx = compute_daily_context(stock, params.atr_period, params.dollar_volume_window_days,
                                peak_lookback_days=params.peak_lookback_days)
    return compute_symbol_features(stock, sector, ctx, params, market_bars=market)


def _params(mode, overrides):
    kw = dict(RELAXED, signal_mode=mode, **overrides)
    side = kw.get("confluence_side", "long")
    kw.setdefault("directions", (side,))
    return ScannerParams(**kw)


# --------------------------------------------------------------------------------------
# Signal logic
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode,name", [("gap_pead", k) for k in GAP_SETS] + [("panic_hammer", k) for k in PANIC_SETS])
def test_scalar_matches_vectorised_confluence(world, mode, name):
    stock, sector, market = world
    params = _params(mode, (GAP_SETS if mode == "gap_pead" else PANIC_SETS)[name])
    f = confluence_panel(stock, sector, market, params)
    vec = entry_direction_vectorized(f, params).to_numpy()
    assert np.array_equal(vec, scalar_directions(f, params))
    assert (vec != 0).sum() >= 2, "fixture should make this rule fire"


def test_confluence_features_hand_checked(world):
    stock, sector, market = world
    params = _params("panic_hammer", PANIC_SETS["default"])
    f = confluence_panel(stock, sector, market, params)
    i = 200
    prior = stock["volume"].iloc[i - 20:i]
    assert f["vol_ratio"].iloc[i] == pytest.approx(stock["volume"].iloc[i] / prior.median())
    assert f["ret_washout"].iloc[i] == pytest.approx(stock["close"].iloc[i] / stock["close"].iloc[i - 3] - 1)
    assert f["mkt_ret_stress"].iloc[i] == pytest.approx(market["close"].iloc[i] / market["close"].iloc[i - 5] - 1)


@pytest.mark.parametrize("mode", ["gap_pead", "panic_hammer"])
def test_confluence_signals_are_causal(world, mode):
    """Scrambling every bar after t (stock AND market) leaves features and signals up to t unchanged."""
    stock, sector, market = world
    params = _params(mode, GAP_SETS["loose_no_green"] if mode == "gap_pead" else PANIC_SETS["cooldown"])
    base = confluence_panel(stock, sector, market, params)
    d0 = entry_direction_vectorized(base, params)
    t = 420
    rng = np.random.default_rng(9)
    s2, m2 = stock.copy(), market.copy()
    for fr in (s2, m2):
        fr.iloc[t + 1:, :4] *= rng.uniform(0.5, 1.5, (len(fr) - t - 1, 1))
        fr.iloc[t + 1:, 4] *= rng.uniform(0.2, 5.0, len(fr) - t - 1)
    pert = confluence_panel(s2, sector, m2, params)
    d1 = entry_direction_vectorized(pert, params)
    cols = ["vol_ratio", "ret_washout", "mkt_ret_stress", "gap_atr", "signal_strength", "bar_close_pos"]
    pd.testing.assert_frame_equal(base[cols].iloc[:t + 1], pert[cols].iloc[:t + 1])
    assert np.array_equal(d0.iloc[:t + 1].to_numpy(), d1.iloc[:t + 1].to_numpy())


def test_confluence_candidates_enter_next_session(world):
    stock, sector, market = world
    params = _params("gap_pead", GAP_SETS["loose_no_green"])
    f = confluence_panel(stock, sector, market, params)
    ev = generate_candidates("XYZ", f, params)
    assert not ev.empty
    assert (pd.to_datetime(ev["entry_session"]) > pd.to_datetime(ev["signal_session"])).all()
    assert (ev["entry_slot"] == 0).all()
    assert {"vol_ratio", "signal_strength", "gap_pct"} <= set(ev.columns)
    ev1 = generate_candidates("XYZ", f, dataclasses.replace(params, daily_entry_slot=1))
    assert (ev1["entry_slot"] == 1).all()


def test_confluence_param_validation():
    with pytest.raises(ValueError):
        ScannerParams(signal_mode="gap_pead", scan_timeframe="1H")
    with pytest.raises(ValueError):
        ScannerParams(**dict(RELAXED, signal_mode="panic_hammer", confluence_side="short", directions=("short",)))
    with pytest.raises(ValueError):
        ScannerParams(**dict(RELAXED, signal_mode="gap_pead", directions=("long", "short")))


def test_existing_profiles_untouched_by_confluence_fields():
    for name in ("refined", "refined_swing_v2", "capitulation_etf"):
        p = config.SCANNER_PROFILES[name]
        assert p.signal_mode not in ("gap_pead", "panic_hammer") and p.min_price is None and p.daily_entry_slot == 0


# --------------------------------------------------------------------------------------
# Multi-sleeve book
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sleeves():
    paths, cands = _sim_universe(n_sym=4, seed=7)
    rng = np.random.default_rng(1)
    cands = cands.assign(signal_strength=rng.uniform(0.5, 3.0, len(cands)))
    half = rng.random(len(cands)) < 0.5
    bp = BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=10)
    stock_paths = {k: v for k, v in paths.items() if k != "SPY"}
    ev_a = evaluate_events(cands[half].reset_index(drop=True), stock_paths, bp, CP_EXACT)
    ev_b = evaluate_events(cands[~half].reset_index(drop=True), stock_paths, bp, CP_EXACT)
    return paths, {"A": ev_a, "B": ev_b}


def test_cross_sleeve_one_position_per_symbol(sleeves):
    _, evs = sleeves
    book = combine_sleeves(evs, None)
    assert book["cross_blocked"].any(), "fixture should create cross-sleeve overlaps"
    t = book[book["taken"]]
    for sym, g in t.groupby("symbol"):
        g = g.sort_values("entry_ts")
        assert (g["entry_ts"].iloc[1:].to_numpy() > g["exit_ts"].iloc[:-1].to_numpy()).all(), sym
    # every blocked row really overlapped an accepted same-symbol position
    for r in book[book["cross_blocked"]].itertuples():
        live = t[(t["symbol"] == r.symbol) & (t["entry_ts"] <= r.entry_ts) & (t["exit_ts"] >= r.entry_ts)]
        assert len(live) >= 1


def test_global_caps_hold_across_sleeves(sleeves):
    _, evs = sleeves
    pp = PortfolioParams(max_concurrent_positions=3, max_per_sector=1, priority_col="signal_strength",
                         priority_ascending=False)
    book = combine_sleeves(evs, pp)
    t = book[book["taken"]]
    assert book["cap_blocked"].any() and set(t["sleeve"]) == {"A", "B"}
    for r in t.itertuples():
        live = t[(t["entry_ts"] <= r.entry_ts) & (t["exit_ts"] >= r.entry_ts)]
        assert len(live) <= 3 and live["cap_group"].value_counts().max() <= 1


def test_combined_sim_equals_union_sim_and_attribution_sums(sleeves):
    paths, evs = sleeves
    book = combine_sleeves(evs, None)
    taken = book[book["taken"]]
    sp = PortfolioSimParams(risk_pct=0.01, idle="tbill", max_gross_leverage=None)
    res = simulate_portfolio(taken, paths, paths["SPY"], sp, CP_EXACT)
    # the same trades without the sleeve label: identical equity path
    res2 = simulate_portfolio(taken.drop(columns=["sleeve"]).sample(frac=1.0, random_state=3), paths, paths["SPY"],
                              sp, CP_EXACT)
    pd.testing.assert_series_equal(res.equity, res2.equity)
    att = sleeve_attribution(res)
    total = float(res.equity.iloc[-1] - sp.initial_capital)
    assert att["pnl_usd"].sum() == pytest.approx(total, rel=1e-9, abs=1e-6)
    # with no overlap between sleeves the book is exactly the union of the sleeves' own taken sets
    a = evs["A"][evs["A"]["taken"] & evs["A"]["exit_reason"].isin(LABELLED_EXITS)]
    solo = combine_sleeves({"A": evs["A"]}, None)
    assert len(solo[solo["taken"]]) == len(a) and not solo["cross_blocked"].any()


def test_restate_costs_round_trips(sleeves):
    _, evs = sleeves
    t = evs["A"][evs["A"]["taken"] & evs["A"]["exit_reason"].isin(LABELLED_EXITS)]
    same = restate_costs(t, CP_EXACT)
    np.testing.assert_allclose(same["net_R"], t["net_R"], rtol=1e-9, atol=1e-9)
    dearer = restate_costs(t, dataclasses.replace(CP_EXACT, cost_bps_per_side=15.0))
    assert (dearer["net_R"] < t["net_R"]).all()


# --------------------------------------------------------------------------------------
# Universe files + keys
# --------------------------------------------------------------------------------------
def test_universe_file_point_in_time(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text("Symbol,Sector_ETF,start_date,end_date\naapl,xlk,2021-01-01,2021-12-31\nAAPL,XLK,2023-01-01,\n"
                 "msft,,,\n")
    u = load_universe_file(p)
    assert list(u["symbol"]) == ["AAPL", "AAPL", "MSFT"] and u["sector_etf"].iloc[0] == "XLK"
    assert universe_is_point_in_time(u)
    m = universe_member_mask(["AAPL", "AAPL", "AAPL", "AAPL", "MSFT", "NVDA"],
                             ["2020-12-31", "2021-12-31", "2022-06-01", "2024-03-01", "2019-01-02", "2024-01-02"], u)
    assert m.tolist() == [False, True, False, True, True, False]
    bad = tmp_path / "bad.csv"
    bad.write_text("symbol,start_date,end_date\nAAPL,2022-01-01,2021-01-01\n")
    with pytest.raises(ValueError):
        load_universe_file(bad)
    with pytest.raises(ValueError):
        (tmp_path / "nosym.csv").write_text("ticker\nAAPL\n")
        load_universe_file(tmp_path / "nosym.csv")


def test_sector_override_feeds_sector_and_cap_group(monkeypatch):
    monkeypatch.setitem(config.SECTOR_OVERRIDES, "NEWCO", "XLI")
    assert config.sector_etf_for("NEWCO") == "XLI" and config.cap_group_for("NEWCO") == "XLI"
    assert config.sector_etf_for("AAPL") == config.UNIVERSE["AAPL"]


def test_missing_llm_key_warns_instead_of_raising(monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    monkeypatch.setattr(config, "USE_LLM", True)
    warnings = config.validate()
    assert any("LLM_API_KEY" in w for w in warnings)


@pytest.mark.skipif(not cache_available(), reason="needs the offline bar cache")
def test_confluence_run_without_any_keys(tmp_path, monkeypatch):
    import main
    from features.nlp_catalyst_stub import CatalystScorer
    monkeypatch.setattr(config, "SIGNALS_DIR", tmp_path)
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    monkeypatch.setattr(config, "ALPACA_API_KEY", "")
    monkeypatch.setattr(config, "ALPACA_SECRET_KEY", "")
    monkeypatch.setattr(CatalystScorer, "_call_gemini", lambda self, payload: (_ for _ in ()).throw(
        AssertionError("made a Gemini call")))
    u = tmp_path / "u.csv"
    u.write_text("symbol,sector_etf,start_date,end_date\nNVDA,XLK,2023-01-01,\nAMD,,,\nZZZZ,XLK,,\n")
    rc = main.main(["--profile", "gap_pead", "--universe-file", str(u), "--start", "2021-01-04", "--tag", "k",
                    "--no-portfolio-sim"])
    assert rc == 0
    import json
    s = json.loads((tmp_path / "k_summary.json").read_text())
    assert s["run"]["universe"]["n_missing"] == 1 and not s["run"]["universe"]["survivorship_biased"]
    ev = pd.read_csv(tmp_path / "k_events.csv")
    nv = ev[ev["symbol"] == "NVDA"]
    assert (pd.to_datetime(nv["signal_session"]) >= "2023-01-01").all()
    assert (pd.to_datetime(ev["entry_ts"], utc=True) > pd.to_datetime(ev["signal_ts"], utc=True)).all()
