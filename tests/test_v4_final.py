"""v4_final: L1 + R2 audit - statistics, accounting identities, frozen specs, causality and protocol integrity."""
import json
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

import config
from backtest.portfolio_sim import BookSimParams, OverlaySpec, simulate_book
from backtest.triple_barrier_engine import CostParams, prepare_path
from research import v4_stats as S

RES = config.RESEARCH_DIR
V4 = RES / "v4"
PIT_FILES = (config.PROJECT_ROOT / "data" / "universe" / "wide_pit.csv",
             config.V1_ROOT / "data" / "universe" / "wide_pit.csv")


def flat_path(n=15, px=100.0, start="2022-01-03"):
    idx = pd.bdate_range(start, periods=n)
    df = pd.DataFrame({"open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 1e6}, index=idx)
    return prepare_path(df, "1D")


def path_from(prices, start="2022-01-03", opens=None):
    idx = pd.bdate_range(start, periods=len(prices))
    c = np.asarray(prices, float)
    o = c if opens is None else np.asarray(opens, float)
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999, "close": c,
                       "volume": 1e6}, index=idx)
    return prepare_path(df, "1D")


def trade(sym, d, path, i_in, i_out, entry, stop, exit_px, reason="vertical", **kw):
    return {"symbol": sym, "direction": d, "entry_ts": pd.Timestamp(path.ts[i_in]), "entry_price": entry,
            "sl_price": stop, "exit_ts": pd.Timestamp(path.ts[i_out]), "exit_price": exit_px, "exit_reason": reason,
            "net_R": 0.0, "R": 0.0, "gross_ret": 0.0, "bars_held": i_out - i_in + 1, "sessions_held": i_out - i_in + 1,
            "signal_session": path.sessions[max(i_in - 1, 0)], **kw}


# --------------------------------------------------------------------------------------
# statistics (synthetic only)
# --------------------------------------------------------------------------------------
def test_norm_ppf_matches_the_standard_library():
    for p in (1e-8, 1e-3, 0.02, 0.3, 0.5, 0.77, 0.999, 1 - 1e-8):
        assert S._norm_ppf(p) == pytest.approx(NormalDist().inv_cdf(p), abs=1e-9)


def test_expected_max_sharpe_matches_simulation():
    rng = np.random.default_rng(0)
    for n in (10, 50, 200):
        sim = rng.normal(0.0, 1.0, (20000, n)).max(axis=1).mean()
        assert S.expected_max_sharpe(n, 1.0) == pytest.approx(sim, rel=0.03)
    assert S.expected_max_sharpe(1, 1.0) == 0.0


def test_deflated_sharpe_basics():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0006, 0.01, 2000)
    d1 = S.deflated_sharpe(x, 1, 0.0)
    assert d1["dsr"] == pytest.approx(d1["psr_vs_0"])
    dsrs = [S.deflated_sharpe(x, n, 1e-3)["dsr"] for n in (2, 10, 100, 1000)]
    assert all(a > b for a, b in zip(dsrs, dsrs[1:]))
    assert 0.0 <= dsrs[-1] <= 1.0


def test_stationary_bootstrap_block_structure():
    idx = S.stationary_bootstrap_indices(5000, 10, 20, 3)
    assert idx.shape == (20, 5000) and idx.min() >= 0 and idx.max() < 5000
    cont = (idx[:, 1:] == (idx[:, :-1] + 1) % 5000).mean()
    assert cont == pytest.approx(0.9, abs=0.01)                 # P(continue) = 1 - 1 / mean_block
    b = S.bootstrap_sharpes(np.random.default_rng(2).normal(0, 0.01, (1000, 3)), 10, 50, 4)
    assert b.shape == (50, 3) and np.isfinite(b).all()


def test_pbo_is_near_half_under_the_null_and_zero_for_a_dominant_config():
    ps = [S.pbo_cscv(np.random.default_rng(s).normal(0, 0.01, (800, 12)), 8)["pbo"] for s in range(30)]
    assert 0.35 < float(np.mean(ps)) < 0.65
    m = np.random.default_rng(9).normal(0, 0.01, (800, 12))
    m[:, 0] += 0.003
    assert S.pbo_cscv(m, 8)["pbo"] == 0.0


def test_metrics_and_window_removal():
    idx = pd.bdate_range("2020-01-01", periods=252)
    r = pd.Series(0.001, index=idx)
    m = S.metrics_from_returns(r)
    assert m["cagr"] == pytest.approx(100 * (1.001 ** 252 - 1), rel=1e-9) and m["maxdd"] == 0.0
    r2 = r.copy()
    r2.loc["2020-03-02":"2020-03-31"] = -0.01
    assert S.metrics_from_returns(r2)["maxdd"] < -15.0
    ex = S.drop_sessions(r2, "2020-03-01", "2020-04-30")
    assert (ex > 0).all() and len(ex) == len(r2) - int(((idx >= "2020-03-01") & (idx <= "2020-04-30")).sum())
    assert S.run_episodes([0, 1, 1, 0, 1, 0, 0, 1]) == [(1, 2), (4, 4), (7, 7)]


# --------------------------------------------------------------------------------------
# accounting identities (synthetic)
# --------------------------------------------------------------------------------------
def test_spy_short_on_total_return_adjusted_bars_pays_the_dividend():
    """Raw SPY flat at 100 pays $1 on session 8 (opens at 99). Back-adjusted bars are flat at 99 throughout. A 50%
    equity short earns +shares x $1 on raw prices, which a real short owes back as the dividend: on adjusted bars the
    overlay P&L equals raw P&L - dividend owed (= 0 here), i.e. the adjusted-bar simulation charges the dividend."""
    n, k = 15, 8
    raw = np.r_[np.full(k, 100.0), np.full(n - k, 99.0)]
    adj = np.full(n, 99.0)
    h = None
    out = {}
    for nm, px in (("raw", raw), ("adj", adj)):
        p = path_from(px)
        h = pd.Series(0.0, index=p.sessions)
        h.iloc[3:12] = 0.5
        ov = OverlaySpec(hedge_ratio=h, symbol="SPY", rebalance_band=0.0, mode="equity_short", max_frac_equity=0.5)
        res = simulate_book(pd.DataFrame(columns=["symbol", "direction", "entry_ts", "entry_price", "sl_price",
                                                  "exit_ts", "exit_price", "exit_reason"]),
                            {"SPY": p}, p, BookSimParams(idle="none", borrow_bps=0.0), CostParams(0.0),
                            start=pd.Timestamp(p.ts[0]), overlay=ov)
        out[nm] = (float(res.overlay["pnl_usd"].sum()), float(-res.overlay["shares"].iloc[k - 1]))
    raw_pnl, sh = out["raw"]
    adj_pnl, _ = out["adj"]
    assert raw_pnl == pytest.approx(sh * 1.0, rel=1e-9)            # raw price drop credited to the short ...
    assert adj_pnl == pytest.approx(raw_pnl - sh * 1.0, abs=1e-6)  # ... and owed back as the dividend on adjusted bars


def test_overlay_borrow_matches_hand_calculation():
    p = flat_path(n=12)
    h = pd.Series(0.5, index=p.sessions)
    ov = OverlaySpec(hedge_ratio=h, symbol="SPY", rebalance_band=0.0, mode="equity_short", max_frac_equity=0.5)
    empty = pd.DataFrame(columns=["symbol", "direction", "entry_ts", "entry_price", "sl_price", "exit_ts", "exit_price",
                                  "exit_reason"])
    res = simulate_book(empty, {"SPY": p}, p, BookSimParams(idle="none", borrow_bps=200.0), CostParams(0.0),
                        start=pd.Timestamp(p.ts[0]), overlay=ov)
    sh = -res.overlay["shares"].to_numpy()
    d = p.sessions
    hand = sum(sh[k - 1] * 100.0 * 0.02 * (d[k] - d[k - 1]).days / 365.0 for k in range(1, len(d)) if sh[k - 1] > 0)
    assert res.borrow == pytest.approx(hand, rel=1e-9)
    assert res.overlay["borrow_usd"].sum() == pytest.approx(hand, rel=1e-9)


def test_equity_short_overlay_is_clipped_by_the_gross_cap():
    """Long book at 1.9x gross (1% risk on a 0.5263% stop) + a 50% equity short: only 0.1x of room is left, so the
    overlay is clipped to it and gross never exceeds the 2.0x cap (no 2.5x in a crash)."""
    p = flat_path(n=12)
    paths = {"XYZ": p, "SPY": p}
    stop = 100.0 - 100.0 / 190.0
    tr = pd.DataFrame([trade("XYZ", 1, p, 1, 10, 100.0, stop, 100.0)])
    h = pd.Series(0.0, index=p.sessions)
    h.iloc[3:9] = 0.5
    ov = OverlaySpec(hedge_ratio=h, symbol="SPY", rebalance_band=0.0, mode="equity_short", max_frac_equity=0.5)
    res = simulate_book(tr, paths, p, BookSimParams(idle="none", borrow_bps=0.0, max_gross_leverage=2.0),
                        CostParams(0.0), start=pd.Timestamp(p.ts[0]), overlay=ov)
    assert float(res.trades.iloc[0]["shares"]) == pytest.approx(1900.0, rel=1e-9)
    # room = 2.0 x prior-close equity - long gross (equity drifts a few $ from margin interest on the 0.9x borrowed)
    room = 2.0 * float(res.equity.iloc[3]) - 1900.0 * 100.0
    assert float(-res.overlay["shares"].iloc[4] * 100.0) == pytest.approx(room, rel=1e-9)
    assert 9_900.0 < room < 10_000.0
    # the cap is enforced at each open on prior-close equity; margin interest then shaves equity, so marked gross can
    # drift a hair above 2.0x (here ~2.0003x) - never toward 2.5x
    assert float(res.gross_lev.max()) <= 2.0 + 1e-3
    assert res.interest < 0                                      # margin (T-bill + 150 bps) charged on gross > 1x


def test_idle_yield_fraction_scales_interest_and_defaults_to_one():
    assert BookSimParams().idle_yield_frac == 1.0
    p = flat_path(n=30)
    empty = pd.DataFrame(columns=["symbol", "direction", "entry_ts", "entry_price", "sl_price", "exit_ts", "exit_price",
                                  "exit_reason"])
    a = simulate_book(empty, {"SPY": p}, p, BookSimParams(idle="tbill"), CostParams(0.0), start=pd.Timestamp(p.ts[0]))
    b = simulate_book(empty, {"SPY": p}, p, BookSimParams(idle="tbill", idle_yield_frac=0.8), CostParams(0.0),
                      start=pd.Timestamp(p.ts[0]))
    assert a.interest > 0 and b.interest == pytest.approx(0.8 * a.interest, rel=1e-3)
    with pytest.raises(ValueError):
        BookSimParams(idle_yield_frac=1.5)


# --------------------------------------------------------------------------------------
# frozen specs, flags, protocol
# --------------------------------------------------------------------------------------
def test_v4_profiles_are_the_frozen_a_priori_specs():
    from backtest import ls_book as LB
    from research import v4_audit_lab as LAB
    p = config.V4_BOOK_PROFILES
    assert set(p) == {"trident_v4_l1_r2", "trident_v4_l1_v1", "trident_v4_l1_lo"}
    sl = p["trident_v4_l1_r2"]["sleeves"][0]
    assert p["trident_v4_l1_r2"]["long"] == {"portfolio": "L1"}
    assert (sl["kind"], sl["mode"], sl["active_regimes"], sl["weight"], sl["max_frac_equity"]) == \
        ("regime_overlay", "equity_short", ["BEAR_ACTIVE"], 0.5, 0.5)
    assert sl["regime"] == LAB.V2_REG
    assert (LAB.V2_REG["trend_sma"], LAB.V2_REG["slope_lookback"], LAB.V2_REG["bear_breadth_max"],
            LAB.V2_REG["vix_bear_min"], LAB.V2_REG["vix_sma"]) == (50, 10, 0.45, 18.0, 10)
    v = p["trident_v4_l1_v1"]["v3b"]
    assert v["signal"] == LAB.SIG_V1 and v["overlay"]["weight"] == 0.5 and v["use_vix3m"] is True
    assert p["trident_v4_l1_lo"] == {"long": {"portfolio": "L1"}, "sleeves": [], "sim": {}}
    pp = LB.long_portfolio(config, "L1")
    assert (pp.max_concurrent_positions, pp.max_per_sector, pp.max_new_per_sector_per_bar) == (10, 2, 1)
    assert LAB.L1_CAPS == (2, 1) and LAB.R2C["weight"] == 0.5


def test_live_flag_matches_verdict_and_survivorship_rule():
    assert config.V4_LIVE_ELIGIBLE in (True, False)
    if not any(f.is_file() for f in PIT_FILES):
        assert config.V4_LIVE_ELIGIBLE is False and config.V4_LIVE_DEFAULT_BOOK is None
        assert config.V4_ACTIVE_PROFILE is None
    vp = V4 / "verdict.json"
    if vp.is_file():
        v = json.loads(vp.read_text())
        assert config.V4_STATUS == v["status"] and config.V4_LIVE_ELIGIBLE == v["V4_LIVE_ELIGIBLE"]
        assert config.V4_CANDIDATE == v["candidate"]
    else:
        assert config.V4_STATUS == "PENDING_AUDIT"


def test_preregistration_locks_gates_and_precedes_the_verdict():
    from research import v4_audit_lab as LAB
    pr = RES / "v4_preregistration.json"
    if not pr.is_file():
        pytest.skip("pre-registration not written yet")
    d = json.loads(pr.read_text())
    assert d["gates"] == json.loads(json.dumps(LAB.GATES))
    assert d["friction_scenarios"] == json.loads(json.dumps(LAB.SCENARIOS))
    assert d["candidate_order"] == LAB.CANDIDATE_ORDER
    assert set(d["code_sha16"]) >= {"research/v4_audit_lab.py", "research/v4_stats.py", "backtest/portfolio_sim.py"}
    vp = V4 / "verdict.json"
    if vp.is_file():
        v = json.loads(vp.read_text())
        ts = lambda s: pd.Timestamp(s.rsplit(" ", 1)[0])  # noqa: E731
        assert ts(v["created"]) > ts(d["created"])


# --------------------------------------------------------------------------------------
# real cache (slow)
# --------------------------------------------------------------------------------------
@pytest.mark.slow
def test_l1_enters_at_the_next_open_and_r2_trades_the_prior_close_state():
    from backtest import ls_book as LB
    from research import v4_audit_lab as LAB
    ctx = LAB.make_ctx()
    lt = LAB.long_trades(ctx, LAB.L1_CAPS)
    cal = LAB.spy_sessions(ctx)
    sig = pd.DatetimeIndex(pd.to_datetime(lt["signal_session"])).normalize()
    ent = pd.DatetimeIndex(pd.to_datetime(lt["entry_session"])).normalize()
    assert (ent == cal[cal.get_indexer(sig) + 1]).all()
    for s, e, px in zip(lt["symbol"], ent, lt["entry_price"]):
        o = pd.Series(ctx.paths[s].open, index=pd.DatetimeIndex(ctx.paths[s].sessions).normalize())
        assert o[e] == pytest.approx(float(px), rel=1e-12)
    reg = LB.regime(ctx, LAB.r2_reg_cfg(LAB.R2C))
    h = LAB.overlay_ratio(ctx, LAB.R2C)
    exp = 0.5 * (reg["sub_regime_close"].shift(1) == "BEAR_ACTIVE").astype(float)
    exp.index = pd.DatetimeIndex(exp.index).normalize()
    assert np.allclose(h.to_numpy(), exp.reindex(h.index).fillna(0.0).to_numpy())


@pytest.mark.slow
def test_l1_r2_and_l1_v1_are_truncation_invariant():
    from research import v4_audit_lab as LAB
    out = LAB.trunc_compare("2022-06-30")
    for b in ("L1+R2", "L1+V1"):
        assert out[b]["trades_identical"] and out[b]["ratio_identical"] and out[b]["trades_compared"] > 100
    assert out["r2_close_identical"] and out["v1_close_identical"]
