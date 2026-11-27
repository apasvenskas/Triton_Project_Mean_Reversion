"""v2 Market Regime Engine tests: causality, hysteresis, equity_short overlay, ETF shorts, selective router, protocol."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from backtest import ls_book as LB
from backtest.portfolio_sim import BookSimParams, OverlaySpec, overlay_target_notional, simulate_book, tbill_apy_for
from backtest.triple_barrier_engine import CostParams, prepare_path
from features.market_regime import (RegimeParams, compute_market_regime, generate_bear_etf_shorts,
                                    regime_overlay_ratio)
from tests.conftest import make_daily, make_vix
from tests.test_v2_book_sim import flat_path, trade
from tests.test_v2_causality import mutate_after

ROOT = Path(__file__).resolve().parent.parent
REG_RES = ROOT / "outputs" / "research" / "v2_regime"


def _synth_universe(n=450, seed=0):
    d1 = {"SPY": make_daily(n=n, seed=seed + 10, crash_at=200, crash_len=45, crash_depth=0.60, vol=0.014)}
    for k in range(10):
        d1[f"S{k}"] = make_daily(n=n, seed=seed + k, crash_at=200, crash_len=45, crash_depth=0.65, vol=0.018)
    for k in range(4):
        d1[f"XL{k}"] = make_daily(n=n, seed=seed + 50 + k, crash_at=200, crash_len=45, crash_depth=0.55, vol=0.014)
    vix = make_vix(d1["SPY"].index, seed=seed + 99, spikes=((220, 48.0),))
    return d1, vix


def _mutate_vix_after(vix: pd.DataFrame, t: pd.Timestamp, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = vix.copy()
    m = out.index > t
    k = int(m.sum())
    vals = np.clip(out.loc[m, "vix_level"].to_numpy(float) * np.exp(rng.normal(0, 0.3, k)), 10.0, 90.0)
    for c in ("vix_open", "vix_high", "vix_low", "vix_close", "vix_level"):
        if c in out.columns:
            out.loc[m, c] = vals
    return out


@pytest.mark.parametrize("cut", [150, 225, 320])
def test_market_regime_strict_causality(cut):
    d1, vix = _synth_universe()
    stocks = [f"S{k}" for k in range(10)]
    t = d1["SPY"].index[cut]
    d2 = {k: mutate_after(v, t, seed=len(k) + i) for i, (k, v) in enumerate(d1.items())}
    v2 = _mutate_vix_after(vix, t)

    r1 = compute_market_regime(d1, vix, stocks, RegimeParams())
    r2 = compute_market_regime(d2, v2, stocks, RegimeParams())

    upto = r1.index <= t
    for c in ("spy_sma", "spy_sma_slope", "chop_idx", "breadth", "vix_close", "vix_sma"):
        assert np.allclose(r1.loc[upto, c], r2.loc[upto, c], equal_nan=True)
    for c in ("vol_expanding", "regime_close", "sub_regime_close"):
        assert (r1.loc[upto, c] == r2.loc[upto, c]).all()

    nxt = r1.index[cut + 1]
    upto_open = r1.index <= nxt
    for c in ("regime", "sub_regime", "vol_expanding_open"):
        assert (r1.loc[upto_open, c] == r2.loc[upto_open, c]).all()


def test_market_regime_labels_and_hysteresis():
    d1, vix = _synth_universe()
    stocks = [f"S{k}" for k in range(10)]
    r1 = compute_market_regime(d1, vix, stocks, RegimeParams(min_persist=1))
    assert set(r1["regime_close"].unique()) <= {"BULL", "CHOP", "BEAR"}
    assert set(r1["sub_regime_close"].unique()) <= {"BULL", "CHOP", "BEAR_ACTIVE", "BEAR_RECOVERY"}

    bear = r1["regime_close"] == "BEAR"
    assert bear.any()
    assert (r1.loc[bear & r1["vol_expanding"], "sub_regime_close"] == "BEAR_ACTIVE").all()
    assert (r1.loc[bear & ~r1["vol_expanding"], "sub_regime_close"] == "BEAR_RECOVERY").all()

    # Next-open columns equal prior close shifted by 1 session
    assert (r1["regime"].iloc[1:].to_numpy() == r1["regime_close"].iloc[:-1].to_numpy()).all()
    assert (r1["sub_regime"].iloc[1:].to_numpy() == r1["sub_regime_close"].iloc[:-1].to_numpy()).all()

    # min_persist=3 stays in CHOP on isolated 1-2 day raw transitions and flips only on 3+ consecutive signals
    r3 = compute_market_regime(d1, vix, stocks, RegimeParams(min_persist=3))
    flips_1 = int((r1["regime_close"].iloc[1:].to_numpy() != r1["regime_close"].iloc[:-1].to_numpy()).sum())
    flips_3 = int((r3["regime_close"].iloc[1:].to_numpy() != r3["regime_close"].iloc[:-1].to_numpy()).sum())
    assert flips_3 <= flips_1
    # Must start in CHOP and take at least 3 consecutive non-CHOP bars to flip
    first_non_chop_raw = int(np.argmax((r1["regime_close"] != "CHOP").to_numpy()))
    if first_non_chop_raw > 0:
        assert r3["regime_close"].iloc[first_non_chop_raw] == "CHOP"


def test_overlay_equity_short_mode_and_borrow():
    p = flat_path(n=15, px=100.0)
    paths = {"SPY": p}
    empty_trades = pd.DataFrame(columns=["symbol", "direction", "entry_ts", "entry_price", "sl_price",
                                         "exit_ts", "exit_price", "exit_reason"])
    h = pd.Series(0.0, index=p.sessions)
    h.iloc[2:7] = 0.5  # active on sessions 2..6 (5 sessions)

    # beta_hedge mode with 0 open longs stays completely flat
    ov_bh = OverlaySpec(hedge_ratio=h, symbol="SPY", rebalance_band=0.0, mode="beta_hedge")
    res_bh = simulate_book(empty_trades, paths, p, BookSimParams(idle="none", borrow_bps=100.0), CostParams(0.0),
                           start=pd.Timestamp(p.ts[0]), overlay=ov_bh)
    assert (res_bh.overlay["shares"] == 0).all()
    assert res_bh.equity.iloc[-1] == pytest.approx(100_000.0)

    # equity_short mode shorts 0.5 * equity even with 0 open longs and accrues exact daily borrow
    ov_es = OverlaySpec(hedge_ratio=h, symbol="SPY", rebalance_band=0.01, mode="equity_short")
    res_es = simulate_book(empty_trades, paths, p, BookSimParams(idle="none", borrow_bps=100.0), CostParams(0.0),
                           start=pd.Timestamp(p.ts[0]), overlay=ov_es)
    sh = res_es.overlay["shares"].to_numpy()
    assert np.allclose(sh[2:7], -500.0)
    assert np.allclose(sh[:2], 0.0) and np.allclose(sh[7:], 0.0)
    days = p.sessions
    hand_borrow = sum(500.0 * 100.0 * 0.01 * (days[k + 1] - days[k]).days / 365.0 for k in range(2, 7))
    assert res_es.borrow == pytest.approx(hand_borrow, abs=1e-9)
    assert res_es.equity.iloc[-1] == pytest.approx(100_000.0 - hand_borrow, abs=1e-6)

    # Respects max_gross_leverage and max_short_gross in equity_short mode
    assert overlay_target_notional(0.5, 0.0, 1e5, 1.0, 1e9, mode="equity_short") == pytest.approx(5e4)
    assert overlay_target_notional(0.5, 0.0, 1e5, 0.3, 1e9, mode="equity_short") == pytest.approx(3e4)
    assert overlay_target_notional(0.5, 0.0, 1e5, 1.0, 2e4, mode="equity_short") == pytest.approx(2e4)
    res_cap = simulate_book(empty_trades, paths, p,
                            BookSimParams(idle="none", borrow_bps=0.0, max_gross_leverage=2.0, max_short_gross=0.25),
                            CostParams(0.0), start=pd.Timestamp(p.ts[0]), overlay=ov_es)
    assert np.allclose(res_cap.overlay["shares"].iloc[2:7], -250.0)
    assert res_cap.short_gross.max() == pytest.approx(0.25, rel=1e-9)

    # Also verifies hybrid target formula and tbill interest sanity
    assert overlay_target_notional(0.5, 4e4, 1e5, 1.0, 1e9, mode="hybrid", equity_ratio=0.3) == pytest.approx(5e4)
    assert tbill_apy_for(days[0]) >= 0.0


def test_bear_etf_shorts_only_in_active_regimes_and_causal():
    d1, vix = _synth_universe()
    stocks = [f"S{k}" for k in range(10)]
    etfs = ["SPY"] + [f"XL{k}" for k in range(4)]
    reg = compute_market_regime(d1, vix, stocks, RegimeParams())
    start, end = d1["SPY"].index[60], d1["SPY"].index[-1]

    cands = generate_bear_etf_shorts(d1, vix, reg, etfs, start, end, active_regimes=("BEAR_ACTIVE",), top_k=2)
    assert len(cands) > 0
    assert (cands["direction"] == -1).all()
    assert (cands["sub_regime_close"] == "BEAR_ACTIVE").all()
    assert (cands.groupby("signal_session").size() <= 2).all()

    cut = 225
    t = d1["SPY"].index[cut]
    d2 = {k: mutate_after(v, t, seed=len(k) + 3) for k, v in d1.items()}
    v2 = _mutate_vix_after(vix, t)
    reg2 = compute_market_regime(d2, v2, stocks, RegimeParams())
    cands2 = generate_bear_etf_shorts(d2, v2, reg2, etfs, start, end, active_regimes=("BEAR_ACTIVE",), top_k=2)

    a = cands[cands["signal_session"] <= t].sort_values(["signal_session", "symbol"]).reset_index(drop=True)
    b = cands2[cands2["signal_session"] <= t].sort_values(["signal_session", "symbol"]).reset_index(drop=True)
    assert len(a) == len(b) and len(a) > 0
    assert (a["symbol"] == b["symbol"]).all()
    assert (a["signal_session"] == b["signal_session"]).all()
    assert np.allclose(a["signal_strength"], b["signal_strength"])


def test_regime_long_router_selective_pair_hedging():
    d1, vix = _synth_universe(n=450, seed=4)
    stocks = [f"S{k}" for k in range(10)]
    etfs = ["SPY"] + [f"XL{k}" for k in range(4)]
    # Shape VIX so crash window cleanly has both BEAR_ACTIVE (high rising VIX) and BEAR_RECOVERY (receding VIX >= 18)
    idx = d1["SPY"].index
    vix_vals = np.full(len(idx), 15.0)
    vix_vals[215:230] = 32.0  # above SMA10 -> BEAR_ACTIVE
    vix_vals[230:245] = 20.0  # below SMA10 (~26), still >= 18 -> BEAR_RECOVERY
    vix = pd.DataFrame({"vix_open": vix_vals, "vix_high": vix_vals * 1.05, "vix_low": vix_vals * 0.95,
                        "vix_close": vix_vals, "vix_level": vix_vals, "vix_zscore_20d": 0.0}, index=idx)

    reg = compute_market_regime(d1, vix, stocks, RegimeParams())
    d_act = reg.index[reg["sub_regime_close"] == "BEAR_ACTIVE"][0]
    d_rec = reg.index[reg["sub_regime_close"] == "BEAR_RECOVERY"][0]
    d_bull = reg.index[reg["sub_regime_close"] == "BULL"][-10]

    paths = {k: prepare_path(v, "1D") for k, v in d1.items()}
    ps = paths["S0"]

    def mk_row(sig_day, sleeve):
        i = ps.sessions.get_indexer([sig_day])[0]
        r = trade("S0", 1, ps, i + 1, i + 5, ps.open[i + 1], ps.open[i + 1] * 0.95, ps.close[i + 5])
        r.update({"signal_session": sig_day, "sleeve": sleeve, "sector_etf": "XL0", "beta": 1.1, "size_mode": "risk"})
        return r

    fake_long = pd.DataFrame([
        mk_row(d_act, "panic_hammer"),
        mk_row(d_rec, "panic_hammer"),
        mk_row(d_bull, "panic_hammer"),
        mk_row(d_act, "gap_pead"),
    ])
    ctx = LB.BookContext(
        cfg=config, d1=d1, vix=vix, paths=paths, start=str(idx[0].date()), end=str(idx[-1].date()),
        period_fn=lambda d: "design", fetch_start=str(idx[0].date()), stocks=stocks, etfs=etfs,
    )
    ctx._cache["long_book_L0"] = fake_long

    spec = {
        "long": {"portfolio": "L0"},
        "sleeves": [{
            "kind": "regime_long_router",
            "pair_hedge_sleeves": ["panic_hammer"],
            "pair_hedge_regimes": ["BEAR_ACTIVE"],
            "hedge": "sector",
            "ratio_mode": "beta",
            "ratio_clip": [0.5, 1.5],
            "ratio_scale": 1.0,
            "regime": {},
        }],
        "sim": {},
    }
    allt, ov, _ = LB.build_book(ctx, spec)
    assert ov is None
    hedges = allt[allt["size_mode"] == "hedge"]
    assert len(hedges) == 1
    assert hedges["symbol"].iloc[0] == "XL0"
    ph_rows = allt[(allt["sleeve"] == "panic_hammer") & (allt["size_mode"] != "hedge")].set_index("signal_session")
    assert pd.notna(ph_rows.loc[d_act, "pair_id"])
    assert pd.isna(ph_rows.loc[d_rec, "pair_id"])
    assert pd.isna(ph_rows.loc[d_bull, "pair_id"])
    gp_rows = allt[allt["sleeve"] == "gap_pead"]
    assert gp_rows["pair_id"].isna().all()


def test_regime_protocol_and_config_consistency():
    pre = json.loads((REG_RES / "preregistration.json").read_text())
    fz = json.loads((REG_RES / "freeze.json").read_text())
    hd = json.loads((REG_RES / "holdout_done.json").read_text())
    ts = lambda s: pd.Timestamp(s[:19])  # noqa: E731
    assert ts(pre["written"]) < ts(fz["frozen"]) < ts(hd["started"]) <= ts(hd["finished"])
    assert fz["prereg_written"] == pre["written"]
    assert fz["script_sha16"] == pre["script_sha16"]
    assert set(pre["candidates"]) == {
        "R1_bear_overlay", "R2_active_bear_overlay", "R3_active_bear_beta_hedge",
        "R4_active_bear_etf_short", "R5_dynamic_regime_router",
    }
    assert config.V2_BOOK_PROFILES["trident_v2_regime_ls"] == fz["spec"]
    passed = fz["status"] == "selected" and bool(hd["G3"]["pass"])
    assert config.V2_REGIME_PROMOTED == passed
