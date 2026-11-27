"""v2 zero look-ahead: mutating every bar AFTER t must not change any decision or value at/before t."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

import config
from backtest.portfolio_sim import BookSimParams, simulate_book
from backtest.triple_barrier_engine import CostParams, prepare_path
from features.divergence_scanner import (compute_daily_context, compute_symbol_features, entry_direction_vectorized,
                                         evaluate_entry, generate_candidates)
from features.ls_overlays import (SectorMomParams, StressParams, sector_momentum_rows, spy_beta_series,
                                  stress_state)
from tests.conftest import cache_available, make_daily, make_vix


def mutate_after(df: pd.DataFrame, t: pd.Timestamp, seed: int = 0) -> pd.DataFrame:
    """Scramble every OHLCV value strictly after t (prices stay positive)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    m = out.index > t
    k = int(m.sum())
    f = np.exp(rng.normal(0, 0.2, k))
    for c in ("open", "high", "low", "close"):
        out.loc[m, c] = out.loc[m, c].to_numpy() * f * np.exp(rng.normal(0, 0.01, k))
    out.loc[m, "high"] = out.loc[m, ["open", "high", "low", "close"]].max(axis=1)
    out.loc[m, "low"] = out.loc[m, ["open", "high", "low", "close"]].min(axis=1)
    out.loc[m, "volume"] = out.loc[m, "volume"].to_numpy() * rng.uniform(0.2, 5.0, k)
    return out


def universe(seed=0, n=600):
    d1 = {"SPY": make_daily(n=n, seed=seed + 100, vol=0.011)}
    for k in range(12):
        d1[f"S{k}"] = make_daily(n=n, seed=seed + k, vol=0.02)
    for k in range(6):
        d1[f"E{k}"] = make_daily(n=n, seed=seed + 50 + k, vol=0.013)
    return d1


@pytest.mark.parametrize("cut", [250, 430, 520])
def test_stress_state_and_betas_use_only_prior_closes(cut):
    d1 = universe()
    t = d1["SPY"].index[cut]
    d2 = {k: mutate_after(v, t, seed=len(k)) for k, v in d1.items()}
    stocks = [f"S{k}" for k in range(12)]
    a, b = stress_state(d1, stocks, StressParams()), stress_state(d2, stocks, StressParams())
    upto = a.index <= t
    for c in ("trend_score", "vol_score", "breadth_score", "h_close"):
        assert np.allclose(a.loc[upto, c], b.loc[upto, c], equal_nan=True)
    nxt = a.index[cut + 1]                     # applied at the next open = computed at t's close
    assert np.allclose(a.loc[a.index <= nxt, "hedge_ratio"], b.loc[b.index <= nxt, "hedge_ratio"])
    ba, bb = spy_beta_series(d1, stocks), spy_beta_series(d2, stocks)
    for s in stocks:
        x, y = ba[s][ba[s].index <= nxt], bb[s][bb[s].index <= nxt]
        assert np.allclose(x, y, equal_nan=True)


@pytest.mark.parametrize("cut", [300, 480])
def test_rally_fade_signals_are_causal_and_scalar_matches_vector(cut):
    params = config.SCANNER_PROFILES["etf_rally_fade"]
    for p in (params, dataclasses.replace(params, fade_rsi_min=70.0, fade_trend_sma=50)):
        d = make_daily(n=600, seed=21, vol=0.016)
        spy = make_daily(n=600, seed=22, vol=0.011)
        vix = make_vix(d.index)
        t = d.index[cut]

        def cands(dd, ss):
            ctx = compute_daily_context(dd, p.atr_period, p.dollar_volume_window_days, vix_daily=vix)
            f = compute_symbol_features(dd, ss, ctx, p, market_bars=ss)
            return f, generate_candidates("ETF", f, p, d.index[0], d.index[-1])

        f1, c1 = cands(d, spy)
        f2, c2 = cands(mutate_after(d, t), mutate_after(spy, t, 1))
        k1 = c1[c1["signal_session"] <= t].reset_index(drop=True)
        k2 = c2[c2["signal_session"] <= t].reset_index(drop=True)
        assert len(k1) == len(k2)
        if len(k1):
            assert (k1["signal_session"] == k2["signal_session"]).all() and (k1["direction"] == -1).all()
            assert np.allclose(k1["rsi_fast"], k2["rsi_fast"]) and np.allclose(k1["atr_at_signal"], k2["atr_at_signal"])
        vec = entry_direction_vectorized(f1, p)
        sca = [evaluate_entry(r._asdict(), None, p) for r in f1[["atr", "natr_14", "dollar_vol_med", "close",
                                                                  "sma_trend", "trend_slope", "rsi_fast",
                                                                  "vix_level", "vix_high"]].itertuples(index=False)]
        assert np.array_equal(vec.to_numpy(), np.asarray(sca))


def test_rally_fade_fires_on_synthetic_data():
    p = dataclasses.replace(config.SCANNER_PROFILES["etf_rally_fade"], fade_rsi_min=80.0)
    d = make_daily(n=900, seed=0)            # has a deep crash -> a downtrend with rallies
    ctx = compute_daily_context(d, 14, 20)
    f = compute_symbol_features(d, d, ctx, p, market_bars=d)
    c = generate_candidates("ETF", f, p)
    assert len(c) > 0 and (c["direction"] == -1).all()
    assert (c["signal_close"] < c["sma_trend"]).all() and (c["trend_slope"] < 0).all() and (c["rsi_fast"] >= 80).all()


@pytest.mark.parametrize("cut", [200, 400])
def test_sector_momentum_selection_is_causal(cut):
    d1 = universe(seed=3)
    etfs = [f"E{k}" for k in range(6)]
    t = d1["E0"].index[cut]
    paths1 = {k: prepare_path(v, "1D") for k, v in d1.items()}
    d2 = {k: mutate_after(v, t, seed=7) for k, v in d1.items()}
    paths2 = {k: prepare_path(v, "1D") for k, v in d2.items()}
    sp = SectorMomParams(lookback=63, skip=5, k=2, notional_per_side=0.2)
    r1 = sector_momentum_rows(d1, etfs, paths1, str(d1["E0"].index[100].date()), str(d1["E0"].index[-1].date()), sp)
    r2 = sector_momentum_rows(d2, etfs, paths2, str(d1["E0"].index[100].date()), str(d1["E0"].index[-1].date()), sp)
    a = r1[r1["signal_session"] < t].reset_index(drop=True)
    b = r2[r2["signal_session"] < t].reset_index(drop=True)
    assert len(a) == len(b) and len(a) > 0
    assert (a["symbol"] == b["symbol"]).all() and (a["direction"] == b["direction"]).all()
    entered = a["entry_ts"] <= pd.Timestamp(t).tz_localize("America/New_York").tz_convert("UTC") + pd.Timedelta(hours=10)
    assert np.allclose(a.loc[entered, "entry_price"], b.loc[entered, "entry_price"])
    for tau in r1["entry_ts"].unique():          # dollar-neutral holdings: k longs and k shorts open at every rebalance
        act = r1[(r1["entry_ts"] <= tau) & (r1["exit_ts"] > tau)]
        assert (act["direction"] == 1).sum() == (act["direction"] == -1).sum() == sp.k


def test_book_equity_before_t_ignores_later_prices():
    d = make_daily(n=300, seed=9)
    s = make_daily(n=300, seed=10, vol=0.01)
    t = d.index[150]
    p1, q1 = prepare_path(d, "1D"), prepare_path(s, "1D")
    p2, q2 = prepare_path(mutate_after(d, t), "1D"), prepare_path(mutate_after(s, t, 3), "1D")
    tr = pd.DataFrame([{"symbol": "X", "direction": -1, "entry_ts": pd.Timestamp(p1.ts[100]), "entry_price": p1.open[100],
                        "sl_price": p1.open[100] * 1.05, "exit_ts": pd.Timestamp(p1.ts[200]), "exit_price": 90.0,
                        "exit_reason": "vertical", "net_R": 0.0, "signal_session": p1.sessions[99]}])
    h = pd.Series(0.5, index=p1.sessions)
    from backtest.portfolio_sim import OverlaySpec
    r1 = simulate_book(tr, {"X": p1, "SPY": q1}, q1, BookSimParams(), CostParams(5.0), start=pd.Timestamp(q1.ts[0]),
                       overlay=OverlaySpec(hedge_ratio=h))
    r2 = simulate_book(tr, {"X": p2, "SPY": q2}, q2, BookSimParams(), CostParams(5.0), start=pd.Timestamp(q2.ts[0]),
                       overlay=OverlaySpec(hedge_ratio=h))
    k = 150
    assert np.allclose(r1.equity.to_numpy()[:k + 1], r2.equity.to_numpy()[:k + 1])
    assert not np.allclose(r1.equity.to_numpy()[k + 2:], r2.equity.to_numpy()[k + 2:])


@pytest.mark.slow
@pytest.mark.skipif(not cache_available("SPY_1D.parquet", "XLK_1D.parquet", "AAPL_1D.parquet", "vix_daily.parquet"),
                    reason="market-data cache not present")
def test_real_cache_truncation_invariance_of_the_ls_book():
    """End to end on the cache: the L+S book built on bars truncated at 2022-12-30 and on the full cache agree on
    every trade that closed before the cut and on the overlay hedge ratio up to the cut (no future leakage)."""
    from research import v2_common as C
    from backtest import ls_book as LB
    from research.v2_ls_lab import CANDIDATES, combo_spec
    cut = "2022-12-30"
    spec = combo_spec(list(CANDIDATES))
    books = {}
    for end in (cut, C.FULL_END):
        d1, vix = C.load_daily(end, quiet=True)
        ctx = LB.BookContext(cfg=config, d1=d1, vix=vix, paths=C.paths_of(d1), start=C.START, end=end,
                             period_fn=C.PERIOD_FN, fetch_start=C.FETCH_START, stocks=C.STOCKS, etfs=C.ETFS)
        tr, ov, _ = LB.build_book(ctx, spec)
        books[end] = (tr, ov)
    (ta, oa), (tb, ob) = books[cut], books[C.FULL_END]
    cut_utc = pd.Timestamp(cut, tz="UTC") - pd.Timedelta(days=3)
    key = ["symbol", "direction", "entry_ts", "sleeve"]
    a = ta[(ta["exit_ts"] < cut_utc) & (ta["exit_reason"] != "rebalance")].sort_values(key).reset_index(drop=True)
    b = tb[(tb["exit_ts"] < cut_utc) & (tb["exit_reason"] != "rebalance")].sort_values(key).reset_index(drop=True)
    assert len(a) == len(b) and len(a) > 300
    for c in ("symbol", "direction", "entry_ts", "exit_ts", "exit_reason"):
        assert (a[c].astype(str) == b[c].astype(str)).all(), c
    assert np.allclose(a["entry_price"], b["entry_price"]) and np.allclose(a["exit_price"], b["exit_price"])
    ha, hb = oa.hedge_ratio, ob.hedge_ratio
    common = ha.index[ha.index <= pd.Timestamp(cut)]
    assert np.allclose(ha.loc[common], hb.loc[common])
