"""v2 long + short book simulator: borrow, short accounting, budgets, caps, pairs, overlay, attribution."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from backtest.portfolio_sim import (BookSimParams, OverlaySpec, PortfolioSimParams, book_metrics,
                                    book_sleeve_attribution, book_year_table, economic_trades,
                                    overlay_target_notional, simulate_book, simulate_portfolio, tbill_apy_for)
from backtest.triple_barrier_engine import CostParams, prepare_path
from tests.conftest import make_daily


def flat_path(n=15, px=100.0, start="2022-01-03"):
    idx = pd.bdate_range(start, periods=n)
    df = pd.DataFrame({"open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 1e6}, index=idx)
    return prepare_path(df, "1D")


def trade(sym, d, path, i_in, i_out, entry, stop, exit_px, reason="vertical", **kw):
    return {"symbol": sym, "direction": d, "entry_ts": pd.Timestamp(path.ts[i_in]), "entry_price": entry,
            "sl_price": stop, "exit_ts": pd.Timestamp(path.ts[i_out]), "exit_price": exit_px, "exit_reason": reason,
            "net_R": 0.0, "R": 0.0, "gross_ret": 0.0, "bars_held": i_out - i_in + 1, "sessions_held": i_out - i_in + 1,
            "signal_session": path.sessions[max(i_in - 1, 0)], **kw}


def test_borrow_accrual_matches_hand_calculation():
    """1% of $100k / $2 stop = 500 shares short at $100, held over sessions 1..5: borrow = sum(500 x 100 x 1% x
    calendar days to the next session / 365), booked on the next session; equity falls by exactly that."""
    p = flat_path()
    paths = {"XYZ": p, "SPY": p}
    tr = pd.DataFrame([trade("XYZ", -1, p, 1, 6, 100.0, 102.0, 100.0)])
    res = simulate_book(tr, paths, p, BookSimParams(idle="none", borrow_bps=100.0, max_gross_leverage=None),
                        CostParams(0.0))
    t = res.trades.iloc[0]
    assert t["shares"] == pytest.approx(500.0)
    days = p.sessions
    hand = sum(500.0 * 100.0 * 0.01 * (days[k + 1] - days[k]).days / 365.0 for k in range(1, 6))
    assert t["borrow_usd"] == pytest.approx(hand, abs=1e-9)
    assert res.borrow == pytest.approx(hand, abs=1e-9)
    assert res.equity.iloc[-1] == pytest.approx(100_000.0 - hand, abs=1e-6)
    res3 = simulate_book(tr, paths, p, BookSimParams(idle="none", borrow_bps=300.0, max_gross_leverage=None),
                         CostParams(0.0))
    assert res3.borrow == pytest.approx(3 * hand, abs=1e-9)


def test_short_proceeds_earn_no_tbill_and_count_against_free_capital():
    p = flat_path()
    paths = {"XYZ": p, "SPY": p}
    tr = pd.DataFrame([trade("XYZ", -1, p, 1, 6, 100.0, 102.0, 100.0)])
    res = simulate_book(tr, paths, p, BookSimParams(idle="tbill", borrow_bps=0.0, max_gross_leverage=None),
                        CostParams(0.0), start=pd.Timestamp(p.ts[0]))
    days = p.sessions
    exp = 0.0
    eq = 100_000.0
    for k in range(1, len(days)):
        short_open = 1 <= k - 1 < 6          # short open at the close of session k-1
        free = eq - (50_000.0 if short_open else 0.0)
        a = free * tbill_apy_for(days[k - 1]) * (days[k] - days[k - 1]).days / 365.0
        exp += a
        eq += a
    assert res.interest == pytest.approx(exp, rel=1e-12)
    # a long of the same notional earns the same (zero proceeds either way): the short is not swept into bills
    tl = pd.DataFrame([trade("XYZ", 1, p, 1, 6, 100.0, 98.0, 100.0)])
    rl = simulate_book(tl, paths, p, BookSimParams(idle="tbill", borrow_bps=0.0, max_gross_leverage=None),
                       CostParams(0.0), start=pd.Timestamp(p.ts[0]))
    assert rl.interest == pytest.approx(res.interest, rel=1e-12)


def test_side_risk_budgets_and_short_gross_cap():
    p = flat_path()
    paths = {"L": p, "S": p, "SPY": p}
    tr = pd.DataFrame([trade("L", 1, p, 1, 5, 100.0, 98.0, 100.0), trade("S", -1, p, 1, 5, 100.0, 102.0, 100.0)])
    sp = BookSimParams(risk_pct_long=0.01, risk_pct_short=0.005, idle="none", borrow_bps=0.0, max_gross_leverage=None)
    t = simulate_book(tr, paths, p, sp, CostParams(0.0)).trades.set_index("symbol")
    assert t.loc["L", "shares"] == pytest.approx(500.0) and t.loc["S", "shares"] == pytest.approx(250.0)
    capped = simulate_book(tr, paths, p, dataclasses.replace(sp, max_short_gross=0.10), CostParams(0.0))
    s = capped.trades.set_index("symbol").loc["S"]
    assert s["shares"] * 100.0 == pytest.approx(10_000.0) and s["lev_scale"] == pytest.approx(0.4)


def test_pair_is_gross_capped_as_one_unit_and_hedge_sized_on_realised_notional():
    p = flat_path()
    paths = {"STK": p, "ETF": p, "SPY": p}
    prim = trade("STK", 1, p, 1, 6, 100.0, 99.0, 100.0, pair_id=1, size_mode="risk", sleeve="panic_hammer")
    hedge = trade("ETF", -1, p, 1, 6, 100.0, np.nan, 100.0, reason="pair_moc", pair_id=1, size_mode="hedge",
                  hedge_ratio=1.0, sleeve="panic_hammer")
    tr = pd.DataFrame([prim, hedge])
    # 1% / $1 stop = 1,000 shares = $100k; with the hedge the pair wants $200k gross; cap 1.0x -> scaled by 0.5
    res = simulate_book(tr, paths, p, BookSimParams(idle="none", borrow_bps=0.0, max_gross_leverage=1.0),
                        CostParams(0.0))
    t = res.trades.set_index("symbol")
    assert t.loc["STK", "shares"] == pytest.approx(500.0) and t.loc["ETF", "shares"] == pytest.approx(500.0)
    assert t.loc["ETF", "side"] == "hedge" and bool(t.loc["STK", "paired"])
    assert res.gross_lev.max() == pytest.approx(1.0, rel=1e-9)
    assert economic_trades(res.trades).shape[0] == 1


def test_orphan_hedge_never_trades_and_skipped_primary_skips_its_hedge():
    p = flat_path()
    paths = {"STK": p, "ETF": p, "SPY": p}
    orphan = trade("ETF", -1, p, 2, 6, 100.0, np.nan, 100.0, reason="pair_moc", pair_id=9, size_mode="hedge",
                   hedge_ratio=1.0)
    res = simulate_book(pd.DataFrame([orphan]), paths, p, BookSimParams(idle="none"), CostParams(0.0))
    assert bool(res.trades["skipped"].iloc[0]) and res.equity.iloc[-1] == pytest.approx(100_000.0)


def test_overlay_target_and_pnl_identity():
    d = make_daily(n=260, seed=3)
    m = make_daily(n=260, seed=4, vol=0.01)
    paths = {"STK": prepare_path(d, "1D"), "SPY": prepare_path(m, "1D")}
    p = paths["STK"]
    tr = pd.DataFrame([trade("STK", 1, p, 20, 60, p.open[20], p.open[20] * 0.95, p.close[60]),
                       trade("STK", 1, p, 100, 140, p.open[100], p.open[100] * 0.95, p.close[140])])
    h = pd.Series(0.0, index=p.sessions)
    h.iloc[30:50] = 0.6
    h.iloc[110:120] = 1.0
    beta = pd.Series(1.5, index=p.sessions)
    ov = OverlaySpec(hedge_ratio=h, symbol="SPY", betas={"STK": beta}, rebalance_band=0.0)
    res = simulate_book(tr, paths, paths["SPY"], BookSimParams(idle="tbill", borrow_bps=100.0), CostParams(5.0),
                        start=pd.Timestamp(p.ts[0]), overlay=ov)
    t = res.trades[~res.trades["skipped"]]
    lhs = res.equity.iloc[-1] - 100_000.0
    rhs = t["pnl_net"].sum() + res.overlay["pnl_usd"].sum() + res.interest
    assert lhs == pytest.approx(rhs, abs=1e-6)
    assert (res.overlay["shares"] <= 0).all() and (res.overlay["shares"] != 0).sum() > 0
    k = 35          # inside the first hedge window: target = 0.6 x 1.5 x long notional at the prior close
    sh = float(res.trades.iloc[0]["shares"])
    want = 0.6 * 1.5 * sh * p.close[k - 1]
    got = -res.overlay["shares"].iloc[k] * paths["SPY"].open[k]
    assert got == pytest.approx(min(want, float(res.equity.iloc[k - 1])), rel=1e-9)
    assert (res.overlay.loc[res.overlay["hedge_ratio"] == 0, "shares"] == 0).all()
    assert np.allclose(res.long_gross - res.short_gross, res.net_exposure)


def test_overlay_target_notional_rules():
    assert overlay_target_notional(0.0, 1e5, 1e5, 1.0, 1e9) == 0.0
    assert overlay_target_notional(0.5, 1e5, 1e5, 1.0, 1e9) == pytest.approx(5e4)
    assert overlay_target_notional(1.0, 3e5, 1e5, 1.0, 1e9) == pytest.approx(1e5)      # capped at 1x equity
    assert overlay_target_notional(1.0, 3e5, 1e5, 1.0, 2e4) == pytest.approx(2e4)      # capped by gross room
    assert overlay_target_notional(np.nan, 3e5, 1e5, 1.0, 1e9) == 0.0


def test_notional_rows_and_attribution_sum_to_equity():
    d = make_daily(n=200, seed=5)
    paths = {"A": prepare_path(d, "1D"), "B": prepare_path(make_daily(n=200, seed=6), "1D")}
    pa, pb = paths["A"], paths["B"]
    tr = pd.DataFrame([trade("A", 1, pa, 10, 50, pa.open[10], np.nan, pa.open[50], reason="rebalance",
                             size_mode="notional", notional_frac=0.2, sleeve="mom"),
                       trade("B", -1, pb, 10, 50, pb.open[10], np.nan, pb.open[50], reason="rebalance",
                             size_mode="notional", notional_frac=0.2, sleeve="mom")])
    res = simulate_book(tr, paths, pa, BookSimParams(idle="tbill", borrow_bps=100.0), CostParams(5.0))
    t = res.trades
    assert t.loc[t["symbol"] == "A", "shares"].iloc[0] * pa.open[10] == pytest.approx(20_000.0)
    att = book_sleeve_attribution(res)
    assert att["pnl_net"].sum() == pytest.approx(res.equity.iloc[-1] - 100_000.0, abs=1e-6)
    m = book_metrics(res)
    assert m["long_pnl"] + m["short_pnl"] + m["interest_usd"] == pytest.approx(m["pnl"], abs=1e-6)
    yt = book_year_table(res)
    assert (yt["long_pnl"].sum() + yt["short_pnl"].sum()) == pytest.approx(m["long_pnl"] + m["short_pnl"], abs=1e-6)


@pytest.mark.parametrize("seed", range(3))
def test_simulate_book_is_a_superset_of_the_v1_simulator(seed):
    """Long-only, risk-sized, same caps: simulate_book reproduces simulate_portfolio to the cent."""
    rng = np.random.default_rng(seed)
    syms = ["A", "B", "C", "D"]
    paths = {s: prepare_path(make_daily(n=500, seed=seed * 10 + k), "1D") for k, s in enumerate(syms)}
    paths["SPY"] = prepare_path(make_daily(n=500, seed=99, vol=0.01), "1D")
    rows = []
    for _ in range(60):
        s = str(rng.choice(syms))
        p = paths[s]
        i = int(rng.integers(5, 470))
        j = i + int(rng.integers(1, 20))
        stop = p.open[i] * (1 - rng.uniform(0.02, 0.08))
        rows.append(trade(s, 1, p, i, j, p.open[i], stop, p.close[j], net_R=float(rng.normal())))
    tr = pd.DataFrame(rows)
    for lev, idle in ((2.0, "tbill"), (None, "none"), (0.5, "tbill")):
        v1 = simulate_portfolio(tr, paths, paths["SPY"],
                                PortfolioSimParams(risk_pct=0.01, idle=idle, max_gross_leverage=lev), CostParams(5.0))
        v2 = simulate_book(tr, paths, paths["SPY"], BookSimParams(risk_pct_long=0.01, idle=idle, max_gross_leverage=lev),
                           CostParams(5.0))
        assert np.array_equal(v1.equity.to_numpy(), v2.equity.to_numpy())
        assert v1.interest == v2.interest
