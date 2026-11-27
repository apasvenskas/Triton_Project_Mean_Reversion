"""v2 barrier engine: squeeze circuit breaker, time stop, paired legs - backtest == live BarrierPosition parity."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from backtest.triple_barrier_engine import (LABELLED_EXITS, BarrierParams, BarrierPosition, CostParams,
                                            PairedPosition, _evaluate_one, build_pair_hedges, compute_barriers,
                                            prepare_path)
from tests.conftest import make_daily


def _bars(rows, start="2022-01-03"):
    idx = pd.bdate_range(start, periods=len(rows))
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1e6
    return df


def _live(path, i0, i_end, direction, entry, atr, bp, complete=True):
    """Drive BarrierPosition bar by bar exactly like a live / QC loop."""
    pos = BarrierPosition("X", direction, entry, atr, bars_until_vertical=i_end - i0 + 1, params=bp)
    for i in range(i0, i_end + 1):
        res = pos.update(path.open[i], path.high[i], path.low[i], path.close[i])
        if res is not None:
            return res, i, pos
    return None, i_end, pos


def test_gap_circuit_breaker_short_exits_at_open():
    # short entered at 100 (bar 0), ATR 2: stop 103 (1.5 ATR), TP 96. Bar 2 opens at 102.5 = 2.5 above the prior
    # close (100.0) -> >= 1.0 ATR adverse gap but below the stop -> "gap" at 102.5
    rows = [(100.0, 100.5, 99.5, 100.2), (100.2, 100.6, 99.6, 100.0), (102.5, 102.8, 101.0, 101.5),
            (101.0, 101.2, 99.0, 99.5), (99.0, 99.2, 98.0, 98.5), (98.0, 98.2, 97.0, 97.5)]
    path = prepare_path(_bars(rows), "1D")
    bp = BarrierParams(sl_atr_mult=1.5, tp_atr_mult=2.0, vertical_days=5, gap_exit_atr=1.0)
    r = _evaluate_one(path, -1, path.sessions[0], 0, 2.0, bp, CostParams(0.0))
    assert r["exit_reason"] == "gap" and r["exit_price"] == 102.5 and r["bars_held"] == 3
    assert "gap" in LABELLED_EXITS
    res, i, _ = _live(path, 0, 4, -1, 100.0, 2.0, bp)
    assert res == ("gap", 102.5) and i == 2
    # without the breaker the same short runs on (no stop touched until the target / vertical)
    r2 = _evaluate_one(path, -1, path.sessions[0], 0, 2.0, dataclasses.replace(bp, gap_exit_atr=None), CostParams(0.0))
    assert r2["exit_reason"] != "gap"


def test_gap_beyond_stop_is_a_stop_not_a_gap():
    rows = [(100.0, 100.5, 99.5, 100.0), (104.0, 104.5, 103.5, 104.2), (104.0, 104.1, 103.0, 103.5)]
    path = prepare_path(_bars(rows), "1D")
    bp = BarrierParams(sl_atr_mult=1.5, tp_atr_mult=2.0, vertical_days=2, gap_exit_atr=1.0)
    r = _evaluate_one(path, -1, path.sessions[0], 0, 2.0, bp, CostParams(0.0))
    assert r["exit_reason"] == "sl" and r["exit_price"] == 104.0


def test_time_stop_exits_at_close_when_not_working():
    # long at 100, ATR 1, SL 2 ATR (98) -> 1R = 2. After bar 2 (time_stop_bars=2) open profit (100.4 - 100) / 2 = 0.2R
    # < 0.5R -> "time" at the close of bar 2
    rows = [(100.0, 100.5, 99.5, 100.1), (100.1, 100.6, 99.8, 100.4), (100.4, 103.5, 100.2, 103.0)]
    path = prepare_path(_bars(rows), "1D")
    bp = BarrierParams(sl_atr_mult=2.0, tp_atr_mult=3.0, vertical_days=3, time_stop_bars=2, time_stop_min_R=0.5)
    r = _evaluate_one(path, 1, path.sessions[0], 0, 1.0, bp, CostParams(0.0))
    assert r["exit_reason"] == "time" and r["exit_price"] == 100.4 and r["bars_held"] == 2
    res, i, _ = _live(path, 0, 2, 1, 100.0, 1.0, bp)
    assert res == ("time", 100.4) and i == 1


@pytest.mark.parametrize("seed", range(6))
def test_backtest_live_parity_random_paths_v2_options(seed):
    """Every v2 option combination: _evaluate_one (backtest) == BarrierPosition.update (live), leg by leg."""
    d = make_daily(n=420, seed=seed + 40, vol=0.025)
    path = prepare_path(d, "1D")
    rng = np.random.default_rng(seed)
    grids = [
        BarrierParams(sl_atr_mult=1.5, tp_atr_mult=2.0, vertical_days=5, gap_exit_atr=1.0),
        BarrierParams(sl_atr_mult=1.0, tp_atr_mult=2.0, vertical_days=5, gap_exit_atr=0.5, time_stop_bars=2,
                      time_stop_min_R=0.25),
        BarrierParams(sl_atr_mult=2.0, tp_atr_mult=8.0, vertical_days=10, trail_atr_mult=1.5, trail_arm_atr=1.0,
                      gap_exit_atr=1.0),
        BarrierParams(sl_atr_mult=1.5, tp_atr_mult=2.5, vertical_days=7, time_stop_bars=3, time_stop_min_R=0.0,
                      tie_break="nearest_open"),
    ]
    for bp in grids:
        for _ in range(25):
            s = int(rng.integers(5, len(path.sessions) - 15))
            direction = int(rng.choice([-1, 1]))
            atr = float(d["close"].iloc[s] * rng.uniform(0.01, 0.03))
            r = _evaluate_one(path, direction, path.sessions[s], 0, atr, bp, CostParams(5.0))
            assert r is not None
            res, i, pos = _live(path, s, s + bp.vertical_days - 1, direction, path.open[s], atr, bp)
            assert res is not None
            assert res[0] == r["exit_reason"]
            assert abs(pos.blended_exit_price - r["exit_price"]) < 1e-9
            assert pd.Timestamp(path.ts[i]) == pd.Timestamp(r["exit_ts"])


def test_legacy_geometry_untouched_by_v2_fields():
    """With every v2 field off, BarrierParams is not 'extended': the v1 legacy loop runs unchanged."""
    bp = BarrierParams(sl_atr_mult=2.0, tp_atr_mult=3.0, vertical_days=20)
    assert not bp.extended
    assert BarrierParams(gap_exit_atr=1.0).extended and BarrierParams(time_stop_bars=2).extended


def test_paired_position_matches_build_pair_hedges():
    d = make_daily(n=300, seed=7)
    e = make_daily(n=300, seed=8, vol=0.01)
    paths = {"STK": prepare_path(d, "1D"), "ETF": prepare_path(e, "1D")}
    bp = BarrierParams(sl_atr_mult=2.0, tp_atr_mult=3.0, vertical_days=20)
    rows = []
    for k, s in enumerate((30, 80, 150, 220)):
        r = _evaluate_one(paths["STK"], 1, paths["STK"].sessions[s], 0, 2.0, bp, CostParams(5.0))
        rows.append({"symbol": "STK", "direction": 1, "pair_id": k, "hedge_symbol": "ETF", "hedge_ratio": 0.8,
                     "signal_session": paths["STK"].sessions[s - 1], **r})
    prim = pd.DataFrame(rows)
    legs = build_pair_hedges(prim, paths).set_index("pair_id")
    for k, s in enumerate((30, 80, 150, 220)):
        p = paths["STK"]
        hedge_open = paths["ETF"].open[s]
        pos = PairedPosition(BarrierPosition("STK", 1, p.open[s], 2.0, bars_until_vertical=20, params=bp), "ETF", 0.8,
                             hedge_open)
        out = None
        for i in range(s, s + 20):
            out = pos.update(p.open[i], p.high[i], p.low[i], p.close[i], hedge_close=paths["ETF"].close[i])
            if out is not None:
                break
        leg = legs.loc[k]
        assert out["hedge"] == ("pair_moc", leg["exit_price"])
        assert leg["entry_price"] == hedge_open and leg["direction"] == -1
        assert pd.Timestamp(paths["ETF"].ts[i]) == pd.Timestamp(leg["exit_ts"])
        assert out["primary"][0] == prim.loc[k, "exit_reason"]
        assert pos.hedge_shares(100.0) == pytest.approx(0.8 * 100.0 * p.open[s] / hedge_open)
