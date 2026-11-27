"""
Project Trident v2 - portfolio-level long/short building blocks that are not per-symbol scanner signals.

Every function is causal: a value that drives a decision at session s's OPEN uses closes up to session s-1 only.

    spy_beta_series        rolling beta of each stock to SPY (value at s = estimate through s-1)
    stress_state           smooth market-stress score -> beta-overlay hedge ratio h_s in [0, h_max]
                           (trend below SMA, short/long realised-vol ratio, breadth of the 85-stock universe)
    sector_momentum_rows   dollar-neutral sector-ETF momentum book (long top-k / short bottom-k, monthly)
    attach_pair_hedges     tag primary trades (e.g. panic_hammer longs) with a hedge instrument and ratio and
                           build the hedge-leg rows (backtest.triple_barrier_engine.build_pair_hedges)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from backtest.triple_barrier_engine import PricePath, build_pair_hedges, daily_bar_open_ts

TZ_ET = "America/New_York"


def _daily_close(df: pd.DataFrame) -> pd.Series:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ_ET).tz_localize(None)
    s = pd.Series(df["close"].to_numpy(float), index=idx.normalize())
    return s[~s.index.duplicated(keep="last")].sort_index()


def _ramp(x: pd.Series, lo: float, width: float) -> pd.Series:
    """0 at x <= lo, rising linearly to 1 at x >= lo + width (NaN -> 0: no information, no hedge)."""
    return ((x - lo) / width).clip(0.0, 1.0).fillna(0.0)


# --------------------------------------------------------------------------------------
# Betas
# --------------------------------------------------------------------------------------
def spy_beta_series(d1: Dict[str, pd.DataFrame], symbols: Iterable[str], benchmark: str = "SPY", window: int = 60,
                    min_obs: int = 40, clip=(0.25, 2.5)) -> Dict[str, pd.Series]:
    """symbol -> beta to `benchmark` of daily log returns over `window` sessions, SHIFTED one session: the value at
    session s uses returns through s-1 (known at the close before s's open). Clipped to `clip`; NaN while warming."""
    m = np.log(_daily_close(d1[benchmark])).diff()
    out = {}
    for sym in symbols:
        if sym not in d1:
            continue
        r = np.log(_daily_close(d1[sym])).diff()
        x = m.reindex(r.index)
        cov = r.rolling(window, min_periods=min_obs).cov(x)
        var = x.rolling(window, min_periods=min_obs).var()
        b = (cov / var.replace(0.0, np.nan)).clip(*clip)
        out[sym] = b.shift(1)
    return out


# --------------------------------------------------------------------------------------
# H2: smooth stress state -> beta-overlay hedge ratio
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StressParams:
    trend_sma: int = 100          # trend: SPY close vs SMA(trend_sma)
    trend_ramp: float = 0.05      # trend score 0 at/above the SMA -> 1 at trend_ramp below it
    vol_short: int = 20           # realised vol windows (daily log returns)
    vol_long: int = 120
    vol_ramp: float = 1.0         # vol score 0 at RV_short/RV_long <= 1 -> 1 at 1 + vol_ramp
    breadth_sma: int = 50         # breadth: share of the stock universe closing above its own SMA(breadth_sma)
    breadth_hi: float = 0.50      # breadth score 0 at >= breadth_hi -> 1 at breadth_hi - breadth_ramp
    breadth_ramp: float = 0.30
    h_max: float = 1.0            # hedge ratio = h_max x mean(trend, vol, breadth scores)


def stress_state(d1: Dict[str, pd.DataFrame], stocks: Iterable[str], sp: StressParams = StressParams(),
                 benchmark: str = "SPY") -> pd.DataFrame:
    """Session-indexed stress components (computed at each close) and `hedge_ratio`, the value to APPLY at that
    session's open = h computed at the PREVIOUS session's close (shifted one session: causal)."""
    spy = _daily_close(d1[benchmark])
    out = pd.DataFrame(index=spy.index)
    sma = spy.rolling(sp.trend_sma, min_periods=sp.trend_sma).mean()
    out["trend_gap"] = 1.0 - spy / sma                                   # > 0 when below the SMA
    out["trend_score"] = _ramp(out["trend_gap"], 0.0, sp.trend_ramp)
    lr = np.log(spy).diff()
    rv_s = lr.rolling(sp.vol_short, min_periods=sp.vol_short).std()
    rv_l = lr.rolling(sp.vol_long, min_periods=sp.vol_long).std()
    out["vol_ratio"] = rv_s / rv_l.replace(0.0, np.nan)
    out["vol_score"] = _ramp(out["vol_ratio"], 1.0, sp.vol_ramp)
    above, valid = None, None
    for sym in stocks:
        if sym not in d1:
            continue
        c = _daily_close(d1[sym]).reindex(spy.index)
        sm = c.rolling(sp.breadth_sma, min_periods=sp.breadth_sma).mean()
        a = ((c > sm) & sm.notna()).astype(float)
        v = sm.notna().astype(float)
        above = a if above is None else above + a
        valid = v if valid is None else valid + v
    out["breadth"] = (above / valid.replace(0.0, np.nan)) if above is not None else np.nan
    out["breadth_score"] = _ramp(sp.breadth_hi - out["breadth"], 0.0, sp.breadth_ramp)
    out["h_close"] = sp.h_max * (out["trend_score"] + out["vol_score"] + out["breadth_score"]) / 3.0
    out["hedge_ratio"] = out["h_close"].shift(1).fillna(0.0)
    return out


# --------------------------------------------------------------------------------------
# H4: dollar-neutral sector momentum
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SectorMomParams:
    lookback: int = 63            # momentum = close[t - skip] / close[t - lookback] - 1 at the month-end close t
    skip: int = 5
    k: int = 3                    # long top-k / short bottom-k
    notional_per_side: float = 0.24   # each side's total notional / equity (split equally over its k legs)


def _month_end_sessions(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(sessions, index=sessions)
    return pd.DatetimeIndex(s.groupby(sessions.to_period("M")).max().to_numpy())


def sector_momentum_rows(d1: Dict[str, pd.DataFrame], etfs: List[str], paths: Dict[str, PricePath], start: str,
                         end: str, sp: SectorMomParams = SectorMomParams(), period_fn=None) -> pd.DataFrame:
    """Notional trade rows of the monthly sector-momentum book. Ranks are taken at each month-end close in
    [start, end]; the new legs are entered at the next session's OPEN; a leg is held while it stays selected and
    exits at the open of the session after the month-end it drops out. A leg still held at the end of the data
    exits at the last close (exit_reason 'rebalance' either way)."""
    closes = pd.DataFrame({e: _daily_close(d1[e]) for e in etfs}).sort_index()
    sess = closes.index
    mom = closes.shift(sp.skip) / closes.shift(sp.lookback) - 1.0
    me = _month_end_sessions(sess)
    me = me[(me >= pd.Timestamp(start)) & (me <= pd.Timestamp(end))]
    held: Dict[tuple, dict] = {}     # (etf, dir) -> open row
    rows: List[dict] = []
    per_leg = sp.notional_per_side / sp.k
    last_sess = sess[-1]

    def bar(etf: str, day: pd.Timestamp):
        p = paths[etf]
        i = p.sessions.get_indexer([day])[0]
        return i

    for t in me:
        k_next = sess.searchsorted(t, side="right")
        if k_next >= len(sess):
            break
        nxt = sess[k_next]
        m = mom.loc[t].dropna()
        if len(m) < 2 * sp.k:
            continue
        ranked = m.sort_values(kind="mergesort")
        want = {(e, -1) for e in ranked.index[:sp.k]} | {(e, 1) for e in ranked.index[-sp.k:]}
        for key in list(held):
            if key not in want:            # exit at the next open
                r = held.pop(key)
                i = bar(key[0], nxt)
                if i < 0:
                    continue
                p = paths[key[0]]
                r.update(exit_ts=pd.Timestamp(p.ts[i]), exit_price=float(p.open[i]))
                rows.append(r)
        for (e, d) in sorted(want):
            if (e, d) in held:
                continue
            i = bar(e, nxt)
            if i < 0:
                continue
            p = paths[e]
            held[(e, d)] = {"symbol": e, "direction": d, "sleeve": "sector_mom", "size_mode": "notional",
                            "notional_frac": per_leg, "signal_session": t, "entry_session": nxt,
                            "entry_ts": pd.Timestamp(p.ts[i]), "entry_price": float(p.open[i]),
                            "exit_reason": "rebalance", "sl_price": np.nan, "net_R": np.nan, "R": np.nan,
                            "signal_strength": float(m[e]), "entry_slot": 0}
    for key, r in held.items():         # still open at the end of the data: close at the last bar
        p = paths[key[0]]
        r.update(exit_ts=pd.Timestamp(p.ts[-1]), exit_price=float(p.close[-1]))
        rows.append(r)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["gross_ret"] = out["direction"] * (out["exit_price"] / out["entry_price"] - 1.0)
    if period_fn is not None:
        out["period"] = out["signal_session"].map(period_fn)
    return out.sort_values(["entry_ts", "symbol"]).reset_index(drop=True)


def sector_momentum_monthly(d1: Dict[str, pd.DataFrame], etfs: List[str], start: str, end: str,
                            sp: SectorMomParams = SectorMomParams(), rng: Optional[np.random.Generator] = None,
                            n_random: int = 0) -> pd.DataFrame:
    """Open-to-open spread return per month (long top-k minus short bottom-k, equal weight, gross of costs), plus the
    mean of `n_random` random k-vs-k selections per month (the matched random-ranking null)."""
    closes = pd.DataFrame({e: _daily_close(d1[e]) for e in etfs}).sort_index()
    opens = pd.DataFrame({e: pd.Series(d1[e]["open"].to_numpy(float), index=_daily_close(d1[e]).index)
                          for e in etfs}).sort_index()
    sess = closes.index
    mom = closes.shift(sp.skip) / closes.shift(sp.lookback) - 1.0
    me = _month_end_sessions(sess)
    me = me[(me >= pd.Timestamp(start)) & (me <= pd.Timestamp(end))]
    rows = []
    for a, b in zip(me[:-1], me[1:]):
        ia, ib = sess.searchsorted(a, side="right"), sess.searchsorted(b, side="right")
        if ib >= len(sess):
            break
        m = mom.loc[a].dropna()
        if len(m) < 2 * sp.k:
            continue
        r = opens.iloc[ib] / opens.iloc[ia] - 1.0
        ranked = m.sort_values(kind="mergesort")
        lo, hi = list(ranked.index[:sp.k]), list(ranked.index[-sp.k:])
        row = {"month_end": a, "spread": float(r[hi].mean() - r[lo].mean()), "long": float(r[hi].mean()),
               "short": float(r[lo].mean())}
        if rng is not None and n_random > 0:
            names = list(m.index)
            sims = []
            for _ in range(n_random):
                pick = rng.permutation(names)
                sims.append(float(r[list(pick[:sp.k])].mean() - r[list(pick[sp.k:2 * sp.k])].mean()))
            row["random_spread"] = float(np.mean(sims))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# H1: paired hedges
# --------------------------------------------------------------------------------------
def attach_pair_hedges(primary: pd.DataFrame, paths: Dict[str, PricePath], hedge: str = "sector",
                       ratio_mode: str = "beta", ratio_clip=(0.5, 1.5), ratio_scale: float = 1.0,
                       fixed_ratio: float = 1.0, benchmark: str = "SPY", id_offset: int = 0):
    """Tag primary rows with pair_id / hedge_symbol / hedge_ratio and build their hedge legs.

    hedge       'sector' (the row's sector_etf) | 'spy'
    ratio_mode  'beta'  : clip(beta_at_signal, ratio_clip) x ratio_scale  (beta = the scanner's rolling sector beta,
                          estimated through the bar before the signal - causal)
                'fixed' : fixed_ratio x ratio_scale
    Returns (tagged primary rows, hedge rows)."""
    prim = primary.copy().reset_index(drop=True)
    prim["pair_id"] = np.arange(len(prim)) + id_offset
    prim["hedge_symbol"] = prim["sector_etf"] if hedge == "sector" else benchmark
    if ratio_mode == "beta":
        b = pd.to_numeric(prim.get("beta"), errors="coerce").fillna(1.0)
        prim["hedge_ratio"] = b.clip(*ratio_clip) * ratio_scale
    else:
        prim["hedge_ratio"] = fixed_ratio * ratio_scale
    legs = build_pair_hedges(prim, paths)
    if len(legs):
        legs["sleeve"] = prim["sleeve"].iloc[0] if "sleeve" in prim else "pair"
        legs["sector_etf"] = legs["symbol"]
    return prim, legs


def pair_R(row_R: np.ndarray, entry: np.ndarray, stop_dist: np.ndarray, hedge_ratio: np.ndarray,
           hedge_gross_ret: np.ndarray, days: np.ndarray, cost_rt: float, borrow_bps: float) -> np.ndarray:
    """Pair net R per unit of primary risk: primary net R + hedge_ratio x (hedge gross return - RT cost - borrow) x
    entry / stop distance (the hedge's notional is hedge_ratio x the primary's entry notional)."""
    borrow = borrow_bps / 1e4 * np.maximum(days, 0) / 365.0
    return row_R + hedge_ratio * (hedge_gross_ret - cost_rt - borrow) * entry / stop_dist
