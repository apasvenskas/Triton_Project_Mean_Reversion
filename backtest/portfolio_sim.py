"""
Project Trident (version 2) - causal bar-by-bar portfolio (mark-to-market) simulators and scorecards.

simulate_portfolio  the v1 simulator, unchanged (long-only books; regression-locked against v1).
simulate_book       the v2 LONG + SHORT simulator (a strict superset: on a long-only risk-sized book with default
                    settings it reproduces simulate_portfolio to the cent - tested). Adds:
                      * native daily short borrow on open short notional: shares x prior close x rate x calendar days
                        / 365, booked at the next session (100 bps/yr base, 300 bps/yr stress);
                      * conservative short accounting: short proceeds earn nothing and short notional counts against
                        gross leverage and free capital (it is never swept into T-bills);
                      * separate long / short risk budgets (risk_pct_long / risk_pct_short), a short-gross cap;
                      * paired legs (size_mode 'hedge': hedge_ratio x the primary's realised entry notional, entered
                        on the same bar, gross-cap scaling applied to the pair as one unit);
                      * notional rows (size_mode 'notional': notional_frac x equity, e.g. sector-momentum legs);
                      * a daily-rebalanced beta-hedge overlay (OverlaySpec) on the market ETF;
                      * long / short / net exposure series and per-side, per-sleeve, per-leg P&L, R and borrow.

The barrier engine labels trades in R. This module turns a set of TAKEN trades into a dollar equity curve on
the 1H RTH clock (the SPY path), so that idle cash, overlapping positions, leverage and drawdown are measured
instead of assumed.

Causality
    * sizing for an entry at bar t's open uses the equity marked at the close of bar t-1 and the positions
      open at that moment - nothing at or after t's open;
    * exits fill at the engine's own leg prices on the bar the engine booked them (partials included);
    * cash freed by an exit during bar t is only re-deployed (SPY core) at the open of bar t+1;
    * the T-bill sweep accrues on the free capital at the previous session's close, at that month's rate.

Sizing
    risk        shares = risk_pct * equity * size_mult / |entry - initial stop|     (1R = risk_pct of equity)
    fixed_slot  shares = equity / n_slots * size_mult / entry                       (equal notional slots)
    max_gross_leverage optionally scales an entry down so strategy gross notional / equity stays under the cap.

Idle capital
    tbill       free capital (equity - strategy gross notional, if positive) earns the 3-month T-bill rate
                (FRED TB3MS monthly, discount basis - the table below), or a flat `tbill_apy` if given;
                negative free capital (gross leverage > 1) pays T-bill + margin_spread.
    spy_core    free capital is held in SPY (unlevered, `spy_core_frac` of it) and sold down at the open of a
                bar with new entries; re-bought at the next open after exits. SPY trades pay spy_cost_bps.
    spy_overlay `spy_core_frac` of EQUITY is held in SPY at all times (re-targeted at every entry / exit bar);
                the tactical positions sit on top, financed at T-bill + margin_spread (a portable-alpha overlay).

Costs
    Trade costs follow the engine's CostParams exactly (entry side on the full size at entry, exit side per leg),
    so a trade's dollar P&L / (risk_pct * equity at entry * size_mult) equals its net_R (tested).
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backtest.triple_barrier_engine import LABELLED_EXITS, CostParams, PricePath

# v2 book rows: labelled barrier exits + hedge legs covered with their primary + notional rebalance exits
BOOK_EXITS = tuple(LABELLED_EXITS) + ("pair_moc", "rebalance")
SIZE_MODES_V2 = ("risk", "notional", "hedge")

TZ_ET = "America/New_York"

# FRED TB3MS (3-Month Treasury Bill Secondary Market Rate, Discount Basis, % p.a., monthly average),
# retrieved 2026-11-14 from https://fred.stlouisfed.org/data/TB3MS
TB3MS_MONTHLY: Dict[str, float] = {
    "2020-12": 0.09, "2021-01": 0.08, "2021-02": 0.04, "2021-03": 0.03, "2021-04": 0.02, "2021-05": 0.02,
    "2021-06": 0.04, "2021-07": 0.05, "2021-08": 0.05, "2021-09": 0.04, "2021-10": 0.05, "2021-11": 0.05,
    "2021-12": 0.06, "2022-01": 0.15, "2022-02": 0.33, "2022-03": 0.44, "2022-04": 0.76, "2022-05": 0.98,
    "2022-06": 1.49, "2022-07": 2.23, "2022-08": 2.63, "2022-09": 3.13, "2022-10": 3.72, "2022-11": 4.15,
    "2022-12": 4.25, "2023-01": 4.54, "2023-02": 4.65, "2023-03": 4.69, "2023-04": 4.92, "2023-05": 5.14,
    "2023-06": 5.16, "2023-07": 5.25, "2023-08": 5.30, "2023-09": 5.32, "2023-10": 5.34, "2023-11": 5.27,
    "2023-12": 5.24, "2024-01": 5.22, "2024-02": 5.24, "2024-03": 5.24, "2024-04": 5.24, "2024-05": 5.25,
    "2024-06": 5.24, "2024-07": 5.20, "2024-08": 5.05, "2024-09": 4.72, "2024-10": 4.51, "2024-11": 4.42,
    "2024-12": 4.27, "2025-01": 4.21, "2025-02": 4.22, "2025-03": 4.20, "2025-04": 4.21, "2025-05": 4.25,
    "2025-06": 4.23, "2025-07": 4.25, "2025-08": 4.12, "2025-09": 3.92, "2025-10": 3.82, "2025-11": 3.78,
    "2025-12": 3.59, "2026-01": 3.57, "2026-02": 3.60, "2026-03": 3.61, "2026-04": 3.61, "2026-05": 3.60,
    "2026-06": 3.66, "2026-07": 3.73, "2026-08": 3.72, "2026-09": 3.94, "2026-10": 4.05,
}
SIZING_MODES = ("risk", "fixed_slot")
IDLE_MODES = ("none", "tbill", "spy_core", "spy_overlay")


def tbill_apy_for(session: pd.Timestamp, flat: Optional[float] = None) -> float:
    """Annual rate (decimal) for a session: the flat override, else TB3MS for that month (last known month if later)."""
    if flat is not None:
        return float(flat)
    key = pd.Timestamp(session).strftime("%Y-%m")
    if key in TB3MS_MONTHLY:
        return TB3MS_MONTHLY[key] / 100.0
    keys = sorted(TB3MS_MONTHLY)
    return TB3MS_MONTHLY[keys[-1] if key > keys[-1] else keys[0]] / 100.0


@dataclass
class PortfolioSimParams:
    initial_capital: float = 100_000.0
    sizing: str = "risk"
    risk_pct: float = 0.01                    # equity fraction per 1R (risk sizing)
    n_slots: int = 8                          # fixed_slot sizing
    use_size_mult: bool = True                # scale by events' size_mult (ML sizer); False = flat 1.0x
    max_gross_leverage: Optional[float] = None
    idle: str = "none"                        # none | tbill | spy_core
    tbill_apy: Optional[float] = None         # flat override of the TB3MS table (e.g. 0.045)
    margin_spread: float = 0.015              # borrow = T-bill + spread on negative free capital
    spy_core_frac: float = 1.0
    spy_cost_bps_per_side: float = 1.0
    compounding: bool = True                  # size on current equity (True) or on initial capital

    def __post_init__(self) -> None:
        if self.sizing not in SIZING_MODES:
            raise ValueError(f"sizing must be one of {SIZING_MODES}")
        if self.idle not in IDLE_MODES:
            raise ValueError(f"idle must be one of {IDLE_MODES}")
        if self.risk_pct <= 0 or self.n_slots < 1 or self.initial_capital <= 0:
            raise ValueError("risk_pct > 0, n_slots >= 1, initial_capital > 0")
        if self.max_gross_leverage is not None and self.max_gross_leverage <= 0:
            raise ValueError("max_gross_leverage must be > 0 or None")
        if not 0 <= self.spy_core_frac <= 1:
            raise ValueError("spy_core_frac must be in [0, 1]")


@dataclass
class SimResult:
    equity: pd.Series                 # bar-close equity (UTC index)
    daily_equity: pd.Series           # last bar of each session (session-date index)
    gross_lev: pd.Series              # strategy gross notional / equity at each bar close
    n_open: pd.Series                 # strategy positions open during each bar
    spy_weight: pd.Series             # SPY core notional / equity at each bar close
    trades: pd.DataFrame              # one row per simulated trade with dollar P&L
    interest: float = 0.0
    spy_cost: float = 0.0
    params: Optional[PortfolioSimParams] = None
    window: Tuple[pd.Timestamp, pd.Timestamp] = (None, None)


# --------------------------------------------------------------------------------------
# Trade legs
# --------------------------------------------------------------------------------------
def trade_legs(row) -> List[Tuple[pd.Timestamp, str, float, float]]:
    """[(exit bar ts, reason, price, fraction)] - the engine's exit_legs for extended exits, else one full leg."""
    legs = getattr(row, "exit_legs", None)
    if isinstance(legs, str) and legs.startswith("["):
        return [(pd.Timestamp(t), r, float(p), float(f)) for t, r, p, f in json.loads(legs)]
    return [(pd.Timestamp(row.exit_ts), str(row.exit_reason), float(row.exit_price), 1.0)]


def _to_utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# --------------------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------------------
def simulate_portfolio(trades: pd.DataFrame, paths: Dict[str, PricePath], clock_path: PricePath,
                       params: PortfolioSimParams, costs: CostParams,
                       start=None, end=None) -> SimResult:
    """Bar-by-bar MTM simulation of `trades` (taken, labelled events) on clock_path's bars in [start, end].

    `trades` needs: symbol, direction, entry_ts, entry_price, sl_price, exit_ts, exit_price, exit_reason
    (+ exit_legs for extended exits, size_mult if use_size_mult). The window is extended to the last exit.
    """
    p = params
    tr = trades[trades["exit_reason"].isin(LABELLED_EXITS)].copy()
    tr["entry_ts"] = pd.to_datetime(tr["entry_ts"], utc=True)
    tr["exit_ts"] = pd.to_datetime(tr["exit_ts"], utc=True)
    tr = tr.sort_values(["entry_ts", "symbol"], kind="mergesort").reset_index(drop=True)

    clock_ts = pd.DatetimeIndex(pd.to_datetime(clock_path.ts, utc=True))
    t0 = _to_utc(start) if start is not None else (tr["entry_ts"].min() if len(tr) else clock_ts[0])
    t1 = _to_utc(end) if end is not None else clock_ts[-1]
    if len(tr):
        t1 = max(t1, tr["exit_ts"].max())
    sel = (clock_ts >= t0) & (clock_ts <= t1)
    cidx = np.flatnonzero(sel)
    if cidx.size == 0:
        raise ValueError("empty simulation window")
    ts = clock_ts[cidx]
    spy_o, spy_c = clock_path.open[cidx], clock_path.close[cidx]
    sess = pd.DatetimeIndex(ts.tz_convert(TZ_ET).tz_localize(None).normalize())
    pos_of_ts = {t: k for k, t in enumerate(ts)}

    # per-symbol close lookup on the clock (carry the last close forward over a missing bar)
    close_on_clock: Dict[str, np.ndarray] = {}
    for sym in tr["symbol"].unique():
        pth = paths[sym]
        s = pd.Series(pth.close, index=pd.DatetimeIndex(pd.to_datetime(pth.ts, utc=True)))
        s = s[~s.index.duplicated(keep="last")]
        close_on_clock[sym] = s.reindex(s.index.union(ts)).ffill().reindex(ts).to_numpy(float)

    entries_at: Dict[int, List[int]] = {}
    legs_at: Dict[int, List[Tuple[int, str, float, float]]] = {}
    legs_by_trade = []
    for j, row in enumerate(tr.itertuples(index=False)):
        k = pos_of_ts.get(row.entry_ts)
        if k is None:       # entry bar not on the clock (SPY bar missing): first clock bar at/after it
            k = int(np.searchsorted(ts.asi8, row.entry_ts.value, side="left"))
            if k >= len(ts):
                legs_by_trade.append([])
                continue
        entries_at.setdefault(k, []).append(j)
        legs = trade_legs(row)
        legs_by_trade.append(legs)
        for (lt, reason, price, frac) in legs:
            kk = pos_of_ts.get(_to_utc(lt))
            if kk is None:
                kk = min(int(np.searchsorted(ts.asi8, _to_utc(lt).value, side="left")), len(ts) - 1)
            legs_at.setdefault(kk, []).append((j, reason, price, frac))

    n = len(ts)
    equity = np.empty(n)
    gross = np.zeros(n)
    nopen = np.zeros(n, dtype=int)
    spyw = np.zeros(n)
    cash = p.initial_capital
    spy_sh = 0.0
    open_sh: Dict[int, float] = {}          # trade j -> signed shares still open
    tr_shares = np.zeros(len(tr))
    tr_pnl = np.zeros(len(tr))
    tr_risk_usd = np.zeros(len(tr))
    tr_eq_entry = np.full(len(tr), np.nan)
    tr_skipped = np.zeros(len(tr), dtype=bool)
    tr_scale = np.ones(len(tr))
    tr_lev_entry = np.full(len(tr), np.nan)
    interest = 0.0
    spy_cost_total = 0.0
    spy_cost = p.spy_cost_bps_per_side / 1e4
    cps = costs.per_side
    size_mult = (pd.to_numeric(tr["size_mult"], errors="coerce").fillna(1.0).to_numpy(float)
                 if (p.use_size_mult and "size_mult" in tr.columns) else np.ones(len(tr)))
    sym_arr = tr["symbol"].to_numpy()
    dir_arr = tr["direction"].astype(int).to_numpy()
    entry_arr = tr["entry_price"].astype(float).to_numpy()
    stop_dist = np.abs(entry_arr - tr["sl_price"].astype(float).to_numpy())
    prev_equity = p.initial_capital
    prev_close_k = -1
    spy_mode = p.idle in ("spy_core", "spy_overlay")
    rebalance_pending = spy_mode

    def strat_value(k: int) -> Tuple[float, float]:
        val, gr = 0.0, 0.0
        for j, sh in open_sh.items():
            px = close_on_clock[sym_arr[j]][k]
            val += sh * px
            gr += abs(sh) * px
        return val, gr

    for k in range(n):
        # ---- 1. new session: accrue interest / margin on yesterday's free capital --------------------------
        if k > 0 and sess[k] != sess[k - 1]:
            _, gr_prev = strat_value(k - 1)
            free = prev_equity - gr_prev - abs(spy_sh) * spy_c[k - 1]     # capital not tied up in any position
            rate = tbill_apy_for(sess[k - 1], p.tbill_apy)
            days = max(1, (sess[k] - sess[k - 1]).days)
            if free > 0 and p.idle == "tbill":
                accr = free * rate * days / 365.0
            elif free < 0:          # gross exposure above equity is borrowed in every mode
                accr = free * (rate + p.margin_spread) * days / 365.0
            else:
                accr = 0.0
            cash += accr
            interest += accr

        # ---- 2. entries at this bar's open (sized on the previous close's equity) ---------------------------
        new = entries_at.get(k, [])
        if new:
            base_eq = prev_equity if p.compounding else p.initial_capital
            _, gr_now = strat_value(prev_close_k) if prev_close_k >= 0 else (0.0, 0.0)
            for j in new:
                if p.sizing == "risk":
                    risk_usd = p.risk_pct * base_eq * size_mult[j]
                    sh = risk_usd / stop_dist[j] if stop_dist[j] > 0 else 0.0
                else:
                    sh = base_eq / p.n_slots * size_mult[j] / entry_arr[j]
                    risk_usd = sh * stop_dist[j]
                if p.max_gross_leverage is not None and prev_equity > 0:
                    room = p.max_gross_leverage * prev_equity - gr_now
                    want = sh * entry_arr[j]
                    if want > room:
                        scale = max(0.0, room / want) if want > 0 else 0.0
                        tr_scale[j] = scale
                        sh *= scale
                        risk_usd *= scale
                if sh <= 0:
                    tr_skipped[j] = True
                    continue
                signed = dir_arr[j] * sh
                cash -= signed * entry_arr[j]
                c_in = sh * entry_arr[j] * cps
                cash -= c_in
                tr_pnl[j] -= c_in
                open_sh[j] = signed
                tr_shares[j] = sh
                tr_risk_usd[j] = risk_usd
                tr_eq_entry[j] = base_eq
                gr_now += sh * entry_arr[j]
                tr_lev_entry[j] = gr_now / prev_equity if prev_equity > 0 else np.nan

        # ---- 3. SPY core: rotate at the open (fund entries / redeploy cash freed on the previous bar) ------
        if spy_mode and (new or rebalance_pending):
            _, gr_open = 0.0, 0.0
            for j, sh in open_sh.items():
                gr_open += abs(sh) * (entry_arr[j] if j in new else close_on_clock[sym_arr[j]][max(prev_close_k, 0)])
            eq_open = prev_equity
            target_val = p.spy_core_frac * (max(0.0, eq_open - gr_open) if p.idle == "spy_core" else max(0.0, eq_open))
            target_sh = target_val / spy_o[k] if spy_o[k] > 0 else 0.0
            d_sh = target_sh - spy_sh
            if abs(d_sh) * spy_o[k] > 1e-6 * max(eq_open, 1.0):
                cash -= d_sh * spy_o[k]
                c = abs(d_sh) * spy_o[k] * spy_cost
                cash -= c
                spy_cost_total += c
                spy_sh = target_sh
            rebalance_pending = False

        # ---- 4. exit legs booked during this bar ------------------------------------------------------------
        nopen[k] = len(open_sh)
        for (j, reason, price, frac) in legs_at.get(k, []):
            if j not in open_sh:
                continue
            sh_leg = tr_shares[j] * frac
            signed = dir_arr[j] * sh_leg
            remaining = open_sh[j] - signed
            if abs(remaining) < 1e-9 * max(tr_shares[j], 1.0):
                signed = open_sh[j]
                remaining = 0.0
            cash += signed * price
            c_out = abs(signed) * (price if costs.exit_cost_on_fill else entry_arr[j]) * cps
            cash -= c_out
            tr_pnl[j] += signed * (price - entry_arr[j]) - c_out
            if remaining == 0.0:
                del open_sh[j]
            else:
                open_sh[j] = remaining
            if spy_mode:
                rebalance_pending = True

        # ---- 5. mark at the close ---------------------------------------------------------------------------
        val, gr = strat_value(k)
        eq = cash + val + spy_sh * spy_c[k]
        equity[k] = eq
        gross[k] = gr / eq if eq > 0 else np.nan
        spyw[k] = spy_sh * spy_c[k] / eq if eq > 0 else np.nan
        prev_equity = eq
        prev_close_k = k

    idx = ts
    eq_s = pd.Series(equity, index=idx, name="equity")
    daily = eq_s.groupby(sess).last()
    out_tr = tr.assign(shares=tr_shares, pnl_usd=tr_pnl, risk_usd=tr_risk_usd, equity_at_entry=tr_eq_entry,
                       lev_scale=tr_scale, gross_lev_at_entry=tr_lev_entry, skipped=tr_skipped)
    return SimResult(equity=eq_s, daily_equity=daily, gross_lev=pd.Series(gross, index=idx),
                     n_open=pd.Series(nopen, index=idx), spy_weight=pd.Series(spyw, index=idx),
                     trades=out_tr, interest=interest, spy_cost=spy_cost_total, params=p, window=(ts[0], ts[-1]))


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def _dd(series: pd.Series) -> Tuple[float, float]:
    peak = series.cummax()
    dd = series - peak
    k = int(np.argmin(dd.to_numpy())) if len(dd) else 0
    return float(dd.iloc[k]) if len(dd) else 0.0, float((dd / peak).min()) if len(dd) else 0.0


def equity_metrics(daily: pd.Series, bar_equity: Optional[pd.Series] = None, start_capital: Optional[float] = None) -> dict:
    """Return / risk metrics of a daily equity series (Sharpe and Sortino on daily returns, rf = 0, sqrt(252))."""
    d = daily.dropna()
    if len(d) < 2:
        return {}
    e0 = float(start_capital) if start_capital is not None else float(d.iloc[0])
    e1 = float(d.iloc[-1])
    days = max(1.0, (pd.Timestamp(d.index[-1]) - pd.Timestamp(d.index[0])).days)
    years = days / 365.25
    ret = d.pct_change().dropna()
    if start_capital is not None:
        ret = pd.concat([pd.Series([d.iloc[0] / e0 - 1.0]), ret], ignore_index=True)
    sd = float(ret.std(ddof=1))
    downside = ret[ret < 0]
    dsd = float(np.sqrt((downside ** 2).sum() / len(ret))) if len(ret) else float("nan")
    path = pd.concat([pd.Series([e0]), d.reset_index(drop=True)], ignore_index=True)
    dd_usd, dd_pct = _dd(path)
    total = e1 / e0 - 1.0
    cagr = (e1 / e0) ** (1.0 / years) - 1.0 if e1 > 0 else -1.0
    out = {
        "start_equity": e0, "end_equity": e1, "pnl_usd": e1 - e0, "total_return_pct": 100 * total,
        "cagr_pct": 100 * cagr, "max_dd_usd": dd_usd, "max_dd_pct": 100 * dd_pct,
        "return_over_maxdd": (total / abs(dd_pct)) if dd_pct < 0 else float("inf"),
        "calmar": (cagr / abs(dd_pct)) if dd_pct < 0 else float("inf"),
        "sharpe": float(ret.mean() / sd * math.sqrt(252)) if sd > 0 else float("nan"),
        "sortino": float(ret.mean() / dsd * math.sqrt(252)) if dsd > 0 else float("nan"),
        "vol_ann_pct": 100 * sd * math.sqrt(252), "years": years, "n_days": int(len(d)),
    }
    if bar_equity is not None and len(bar_equity):
        b = pd.concat([pd.Series([e0]), bar_equity.reset_index(drop=True)], ignore_index=True)
        out["max_dd_intraday_pct"] = 100 * _dd(b)[1]
    return out


def benchmark_buy_hold(clock_path: PricePath, t0, t1, capital: float = 100_000.0) -> Tuple[dict, pd.Series]:
    """SPY bought at the first bar's open of [t0, t1], held to the last close (bars are dividend-adjusted)."""
    ts = pd.DatetimeIndex(pd.to_datetime(clock_path.ts, utc=True))
    m = (ts >= _to_utc(t0)) & (ts <= _to_utc(t1))
    idx = np.flatnonzero(m)
    sh = capital / clock_path.open[idx[0]]
    eq = pd.Series(sh * clock_path.close[idx], index=ts[idx])
    sess = pd.DatetimeIndex(eq.index.tz_convert(TZ_ET).tz_localize(None).normalize())
    daily = eq.groupby(sess).last()
    return equity_metrics(daily, eq, start_capital=capital), daily


def _trade_block(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    r = t["sized_R_sim"].astype(float)
    usd = t["pnl_usd"].astype(float)
    w, l = usd[usd > 0], usd[usd <= 0]
    hold_days = (pd.to_datetime(t["exit_ts"], utc=True) - pd.to_datetime(t["entry_ts"], utc=True)).dt.total_seconds() / 86400
    return {
        "n": int(len(t)), "win_rate_pct": 100 * float((usd > 0).mean()),
        "wins": int(len(w)), "losses": int(len(l)), "win_loss_count_ratio": float(len(w) / len(l)) if len(l) else float("inf"),
        "avg_win_usd": float(w.mean()) if len(w) else 0.0, "avg_loss_usd": float(l.mean()) if len(l) else 0.0,
        "payoff_ratio": float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else float("nan"),
        "profit_factor": float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else float("inf"),
        "pnl_usd": float(usd.sum()), "total_R": float(r.sum()), "mean_R": float(r.mean()),
        "avg_hold_bars": float(t["bars_held"].mean()), "avg_hold_sessions": float(t["sessions_held"].mean()),
        "avg_hold_days": float(hold_days.mean()),
        "avg_mfe_atr": float(t["mfe_atr"].mean()) if "mfe_atr" in t else float("nan"),
        "avg_mae_atr": float(t["mae_atr"].mean()) if "mae_atr" in t else float("nan"),
    }


def scorecard(res: SimResult, clock_path: PricePath, base_mean_R: Optional[Dict[str, float]] = None) -> dict:
    """Everything the main.py scorecard prints, for one simulated window."""
    p = res.params
    m = equity_metrics(res.daily_equity, res.equity, start_capital=p.initial_capital)
    t = res.trades[~res.trades["skipped"]].copy()
    mult = t["size_mult"].astype(float) if (p.use_size_mult and "size_mult" in t) else 1.0
    t["sized_R_sim"] = t["net_R"].astype(float) * (mult * t["lev_scale"].astype(float) if p.sizing == "risk" else 1.0)
    trades = _trade_block(t)
    trades["by_outcome"] = {"winners": _trade_block(t[t["pnl_usd"] > 0]), "losers": _trade_block(t[t["pnl_usd"] <= 0])}
    trades["by_side"] = {s: _trade_block(t[t["direction"] == d]) for s, d in (("long", 1), ("short", -1))}
    trades["exit_mix_pct"] = {k: 100 * float(v) for k, v in t["exit_reason"].value_counts(normalize=True).items()}
    flat = float((res.n_open == 0).mean())
    bench, bench_daily = benchmark_buy_hold(clock_path, res.window[0], res.window[1], p.initial_capital)
    strat_ret = res.daily_equity.pct_change().dropna()
    spy_ret = bench_daily.pct_change().reindex(strat_ret.index).dropna()
    sr = strat_ret.reindex(spy_ret.index)
    beta = float(np.cov(sr, spy_ret)[0, 1] / np.var(spy_ret, ddof=1)) if len(spy_ret) > 2 else float("nan")
    out = {
        "window": [str(res.window[0]), str(res.window[1])],
        "sim": {"sizing": p.sizing, "risk_pct": p.risk_pct, "n_slots": p.n_slots, "idle": p.idle,
                "tbill_apy": p.tbill_apy if p.tbill_apy is not None else "TB3MS monthly",
                "max_gross_leverage": p.max_gross_leverage, "use_size_mult": p.use_size_mult,
                "initial_capital": p.initial_capital},
        "equity": m,
        "exposure": {"avg_gross_leverage": float(res.gross_lev.mean()), "max_gross_leverage": float(res.gross_lev.max()),
                     "pct_hours_flat": 100 * flat, "avg_open_positions": float(res.n_open.mean()),
                     "max_open_positions": int(res.n_open.max()),
                     "avg_spy_core_weight": float(res.spy_weight.mean()),
                     "idle_interest_usd": float(res.interest), "skipped_by_leverage_cap": int(res.trades["skipped"].sum())},
        "trades": trades,
        "benchmark_spy": bench,
        "vs_spy": {"excess_return_pct": m.get("total_return_pct", np.nan) - bench.get("total_return_pct", np.nan),
                   "excess_cagr_pct": m.get("cagr_pct", np.nan) - bench.get("cagr_pct", np.nan),
                   "beta": beta, "corr": float(sr.corr(spy_ret)) if len(spy_ret) > 2 else float("nan")},
    }
    if base_mean_R:
        out["random_entry"] = base_mean_R
    return out


def format_scorecard(name: str, sc: dict) -> str:
    """Fixed-width text block for main.py."""
    e, x, t, b = sc["equity"], sc["exposure"], sc["trades"], sc["benchmark_spy"]
    s = sc["sim"]
    lines = [f"  [{name}]  {sc['window'][0][:10]} -> {sc['window'][1][:10]}  | sizing {s['sizing']}"
             + (f" {100 * s['risk_pct']:.2g}%/R" if s["sizing"] == "risk" else f" {s['n_slots']} slots")
             + f" | idle {s['idle']}" + (f" ({s['tbill_apy']})" if s["idle"] == "tbill" else "")
             + (f" | lev cap {s['max_gross_leverage']}x" if s["max_gross_leverage"] else "")]
    lines.append(f"    PnL ${e['pnl_usd']:>+11,.0f} ({e['total_return_pct']:+.2f}%) | CAGR {e['cagr_pct']:+.2f}% | "
                 f"MaxDD ${e['max_dd_usd']:,.0f} ({e['max_dd_pct']:.2f}%) | Ret/MaxDD {e['return_over_maxdd']:.2f} | "
                 f"Calmar {e['calmar']:.2f} | Sharpe {e['sharpe']:.2f} | Sortino {e['sortino']:.2f}")
    lines.append(f"    exposure: avg lev {x['avg_gross_leverage']:.2f}x, max {x['max_gross_leverage']:.2f}x | flat "
                 f"{x['pct_hours_flat']:.1f}% of hours | avg/max open {x['avg_open_positions']:.2f}/{x['max_open_positions']}"
                 + (f" | SPY core avg {100 * x['avg_spy_core_weight']:.0f}%" if s["idle"] == "spy_core" else "")
                 + (f" | idle interest ${x['idle_interest_usd']:,.0f}" if s["idle"] == "tbill" else ""))
    if t.get("n", 0):
        lines.append(f"    trades {t['n']} | {t['total_R']:+.2f} R (mean {t['mean_R']:+.3f}) | win {t['win_rate_pct']:.1f}% "
                     f"({t['wins']}W/{t['losses']}L = {t['win_loss_count_ratio']:.2f}) | payoff {t['payoff_ratio']:.2f} | "
                     f"PF {t['profit_factor']:.2f} | hold {t['avg_hold_bars']:.1f} bars / {t['avg_hold_sessions']:.2f} "
                     f"sessions / {t['avg_hold_days']:.2f} days")
        w, l = t["by_outcome"]["winners"], t["by_outcome"]["losers"]
        if w.get("n") and l.get("n"):
            lines.append(f"    winners {w['n']}: avg ${w['pnl_usd'] / w['n']:+,.0f}, {w['mean_R']:+.2f} R, {w['avg_hold_sessions']:.1f} "
                         f"sess, MFE {w['avg_mfe_atr']:.2f} ATR | losers {l['n']}: avg ${l['pnl_usd'] / l['n']:+,.0f}, "
                         f"{l['mean_R']:+.2f} R, {l['avg_hold_sessions']:.1f} sess, MAE {l['avg_mae_atr']:.2f} ATR")
        sides = " | ".join(f"{k} n={v['n']} {v.get('total_R', 0):+.2f} R ${v.get('pnl_usd', 0):+,.0f}"
                           for k, v in t["by_side"].items() if v.get("n"))
        lines.append(f"    sides: {sides} | exits " + ", ".join(f"{k} {v:.0f}%" for k, v in t["exit_mix_pct"].items()))
    lines.append(f"    SPY buy&hold: {b['total_return_pct']:+.2f}% | CAGR {b['cagr_pct']:+.2f}% | MaxDD {b['max_dd_pct']:.2f}% | "
                 f"Sharpe {b['sharpe']:.2f} || excess {sc['vs_spy']['excess_return_pct']:+.2f}% | beta {sc['vs_spy']['beta']:.2f} "
                 f"| corr {sc['vs_spy']['corr']:.2f}")
    if sc.get("random_entry"):
        r = sc["random_entry"]
        lines.append(f"    matched random entry: strategy mean_R {r.get('mean_R', float('nan')):+.3f} vs random "
                     f"{r.get('base_mean_R', float('nan')):+.3f} -> lift {r.get('lift_R', float('nan')):+.3f} R")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Multi-sleeve: one shared capital pool
# --------------------------------------------------------------------------------------
def sleeve_candidates(events: pd.DataFrame) -> pd.DataFrame:
    """A sleeve's trades BEFORE portfolio caps (taken + cap-blocked), labelled only: the caps are re-applied once,
    globally, across every sleeve - capping each sleeve first and then the union would cap twice."""
    tk = events["taken"].astype(bool)
    if "cap_blocked" in events.columns:
        tk = tk | events["cap_blocked"].astype(bool)
    out = events[tk & events["exit_reason"].isin(LABELLED_EXITS)].copy()
    return out.drop(columns=[c for c in ("cap_blocked",) if c in out.columns])


def combine_sleeves(events_by_sleeve: Dict[str, pd.DataFrame], portfolio=None,
                    strength_col: str = "signal_strength", default_strength: float = 1.0,
                    sector_of=None) -> pd.DataFrame:
    """Union of several sleeves' pre-cap trades -> one book that trades out of one capital pool.

    1. every sleeve's pre-cap labelled trades are tagged with `sleeve` (missing strength -> default_strength);
    2. one position per SYMBOL across sleeves: walking in entry order (same-bar ties: strength descending, then
       sleeve order, then symbol), an entry is blocked while any sleeve still holds that symbol (exit_ts >= entry_ts)
       -> `cross_blocked`;
    3. the global PortfolioParams caps (max_concurrent_positions / max_per_sector) are applied to the survivors with
       backtest.triple_barrier_engine.apply_portfolio_caps, ranked by `strength_col` -> `cap_blocked`.
    Every decision uses earlier accepted trades only (causal). Returns all rows; `taken` is the final book.
    """
    from backtest.triple_barrier_engine import apply_portfolio_caps
    order = {name: k for k, name in enumerate(events_by_sleeve)}
    parts = []
    for name, ev in events_by_sleeve.items():
        c = sleeve_candidates(ev)
        c["sleeve"] = name
        if strength_col not in c.columns:
            c[strength_col] = default_strength
        c[strength_col] = pd.to_numeric(c[strength_col], errors="coerce").fillna(default_strength)
        parts.append(c)
    book = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if book.empty:
        return book.assign(cross_blocked=pd.Series(dtype=bool), taken=pd.Series(dtype=bool))
    book["entry_ts"] = pd.to_datetime(book["entry_ts"], utc=True)
    book["exit_ts"] = pd.to_datetime(book["exit_ts"], utc=True)
    if sector_of is not None:
        book["cap_group"] = book["symbol"].map(sector_of)
    book["_ord"] = book["sleeve"].map(order)
    book = book.sort_values(["entry_ts", strength_col, "_ord", "symbol"], ascending=[True, False, True, True],
                            kind="mergesort").reset_index(drop=True)
    held: Dict[str, pd.Timestamp] = {}
    cross = np.zeros(len(book), dtype=bool)
    for k, (sym, e, x) in enumerate(zip(book["symbol"], book["entry_ts"], book["exit_ts"])):
        if sym in held and held[sym] >= e:
            cross[k] = True
            continue
        held[sym] = x
    book["cross_blocked"] = cross
    book["taken"] = ~cross
    if portfolio is not None and portfolio.active:
        pp = portfolio if portfolio.priority_col == strength_col else dataclasses.replace(
            portfolio, priority_col=strength_col, priority_ascending=False)
        book = apply_portfolio_caps(book, pp)
    else:
        book["cap_blocked"] = False
    return book.drop(columns=["_ord"])


def sleeve_attribution(res: SimResult) -> pd.DataFrame:
    """Per-sleeve trades / R / dollar P&L of a combined simulation (sums to the book's trade P&L)."""
    t = res.trades[~res.trades["skipped"]]
    if "sleeve" not in t.columns:
        return pd.DataFrame()
    g = t.groupby("sleeve").agg(trades=("pnl_usd", "size"), total_R=("net_R", "sum"), mean_R=("net_R", "mean"),
                                pnl_usd=("pnl_usd", "sum"), win_rate=("pnl_usd", lambda x: float((x > 0).mean())))
    g.loc["(interest / margin)"] = [0, 0.0, np.nan, res.interest, np.nan]
    return g.reset_index()


def restate_costs(trades: pd.DataFrame, costs: CostParams) -> pd.DataFrame:
    """Re-cost labelled trades at another CostParams without re-running the barrier race (same exits, same taken
    set): net_R = R - cost_ret * entry / initial risk, net_ret = gross_ret - cost_ret. Exact for both the legacy
    single-exit and the extended (exit_legs) trades."""
    out = trades.copy()
    cost = []
    for row in out.itertuples(index=False):
        legs = [(p, f) for _, _, p, f in trade_legs(row)]
        cost.append(costs.cost_ret(float(row.entry_price), legs))
    cost = np.asarray(cost, float)
    risk = (out["entry_price"].astype(float) - out["sl_price"].astype(float)).abs()
    out["net_ret"] = out["gross_ret"].astype(float) - cost
    out["net_R"] = out["R"].astype(float) - cost * out["entry_price"].astype(float) / risk
    return out


# ======================================================================================
# Version 2: long + short book simulator
# ======================================================================================
@dataclass
class BookSimParams:
    """Settings of simulate_book. Defaults = the confluence_v1 book (1%/R, T-bill idle, 2x gross cap)."""
    initial_capital: float = 100_000.0
    risk_pct_long: float = 0.01               # equity fraction per 1R on long risk-sized rows
    risk_pct_short: float = 0.01              # equity fraction per 1R on short risk-sized rows
    max_gross_leverage: Optional[float] = 2.0  # |long| + |short| (hedges and overlay included) / equity
    max_short_gross: Optional[float] = None   # short notional of risk / notional rows / equity (hedge legs and the
                                              # overlay are risk-reducing and exempt; they still count in the gross cap)
    idle: str = "tbill"                       # none | tbill
    tbill_apy: Optional[float] = None
    margin_spread: float = 0.015
    borrow_bps: float = 100.0                 # annual borrow fee on open short notional (stocks and ETFs)
    use_size_mult: bool = True
    compounding: bool = True
    idle_yield_frac: float = 1.0              # v4: share of the T-bill rate paid on free cash (0.8 = 80% broker sweep)

    def __post_init__(self) -> None:
        if self.idle not in ("none", "tbill"):
            raise ValueError("BookSimParams.idle must be 'none' or 'tbill'")
        if not 0.0 <= self.idle_yield_frac <= 1.0:
            raise ValueError("BookSimParams.idle_yield_frac must be in [0, 1]")
        if self.risk_pct_long <= 0 or self.risk_pct_short <= 0 or self.initial_capital <= 0:
            raise ValueError("risk_pct_long / risk_pct_short / initial_capital must be > 0")
        if self.max_gross_leverage is not None and self.max_gross_leverage <= 0:
            raise ValueError("max_gross_leverage must be > 0 or None")
        if self.max_short_gross is not None and self.max_short_gross <= 0:
            raise ValueError("max_short_gross must be > 0 or None")
        if self.borrow_bps < 0:
            raise ValueError("borrow_bps must be >= 0")


@dataclass
class OverlaySpec:
    """Daily beta hedge of the long book on one instrument (normally SPY).

    hedge_ratio  session-date-indexed series in [0, 1]: the value at session s is applied at s's OPEN and must be
                 computed from data up to the close of the session before s (features.ls_overlays builds it causally).
    betas        optional symbol -> session-indexed beta series (value at s known at the close before s); missing = 1.0.
    At each open: target short notional = min(hedge_ratio_s x sum(beta_i x long notional_i), max_frac_equity x equity),
    long notional at the entry price for positions opened at this open and at the prior close otherwise; pair-hedged
    primaries are excluded (already hedged). The position is traded only when the change exceeds rebalance_band x
    equity (or to flatten), and is clipped to the room left under the gross cap after the bar's entries."""
    hedge_ratio: pd.Series
    symbol: str = "SPY"
    betas: Optional[Dict[str, pd.Series]] = None
    max_frac_equity: float = 1.0
    rebalance_band: float = 0.01
    hedge_pairs: bool = False
    sleeve: str = "beta_overlay"
    mode: str = "beta_hedge"                  # beta_hedge | equity_short | hybrid
    equity_ratio: Optional[pd.Series] = None  # optional equity-fraction short leg for mode="hybrid"

    def __post_init__(self) -> None:
        if self.mode not in ("beta_hedge", "equity_short", "hybrid"):
            raise ValueError(f"OverlaySpec.mode must be beta_hedge | equity_short | hybrid, got {self.mode!r}")


@dataclass
class BookResult:
    equity: pd.Series
    daily_equity: pd.Series
    gross_lev: pd.Series
    long_gross: pd.Series
    short_gross: pd.Series
    net_exposure: pd.Series
    n_open: pd.Series
    n_long: pd.Series
    n_short: pd.Series
    trades: pd.DataFrame
    overlay: pd.DataFrame
    interest: float = 0.0
    borrow: float = 0.0
    overlay_cost: float = 0.0
    params: Optional[BookSimParams] = None
    window: Tuple[pd.Timestamp, pd.Timestamp] = (None, None)


def overlay_target_notional(hedge_ratio: float, long_beta_notional: float, equity: float, max_frac_equity: float,
                            gross_room: float, mode: str = "beta_hedge", equity_ratio: float = 0.0) -> float:
    """Short notional the overlay should hold (>= 0): shared by simulate_book and a live rebalancer."""
    if mode not in ("beta_hedge", "equity_short", "hybrid"):
        raise ValueError(f"unknown overlay mode {mode!r}")
    if equity <= 0:
        return 0.0
    if mode == "beta_hedge":
        if not (np.isfinite(hedge_ratio) and hedge_ratio > 0) or long_beta_notional <= 0:
            return 0.0
        tgt = min(float(hedge_ratio) * long_beta_notional, max_frac_equity * equity)
        return float(max(0.0, min(tgt, gross_room)))
    if mode == "equity_short":
        if not (np.isfinite(hedge_ratio) and hedge_ratio > 0):
            return 0.0
        tgt = min(float(hedge_ratio) * equity, max_frac_equity * equity)
        return float(max(0.0, min(tgt, gross_room)))
    # mode == "hybrid"
    hr = float(hedge_ratio) if (np.isfinite(hedge_ratio) and hedge_ratio > 0) else 0.0
    er = float(equity_ratio) if (np.isfinite(equity_ratio) and equity_ratio > 0) else 0.0
    raw = hr * max(0.0, long_beta_notional) + er * equity
    if raw <= 0:
        return 0.0
    tgt = min(raw, max_frac_equity * equity)
    return float(max(0.0, min(tgt, gross_room)))


def _series_at(s: Optional[pd.Series], day: pd.Timestamp, default: float) -> float:
    if s is None:
        return default
    v = s.get(day, np.nan)
    return float(v) if np.isfinite(v) else default


def simulate_book(trades: pd.DataFrame, paths: Dict[str, PricePath], clock_path: PricePath, params: BookSimParams,
                  costs: CostParams, start=None, end=None, overlay: Optional[OverlaySpec] = None) -> BookResult:
    """Bar-by-bar MTM simulation of a long + short book on clock_path's bars in [start, end] (see module docstring).

    trades columns: symbol, direction, entry_ts, entry_price, sl_price, exit_ts, exit_price, exit_reason
    (+ exit_legs, size_mult, sleeve). Optional v2 columns: size_mode ('risk' default | 'notional' | 'hedge'),
    notional_frac (notional rows), pair_id (primary and hedge rows), hedge_ratio (hedge rows).
    Same-bar order: entry_ts, primaries before hedges, symbol (identical to simulate_portfolio on a book without hedges).
    """
    p = params
    tr = trades[trades["exit_reason"].isin(BOOK_EXITS)].copy()
    tr["entry_ts"] = pd.to_datetime(tr["entry_ts"], utc=True)
    tr["exit_ts"] = pd.to_datetime(tr["exit_ts"], utc=True)
    if "size_mode" not in tr.columns:
        tr["size_mode"] = "risk"
    tr["size_mode"] = tr["size_mode"].fillna("risk").astype(str)
    bad = set(tr["size_mode"]) - set(SIZE_MODES_V2)
    if bad:
        raise ValueError(f"unknown size_mode {bad}")
    tr["_leg"] = (tr["size_mode"] == "hedge").astype(int)
    tr = tr.sort_values(["entry_ts", "_leg", "symbol"], kind="mergesort").reset_index(drop=True)

    clock_ts = pd.DatetimeIndex(pd.to_datetime(clock_path.ts, utc=True))
    t0 = _to_utc(start) if start is not None else (tr["entry_ts"].min() if len(tr) else clock_ts[0])
    t1 = _to_utc(end) if end is not None else clock_ts[-1]
    if len(tr):
        t1 = max(t1, tr["exit_ts"].max())
    cidx = np.flatnonzero((clock_ts >= t0) & (clock_ts <= t1))
    if cidx.size == 0:
        raise ValueError("empty simulation window")
    ts = clock_ts[cidx]
    sess = pd.DatetimeIndex(ts.tz_convert(TZ_ET).tz_localize(None).normalize())
    pos_of_ts = {t: k for k, t in enumerate(ts)}

    def on_clock(sym: str, field_: str = "close") -> np.ndarray:
        pth = paths[sym]
        s_ = pd.Series(getattr(pth, field_), index=pd.DatetimeIndex(pd.to_datetime(pth.ts, utc=True)))
        s_ = s_[~s_.index.duplicated(keep="last")]
        return s_.reindex(s_.index.union(ts)).ffill().reindex(ts).to_numpy(float)

    syms = set(tr["symbol"].unique())
    close_on_clock: Dict[str, np.ndarray] = {sym: on_clock(sym) for sym in syms}
    ov = overlay
    if ov is not None:
        ov_close = close_on_clock.get(ov.symbol, None)
        if ov_close is None:
            ov_close = on_clock(ov.symbol)
        o_ = paths[ov.symbol]
        so = pd.Series(o_.open, index=pd.DatetimeIndex(pd.to_datetime(o_.ts, utc=True)))
        so = so[~so.index.duplicated(keep="last")]
        ov_open = so.reindex(ts).to_numpy(float)          # NaN when the overlay instrument has no bar: no trade

    entries_at: Dict[int, List[int]] = {}
    legs_at: Dict[int, List[Tuple[int, str, float, float]]] = {}
    for j, row in enumerate(tr.itertuples(index=False)):
        k = pos_of_ts.get(row.entry_ts)
        if k is None:
            k = int(np.searchsorted(ts.asi8, row.entry_ts.value, side="left"))
            if k >= len(ts):
                continue
        entries_at.setdefault(k, []).append(j)
        for (lt, reason, price, frac) in trade_legs(row):
            kk = pos_of_ts.get(_to_utc(lt))
            if kk is None:
                kk = min(int(np.searchsorted(ts.asi8, _to_utc(lt).value, side="left")), len(ts) - 1)
            legs_at.setdefault(kk, []).append((j, reason, price, frac))

    m = len(tr)
    mode = tr["size_mode"].to_numpy()
    sym_arr = tr["symbol"].to_numpy()
    dir_arr = tr["direction"].astype(int).to_numpy()
    entry_arr = tr["entry_price"].astype(float).to_numpy()
    sl_arr = pd.to_numeric(tr["sl_price"], errors="coerce").to_numpy(float) if "sl_price" in tr else np.full(m, np.nan)
    stop_dist = np.abs(entry_arr - sl_arr)
    nfrac = (pd.to_numeric(tr["notional_frac"], errors="coerce").fillna(0.0).to_numpy(float)
             if "notional_frac" in tr.columns else np.zeros(m))
    hratio = (pd.to_numeric(tr["hedge_ratio"], errors="coerce").fillna(0.0).to_numpy(float)
              if "hedge_ratio" in tr.columns else np.zeros(m))
    size_mult = (pd.to_numeric(tr["size_mult"], errors="coerce").fillna(1.0).to_numpy(float)
                 if (p.use_size_mult and "size_mult" in tr.columns) else np.ones(m))
    # pair maps (pair_id shared by a primary and its hedge rows)
    hedge_of: Dict[int, List[int]] = {}
    primary_of: Dict[int, int] = {}
    paired_primary = np.zeros(m, dtype=bool)
    if "pair_id" in tr.columns and (mode == "hedge").any():
        pid = tr["pair_id"].to_numpy()
        prim_by_pid = {pid[j]: j for j in range(m) if mode[j] != "hedge" and pd.notna(pid[j])}
        for j in range(m):
            if mode[j] == "hedge":
                pj = prim_by_pid.get(pid[j])
                if pj is not None:
                    primary_of[j] = pj
                    hedge_of.setdefault(pj, []).append(j)
                    paired_primary[pj] = True
    beta_cache: Dict[Tuple[str, pd.Timestamp], float] = {}

    n = len(ts)
    equity = np.empty(n)
    gross = np.zeros(n)
    lgross = np.zeros(n)
    sgross = np.zeros(n)
    nopen = np.zeros(n, dtype=int)
    nlong = np.zeros(n, dtype=int)
    nshort = np.zeros(n, dtype=int)
    ov_sh_series = np.zeros(n)
    ov_pnl_bar = np.zeros(n)
    ov_cost_bar = np.zeros(n)
    ov_borrow_bar = np.zeros(n)
    ov_h = np.zeros(n)
    cash = p.initial_capital
    open_sh: Dict[int, float] = {}
    ov_sh = 0.0
    tr_shares = np.zeros(m)
    tr_pnl = np.zeros(m)
    tr_borrow = np.zeros(m)
    tr_risk_usd = np.zeros(m)
    tr_eq_entry = np.full(m, np.nan)
    tr_skipped = np.zeros(m, dtype=bool)
    tr_scale = np.ones(m)
    tr_lev_entry = np.full(m, np.nan)
    done = np.zeros(m, dtype=bool)
    interest = 0.0
    borrow_total = 0.0
    ov_cost_total = 0.0
    cps = costs.per_side
    rate_b = p.borrow_bps / 1e4
    prev_equity = p.initial_capital
    prev_close_k = -1

    def book_value(k: int) -> Tuple[float, float, float, float]:
        val = gr = lg = sg = 0.0
        for j, sh in open_sh.items():
            px = close_on_clock[sym_arr[j]][k]
            val += sh * px
            gr += abs(sh) * px
            if sh > 0:
                lg += sh * px
            else:
                sg += -sh * px
        if ov is not None and ov_sh != 0.0:
            px = ov_close[k]
            val += ov_sh * px
            gr += abs(ov_sh) * px
            sg += -ov_sh * px
        return val, gr, lg, sg

    def short_risk_gross(k: int) -> float:
        g = 0.0
        for j, sh in open_sh.items():
            if sh < 0 and mode[j] != "hedge":
                g += -sh * close_on_clock[sym_arr[j]][k]
        return g

    def enter(j: int, sh: float, gr_now: float) -> float:
        nonlocal cash
        signed = dir_arr[j] * sh
        cash -= signed * entry_arr[j]
        c_in = sh * entry_arr[j] * cps
        cash -= c_in
        tr_pnl[j] -= c_in
        open_sh[j] = signed
        tr_shares[j] = sh
        tr_eq_entry[j] = prev_equity if p.compounding else p.initial_capital
        gr_now += sh * entry_arr[j]
        tr_lev_entry[j] = gr_now / prev_equity if prev_equity > 0 else np.nan
        return gr_now

    for k in range(n):
        new_session = k > 0 and sess[k] != sess[k - 1]
        bor_ov_k = 0.0
        # ---- 1. new session: idle interest / margin and short borrow on yesterday's book ------------------------
        if new_session:
            _, gr_prev, _, _ = book_value(k - 1)
            free = prev_equity - gr_prev
            rate = tbill_apy_for(sess[k - 1], p.tbill_apy)
            days = max(1, (sess[k] - sess[k - 1]).days)
            if free > 0 and p.idle == "tbill":
                accr = free * rate * p.idle_yield_frac * days / 365.0
            elif free < 0:
                accr = free * (rate + p.margin_spread) * days / 365.0
            else:
                accr = 0.0
            cash += accr
            interest += accr
            if rate_b > 0:
                for j, sh in open_sh.items():
                    if sh < 0:
                        amt = -sh * close_on_clock[sym_arr[j]][k - 1] * rate_b * days / 365.0
                        tr_borrow[j] += amt
                        cash -= amt
                        borrow_total += amt
                if ov is not None and ov_sh < 0:
                    bor_ov_k = -ov_sh * ov_close[k - 1] * rate_b * days / 365.0
                    cash -= bor_ov_k
                    borrow_total += bor_ov_k

        # ---- 2. entries at this bar's open, sized on the previous close's equity -----------------------------------
        new = entries_at.get(k, [])
        new_set = set(new)
        if new:
            base_eq = prev_equity if p.compounding else p.initial_capital
            gr_now = book_value(prev_close_k)[1] if prev_close_k >= 0 else 0.0
            sg_now = short_risk_gross(prev_close_k) if (prev_close_k >= 0 and p.max_short_gross is not None) else 0.0
            for j in new:
                if done[j]:
                    continue
                done[j] = True
                if mode[j] == "hedge":            # entered with its primary; orphan hedges never trade
                    tr_skipped[j] = True
                    continue
                if mode[j] == "notional":
                    sh = nfrac[j] * base_eq * size_mult[j] / entry_arr[j] if entry_arr[j] > 0 else 0.0
                    risk_usd = 0.0
                else:
                    rp = p.risk_pct_long if dir_arr[j] > 0 else p.risk_pct_short
                    risk_usd = rp * base_eq * size_mult[j]
                    sh = risk_usd / stop_dist[j] if stop_dist[j] > 0 else 0.0
                hedges = [h for h in hedge_of.get(j, []) if h in new_set and entry_arr[h] > 0]
                mult = 1.0 + sum(hratio[h] for h in hedges)            # the pair's gross per unit of primary notional
                if p.max_gross_leverage is not None and prev_equity > 0:
                    room = p.max_gross_leverage * prev_equity - gr_now
                    want = sh * entry_arr[j] * mult
                    if want > room:
                        scale = max(0.0, room / want) if want > 0 else 0.0
                        tr_scale[j] *= scale
                        sh *= scale
                        risk_usd *= scale
                if dir_arr[j] < 0 and p.max_short_gross is not None and prev_equity > 0:
                    room_s = p.max_short_gross * prev_equity - sg_now
                    want_s = sh * entry_arr[j]
                    if want_s > room_s:
                        scale = max(0.0, room_s / want_s) if want_s > 0 else 0.0
                        tr_scale[j] *= scale
                        sh *= scale
                        risk_usd *= scale
                if sh <= 0:
                    tr_skipped[j] = True
                    for h in hedges:
                        done[h] = True
                        tr_skipped[h] = True
                    continue
                tr_risk_usd[j] = risk_usd
                gr_now = enter(j, sh, gr_now)
                if dir_arr[j] < 0:
                    sg_now += sh * entry_arr[j]
                for h in hedges:
                    done[h] = True
                    sh_h = hratio[h] * sh * entry_arr[j] / entry_arr[h]
                    tr_scale[h] = tr_scale[j]
                    if sh_h <= 0:
                        tr_skipped[h] = True
                        continue
                    gr_now = enter(h, sh_h, gr_now)

        # ---- 3. beta overlay: rebalance at this open --------------------------------------------------------------
        ov_sh_before = ov_sh
        if ov is not None:
            h = _series_at(ov.hedge_ratio, sess[k], 0.0)
            ov_h[k] = h
            o_px = ov_open[k]
            if np.isfinite(o_px) and o_px > 0:
                lbn = 0.0
                gr_ex = 0.0
                sg_ex = 0.0
                for j, sh in open_sh.items():
                    px = entry_arr[j] if (j in new_set) else close_on_clock[sym_arr[j]][max(prev_close_k, 0)]
                    gr_ex += abs(sh) * px
                    if sh < 0 and mode[j] != "hedge":
                        sg_ex += -sh * px
                    if sh > 0 and (ov.hedge_pairs or not paired_primary[j]):
                        key = (sym_arr[j], sess[k])
                        b = beta_cache.get(key)
                        if b is None:
                            b = _series_at(ov.betas.get(sym_arr[j]) if ov.betas else None, sess[k], 1.0)
                            beta_cache[key] = b
                        lbn += b * sh * px
                room = (p.max_gross_leverage * prev_equity - gr_ex) if p.max_gross_leverage is not None else np.inf
                if ov.mode == "equity_short" and p.max_short_gross is not None:
                    room = min(room, p.max_short_gross * prev_equity - sg_ex)
                eq_r = _series_at(ov.equity_ratio, sess[k], 0.0)
                tgt = overlay_target_notional(h, lbn, prev_equity, ov.max_frac_equity, room, mode=ov.mode,
                                              equity_ratio=eq_r)
                tgt_sh = -tgt / o_px
                d_sh = tgt_sh - ov_sh
                if (abs(d_sh) * o_px > ov.rebalance_band * max(prev_equity, 1.0)) or (tgt_sh == 0.0 and ov_sh != 0.0):
                    cash -= d_sh * o_px
                    c = abs(d_sh) * o_px * cps
                    cash -= c
                    ov_cost_total += c
                    ov_cost_bar[k] = c
                    ov_sh = tgt_sh
            prev_px = ov_close[k - 1] if k > 0 else (o_px if np.isfinite(o_px) else ov_close[k])
            gap_part = ov_sh_before * ((o_px if np.isfinite(o_px) else prev_px) - prev_px)
            ov_pnl_bar[k] = gap_part + ov_sh * (ov_close[k] - (o_px if np.isfinite(o_px) else prev_px)) \
                - ov_cost_bar[k] - bor_ov_k
            ov_borrow_bar[k] = bor_ov_k
            ov_sh_series[k] = ov_sh

        # ---- 4. exit legs booked during this bar ------------------------------------------------------------------
        nopen[k] = len(open_sh)
        nlong[k] = sum(1 for sh in open_sh.values() if sh > 0)
        nshort[k] = sum(1 for sh in open_sh.values() if sh < 0)
        for (j, reason, price, frac) in legs_at.get(k, []):
            if j not in open_sh:
                continue
            sh_leg = tr_shares[j] * frac
            signed = dir_arr[j] * sh_leg
            remaining = open_sh[j] - signed
            if abs(remaining) < 1e-9 * max(tr_shares[j], 1.0):
                signed = open_sh[j]
                remaining = 0.0
            cash += signed * price
            c_out = abs(signed) * (price if costs.exit_cost_on_fill else entry_arr[j]) * cps
            cash -= c_out
            tr_pnl[j] += signed * (price - entry_arr[j]) - c_out
            if remaining == 0.0:
                del open_sh[j]
            else:
                open_sh[j] = remaining

        # ---- 5. mark at the close ---------------------------------------------------------------------------------
        val, gr, lg, sg = book_value(k)
        eq = cash + val
        equity[k] = eq
        gross[k] = gr / eq if eq > 0 else np.nan
        lgross[k] = lg / eq if eq > 0 else np.nan
        sgross[k] = sg / eq if eq > 0 else np.nan
        prev_equity = eq
        prev_close_k = k

    idx = ts
    eq_s = pd.Series(equity, index=idx, name="equity")
    daily = eq_s.groupby(sess).last()
    side = np.where(mode == "hedge", "hedge", np.where(dir_arr > 0, "long", "short"))
    out_tr = tr.drop(columns=["_leg"]).assign(
        shares=tr_shares, pnl_usd=tr_pnl, borrow_usd=tr_borrow, pnl_net=tr_pnl - tr_borrow, risk_usd=tr_risk_usd,
        equity_at_entry=tr_eq_entry, lev_scale=tr_scale, gross_lev_at_entry=tr_lev_entry, skipped=tr_skipped,
        side=side, paired=paired_primary)
    ov_df = pd.DataFrame({"session": sess, "hedge_ratio": ov_h, "shares": ov_sh_series, "pnl_usd": ov_pnl_bar,
                          "cost_usd": ov_cost_bar, "borrow_usd": ov_borrow_bar}, index=idx) if ov is not None else \
        pd.DataFrame(columns=["session", "hedge_ratio", "shares", "pnl_usd", "cost_usd", "borrow_usd"])
    s_ = lambda a: pd.Series(a, index=idx)   # noqa: E731
    return BookResult(equity=eq_s, daily_equity=daily, gross_lev=s_(gross), long_gross=s_(lgross),
                      short_gross=s_(sgross), net_exposure=s_(lgross - sgross), n_open=s_(nopen), n_long=s_(nlong),
                      n_short=s_(nshort), trades=out_tr, overlay=ov_df, interest=interest, borrow=borrow_total,
                      overlay_cost=ov_cost_total, params=p, window=(ts[0], ts[-1]))


# --------------------------------------------------------------------------------------
# v2 book metrics, attribution and calendar years
# --------------------------------------------------------------------------------------
def economic_trades(t: pd.DataFrame) -> pd.DataFrame:
    """One row per economic trade: each hedge leg's net P&L (and borrow) is folded into its primary, so a pair counts
    once; notional / risk rows stay as they are. Skipped rows are dropped."""
    t = t[~t["skipped"].astype(bool)].copy()
    if t.empty:
        return t
    hedge = t["size_mode"] == "hedge"
    if hedge.any() and "pair_id" in t.columns:
        add = t[hedge].groupby("pair_id")[["pnl_net", "pnl_usd", "borrow_usd"]].sum()
        prim = t[~hedge].copy()
        for c in ("pnl_net", "pnl_usd", "borrow_usd"):
            prim[c] = prim[c] + prim["pair_id"].map(add[c]).fillna(0.0)
        return prim
    return t[~hedge].copy()


def _intra_year_dd(daily: pd.Series, year: int, prev: float) -> float:
    d = daily[daily.index.year == year]
    if d.empty:
        return float("nan")
    path = pd.concat([pd.Series([prev]), d.reset_index(drop=True)], ignore_index=True)
    return float(100 * (path / path.cummax() - 1.0).min())


def book_metrics(res: BookResult) -> dict:
    """Every metric of the v2 comparison tables for one simulated window (borrow and costs already in equity)."""
    p = res.params
    d = res.daily_equity.copy()
    d.index = pd.DatetimeIndex(d.index)
    m = equity_metrics(d, None, start_capital=p.initial_capital)
    t = res.trades[~res.trades["skipped"].astype(bool)].copy()
    econ = economic_trades(res.trades)
    w, l = econ[econ["pnl_net"] > 0]["pnl_net"], econ[econ["pnl_net"] <= 0]["pnl_net"]
    hold = (econ["exit_ts"] - econ["entry_ts"]).dt.total_seconds() / 86400.0 if len(econ) else pd.Series(dtype=float)
    ov = res.overlay
    ov_pnl = float(ov["pnl_usd"].sum()) if len(ov) else 0.0
    row = {"start_eq": m["start_equity"], "end_eq": m["end_equity"], "pnl": m["pnl_usd"], "cagr": m["cagr_pct"],
           "maxdd_usd": m["max_dd_usd"], "maxdd": m["max_dd_pct"], "sharpe": m["sharpe"], "sortino": m["sortino"],
           "calmar": m["calmar"], "vol": m["vol_ann_pct"],
           "pf": float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else float("inf"),
           "win_pct": 100 * float((econ["pnl_net"] > 0).mean()) if len(econ) else float("nan"),
           "payoff": float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else float("nan"),
           "avg_hold_days": float(hold.mean()) if len(econ) else float("nan"), "trades": int(len(econ)),
           "interest_usd": float(res.interest), "borrow_usd": float(res.borrow),
           "avg_gross": float(res.gross_lev.mean()), "max_gross": float(res.gross_lev.max()),
           "avg_net": float(res.net_exposure.mean()), "max_net": float(res.net_exposure.max()),
           "min_net": float(res.net_exposure.min()), "avg_short_gross": float(res.short_gross.mean())}
    lg = t[(t["side"] == "long")]
    sh = t[(t["side"] == "short")]
    hd = t[(t["side"] == "hedge")]
    r_of = lambda x: float((pd.to_numeric(x["net_R"], errors="coerce").fillna(0.0) * x["lev_scale"]).sum())  # noqa
    row.update({"long_n": int(len(lg)), "long_R": r_of(lg), "long_pnl": float(lg["pnl_net"].sum()),
                "short_n": int(len(sh)), "short_R": r_of(sh[sh["size_mode"] == "risk"]),
                "short_trade_pnl": float(sh["pnl_net"].sum()), "hedge_n": int(len(hd)),
                "hedge_pnl": float(hd["pnl_net"].sum()), "overlay_pnl": ov_pnl,
                "overlay_cost": float(res.overlay_cost),
                "overlay_days": int((ov["shares"] != 0).sum()) if len(ov) else 0})
    row["short_pnl"] = row["short_trade_pnl"] + row["hedge_pnl"] + row["overlay_pnl"]
    years = sorted(set(d.index.year))
    if 2020 in years:
        prev = d[d.index.year < 2020]
        row["dd2020"] = _intra_year_dd(d, 2020, float(prev.iloc[-1]) if len(prev) else p.initial_capital)
    return row


def book_year_table(res: BookResult) -> pd.DataFrame:
    """Calendar-year return / MaxDD / Sharpe and long vs short realised P&L (trades by exit year; the overlay by the
    day its P&L accrued). Short = short trades + hedge legs + overlay."""
    p = res.params
    d = res.daily_equity.copy()
    d.index = pd.DatetimeIndex(d.index)
    t = res.trades[~res.trades["skipped"].astype(bool)]
    xy = pd.DatetimeIndex(pd.to_datetime(t["exit_ts"], utc=True)).tz_convert(TZ_ET).year if len(t) else np.array([])
    ov = res.overlay
    ovy = pd.DatetimeIndex(ov["session"]).year if len(ov) else np.array([])
    rows, prev = [], p.initial_capital
    for y in sorted(set(d.index.year)):
        dy = d[d.index.year == y]
        r = pd.concat([pd.Series([dy.iloc[0] / prev - 1.0]), dy.pct_change().dropna()], ignore_index=True)
        sd = r.std(ddof=1)
        row = {"year": int(y), "ret_pct": 100 * (dy.iloc[-1] / prev - 1.0), "maxdd_pct": _intra_year_dd(d, y, prev),
               "sharpe": float(r.mean() / sd * math.sqrt(252)) if sd > 0 else float("nan")}
        ty = t[np.asarray(xy) == y] if len(t) else t
        lg, sh, hd = ty[ty["side"] == "long"], ty[ty["side"] == "short"], ty[ty["side"] == "hedge"]
        row["long_pnl"], row["long_n"] = float(lg["pnl_net"].sum()), int(len(lg))
        ovp = float(ov.loc[np.asarray(ovy) == y, "pnl_usd"].sum()) if len(ov) else 0.0
        row["short_pnl"] = float(sh["pnl_net"].sum()) + float(hd["pnl_net"].sum()) + ovp
        row["short_n"] = int(len(sh)) + int(len(hd))
        row["overlay_pnl"] = ovp
        rows.append(row)
        prev = float(dy.iloc[-1])
    return pd.DataFrame(rows)


def book_sleeve_attribution(res: BookResult) -> pd.DataFrame:
    """Per-sleeve (and per-leg) trades / R / net P&L / borrow; + overlay, + interest. Sums to the equity P&L."""
    t = res.trades[~res.trades["skipped"].astype(bool)].copy()
    t["sleeve"] = t.get("sleeve", pd.Series("book", index=t.index)).fillna("book")
    t["unit"] = np.where(t["side"] == "hedge", t["sleeve"].astype(str) + " (hedge leg)", t["sleeve"].astype(str))
    g = t.groupby("unit").agg(trades=("pnl_net", "size"),
                              total_R=("net_R", lambda x: float(pd.to_numeric(x, errors="coerce").fillna(0).sum())),
                              pnl_net=("pnl_net", "sum"), borrow_usd=("borrow_usd", "sum")).reset_index()
    rows = [g]
    if len(res.overlay):
        rows.append(pd.DataFrame([{"unit": "beta_overlay", "trades": int((res.overlay["cost_usd"] > 0).sum()),
                                   "total_R": 0.0, "pnl_net": float(res.overlay["pnl_usd"].sum()),
                                   "borrow_usd": float(res.overlay["borrow_usd"].sum())}]))
    rows.append(pd.DataFrame([{"unit": "(interest / margin)", "trades": 0, "total_R": 0.0, "pnl_net": res.interest,
                               "borrow_usd": 0.0}]))
    return pd.concat(rows, ignore_index=True)
