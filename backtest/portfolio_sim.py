"""
Project Trident - causal bar-by-bar portfolio (mark-to-market) simulator and benchmark scorecard.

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
