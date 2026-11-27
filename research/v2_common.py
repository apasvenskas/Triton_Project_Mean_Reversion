"""Shared plumbing for the version-2 research scripts (self-contained: imports version_2 modules only).

Data discipline: load_daily(end) returns bars truncated at `end` and asserts it, so a design-locked run never has a
2024+ bar in memory. Signals are decided at the signal-session close and entered at the next session's open.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # version_2/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("LLM_API_KEY", "offline")

import config  # noqa: E402
import main  # noqa: E402
from backtest.portfolio_sim import combine_sleeves  # noqa: E402
from backtest.triple_barrier_engine import (LABELLED_EXITS, SLOT_STRIDE, BarrierParams, CostParams,  # noqa: E402
                                            PortfolioParams, daily_bar_close_ts, evaluate_events, prepare_path)
from data.alpaca_loader import AlpacaLoader, load_vix_daily  # noqa: E402

TZ = "America/New_York"
START = "2019-01-02"
LOCK_END = config.DESIGN_END                     # 2023-12-29
HOLD_START, FULL_END = "2024-01-02", config.END_DATE
FETCH_START = (pd.Timestamp(START) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
PERIOD_FN = main.make_period_fn(config.DESIGN_END)    # pre < 2021-01-04 <= design <= 2023-12-29 < holdout
STOCKS = sorted(config.UNIVERSE)
SECTOR_ETFS = list(config.SECTOR_ETFS)
ETFS = [config.MARKET_BENCHMARK] + SECTOR_ETFS
LONG_SLEEVES = ("gap_pead", "panic_hammer")
COSTS = config.COSTS                             # 5 bps / side = 10 bps RT


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    return str(o)


def file_sha16(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def utc(x, eod: bool = False) -> pd.Timestamp:
    t = pd.Timestamp(x)
    if eod:
        t = t.normalize() + pd.Timedelta(hours=23, minutes=59)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def et_date(ts) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(ts), utc=True)).tz_convert(TZ).tz_localize(None).normalize()


def week_of(ts) -> np.ndarray:
    return et_date(ts).to_period("W").astype(str).to_numpy()


def cluster_mean_se(x, groups) -> Tuple[float, float, int]:
    """Mean and CR1 cluster-robust SE of the mean (copied from v1 research/cagr30_diagnostic.py)."""
    x = np.asarray(x, float)
    g = np.asarray(groups)
    m = np.isfinite(x)
    x, g = x[m], g[m]
    n = len(x)
    if n < 3:
        return float("nan"), float("nan"), n
    mu = x.mean()
    sums = pd.Series(x - mu).groupby(g).sum().to_numpy()
    G = len(sums)
    if G < 3:
        return float(mu), float("nan"), n
    var = (sums ** 2).sum() / n ** 2 * G / (G - 1)
    return float(mu), float(math.sqrt(var)), n


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def make_loader() -> AlpacaLoader:
    return AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=config.DATA_CACHE_DIR, offline=True,
                        feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT,
                        intraday_minutes=config.INTRADAY_FETCH_MINUTES,
                        alpaca_daily_start=config.ALPACA_DAILY_HISTORY_START, read_dirs=config.READ_ONLY_CACHE_DIRS)


def _last_date(df: pd.DataFrame) -> pd.Timestamp:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ).tz_localize(None)
    return idx.max().normalize()


def load_vix(end: Optional[str] = None) -> pd.DataFrame:
    vix = load_vix_daily(config.VIX_CACHE_FILE, read_fallback=config.SHARED_CACHE_DIR / "vix_daily.parquet")
    return vix[vix.index <= pd.Timestamp(end)] if end is not None else vix


def load_daily(end: str, quiet: bool = False) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Daily bars for the 85 stocks + SPY + 12 sector ETFs and the VIX frame, nothing after `end` (asserted)."""
    daily_start = (pd.Timestamp(START) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS_DAILY)).strftime("%Y-%m-%d")
    d1 = make_loader().get_daily_universe(STOCKS + ETFS, min(daily_start, FETCH_START), end, refresh=False,
                                          warn_short=False)
    missing = [s for s in STOCKS + ETFS if s not in d1]
    assert not missing, f"missing daily bars: {missing}"
    last = max(_last_date(v) for v in d1.values())
    assert last <= pd.Timestamp(end), f"bars after {end}: {last}"
    vix = load_vix(end)
    if not quiet:
        log(f"daily bars: {len(d1)} tickers, last session {last.date()} (lock {end}); VIX to {vix.index.max().date()}")
    return d1, vix


def paths_of(d1: Dict[str, pd.DataFrame]) -> dict:
    return {k: prepare_path(v, "1D") for k, v in d1.items()}


# --------------------------------------------------------------------------------------
# Sleeves and books
# --------------------------------------------------------------------------------------
def label_events(cands: pd.DataFrame, paths: dict, barriers: BarrierParams, portfolio=None,
                 costs: CostParams = COSTS) -> pd.DataFrame:
    """main.py's single-sleeve path for a daily profile with NLP / ML off (identical to v1 short_alpha_lab)."""
    if cands is None or cands.empty:
        return pd.DataFrame()
    c = cands.copy().reset_index(drop=True)
    c["period"] = c["signal_session"].map(PERIOD_FN)
    c["signal_ts"] = daily_bar_close_ts(c["signal_session"])
    c["cap_group"] = c["symbol"].map(config.cap_group_for)
    if "entry_slot" not in c.columns:
        c["entry_slot"] = 0
    c["eligible"] = True
    out = evaluate_events(c, paths, barriers, costs, eligible_col="eligible", portfolio=portfolio)
    out = out.drop(columns=["eligible"])
    for k in ("entry_ts", "exit_ts"):
        out[k] = pd.to_datetime(out[k], utc=True)
    return out


def scan(symbols, d1, vix, params, end: str, start: str = START):
    return main.scan_universe(symbols, {}, d1, params, start, end, vix_daily=vix, daily_core_start=FETCH_START,
                              require_1h=False)


def run_long_sleeves(d1, vix, paths, end: str, guard: Optional[float] = None) -> Dict[str, pd.DataFrame]:
    out = {}
    for sl in LONG_SLEEVES:
        p = config.SCANNER_PROFILES[sl]
        if guard is not None:
            p = dataclasses.replace(p, vix_max_for_entry=float(guard))
        _, cands, _ = scan(STOCKS, d1, vix, p, end)
        out[sl] = label_events(cands, paths, config.profile_setting(sl, "barriers"),
                               config.profile_setting(sl, "portfolio"))
    return out


def make_book(events_by_sleeve: Dict[str, pd.DataFrame], portfolio: PortfolioParams) -> pd.DataFrame:
    ev = {k: v for k, v in events_by_sleeve.items() if v is not None and len(v)}
    b = combine_sleeves(ev, portfolio, sector_of=config.cap_group_for)
    return b[b["taken"]].copy()


def in_window(tk: pd.DataFrame, w0: str, w1: str) -> pd.DataFrame:
    s = pd.to_datetime(tk["signal_session"])
    return tk[(s >= pd.Timestamp(w0)) & (s <= pd.Timestamp(w1))]


# --------------------------------------------------------------------------------------
# Forward excess, random baselines
# --------------------------------------------------------------------------------------
def fwd_returns(ev: pd.DataFrame, paths: dict, horizons=(5, 10, 20), hedge_col: str = "sector_etf") -> pd.DataFrame:
    """Open-to-open returns of the traded symbol, SPY and its hedge ETF (`hedge_col`) from the entry bar to the same slot
    h sessions later (NaN when the data ends first). Index-aligned with `ev` (copied from v1 short_alpha_lab)."""
    out = pd.DataFrame(index=ev.index, dtype=float)
    for h in horizons:
        for w in ("stk", "spy", "sec"):
            out[f"{w}_{h}"] = np.nan
    ets = {}

    def px(sym, t_ns):
        if sym not in ets:
            p_ = paths[sym]
            ets[sym] = (pd.DatetimeIndex(pd.to_datetime(p_.ts, utc=True)).asi8, p_.open)
        a, o = ets[sym]
        j = np.searchsorted(a, t_ns, side="left")
        ok = (j < len(a))
        res = np.full(len(t_ns), np.nan)
        res[ok] = o[j[ok]]
        exact = np.zeros(len(t_ns), bool)
        exact[ok] = a[j[ok]] == t_ns[ok]
        res[~exact] = np.nan
        return res

    for sym, g in ev.groupby("symbol"):
        p = paths.get(sym)
        if p is None:
            continue
        ts_ns = pd.DatetimeIndex(pd.to_datetime(p.ts, utc=True)).asi8
        s_idx = p.sessions.get_indexer(pd.to_datetime(g["entry_session"]))
        slots = g["entry_slot"].astype(int).to_numpy() if "entry_slot" in g else np.zeros(len(g), int)
        e_ns, x_ns = {h: [] for h in horizons}, {h: [] for h in horizons}
        rows = {h: [] for h in horizons}
        for row, s, slot in zip(g.index, s_idx, slots):
            if s < 0:
                continue
            i0 = p.index_by_key.get(int(s * SLOT_STRIDE + slot))
            if i0 is None:
                continue
            for h in horizons:
                j = int(np.searchsorted(p.key, (s + h) * SLOT_STRIDE + slot, side="left"))
                if j >= len(p.key):
                    continue
                out.at[row, f"stk_{h}"] = p.open[j] / p.open[i0] - 1.0
                rows[h].append(row)
                e_ns[h].append(ts_ns[i0])
                x_ns[h].append(ts_ns[j])
        for h in horizons:
            if not rows[h]:
                continue
            e, x = np.asarray(e_ns[h]), np.asarray(x_ns[h])
            out.loc[rows[h], f"spy_{h}"] = px(config.MARKET_BENCHMARK, x) / px(config.MARKET_BENCHMARK, e) - 1.0
            sec = ev.loc[rows[h], hedge_col].to_numpy()
            vals = np.full(len(rows[h]), np.nan)
            for etf in np.unique(sec):
                mm = sec == etf
                vals[mm] = px(etf, x[mm]) / px(etf, e[mm]) - 1.0
            out.loc[rows[h], f"sec_{h}"] = vals
    return out
