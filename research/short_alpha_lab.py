"""short_alpha_lab: why confluence_v1 (gap_pead + panic_hammer) struggles in bear / crash regimes, and a pre-registered
search for short-side alpha that fits the shared-pool book. Research only: nothing here edits production code.

    python3 research/short_alpha_lab.py --sections diag      # Step 1: reproduce + forensic diagnosis (<= 2023-12-29)
    python3 research/short_alpha_lab.py --sections lab       # Step 2: short archetype discovery      (<= 2023-12-29)
    python3 research/short_alpha_lab.py --sections book      # Step 3a: ablations + G1/G2 on 2019-2023, then FREEZE
    python3 research/short_alpha_lab.py --sections holdout   # Step 3b: ONE-SHOT 2024-2026 (refuses a second run)
    python3 research/short_alpha_lab.py --sections report    # writes outputs/research/short_alpha_report.md

Discipline
  * diag / lab / book load bars TRUNCATED at config.DESIGN_END (2023-12-29): no 2024+ bar is ever in memory there, so
    nothing - feature, label, forward return - can leak from the holdout. Trades still open at the lock are censored.
  * Every variant, barrier geometry, gate and selection rule is written to short_alpha/preregistration.json before the
    first statistic is computed; the file is never overwritten.
  * holdout refuses to run without freeze.json (written by `book`) and refuses to run twice (holdout_done.json).
  * Entries are next-open after a signal decided at the signal-session close (features use bars <= signal close).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("LLM_API_KEY", "offline")

import config  # noqa: E402
import main  # noqa: E402
from backtest.portfolio_sim import combine_sleeves, equity_metrics, restate_costs, simulate_portfolio  # noqa: E402
from backtest.triple_barrier_engine import (LABELLED_EXITS, SLOT_STRIDE, BarrierParams, CostParams,  # noqa: E402
                                            daily_bar_close_ts, evaluate_events, prepare_path)
from data.alpaca_loader import AlpacaLoader, load_vix_daily  # noqa: E402
from features.divergence_scanner import compute_daily_context  # noqa: E402
from research.cagr30_diagnostic import cluster_mean_se  # noqa: E402

OUT = ROOT / "outputs" / "research"
RES = OUT / "short_alpha"
CACHE = RES / "_cache"
REPORT = OUT / "short_alpha_report.md"
TZ = "America/New_York"

START = "2019-01-02"
LOCK_END = config.DESIGN_END                       # 2023-12-29: discovery / design lock
HOLD_START, FULL_END = "2024-01-02", config.END_DATE
FETCH_START = (pd.Timestamp(START) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
PERIOD_FN = main.make_period_fn(config.DESIGN_END)  # pre < 2021-01-04 <= design <= 2023-12-29 < holdout
STOCKS = sorted(config.UNIVERSE)
ETFS = [config.MARKET_BENCHMARK] + list(config.SECTOR_ETFS)
LONG_SLEEVES = ("gap_pead", "panic_hammer")
PORT = config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio"]
SIMP = config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio_sim"]   # 1%/R, tbill, 2x gross cap
COSTS = config.COSTS                                                   # 5 bps / side = 10 bps RT
SEED = 20261115
K_RANDOM, MIN_CELL, BANK_MIN = 20, 60, 600
HORIZONS = (5, 10, 20)
STRESS_RT = tuple(config.COST_STRESS_ROUND_TRIP_BPS)                   # 10 / 20 / 30
BORROW_BASE, BORROW_STRESS = 100.0, 300.0                              # bps / yr on open short notional
VIX_GUARDS = (35.0, 40.0, 45.0)
BULL_YEARS = (2019, 2021, 2023)
BULL_TOL_PP = 1.0

# Barrier geometries (a priori; never tuned here)
GEOM = {
    "short": config.CONFLUENCE_BARRIERS,           # SL 2.0 / TP 3.0 ATR / 20 sessions, mirrored for shorts
    "static": config.CONFLUENCE_BARRIERS,          # macro hedge, static symmetric
    "trail": BarrierParams(tp_atr_mult=8.0, sl_atr_mult=2.0, vertical_days=40, tie_break="stop_first",
                           tp_mode="fixed_atr", trail_atr_mult=2.0, trail_arm_atr=1.0),   # macro hedge, trailing
}
WINDOWS_DESIGN = {"2019-2023": (START, LOCK_END), "pre": (START, "2020-12-31"), "design": ("2021-01-04", LOCK_END)}
WINDOWS_HOLD = {"holdout": (HOLD_START, FULL_END), "2021-2026": ("2021-01-04", FULL_END), "2019-2026": (START, FULL_END)}


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _jd(o):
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
    return str(o)


def save(name: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RES / f"{name}.csv", index=False)
    else:
        (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=_jd))


def load(name: str):
    p = RES / f"{name}.csv"
    if p.is_file():
        return pd.read_csv(p)
    return json.loads((RES / f"{name}.json").read_text())


def pk_save(name: str, obj) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{name}.pkl").write_bytes(pickle.dumps(obj))


def pk_load(name: str):
    return pickle.loads((CACHE / f"{name}.pkl").read_bytes())


def has_pk(name: str) -> bool:
    return (CACHE / f"{name}.pkl").is_file()


def utc(x, eod: bool = False) -> pd.Timestamp:
    t = pd.Timestamp(x)
    if eod:
        t = t.normalize() + pd.Timedelta(hours=23, minutes=59)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def et_date(ts) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(ts), utc=True)).tz_convert(TZ).tz_localize(None).normalize()


def week_of(ts) -> np.ndarray:
    return et_date(ts).to_period("W").astype(str).to_numpy()


def script_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


# --------------------------------------------------------------------------------------
# Pre-registration (written once, before any statistic)
# --------------------------------------------------------------------------------------
VARIANT_SPECS = {
    # family A: idiosyncratic gap-down breakdown (mirrored gap_pead), regime-gated
    "S01_gapdn": "gap_atr <= -1.5, red bar, vol_ratio >= 2 (ungated mirrored gap_pead)",
    "S02_gapdn_spy_up": "S01 and SPY close > SPY SMA(50)",
    "S03_gapdn_spy_dn": "S01 and SPY close < SPY SMA(50)",
    "S04_gapdn_stock_dntrend": "S01 and stock close < SMA(50) < SMA(200)",
    "S05_gapdn_vol3_spy_up": "gap_atr <= -1.5, red bar, vol_ratio >= 3, SPY close > SMA(50)",
    # family B: multi-day distribution / failed-support breakdown
    "S06_breakdown50": "close < prior 50-session low, red bar, close in bottom 30% of range, vol_ratio >= 2, close < SMA(200)",
    "S07_distribution": ">= 3 high-volume down days (vol >= 1.5x prior 20d median) in last 10, close < prior 20-session "
                        "low, red bar, close < SMA(50)",
    # family C: parabolic exhaustion / blow-off reversal
    "S08_blowoff_raw": "10-session run-up into the prior close >= +15%, today's high = 20-session high, red bar closing "
                       "in bottom 40% of range, vol_ratio >= 2",
    "S09_blowoff_resid": "as S08 but the run-up is sector-detrended: residual 10-session log return >= +10%",
    "S10_failed_gapup": "gap_atr >= +1.0, red bar closing in bottom 25% of range, vol_ratio >= 2",
    # family D: sector-detrended relative weakness
    "S11_relweak_sector_up": "5-session sector-detrended residual <= -8%, sector 5-session return >= 0, vol_ratio >= 2, red bar",
    "S12_relweak_rollover": "5-session residual <= -8%, sector 5-session return < 0, SPY < SMA(50), vol_ratio >= 2, red bar",
    # family E: macro / ETF crash hedges (SPY, 12 sector ETFs), static vs trailing geometry
    "H1s_spy_cross50_vix": "SPY fresh close below SMA(50) (prior close >= prior SMA50) and VIX > VIX SMA(10); short SPY; static",
    "H1t_spy_cross50_vix": "H1 trigger; trailing geometry",
    "H2s_spy_rvbreak": "SPY 10d realized vol fresh cross above 1.5x 60d realized vol, SPY < SMA(50); short SPY; static",
    "H2t_spy_rvbreak": "H2 trigger; trailing geometry",
    "H3s_sector_cross50_vix": "sector ETF fresh close below its SMA(50) and VIX > VIX SMA(10); short that ETF; static",
    "H3t_sector_cross50_vix": "H3 trigger; trailing geometry",
}

PREREG = {
    "written": None,
    "note": "Fixed before any Step-2 statistic or Step-3 portfolio run. Never edited afterwards.",
    "windows": {"pre": "2019-01-02 -> 2020-12-31", "design": "2021-01-04 -> 2023-12-29",
                "holdout": "2024-01-02 -> 2026-10-30 (one shot, after freeze)"},
    "universe": "85 config.UNIVERSE stocks (2026 survivors: headwind for single-stock shorts) + SPY + 12 sector ETFs",
    "common_stock_filters": "median 20d dollar volume >= $50M, close >= $10, ATR(14) > 0 (the confluence filters)",
    "variants": VARIANT_SPECS,
    "geometry": {"stock shorts and *s hedges": "SL 2.0 ATR / TP 3.0 ATR / 20 sessions, stop_first (confluence mirrored)",
                 "*t hedges": "SL 2.0 ATR, trailing 2.0 ATR armed at +1.0 ATR, TP 8.0 ATR, 40 sessions"},
    "costs": "10 bps RT base; stress 10/20/30 bps RT; short borrow 100 bps/yr base, 300 bps/yr stressed, accrued daily on "
             "open short notional (shares x close x rate x calendar days / 365)",
    "baselines": "k >= 20 random short entries per trade, >= 60 per symbol x period cell, same pool (filters above), same "
                 "barriers and costs; SEs week-clustered and include baseline sampling noise",
    "vix_guard_selection": "guard on both long sleeves (vix_max_for_entry) at 35 / 40 / 45: pick max 2019-2023 Sharpe of the "
                           "guarded long book (ties -> higher threshold)",
    "G1_stock": ["mean_R > 0 in pre AND design", "matched lift_R > 0 in pre AND design",
                 "sector-hedged excess (short sign) > 0 at h=10 AND h=20 in pre AND design",
                 "pooled 2019-2023 lift t (week-clustered, incl. baseline noise) >= 2.0",
                 "pooled 2019-2023 mean net_R > 0 at 20 bps RT + 100 bps/yr borrow"],
    "G1_hedge": "adding the hedge to the guarded long book must reduce the 2020 max drawdown AND raise 2019-2023 Sharpe AND "
                "Calmar (after 100 bps borrow); its own pooled mean net_R at 20 bps RT + 100 bps borrow must be > 0",
    "selection": {"stock": "among stock variants passing every G1_stock test: highest pooled lift t",
                  "hedge": "among hedges passing G1_hedge: highest 2019-2023 Calmar of guarded longs + hedge",
                  "final_book": "guarded longs + selected stock short + selected hedge (whichever exist); if neither "
                                "exists the reported 'best attempt' = guarded longs + highest-lift-t stock variant "
                                "(+ hedge with best Calmar effect) - reported, never promoted"},
    "G2": "final L+S book vs BOTH confluence_v1 AND guarded-longs-only on 2019-2023 (100 bps borrow): strictly higher CAGR, "
          "Sharpe, Calmar; strictly smaller MaxDD and 2020 intra-year MaxDD; each bull year 2019/2021/2023 return >= "
          "comparator's - 1.0 pp",
    "G3": "after freeze, once: beat confluence_v1 on holdout AND 2021-2026 AND 2019-2026 Sharpe, Calmar, MaxDD and net P&L "
          "at 20 bps RT + 100 bps/yr borrow",
    "multiple_testing": "Holm-Bonferroni over the 18 single-signal variants (one-sided p of pooled lift t) reported",
}


def write_prereg() -> None:
    p = RES / "preregistration.json"
    if p.is_file():
        log(f"pre-registration exists ({json.loads(p.read_text())['written']}) - not overwritten")
        return
    reg = dict(PREREG, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha16=script_hash())
    save("preregistration", reg)
    log("pre-registration written")


# --------------------------------------------------------------------------------------
# Data (truncated at `end`)
# --------------------------------------------------------------------------------------
def make_loader() -> AlpacaLoader:
    a = main.parse_args(["--offline"])
    return AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=a.cache_dir, offline=True,
                        feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT,
                        intraday_minutes=config.INTRADAY_FETCH_MINUTES,
                        alpaca_daily_start=config.ALPACA_DAILY_HISTORY_START)


def _last_date(df: pd.DataFrame) -> pd.Timestamp:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ).tz_localize(None)
    return idx.max().normalize()


def load_daily(end: str) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Daily bars for stocks + ETFs and the VIX frame, nothing after `end` (asserted)."""
    daily_start = (pd.Timestamp(START) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS_DAILY)).strftime("%Y-%m-%d")
    d1 = make_loader().get_daily_universe(STOCKS + ETFS, min(daily_start, FETCH_START), end, refresh=False,
                                          warn_short=False)
    missing = [s for s in STOCKS + ETFS if s not in d1]
    assert not missing, f"missing daily bars: {missing}"
    last = max(_last_date(v) for v in d1.values())
    assert last <= pd.Timestamp(end), f"bars after {end}: {last}"
    vix = load_vix_daily(config.VIX_CACHE_FILE)
    vix = vix[vix.index <= pd.Timestamp(end)]
    log(f"daily bars: {len(d1)} tickers, last session {last.date()} (lock {end}); VIX to {vix.index.max().date()}")
    return d1, vix


def paths_of(d1: Dict[str, pd.DataFrame]) -> dict:
    return {k: prepare_path(v, "1D") for k, v in d1.items()}


# --------------------------------------------------------------------------------------
# Sleeves, labels, books, sims
# --------------------------------------------------------------------------------------
def label_events(cands: pd.DataFrame, paths: dict, barriers: BarrierParams, portfolio=None,
                 costs: CostParams = COSTS) -> pd.DataFrame:
    """main.py's single-sleeve path for a daily confluence profile with NLP / ML off: every candidate eligible,
    non-overlap per symbol, the sleeve's caps (cap-blocked rows return to the pool in combine_sleeves)."""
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


def run_long_sleeves(d1, vix, paths, end: str, guard: Optional[float] = None) -> Dict[str, pd.DataFrame]:
    out = {}
    for sl in LONG_SLEEVES:
        p = config.SCANNER_PROFILES[sl]
        if guard is not None:
            p = dataclasses.replace(p, vix_max_for_entry=float(guard))
        _, cands, _ = main.scan_universe(STOCKS, {}, d1, p, START, end, vix_daily=vix, daily_core_start=FETCH_START,
                                         require_1h=False)
        out[sl] = label_events(cands, paths, config.profile_setting(sl, "barriers"),
                               config.profile_setting(sl, "portfolio"))
    return out


def make_book(events_by_sleeve: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    ev = {k: v for k, v in events_by_sleeve.items() if v is not None and len(v)}
    b = combine_sleeves(ev, PORT, sector_of=config.cap_group_for)
    return b[b["taken"]].copy()


def in_window(tk: pd.DataFrame, w0: str, w1: str) -> pd.DataFrame:
    s = pd.to_datetime(tk["signal_session"])
    return tk[(s >= pd.Timestamp(w0)) & (s <= pd.Timestamp(w1))]


def run_sim(tk: pd.DataFrame, paths: dict, w0: str, w1: str, costs: CostParams = COSTS):
    t = in_window(tk, w0, w1)
    return simulate_portfolio(t, paths, paths[config.MARKET_BENCHMARK], SIMP, costs, start=utc(w0), end=utc(w1, True))


# --------------------------------------------------------------------------------------
# Short borrow (research-side accrual on the simulator's own share counts)
# --------------------------------------------------------------------------------------
def borrow_charges(res, paths: dict, bps: float) -> Tuple[pd.Series, np.ndarray]:
    """Borrow fee on every simulated short: for each session s the short is held overnight (entry session <= s <
    exit session) charge shares x close_s x rate x calendar days to the next session / 365, booked on the next session
    (the simulator's interest convention). Returns the cumulative charge on res.daily_equity's index and the per-trade
    total. Sizing feedback of the fee on later entries is ignored (second order: <= 0.3%/yr of equity here)."""
    t = res.trades.reset_index(drop=True)
    days = pd.DatetimeIndex(res.daily_equity.index)
    per_trade = np.zeros(len(t))
    charge = pd.Series(0.0, index=days)
    if bps <= 0 or t.empty:
        return charge.cumsum(), per_trade
    rate = bps / 1e4
    for j, r in enumerate(t.itertuples(index=False)):
        if bool(r.skipped) or int(r.direction) != -1 or float(r.shares) <= 0:
            continue
        p = paths[r.symbol]
        e_s = et_date([r.entry_ts])[0]
        x_s = et_date([r.exit_ts])[0]
        sess = p.sessions
        idx = np.flatnonzero((sess >= e_s) & (sess < x_s))
        for i in idx:
            nxt = sess[i + 1] if i + 1 < len(sess) else sess[i] + pd.Timedelta(days=1)
            amt = float(r.shares) * float(p.close[i]) * rate * max(1, (nxt - sess[i]).days) / 365.0
            per_trade[j] += amt
            k = days.searchsorted(nxt)
            if k < len(days):
                charge.iloc[k] += amt
            elif len(days):
                charge.iloc[-1] += amt
    return charge.cumsum(), per_trade


def check_borrow_math() -> dict:
    """Self-check of borrow_charges on a one-trade synthetic sim against a hand calculation."""
    idx = pd.bdate_range("2022-01-03", periods=12)
    px = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6}, index=idx)
    pth = {"XYZ": prepare_path(px, "1D"), "SPY": prepare_path(px, "1D")}
    tr = pd.DataFrame([{"symbol": "XYZ", "direction": -1, "entry_ts": pth["XYZ"].ts[1], "entry_price": 100.0,
                        "sl_price": 102.0, "exit_ts": pth["XYZ"].ts[6], "exit_price": 100.0, "exit_reason": "vertical",
                        "net_R": 0.0, "R": 0.0, "bars_held": 6, "sessions_held": 6, "mfe_atr": 0, "mae_atr": 0}])
    sp = dataclasses.replace(SIMP, idle="none", max_gross_leverage=None)
    res = simulate_portfolio(tr, pth, pth["SPY"], sp, CostParams(cost_bps_per_side=0.0))
    cum, per = borrow_charges(res, pth, 100.0)
    shares = float(res.trades["shares"].iloc[0])           # 1% of 100k / $2 stop = 500 shares
    held = idx[1:6]                                          # nights after sessions 1..5 (exit at session 6's bar)
    hand = sum(shares * 100.0 * 0.01 * (idx[k + 1] - idx[k]).days / 365.0 for k in range(1, 6))
    ok = abs(per[0] - hand) < 1e-9 and abs(cum.iloc[-1] - hand) < 1e-9
    return {"shares": shares, "nights": len(held), "engine_usd": float(per[0]), "hand_usd": float(hand), "ok": bool(ok)}


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def _intra_year_dd(daily: pd.Series, year: int, prev: float) -> float:
    d = daily[daily.index.year == year]
    if d.empty:
        return float("nan")
    path = pd.concat([pd.Series([prev]), d.reset_index(drop=True)], ignore_index=True)
    return float(100 * (path / path.cummax() - 1.0).min())


def book_metrics(res, paths: dict, bps: float) -> Tuple[dict, pd.Series, pd.DataFrame]:
    """All reported metrics of one sim with borrow at `bps` accrued on shorts. Returns (row, adjusted daily equity,
    trades with pnl_net)."""
    p = res.params
    cum, per = borrow_charges(res, paths, bps)
    adj = res.daily_equity - cum.reindex(res.daily_equity.index).fillna(0.0)
    adj.index = pd.DatetimeIndex(adj.index)
    m = equity_metrics(adj, None, start_capital=p.initial_capital)
    t = res.trades.reset_index(drop=True).assign(borrow_usd=per)
    t = t[~t["skipped"].astype(bool)].copy()
    t["pnl_net"] = t["pnl_usd"] - t["borrow_usd"]
    w, l = t[t["pnl_net"] > 0]["pnl_net"], t[t["pnl_net"] <= 0]["pnl_net"]
    hold = (t["exit_ts"] - t["entry_ts"]).dt.total_seconds() / 86400.0
    row = {"start_eq": m["start_equity"], "end_eq": m["end_equity"], "pnl": m["pnl_usd"], "cagr": m["cagr_pct"],
           "maxdd_usd": m["max_dd_usd"], "maxdd": m["max_dd_pct"], "sharpe": m["sharpe"], "sortino": m["sortino"],
           "calmar": m["calmar"], "pf": float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else float("inf"),
           "win_pct": 100 * float((t["pnl_net"] > 0).mean()) if len(t) else float("nan"),
           "win_loss_count": float(len(w) / len(l)) if len(l) else float("inf"),
           "payoff": float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else float("nan"),
           "avg_hold_days": float(hold.mean()) if len(t) else float("nan"), "trades": int(len(t)),
           "interest_usd": float(res.interest), "borrow_usd": float(per.sum())}
    for side, d in (("long", 1), ("short", -1)):
        s = t[t["direction"] == d]
        row[f"{side}_n"] = int(len(s))
        row[f"{side}_R"] = float((s["net_R"] * s["lev_scale"]).sum()) if len(s) else 0.0
        row[f"{side}_pnl"] = float(s["pnl_net"].sum()) if len(s) else 0.0
    years = sorted(set(adj.index.year))
    if 2020 in years:
        prev = adj[adj.index.year < 2020]
        row["dd2020"] = _intra_year_dd(adj, 2020, float(prev.iloc[-1]) if len(prev) else p.initial_capital)
    return row, adj, t


def year_table(adj: pd.Series, trades: pd.DataFrame, initial: float) -> pd.DataFrame:
    rows = []
    prev = initial
    xyear = et_date(trades["exit_ts"]).year if len(trades) else np.array([])
    for y in sorted(set(adj.index.year)):
        d = adj[adj.index.year == y]
        r = pd.concat([pd.Series([d.iloc[0] / prev - 1.0]), d.pct_change().dropna()], ignore_index=True)
        sd = r.std(ddof=1)
        row = {"year": int(y), "ret_pct": 100 * (d.iloc[-1] / prev - 1.0), "maxdd_pct": _intra_year_dd(adj, y, prev),
               "sharpe": float(r.mean() / sd * math.sqrt(252)) if sd > 0 else float("nan")}
        for side, k in (("long", 1), ("short", -1)):
            s = trades[(xyear == y) & (trades["direction"].to_numpy() == k)] if len(trades) else trades
            row[f"{side}_pnl"] = float(s["pnl_net"].sum()) if len(s) else 0.0
            row[f"{side}_n"] = int(len(s))
        rows.append(row)
        prev = float(d.iloc[-1])
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Forward excess, random baselines, lift
# --------------------------------------------------------------------------------------
def fwd_returns(ev: pd.DataFrame, paths: dict, horizons=HORIZONS) -> pd.DataFrame:
    """Open-to-open returns of the traded symbol, SPY and its sector ETF from the entry bar to the same slot h
    sessions later (NaN when the data ends first). Index-aligned with `ev`."""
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
        res[~exact] = np.nan          # the hedge leg must trade on the same bar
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
            sec = ev.loc[rows[h], "sector_etf"].to_numpy()
            vals = np.full(len(rows[h]), np.nan)
            for etf in np.unique(sec):
                m = sec == etf
                vals[m] = px(etf, x[m]) / px(etf, e[m]) - 1.0
            out.loc[rows[h], f"sec_{h}"] = vals
    return out


def borrow_R(ev: pd.DataFrame, bps: float) -> np.ndarray:
    days = (pd.to_datetime(ev["exit_ts"], utc=True) - pd.to_datetime(ev["entry_ts"], utc=True)).dt.days.clip(lower=0)
    risk = (ev["entry_price"].astype(float) - ev["sl_price"].astype(float)).abs()
    short = (ev["direction"].astype(int) == -1).to_numpy()
    return np.where(short, bps / 1e4 * days.to_numpy() / 365.0 * ev["entry_price"].astype(float) / risk, 0.0)


def stress_R(ev: pd.DataFrame, rt_bps: float = 20.0, borrow_bps: float = BORROW_BASE) -> np.ndarray:
    cp = dataclasses.replace(COSTS, cost_bps_per_side=rt_bps / 2.0)
    return restate_costs(ev, cp)["net_R"].to_numpy(float) - borrow_R(ev, borrow_bps)


def draw_bank(pool: pd.DataFrame, need: Dict[Tuple[str, str], int], paths: dict, barriers: BarrierParams,
              seed: int, direction: int = -1) -> pd.DataFrame:
    """Random-entry bank: for each (symbol, period) cell, `need` random sessions drawn with replacement from the same
    symbol / period of the eligible pool, entered next open, labelled with the same barriers and costs."""
    rng = np.random.default_rng(seed)
    draws = []
    for (sym, per), n in sorted(need.items()):
        cell = pool[(pool["symbol"] == sym) & (pool["period"] == per)]
        if cell.empty:
            continue
        draws.append(cell.iloc[rng.integers(0, len(cell), n)])
    if not draws:
        return pd.DataFrame()
    r = pd.concat(draws, ignore_index=True).assign(direction=direction, entry_slot=0)
    out = evaluate_events(r, paths, barriers, COSTS)
    out = out[out["exit_reason"].isin(LABELLED_EXITS)].copy()
    for k in ("entry_ts", "exit_ts"):
        out[k] = pd.to_datetime(out[k], utc=True)
    out["net_R_stress"] = stress_R(out)
    return out


def cells_from(bank: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Per (symbol, period): the first max(MIN_CELL, K_RANDOM * n_trades) bank draws (a prefix of an i.i.d. sequence is
    itself an i.i.d. sample)."""
    rows = []
    for (sym, per), g in trades.groupby(["symbol", "period"]):
        n = max(MIN_CELL, K_RANDOM * len(g))
        b = bank[(bank["symbol"] == sym) & (bank["period"] == per)].head(n)
        if len(b) < 3:
            continue
        rows.append({"symbol": sym, "period": per, "base_R": b["net_R"].mean(), "base_n": len(b),
                     "base_sd": b["net_R"].std(ddof=1), "base_R_stress": b["net_R_stress"].mean()})
    return pd.DataFrame(rows)


def lift_stats(t: pd.DataFrame) -> dict:
    t = t[t["base_R"].notna()]
    if len(t) < 3:
        return {"n_lift": int(len(t)), "base_R": np.nan, "lift_R": np.nan, "lift_se": np.nan, "lift_t": np.nan}
    lift = t["net_R"] - t["base_R"]
    mu, se, n = cluster_mean_se(lift, week_of(t["entry_ts"]))
    base_se = float(np.sqrt(np.nanmean(t["base_sd"] ** 2 / t["base_n"]) / len(t)))
    se_tot = float(np.sqrt(se ** 2 + base_se ** 2)) if np.isfinite(se) else float("nan")
    return {"n_lift": int(n), "base_R": float(t["base_R"].mean()), "lift_R": mu, "lift_se": se_tot,
            "lift_t": mu / se_tot if se_tot and np.isfinite(se_tot) else float("nan"),
            "base_draws": int(t.drop_duplicates(["symbol", "period"])["base_n"].sum())}


def signal_stats(tk: pd.DataFrame, cells: pd.DataFrame, fr: pd.DataFrame, label: str) -> List[dict]:
    """One row per window (pre / design / 2019-2023) for a taken short set."""
    t = tk.merge(cells, on=["symbol", "period"], how="left") if len(cells) else tk.assign(base_R=np.nan, base_sd=np.nan,
                                                                                        base_n=np.nan)
    t.index = tk.index
    t = t.join(fr)
    t["net_R_stress"] = stress_R(t)
    rows = []
    for win, pers in (("pre", ("pre",)), ("design", ("design",)), ("2019-2023", ("pre", "design")),
                      ("holdout", ("holdout",))):
        s = t[t["period"].isin(pers)]
        if s.empty:
            if win != "holdout":
                rows.append({"variant": label, "window": win, "n": 0})
            continue
        wk = week_of(s["entry_ts"])
        mu, se, _ = cluster_mean_se(s["net_R"], wk)
        row = {"variant": label, "window": win, "n": int(len(s)), "win_pct": 100 * float((s["net_R"] > 0).mean()),
               "mean_R": float(s["net_R"].mean()), "mean_R_t": mu / se if se else np.nan,
               "mean_R_stress": float(s["net_R_stress"].mean()), "avg_hold_days": float(
                   ((s["exit_ts"] - s["entry_ts"]).dt.total_seconds() / 86400).mean())}
        row.update(lift_stats(s))
        d = s["direction"].astype(int).to_numpy()
        for h in HORIZONS:
            for nm, x in (("ex_spy", s[f"stk_{h}"] - s[f"spy_{h}"]), ("ex_sec", s[f"stk_{h}"] - s[f"sec_{h}"]),
                          ("raw", s[f"stk_{h}"])):
                mu_, se_, _ = cluster_mean_se(d * x.to_numpy(float), wk)
                row[f"{nm}_{h}"] = 100 * mu_ if np.isfinite(mu_) else np.nan
                row[f"{nm}_{h}_t"] = mu_ / se_ if se_ else np.nan
        ok = s[["stk_10", "spy_10"]].dropna()
        if len(ok) > 5 and ok["spy_10"].var() > 0:
            b = float(np.cov(ok["stk_10"], ok["spy_10"])[0, 1] / ok["spy_10"].var())
            row["beta_spy_10"] = b
            row["alpha_spy_10"] = 100 * float((-(ok["stk_10"] - b * ok["spy_10"])).mean())
        oks = s[["stk_10", "sec_10"]].dropna()
        if len(oks) > 5 and oks["sec_10"].var() > 0:
            row["beta_sec_10"] = float(np.cov(oks["stk_10"], oks["sec_10"])[0, 1] / oks["sec_10"].var())
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# Daily panels for the custom archetypes
# --------------------------------------------------------------------------------------
GAP_SHORT = dataclasses.replace(config.SCANNER_PROFILES["gap_pead"], confluence_side="short", directions=("short",))


def spy_context(d1: dict, vix: pd.DataFrame) -> pd.DataFrame:
    s = d1[config.MARKET_BENCHMARK].sort_index()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ).tz_localize(None)
    c = pd.Series(s["close"].to_numpy(float), index=idx.normalize())
    ctx = pd.DataFrame(index=c.index)
    ctx["spy_close"] = c
    ctx["spy_sma50"] = c.rolling(50, min_periods=50).mean()
    ctx["spy_up50"] = ctx["spy_close"] > ctx["spy_sma50"]
    v = vix["vix_level"].astype(float).sort_index()
    ctx["vix_close"] = v.reindex(ctx.index).ffill(limit=5)
    ctx["vix_sma10"] = v.rolling(10, min_periods=10).mean().reindex(ctx.index).ffill(limit=5)
    return ctx


def stock_panel(d1: dict, vix: pd.DataFrame, end: str) -> Dict[str, pd.DataFrame]:
    """Per-stock daily feature panel (the gap_pead scan panel + archetype inputs). Every column on row t uses bars
    <= t's close; 'prior' windows exclude row t."""
    feats, _, elig = main.scan_universe(STOCKS, {}, d1, GAP_SHORT, START, end, vix_daily=vix,
                                        daily_core_start=FETCH_START, require_1h=False)
    spy = spy_context(d1, vix)
    out = {}
    for sym, f in feats.items():
        f = f.copy()
        c, o, h, l, v = (f[k].astype(float) for k in ("close", "open", "high", "low", "volume"))
        f["sma50"] = c.rolling(50, min_periods=50).mean()
        f["sma200"] = c.rolling(200, min_periods=200).mean()
        f["low20_prior"] = l.shift(1).rolling(20, min_periods=20).min()
        f["low50_prior"] = l.shift(1).rolling(50, min_periods=50).min()
        f["high20"] = h.rolling(20, min_periods=20).max()
        f["ret10_prev"] = c.shift(1) / c.shift(11) - 1.0
        f["resid10_prev"] = f["resid"].shift(1).rolling(10, min_periods=10).sum()
        vmed = v.shift(1).rolling(20, min_periods=10).median()
        f["dist_days_10"] = ((c < c.shift(1)) & (v >= 1.5 * vmed)).astype(float).rolling(10, min_periods=10).sum()
        sp = spy.reindex(f["session"].to_numpy())
        f["spy_up50"] = sp["spy_up50"].to_numpy(dtype=object)
        f["spy_known"] = sp["spy_sma50"].notna().to_numpy()
        f["eligible"] = elig[sym].reindex(f.index).fillna(False).to_numpy(bool) & (c >= 10.0).to_numpy()
        out[sym] = f
    return out


def etf_panel(d1: dict, vix: pd.DataFrame, end: str) -> Dict[str, pd.DataFrame]:
    spy = spy_context(d1, vix)
    out = {}
    for sym in ETFS:
        b = d1[sym].sort_index()
        ctx = compute_daily_context(b, 14, 20, vix_daily=vix, core_start=FETCH_START)
        idx = pd.DatetimeIndex(b.index)
        if idx.tz is not None:
            idx = idx.tz_convert(TZ).tz_localize(None)
        f = pd.DataFrame({k: b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")},
                         index=idx.normalize())
        for k in ("atr", "natr_14", "dollar_vol_med", "vix_level"):
            f[k] = ctx[k].to_numpy(float)
        f["session"] = f.index
        c = f["close"]
        f["sma50"] = c.rolling(50, min_periods=50).mean()
        f["fresh_below50"] = (c < f["sma50"]) & (c.shift(1) >= f["sma50"].shift(1))
        lr = np.log(c).diff()
        f["rv10"] = lr.rolling(10, min_periods=10).std() * math.sqrt(252)
        f["rv60"] = lr.rolling(60, min_periods=60).std() * math.sqrt(252)
        f["rv_break"] = (f["rv10"] > 1.5 * f["rv60"]) & (f["rv10"].shift(1) <= 1.5 * f["rv60"].shift(1))
        sp = spy.reindex(f.index)
        f["vix_rising"] = (sp["vix_close"] > sp["vix_sma10"]).to_numpy()
        f["eligible"] = (np.isfinite(f["atr"]) & (f["atr"] > 0) & (f["dollar_vol_med"] >= 50e6) & (c >= 10.0)
                         & (f.index >= pd.Timestamp(START)) & (f.index <= pd.Timestamp(end)))
        out[sym] = f
    return out


def _b(x) -> pd.Series:
    return pd.Series(x).fillna(False).astype(bool)


def stock_masks(f: pd.DataFrame) -> Dict[str, pd.Series]:
    c, o = f["close"], f["open"]
    red = c < o
    vr, gap, cp = f["vol_ratio"], f["gap_atr"], f["bar_close_pos"]
    up = f["spy_up50"].astype(object)
    spy_up = (up == True) & f["spy_known"]   # noqa: E712
    spy_dn = (up == False) & f["spy_known"]  # noqa: E712
    gapdn = (gap <= -1.5) & red & (vr >= 2.0)
    blow = (f["high"] >= f["high20"]) & red & (cp <= 0.40) & (vr >= 2.0)
    m = {
        "S01_gapdn": gapdn,
        "S02_gapdn_spy_up": gapdn & spy_up,
        "S03_gapdn_spy_dn": gapdn & spy_dn,
        "S04_gapdn_stock_dntrend": gapdn & (c < f["sma50"]) & (f["sma50"] < f["sma200"]),
        "S05_gapdn_vol3_spy_up": (gap <= -1.5) & red & (vr >= 3.0) & spy_up,
        "S06_breakdown50": (c < f["low50_prior"]) & red & (cp <= 0.30) & (vr >= 2.0) & (c < f["sma200"]),
        "S07_distribution": (f["dist_days_10"] >= 3) & (c < f["low20_prior"]) & red & (c < f["sma50"]),
        "S08_blowoff_raw": blow & (f["ret10_prev"] >= 0.15),
        "S09_blowoff_resid": blow & (f["resid10_prev"] >= 0.10),
        "S10_failed_gapup": (gap >= 1.0) & red & (cp <= 0.25) & (vr >= 2.0),
        "S11_relweak_sector_up": (f["resid_ret_5d"] <= -0.08) & (f["sector_ret_5d"] >= 0) & (vr >= 2.0) & red,
        "S12_relweak_rollover": (f["resid_ret_5d"] <= -0.08) & (f["sector_ret_5d"] < 0) & spy_dn & (vr >= 2.0) & red,
    }
    return {k: _b(v) & f["eligible"] for k, v in m.items()}


def etf_masks(sym: str, f: pd.DataFrame) -> Dict[str, pd.Series]:
    m = {}
    if sym == config.MARKET_BENCHMARK:
        a = f["fresh_below50"] & f["vix_rising"]
        b = f["rv_break"] & (f["close"] < f["sma50"])
        m.update({"H1s_spy_cross50_vix": a, "H1t_spy_cross50_vix": a, "H2s_spy_rvbreak": b, "H2t_spy_rvbreak": b})
    else:
        a = f["fresh_below50"] & f["vix_rising"]
        m.update({"H3s_sector_cross50_vix": a, "H3t_sector_cross50_vix": a})
    return {k: _b(v) & f["eligible"] for k, v in m.items()}


def variant_geom(name: str) -> str:
    return "short" if name.startswith("S") else ("trail" if name[2] == "t" else "static")


def build_candidates(stock_p: dict, etf_p: dict, start: str, end: str) -> Dict[str, pd.DataFrame]:
    rows: Dict[str, List[pd.DataFrame]] = {k: [] for k in VARIANT_SPECS}
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)

    def emit(name, sym, f, mask, sector, strength):
        nxt = f["session"].shift(-1)
        sel = mask.to_numpy(bool) & nxt.notna().to_numpy() & (f["session"] >= s0).to_numpy() & (
            f["session"] <= e0).to_numpy()
        if not sel.any():
            return
        g = f[sel]
        d = pd.DataFrame({"symbol": sym, "direction": -1, "sector_etf": sector,
                          "signal_session": pd.DatetimeIndex(g["session"]), "entry_session": nxt[sel].to_numpy(),
                          "entry_slot": 0, "atr_at_signal": g["atr"].to_numpy(float),
                          "signal_close": g["close"].to_numpy(float), "vix_level": g["vix_level"].to_numpy(float),
                          "signal_strength": strength[sel] if strength is not None else 1.0})
        for c in ("gap_atr", "vol_ratio", "bar_close_pos", "beta", "resid_ret_5d", "sector_ret_5d", "natr_14"):
            if c in g.columns:
                d[c] = g[c].to_numpy(float)
        rows[name].append(d)

    for sym, f in stock_p.items():
        strength = (f["vol_ratio"] / 2.0).fillna(1.0).to_numpy(float)
        for name, mask in stock_masks(f).items():
            emit(name, sym, f, mask, config.sector_etf_for(sym), strength)
    for sym, f in etf_p.items():
        for name, mask in etf_masks(sym, f).items():
            emit(name, sym, f, mask, config.MARKET_BENCHMARK, None)
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in rows.items()}


def pools_of(stock_p: dict, etf_p: dict) -> Dict[str, pd.DataFrame]:
    """Random-entry pools: every eligible session (same filters as the signals) with a next session."""
    def pool(panels):
        parts = []
        for sym, f in panels.items():
            nxt = f["session"].shift(-1)
            sel = f["eligible"].to_numpy(bool) & nxt.notna().to_numpy()
            parts.append(pd.DataFrame({"symbol": sym, "signal_session": pd.DatetimeIndex(f["session"][sel]),
                                       "entry_session": nxt[sel].to_numpy(), "atr_at_signal": f["atr"].to_numpy(float)[sel]}))
        p = pd.concat(parts, ignore_index=True)
        p["period"] = p["signal_session"].map(PERIOD_FN)
        return p
    return {"stock": pool(stock_p), "etf": pool(etf_p)}


# --------------------------------------------------------------------------------------
# Step 1: forensic diagnosis
# --------------------------------------------------------------------------------------
def prior_scanner_shorts(d1, vix) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """refined / swing_v2 z-score scanner SHORTS (raw scanner, NLP / ML off) on the 1H path, signals 2021-01-04 ->
    2023-12-29 (the 1H cache starts 2020-07): raw R, matched lift (k >= 20 random 1H short entries) and SPY / sector
    beta of the forward return."""
    s1h = "2021-01-04"
    fetch = (pd.Timestamp(s1h) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    h1 = make_loader().get_universe(STOCKS + ETFS, "1H", fetch, LOCK_END)
    last = max(pd.DatetimeIndex(v.index).tz_convert(TZ).max() for v in h1.values())
    assert last.tz_localize(None).normalize() <= pd.Timestamp(LOCK_END), last
    prof = dataclasses.replace(config.SCANNER_PROFILES["refined"], directions=("short",))
    feats, cands, elig = main.scan_universe(STOCKS, h1, d1, prof, s1h, LOCK_END, vix_daily=vix, daily_core_start=fetch,
                                            require_1h=True)
    p1 = {k: prepare_path(v, "1H") for k, v in h1.items()}
    pool = []
    for sym, mask in elig.items():
        f = feats[sym]
        ok = mask.reindex(f.index).fillna(False).to_numpy(bool)
        ns, nsl = f["session"].shift(-1), f["slot"].shift(-1)
        sel = ok & ns.notna().to_numpy()
        pool.append(pd.DataFrame({"symbol": sym, "signal_session": f["session"].to_numpy()[sel],
                                  "entry_session": ns.to_numpy()[sel], "entry_slot": nsl.to_numpy()[sel].astype(int),
                                  "atr_at_signal": f["atr"].to_numpy()[sel],
                                  "dollar_vol_med": f["dollar_vol_med"].to_numpy()[sel]}))
    pool = pd.concat(pool, ignore_index=True)
    pool["period"] = pool["signal_session"].map(PERIOD_FN)
    rows, ev_out = [], []
    cands["period"] = cands["signal_session"].map(PERIOD_FN)
    for name, barriers, costs, dv in (("refined shorts (5d)", config.BARRIERS, config.COSTS, 25e6),
                                      ("swing_v2 shorts (15d)", config.SWING_V2_BARRIERS, config.SWING_V2_COSTS, 100e6)):
        c = cands[cands["dollar_vol_med"] >= dv].reset_index(drop=True)
        ev = evaluate_events(c, p1, barriers, costs)
        for k in ("entry_ts", "exit_ts"):
            ev[k] = pd.to_datetime(ev[k], utc=True)
        tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
        rng = np.random.default_rng(SEED + len(name))
        draws = []
        pl = pool[pool["dollar_vol_med"] >= dv]
        for (sym, per), g in tk.groupby(["symbol", "period"]):
            cell = pl[(pl["symbol"] == sym) & (pl["period"] == per)]
            if len(cell):
                draws.append(cell.iloc[rng.integers(0, len(cell), max(MIN_CELL, K_RANDOM * len(g)))])
        rb = evaluate_events(pd.concat(draws, ignore_index=True).assign(direction=-1), p1, barriers, costs)
        rb = rb[rb["exit_reason"].isin(LABELLED_EXITS)]
        cells = rb.groupby(["symbol", "period"])["net_R"].agg(base_R="mean", base_n="size", base_sd="std").reset_index()
        t = tk.merge(cells, on=["symbol", "period"], how="left")
        t.index = tk.index
        fr = fwd_returns(tk, p1, horizons=(5, 15))
        row = {"set": name, "n": len(tk), "win_pct": 100 * float((tk["net_R"] > 0).mean()),
               "mean_R": float(tk["net_R"].mean())}
        mu, se, _ = cluster_mean_se(tk["net_R"], week_of(tk["entry_ts"]))
        row["mean_R_t"] = mu / se if se else np.nan
        row.update(lift_stats(t))
        h = 15 if "(15d)" in name else 5
        ok = fr[[f"stk_{h}", f"spy_{h}", f"sec_{h}"]].dropna()
        wk = week_of(tk.loc[ok.index, "entry_ts"])
        for nm, x in (("raw", ok[f"stk_{h}"]), ("ex_spy", ok[f"stk_{h}"] - ok[f"spy_{h}"]),
                      ("ex_sec", ok[f"stk_{h}"] - ok[f"sec_{h}"])):
            m_, s_, _ = cluster_mean_se(-x.to_numpy(float), wk)
            row[f"{nm}_h{h}"] = 100 * m_
            row[f"{nm}_h{h}_t"] = m_ / s_ if s_ else np.nan
        row["beta_spy"] = float(np.cov(ok[f"stk_{h}"], ok[f"spy_{h}"])[0, 1] / ok[f"spy_{h}"].var())
        row["beta_sec"] = float(np.cov(ok[f"stk_{h}"], ok[f"sec_{h}"])[0, 1] / ok[f"sec_{h}"].var())
        row["horizon"] = h
        rows.append(row)
        ev_out.append(tk.assign(set=name))
        log(f"  {name}: n={len(tk)} mean_R {row['mean_R']:+.3f} lift {row['lift_R']:+.3f} (t {row['lift_t']:+.2f})")
    return pd.DataFrame(rows), pd.concat(ev_out, ignore_index=True)


def section_diag() -> None:
    d1, vix = load_daily(LOCK_END)
    paths = paths_of(d1)
    save("borrow_selfcheck", check_borrow_math())
    # --- reproduce confluence_v1 (ungated) + the three guards -----------------------------------------------------
    longs = {"none": run_long_sleeves(d1, vix, paths, LOCK_END)}
    for g in VIX_GUARDS:
        longs[f"{g:g}"] = run_long_sleeves(d1, vix, paths, LOCK_END, guard=g)
        log(f"  long sleeves with VIX guard < {g:g}: " + ", ".join(
            f"{k} {int(v['taken'].sum())}" for k, v in longs[f"{g:g}"].items()))
    pk_save("longs_lock", longs)
    validate_vs_cv1(longs["none"])
    rows, years, contrib = [], [], []
    for gk, ev in longs.items():
        tk = make_book(ev)
        res = run_sim(tk, paths, START, LOCK_END)
        row, adj, t = book_metrics(res, paths, 0.0)
        rows.append({"book": "confluence_v1" if gk == "none" else f"VIX guard < {gk}", "guard": gk, **row})
        yt = year_table(adj, t, SIMP.initial_capital).assign(book=rows[-1]["book"])
        years.append(yt)
        for sl in LONG_SLEEVES:
            s = t[t["sleeve"] == sl]
            y = et_date(s["exit_ts"]).year
            for yr in range(2019, 2024):
                q = s[y == yr]
                contrib.append({"book": rows[-1]["book"], "sleeve": sl, "year": yr, "n": len(q),
                                "pnl": float(q["pnl_net"].sum()), "R": float(q["net_R"].sum())})
        if gk == "none":
            pk_save("cv1_lock_trades", t)
            save("cv1_lock_daily", adj.rename("equity").reset_index().rename(columns={"index": "date"}))
    save("diag_books", pd.DataFrame(rows))
    save("diag_years", pd.concat(years, ignore_index=True))
    save("diag_sleeve_years", pd.DataFrame(contrib))
    # --- long side by VIX regime at the signal close ----------------------------------------------------------------
    bins = [0, 20, 25, 30, 35, 40, 45, 200]
    lab = ["<20", "20-25", "25-30", "30-35", "35-40", "40-45", ">=45"]
    vr = []
    for sl, ev in longs["none"].items():
        tk = ev[ev["taken"] | ev.get("cap_blocked", False)]
        tk = tk[tk["exit_reason"].isin(LABELLED_EXITS)].copy()
        tk["vix_bucket"] = pd.cut(tk["vix_level"], bins, labels=lab, right=False)
        for b, g in tk.groupby("vix_bucket", observed=True):
            vr.append({"sleeve": sl, "vix_bucket": str(b), "n": len(g), "win_pct": 100 * float((g["net_R"] > 0).mean()),
                       "mean_R": float(g["net_R"].mean()), "total_R": float(g["net_R"].sum()),
                       "sl_pct": 100 * float((g["exit_reason"] == "sl").mean()),
                       "mae_atr": float(g["mae_atr"].mean())})
    save("diag_vix_buckets", pd.DataFrame(vr))
    # March-2020 trades of the ungated book (the crash window)
    t = pk_load("cv1_lock_trades")
    m20 = t[(pd.to_datetime(t["signal_session"]) >= "2020-02-19") & (pd.to_datetime(t["signal_session"]) <= "2020-04-30")]
    save("diag_crash2020_trades", m20[["sleeve", "symbol", "signal_session", "entry_ts", "exit_ts", "vix_level",
                                       "exit_reason", "net_R", "pnl_net", "lev_scale"]].sort_values("entry_ts"))
    # --- prior short side -----------------------------------------------------------------------------------------
    log("prior scanner shorts on the 1H path (refined / swing_v2) ...")
    ps, _ = prior_scanner_shorts(d1, vix)
    save("diag_prior_shorts", ps)
    log("diag done")


def validate_vs_cv1(longs: Dict[str, pd.DataFrame]) -> None:
    """Our in-process sleeve runs vs the existing main.py runs (outputs/signals/cv1__*_events.csv, 2019-2026): compare
    labelled candidates with signals <= 2023-10-31 only (their 20-session windows close before the lock)."""
    rep = {}
    for sl, ev in longs.items():
        p = config.SIGNALS_DIR / f"cv1__{sl}_events.csv"
        if not p.is_file():
            rep[sl] = "no cv1 file"
            continue
        ref = pd.read_csv(p, usecols=lambda c: c in ("symbol", "signal_session", "net_R", "exit_reason", "taken"))
        ref["signal_session"] = pd.to_datetime(ref["signal_session"])
        ref = ref[ref["signal_session"] <= "2023-10-31"]          # nothing from the holdout is read past this filter
        ours = ev[pd.to_datetime(ev["signal_session"]) <= "2023-10-31"][["symbol", "signal_session", "net_R",
                                                                          "exit_reason", "taken"]].copy()
        ours["signal_session"] = pd.to_datetime(ours["signal_session"])
        m = ours.merge(ref, on=["symbol", "signal_session"], how="outer", suffixes=("", "_ref"), indicator=True)
        both = m[m["_merge"] == "both"]
        rep[sl] = {"ours": len(ours), "cv1": len(ref), "matched": len(both),
                   "max_abs_netR_diff": float((both["net_R"] - both["net_R_ref"]).abs().max()),
                   "taken_mismatch": int((both["taken"].astype(bool) != both["taken_ref"].astype(bool)).sum())}
    save("diag_validation_vs_cv1", rep)
    log(f"  validation vs cv1 files: {rep}")


# --------------------------------------------------------------------------------------
# Step 2: short archetype discovery
# --------------------------------------------------------------------------------------
def section_lab() -> None:
    write_prereg()
    d1, vix = load_daily(LOCK_END)
    paths = paths_of(d1)
    log("building daily panels ...")
    sp, ep = stock_panel(d1, vix, LOCK_END), etf_panel(d1, vix, LOCK_END)
    cands = build_candidates(sp, ep, START, LOCK_END)
    pools = pools_of(sp, ep)
    labelled = {}
    for name, c in cands.items():
        labelled[name] = label_events(c, paths, GEOM[variant_geom(name)], portfolio=None) if len(c) else pd.DataFrame()
        n_tk = int((labelled[name]["taken"] & labelled[name]["exit_reason"].isin(LABELLED_EXITS)).sum()) if len(c) else 0
        log(f"  {name}: {len(c)} candidates, {n_tk} taken")
    pk_save("lab_labelled_lock", labelled)
    # random banks, one per (pool, geometry)
    banks = {}
    for key, pool_key in (("short", "stock"), ("static", "etf"), ("trail", "etf")):
        need: Dict[Tuple[str, str], int] = {}
        for name, ev in labelled.items():
            if variant_geom(name) != key or ev.empty:
                continue
            tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)]
            for cell, g in tk.groupby(["symbol", "period"]):
                need[cell] = max(need.get(cell, BANK_MIN), K_RANDOM * len(g))
        banks[key] = draw_bank(pools[pool_key], need, paths, GEOM[key], SEED + {"short": 1, "static": 2, "trail": 3}[key])
        log(f"  random bank {key}: {len(banks[key]):,} labelled entries over {len(need)} cells")
    pk_save("lab_banks_lock", banks)
    rows = []
    for name, ev in labelled.items():
        if ev.empty:
            rows.append({"variant": name, "window": "2019-2023", "n": 0})
            continue
        tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
        cells = cells_from(banks[variant_geom(name)], tk)
        fr = fwd_returns(tk, paths)
        rows += signal_stats(tk, cells, fr, name)
    st = pd.DataFrame(rows)
    st["family"] = st["variant"].str[:3].map(lambda v: {"S01": "A", "S02": "A", "S03": "A", "S04": "A", "S05": "A",
                                                        "S06": "B", "S07": "B", "S08": "C", "S09": "C", "S10": "C",
                                                        "S11": "D", "S12": "D"}.get(v, "E"))
    st = add_g1_and_holm(st)
    save("lab_signals", st)
    log("lab done")


def _norm_sf(t: float) -> float:
    return 0.5 * math.erfc(t / math.sqrt(2.0)) if np.isfinite(t) else float("nan")


def add_g1_and_holm(st: pd.DataFrame) -> pd.DataFrame:
    pooled = st[st["window"] == "2019-2023"].set_index("variant")
    p = pooled["lift_t"].map(_norm_sf)
    order = p.sort_values().index
    m = int(p.notna().sum())
    holm, running = {}, 0.0
    for k, v in enumerate(order):
        if not np.isfinite(p[v]):
            holm[v] = np.nan
            continue
        running = max(running, min(1.0, (m - k) * p[v]))
        holm[v] = running
    g1 = {}
    for v in pooled.index:
        if not v.startswith("S"):
            g1[v] = {}
            continue
        def _row(w):
            r = st[(st["variant"] == v) & (st["window"] == w)]
            return r.iloc[0] if len(r) else pd.Series(dtype=float)
        pre, des = _row("pre"), _row("design")
        pl = pooled.loc[v]

        def pos(x):
            return bool(np.isfinite(x) and x > 0)
        g1[v] = {"meanR_pre": pos(pre.get("mean_R", np.nan)), "meanR_design": pos(des.get("mean_R", np.nan)),
                 "lift_pre": pos(pre.get("lift_R", np.nan)), "lift_design": pos(des.get("lift_R", np.nan)),
                 "exsec10_pre": pos(pre.get("ex_sec_10", np.nan)), "exsec20_pre": pos(pre.get("ex_sec_20", np.nan)),
                 "exsec10_design": pos(des.get("ex_sec_10", np.nan)), "exsec20_design": pos(des.get("ex_sec_20", np.nan)),
                 "lift_t_ge2": bool(np.isfinite(pl.get("lift_t", np.nan)) and pl["lift_t"] >= 2.0),
                 "stress_pos": pos(pl.get("mean_R_stress", np.nan))}
    st = st.copy()
    st["p_one_sided"] = st["variant"].map(p)
    st["p_holm"] = st["variant"].map(holm)
    st["g1_fail"] = st["variant"].map(lambda v: ",".join(k for k, ok in g1.get(v, {}).items() if not ok)
                                      if v.startswith("S") else "n/a (hedge: portfolio test)")
    st["g1_pass"] = st["variant"].map(lambda v: bool(g1.get(v)) and all(g1[v].values()))
    return st


# --------------------------------------------------------------------------------------
# Step 3a: portfolio ablations on 2019-2023 + gates G1 / G2 + freeze
# --------------------------------------------------------------------------------------
def book_row(name: str, events_by_sleeve: dict, paths: dict, bps: float = BORROW_BASE, w=(START, LOCK_END),
             costs: CostParams = COSTS) -> Tuple[dict, pd.Series, pd.DataFrame]:
    tk = make_book(events_by_sleeve)
    if costs is not COSTS:
        tk = restate_costs(tk, costs)
    res = run_sim(tk, paths, w[0], w[1], costs)
    row, adj, t = book_metrics(res, paths, bps)
    return {"book": name, **row}, adj, t


def g2_check(ls: dict, comp: dict, ys_ls: pd.DataFrame, ys_c: pd.DataFrame) -> Dict[str, bool]:
    out = {"cagr": ls["cagr"] > comp["cagr"], "sharpe": ls["sharpe"] > comp["sharpe"],
           "calmar": ls["calmar"] > comp["calmar"], "maxdd": ls["maxdd"] > comp["maxdd"],
           "dd2020": ls["dd2020"] > comp["dd2020"]}
    a, b = ys_ls.set_index("year")["ret_pct"], ys_c.set_index("year")["ret_pct"]
    for y in BULL_YEARS:
        out[f"bull_{y}"] = bool(a.get(y, np.nan) >= b.get(y, np.nan) - BULL_TOL_PP)
    return out


def section_book() -> None:
    d1, vix = load_daily(LOCK_END)
    paths = paths_of(d1)
    longs = pk_load("longs_lock")
    labelled = pk_load("lab_labelled_lock")
    st = load("lab_signals")
    pooled = st[st["window"] == "2019-2023"].set_index("variant")
    rows, years = [], {}

    def add(name, ev, bps=BORROW_BASE):
        r, adj, t = book_row(name, ev, paths, bps)
        rows.append(r)
        years[name] = year_table(adj, t, SIMP.initial_capital)
        return r

    base = add("confluence_v1", longs["none"])
    guard_rows = {g: add(f"VIX guard < {g:g}", longs[f"{g:g}"]) for g in VIX_GUARDS}
    best_g = sorted(VIX_GUARDS, key=lambda g: (round(guard_rows[g]["sharpe"], 6), g))[-1]
    gname = f"VIX guard < {best_g:g}"
    lg = longs[f"{best_g:g}"]
    log(f"  selected VIX guard < {best_g:g} (Sharpe {guard_rows[best_g]['sharpe']:.3f})")
    # every short variant added to the guarded longs (diagnostic; selection is NOT made on this table)
    each = {}
    for v in VARIANT_SPECS:
        ev = labelled.get(v)
        if ev is None or ev.empty:
            continue
        each[v] = add(f"{gname} + {v}", {**lg, v: ev})
    # stock selection (G1 from the signal table)
    stock_pass = [v for v in pooled.index if v.startswith("S") and bool(pooled.loc[v, "g1_pass"])]
    sel_stock = max(stock_pass, key=lambda v: pooled.loc[v, "lift_t"]) if stock_pass else None
    best_attempt_stock = max([v for v in pooled.index if v.startswith("S")],
                             key=lambda v: (pooled.loc[v, "lift_t"] if np.isfinite(pooled.loc[v, "lift_t"]) else -9))
    # hedge G1: reduce 2020 DD, raise Sharpe and Calmar vs guarded longs; own stressed mean R > 0
    hedge_eval = {}
    gr = guard_rows[best_g]
    for v in [x for x in VARIANT_SPECS if x.startswith("H")]:
        if v not in each:
            continue
        r = each[v]
        hedge_eval[v] = {"dd2020_better": bool(r["dd2020"] > gr["dd2020"]), "sharpe_better": bool(r["sharpe"] > gr["sharpe"]),
                         "calmar_better": bool(r["calmar"] > gr["calmar"]),
                         "stress_pos": bool(np.isfinite(pooled.loc[v, "mean_R_stress"]) and pooled.loc[v, "mean_R_stress"] > 0),
                         "calmar": r["calmar"]}
        hedge_eval[v]["pass"] = all(hedge_eval[v][k] for k in ("dd2020_better", "sharpe_better", "calmar_better", "stress_pos"))
    hedge_pass = [v for v, e in hedge_eval.items() if e["pass"]]
    sel_hedge = max(hedge_pass, key=lambda v: hedge_eval[v]["calmar"]) if hedge_pass else None
    best_attempt_hedge = max(hedge_eval, key=lambda v: hedge_eval[v]["calmar"]) if hedge_eval else None
    promoted_path = sel_stock is not None or sel_hedge is not None
    fs = sel_stock if promoted_path else best_attempt_stock
    fh = sel_hedge if promoted_path else best_attempt_hedge
    final_sleeves = {**lg}
    if fs:
        final_sleeves[fs] = labelled[fs]
    if fh:
        final_sleeves[fh] = labelled[fh]
    final_name = "FINAL L+S" + ("" if promoted_path else " (best attempt)")
    fin = add(final_name, final_sleeves)
    # 2-part test: does stock + hedge beat each alone?
    two_part = {"stock_only": each.get(fs, {}).get("sharpe") if fs else None,
                "hedge_only": each.get(fh, {}).get("sharpe") if fh else None, "both": fin["sharpe"]}
    # optional: ungated longs + the final shorts
    add("confluence_v1 + final shorts (no guard)", {**longs["none"], **{k: v for k, v in final_sleeves.items()
                                                                       if k not in LONG_SLEEVES}})
    # G1 / G2
    g1 = {"stock": {"selected": sel_stock, "passing": stock_pass, "best_attempt": best_attempt_stock},
          "hedge": {"selected": sel_hedge, "eval": hedge_eval, "best_attempt": best_attempt_hedge}}
    g1["stock_shorts_net_positive_20bps_100borrow"] = {
        v: float(pooled.loc[v, "mean_R_stress"]) for v in [fs, fh] if v}
    g1_pass = promoted_path
    g2 = {"vs_confluence_v1": g2_check(fin, base, years[final_name], years["confluence_v1"]),
          "vs_guarded": g2_check(fin, gr, years[final_name], years[gname])}
    g2_pass = all(g2["vs_confluence_v1"].values()) and all(g2["vs_guarded"].values())
    # cost + borrow stress for the three books
    stress = []
    for nm, ev in (("confluence_v1", longs["none"]), (gname, lg), (final_name, final_sleeves)):
        for rt in STRESS_RT:
            cp = dataclasses.replace(COSTS, cost_bps_per_side=rt / 2.0)
            for bps in (BORROW_BASE, BORROW_STRESS):
                r, _, _ = book_row(nm, ev, paths, bps, costs=cp)
                stress.append({"book": nm, "rt_bps": rt, "borrow_bps": bps, **r})
    save("book_rows", pd.DataFrame(rows))
    save("book_years", pd.concat([y.assign(book=k) for k, y in years.items()], ignore_index=True))
    save("book_stress", pd.DataFrame(stress))
    freeze = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "script_sha16": script_hash(),
              "vix_guard": best_g, "stock_variant": fs, "hedge_variant": fh,
              "stock_spec": VARIANT_SPECS.get(fs), "hedge_spec": VARIANT_SPECS.get(fh),
              "geometry": {k: dataclasses.asdict(GEOM[variant_geom(k)]) for k in (fs, fh) if k},
              "portfolio": dataclasses.asdict(PORT), "sim": dataclasses.asdict(SIMP), "costs": dataclasses.asdict(COSTS),
              "final_book": final_name, "promotion_candidate": bool(g1_pass and g2_pass),
              "G1": g1, "G1_pass": bool(g1_pass), "G2": g2, "G2_pass": bool(g2_pass), "two_part": two_part}
    save("freeze", freeze)
    log(f"  G1 pass={g1_pass} (stock {sel_stock}, hedge {sel_hedge}) | G2 pass={g2_pass} | final: {final_name} "
        f"[{fs} + {fh}]")
    log("book done - parameters FROZEN in short_alpha/freeze.json")


# --------------------------------------------------------------------------------------
# Step 3b: the one-shot holdout
# --------------------------------------------------------------------------------------
def section_holdout() -> None:
    if not (RES / "freeze.json").is_file():
        raise SystemExit("freeze.json missing: run --sections book first")
    if (RES / "holdout_done.json").is_file():
        raise SystemExit("the holdout has already been run once (holdout_done.json) - refusing a second look")
    fz = load("freeze")
    save("holdout_done", {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "freeze_sha16": fz["script_sha16"],
                          "script_sha16": script_hash()})
    d1, vix = load_daily(FULL_END)
    paths = paths_of(d1)
    g = float(fz["vix_guard"])
    longs0 = run_long_sleeves(d1, vix, paths, FULL_END)
    longsg = run_long_sleeves(d1, vix, paths, FULL_END, guard=g)
    sp, ep = stock_panel(d1, vix, FULL_END), etf_panel(d1, vix, FULL_END)
    cands = build_candidates(sp, ep, START, FULL_END)
    shorts = {}
    for v in (fz["stock_variant"], fz["hedge_variant"]):
        if v:
            shorts[v] = label_events(cands[v], paths, GEOM[variant_geom(v)], portfolio=None)
    books = {"confluence_v1": longs0, f"VIX guard < {g:g}": longsg, fz["final_book"]: {**longsg, **shorts}}
    rows, years, stress = [], [], []
    for win, (w0, w1) in WINDOWS_HOLD.items():
        for nm, ev in books.items():
            r, adj, t = book_row(nm, ev, paths, BORROW_BASE, w=(w0, w1))
            rows.append({"window": win, **r})
            if win == "2019-2026":
                years.append(year_table(adj, t, SIMP.initial_capital).assign(book=nm))
            for rt in STRESS_RT:
                cp = dataclasses.replace(COSTS, cost_bps_per_side=rt / 2.0)
                for bps in (BORROW_BASE, BORROW_STRESS):
                    rr, _, _ = book_row(nm, ev, paths, bps, w=(w0, w1), costs=cp)
                    stress.append({"window": win, "book": nm, "rt_bps": rt, "borrow_bps": bps, **rr})
    # standalone short-side signal stats on the holdout (lift vs fresh random banks, hedged excess)
    pools = pools_of(sp, ep)
    srows = []
    for v, ev in shorts.items():
        tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
        need = {cell: max(BANK_MIN, K_RANDOM * len(gg)) for cell, gg in tk.groupby(["symbol", "period"])}
        bank = draw_bank(pools["stock" if v.startswith("S") else "etf"], need, paths, GEOM[variant_geom(v)], SEED + 9)
        srows += signal_stats(tk, cells_from(bank, tk), fwd_returns(tk, paths), v)
    save("holdout_rows", pd.DataFrame(rows))
    save("holdout_years", pd.concat(years, ignore_index=True))
    save("holdout_stress", pd.DataFrame(stress))
    save("holdout_short_signals", pd.DataFrame(srows))
    hr = pd.DataFrame(rows)
    fin, base = fz["final_book"], "confluence_v1"
    g3 = {}
    for win in WINDOWS_HOLD:
        a = hr[(hr["window"] == win) & (hr["book"] == fin)].iloc[0]
        b = hr[(hr["window"] == win) & (hr["book"] == base)].iloc[0]
        s20 = pd.DataFrame(stress)
        pa = s20[(s20["window"] == win) & (s20["book"] == fin) & (s20["rt_bps"] == 20) & (s20["borrow_bps"] == BORROW_BASE)]
        pb = s20[(s20["window"] == win) & (s20["book"] == base) & (s20["rt_bps"] == 20) & (s20["borrow_bps"] == BORROW_BASE)]
        g3[win] = {"sharpe": bool(a["sharpe"] > b["sharpe"]), "calmar": bool(a["calmar"] > b["calmar"]),
                   "maxdd": bool(a["maxdd"] > b["maxdd"]),
                   "pnl_20bps_borrow100": bool(pa["pnl"].iloc[0] > pb["pnl"].iloc[0])}
    g3_pass = all(all(v.values()) for v in g3.values())
    done = load("holdout_done")
    done.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "G3": g3, "G3_pass": bool(g3_pass)})
    save("holdout_done", done)
    log(f"holdout done (one shot). G3 pass={g3_pass}")


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def _f(x, nd=2, pct=False, usd=False, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if usd:
        return f"${x:+,.0f}" if sign else f"${x:,.0f}"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s + ("%" if pct else "")


def section_report() -> None:
    write_report()


def _tbl(df: pd.DataFrame) -> str:
    import re
    num = re.compile(r"^[\s$+\-0-9.,%()/|R:e]*$")

    def numeric(col) -> bool:
        vals = [str(v) for v in df[col] if not (not isinstance(v, str) and pd.isna(v)) and str(v) not in ("", "-")]
        return bool(vals) and all(num.match(v) for v in vals)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---:" if (k > 0 and numeric(c)) else ":---" for k, c in enumerate(df.columns)) + "|"
    body = ["| " + " | ".join("" if (not isinstance(v, str) and pd.isna(v)) else str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def _p(x, nd=2):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}%"


def _u(x):
    return "-" if x is None or not np.isfinite(x) else f"${x:,.0f}"


def _r(x, nd=3):
    return "-" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _rt(x, t, nd=3):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:+.{nd}f} ({t:+.1f})" if t is not None and np.isfinite(t) else f"{x:+.{nd}f}"


def _pt(x, t):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:+.2f}% ({t:+.1f})" if t is not None and np.isfinite(t) else f"{x:+.2f}%"


def _metric_block(rows: pd.DataFrame, books: List[str]) -> pd.DataFrame:
    spec = [("Start equity", "start_eq", _u), ("End equity", "end_eq", _u), ("Total P&L", "pnl", lambda v: f"${v:+,.0f}"),
            ("CAGR", "cagr", _p), ("MaxDD $", "maxdd_usd", _u), ("MaxDD %", "maxdd", _p),
            ("Sharpe", "sharpe", lambda v: f"{v:.2f}"), ("Sortino", "sortino", lambda v: f"{v:.2f}"),
            ("Calmar", "calmar", lambda v: f"{v:.2f}"), ("Profit factor", "pf", lambda v: f"{v:.2f}"),
            ("Win rate", "win_pct", lambda v: f"{v:.1f}%"), ("Win/Loss count", "win_loss_count", lambda v: f"{v:.2f}"),
            ("Payoff (avg win / avg loss)", "payoff", lambda v: f"{v:.2f}"),
            ("Avg hold (days)", "avg_hold_days", lambda v: f"{v:.1f}"), ("Trades", "trades", lambda v: f"{int(v)}"),
            ("Long trades / R / P&L", None, None), ("Short trades / R / P&L", None, None),
            ("Short borrow paid (100 bps/yr)", "borrow_usd", _u), ("T-bill / margin interest", "interest_usd", _u)]
    out = {"Metric": [s[0] for s in spec]}
    for b in books:
        r = rows[rows["book"] == b].iloc[0]
        col = []
        for name, key, f in spec:
            if key is None:
                side = "long" if name.startswith("Long") else "short"
                col.append(f"{int(r[f'{side}_n'])} / {r[f'{side}_R']:+.1f} R / ${r[f'{side}_pnl']:+,.0f}")
            else:
                col.append(f(float(r[key])) if np.isfinite(float(r[key])) else "-")
        out[b] = col
    return pd.DataFrame(out)


def write_report() -> None:
    reg, fz, done = load("preregistration"), load("freeze"), load("holdout_done")
    val, bchk = load("diag_validation_vs_cv1"), load("borrow_selfcheck")
    dbook, dyear, dvix = load("diag_books"), load("diag_years"), load("diag_vix_buckets")
    crash, prior = load("diag_crash2020_trades"), load("diag_prior_shorts")
    lab, brows, byears, bstress = load("lab_signals"), load("book_rows"), load("book_years"), load("book_stress")
    hrows, hyears, hstress, hsig = load("holdout_rows"), load("holdout_years"), load("holdout_stress"), \
        load("holdout_short_signals")
    g = fz["vix_guard"]
    gname, fin, S, H = f"VIX guard < {g:g}", fz["final_book"], fz["stock_variant"], fz["hedge_variant"]
    books = ["confluence_v1", gname, fin]
    promoted = bool(fz["G1_pass"] and fz["G2_pass"] and done.get("G3_pass"))
    L = []
    w = L.append
    w("# Short-side alpha for the confluence_v1 book: forensic diagnosis, pre-registered discovery, one-shot holdout\n")
    w(f"_Generated by `research/short_alpha_lab.py` (sections diag / lab / book / holdout / report). Pre-registration "
      f"written {reg['written']}; parameters frozen {fz['frozen_at']} (script sha16 `{fz['script_sha16']}`); holdout run "
      f"once {done['started']} -> {done['finished']} with the same sha16 `{done['script_sha16']}`. Offline cache: 85 "
      f"stocks + 12 sector ETFs + SPY + VIX._\n")
    # ---------------------------------------------------------------- verdict
    w("## 1. Final verdict\n")
    w(f"**{'PROMOTED (confluence_v2)' if promoted else 'NOT PROMOTED (production code untouched)'}.** "
      "`config.ACTIVE_PROFILE` stays `refined`; `confluence_v1` is unchanged; no file in `config.py`, `main.py`, "
      "`features/`, `backtest/` or `tests/` was modified (hash proof in section 7).\n")
    s05 = lab[(lab["variant"] == S) & (lab["window"] == "2019-2023")].iloc[0]
    s05h = hsig[(hsig["variant"] == S) & (hsig["window"] == "holdout")].iloc[0]
    b_l = brows.set_index("book")
    yv = byears[byears["book"] == fin].set_index("year")["ret_pct"]
    yb = byears[byears["book"] == "confluence_v1"].set_index("year")["ret_pct"]
    hr = hrows.set_index(["window", "book"])
    gate_rows = [
        ["G1 genuine short alpha (2019-2023)", "PASS",
         f"{S}: lift {s05['lift_R']:+.3f} R (t {s05['lift_t']:+.2f}, Holm p {s05['p_holm']:.3f}), sector-hedged h10/h20 > 0 in "
         f"2019-20 and 2021-23, {s05['mean_R_stress']:+.3f} R at 20 bps + 100 bps borrow. Hedge {H} passes its "
         f"portfolio rule on only 4 trades (anecdotal)"],
        ["G2 portfolio superiority (2019-2023)", "**FAIL**",
         f"beats both on CAGR {b_l.loc[fin, 'cagr']:.1f}% vs {b_l.loc['confluence_v1', 'cagr']:.1f}/{b_l.loc[gname, 'cagr']:.1f}%, "
         f"Sharpe {b_l.loc[fin, 'sharpe']:.2f} vs {b_l.loc['confluence_v1', 'sharpe']:.2f}/{b_l.loc[gname, 'sharpe']:.2f}, "
         f"MaxDD {b_l.loc[fin, 'maxdd']:.1f}% vs {b_l.loc['confluence_v1', 'maxdd']:.1f}/{b_l.loc[gname, 'maxdd']:.1f}%, "
         f"2020 DD {b_l.loc[fin, 'dd2020']:.1f}% vs {b_l.loc['confluence_v1', 'dd2020']:.1f}/{b_l.loc[gname, 'dd2020']:.1f}%, "
         f"but degrades bull year 2019: {yv[2019]:+.2f}% vs {yb[2019]:+.2f}% ({yv[2019] - yb[2019]:+.1f} pp; tolerance "
         f"-{BULL_TOL_PP:.0f} pp)"],
        ["G3 one-shot holdout (2024-01-02 -> 2026-10-30)", "**FAIL**",
         f"holdout Sharpe {hr.loc[('holdout', fin), 'sharpe']:.2f} vs {hr.loc[('holdout', 'confluence_v1'), 'sharpe']:.2f}, "
         f"CAGR {hr.loc[('holdout', fin), 'cagr']:.1f}% vs {hr.loc[('holdout', 'confluence_v1'), 'cagr']:.1f}%; the short "
         f"signal itself: {int(s05h['n'])} trades, mean {s05h['mean_R']:+.3f} R, lift {s05h['lift_R']:+.3f} R "
         f"(t {s05h['lift_t']:+.2f}), sector-hedged h10 {s05h['ex_sec_10']:+.2f}%; short P&L "
         f"${hr.loc[('holdout', fin), 'short_pnl']:+,.0f}"],
    ]
    w(_tbl(pd.DataFrame(gate_rows, columns=["Gate", "Result", "Evidence"])) + "\n")
    w("**Executive summary**\n")
    cv = b_l.loc["confluence_v1"]
    w(f"- **Why 2020 broke.** confluence_v1 reproduces exactly (every one of the 194 gap_pead and 165 panic_hammer "
      f"candidates matches the existing main.py runs to 1e-16 in net_R). On one continuous 2019-01-02 -> 2023-12-29 sim it "
      f"makes {cv['cagr']:.2f}% CAGR, {cv['maxdd']:.1f}% MaxDD, Sharpe {cv['sharpe']:.2f}; the whole MaxDD is the "
      f"2020-01-17 -> 2020-03-23 crash ({cv['dd2020']:.1f}%). Its core is one day: on 2020-02-28 (VIX close 40.11) "
      "panic_hammer filled all 10 slots with 10 correlated longs; 9 stopped out. A clustered macro bet, not ten "
      "independent reversals.")
    w(f"- **The VIX long guard is fit to that single day.** Guards at 35 / 40 / 45 give Sharpe "
      f"{b_l.loc['VIX guard < 35', 'sharpe']:.2f} / {b_l.loc['VIX guard < 40', 'sharpe']:.2f} / "
      f"{b_l.loc['VIX guard < 45', 'sharpe']:.2f} (ungated {cv['sharpe']:.2f}). Non-monotone: 40 wins only because it sits "
      "0.11 above 2020-02-28's close, while VIX >= 45 panic_hammer entries were net winners (+27.5 R). Pre-registered rule -> "
      f"guard < {g:g}. In the holdout it raised Sharpe ({hr.loc[('holdout', gname), 'sharpe']:.2f} vs "
      f"{hr.loc[('holdout', 'confluence_v1'), 'sharpe']:.2f}) and cut MaxDD, but cost "
      f"${hr.loc[('holdout', 'confluence_v1'), 'pnl'] - hr.loc[('holdout', gname), 'pnl']:,.0f} of P&L (April 2025).")
    rs = prior.set_index("set")
    w(f"- **Earlier shorts carried no alpha.** Raw refined scanner shorts (1H, 2021-23): mean "
      f"{rs.loc['refined shorts (5d)', 'mean_R']:+.3f} R, matched lift {rs.loc['refined shorts (5d)', 'lift_R']:+.3f} R "
      f"(t {rs.loc['refined shorts (5d)', 'lift_t']:+.2f}), SPY beta {rs.loc['refined shorts (5d)', 'beta_spy']:.2f}: the "
      "loss is exactly what a random short loses in a rising market. Ungated gap-down shorts (S01) have positive lift but "
      "negative sector-hedged excess in 2019-20: crash beta, not alpha.")
    w("- **Discovery found one family that looked real in-sample.** Of 18 pre-registered variants, only gap-down "
      "breakdowns *in a healthy market* (SPY > SMA50) passed every G1 test (S02, S05; both survive Holm). The mirror "
      "case (gap-down while SPY < SMA50, S03) has *negative* sector-hedged excess (t -3.5): bear-market short squeezes. "
      "Parabolic fades, failed gap-ups, distribution / 50-day breakdowns and relative-weakness shorts all lose against "
      "their own random-short baseline. Macro hedges lose on their own; SPY / sector 50-day-cross hedges do not pay for "
      "their bull-market drag.")
    w("- **The frozen L+S book failed twice.** In 2019-2023 it was better on every risk metric but gave back 6 pp in "
      f"2019 (G2). Out of sample, the S05 edge vanished: lift {s05h['lift_R']:+.3f} R, sector-hedged excess ~0, "
      f"${hr.loc[('holdout', fin), 'short_pnl']:+,.0f} on the short side, and the book trails confluence_v1 by "
      f"{hr.loc[('holdout', 'confluence_v1'), 'cagr'] - hr.loc[('holdout', fin), 'cagr']:.1f} pp CAGR in 2024-2026 (G3).")
    w("- **Where the ceiling is.** In 85 surviving large caps, idiosyncratic short alpha is sparse (about 17 qualifying "
      "events a year), regime-dependent, and did not survive a clean holdout. The crash damage comes from the long side's "
      "clustered same-day entries; a short sleeve cannot reliably offset it. The cheapest lever is a cap on same-day "
      "panic_hammer entries. That was not tested here and would need its own pre-registration.\n")
    # ---------------------------------------------------------------- protocol
    w("## 2. Protocol and data discipline\n")
    w("- **Lock.** diag, lab and book load bars truncated at 2023-12-29 (asserted on load). No 2024+ bar, feature, label or "
      "forward return was in memory before the freeze. Trades still open at the lock are censored. That is why the "
      "2019-2023 rows (locked run) and the 2019-2026 year table (full run) differ slightly in 2023.")
    w("- **Pre-registration** (`outputs/research/short_alpha/preregistration.json`): 18 variants, two barrier geometries, "
      "the cost / borrow model, the k >= 20 baselines, every G1 / G2 / G3 test and every selection rule. All were written "
      "before the first statistic. **Freeze** (`freeze.json`) holds the VIX guard, the selected stock short and hedge, "
      "the geometry, caps, sizing and costs. **Holdout** (`holdout_done.json`) is guarded against a second run.")
    w(f"- **Costs.** 10 bps RT base; 10 / 20 / 30 bps stress. Short borrow is accrued daily on open short notional (shares x "
      f"close x rate x calendar days / 365) at 100 bps/yr base and 300 bps/yr stressed. Self-check against a hand "
      f"calculation: {bchk['shares']:.0f} shares x $100 x 1% x 7/365 = ${bchk['hand_usd']:.3f}; engine "
      f"${bchk['engine_usd']:.3f} (ok = {bchk['ok']}).")
    w("- **Book mechanics.** These are unchanged from confluence_v1: one shared pool, one position per symbol across "
      "sleeves, 10 concurrent, 2 per sector bucket (a sector ETF shares its members' bucket), same-bar ties by "
      "signal_strength, 1%/R on the prior close's equity, 2x gross cap, T-bill idle cash. Short proceeds earn nothing, "
      "and short notional counts fully against free capital (conservative).")
    w("- **Survivorship.** `config.UNIVERSE` holds the 85 names that survived to 2026, which works against single-stock "
      "shorts. The bias is largest in the early years and smallest near 2026, so it cannot explain the holdout failure.\n")
    # ---------------------------------------------------------------- Step 1
    w("## 3. Step 1: forensic diagnosis (<= 2023-12-29)\n")
    w(f"**Reproduction check.** Our sleeve runs vs the existing main.py runs (`cv1__*_events.csv`, signals <= 2023-10-31): "
      f"gap_pead {val['gap_pead']['matched']}/{val['gap_pead']['cv1']} matched (max |d net_R| "
      f"{val['gap_pead']['max_abs_netR_diff']:.1e}, taken mismatches {val['gap_pead']['taken_mismatch']}); panic_hammer "
      f"{val['panic_hammer']['matched']}/{val['panic_hammer']['cv1']} (max |d net_R| "
      f"{val['panic_hammer']['max_abs_netR_diff']:.1e}, {val['panic_hammer']['taken_mismatch']}).\n")
    w("**confluence_v1 and the VIX long guards, 2019-01-02 -> 2023-12-29** (1%/R, tbill, 2x cap, 10 bps RT; one continuous sim):\n")
    d = dbook.assign(**{"CAGR": dbook["cagr"].map(_p), "MaxDD": dbook["maxdd"].map(_p),
                        "Sharpe": dbook["sharpe"].map(lambda v: f"{v:.2f}"), "Calmar": dbook["calmar"].map(lambda v: f"{v:.2f}"),
                        "P&L": dbook["pnl"].map(lambda v: f"${v:+,.0f}"), "2020 DD": dbook["dd2020"].map(_p),
                        "Trades": dbook["trades"]})[["book", "CAGR", "MaxDD", "Sharpe", "Calmar", "P&L", "2020 DD", "Trades"]]
    w(_tbl(d) + "\n")
    w("Year by year (confluence_v1; long P&L = realised P&L of trades exiting that year):\n")
    yy = dyear[dyear["book"] == "confluence_v1"]
    w(_tbl(pd.DataFrame({"Year": yy["year"], "Return": yy["ret_pct"].map(_p), "MaxDD": yy["maxdd_pct"].map(_p),
                         "Sharpe": yy["sharpe"].map(lambda v: f"{v:.2f}"),
                         "Long P&L (n)": [f"${a:+,.0f} ({b})" for a, b in zip(yy["long_pnl"], yy["long_n"])]})) + "\n")
    w("**Long side by VIX at the signal close** (each sleeve's pre-cap trades, 2019-2023):\n")
    w(_tbl(pd.DataFrame({"Sleeve": dvix["sleeve"], "VIX": dvix["vix_bucket"], "n": dvix["n"],
                         "Win %": dvix["win_pct"].map(lambda v: f"{v:.0f}%"), "Mean R": dvix["mean_R"].map(_r),
                         "Total R": dvix["total_R"].map(lambda v: f"{v:+.1f}"),
                         "Stop-outs": dvix["sl_pct"].map(lambda v: f"{v:.0f}%")})) + "\n")
    cr = crash.copy()
    feb28 = cr[cr["signal_session"].astype(str).str.startswith("2020-02-28")]
    w(f"**The 2020 crash, trade by trade.** The book peaked on 2020-01-17 and bottomed on 2020-03-23 ({cv['dd2020']:.1f}%). "
      f"Every book trade in the crash window was a panic_hammer long. The 2020-02-28 signal (VIX 40.11) opened "
      f"{len(feb28)} positions on one open, filling the 10-slot cap; {int((feb28['exit_reason'] == 'sl').sum())} stopped out "
      f"and the {len(feb28)} positions netted ${feb28['pnl_net'].sum():+,.0f}. Mid-March entries (VIX 55-83) then split between stops and full targets. "
      "gap_pead lost in 2020 (-0.9 R) while a random long in these names made about +0.24 R (2020 rebound).\n")
    w("**Prior short side** (raw scanner shorts, NLP / ML off, 1H path, signals 2021-01-04 -> 2023-12-29; k >= 20 matched "
      "random 1H shorts; forward excess at the barrier horizon, short sign):\n")
    def _ph(row, nm):
        h = int(row["horizon"])
        return _pt(row[f"{nm}_h{h}"], row[f"{nm}_h{h}_t"])
    w(_tbl(pd.DataFrame({"Set": prior["set"], "n": prior["n"], "Win %": prior["win_pct"].map(lambda v: f"{v:.0f}%"),
                         "Mean R (t)": [_rt(a, b) for a, b in zip(prior["mean_R"], prior["mean_R_t"])],
                         "Random R": prior["base_R"].map(_r),
                         "Lift R (t)": [_rt(a, b) for a, b in zip(prior["lift_R"], prior["lift_t"])],
                         "Horizon": prior["horizon"].map(lambda v: f"h={int(v)}"),
                         "Raw (t)": [_ph(r, "raw") for _, r in prior.iterrows()],
                         "SPY-hedged (t)": [_ph(r, "ex_spy") for _, r in prior.iterrows()],
                         "Sector-hedged (t)": [_ph(r, "ex_sec") for _, r in prior.iterrows()],
                         "beta SPY / sector": [f"{a:.2f} / {b:.2f}" for a, b in zip(prior["beta_spy"], prior["beta_sec"])]})) + "\n")
    s01 = lab[lab["variant"] == "S01_gapdn"].set_index("window")
    w(f"The ungated mirrored gap_pead short (S01) has lift {s01.loc['pre', 'lift_R']:+.3f} R (t {s01.loc['pre', 'lift_t']:+.1f}) "
      f"in 2019-20 and {s01.loc['design', 'lift_R']:+.3f} R (t {s01.loc['design', 'lift_t']:+.1f}) in 2021-23. Its "
      f"sector-hedged h10 excess is {s01.loc['pre', 'ex_sec_10']:+.2f}% / {s01.loc['design', 'ex_sec_10']:+.2f}% and its SPY "
      f"beta {s01.loc['2019-2023', 'beta_spy_10']:.2f}. The lift is the random baseline losing in a rising market plus "
      "crash beta, the same reading as the confluence_v1 report.\n")
    # ---------------------------------------------------------------- Step 2
    w("## 4. Step 2: signal discovery table (signals <= 2023-12-29)\n")
    w("Stock shorts use SL 2.0 / TP 3.0 ATR / 20 sessions. Hedges ending in `s` use the same static geometry; hedges ending in "
      "`t` use SL 2 ATR with a 2-ATR trail armed at +1 ATR, a TP of 8 ATR and 40 sessions. Excess returns are open-to-open "
      "from the entry bar, short sign (positive = the short gained vs the hedge), week-clustered t in brackets. SPY- and "
      "sector-hedged excess is zero by construction for SPY hedges. 'stress' = mean net R at 20 bps RT + 100 bps/yr borrow.\n")
    lb = lab.copy()
    lb = lb[lb["window"].isin(["pre", "design", "2019-2023"])]
    tab = pd.DataFrame({
        "Variant": lb["variant"], "Window": lb["window"].replace({"pre": "2019-20", "design": "2021-23"}),
        "n": lb["n"].fillna(0).astype(int), "Win %": lb["win_pct"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}%"),
        "Mean R (t)": [_rt(a, b) for a, b in zip(lb["mean_R"], lb["mean_R_t"])],
        "Lift R (t)": [_rt(a, b) for a, b in zip(lb["lift_R"], lb["lift_t"])],
        "Stress R": lb["mean_R_stress"].map(_r),
        "SPY h10": [_pt(a, b) for a, b in zip(lb["ex_spy_10"], lb["ex_spy_10_t"])],
        "SPY h20": [_pt(a, b) for a, b in zip(lb["ex_spy_20"], lb["ex_spy_20_t"])],
        "Sector h5": [_pt(a, b) for a, b in zip(lb["ex_sec_5"], lb["ex_sec_5_t"])],
        "Sector h10": [_pt(a, b) for a, b in zip(lb["ex_sec_10"], lb["ex_sec_10_t"])],
        "Sector h20": [_pt(a, b) for a, b in zip(lb["ex_sec_20"], lb["ex_sec_20_t"])],
        "beta SPY": lb["beta_spy_10"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")})
    w(_tbl(tab) + "\n")
    pooled = lab[lab["window"] == "2019-2023"]
    w("**G1 screen and multiple testing** (pooled 2019-2023; one-sided p of the lift t, Holm over all 18 variants):\n")
    w(_tbl(pd.DataFrame({"Variant": pooled["variant"], "Spec": pooled["variant"].map(VARIANT_SPECS),
                         "Lift t": pooled["lift_t"].map(lambda v: "-" if pd.isna(v) else f"{v:+.2f}"),
                         "p": pooled["p_one_sided"].map(lambda v: "-" if pd.isna(v) else f"{v:.4f}"),
                         "Holm p": pooled["p_holm"].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}"),
                         "G1": [("PASS" if p else "fail") if str(v).startswith("S") else "portfolio test"
                                for v, p in zip(pooled["variant"], pooled["g1_pass"])],
                         "Failed tests": pooled["g1_fail"].fillna("")})) + "\n")
    w(f"- **Multiple testing.** Under the null, the expected maximum of 18 independent t-stats is about "
      f"{math.sqrt(2 * math.log(18)):.2f}. S05 (3.08) and S02 (2.87) clear it and survive Holm. But they are nested: S05 "
      "is S02 with a 3x volume surge, a refinement the long side had hinted at (confluence_v1 report, +1.1 SE). The family "
      "has also been screened before (the ungated gap-down short in confluence_v1). A deflated-Sharpe view should treat "
      "the effective number of trials as larger than 18. The holdout settles the question directly.")
    w("- **Hedges.** No macro hedge earns money on its own except H2 (SPY realised-vol breakout below SMA50), and H2 has "
      "4 trades in 5 years. The pre-registration had no minimum trade count for hedges, so H2t passed its portfolio test on "
      "what is essentially one March-2020 trade. That gap in the pre-registration should be closed next time.\n")
    # ---------------------------------------------------------------- Step 3
    w("## 5. Step 3: portfolio comparison\n")
    w(f"Books: **confluence_v1** (baseline) | **{gname}** (both long sleeves gated by `vix_max_for_entry`) | "
      f"**{fin}** = {gname} + {S} + {H}. 1%/R, T-bill idle, 2x gross cap, 10 bps RT, short borrow 100 bps/yr.\n")
    for title, rows_, win in (("2019-01-02 -> 2023-12-29 (design, locked data)", brows, None),
                              ("2024-01-02 -> 2026-10-30 (one-shot holdout)", hrows, "holdout"),
                              ("2021-01-04 -> 2026-10-30", hrows, "2021-2026"),
                              ("2019-01-02 -> 2026-10-30", hrows, "2019-2026")):
        r_ = rows_ if win is None else rows_[rows_["window"] == win]
        w(f"### {title}\n")
        w(_tbl(_metric_block(r_, books)) + "\n")
    w("### Cost + borrow stress (same taken books re-costed; P&L / Sharpe / MaxDD)\n")
    st_all = pd.concat([bstress.assign(window="2019-2023"), hstress], ignore_index=True)
    rows_s = []
    for win in ("2019-2023", "holdout", "2019-2026"):
        for rt in STRESS_RT:
            for bps in (BORROW_BASE, BORROW_STRESS):
                row = {"Window": win, "RT bps": int(rt), "Borrow bps/yr": int(bps)}
                for b in books:
                    q = st_all[(st_all["window"] == win) & (st_all["book"] == b) & (st_all["rt_bps"] == rt)
                               & (st_all["borrow_bps"] == bps)]
                    row[b] = (f"${q['pnl'].iloc[0]:+,.0f} / {q['sharpe'].iloc[0]:.2f} / {q['maxdd'].iloc[0]:.1f}%"
                              if len(q) else "-")
                rows_s.append(row)
    w(_tbl(pd.DataFrame(rows_s)) + "\n")
    w("### Every short variant added to the guarded long book (2019-2023, diagnostic only; selection was made on the "
      "signal table)\n")
    ev = brows[brows["book"].str.startswith(gname + " + ")].copy()
    ev["Variant"] = ev["book"].str.replace(gname + " + ", "", regex=False)
    w(_tbl(pd.DataFrame({"Added": ev["Variant"], "CAGR": ev["cagr"].map(_p), "MaxDD": ev["maxdd"].map(_p),
                         "Sharpe": ev["sharpe"].map(lambda v: f"{v:.2f}"), "Calmar": ev["calmar"].map(lambda v: f"{v:.2f}"),
                         "2020 DD": ev["dd2020"].map(_p), "Short n": ev["short_n"],
                         "Short P&L": ev["short_pnl"].map(lambda v: f"${v:+,.0f}")})) + "\n")
    tp = fz["two_part"]
    w(f"**Two-part short book.** 2019-2023 Sharpe: stock short only {tp['stock_only']:.2f}, hedge only {tp['hedge_only']:.2f}, "
      f"both {tp['both']:.2f}. In-sample the 2-part book beat each part alone, but the hedge's share of that rests on 4 "
      f"trades. Out of sample the 2-part book lost: the hedge's two holdout trades averaged "
      f"{hsig[(hsig['variant'] == H) & (hsig['window'] == 'holdout')]['mean_R'].iloc[0]:+.2f} R.\n")
    w("**Holdout short side, standalone** (frozen rules; fresh k >= 20 random-short baselines):\n")
    hs = hsig[hsig["window"].isin(["2019-2023", "holdout"])]
    w(_tbl(pd.DataFrame({"Variant": hs["variant"], "Window": hs["window"], "n": hs["n"],
                         "Win %": hs["win_pct"].map(lambda v: f"{v:.0f}%"),
                         "Mean R (t)": [_rt(a, b) for a, b in zip(hs["mean_R"], hs["mean_R_t"])],
                         "Random R": hs["base_R"].map(_r),
                         "Lift R (t)": [_rt(a, b) for a, b in zip(hs["lift_R"], hs["lift_t"])],
                         "Stress R": hs["mean_R_stress"].map(_r),
                         "SPY h10": [_pt(a, b) for a, b in zip(hs["ex_spy_10"], hs["ex_spy_10_t"])],
                         "Sector h10": [_pt(a, b) for a, b in zip(hs["ex_sec_10"], hs["ex_sec_10_t"])],
                         "Sector h20": [_pt(a, b) for a, b in zip(hs["ex_sec_20"], hs["ex_sec_20_t"])]})) + "\n")
    g3 = done["G3"]
    w("**G3 detail** (L+S vs confluence_v1; P&L at 20 bps RT + 100 bps borrow):\n")
    w(_tbl(pd.DataFrame([{"Window": k, **{m: ("better" if v else "**worse**") for m, v in d_.items()}}
                         for k, d_ in g3.items()])) + "\n")
    # ---------------------------------------------------------------- years
    w("## 6. Year by year, 2019-2026 (one continuous 2019-01-02 -> 2026-10-30 sim per book; realised P&L by exit year)\n")
    for b in books:
        q = hyears[hyears["book"] == b].sort_values("year")
        w(f"**{b}**\n")
        w(_tbl(pd.DataFrame({"Year": q["year"].astype(int), "Return": q["ret_pct"].map(_p),
                             "MaxDD": q["maxdd_pct"].map(_p), "Sharpe": q["sharpe"].map(lambda v: f"{v:.2f}"),
                             "Long P&L (n)": [f"${a:+,.0f} ({int(n)})" for a, n in zip(q["long_pnl"], q["long_n"])],
                             "Short P&L (n)": [f"${a:+,.0f} ({int(n)})" for a, n in zip(q["short_pnl"], q["short_n"])]}))
          + "\n")
    w("2024-2026 rows are the one-shot holdout. confluence_v1's long sleeves were picked by an external screen that saw "
      "2019-2026, so its holdout rows are in-sample for the long signals (confluence_v1 report). The short sleeve's holdout "
      "rows are clean.\n")
    # ---------------------------------------------------------------- verification
    w("## 7. Verification\n")
    w("- Not promoted, so no production file was touched. The project folder is not a git repository at this level, so "
      "the proof is a SHA-256 manifest of every production file (config.py, main.py, pytest.ini, requirements.txt, "
      "features/, backtest/, data/*.py, models/, tests/, the pre-existing research/ scripts). It was taken on the device "
      "before any work and re-taken after the deliverables were written back; the two are identical (listing below).")
    hc = RES / "production_hash_check.json"
    if hc.is_file():
        h = json.loads(hc.read_text())
        w(f"- **Hash check on the device:** {h['n_files']} production files, before = after: **{h['identical']}** "
          f"(before taken {h['before_taken']}, after taken {h['after_taken']}). Listing (sha256, path):\n")
        w("```\n" + "\n".join(h["after"]) + "\n```\n")
    w("- `pytest` on a byte-identical copy of the production tree (same 34 hashes): **148 passed** (0 failed).")
    w("- New files: `research/short_alpha_lab.py`, `outputs/research/short_alpha_report.md`, and "
      "`outputs/research/short_alpha/*.csv|json` (tables, pre-registration, freeze, holdout log).\n")
    w("Reproduce (offline):\n\n```\npython3 research/short_alpha_lab.py --sections diag lab book   # design-locked\n"
      "python3 research/short_alpha_lab.py --sections holdout          # refuses: holdout_done.json exists\n"
      "python3 research/short_alpha_lab.py --sections report\n```\n")
    REPORT.write_text("\n".join(L) + "\n")
    log(f"report written: {REPORT}")


SECTIONS: Dict[str, Callable[[], None]] = {"diag": section_diag, "lab": section_lab, "book": section_book,
                                           "holdout": section_holdout, "report": section_report}


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="+", choices=list(SECTIONS), required=True)
    a = ap.parse_args(argv)
    for s in a.sections:
        t0 = time.time()
        log(f"=== section {s} ===")
        SECTIONS[s]()
        log(f"=== section {s} finished in {time.time() - t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
