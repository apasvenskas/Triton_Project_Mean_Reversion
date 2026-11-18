"""confluence_v1: validation of the gap_pead + panic_hammer confluence sleeves and their shared-pool book.

    python3 research/confluence_v1.py                 # every section, then the report
    python3 research/confluence_v1.py --sections grid extra --report

Sections (each caches its tables under outputs/research/confluence_v1/):
  runs       main.py runs of the three sleeves from 2019-01-02 (gap_pead, panic_hammer, capitulation_etf)
  baselines  k>=20 matched random entries per symbol x period (1D path, each sleeve's own barrier geometry + costs)
  excess     SPY- and sector-hedged forward excess at h = 5 / 10 / 20 sessions (week-clustered SEs)
  grid       books (each sleeve, gap+panic, gap+panic+capitulation) x risk 1 / 1.5 / 2 %/R x idle tbill / spy_core
             x period; 10 / 20 / 30 bps stress; 20 matched random books per period; refined for reference
  extra      DESIGN-ONLY (signals <= 2023-12-29) extra confluences under the >= 2 SE rule (Sharpe AND lift):
             52w-high proximity, deep downtrend, drift confirmation, short-side breakdown, 1H entry refinement,
             purged-CV logistic gate; NLP coverage of the offline cache
  breadth    Monte Carlo of the book at 85 -> 680 names (systematic / idiosyncratic split, gross-capped sizing)
  dsr        deflated-Sharpe sensitivity to the unknown number of trials behind the external screen

Discipline: nothing here tunes on 2024-2026. The holdout rows are reported once and flagged CONTAMINATED - the two
signals were picked by an external screen that saw 2024-2026.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("LLM_API_KEY", "offline")

import config  # noqa: E402
import main  # noqa: E402
from backtest.portfolio_sim import (PortfolioSimParams, combine_sleeves, restate_costs, scorecard,  # noqa: E402
                                    simulate_portfolio)
from backtest.triple_barrier_engine import (LABELLED_EXITS, SLOT_STRIDE, PortfolioParams, evaluate_events,  # noqa: E402
                                            prepare_path)
from data.alpaca_loader import AlpacaLoader  # noqa: E402
from features.divergence_scanner import compute_daily_context  # noqa: E402
from research.cagr30_diagnostic import cluster_mean_se, forward_returns, md  # noqa: E402

OUT = ROOT / "outputs" / "research"
RES = OUT / "confluence_v1"
REPORT = OUT / "confluence_v1_report.md"
TAG = "cv1"
START, END = "2019-01-02", "2026-10-30"
PERIODS = {"pre": ("2019-01-02", "2020-12-31 23:59"), "design": ("2021-01-04", "2023-12-29 23:59"),
           "holdout": ("2024-01-02", "2026-10-30 23:59"), "full": ("2021-01-04", "2026-10-30 23:59")}
DESIGN_ALL = ("2019-01-02", "2023-12-29 23:59")          # pre + design: the only window the extra tests may use
SLEEVES = ("gap_pead", "panic_hammer", "capitulation_etf")
K_RANDOM = 20                                            # random draws per strategy trade (>= 20 by brief)
MIN_CELL = 60                                            # ... and never fewer than this per symbol x period cell
RISKS = (0.01, 0.015, 0.02)
IDLES = ("tbill", "spy_core")
STRESS_BPS = tuple(config.COST_STRESS_ROUND_TRIP_BPS)
N_RANDOM_BOOKS = 20
N_BOOT = 2000
HORIZONS = (5, 10, 20)
SEED = 20261114
SWING_COLS = ("lt_swing_peak", "swing_high_20", "swing_low_20")

# Pre-registered BEFORE any k>=20 table was computed (see the report's "Promotion criteria" section).
REFINED_SUMMARY = config.SIGNALS_DIR / "before_tbill_summary.json"   # refined, tbill, 1%/R, 2x cap


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------
def save(name: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RES / f"{name}.csv", index=False)
    else:
        (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=_jd))


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load(name: str):
    p = RES / f"{name}.csv"
    if p.is_file():
        return pd.read_csv(p)
    return json.loads((RES / f"{name}.json").read_text())


def week_of(ts) -> np.ndarray:
    t = pd.to_datetime(pd.Series(ts), utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    return t.dt.to_period("W").astype(str).to_numpy()


# --------------------------------------------------------------------------------------
# State: sleeve runs, bars, paths
# --------------------------------------------------------------------------------------
def section_runs(force: bool = False) -> None:
    for sl in SLEEVES:
        if force or not (config.SIGNALS_DIR / f"{TAG}__{sl}_events.csv").is_file():
            rc = main.main(["--offline", "--profile", sl, "--start", START, "--end", END, "--tag", f"{TAG}__{sl}",
                            "--no-portfolio-sim"])
            assert rc in (0, None), f"{sl} run failed"


def labelled(ev: pd.DataFrame) -> pd.DataFrame:
    return ev[ev["exit_reason"].isin(LABELLED_EXITS)].copy()


def taken_of(ev: pd.DataFrame) -> pd.DataFrame:
    return ev[ev["taken"].astype(bool) & ev["exit_reason"].isin(LABELLED_EXITS)].copy()


_STATE = None


def state() -> dict:
    """Sleeve events (main.py runs), daily bars and 1D paths for every symbol + ETF + SPY, the per-symbol daily
    context (ATR at each session) and the eligible random-entry pools."""
    global _STATE
    if _STATE is not None:
        return _STATE
    section_runs()
    cache = RES / "state.pkl"
    if cache.is_file():
        _STATE = pickle.loads(cache.read_bytes())
        return _STATE
    ev = {}
    for sl in SLEEVES:
        e = pd.read_csv(config.SIGNALS_DIR / f"{TAG}__{sl}_events.csv")
        if "signal_strength" not in e.columns:
            e["signal_strength"] = main.sleeve_strength(sl, e)
        for c in ("entry_ts", "exit_ts", "signal_ts"):
            e[c] = pd.to_datetime(e[c], utc=True)
        e["sleeve"] = sl
        ev[sl] = e
    stocks = sorted(config.UNIVERSE)
    etfs = sorted(set(config.UNIVERSE.values()) | set(config.SLEEVE2_ETF_UNIVERSE) | set(config.SLEEVE2_OPTIONAL_ETFS)
                  | {config.MARKET_BENCHMARK})
    d1 = load_daily(stocks + [e for e in etfs if e not in stocks], START)
    paths = {k: prepare_path(v, "1D") for k, v in d1.items()}
    pools = {}
    for sl in SLEEVES:
        p = config.SCANNER_PROFILES[sl]
        syms = config.profile_setting(sl, "universe", stocks)
        fetch_start = (pd.Timestamp(START) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
        core = None if sl in config.SLEEVE2_PROFILES else fetch_start
        vix = main.load_vix_daily(config.VIX_CACHE_FILE) if sl in config.SLEEVE2_PROFILES else None
        feats, cands, elig = main.scan_universe([s for s in syms if s in d1], {}, d1, p, START, END, vix_daily=vix,
                                                daily_core_start=core, require_1h=False)
        pool = []
        for sym, mask in elig.items():
            f = feats[sym]
            ok = mask.reindex(f.index).fillna(False).to_numpy(bool)
            nxt = f["session"].shift(-1)
            sel = ok & nxt.notna().to_numpy()
            if sel.any():
                d = {"symbol": sym, "signal_session": f["session"].to_numpy()[sel], "entry_session": nxt.to_numpy()[sel],
                     "atr_at_signal": f["atr"].to_numpy()[sel], "sector_etf": config.sector_etf_for(sym)}
                for c in SWING_COLS:              # barrier anchors some tp_modes need (Sleeve 2: lt_swing_peak)
                    if c in f.columns:
                        d[c] = f[c].to_numpy()[sel]
                pool.append(pd.DataFrame(d))
        pool = pd.concat(pool, ignore_index=True)
        pool["period"] = pool["signal_session"].map(main.make_period_fn(config.DESIGN_END))
        pools[sl] = pool
        n_main, n_here = len(ev[sl]), len(cands)
        print(f"  {sl}: rescan candidates {n_here} vs main.py {n_main} | random pool {len(pool):,} sessions")
    _STATE = {"ev": ev, "d1": d1, "paths": paths, "pools": pools}
    RES.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(_STATE))
    return _STATE


def load_daily(symbols: List[str], start: str) -> Dict[str, pd.DataFrame]:
    a = main.parse_args(["--offline"])
    loader = AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=a.cache_dir, offline=True,
                          feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT,
                          intraday_minutes=config.INTRADAY_FETCH_MINUTES,
                          alpaca_daily_start=config.ALPACA_DAILY_HISTORY_START)
    fetch_start = (pd.Timestamp(start) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    daily_start = (config.DAILY_HISTORY_START or (pd.Timestamp(start) - pd.Timedelta(
        days=config.WARMUP_CALENDAR_DAYS_DAILY)).strftime("%Y-%m-%d"))
    return loader.get_daily_universe(symbols, min(daily_start, fetch_start), END, refresh=False, warn_short=False)


def sleeve_costs(sl: str):
    return config.profile_setting(sl, "costs", config.COSTS)


def sleeve_barriers(sl: str):
    return config.profile_setting(sl, "barriers", config.BARRIERS)


def label(cands: pd.DataFrame, sl: str, paths=None, costs=None, barriers=None) -> pd.DataFrame:
    st = state()
    c = cands.copy()
    if "direction" not in c.columns:
        c["direction"] = 1
    if "entry_slot" not in c.columns:
        c["entry_slot"] = 0
    out = evaluate_events(c.reset_index(drop=True), paths or st["paths"], barriers or sleeve_barriers(sl),
                          costs or sleeve_costs(sl))
    for k in ("entry_ts", "exit_ts"):
        out[k] = pd.to_datetime(out[k], utc=True)
    return out


# --------------------------------------------------------------------------------------
# Matched random baselines (k >= 20)
# --------------------------------------------------------------------------------------
def draw_random(sl: str, trades: pd.DataFrame, k: int = K_RANDOM, min_cell: int = MIN_CELL, seed: int = SEED,
                direction: int = 1, barriers=None) -> pd.DataFrame:
    """For each symbol x period cell of `trades`: max(min_cell, k * n_trades) random entries from the sleeve's
    eligible pool (same symbol, same period), labelled with the sleeve's barriers and costs."""
    st = state()
    pool = st["pools"][sl]
    rng = np.random.default_rng(seed)
    draws = []
    for (sym, per), g in trades.groupby(["symbol", "period"]):
        cell = pool[(pool["symbol"] == sym) & (pool["period"] == per)]
        if cell.empty:
            continue
        n = max(min_cell, k * len(g))
        draws.append(cell.iloc[rng.integers(0, len(cell), n)])
    if not draws:
        return pd.DataFrame()
    r = pd.concat(draws, ignore_index=True).assign(direction=direction, entry_slot=0)
    return labelled(label(r, sl, barriers=barriers))


def cell_means(rand: pd.DataFrame) -> pd.DataFrame:
    g = rand.groupby(["symbol", "period"])["net_R"]
    return pd.DataFrame({"base_R": g.mean(), "base_n": g.size(), "base_sd": g.std(ddof=1)}).reset_index()


def with_lift(trades: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    t = trades.merge(cells, on=["symbol", "period"], how="left")
    t["lift_R"] = t["net_R"] - t["base_R"]
    return t


def lift_row(t: pd.DataFrame, label_: str) -> dict:
    t = t[t["base_R"].notna()]
    if t.empty:
        return {"set": label_, "n": 0}
    mu, se, n = cluster_mean_se(t["lift_R"], week_of(t["entry_ts"]))
    # baseline estimation noise: var of each trade's cell mean, averaged over trades
    base_se = float(np.sqrt(np.nanmean(t["base_sd"] ** 2 / t["base_n"]) / len(t)))
    se_tot = float(np.sqrt(se ** 2 + base_se ** 2)) if np.isfinite(se) else float("nan")
    return {"set": label_, "n": int(n), "mean_R": float(t["net_R"].mean()), "base_R": float(t["base_R"].mean()),
            "lift_R": mu, "se": se_tot, "t": mu / se_tot if se_tot and np.isfinite(se_tot) else float("nan"),
            "base_draws": int(t.drop_duplicates(["symbol", "period"])["base_n"].sum())}


def section_baselines() -> None:
    st = state()
    rows, all_cells = [], []
    for sl in SLEEVES:
        tk = taken_of(st["ev"][sl])
        rand = draw_random(sl, tk)
        cells = cell_means(rand).assign(sleeve=sl)
        all_cells.append(cells)
        t = with_lift(tk, cells)
        for per in ("pre", "design", "holdout"):
            rows.append({"sleeve": sl, "period": per, **lift_row(t[t["period"] == per], f"{sl}/{per}")})
        rows.append({"sleeve": sl, "period": "full", **lift_row(t[t["period"].isin(["design", "holdout"])], f"{sl}/full")})
        print(f"  {sl}: {len(rand):,} random labelled entries over {len(cells)} cells")
    save("baseline_cells", pd.concat(all_cells, ignore_index=True))
    save("baselines", pd.DataFrame(rows))


def cells_all() -> pd.DataFrame:
    return load("baseline_cells")


# --------------------------------------------------------------------------------------
# Hedged forward excess
# --------------------------------------------------------------------------------------
def excess_table(events: pd.DataFrame, label_: str, direction: int = 1) -> List[dict]:
    st = state()
    etfs = {k: v for k, v in st["paths"].items() if k in set(events["sector_etf"]) | {config.MARKET_BENCHMARK}}
    fr = forward_returns(events.reset_index(drop=True), st["paths"], etfs, horizons=HORIZONS)
    rows = []
    for per in ("pre", "design", "holdout", "full"):
        f = fr[fr["period"].isin(["design", "holdout"])] if per == "full" else fr[fr["period"] == per]
        if f.empty:
            continue
        wk = week_of(f["entry_ts"])
        row = {"set": label_, "period": per, "n": len(f)}
        for h in HORIZONS:
            for nm, x in (("raw", f[f"stk_{h}"]), ("ex_spy", f[f"stk_{h}"] - f[f"spy_{h}"]),
                          ("ex_sector", f[f"stk_{h}"] - f[f"sec_{h}"])):
                mu, se, _ = cluster_mean_se(direction * x.to_numpy(), wk)
                row[f"{nm}_{h}"] = mu
                row[f"{nm}_{h}_t"] = mu / se if se else float("nan")
        rows.append(row)
    return rows


def section_excess() -> None:
    st = state()
    rows = []
    for sl in SLEEVES:
        rows += excess_table(taken_of(st["ev"][sl]), sl)
        rows += excess_table(labelled(st["ev"][sl]), f"{sl} (all candidates)")
    save("excess", pd.DataFrame(rows))


# --------------------------------------------------------------------------------------
# Books + portfolio grid
# --------------------------------------------------------------------------------------
BOOKS = {"gap_pead": ("gap_pead",), "panic_hammer": ("panic_hammer",), "capitulation_etf": ("capitulation_etf",),
         "gap+panic": ("gap_pead", "panic_hammer"), "gap+panic+cap": ("gap_pead", "panic_hammer", "capitulation_etf")}


def book_trades(name: str) -> pd.DataFrame:
    """A single sleeve's book is exactly its main.py taken set; a multi-sleeve book re-applies the one-position-per-
    symbol rule and the confluence_v1 global caps across the union (backtest.portfolio_sim.combine_sleeves)."""
    st = state()
    sl = BOOKS[name]
    if len(sl) == 1:
        return taken_of(st["ev"][sl[0]]).assign(sleeve=sl[0])
    pp = config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio"]
    b = combine_sleeves({s: st["ev"][s] for s in sl}, pp, sector_of=config.cap_group_for)
    return b[b["taken"]].copy()


def period_trades(tk: pd.DataFrame, per: str) -> pd.DataFrame:
    if per == "full":
        return tk[tk["period"].isin(["design", "holdout"])]
    if per == "design_all":
        return tk[tk["period"].isin(["pre", "design"])]
    return tk[tk["period"] == per]


def sim(tk: pd.DataFrame, per: str, risk: float = 0.01, idle: str = "tbill", costs=None, window=None,
        paths=None, clock=None):
    st = state()
    w0, w1 = window or (DESIGN_ALL if per == "design_all" else PERIODS[per])
    sp = dataclasses.replace(config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio_sim"], risk_pct=risk, idle=idle)
    t = period_trades(tk, per)
    if t.empty:
        return None
    paths = paths or st["paths"]
    return simulate_portfolio(t, paths, clock or paths[config.MARKET_BENCHMARK], sp, costs or config.COSTS,
                              start=w0, end=w1)


def card_row(res, clock) -> dict:
    c = scorecard(res, clock)
    e, tr, x = c["equity"], c["trades"], c["exposure"]
    return {"cagr": e["cagr_pct"], "max_dd": e["max_dd_pct"], "sharpe": e["sharpe"], "calmar": e["calmar"],
            "pnl": e["pnl_usd"], "trades": tr["n"], "total_R": tr["total_R"], "mean_R": tr["mean_R"],
            "pf": tr["profit_factor"], "avg_lev": x.get("avg_gross_leverage"), "max_lev": x.get("max_gross_leverage"),
            "spy_cagr": c["benchmark_spy"]["cagr_pct"] if c.get("benchmark_spy") else np.nan}


def section_grid() -> None:
    st = state()
    clock = st["paths"][config.MARKET_BENCHMARK]
    rows, stress, rnd = [], [], []
    books = {n: book_trades(n) for n in BOOKS}
    for name, tk in books.items():
        for risk in RISKS:
            for idle in IDLES:
                for per in PERIODS:
                    r = sim(tk, per, risk, idle)
                    if r is not None:
                        rows.append({"book": name, "risk_pct": 100 * risk, "idle": idle, "period": per,
                                     **card_row(r, clock)})
        if name in ("gap_pead", "gap+panic", "gap+panic+cap"):
            for risk in RISKS:
                for bps in STRESS_BPS:
                    cp = dataclasses.replace(config.COSTS, cost_bps_per_side=bps / 2.0)
                    tk_s = restate_costs(tk, cp)
                    for per in PERIODS:
                        r = sim(tk_s, per, risk, "tbill", costs=cp)
                        if r is not None:
                            stress.append({"book": name, "risk_pct": 100 * risk, "rt_bps": bps, "period": per,
                                           **card_row(r, clock)})
        print(f"  grid: {name} done ({len(tk)} trades)")
    save("grid", pd.DataFrame(rows))
    save("stress", pd.DataFrame(stress))
    # matched random books: every taken trade of gap+panic swapped for a random same-symbol / same-period entry
    tk = books["gap+panic"]
    rand = {sl: draw_random(sl, tk[tk["sleeve"] == sl], k=N_RANDOM_BOOKS, min_cell=N_RANDOM_BOOKS, seed=SEED + 7)
            for sl in ("gap_pead", "panic_hammer")}
    rng = np.random.default_rng(SEED + 11)
    pp = config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio"]
    for b in range(N_RANDOM_BOOKS):
        parts = {}
        for sl in ("gap_pead", "panic_hammer"):
            r_ = rand[sl]
            pick = []
            for (sym, per), g in tk[tk["sleeve"] == sl].groupby(["symbol", "period"]):
                cell = r_[(r_["symbol"] == sym) & (r_["period"] == per)]
                if len(cell):
                    pick.append(cell.iloc[rng.integers(0, len(cell), len(g))])
            if pick:
                p_ = pd.concat(pick, ignore_index=True)
                p_["taken"], p_["signal_strength"] = True, rng.random(len(p_))
                parts[sl] = p_
        book = combine_sleeves(parts, pp, sector_of=config.cap_group_for)
        book = book[book["taken"]]
        for per in PERIODS:
            r = sim(book, per)
            if r is not None:
                rnd.append({"draw": b, "period": per, **card_row(r, clock)})
    save("random_books", pd.DataFrame(rnd))


def refined_reference() -> pd.DataFrame:
    js = json.loads(REFINED_SUMMARY.read_text())
    rows = []
    for per, c in js["portfolio_sim"].items():
        e, tr = c["equity"], c["trades"]
        rows.append({"book": "refined (1H, ML+NLP)", "risk_pct": 1.0, "idle": "tbill", "period": per,
                     "cagr": e["cagr_pct"], "max_dd": e["max_dd_pct"], "sharpe": e["sharpe"], "calmar": e["calmar"],
                     "pnl": e["pnl_usd"], "trades": tr["n"], "total_R": tr["total_R"], "mean_R": tr["mean_R"],
                     "pf": tr["profit_factor"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Design-only extra confluences
# --------------------------------------------------------------------------------------
def paired_book_diff(a: pd.DataFrame, b: pd.DataFrame, col: str = "lift_R", n_boot: int = N_BOOT,
                     seed: int = SEED) -> Tuple[float, float]:
    """mean(a[col]) - mean(b[col]) and its SE under a paired calendar-week bootstrap (both books resampled with the
    same weeks)."""
    wa, wb = week_of(a["entry_ts"]), week_of(b["entry_ts"])
    weeks = np.unique(np.concatenate([wa, wb]))
    ia = {w: np.flatnonzero(wa == w) for w in weeks}
    ib = {w: np.flatnonzero(wb == w) for w in weeks}
    xa, xb = a[col].to_numpy(float), b[col].to_numpy(float)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = weeks[rng.integers(0, len(weeks), len(weeks))]
        sa = np.concatenate([ia[w] for w in pick])
        sb = np.concatenate([ib[w] for w in pick])
        if len(sa) < 5 or len(sb) < 5:
            continue
        diffs.append(xa[sa].mean() - xb[sb].mean())
    return float(np.nanmean(xa) - np.nanmean(xb)), float(np.std(diffs, ddof=1))


def sharpe_diff(res_a, res_b, n_boot: int = N_BOOT, seed: int = SEED) -> Tuple[float, float]:
    ra, rb = res_a.daily_equity.pct_change(), res_b.daily_equity.pct_change()
    df = pd.concat([ra, rb], axis=1, keys=["a", "b"]).dropna()
    wk = pd.to_datetime(df.index).to_period("W").astype(str)
    codes, uniq = pd.factorize(wk)
    groups = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    A, B = df["a"].to_numpy(), df["b"].to_numpy()

    def shp(x):
        s = x.std(ddof=1)
        return x.mean() / s * math.sqrt(252) if s > 0 else 0.0
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(uniq), len(uniq))])
        diffs.append(shp(A[idx]) - shp(B[idx]))
    return float(shp(A) - shp(B)), float(np.std(diffs, ddof=1))


def capped_book(cands: pd.DataFrame, name: str = "x") -> pd.DataFrame:
    """Labelled candidates -> one position per symbol + confluence_v1 caps (filters free slots before capping)."""
    c = labelled(cands).assign(taken=True, cap_blocked=False)
    if c.empty:
        return c
    pp = config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio"]
    if "signal_strength" not in c.columns:
        c["signal_strength"] = 1.0
    b = combine_sleeves({name: c}, pp, sector_of=config.cap_group_for)
    return b[b["taken"]].copy()


def design_only(ev: pd.DataFrame) -> pd.DataFrame:
    return ev[pd.to_datetime(ev["signal_session"]) <= pd.Timestamp(config.DESIGN_END)].copy()


def test_variant(name: str, base_book: pd.DataFrame, alt_book: pd.DataFrame, cells: pd.DataFrame, note: str = "",
                 window=DESIGN_ALL, paths=None, clock=None, costs=None) -> dict:
    st = state()
    paths = paths or st["paths"]
    clock = clock or paths[config.MARKET_BENCHMARK]
    a, b = with_lift(alt_book, cells), with_lift(base_book, cells)
    a, b = a[a["base_R"].notna()], b[b["base_R"].notna()]
    d_lift, se_lift = paired_book_diff(a, b) if len(a) >= 10 else (float("nan"), float("nan"))
    sp = dataclasses.replace(config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio_sim"], risk_pct=0.01)
    ra = simulate_portfolio(alt_book, paths, clock, sp, costs or config.COSTS, start=window[0], end=window[1]) \
        if len(alt_book) else None
    rb = simulate_portfolio(base_book, paths, clock, sp, costs or config.COSTS, start=window[0], end=window[1])
    d_sh, se_sh = sharpe_diff(ra, rb) if ra is not None else (float("nan"), float("nan"))
    ca, cb = (scorecard(ra, clock) if ra is not None else None), scorecard(rb, clock)
    cp20 = dataclasses.replace(costs or config.COSTS, cost_bps_per_side=10.0)
    s20a = restate_costs(alt_book, cp20)["net_R"].sum() if len(alt_book) else float("nan")
    s20b = restate_costs(base_book, cp20)["net_R"].sum()
    passed = bool(np.isfinite(d_lift) and np.isfinite(d_sh) and d_lift >= 2 * se_lift and d_sh >= 2 * se_sh)
    return {"variant": name, "n_alt": len(alt_book), "n_base": len(base_book),
            "mean_R_alt": float(alt_book["net_R"].mean()) if len(alt_book) else float("nan"),
            "mean_R_base": float(base_book["net_R"].mean()),
            "lift_alt": float(a["lift_R"].mean()) if len(a) else float("nan"), "lift_base": float(b["lift_R"].mean()),
            "d_lift": d_lift, "se_lift": se_lift,
            "sharpe_alt": ca["equity"]["sharpe"] if ca else float("nan"), "sharpe_base": cb["equity"]["sharpe"],
            "d_sharpe": d_sh, "se_sharpe": se_sh,
            "cagr_alt": ca["equity"]["cagr_pct"] if ca else float("nan"), "cagr_base": cb["equity"]["cagr_pct"],
            "maxdd_alt": ca["equity"]["max_dd_pct"] if ca else float("nan"), "maxdd_base": cb["equity"]["max_dd_pct"],
            "R20_alt": float(s20a), "R20_base": float(s20b), "passes_2se": passed, "note": note}


def drift_confirm(ev: pd.DataFrame, d1: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Enter at the day+2 open only when the day+1 close (the original entry session) closes above the gap-day
    close. ATR is the one known at the day+1 close."""
    out = []
    for sym, g in ev.groupby("symbol"):
        bars = d1[sym]
        ctx = compute_daily_context(bars, 14, 20)
        idx = pd.DatetimeIndex(bars.index).normalize()
        pos = {d: k for k, d in enumerate(idx)}
        for r in g.itertuples(index=False):
            k1 = pos.get(pd.Timestamp(r.entry_session).normalize())
            if k1 is None or k1 + 1 >= len(idx):
                continue
            if bars["close"].iloc[k1] <= r.signal_close:
                continue
            row = r._asdict()
            row.update(entry_session=idx[k1 + 1], atr_at_signal=float(ctx["atr"].iloc[k1]), entry_slot=0)
            out.append(row)
    c = pd.DataFrame(out)
    keep = [x for x in ev.columns if x in c.columns and x not in (
        "entry_ts", "entry_price", "tp_price", "sl_price", "exit_ts", "exit_price", "exit_reason", "bars_held",
        "sessions_held", "gross_ret", "net_ret", "R", "net_R", "mfe_atr", "mae_atr", "tp_dist_atr", "label",
        "meta_label", "base_taken", "taken", "cap_blocked", "exit_legs")]
    return label(c[keep], "gap_pead")


def short_scan() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """gap_pead mirrored: gap DOWN >= 1.5 ATR, red bar, volume >= 2x; short at the next open. Signals <= 2023 only."""
    st = state()
    p = dataclasses.replace(config.SCANNER_PROFILES["gap_pead"], confluence_side="short", directions=("short",))
    fetch_start = (pd.Timestamp(START) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    syms = [s for s in config.UNIVERSE if s in st["d1"]]
    feats, cands, elig = main.scan_universe(syms, {}, st["d1"], p, START, config.DESIGN_END, daily_core_start=fetch_start,
                                            require_1h=False)
    cands["period"] = cands["signal_session"].map(main.make_period_fn(config.DESIGN_END))
    ev = label(cands, "gap_pead")
    pool = []
    for sym, mask in elig.items():
        f = feats[sym]
        ok = mask.reindex(f.index).fillna(False).to_numpy(bool)
        nxt = f["session"].shift(-1)
        sel = ok & nxt.notna().to_numpy()
        pool.append(pd.DataFrame({"symbol": sym, "signal_session": f["session"].to_numpy()[sel],
                                  "entry_session": nxt.to_numpy()[sel], "atr_at_signal": f["atr"].to_numpy()[sel]}))
    pool = pd.concat(pool, ignore_index=True)
    pool["period"] = pool["signal_session"].map(main.make_period_fn(config.DESIGN_END))
    return ev, pool


def purged_logit_oof(ev: pd.DataFrame, features: List[str], n_folds: int = 5, embargo_days: int = 20) -> pd.Series:
    """Out-of-fold P(net_R > 0) from a standardised L2 logistic regression; time-ordered folds with the training
    events whose [entry, exit] window touches the test fold (+/- embargo) purged."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    e = ev.sort_values("entry_ts").reset_index()
    X = e[features].apply(pd.to_numeric, errors="coerce")
    y = (e["net_R"] > 0).astype(int).to_numpy()
    folds = np.array_split(np.arange(len(e)), n_folds)
    oof = np.full(len(e), np.nan)
    emb = pd.Timedelta(days=embargo_days)
    for te in folds:
        t0, t1 = e["entry_ts"].iloc[te[0]] - emb, e["exit_ts"].iloc[te].max() + emb
        tr = np.setdiff1d(np.arange(len(e)), te)
        tr = tr[(e["exit_ts"].iloc[tr] < t0).to_numpy() | (e["entry_ts"].iloc[tr] > t1).to_numpy()]
        if len(np.unique(y[tr])) < 2:
            continue
        med = X.iloc[tr].median()
        sc = StandardScaler().fit(X.iloc[tr].fillna(med))
        m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X.iloc[tr].fillna(med)), y[tr])
        p_tr = m.predict_proba(sc.transform(X.iloc[tr].fillna(med)))[:, 1]
        p_te = m.predict_proba(sc.transform(X.iloc[te].fillna(med)))[:, 1]
        oof[te] = (p_te >= np.median(p_tr)).astype(float) + p_te / 10.0   # >=1 means "keep"; fraction = prob
    return pd.Series(oof, index=e["index"]).sort_index()


def section_extra() -> None:
    st = state()
    d1 = st["d1"]
    cells = cells_all()
    gp = design_only(labelled(st["ev"]["gap_pead"]))
    base = capped_book(gp)
    cells_g = cells[cells["sleeve"] == "gap_pead"]
    # make sure every design cell has a baseline (filtered books can use names the taken book never traded)
    missing = gp[~gp.set_index(["symbol", "period"]).index.isin(cells_g.set_index(["symbol", "period"]).index)]
    if len(missing):
        cells_g = pd.concat([cells_g, cell_means(draw_random("gap_pead", missing, seed=SEED + 3))
                            .assign(sleeve="gap_pead")], ignore_index=True)
    rows = []
    dd = pd.to_numeric(gp["drawdown_from_peak_252d"], errors="coerce")
    rows.append(test_variant("near 52w high (dd252 >= -5%)", base, capped_book(gp[dd >= -0.05]), cells_g,
                             f"{int((dd >= -0.05).sum())} of {len(gp)} candidates"))
    rows.append(test_variant("exclude deep downtrend (dd252 > -25%)", base, capped_book(gp[dd > -0.25]), cells_g,
                             f"{int((dd > -0.25).sum())} of {len(gp)} candidates"))
    rows.append(test_variant("deep downtrend only (dd252 <= -25%)", base, capped_book(gp[dd <= -0.25]), cells_g,
                             f"{int((dd <= -0.25).sum())} of {len(gp)} candidates"))
    drift = drift_confirm(gp, d1)
    rows.append(test_variant("drift confirmation (day+1 close > gap close, enter day+2)", base, capped_book(drift),
                             cells_g, f"{len(labelled(drift))} of {len(gp)} candidates confirm"))
    # signal-strength concentration (volume surge >= 3x) - a natural stronger-confluence check
    vr = pd.to_numeric(gp["vol_ratio"], errors="coerce")
    rows.append(test_variant("stronger surge (vol_ratio >= 3x)", base, capped_book(gp[vr >= 3.0]), cells_g,
                             f"{int((vr >= 3.0).sum())} of {len(gp)} candidates"))
    # 1H entry refinement: slot 1 (after the first RTH hour) vs slot 0, both on the 1H path, 2020-08 -> 2023
    rows.append(entry_refinement(gp, cells_g))
    # purged-CV logistic gate
    feats = [c for c in ("gap_atr", "vol_ratio", "natr_14", "drawdown_from_peak_252d", "resid_ret_5d", "sector_ret_5d",
                         "rvol_z", "bar_close_pos", "rsi_14", "beta", "mkt_ret_stress", "gap_pct") if c in gp.columns]
    oof = purged_logit_oof(gp, feats)
    keep = oof.reindex(gp.index) >= 1.0
    auc = float("nan")
    try:
        from sklearn.metrics import roc_auc_score
        ok = oof.reindex(gp.index).notna()
        auc = float(roc_auc_score((gp.loc[ok, "net_R"] > 0).astype(int), oof.reindex(gp.index)[ok] % 1.0))
    except Exception:   # noqa: BLE001
        pass
    rows.append(test_variant("logistic gate (purged 5-fold OOF, keep p >= train median)", base,
                             capped_book(gp[keep.fillna(False)]), cells_g,
                             f"OOF AUC {auc:.3f}; features: {', '.join(feats)}"))
    save("extra_tests", pd.DataFrame(rows))
    # short side: lift + sector-hedged excess in BOTH pre and design (holdout never computed)
    sev, spool = short_scan()
    st["pools"]["gap_pead_short"] = spool
    stk = capped_book(sev)
    rand = draw_random("gap_pead_short", stk, direction=-1, barriers=sleeve_barriers("gap_pead"))
    t = with_lift(stk, cell_means(rand))
    srows = []
    for per in ("pre", "design"):
        srows.append({"period": per, **lift_row(t[t["period"] == per], f"short/{per}")})
    ex = pd.DataFrame(excess_table(stk.assign(sector_etf=stk["symbol"].map(config.sector_etf_for)), "gap-down short",
                                   direction=-1))
    save("short_side", pd.DataFrame(srows))
    save("short_side_excess", ex[ex["period"].isin(["pre", "design"])])
    # NLP coverage: how many design confluence events the Phase 2 cache could score
    nlp = config.SIGNALS_DIR / "phase2_nlp_events.csv"
    cov = {}
    if nlp.is_file():
        p2 = pd.read_csv(nlp, usecols=lambda c: c in ("symbol", "signal_session", "signal_ts"))
        key = "signal_session" if "signal_session" in p2.columns else "signal_ts"
        p2d = pd.to_datetime(p2[key], utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()
        keys = set(zip(p2["symbol"], p2d))
        for sl in ("gap_pead", "panic_hammer"):
            e = design_only(labelled(st["ev"][sl]))
            ed = pd.to_datetime(e["signal_session"]).dt.normalize()
            hit = sum(((s, d + pd.Timedelta(days=k)) in keys) for s, d in zip(e["symbol"], ed) for k in (-1, 0, 1))
            cov[sl] = {"design_events": len(e), "cache_hits_within_1d": int(hit)}
    cov["keys"] = {"GEMINI/LLM": bool(config.LLM_API_KEY and config.LLM_API_KEY != "offline"),
                   "FMP": bool(config.FMP_API_KEY)}
    save("nlp_coverage", cov)


def entry_refinement(gp: pd.DataFrame, cells_g: pd.DataFrame) -> dict:
    st = state()
    a = main.parse_args(["--offline"])
    loader = AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=a.cache_dir, offline=True,
                          feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT,
                          intraday_minutes=config.INTRADAY_FETCH_MINUTES)
    syms = sorted(set(gp["symbol"]) | {config.MARKET_BENCHMARK})
    h1 = loader.get_universe(syms, "1H", "2020-07-28", END)
    p1 = {k: prepare_path(v, "1H") for k, v in h1.items()}
    g = gp[pd.to_datetime(gp["signal_session"]) >= pd.Timestamp("2020-08-03")]
    keep = [c for c in g.columns if c not in ("entry_ts", "entry_price", "tp_price", "sl_price", "exit_ts", "exit_price",
                                               "exit_reason", "bars_held", "sessions_held", "gross_ret", "net_ret", "R",
                                               "net_R", "mfe_atr", "mae_atr", "tp_dist_atr", "label", "meta_label",
                                               "base_taken", "taken", "cap_blocked", "exit_legs")]
    s0 = label(g[keep].assign(entry_slot=0), "gap_pead", paths=p1)
    s1 = label(g[keep].assign(entry_slot=1), "gap_pead", paths=p1)
    win = ("2020-08-03", "2023-12-29 23:59")
    return test_variant("1H entry refinement (enter after first RTH hour)", capped_book(s0), capped_book(s1), cells_g,
                        f"1H path both sides; signals 2020-08 -> 2023 ({len(g)} candidates)", window=win,
                        paths=p1, clock=p1[config.MARKET_BENCHMARK])


# --------------------------------------------------------------------------------------
# Breadth projection
# --------------------------------------------------------------------------------------
def weekly_strategy(tk: pd.DataFrame, window) -> Tuple[pd.Series, pd.Series, float]:
    """Weekly strategy-only returns (idle none, 1%/R, no leverage cap) and SPY weekly returns over `window`, plus
    the 95th percentile of gross leverage (bar closes) of that book."""
    st = state()
    clock = st["paths"][config.MARKET_BENCHMARK]
    sp = dataclasses.replace(config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio_sim"], risk_pct=0.01,
                             idle="none", max_gross_leverage=None)
    r = simulate_portfolio(tk, st["paths"], clock, sp, config.COSTS, start=window[0], end=window[1])
    de = r.daily_equity.copy()
    de.index = pd.to_datetime(de.index)
    wk = de.resample("W-FRI").last().pct_change().dropna()
    spy = st["d1"][config.MARKET_BENCHMARK]["close"].copy()
    spy.index = pd.to_datetime(spy.index).tz_localize(None) if getattr(spy.index, "tz", None) else pd.to_datetime(spy.index)
    spw = spy.resample("W-FRI").last().pct_change().reindex(wk.index).fillna(0.0)
    return wk, spw, float(np.quantile(r.gross_lev.to_numpy(), 0.95))


def breadth_mc(wk: pd.Series, spw: pd.Series, gross_p95: float, m: int, risk: float, scenario: str,
               rf_week: float, years: int = 5, n_paths: int = 2000, block: int = 4, seed: int = SEED,
               gross_cap: float = 2.0) -> dict:
    """m independent-universe copies of the observed weekly book: r_w = a + b*spy_w + e_w. The systematic part
    (a + b*spy) is common to every copy (same resampled week); the residual is drawn per copy - independently
    ('independent'), from the same week-of-quarter ('seasonal': earnings-season clustering) or the same week
    ('lockstep': pure leverage). Risk per R is scaled down so that the projected 95th-pct gross <= gross_cap."""
    y, x = wk.to_numpy(), spw.to_numpy()
    b = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    a = y.mean() - b * x.mean()
    e = y - a - b * x
    n = len(y)
    woq = np.asarray(((pd.DatetimeIndex(wk.index).dayofyear - 1) % 91) // 7)
    by_woq = {k: np.flatnonzero(woq == k) for k in np.unique(woq)}
    scale = (risk / 0.01) * min(1.0, gross_cap / (m * (risk / 0.01) * gross_p95))
    util = min(1.0, m * (risk / 0.01) * gross_p95 * 0.5)          # rough idle fraction for the T-bill add-on
    rng = np.random.default_rng(seed + m * 7 + int(risk * 1e4))
    T = years * 52
    nb = int(math.ceil(T / block))
    starts = rng.integers(0, n - block, size=(n_paths, nb))
    w_star = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :T]
    sys_part = m * (a + b * x[w_star])
    if scenario == "lockstep":
        res = m * e[w_star]
    elif scenario == "independent":
        res = e[rng.integers(0, n, size=(n_paths, T, m))].sum(axis=2)
    else:
        res = np.zeros((n_paths, T))
        for k, idx in by_woq.items():
            msk = woq[w_star] == k
            cnt = int(msk.sum())
            if cnt:
                res[msk] = e[idx[rng.integers(0, len(idx), size=(cnt, m))]].sum(axis=1)
    ret = scale * (sys_part + res) + rf_week * (1.0 - util)
    eq = np.cumprod(1.0 + ret, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), eq], axis=1), axis=1)[:, 1:]
    dd = (eq / peak - 1.0).min(axis=1)
    cagr = eq[:, -1] ** (1.0 / years) - 1.0
    shp = ret.mean(axis=1) / ret.std(axis=1, ddof=1) * math.sqrt(52)
    return {"m": m, "names": 85 * m, "risk_pct": 100 * risk, "scenario": scenario, "risk_scale": scale,
            "cagr_med": float(np.median(cagr)), "cagr_p10": float(np.quantile(cagr, 0.10)),
            "sharpe_med": float(np.median(shp)), "maxdd_med": float(np.median(dd)),
            "p_dd_gt_20": float((dd < -0.20).mean()), "p_cagr_ge_20": float((cagr >= 0.20).mean()),
            "p_cagr_ge_30": float((cagr >= 0.30).mean()), "beta_weekly": float(b),
            "resid_share_var": float(np.var(e) / np.var(y))}


def section_breadth() -> None:
    tk = book_trades("gap+panic")
    rows = []
    for base_name, window, per in (("design 2019-2023", DESIGN_ALL, "design_all"),
                                   ("full 2021-2026 (contaminated)", PERIODS["full"], "full")):
        wk, spw, g95 = weekly_strategy(period_trades(tk, per), window)
        rf_week = (1 + 0.025) ** (1 / 52) - 1
        for scen in ("independent", "seasonal", "lockstep"):
            for m in (1, 2, 3, 4, 6, 8):
                for risk in RISKS:
                    rows.append({"base": base_name, "gross_p95_at_1pct": g95,
                                 **breadth_mc(wk, spw, g95, m, risk, scen, rf_week)})
    save("breadth", pd.DataFrame(rows))


# --------------------------------------------------------------------------------------
# Deflated Sharpe sensitivity
# --------------------------------------------------------------------------------------
def dsr(daily_ret: np.ndarray, n_trials: int, sd_trials_annual: float = 0.5) -> dict:
    from scipy.stats import norm
    r = np.asarray(daily_ret, float)
    r = r[np.isfinite(r)]
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    skew = float(((r - r.mean()) ** 3).mean() / r.std(ddof=0) ** 3)
    kurt = float(((r - r.mean()) ** 4).mean() / r.std(ddof=0) ** 4)
    g = 0.5772156649
    sd = sd_trials_annual / math.sqrt(252)
    sr0 = 0.0 if n_trials <= 1 else sd * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * math.e)))
    z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return {"trials": n_trials, "sr_annual": sr * math.sqrt(252), "sr0_annual": sr0 * math.sqrt(252),
            "dsr": float(norm.cdf(z)), "T": T}


def section_dsr() -> None:
    tk = book_trades("gap+panic")
    rows = []
    for nm, per in (("design 2019-2023", "design_all"), ("design 2021-2023", "design"), ("full 2021-2026", "full")):
        r = sim(tk, per)
        d = r.daily_equity.pct_change().dropna().to_numpy()
        for n in (1, 10, 30, 100, 300, 1000):
            for sd in (0.5, 1.0):
                rows.append({"window": nm, "sd_trials_annual": sd, **dsr(d, n, sd)})
    save("dsr", pd.DataFrame(rows))


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def fmt(v, nd=2, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:+.{nd}f}%" if pct else f"{v:+.{nd}f}"


def table(df: pd.DataFrame, cols: List[str], heads: Optional[List[str]] = None, fmts: Optional[Dict[str, str]] = None) -> str:
    heads = heads or cols
    fmts = fmts or {}
    lines = ["| " + " | ".join(heads) + " |",
             "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else ":---" for c in cols) + "|"]
    for r in df[cols].itertuples(index=False):
        cells = []
        for c, v in zip(cols, r):
            f = fmts.get(c)
            if isinstance(v, (float, np.floating)):
                cells.append("-" if not np.isfinite(v) else (f.format(v) if f else f"{v:.2f}"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


GATES_TEXT = """These were fixed before the k>=20 baselines, the grid or any extra test was run.

| Gate | Rule | Why |
|:---|:---|:---|
| G1 holdout vs refined | gap+panic (1%/R, tbill, 2x cap) strictly better than refined on Holdout PnL, PF, Sharpe, Calmar and PnL at 20 bps RT | the swing-v2 gate, unchanged |
| G2 design edge | Design 2021-2023 matched lift_R > 0 at >= 2 SE (k>=20 baselines) **and** Design Sharpe >= refined's Design Sharpe | the only clean in-sample evidence the 1H book can be compared on |
| G3 pre-design robustness | 2019-2020 matched lift_R >= 0 **and** 2019-2020 PnL at 20 bps RT > 0 | an edge that is real should not flip sign in the earlier regime |
| G4 risk target | Full 2021-2026 MaxDD <= 20% **and** Sharpe >= 1.4 at the chosen risk per R | the brief's "20-30% CAGR safely" bar |

Promotion needs G1-G3. G4 decides whether the profile meets the 20-30% target. Any pass stays provisional while the holdout is contaminated."""


def write_report() -> None:
    st = state()
    base = load("baselines")
    exc = load("excess")
    grid = load("grid")
    stress = load("stress")
    rnd = load("random_books")
    extra = load("extra_tests")
    short = load("short_side")
    short_ex = load("short_side_excess")
    nlp = load("nlp_coverage")
    br = load("breadth")
    ds = load("dsr")
    ref = refined_reference()
    refjs = json.loads(REFINED_SUMMARY.read_text())
    cells = cells_all()

    # combined-book lift (each trade against its own sleeve's cells)
    tk = book_trades("gap+panic")
    parts = [with_lift(tk[tk["sleeve"] == sl], cells[cells["sleeve"] == sl].drop(columns="sleeve"))
             for sl in ("gap_pead", "panic_hammer")]
    tkl = pd.concat(parts, ignore_index=True)
    book_lift = {per: lift_row(period_trades(tkl, per), per) for per in ("pre", "design", "holdout", "full")}

    def g(book, per, risk=1.0, idle="tbill"):
        r = grid[(grid["book"] == book) & (grid["period"] == per) & (grid["risk_pct"] == risk) & (grid["idle"] == idle)]
        return r.iloc[0] if len(r) else None

    def s20(book, per, risk=1.0, bps=20.0):
        r = stress[(stress["book"] == book) & (stress["period"] == per) & (stress["risk_pct"] == risk)
                   & (stress["rt_bps"] == bps)]
        return r.iloc[0] if len(r) else None

    rh = refjs["portfolio_sim"]["holdout"]
    ch = g("gap+panic", "holdout")
    g1 = {"Holdout PnL ($)": (rh["equity"]["pnl_usd"], ch["pnl"]), "Holdout PF": (rh["trades"]["profit_factor"], ch["pf"]),
          "Holdout Sharpe": (rh["equity"]["sharpe"], ch["sharpe"]), "Holdout Calmar": (rh["equity"]["calmar"], ch["calmar"]),
          "Holdout PnL at 20 bps RT ($)": (refjs["cost_stress"]["20bps_rt"]["holdout"]["equity"]["pnl_usd"],
                                           s20("gap+panic", "holdout")["pnl"])}
    g1_pass = all(b > a for a, b in g1.values())
    bd, bp = book_lift["design"], book_lift["pre"]
    ref_design_sharpe = refjs["portfolio_sim"]["design"]["equity"]["sharpe"]
    g2_lift = bd["lift_R"] > 0 and bd["lift_R"] >= 2 * bd["se"]
    g2_sh = g("gap+panic", "design")["sharpe"] >= ref_design_sharpe
    g3_lift = bp["lift_R"] >= 0
    g3_pnl = s20("gap+panic", "pre")["pnl"] > 0
    full1 = g("gap+panic", "full")
    g4 = {r: (g("gap+panic", "full", r)["max_dd"] >= -20.0, g("gap+panic", "full", r)["sharpe"] >= 1.4) for r in (1.0, 1.5, 2.0)}
    promoted = g1_pass and g2_lift and g2_sh and g3_lift and g3_pnl

    def yn(b):
        return "pass" if b else "**FAIL**"

    L = []
    A = L.append
    A("# confluence_v1: gap_pead + panic_hammer shared-pool book")
    A("")
    A(f"_Generated by `research/confluence_v1.py` on {pd.Timestamp.today():%Y-%m-%d}. Offline cache: 85 stocks + 12 sector "
      "ETFs + SPY; daily bars 2018-10 -> 2026-10, hourly 2020-07 -> 2026-10._")
    A("")
    A("## Verdict")
    A("")
    A(f"**Not promoted. `ACTIVE_PROFILE` stays `refined`.** The book clears the swing-v2 holdout gate (G1), "
      f"but it fails the design-edge gate (G2) and the 2019-2020 robustness gate (G3). This verdict is provisional "
      f"in one direction only: new data can still reject the book, but the 2024-2026 numbers cannot rescue it.")
    A("")
    A(f"- **The prior screen reproduces.** The shared book at 1%/R (tbill idle, 2x gross cap) makes Full 2021-2026 "
      f"**{full1['cagr']:.2f}% CAGR / {full1['max_dd']:.2f}% MaxDD / Sharpe {full1['sharpe']:.2f}**. The external screen "
      f"reported 14.70% / -12.01% / 1.30. At 2%/R the book makes {g('gap+panic', 'full', 2.0)['cagr']:.2f}% CAGR with a "
      f"{g('gap+panic', 'full', 2.0)['max_dd']:.2f}% MaxDD (screen: 21.62%).")
    A(f"- **Almost all of the evidence comes from the holdout, and the holdout is contaminated.** Against k>=20 matched "
      f"random entries, the combined book's lift is **{bd['lift_R']:+.3f} R (t {bd['t']:.2f}) in Design 2021-2023** and "
      f"**{bp['lift_R']:+.3f} R (t {bp['t']:.2f}) in 2019-2020**, against {book_lift['holdout']['lift_R']:+.3f} R "
      f"(t {book_lift['holdout']['t']:.2f}) in 2024-2026. The two signals were picked by a screen that saw 2024-2026, so "
      "that last figure is the selection, not a test of it.")
    A(f"- **Design Sharpe {g('gap+panic', 'design')['sharpe']:.2f} trails refined ({ref_design_sharpe:.2f}).** Of 20 "
      f"matched random books, {int((rnd[rnd['period'] == 'design']['sharpe'] < g('gap+panic', 'design')['sharpe']).sum())} "
      f"have a lower Design Sharpe; {int((rnd[rnd['period'] == 'pre']['sharpe'] < g('gap+panic', 'pre')['sharpe']).sum())} "
      "have a lower 2019-2020 Sharpe.")
    A("- **No extra confluence passes the >= 2 SE rule** on Design data (signals <= 2023-12-29). The best, a volume "
      "surge >= 3x, reaches about 1.1-1.3 SE. Gaps near the 52-week high are 2.5 SE *worse*. The short side's lift is "
      "sector beta. The logistic gate's OOF AUC is below 0.5, so ML stays off. NLP cannot be scored offline.")
    A("- **More stocks alone will not get to 20-30% safely.** Breadth raises Sharpe, but the 2x gross cap binds at "
      "about 170 names, so CAGR plateaus. On the Design-era edge it plateaus near 12% with about a -25% MaxDD; only "
      "the contaminated full-period edge reaches 25-26% with a MaxDD under 20%. The binding constraint is per-trade edge.")
    A("")
    A("## Promotion criteria (pre-registered)")
    A("")
    A(GATES_TEXT)
    A("")
    A("| Gate | Measured | Result |")
    A("|:---|:---|:---:|")
    A(f"| G1 | " + "; ".join(f"{k}: {a:,.2f} -> {b:,.2f}" for k, (a, b) in g1.items()) + f" | {yn(g1_pass)} |")
    A(f"| G2 lift | Design lift {bd['lift_R']:+.3f} R, SE {bd['se']:.3f} (t {bd['t']:.2f}, n {bd['n']}) | {yn(g2_lift)} |")
    A(f"| G2 Sharpe | Design Sharpe {g('gap+panic', 'design')['sharpe']:.2f} vs refined {ref_design_sharpe:.2f} | {yn(g2_sh)} |")
    A(f"| G3 lift | 2019-2020 lift {bp['lift_R']:+.3f} R (t {bp['t']:.2f}, n {bp['n']}) | {yn(g3_lift)} |")
    A(f"| G3 cost | 2019-2020 PnL at 20 bps RT ${s20('gap+panic', 'pre')['pnl']:+,.0f} | {yn(g3_pnl)} |")
    for r, (dd_ok, sh_ok) in g4.items():
        row = g("gap+panic", "full", r)
        A(f"| G4 @ {r:g}%/R | Full MaxDD {row['max_dd']:.2f}%, Sharpe {row['sharpe']:.2f}, CAGR {row['cagr']:.2f}% | "
          f"{yn(dd_ok and sh_ok)} |")
    A("")
    A(f"**Verdict: {'PROMOTE (provisional)' if promoted else 'DO NOT PROMOTE - ACTIVE_PROFILE stays refined'}.**")
    A("")
    A("## Data and discipline")
    A("")
    A("- **Periods.** 2019-2020 is a pre-design robustness window (daily bars only). Design is 2021-01-04 -> "
      "2023-12-29. Holdout is 2024-01-02 -> 2026-10-30, reported once. Full is 2021-2026. Every extra-confluence test "
      "uses signals <= 2023-12-29 only.")
    A("- **Holdout contamination.** gap_pead and panic_hammer, and their SL 2.0 / TP 3.0 ATR / 20-day geometry, came "
      "from an external screen over 2019-2026. The holdout is therefore in-sample for the signal choice. Treat its "
      "rows as descriptive.")
    A("- **Survivorship.** The universe is today's 85 large caps (static `config.UNIVERSE`), which is "
      "survivorship-biased. Gap continuation on names that are known to have survived is flattered. `--universe-file` "
      "(point-in-time windows) now exists so this can be rerun on a membership-correct list.")
    A(f"- **Baselines.** Each strategy trade gets max({MIN_CELL}, {K_RANDOM} x trades-in-cell) random entries from the "
      "same symbol and period. The pool is the sleeve's own eligible sessions (price, liquidity and ATR floors). Entries "
      "are labelled on the same 1D path with the same barriers and costs. SEs are week-clustered and include the "
      "baseline's own sampling noise.")
    A("- **Book mechanics.** `combine_sleeves` applies one position per symbol across sleeves. It then applies the "
      "global caps (10 concurrent, 2 per sector bucket), with same-bar ties ranked by `signal_strength`. One capital pool "
      "with causal sizing on the prior close's equity, a 2x gross cap and T-bill or SPY-core idle cash.")
    A("")
    A("## Edge vs matched random entries (k >= 20)")
    A("")
    bl = base.copy()
    bl["lift_t"] = bl["t"]
    A(table(bl, ["sleeve", "period", "n", "mean_R", "base_R", "lift_R", "se", "t", "base_draws"],
            ["Sleeve", "Period", "Trades", "Mean R", "Random R", "Lift R", "SE", "t", "Random draws"],
            {"mean_R": "{:+.3f}", "base_R": "{:+.3f}", "lift_R": "{:+.3f}", "se": "{:.3f}", "t": "{:+.2f}",
             "base_draws": "{:,.0f}"}))
    A("")
    bk = pd.DataFrame([{"period": k, **v} for k, v in book_lift.items()])
    A("Combined gap+panic book (each trade against its own sleeve's cells):")
    A("")
    A(table(bk, ["period", "n", "mean_R", "base_R", "lift_R", "se", "t"],
            ["Period", "Trades", "Mean R", "Random R", "Lift R", "SE", "t"],
            {"mean_R": "{:+.3f}", "base_R": "{:+.3f}", "lift_R": "{:+.3f}", "se": "{:.3f}", "t": "{:+.2f}"}))
    A("")
    A("In 2019-2020 a random long in these names averaged about +0.24 R, because of the 2020 rebound. Both sleeves "
      "fall short of that. capitulation_etf has 6 + 12 trades and no Design events, so its numbers are anecdotes.")
    A("")
    A("### Hedged forward excess (taken trades, open-to-open from the entry bar)")
    A("")
    ex = exc[~exc["set"].str.contains("all candidates") & (exc["set"] != "capitulation_etf")].copy()
    cols = ["set", "period", "n"]
    heads = ["Sleeve", "Period", "n"]
    for h in HORIZONS:
        for nm in ("ex_spy", "ex_sector"):
            ex[f"{nm}_{h}_s"] = [f"{100 * v:+.2f}% ({t:+.1f})" if np.isfinite(v) else "-"
                                 for v, t in zip(ex[f"{nm}_{h}"], ex[f"{nm}_{h}_t"])]
            cols.append(f"{nm}_{h}_s")
            heads.append(f"{'SPY' if nm == 'ex_spy' else 'Sector'}-hedged h={h} (t)")
    A(table(ex, cols, heads))
    A("")
    A("gap_pead's sector-hedged 20-day drift is about +0.5% / +0.9% / +1.5% across 2019-20 / 2021-23 / 2024-26. "
      "None of these is significant on its own; Full reaches t about 2.4, almost all of it from the holdout. "
      "panic_hammer's sector-hedged excess is not significant anywhere except the holdout's h=10 cell (t 5.4). That "
      "cell rests on 21 trades bunched into a few stress weeks, so the week-clustered t is not reliable.")
    A("")
    A("## Risk / CAGR trade-off")
    A("")
    A("tbill idle, 2x gross cap, 10 bps RT base costs:")
    A("")
    rows = []
    for book in ("gap_pead", "panic_hammer", "gap+panic", "gap+panic+cap"):
        for r in RISKS:
            rr = {"book": book, "risk": f"{100 * r:g}%"}
            for per in ("pre", "design", "holdout", "full"):
                x = g(book, per, 100 * r)
                rr[per] = "-" if x is None else f"{x['cagr']:+.1f}% / {x['max_dd']:.1f}% / {x['sharpe']:.2f}"
            rows.append(rr)
    for per in ("design", "holdout", "full"):
        pass
    rt = pd.DataFrame(rows)
    A(table(rt, ["book", "risk", "pre", "design", "holdout", "full"],
            ["Book", "Risk/R", "2019-2020 CAGR / MaxDD / Sharpe", "Design", "Holdout (contaminated)", "Full 2021-2026"]))
    A("")
    rr = ref.set_index("period")
    A(f"Reference: refined (1H, NLP + ML, 1%/R, tbill, 2x cap) makes Design {rr.loc['design', 'cagr']:+.1f}% / "
      f"{rr.loc['design', 'max_dd']:.1f}% / {rr.loc['design', 'sharpe']:.2f}, Holdout {rr.loc['holdout', 'cagr']:+.1f}% / "
      f"{rr.loc['holdout', 'max_dd']:.1f}% / {rr.loc['holdout', 'sharpe']:.2f} and Full {rr.loc['full', 'cagr']:+.1f}% / "
      f"{rr.loc['full', 'max_dd']:.1f}% / {rr.loc['full', 'sharpe']:.2f}.")
    A("")
    A("**SPY-core idle** (idle cash held in SPY, rotated out for signals; 1%/R):")
    A("")
    rows = []
    for book in ("gap_pead", "panic_hammer", "gap+panic", "gap+panic+cap"):
        rr2 = {"book": book}
        for per in ("pre", "design", "holdout", "full"):
            x, y = g(book, per, 1.0, "spy_core"), g(book, per, 1.0, "tbill")
            rr2[per] = "-" if x is None else f"{x['cagr']:+.1f}% / {x['max_dd']:.1f}% / {x['sharpe']:.2f}"
        rows.append(rr2)
    A(table(pd.DataFrame(rows), ["book", "pre", "design", "holdout", "full"],
            ["Book", "2019-2020", "Design", "Holdout", "Full"]))
    A("")
    A("SPY-core adds roughly 4-5 points of CAGR in Full, at the price of a SPY-like drawdown (-24% Design, -38% in "
      "2020) and a lower Sharpe. It is a beta overlay, not a fix for the edge.")
    A("")
    A("**Cost stress** (same taken book, re-costed; PnL $ / Sharpe):")
    A("")
    rows = []
    for book in ("gap_pead", "gap+panic", "gap+panic+cap"):
        for bps in STRESS_BPS:
            rr3 = {"book": book, "bps": f"{bps:g}"}
            for per in ("pre", "design", "holdout", "full"):
                x = s20(book, per, 1.0, bps)
                rr3[per] = "-" if x is None else f"${x['pnl']:+,.0f} / {x['sharpe']:.2f}"
            rows.append(rr3)
    A(table(pd.DataFrame(rows), ["book", "bps", "pre", "design", "holdout", "full"],
            ["Book (1%/R)", "RT bps", "2019-2020", "Design", "Holdout", "Full"]))
    A("")
    A("Every period stays positive at 30 bps, but the 2019-2020 cushion with capitulation_etf is near zero.")
    A("")
    A("**Matched random books** (each gap+panic trade swapped for a random same-symbol, same-period entry; caps and "
      "one-per-symbol re-applied; 20 draws; 1%/R tbill):")
    A("")
    rows = []
    for per in ("pre", "design", "holdout", "full"):
        rp = rnd[rnd["period"] == per]
        x = g("gap+panic", per)
        rows.append({"period": per, "strat_sharpe": x["sharpe"], "rand_mean": rp["sharpe"].mean(),
                     "rand_p95": rp["sharpe"].quantile(0.95), "below": int((rp["sharpe"] < x["sharpe"]).sum()),
                     "strat_cagr": x["cagr"], "rand_cagr": rp["cagr"].mean()})
    A(table(pd.DataFrame(rows), ["period", "strat_sharpe", "rand_mean", "rand_p95", "below", "strat_cagr", "rand_cagr"],
            ["Period", "Strategy Sharpe", "Random mean", "Random p95", "Random books below (of 20)", "Strategy CAGR %",
             "Random CAGR %"], {"below": "{:.0f}", "strat_cagr": "{:+.2f}", "rand_cagr": "{:+.2f}"}))
    A("")
    A("## Extra confluences: Design only, >= 2 SE rule")
    A("")
    A("Base is gap_pead with signals 2019-01-02 -> 2023-12-29 (185 taken). Each variant filters or re-times the "
      "candidates before the one-per-symbol rule and caps are re-applied. The SEs are a paired calendar-week bootstrap "
      "(2,000 draws) of the Sharpe difference and the lift difference. Adoption needs both differences >= 2 SE.")
    A("")
    ext = extra.copy()
    ext["lift"] = [f"{a:+.3f} vs {b:+.3f} (d {d:+.3f}, {d / s:+.1f} SE)" if np.isfinite(d) and s else "-"
                   for a, b, d, s in zip(ext["lift_alt"], ext["lift_base"], ext["d_lift"], ext["se_lift"])]
    ext["shp"] = [f"{a:.2f} vs {b:.2f} (d {d:+.2f}, {d / s:+.1f} SE)" if np.isfinite(d) and s else "-"
                  for a, b, d, s in zip(ext["sharpe_alt"], ext["sharpe_base"], ext["d_sharpe"], ext["se_sharpe"])]
    ext["adopt"] = np.where(ext["passes_2se"], "yes", "no")
    A(table(ext, ["variant", "n_alt", "lift", "shp", "maxdd_alt", "adopt", "note"],
            ["Variant", "Trades", "Lift R alt vs base", "Sharpe alt vs base", "MaxDD alt %", "Adopt", "Note"],
            {"n_alt": "{:.0f}", "maxdd_alt": "{:.1f}"}))
    A("")
    A("- **Trend context.** Gaps near the 52-week high underperform the base by 2.5 SE, the opposite of the "
      "momentum-PEAD prior. Deep-downtrend gaps look better, but there are only 21 of them.")
    A("- **Drift confirmation and a stronger surge** improve both lift and Sharpe, but by only 0.8-1.3 SE. Both are "
      "worth pre-registering for fresh data; neither is adopted.")
    A("- **1H entry refinement** (entering after the first RTH hour, 2020-08 -> 2023) is slightly worse. The first "
      "hour is part of the continuation.")
    A("- **ML.** A purged 5-fold logistic gate has an OOF AUC of 0.43. Per the brief, ML stays off because nothing "
      "passes the design-OOF gate.")
    A("")
    A("**Short-side gap-down breakdown** (signals <= 2023 only; the holdout was never computed):")
    A("")
    A(table(short, ["period", "n", "mean_R", "base_R", "lift_R", "se", "t"],
            ["Period", "Trades", "Mean R", "Random short R", "Lift R", "SE", "t"],
            {"mean_R": "{:+.3f}", "base_R": "{:+.3f}", "lift_R": "{:+.3f}", "se": "{:.3f}", "t": "{:+.2f}"}))
    A("")
    sx = short_ex.set_index("period")
    A("Sector-hedged excess (short-side sign): " + "; ".join(
        f"{per} h=5 {100 * sx.loc[per, 'ex_sector_5']:+.2f}%, h=10 {100 * sx.loc[per, 'ex_sector_10']:+.2f}%, "
        f"h=20 {100 * sx.loc[per, 'ex_sector_20']:+.2f}%" for per in ("pre", "design") if per in sx.index)
          + ". The lift is real in R but not against the sector: random shorts lose in a rising market, and gap-down "
            "names mostly move with their sector. The rule needs a positive ex-sector excess in both windows, so the "
            "short side is **not adopted**.")
    A("")
    A(f"**NLP / news confirmation:** not testable offline. There is no Gemini or FMP key in this environment. The "
      f"Phase 2 cache covers {nlp['gap_pead']['cache_hits_within_1d']} of {nlp['gap_pead']['design_events']} Design "
      f"gap_pead events and {nlp['panic_hammer']['cache_hits_within_1d']} of {nlp['panic_hammer']['design_events']} "
      "panic_hammer events, because it was built from refined's candidates. Scoring the confluence events needs a "
      "keyed run (`main.py --profile gap_pead` with `use_llm` on), then the same >= 2 SE test.")
    A("")
    A("## Do 500+ stocks get to 20-30% CAGR safely?")
    A("")
    A("The model, per gap+panic weekly strategy return (idle none, 1%/R):")
    A("")
    A("- **Decomposition.** Each weekly return splits into `a + b*SPY + e`, a systematic part and a residual.")
    A("- **Breadth.** Adding a universe of the same size gives m copies. The systematic part is shared; each copy's "
      "residual is drawn independently, from the same week-of-quarter (earnings-season clustering), or in lockstep "
      "(pure leverage).")
    A("- **Sizing.** Risk per R is scaled down so the projected 95th-percentile gross stays <= 2x, with caps assumed "
      "to scale with breadth.")
    A("- **Simulation.** Five-year horizons, 2,000 paths, 4-week blocks. A T-bill add-on is applied on idle cash.")
    A("")
    for bname in br["base"].unique():
        t = br[(br["base"] == bname) & (br["risk_pct"] == 1.0)].copy()
        t["cell"] = [f"{100 * c:.0f}% / {100 * d:.0f}% / {s:.2f}" for c, d, s in zip(t["cagr_med"], t["maxdd_med"],
                                                                                      t["sharpe_med"])]
        pv = t.pivot_table(index="scenario", columns="names", values="cell", aggfunc="first").reset_index()
        pv.columns = [str(c) for c in pv.columns]
        A(f"_{bname}: median CAGR / median MaxDD / median Sharpe, 1%/R before scaling. 95th-pct gross at 85 names "
          f"= {t['gross_p95_at_1pct'].iloc[0]:.2f}x_")
        A("")
        A(table(pv, list(pv.columns), ["Residuals"] + [f"{c} names" for c in pv.columns[1:]]))
        A("")
    A("- **Breadth helps Sharpe, not CAGR, once gross is capped.** At 1%/R the 85-name book already reaches about 1.1x "
      "gross at its 95th percentile, so the 2x cap binds at about 170 names. After that, more names mean lower risk "
      "per trade, not more return.")
    A("- **On the Design-era edge (2019-2023), no breadth gets there.** CAGR plateaus around 12%, median MaxDD is "
      "about -25% and Sharpe is at most 0.7.")
    A("- **On the full-period edge, which includes the contaminated holdout,** about 170-255 names give 25-26% CAGR "
      "with a median MaxDD near -13%. Sharpe exceeds 1.4 only if new names' residuals are independent or seasonal; in "
      "lockstep it stays near 1.2.")
    A("- **30% CAGR at <= 20% MaxDD** would need both the optimistic edge and gross above 2x.")
    A("- **Answer.** 500+ names are neither necessary nor sufficient. The deciding unknown is whether the "
      "post-2024 edge is real. A survivorship-free 500-name list matters for *testing* that, because it gives about "
      "6x the trades per year and so cuts the time-to-significance by about 6x. It does not, on its own, produce return.")
    A("")
    A("## Deflated Sharpe: how many trials did the external screen run?")
    A("")
    pv = ds.pivot_table(index=["window", "sd_trials_annual"], columns="trials", values="dsr").reset_index()
    pv.columns = [str(c) for c in pv.columns]
    sr = ds.drop_duplicates("window").set_index("window")["sr_annual"]
    pv["window"] = [f"{w} (SR {sr[w]:.2f})" for w in pv["window"]]
    A(table(pv, list(pv.columns), ["Window", "Trial-SR dispersion (annual)"] + [f"N={c}" for c in pv.columns[2:]],
            {"sd_trials_annual": "{:.1f}"}))
    A("")
    A("The Full-period Sharpe of 1.28 keeps a DSR of about 0.9 only if the screen tried about 10 or fewer comparable "
      "variants, with a trial-Sharpe dispersion of 0.5. The Design-window Sharpe does not survive deflation past a "
      "handful of trials. The screen's trial count is unknown, so the 2024-2026 performance cannot be credited at face "
      "value.")
    A("")
    A("## What would change the verdict")
    A("")
    A("1. **Fresh, untouched data.** Either pull Alpaca daily bars for 2016-2018 (`get_daily_history` caches them as "
      "`*_1D_EXT`; this needs keys), then re-run `--start 2016-01-04` with no changes. Or paper-trade `--profile "
      "confluence_v1` for 6-12 months. Pass condition, fixed now: combined lift_R > 0 at >= 2 SE (k>=20) and 20 bps "
      "PnL > 0.")
    A("2. **A point-in-time 500-name universe** (Norgate, Sharadar or CRSP constituents) via `--universe-file`, with "
      "the same parameters. Expect about 6x the trades, a decisive t-stat within roughly a year of data, and no "
      "survivorship flattering.")
    A("3. **Pre-register the two near-misses** (volume surge >= 3x; day+1 drift confirmation) as the only variants to "
      "evaluate on that fresh data.")
    A("4. **Keep risk at <= 1-1.5%/R** if paper-trading. At 2%/R, 2019-2020 MaxDD reaches -46% (2020 crash plus the "
      "2x cap).")
    A("")
    A("## Reproduce")
    A("")
    A("```bash")
    A("export LLM_API_KEY=offline")
    A("python3 main.py --offline --profile confluence_v1 --start 2019-01-02          # shared-pool book + stress")
    A("python3 main.py --offline --profile confluence_v1 --with-capitulation --start 2019-01-02")
    A("python3 main.py --offline --profile gap_pead --universe-file my_pit_universe.csv --min-dollar-volume 50e6")
    A("python3 research/confluence_v1.py                                             # all sections + this report")
    A("```")
    A("")
    A("Tables live in `outputs/research/confluence_v1/` (baselines, excess, grid, stress, random_books, extra_tests, "
      "short_side, breadth, dsr).")
    REPORT.write_text("\n".join(L) + "\n")
    print(f"wrote {REPORT}")


def main_cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="*", default=["runs", "baselines", "excess", "grid", "extra", "breadth", "dsr"])
    ap.add_argument("--report", action="store_true", help="write the report (default when every section ran)")
    ap.add_argument("--rebuild", action="store_true", help="drop the cached state and re-run the sleeves")
    a = ap.parse_args(argv)
    if a.rebuild:
        (RES / "state.pkl").unlink(missing_ok=True)
        section_runs(force=True)
    fns = {"runs": lambda: section_runs(), "baselines": section_baselines, "excess": section_excess,
           "grid": section_grid, "extra": section_extra, "breadth": section_breadth, "dsr": section_dsr}
    for s in a.sections:
        print(f"== {s}")
        fns[s]()
    if a.report or len(a.sections) == len(fns):
        write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
