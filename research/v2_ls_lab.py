"""v2_ls_lab: pre-registered search for a long + short architecture on top of the confluence_v1 long book.

    python research/v2_ls_lab.py --sections parity       # v1 baseline regression lock (all windows) -> parity.json
    python research/v2_ls_lab.py --sections prereg       # writes outputs/research/preregistration.json (never overwritten)
    python research/v2_ls_lab.py --sections discovery    # <= 2023-12-29 only: G1 / G2 / plateau, then FREEZE
    python research/v2_ls_lab.py --sections holdout      # ONE-SHOT 2024-01-02 -> 2026-10-30 (refuses a second run)
    python research/v2_ls_lab.py --sections report       # writes outputs/research/v2_short_implementation_report.md

Discipline
  * discovery loads bars TRUNCATED at 2023-12-29 (asserted): no 2024+ bar is in memory, so no feature, label, forward
    return or stress state can leak. Trades still open at the lock are censored (barrier sleeves) or marked at the last
    close (notional sleeves).
  * every hypothesis, parameter, neighbour cell, gate and selection rule is in preregistration.json, written before the
    first discovery statistic and never overwritten (the lab refuses to run discovery without it).
  * holdout refuses to run without freeze.json and refuses to run twice (holdout_done.json).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import v2_common as C  # noqa: E402
import config  # noqa: E402
from backtest import ls_book as LB  # noqa: E402
from backtest.portfolio_sim import (BookSimParams, book_metrics, book_sleeve_attribution, book_year_table,  # noqa
                                    restate_costs, simulate_book)
from backtest.triple_barrier_engine import LABELLED_EXITS, evaluate_events  # noqa: E402
from features.ls_overlays import SectorMomParams, pair_R, sector_momentum_monthly  # noqa: E402

OUT = config.RESEARCH_DIR
RES = OUT / "v2_ls"
CACHE = RES / "_cache"
PREREG = OUT / "preregistration.json"
FREEZE = OUT / "freeze.json"
HOLD_DONE = RES / "holdout_done.json"
REPORT = OUT / "v2_short_implementation_report.md"
SEED = 20261121
K_RANDOM, MIN_CELL = 20, 60
HORIZONS = (5, 10, 20)
STRESS_RT = (10.0, 20.0, 30.0)
STRESS_BORROW = (100.0, 300.0)
BULL_DESIGN = (2019, 2021, 2023)
BULL_HOLD = (2024, 2025, 2026)
TOL_PP = 1.0
W_DESIGN = {"2019-2023": (C.START, C.LOCK_END), "2019-20": (C.START, "2020-12-31"), "2021-23": ("2021-01-04", C.LOCK_END)}
W_HOLD = {"2024-2026": (C.HOLD_START, C.FULL_END), "2021-2026": ("2021-01-04", C.FULL_END),
          "2019-2026": (C.START, C.FULL_END)}

# ======================================================================================
# Pre-registered specifications (copied verbatim into preregistration.json)
# ======================================================================================
H1 = {"kind": "ph_pair", "hedge": "sector", "ratio_mode": "beta", "ratio_clip": [0.5, 1.5], "ratio_scale": 1.0}
H2 = {"kind": "beta_overlay", "trend_sma": 100, "trend_ramp": 0.05, "vol_short": 20, "vol_long": 120, "vol_ramp": 1.0,
      "breadth_sma": 50, "breadth_hi": 0.50, "breadth_ramp": 0.30, "h_max": 1.0, "band": 0.01, "max_frac_equity": 1.0}
H3 = {"kind": "etf_fade", "trend_sma": 100, "slope_lookback": 20, "rsi_period": 2, "rsi_min": 90.0, "sl_atr": 1.5,
      "tp_atr": 2.0, "vertical_days": 5, "gap_exit_atr": 1.0, "max_concurrent": 4}
H3_SIM = {"risk_pct_short": 0.005, "max_short_gross": 1.0}
H4 = {"kind": "sector_mom", "lookback": 63, "skip": 5, "k": 3, "notional_per_side": 0.24}

CANDIDATES = {
    "H1_ph_pair": {"class": "hedge", "sleeve": H1, "sim": {}},
    "H2_beta_overlay": {"class": "hedge", "sleeve": H2, "sim": {}},
    "H3_etf_fade": {"class": "alpha", "sleeve": H3, "sim": H3_SIM},
    "H4_sector_mom": {"class": "alpha", "sleeve": H4, "sim": {}},
}


def _nb(base: dict, **kw) -> dict:
    d = dict(base)
    d.update(kw)
    return d


NEIGHBOURS = {
    "H1_ph_pair": {"N1a_ratio_x0.5": _nb(H1, ratio_scale=0.5),
                   "N1b_spy_ratio1": _nb(H1, hedge="spy", ratio_mode="fixed", fixed_ratio=1.0),
                   "N1c_sector_ratio1": _nb(H1, ratio_mode="fixed", fixed_ratio=1.0)},
    "H2_beta_overlay": {"N2a_sma50": _nb(H2, trend_sma=50),
                        "N2b_ramps_x2": _nb(H2, trend_ramp=0.10, vol_ramp=2.0, breadth_ramp=0.60),
                        "N2c_hmax0.5": _nb(H2, h_max=0.5)},
    "H3_etf_fade": {"N3a_rsi85": _nb(H3, rsi_min=85.0), "N3b_rsi95": _nb(H3, rsi_min=95.0),
                    "N3c_sma50": _nb(H3, trend_sma=50), "N3d_sma200": _nb(H3, trend_sma=200),
                    "N3e_sl1.0": _nb(H3, sl_atr=1.0), "N3f_sl2.0": _nb(H3, sl_atr=2.0),
                    "N3g_tp1.5": _nb(H3, tp_atr=1.5), "N3h_tp2.5": _nb(H3, tp_atr=2.5),
                    "N3i_no_gap_exit": _nb(H3, gap_exit_atr=None)},
    "H4_sector_mom": {"N4a_lb126": _nb(H4, lookback=126), "N4b_lb42": _nb(H4, lookback=42),
                      "N4c_k2": _nb(H4, k=2), "N4d_k4": _nb(H4, k=4)},
}

PREREG_DOC = {
    "title": "Project Trident v2 - long + short architecture, pre-registration",
    "note": "Written before any discovery statistic of H1-H4 is computed; never edited afterwards.",
    "data": "offline cache only (85 surviving large caps + SPY + 12 sector ETFs, 1D 2018-10 -> 2026-10, VIX). No API key "
            "visible to this run and the Alpaca / FMP / FRED hosts are unreachable from both execution environments, so "
            "no untouched 2016-2018 window and no point-in-time ex-85 universe can be built here.",
    "windows": {"design": "2019-01-02 -> 2023-12-29, bars truncated at 2023-12-29 (sub-windows 2019-20 and 2021-23)",
                "holdout": "2024-01-02 -> 2026-10-30, evaluated ONCE after freeze.json",
                "also_reported": "2021-01-04 -> 2026-10-30 and 2019-01-02 -> 2026-10-30 (full data), every calendar year"},
    "transparency": "The 85-stock 2024-2026 window was already visible in v1 reports (long signals selected by a screen "
                    "that saw 2019-2026; S05 / H2t shorts and the SEC_bar1 crowding cap were already run on it). The "
                    "designer of this study also has general knowledge of the 2024-2026 market path. Therefore the "
                    "holdout is a one-shot confirmation with plateau, sub-window replication and per-year checks, not a "
                    "pristine out-of-sample test.",
    "long_book": {"L0": "confluence_v1 unchanged (gap_pead + panic_hammer, SL 2.0 / TP 3.0 ATR / 20d, 10 concurrent, "
                        "2 per sector, 1%/R, T-bill idle, 2x gross cap, 10 bps RT)",
                  "L1": "L0 + at most 1 new entry per sector bucket per bar (crowding_cap SEC_bar1)",
                  "primary": "every candidate is added to L0 so the short-side contribution is isolated",
                  "L1_rule": "L1 replaces L0 in the frozen book only if L1 + selected shorts beats L0 + selected shorts "
                             "on 2019-2023 Sharpe, Sortino, Calmar, MaxDD % and P&L AND no calendar year 2019-2023 "
                             "trails by more than 1.0 pp (v1 crowding_cap C3 year rule, design years only)"},
    "excluded_mechanisms": {
        "naked single-stock shorts": "v1 short_alpha_lab exhausted 12 single-stock variants; on the 85 2026 survivors "
                                     "survivorship works against shorts and its size cannot be separated from alpha",
        "cross-sectional single-stock L/S": "both legs are survivors, but survivorship biases long-horizon relative "
                                            "returns toward reversal (laggards that are 2026 mega caps must have "
                                            "recovered), so any reversal / momentum spread on this list is confounded",
        "1H intraday shorts": "1H bars start 2020-07 (no 2019-20 sub-window); v1 1H z-score shorts had zero lift",
    },
    "candidates": {
        "H1_ph_pair": {"class": "hedge structure", "spec": H1,
                       "mechanism": "every panic_hammer long is paired with a short in its sector ETF, notional = "
                                    "clip(rolling 60d sector beta at the signal, 0.5, 1.5) x the long's entry notional; "
                                    "the hedge opens with the long (MOO) and is covered market-on-close on the session "
                                    "the long exits; long barriers unchanged; the pair is gross-capped as one unit",
                       "why": "panic_hammer fires only in market stress (SPY 5d <= -4%); its crash losses (2020-02-28: "
                              "9 of 10 stopped out) are market beta, while its edge claim is the stock's washout "
                              "relative to its sector (v1 sector-hedged h10 excess > 0 in 2019-20, 2021-23)"},
        "H2_beta_overlay": {"class": "hedge structure", "spec": H2,
                            "mechanism": "daily SPY short = h_s x sum(beta_i x long notional_i) of the open longs not "
                                         "pair-hedged, h_s = h_max x mean(trend, vol, breadth scores) from closes <= "
                                         "s-1: trend = ramp(1 - SPY/SMA100, 0 -> 5%), vol = ramp(RV20/RV120, 1 -> 2), "
                                         "breadth = ramp(0.50 - share of the 85 stocks above SMA50, 0 -> 0.30); beta_i = "
                                         "60d SPY beta through s-1, clip [0.25, 2.5]; rebalance at the open when the "
                                         "change exceeds 1% of equity; capped at 1x equity and by the gross cap",
                            "why": "volatility clustering + trend persistence: the market factor's conditional "
                                   "Sharpe is lowest in high-vol downtrends, so hedging the long book's beta there "
                                   "(only) should raise risk-adjusted return; smooth ramps, no single-day cliff, "
                                   "ETF instrument (no survivorship, low borrow)"},
        "H3_etf_fade": {"class": "alpha sleeve", "spec": H3, "sim": H3_SIM,
                        "mechanism": "short SPY / sector ETF at the next open when close < SMA100, SMA100 below its "
                                     "value 20 sessions earlier and Wilder RSI(2) >= 90; SL 1.5 ATR, TP 2.0 ATR, 5 "
                                     "sessions, gap circuit breaker 1.0 ATR (adverse open vs prior close); 0.5%/R; "
                                     "<= 4 concurrent; short gross <= 1x equity",
                        "why": "short-horizon reversal inside a long-horizon downtrend (bear-market rallies fade); "
                               "only active in downtrends, so no bull-year drift drag; asymmetric short geometry with "
                               "squeeze protection"},
        "H4_sector_mom": {"class": "alpha sleeve", "spec": H4,
                          "mechanism": "at each month-end close rank the 12 sector ETFs on close[t-5]/close[t-63]-1; "
                                       "long the top 3 / short the bottom 3 at the next open, 8% of equity each "
                                       "(dollar-neutral, 48% gross); legs held while selected",
                          "why": "industry momentum; both legs are ETFs, so secular drift and survivorship cancel"},
    },
    "neighbours": NEIGHBOURS,
    "costs": "10 bps RT base on every leg (hedges and overlay included); stress 10 / 20 / 30 bps RT x 100 / 300 bps/yr "
             "short borrow accrued daily on open short notional (shares x prior close x rate x calendar days / 365)",
    "accounting": "short proceeds earn nothing; short notional counts against gross leverage and free capital; T-bill "
                  "only on positive free capital; margin T-bill + 1.5% on negative free capital",
    "baselines": "H3: k >= 20 random short entries per trade (>= 60 per symbol x period cell) from the same ETF / period "
                 "eligible pool, same geometry and costs; week-clustered SE incl. baseline noise. H1: k >= 20 random "
                 "long entries per pair from the same stock / period pool, same barriers, hedged with the same rule. "
                 "H2: a constant hedge ratio equal to the dynamic one's 2019-2023 mean (timing null). H4: 200 random "
                 "3-vs-3 sector selections per month (ranking null).",
    "G1_alpha": ["mean net R (H3) / mean monthly gross spread (H4) > 0 in 2019-20 AND 2021-23",
                 "lift vs matched random > 0 in 2019-20 AND 2021-23",
                 "pooled 2019-2023 lift t >= 2.0 and Holm-adjusted one-sided p <= 0.05 over the 2 alpha sleeves",
                 "H3: pooled mean net R at 20 bps RT + 100 bps borrow > 0; n >= 50 pooled and >= 15 per sub-window; "
                 "SPY-hedged h=5 excess (short sign, sector-ETF trades) > 0 in 2019-20 AND 2021-23",
                 "H4: >= 24 months pooled"],
    "G1_hedge": ["added to L0, raises Sharpe AND Calmar AND reduces MaxDD % in 2019-20 AND in 2021-23 (separate sims)",
                 "H1: >= 30 pairs in 2019-2023 and pooled pair mean net R at 20 bps RT + 100 bps borrow > 0",
                 "H2: >= 10 hedge episodes (maximal runs of days with a non-zero overlay) and >= 100 hedged days in "
                 "2019-2023; beats the constant-ratio timing null on 2019-2023 Sharpe AND Calmar"],
    "G2_portfolio": ["L0 + candidate vs L0 on 2019-2023 (locked) at base AND at 20 bps RT + 100 bps borrow: strictly "
                     "higher Sharpe, Sortino, Calmar and P&L; strictly smaller MaxDD % and MaxDD $",
                     "bull years 2019 / 2021 / 2023: return >= L0's - 1.0 pp",
                     "plateau: >= ceil(0.75 x n_neighbours) pre-registered neighbours beat L0 on 2019-2023 Sharpe AND "
                     "Calmar"],
    "selection": {"include": "every candidate passing its G1 class gates AND G2",
                  "combine": "the book with every included candidate must pass G2; otherwise drop, one at a time, the "
                             "candidate whose removal most raises 2019-2023 Calmar, until it passes",
                  "none": "if no candidate is included, trident_v2_ls = L0 + the candidate with the highest 2019-2023 "
                          "Calmar among those passing G2 alone (else the highest 2019-2023 Sharpe), reported as best "
                          "attempt and NOT promoted"},
    "G3_holdout": ["frozen book vs confluence_v1 on 2024-2026, 2021-2026 and 2019-2026 at base AND at 20 bps RT + 100 "
                   "bps borrow: higher Sharpe, Sortino, Calmar, P&L / CAGR and smaller MaxDD % and $",
                   "net P&L > 0 at 30 bps RT + 300 bps borrow in every window",
                   "bull years 2024 / 2025 / 2026: return >= confluence_v1's - 1.0 pp",
                   "short-side diagnostics re-run on 2024-2026 with fresh random baselines (reported, not a gate)"],
    "promotion": "config ACTIVE_PROFILE of version_2 is set to trident_v2_ls only if G1, G2 and G3 all pass",
    "effective_trials": "4 primary candidates (H1-H4) + L1 interaction; neighbours are robustness cells, never "
                        "selectable; Holm over the 2 alpha t-tests; hedge structures need replication in both "
                        "independent design sub-windows",
}


# ======================================================================================
# I/O
# ======================================================================================
def save(name: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RES / f"{name}.csv", index=False)
    else:
        (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=C.jdefault))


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


def script_sha16() -> str:
    return C.file_sha16(Path(__file__))


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


# ======================================================================================
# Context + books
# ======================================================================================
def make_ctx(end: str) -> LB.BookContext:
    d1, vix = C.load_daily(end)
    return LB.BookContext(cfg=config, d1=d1, vix=vix, paths=C.paths_of(d1), start=C.START, end=end,
                          period_fn=C.PERIOD_FN, fetch_start=C.FETCH_START, stocks=C.STOCKS, etfs=C.ETFS)


def spec_of(sleeves: List[dict], long: str = "L0", sim: Optional[dict] = None) -> dict:
    return {"long": {"portfolio": long}, "sleeves": list(sleeves), "sim": dict(sim or {})}


def cand_spec(name: str, sleeve_override: Optional[dict] = None, long: str = "L0") -> dict:
    c = CANDIDATES[name]
    return spec_of([sleeve_override or c["sleeve"]], long, c["sim"])


def combo_spec(names: List[str], long: str = "L0") -> dict:
    sleeves, sim = [], {}
    order = ["H1_ph_pair", "H2_beta_overlay", "H3_etf_fade", "H4_sector_mom"]   # pairs before the overlay
    for n in sorted(names, key=order.index):
        sleeves.append(CANDIDATES[n]["sleeve"])
        sim.update(CANDIDATES[n]["sim"])
    return spec_of(sleeves, long, sim)


def metrics_row(ctx, spec, w0, w1, **kw) -> Tuple[dict, object]:
    res = LB.run_window(ctx, spec, w0, w1, **kw)
    return book_metrics(res), res


# ======================================================================================
# Standalone diagnostics
# ======================================================================================
def lift_stats(t: pd.DataFrame, r_col: str = "net_R") -> dict:
    t = t[t["base_R"].notna()]
    if len(t) < 3:
        return {"n_lift": int(len(t)), "base_R": np.nan, "lift_R": np.nan, "lift_se": np.nan, "lift_t": np.nan}
    lift = t[r_col] - t["base_R"]
    mu, se, n = C.cluster_mean_se(lift, C.week_of(t["entry_ts"]))
    base_se = float(np.sqrt(np.nanmean(t["base_sd"] ** 2 / t["base_n"]) / len(t)))
    se_tot = float(np.sqrt(se ** 2 + base_se ** 2)) if np.isfinite(se) else float("nan")
    return {"n_lift": int(n), "base_R": float(t["base_R"].mean()), "lift_R": mu, "lift_se": se_tot,
            "lift_t": mu / se_tot if se_tot and np.isfinite(se_tot) else float("nan")}


def borrow_R(ev: pd.DataFrame, bps: float) -> np.ndarray:
    days = (pd.to_datetime(ev["exit_ts"], utc=True) - pd.to_datetime(ev["entry_ts"], utc=True)).dt.days.clip(lower=0)
    risk = (ev["entry_price"].astype(float) - ev["sl_price"].astype(float)).abs()
    short = (ev["direction"].astype(int) == -1).to_numpy()
    return np.where(short, bps / 1e4 * days.to_numpy() / 365.0 * ev["entry_price"].astype(float) / risk, 0.0)


def stress_R(ev: pd.DataFrame, rt_bps: float = 20.0, borrow_bps: float = 100.0) -> np.ndarray:
    cp = dataclasses.replace(config.COSTS, cost_bps_per_side=rt_bps / 2.0)
    return restate_costs(ev, cp)["net_R"].to_numpy(float) - borrow_R(ev, borrow_bps)


def eligible_pool(feats: dict, elig: dict, symbols) -> pd.DataFrame:
    parts = []
    for sym in symbols:
        if sym not in feats:
            continue
        f, m = feats[sym], elig[sym].reindex(feats[sym].index).fillna(False).to_numpy(bool)
        nxt = f["session"].shift(-1)
        sel = m & nxt.notna().to_numpy()
        parts.append(pd.DataFrame({"symbol": sym, "signal_session": pd.DatetimeIndex(f["session"][sel]),
                                   "entry_session": nxt[sel].to_numpy(), "atr_at_signal": f["atr"].to_numpy(float)[sel],
                                   "beta": f["beta"].to_numpy(float)[sel] if "beta" in f else np.nan,
                                   "sector_etf": config.sector_etf_for(sym)}))
    p = pd.concat(parts, ignore_index=True)
    p["period"] = p["signal_session"].map(C.PERIOD_FN)
    return p


def draw_random(pool: pd.DataFrame, tk: pd.DataFrame, paths, barriers, direction: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    draws = []
    for (sym, per), g in tk.groupby(["symbol", "period"]):
        cell = pool[(pool["symbol"] == sym) & (pool["period"] == per)]
        if len(cell):
            draws.append(cell.iloc[rng.integers(0, len(cell), max(MIN_CELL, K_RANDOM * len(g)))])
    if not draws:
        return pd.DataFrame()
    r = pd.concat(draws, ignore_index=True).assign(direction=direction, entry_slot=0)
    out = evaluate_events(r, paths, barriers, config.COSTS)
    out = out[out["exit_reason"].isin(LABELLED_EXITS)].copy()
    for k in ("entry_ts", "exit_ts"):
        out[k] = pd.to_datetime(out[k], utc=True)
    return out


def cells(bank: pd.DataFrame, r_col: str = "net_R") -> pd.DataFrame:
    return bank.groupby(["symbol", "period"])[r_col].agg(base_R="mean", base_n="size", base_sd="std").reset_index()


def windows_of(df: pd.DataFrame, end_is_hold: bool) -> List[Tuple[str, tuple]]:
    if end_is_hold:
        return [("2024-2026", ("holdout",))]
    return [("2019-20", ("pre",)), ("2021-23", ("design",)), ("2019-2023", ("pre", "design"))]


def h3_diagnostics(ctx, spec_sleeve: dict, hold: bool = False) -> pd.DataFrame:
    """H3 short signal: mean R, matched-random lift, stress R, SPY-hedged forward excess, beta."""
    ev = LB.fade_events(ctx, spec_sleeve)
    key = ("fade", tuple(sorted((k, str(v)) for k, v in spec_sleeve.items())))
    elig = ctx._cache[key][1]
    tk = ev[ev["taken"].astype(bool) & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
    if hold:
        tk = tk[tk["period"] == "holdout"]
    if tk.empty:
        return pd.DataFrame([{"window": "n/a", "n": 0}])
    feats, _, _ = LB._scan(ctx, ctx.etfs, LB.fade_params(config, spec_sleeve))
    pool = eligible_pool(feats, elig, ctx.etfs)
    bank = draw_random(pool, tk, ctx.paths, LB.fade_barriers(spec_sleeve), -1, SEED + 3)
    cl = cells(bank)
    t = tk.merge(cl, on=["symbol", "period"], how="left")
    t.index = tk.index
    fr = C.fwd_returns(tk.assign(sector_etf=tk["symbol"]), ctx.paths, HORIZONS)
    t = t.join(fr)
    t["net_R_stress"] = stress_R(t)
    rows = []
    for win, pers in windows_of(t, hold):
        s = t[t["period"].isin(pers)]
        if s.empty:
            rows.append({"window": win, "n": 0})
            continue
        wk = C.week_of(s["entry_ts"])
        mu, se, _ = C.cluster_mean_se(s["net_R"], wk)
        row = {"window": win, "n": int(len(s)), "win_pct": 100 * float((s["net_R"] > 0).mean()),
               "mean_R": float(s["net_R"].mean()), "mean_R_t": mu / se if se else np.nan,
               "mean_R_stress": float(s["net_R_stress"].mean()),
               "avg_hold_days": float(((s["exit_ts"] - s["entry_ts"]).dt.total_seconds() / 86400).mean()),
               "exit_mix": json.dumps({k: int(v) for k, v in s["exit_reason"].value_counts().items()})}
        row.update(lift_stats(s))
        sec = s[s["symbol"] != config.MARKET_BENCHMARK]
        wks = C.week_of(sec["entry_ts"]) if len(sec) else np.array([])
        for h in HORIZONS:
            x = -(sec[f"stk_{h}"] - sec[f"spy_{h}"]).to_numpy(float) if len(sec) else np.array([])
            m_, s_, _ = C.cluster_mean_se(x, wks) if len(sec) else (np.nan, np.nan, 0)
            row[f"exspy_{h}"] = 100 * m_ if np.isfinite(m_) else np.nan
            row[f"exspy_{h}_t"] = m_ / s_ if s_ and np.isfinite(s_) else np.nan
            raw = -(s[f"stk_{h}"]).to_numpy(float)
            m2, s2, _ = C.cluster_mean_se(raw, wk)
            row[f"raw_{h}"] = 100 * m2 if np.isfinite(m2) else np.nan
            row[f"raw_{h}_t"] = m2 / s2 if s2 and np.isfinite(s2) else np.nan
        ok = s[["stk_10", "spy_10"]].dropna()
        row["beta_spy_10"] = (float(np.cov(ok["stk_10"], ok["spy_10"])[0, 1] / ok["spy_10"].var())
                              if len(ok) > 5 and ok["spy_10"].var() > 0 else np.nan)
        row["n_sector_etf"] = int(len(sec))
        rows.append(row)
    return pd.DataFrame(rows)


def h1_diagnostics(ctx, spec_sleeve: dict, hold: bool = False) -> pd.DataFrame:
    """H1 pairs: pair net R vs the unhedged long, dispersion and tail, random-pair lift, sector-hedged excess."""
    tk = LB.long_book(ctx, "L0")
    ph = tk[tk["sleeve"] == "panic_hammer"].copy()
    if hold:
        ph = ph[ph["period"] == "holdout"]
    else:
        ph = ph[ph["period"].isin(["pre", "design"])]
    if ph.empty:
        return pd.DataFrame([{"window": "n/a", "n": 0}])
    prim, legs = LB.attach_pair_hedges(ph, ctx.paths, hedge=spec_sleeve["hedge"], ratio_mode=spec_sleeve["ratio_mode"],
                                       ratio_clip=tuple(spec_sleeve.get("ratio_clip", (0.5, 1.5))),
                                       ratio_scale=float(spec_sleeve.get("ratio_scale", 1.0)),
                                       fixed_ratio=float(spec_sleeve.get("fixed_ratio", 1.0)))
    lg = legs.set_index("pair_id")
    prim = prim[prim["pair_id"].isin(lg.index)].copy()
    hg = lg.loc[prim["pair_id"]]
    stop = (prim["entry_price"] - prim["sl_price"]).abs().to_numpy(float)
    days = ((prim["exit_ts"] - prim["entry_ts"]).dt.days).to_numpy(float)
    for nm, rt, bb in (("pair_R", 10.0, 100.0), ("pair_R_stress", 20.0, 100.0)):
        base_r = prim["net_R"].to_numpy(float) if rt == 10.0 else stress_R(prim, rt, 0.0)
        prim[nm] = pair_R(base_r, prim["entry_price"].to_numpy(float), stop, hg["hedge_ratio"].to_numpy(float),
                          hg["gross_ret"].to_numpy(float), days, rt / 1e4, bb)
    # random pairs: random long entries (same stock / period pool) + the same hedge rule
    feats, _, elig = LB._scan(ctx, ctx.stocks, config.SCANNER_PROFILES["panic_hammer"])
    pool = eligible_pool(feats, elig, sorted(prim["symbol"].unique()))
    bank = draw_random(pool, prim, ctx.paths, config.CONFLUENCE_BARRIERS, 1, SEED + 1)
    bank["sleeve"] = "random"
    bprim, blegs = LB.attach_pair_hedges(bank, ctx.paths, hedge=spec_sleeve["hedge"],
                                         ratio_mode=spec_sleeve["ratio_mode"],
                                         ratio_clip=tuple(spec_sleeve.get("ratio_clip", (0.5, 1.5))),
                                         ratio_scale=float(spec_sleeve.get("ratio_scale", 1.0)),
                                         fixed_ratio=float(spec_sleeve.get("fixed_ratio", 1.0)))
    bl = blegs.set_index("pair_id")
    bprim = bprim[bprim["pair_id"].isin(bl.index)].copy()
    bh = bl.loc[bprim["pair_id"]]
    bprim["pair_R"] = pair_R(bprim["net_R"].to_numpy(float), bprim["entry_price"].to_numpy(float),
                             (bprim["entry_price"] - bprim["sl_price"]).abs().to_numpy(float),
                             bh["hedge_ratio"].to_numpy(float), bh["gross_ret"].to_numpy(float),
                             ((bprim["exit_ts"] - bprim["entry_ts"]).dt.days).to_numpy(float), 0.001, 100.0)
    cl = cells(bprim, "pair_R")
    t = prim.merge(cl, on=["symbol", "period"], how="left")
    t.index = prim.index
    fr = C.fwd_returns(prim, ctx.paths, HORIZONS)
    t = t.join(fr)
    rows = []
    for win, pers in windows_of(t, hold):
        s = t[t["period"].isin(pers)]
        if s.empty:
            rows.append({"window": win, "n": 0})
            continue
        wk = C.week_of(s["entry_ts"])
        mu, se, _ = C.cluster_mean_se(s["pair_R"], wk)
        row = {"window": win, "n": int(len(s)), "unhedged_mean_R": float(s["net_R"].mean()),
               "unhedged_sd_R": float(s["net_R"].std()), "unhedged_p05_R": float(s["net_R"].quantile(0.05)),
               "pair_mean_R": float(s["pair_R"].mean()), "pair_mean_R_t": mu / se if se else np.nan,
               "pair_sd_R": float(s["pair_R"].std()), "pair_p05_R": float(s["pair_R"].quantile(0.05)),
               "pair_mean_R_stress": float(s["pair_R_stress"].mean()),
               "pair_win_pct": 100 * float((s["pair_R"] > 0).mean()),
               "avg_hedge_ratio": float(lg.loc[s["pair_id"], "hedge_ratio"].mean())}
        row.update(lift_stats(s, "pair_R"))
        for h in HORIZONS:
            x = (s[f"stk_{h}"] - s[f"sec_{h}"]).to_numpy(float)
            m_, s_, _ = C.cluster_mean_se(x, wk)
            row[f"exsec_{h}"] = 100 * m_ if np.isfinite(m_) else np.nan
            row[f"exsec_{h}_t"] = m_ / s_ if s_ and np.isfinite(s_) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def h2_diagnostics(ctx, spec_sleeve: dict, res) -> dict:
    ov = res.overlay
    on = (ov["shares"] != 0).to_numpy()
    episodes = int(((on[1:] & ~on[:-1]).sum()) + (1 if len(on) and on[0] else 0))
    st = LB.stress(ctx, spec_sleeve)
    spy = ctx.paths[config.MARKET_BENCHMARK]
    o = pd.Series(spy.open, index=spy.sessions)
    out = {"hedged_days": int(on.sum()), "episodes": episodes, "overlay_pnl": float(ov["pnl_usd"].sum()),
           "overlay_cost": float(ov["cost_usd"].sum()), "overlay_borrow": float(ov["borrow_usd"].sum()),
           "mean_h_all_days": float(ov["hedge_ratio"].mean()),
           "mean_hedge_notional_frac": float(res.short_gross.mean())}
    h = st["hedge_ratio"].reindex(o.index).fillna(0.0)
    rows = []
    for lo, hi, lab in ((-0.01, 0.0001, "h=0"), (0.0001, 0.25, "0<h<0.25"), (0.25, 0.5, "0.25-0.5"), (0.5, 1.01, ">=0.5")):
        m = (h > lo) & (h <= hi) if lab != "h=0" else (h <= 0.0001)
        r = {"bucket": lab, "days": int(m.sum())}
        for k in (5, 10, 20):
            fwd = (o.shift(-k) / o - 1.0)[m]
            r[f"spy_fwd_{k}d_pct"] = 100 * float(fwd.mean()) if len(fwd.dropna()) else np.nan
        rows.append(r)
    out["spy_fwd_by_h"] = rows
    return out


def h4_diagnostics(ctx, s: dict, w0: str, w1: str) -> dict:
    sp = SectorMomParams(lookback=int(s["lookback"]), skip=int(s["skip"]), k=int(s["k"]),
                         notional_per_side=float(s["notional_per_side"]))
    mo = sector_momentum_monthly(ctx.d1, ctx.sector_etfs, w0, w1, sp, np.random.default_rng(SEED + 4), 200)
    out = {}
    for win, (a, b) in (("2019-20", (C.START, "2020-12-31")), ("2021-23", ("2021-01-04", C.LOCK_END)),
                        ("2019-2023", (C.START, C.LOCK_END)), ("2024-2026", (C.HOLD_START, C.FULL_END))):
        m = mo[(mo["month_end"] >= pd.Timestamp(a)) & (mo["month_end"] <= pd.Timestamp(b))]
        if len(m) < 3:
            continue
        x, lift = m["spread"].to_numpy(float), (m["spread"] - m["random_spread"]).to_numpy(float)
        out[win] = {"months": int(len(m)), "mean_spread_pct": 100 * float(x.mean()),
                    "t": float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if x.std(ddof=1) > 0 else np.nan,
                    "hit_pct": 100 * float((x > 0).mean()), "random_mean_pct": 100 * float(m["random_spread"].mean()),
                    "lift_pct": 100 * float(lift.mean()),
                    "lift_t": float(lift.mean() / (lift.std(ddof=1) / math.sqrt(len(lift)))) if lift.std(ddof=1) > 0
                    else np.nan}
    return out


def norm_sf(t: float) -> float:
    return 0.5 * math.erfc(t / math.sqrt(2.0)) if np.isfinite(t) else float("nan")


# ======================================================================================
# Sections
# ======================================================================================
def section_prereg() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if PREREG.is_file():
        C.log(f"preregistration.json exists ({json.loads(PREREG.read_text())['written']}) - not overwritten")
        return
    doc = dict(PREREG_DOC, written=stamp(), script_sha16=script_sha16())
    PREREG.write_text(json.dumps(doc, indent=2, default=C.jdefault))
    C.log("preregistration.json written")


def section_parity() -> None:
    """v1 baseline regression lock: every published confluence_v1 number, reproduced by the v2 engine."""
    expect = {  # published in v1 short_alpha_report.md / crowding_cap_report.md (1%/R, tbill, 2x cap, 10 bps RT)
        "2019-2023": dict(cagr=7.38, maxdd=-29.71, maxdd_usd=-34940, sharpe=0.59, calmar=0.25, pnl=42634, trades=258),
        "2024-2026": dict(cagr=23.31, maxdd=-8.93, maxdd_usd=-12910, sharpe=1.77, calmar=2.61, pnl=80760, trades=141),
        "2021-2026": dict(cagr=15.24, maxdd=-12.01, sharpe=1.28, calmar=1.27, pnl=128200, trades=270),
        "2019-2026": dict(cagr=12.79, maxdd=-29.71, sharpe=0.98, sortino=1.56, calmar=0.43, pnl=156365, pf=1.58,
                          trades=402),
        "2019-2026 idle none": dict(cagr=11.14, sharpe=0.87),
    }
    rows = []
    lo = config.V2_BOOK_PROFILES["trident_v2_lo"]
    ctx_l = make_ctx(C.LOCK_END)
    m, res = metrics_row(ctx_l, lo, C.START, C.LOCK_END)
    rows.append(("2019-2023", m))
    ref = pd.read_csv(ROOT / "tests" / "golden" / "cv1_lock_daily.csv")
    daily_diff = float(np.abs(res.daily_equity.to_numpy() - ref["equity"].to_numpy()).max())
    ctx_f = make_ctx(C.FULL_END)
    for w, (a, b) in W_HOLD.items():
        rows.append((w, metrics_row(ctx_f, lo, a, b)[0]))
    rows.append(("2019-2026 idle none", metrics_row(ctx_f, lo, C.START, C.FULL_END, idle="none")[0]))
    out, ok_all = [], True
    for w, m in rows:
        for k, v in expect[w].items():
            got = m[k]
            tol = 0.5 if k in ("pnl", "maxdd_usd") else (0 if k == "trades" else 0.005 + 1e-9)
            ok = abs(round(got, 2) - v) <= tol if k not in ("pnl", "maxdd_usd", "trades") else abs(got - v) <= max(tol, 0.5)
            ok_all &= bool(ok)
            out.append({"window": w, "metric": k, "v1_published": v, "v2": got, "ok": bool(ok)})
    rep = {"rows": out, "all_ok": ok_all, "cv1_lock_daily_max_abs_diff_usd": daily_diff, "run": stamp()}
    save("parity", rep)
    C.log(f"parity vs v1 published: all_ok={ok_all}; daily equity vs cv1_lock_daily max |diff| = {daily_diff:.2e}")


def g2_check(c: dict, b: dict) -> Dict[str, bool]:
    return {"sharpe": c["sharpe"] > b["sharpe"], "sortino": c["sortino"] > b["sortino"],
            "calmar": c["calmar"] > b["calmar"], "pnl": c["pnl"] > b["pnl"], "maxdd": c["maxdd"] > b["maxdd"],
            "maxdd_usd": c["maxdd_usd"] > b["maxdd_usd"]}


def bull_check(yc: pd.DataFrame, yb: pd.DataFrame, years) -> Dict[int, bool]:
    a, b = yc.set_index("year")["ret_pct"], yb.set_index("year")["ret_pct"]
    return {int(y): bool(a.get(y, np.nan) >= b.get(y, np.nan) - TOL_PP) for y in years}


def section_discovery() -> None:
    if not PREREG.is_file():
        raise SystemExit("refusing: preregistration.json missing (run --sections prereg first)")
    if FREEZE.is_file():
        raise SystemExit("refusing: freeze.json exists - discovery already ran and froze the architecture")
    t0 = time.time()
    ctx = make_ctx(C.LOCK_END)
    lo = spec_of([])
    base = {}
    for w, (a, b) in W_DESIGN.items():
        base[w] = metrics_row(ctx, lo, a, b)[0]
    base_st = metrics_row(ctx, lo, C.START, C.LOCK_END, rt_bps=20.0, borrow_bps=100.0)[0]
    base_res = LB.run_window(ctx, lo, C.START, C.LOCK_END)
    base_years = book_year_table(base_res)
    port_rows, g = [], {}
    # ---------------- every candidate: portfolio windows, stress, neighbours ----------------
    for name, c in CANDIDATES.items():
        spec = cand_spec(name)
        r = {}
        for w, (a, b) in W_DESIGN.items():
            r[w] = metrics_row(ctx, spec, a, b)[0]
            port_rows.append({"book": f"L0+{name}", "window": w, **r[w]})
        res = LB.run_window(ctx, spec, C.START, C.LOCK_END)
        yrs = book_year_table(res)
        st = metrics_row(ctx, spec, C.START, C.LOCK_END, rt_bps=20.0, borrow_bps=100.0)[0]
        st30 = metrics_row(ctx, spec, C.START, C.LOCK_END, rt_bps=30.0, borrow_bps=300.0)[0]
        nb_rows = {}
        for nb, nb_s in NEIGHBOURS[name].items():
            nm = metrics_row(ctx, cand_spec(name, nb_s), C.START, C.LOCK_END)[0]
            nb_rows[nb] = {"sharpe": nm["sharpe"], "calmar": nm["calmar"], "cagr": nm["cagr"], "maxdd": nm["maxdd"],
                           "pnl": nm["pnl"], "beats": bool(nm["sharpe"] > base["2019-2023"]["sharpe"]
                                                           and nm["calmar"] > base["2019-2023"]["calmar"])}
            port_rows.append({"book": f"L0+{name}:{nb}", "window": "2019-2023", **nm})
        need = math.ceil(0.75 * len(nb_rows))
        plateau = sum(v["beats"] for v in nb_rows.values()) >= need
        g2_base, g2_st = g2_check(r["2019-2023"], base["2019-2023"]), g2_check(st, base_st)
        bull = bull_check(yrs, base_years, BULL_DESIGN)
        g[name] = {"class": c["class"], "g2_base": g2_base, "g2_stress": g2_st, "bull": bull, "plateau": plateau,
                   "plateau_need": need, "neighbours": nb_rows, "stress_20_100": st, "stress_30_300": st30,
                   "years": yrs.to_dict("records"),
                   "G2": bool(all(g2_base.values()) and all(g2_st.values()) and all(bull.values()) and plateau)}
        sub_ok = {w: bool(r[w]["sharpe"] > base[w]["sharpe"] and r[w]["calmar"] > base[w]["calmar"]
                          and r[w]["maxdd"] > base[w]["maxdd"]) for w in ("2019-20", "2021-23")}
        g[name]["subwindows"] = sub_ok
        if name == "H2_beta_overlay":
            d2 = h2_diagnostics(ctx, c["sleeve"], res)
            hmean = float(res.overlay["hedge_ratio"].mean())
            const = LB.overlay_spec(ctx, c["sleeve"], hedge_ratio=pd.Series(hmean, index=LB.stress(ctx, c["sleeve"]).index))
            nm = book_metrics(LB.run_window(ctx, spec, C.START, C.LOCK_END, overlay_override=const))
            d2["timing_null"] = {"h_const": hmean, "sharpe": nm["sharpe"], "calmar": nm["calmar"], "pnl": nm["pnl"],
                                 "maxdd": nm["maxdd"]}
            port_rows.append({"book": "L0+H2:timing_null_const_h", "window": "2019-2023", **nm})
            g1 = {"subwindows": all(sub_ok.values()), "episodes": d2["episodes"] >= 10,
                  "hedged_days": d2["hedged_days"] >= 100,
                  "beats_timing_null": bool(r["2019-2023"]["sharpe"] > nm["sharpe"]
                                            and r["2019-2023"]["calmar"] > nm["calmar"])}
            g[name]["diag"] = d2
        elif name == "H1_ph_pair":
            d1 = h1_diagnostics(ctx, c["sleeve"])
            save("h1_pairs_design", d1)
            pooled = d1[d1["window"] == "2019-2023"].iloc[0]
            g1 = {"subwindows": all(sub_ok.values()), "n_pairs": int(pooled["n"]) >= 30,
                  "pair_stress_R_pos": bool(pooled["pair_mean_R_stress"] > 0)}
            g[name]["diag"] = d1.to_dict("records")
        elif name == "H3_etf_fade":
            d3 = h3_diagnostics(ctx, c["sleeve"])
            save("h3_signal_design", d3)
            byw = d3.set_index("window")
            g1 = {"meanR_pos_both": bool(byw.loc["2019-20", "mean_R"] > 0 and byw.loc["2021-23", "mean_R"] > 0),
                  "lift_pos_both": bool(byw.loc["2019-20", "lift_R"] > 0 and byw.loc["2021-23", "lift_R"] > 0),
                  "lift_t_ge2": bool(byw.loc["2019-2023", "lift_t"] >= 2.0),
                  "stress_R_pos": bool(byw.loc["2019-2023", "mean_R_stress"] > 0),
                  "n_ok": bool(byw.loc["2019-2023", "n"] >= 50 and byw.loc["2019-20", "n"] >= 15
                               and byw.loc["2021-23", "n"] >= 15),
                  "exspy5_pos_both": bool(byw.loc["2019-20", "exspy_5"] > 0 and byw.loc["2021-23", "exspy_5"] > 0)}
            g[name]["t_primary"] = float(byw.loc["2019-2023", "lift_t"])
            g[name]["diag"] = d3.to_dict("records")
        else:
            d4 = h4_diagnostics(ctx, c["sleeve"], C.START, C.LOCK_END)
            g1 = {"spread_pos_both": bool(d4["2019-20"]["mean_spread_pct"] > 0 and d4["2021-23"]["mean_spread_pct"] > 0),
                  "lift_pos_both": bool(d4["2019-20"]["lift_pct"] > 0 and d4["2021-23"]["lift_pct"] > 0),
                  "lift_t_ge2": bool(d4["2019-2023"]["lift_t"] >= 2.0),
                  "months_ok": bool(d4["2019-2023"]["months"] >= 24)}
            g[name]["t_primary"] = float(d4["2019-2023"]["lift_t"])
            g[name]["diag"] = d4
        g[name]["g1"] = g1
        C.log(f"  {name}: G1 {g1} | G2 base {g2_base} stress {g2_st} bull {bull} plateau {plateau}")
    # Holm over the two alpha sleeves (one-sided p of the pooled lift t)
    alpha = sorted([n for n in g if g[n]["class"] == "alpha"], key=lambda n: norm_sf(g[n]["t_primary"]))
    mm = len(alpha)
    prev = 0.0
    for i, n in enumerate(alpha):
        p = norm_sf(g[n]["t_primary"])
        adj = min(1.0, max(prev, (mm - i) * p))
        prev = adj
        g[n]["holm_p"] = adj
        g[n]["g1"]["holm_p_le_0.05"] = bool(adj <= 0.05)
    for n in g:
        g[n]["G1"] = bool(all(g[n]["g1"].values()))
    # ---------------- selection ----------------
    included = [n for n in CANDIDATES if g[n]["G1"] and g[n]["G2"]]
    sel_log = []

    def g2_of(names):
        sp = combo_spec(names)
        mb = metrics_row(ctx, sp, C.START, C.LOCK_END)[0]
        ms = metrics_row(ctx, sp, C.START, C.LOCK_END, rt_bps=20.0, borrow_bps=100.0)[0]
        yr = book_year_table(LB.run_window(ctx, sp, C.START, C.LOCK_END))
        ok = all(g2_check(mb, base["2019-2023"]).values()) and all(g2_check(ms, base_st).values()) and all(
            bull_check(yr, base_years, BULL_DESIGN).values())
        return ok, mb

    status = "selected"
    if included:
        cur = list(included)
        while cur:
            ok, mb = g2_of(cur)
            sel_log.append({"set": cur[:], "G2": ok, "calmar": mb["calmar"]})
            if ok or len(cur) == 1:
                break
            best = max(cur, key=lambda x: g2_of([y for y in cur if y != x])[1]["calmar"])
            cur = [y for y in cur if y != best]
        if not g2_of(cur)[0]:
            cur = []
        chosen = cur
    else:
        chosen = []
    if not chosen:
        status = "best_attempt_not_promoted"
        passing = [n for n in CANDIDATES if g[n]["G2"]]
        pool = passing or list(CANDIDATES)
        keymet = "calmar" if passing else "sharpe"
        chosen = [max(pool, key=lambda n: next(r for r in port_rows if r["book"] == f"L0+{n}"
                                                and r["window"] == "2019-2023")[keymet])]
        sel_log.append({"best_attempt_from": pool, "by": keymet, "chosen": chosen})
    # ---------------- L1 interaction ----------------
    s0, s1 = combo_spec(chosen, "L0"), combo_spec(chosen, "L1")
    m0, r0 = metrics_row(ctx, s0, C.START, C.LOCK_END)
    m1, r1 = metrics_row(ctx, s1, C.START, C.LOCK_END)
    y0, y1 = book_year_table(r0), book_year_table(r1)
    yr_ok = {int(y): bool(a >= b - TOL_PP) for y, a, b in zip(y1["year"], y1["ret_pct"], y0["ret_pct"])}
    l1_ok = bool(m1["sharpe"] > m0["sharpe"] and m1["sortino"] > m0["sortino"] and m1["calmar"] > m0["calmar"]
                 and m1["maxdd"] > m0["maxdd"] and m1["pnl"] > m0["pnl"] and all(yr_ok.values()))
    l1 = {"L0_plus_selected": m0, "L1_plus_selected": m1, "year_rule": yr_ok, "adopt_L1": l1_ok}
    for nm_, mrow in (("L0+selected", m0), ("L1+selected", m1)):
        port_rows.append({"book": nm_, "window": "2019-2023", **mrow})
    final = combo_spec(chosen, "L1" if l1_ok else "L0")
    freeze = {"frozen": stamp(), "script_sha16": script_sha16(), "prereg_written": json.loads(PREREG.read_text())["written"],
              "status": status, "chosen": chosen, "spec": final, "gates": g, "selection_log": sel_log, "L1": l1,
              "base_L0": base, "base_L0_stress_20_100": base_st, "runtime_sec": round(time.time() - t0, 1)}
    FREEZE.write_text(json.dumps(freeze, indent=2, default=C.jdefault))
    save("design_portfolio_rows", pd.DataFrame(port_rows))
    save("design_base_years", base_years)
    C.log(f"FROZEN: status={status} chosen={chosen} long={'L1' if l1_ok else 'L0'} -> {FREEZE}")


def full_table_rows(ctx_full, ctx_lock, specs: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for book, spec in specs.items():
        for w, (a, b) in [("2019-2023", (C.START, C.LOCK_END))] + list(W_HOLD.items()):
            ctx = ctx_lock if w == "2019-2023" else ctx_full
            m = metrics_row(ctx, spec, a, b)[0]
            mn = metrics_row(ctx, spec, a, b, idle="none")[0]
            rows.append({"book": book, "window": w, **m, "none_cagr": mn["cagr"], "none_sharpe": mn["sharpe"]})
    return pd.DataFrame(rows)


def section_holdout() -> None:
    if not FREEZE.is_file():
        raise SystemExit("refusing: freeze.json missing (run discovery first)")
    if HOLD_DONE.is_file():
        raise SystemExit(f"refusing: the one-shot holdout already ran ({json.loads(HOLD_DONE.read_text())['finished']})")
    fz = json.loads(FREEZE.read_text())
    if fz["script_sha16"] != script_sha16():
        C.log(f"note: script changed since freeze ({fz['script_sha16']} -> {script_sha16()}); the frozen spec is read "
              f"from freeze.json, not from this file")
    started = stamp()
    HOLD_DONE.parent.mkdir(parents=True, exist_ok=True)
    HOLD_DONE.write_text(json.dumps({"started": started, "finished": None, "script_sha16": script_sha16()}))
    spec = fz["spec"]
    lo_v2 = spec_of([], spec["long"]["portfolio"])
    cv1 = spec_of([], "L0")
    ctx_f, ctx_l = make_ctx(C.FULL_END), make_ctx(C.LOCK_END)
    books = {"v1 confluence_v1 (L0)": cv1, "v2 Long-Only": lo_v2, "v2 Long+Short (frozen)": spec}
    tab = full_table_rows(ctx_f, ctx_l, books)
    save("final_table", tab)
    # calendar years (one continuous 2019-2026 run per book)
    yrs = []
    for b, s in books.items():
        y = book_year_table(LB.run_window(ctx_f, s, C.START, C.FULL_END)).assign(book=b)
        yrs.append(y)
    yrs = pd.concat(yrs, ignore_index=True)
    save("final_years", yrs)
    # stress matrix
    st = []
    for b, s in books.items():
        for w, (a, bb) in [("2019-2023", (C.START, C.LOCK_END))] + list(W_HOLD.items()):
            ctx = ctx_l if w == "2019-2023" else ctx_f
            for rt in STRESS_RT:
                for bo in STRESS_BORROW:
                    m = metrics_row(ctx, s, a, bb, rt_bps=rt, borrow_bps=bo)[0]
                    st.append({"book": b, "window": w, "rt_bps": rt, "borrow_bps": bo, "pnl": m["pnl"],
                               "cagr": m["cagr"], "sharpe": m["sharpe"], "calmar": m["calmar"], "maxdd": m["maxdd"],
                               "maxdd_usd": m["maxdd_usd"], "sortino": m["sortino"]})
    st = pd.DataFrame(st)
    save("final_stress", st)
    # attribution of the frozen book
    att = []
    for w, (a, bb) in [("2019-2023", (C.START, C.LOCK_END))] + list(W_HOLD.items()):
        ctx = ctx_l if w == "2019-2023" else ctx_f
        att.append(book_sleeve_attribution(LB.run_window(ctx, spec, a, bb)).assign(window=w))
    save("final_attribution", pd.concat(att, ignore_index=True))
    # G3
    t = tab.set_index(["book", "window"])
    s20 = st.set_index(["book", "window", "rt_bps", "borrow_bps"])
    g3 = {}
    for w in W_HOLD:
        c_, b_ = t.loc[("v2 Long+Short (frozen)", w)], t.loc[("v1 confluence_v1 (L0)", w)]
        cs, bs = s20.loc[("v2 Long+Short (frozen)", w, 20.0, 100.0)], s20.loc[("v1 confluence_v1 (L0)", w, 20.0, 100.0)]
        g3[w] = {"base": g2_check(c_, b_), "stress_20_100": g2_check(cs, bs),
                 "pos_30_300": bool(s20.loc[("v2 Long+Short (frozen)", w, 30.0, 300.0)]["pnl"] > 0)}
    yb = yrs[yrs["book"] == "v1 confluence_v1 (L0)"]
    yc = yrs[yrs["book"] == "v2 Long+Short (frozen)"]
    g3["bull_years"] = bull_check(yc, yb, BULL_HOLD)
    g3["pass"] = bool(all(all(v["base"].values()) and all(v["stress_20_100"].values()) and v["pos_30_300"]
                          for k, v in g3.items() if k in W_HOLD) and all(g3["bull_years"].values()))
    # short-side diagnostics on 2024-2026 (fresh random baselines) + every candidate as post-freeze diagnostics
    diag = {}
    # every candidate's own short-side diagnostics on 2024-2026 (post-freeze, reported, never a selection input)
    for sl in [CANDIDATES[n]["sleeve"] for n in CANDIDATES]:
        if sl["kind"] == "etf_fade":
            d = h3_diagnostics(ctx_f, sl, hold=True)
            save("h3_signal_holdout", d)
            diag["etf_fade"] = d.to_dict("records")
        elif sl["kind"] == "ph_pair":
            d = h1_diagnostics(ctx_f, sl, hold=True)
            save("h1_pairs_holdout", d)
            diag["ph_pair"] = d.to_dict("records")
        elif sl["kind"] == "sector_mom":
            diag["sector_mom"] = h4_diagnostics(ctx_f, sl, C.START, C.FULL_END)
        elif sl["kind"] == "beta_overlay":
            res = LB.run_window(ctx_f, spec_of([sl], "L0"), C.HOLD_START, C.FULL_END)
            diag["beta_overlay"] = h2_diagnostics(ctx_f, sl, res)
    post = []
    for name in CANDIDATES:
        for w, (a, bb) in W_HOLD.items():
            m = metrics_row(ctx_f, cand_spec(name), a, bb)[0]
            post.append({"book": f"L0+{name}", "window": w, **m})
    save("post_freeze_candidates", pd.DataFrame(post))
    done = {"started": started, "finished": stamp(), "script_sha16": script_sha16(), "G3": g3, "diagnostics": diag}
    HOLD_DONE.write_text(json.dumps(done, indent=2, default=C.jdefault))
    C.log(f"holdout done: G3 pass = {g3['pass']}")


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="+", required=True,
                    choices=["parity", "prereg", "discovery", "holdout", "report"])
    a = ap.parse_args(argv)
    for s in a.sections:
        C.log(f"=== section {s} ===")
        if s == "report":
            from research import v2_report
            v2_report.write_report()
        else:
            globals()[f"section_{s}"]()
    return 0


if __name__ == "__main__":
    sys.exit(cli())
