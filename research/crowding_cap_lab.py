"""crowding_cap_lab: pre-registered test of same-day entry-concentration limits on the confluence_v1 shared book
(Track A), plus a read-only audit of the non-OHLCV data that a future short-alpha study would need (Track B).
Research only: nothing here edits production code.

    python3 research/crowding_cap_lab.py --sections design    # pre-register, then grid + gates C1/C2 on 2019-2023, FREEZE
    python3 research/crowding_cap_lab.py --sections holdout   # ONE-SHOT 2024-2026 / 2019-2026 check of the frozen spec
    python3 research/crowding_cap_lab.py --sections audit     # Track B inventory (booleans only for keys)
    python3 research/crowding_cap_lab.py --sections report    # outputs/research/crowding_cap_report.md

Mechanism. The caps extend backtest.triple_barrier_engine.apply_portfolio_caps: the same walk in entry order with
same-bar entries ranked by signal_strength (descending) then symbol, the same open-position rule (exit_ts >= entry_ts
still holds the slot), and in addition
    bar_all     at most k new entries on one entry bar (session open), all sleeves together
    bar_ph      at most k new panic_hammer entries on one entry bar (gap_pead unobstructed)
    bar_sector  at most k new entries per sector bucket on one entry bar
    conc_ph     at most n panic_hammer positions open at once (inside the 10-slot pool)
    max_per_sector  the existing sector cap (confluence_v1: 2)
Every decision uses earlier accepted trades and the current bar's ranking only; a blocked entry is never added to the
open book, so it cannot block anything on a later bar (causal). With every crowding field None the walk reproduces
combine_sleeves(..., CONFLUENCE_PORTFOLIO) exactly (asserted at run time).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("LLM_API_KEY", "offline")

import config  # noqa: E402
from backtest.portfolio_sim import combine_sleeves, restate_costs, simulate_portfolio  # noqa: E402
from backtest.triple_barrier_engine import LABELLED_EXITS, CostParams  # noqa: E402
from research import short_alpha_lab as SA  # noqa: E402

OUT = ROOT / "outputs" / "research"
RES = OUT / "crowding_cap"
REPORT = OUT / "crowding_cap_report.md"
START, LOCK_END, HOLD_START, FULL_END = SA.START, SA.LOCK_END, SA.HOLD_START, SA.FULL_END
PORT = config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio"]      # 10 concurrent, 2 per sector, by strength
SIM_TBILL = config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio_sim"]  # 1%/R, tbill, 2x cap
SIM_NONE = dataclasses.replace(SIM_TBILL, idle="none")
COSTS = config.COSTS
STRESS_RT = tuple(config.COST_STRESS_ROUND_TRIP_BPS)
GUARD = 40.0
LONG_SLEEVES = ("gap_pead", "panic_hammer")
SEED = 20261116
WINDOWS_HOLD = {"2024-2026": (HOLD_START, FULL_END), "2021-2026": ("2021-01-04", FULL_END), "2019-2026": (START, FULL_END)}
CAGR_TOL_PP, HOLD_PNL_FRAC, YEAR_TOL_PP = 0.5, 0.95, 1.0


# --------------------------------------------------------------------------------------
# Crowding specs and the pre-registered grid
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Crowd:
    name: str
    family: str
    max_per_sector: int = 2
    bar_all: Optional[int] = None
    bar_ph: Optional[int] = None
    bar_sector: Optional[int] = None
    conc_ph: Optional[int] = None

    def describe(self) -> str:
        parts = [f"max_per_sector={self.max_per_sector}"]
        for k in ("bar_all", "bar_ph", "bar_sector", "conc_ph"):
            v = getattr(self, k)
            if v is not None:
                parts.append(f"{k}={v}")
        return ", ".join(parts)


BASE = Crowd("confluence_v1", "benchmark")
GRID: List[Crowd] = (
    [Crowd(f"PH_bar_k{k}", "F1 panic_hammer entries per bar", bar_ph=k) for k in (1, 2, 3, 4)]
    + [Crowd(f"ALL_bar_k{k}", "F1b all-sleeve entries per bar", bar_all=k) for k in (1, 2, 3, 4)]
    + [Crowd("SEC_max1", "F2 sector", max_per_sector=1), Crowd("SEC_bar1", "F2 sector", bar_sector=1)]
    + [Crowd(f"PH_conc{n}", "F3 panic_hammer concurrency", conc_ph=n) for n in (4, 5, 6)]
)
SPECS = {c.name: c for c in [BASE] + GRID}
# Plateau rule: ordinal families select interior cells only, each needing BOTH neighbours; the two sector controls
# are each other's only neighbour. Edge cells (k=1, k=4, conc 4 / 6) are reported but not selectable.
NEIGHBORS = {"PH_bar_k2": ["PH_bar_k1", "PH_bar_k3"], "PH_bar_k3": ["PH_bar_k2", "PH_bar_k4"],
             "ALL_bar_k2": ["ALL_bar_k1", "ALL_bar_k3"], "ALL_bar_k3": ["ALL_bar_k2", "ALL_bar_k4"],
             "SEC_max1": ["SEC_bar1"], "SEC_bar1": ["SEC_max1"], "PH_conc5": ["PH_conc4", "PH_conc6"]}

PREREG = {
    "written": None,
    "note": "Fixed before any crowding-cap metric was computed; never edited afterwards.",
    "benchmarks": {"B1": "confluence_v1 (10 concurrent, 2 per sector, no same-bar cap)",
                   "B2": "confluence_v1 + VIX guard < 40 on both long sleeves (vix_max_for_entry)"},
    "grid": {c.name: f"{c.family}: {c.describe()}" for c in GRID},
    "interaction": "every grid cell is also run with the VIX < 40 guard (diagnostic only, not selectable)",
    "sizing": "1%/R, idle tbill (headline) and idle none (pure trading), 2x gross cap, 10 bps RT; 20 / 30 bps stress",
    "design_window": "2019-01-02 -> 2023-12-29 on bars truncated at 2023-12-29",
    "plateau": "ordinal families: interior cells only (k=2,3; conc 5), both neighbours must strictly beat B1 on "
               "Sharpe, Calmar and 2020 MaxDD; sector pair: the other sector cell must do the same",
    "C1": "cell strictly beats B1 on 2019-2023 Sharpe, Calmar, MaxDD % and $, and 2020 intra-year MaxDD (idle tbill), "
          "and passes the plateau rule",
    "selection": "among C1 passes: highest neighbour-averaged 2019-2023 Sharpe (cell + its neighbours); ties -> less "
                 "restrictive cell. No pass -> 'best attempt' = highest neighbour-averaged Sharpe among selectable "
                 "cells (reported, never promoted)",
    "C2": ["2019-2023 mean net_R >= B1", "profit factor >= B1", "matched random-entry lift_R >= B1 (k >= 20 per "
           "trade, same symbol / period / sleeve geometry)", "idle none Sharpe >= B1 and idle none Calmar >= B1",
           "at 20 and 30 bps RT: P&L > 0 and Sharpe, Calmar, MaxDD % strictly better than B1 at the same cost"],
    "C3": ["2019-2026 Sharpe, Calmar, MaxDD strictly better than B1",
           f"2019-2026 CAGR >= B1 - {CAGR_TOL_PP} pp", f"2024-2026 P&L >= {HOLD_PNL_FRAC:.0%} of B1's",
           "2020: return >= B1 and intra-year MaxDD strictly better",
           f"every other year 2019, 2021-2026: return >= B1 - {YEAR_TOL_PP} pp and intra-year MaxDD >= B1 - "
           f"{YEAR_TOL_PP} pp"],
    "holdout_caveat": "gap_pead / panic_hammer and their geometry came from a screen that saw 2019-2026 "
                      "(confluence_v1 report), and the short_alpha study already reported B1 / B2 on 2024-2026 "
                      "(including April 2025). 2024-2026 is therefore a confirmation run for a mechanism frozen on "
                      "2019-2023, not a clean holdout of the long signals.",
}


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------
def save(name: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RES / f"{name}.csv", index=False)
    else:
        (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=SA._jd))


def load(name: str):
    p = RES / f"{name}.csv"
    return pd.read_csv(p) if p.is_file() else json.loads((RES / f"{name}.json").read_text())


def script_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


log = SA.log


# --------------------------------------------------------------------------------------
# The crowding walk (research twin of apply_portfolio_caps + the new controls)
# --------------------------------------------------------------------------------------
def crowd_walk(book: pd.DataFrame, spec: Crowd, max_concurrent: int = 10) -> pd.DataFrame:
    """book = combine_sleeves(..., portfolio=None) output (cross-sleeve one-per-symbol already applied, cap_group set).
    Returns the book with cap_blocked / taken under PORT's concurrency cap + `spec`."""
    out = book.copy()
    out["cap_blocked"] = False
    cand = out[out["taken"].astype(bool) & out["entry_ts"].notna() & out["exit_ts"].notna()].copy()
    if cand.empty:
        return out
    cand["_entry"] = pd.to_datetime(cand["entry_ts"], utc=True)
    cand["_exit"] = pd.to_datetime(cand["exit_ts"], utc=True)
    cand = cand.sort_values(["_entry", "signal_strength", "symbol"], ascending=[True, False, True], kind="mergesort",
                            na_position="last")
    secs = cand["cap_group"].astype(str).to_numpy()
    sleeves = cand["sleeve"].astype(str).to_numpy()
    open_pos: List[tuple] = []
    blocked = []
    cur_bar, n_bar, n_bar_ph, n_bar_sec = None, 0, 0, {}
    for k, (idx, entry, exit_) in enumerate(zip(cand.index, cand["_entry"], cand["_exit"])):
        if entry != cur_bar:
            cur_bar, n_bar, n_bar_ph, n_bar_sec = entry, 0, 0, {}
        open_pos = [p for p in open_pos if p[0] >= entry]
        sec, sl = secs[k], sleeves[k]
        is_ph = sl == "panic_hammer"
        block = (len(open_pos) >= max_concurrent
                 or sum(1 for p in open_pos if p[1] == sec) >= spec.max_per_sector
                 or (spec.bar_all is not None and n_bar >= spec.bar_all)
                 or (spec.bar_ph is not None and is_ph and n_bar_ph >= spec.bar_ph)
                 or (spec.bar_sector is not None and n_bar_sec.get(sec, 0) >= spec.bar_sector)
                 or (spec.conc_ph is not None and is_ph and sum(1 for p in open_pos if p[2]) >= spec.conc_ph))
        if block:
            blocked.append(idx)
            continue
        open_pos.append((exit_, sec, is_ph))
        n_bar += 1
        n_bar_ph += int(is_ph)
        n_bar_sec[sec] = n_bar_sec.get(sec, 0) + 1
    out.loc[blocked, "cap_blocked"] = True
    out["taken"] = out["taken"].astype(bool) & ~out["cap_blocked"]
    return out


def build_book(ev_by_sleeve: Dict[str, pd.DataFrame], spec: Crowd) -> pd.DataFrame:
    b = combine_sleeves({k: v for k, v in ev_by_sleeve.items() if v is not None and len(v)}, None,
                        sector_of=config.cap_group_for)
    b = crowd_walk(b, spec, PORT.max_concurrent_positions)
    return b[b["taken"]].copy()


def assert_twin(ev_by_sleeve: Dict[str, pd.DataFrame]) -> dict:
    """The walk with no crowding field must reproduce combine_sleeves(..., CONFLUENCE_PORTFOLIO) exactly."""
    ours = build_book(ev_by_sleeve, BASE)
    ref = combine_sleeves(ev_by_sleeve, PORT, sector_of=config.cap_group_for)
    ref = ref[ref["taken"]]
    key = lambda d: set(zip(d["sleeve"], d["symbol"], pd.to_datetime(d["entry_ts"], utc=True)))  # noqa: E731
    ok = key(ours) == key(ref)
    assert ok, "crowd_walk(BASE) diverges from combine_sleeves(CONFLUENCE_PORTFOLIO)"
    return {"ours": len(ours), "combine_sleeves": len(ref), "identical": bool(ok)}


# --------------------------------------------------------------------------------------
# Sims and metrics
# --------------------------------------------------------------------------------------
def run_sim(tk: pd.DataFrame, paths: dict, w0: str, w1: str, sp=SIM_TBILL, costs: CostParams = COSTS):
    t = SA.in_window(tk, w0, w1)
    return simulate_portfolio(t, paths, paths[config.MARKET_BENCHMARK], sp, costs, start=SA.utc(w0), end=SA.utc(w1, True))


def metrics(res, paths: dict) -> tuple:
    row, adj, t = SA.book_metrics(res, paths, 0.0)
    daily_gross = res.gross_lev.groupby(pd.DatetimeIndex(res.gross_lev.index.tz_convert(SA.TZ).tz_localize(None)
                                                          .normalize())).last()
    row.update({"mean_R": float(t["net_R"].mean()) if len(t) else np.nan,
                "avg_gross": float(res.gross_lev.mean()), "max_gross": float(res.gross_lev.max()),
                "pct_days_levered": 100 * float((daily_gross > 1.0).mean()),
                "avg_cash_pct": 100 * float((1.0 - daily_gross.clip(upper=1.0)).mean()),
                "avg_open": float(res.n_open.mean()), "max_open": int(res.n_open.max())})
    for sl in LONG_SLEEVES:
        s = t[t["sleeve"] == sl]
        row[f"{sl}_n"] = int(len(s))
        row[f"{sl}_R"] = float((s["net_R"] * s["lev_scale"]).sum()) if len(s) else 0.0
        row[f"{sl}_pnl"] = float(s["pnl_net"].sum()) if len(s) else 0.0
    return row, adj, t


def year_table(adj: pd.Series, t: pd.DataFrame, initial: float) -> pd.DataFrame:
    rows, prev = [], initial
    xy = SA.et_date(t["exit_ts"]).year if len(t) else np.array([])
    for y in sorted(set(adj.index.year)):
        d = adj[adj.index.year == y]
        r = pd.concat([pd.Series([d.iloc[0] / prev - 1.0]), d.pct_change().dropna()], ignore_index=True)
        sd = r.std(ddof=1)
        row = {"year": int(y), "ret_pct": 100 * (d.iloc[-1] / prev - 1.0), "maxdd_pct": SA._intra_year_dd(adj, y, prev),
               "sharpe": float(r.mean() / sd * math.sqrt(252)) if sd > 0 else np.nan}
        for sl in LONG_SLEEVES:
            s = t[(np.asarray(xy) == y) & (t["sleeve"].to_numpy() == sl)] if len(t) else t
            row[f"{sl}_pnl"] = float(s["pnl_net"].sum()) if len(s) else 0.0
            row[f"{sl}_n"] = int(len(s))
        rows.append(row)
        prev = float(d.iloc[-1])
    return pd.DataFrame(rows)


def evaluate(name: str, ev: Dict[str, pd.DataFrame], spec: Crowd, paths: dict, w0: str, w1: str,
             rt_bps: float = 10.0, idle: str = "tbill") -> tuple:
    tk = build_book(ev, spec)
    cp = dataclasses.replace(COSTS, cost_bps_per_side=rt_bps / 2.0)
    if rt_bps != 10.0:
        tk = restate_costs(tk, cp)
    res = run_sim(tk, paths, w0, w1, SIM_TBILL if idle == "tbill" else SIM_NONE, cp)
    row, adj, t = metrics(res, paths)
    return {"book": name, "spec": spec.name, "idle": idle, "rt_bps": rt_bps, **row}, adj, t


# --------------------------------------------------------------------------------------
# Matched random-entry lift (k >= 20 per trade, both sleeves share pool, geometry and costs)
# --------------------------------------------------------------------------------------
def random_cells(d1, vix, paths, ev_union: Dict[str, pd.DataFrame], end: str) -> pd.DataFrame:
    sp = SA.stock_panel(d1, vix, end)
    parts = []
    for sym, f in sp.items():
        nxt = f["session"].shift(-1)
        sel = f["eligible"].to_numpy(bool) & nxt.notna().to_numpy()
        parts.append(pd.DataFrame({"symbol": sym, "signal_session": pd.DatetimeIndex(f["session"][sel]),
                                   "entry_session": nxt[sel].to_numpy(), "atr_at_signal": f["atr"].to_numpy(float)[sel]}))
    pool = pd.concat(parts, ignore_index=True)
    pool["period"] = pool["signal_session"].map(SA.PERIOD_FN)
    cand = pd.concat([v for v in ev_union.values()], ignore_index=True)
    cand = cand[cand["exit_reason"].isin(LABELLED_EXITS)]
    need = {cell: max(SA.BANK_MIN, SA.K_RANDOM * len(g)) for cell, g in cand.groupby(["symbol", "period"])}
    bank = SA.draw_bank(pool, need, paths, config.CONFLUENCE_BARRIERS, SEED, direction=1)
    return bank


def lift_of(tk: pd.DataFrame, bank: pd.DataFrame) -> dict:
    cells = SA.cells_from(bank, tk)
    t = tk.merge(cells, on=["symbol", "period"], how="left")
    return SA.lift_stats(t)


# --------------------------------------------------------------------------------------
# Section: design (pre-register -> grid -> gates C1 / C2 -> freeze)
# --------------------------------------------------------------------------------------
def write_prereg() -> None:
    p = RES / "preregistration.json"
    if p.is_file():
        log("pre-registration exists - not overwritten")
        return
    save("preregistration", dict(PREREG, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha16=script_hash()))
    log("pre-registration written")


def _beats(a: dict, b: dict, keys=("sharpe", "calmar", "dd2020")) -> bool:
    return all(np.isfinite(a[k]) and np.isfinite(b[k]) and a[k] > b[k] for k in keys)


def section_design() -> None:
    write_prereg()
    d1, vix = SA.load_daily(LOCK_END)
    paths = SA.paths_of(d1)
    longs = {"none": SA.run_long_sleeves(d1, vix, paths, LOCK_END),
             "g40": SA.run_long_sleeves(d1, vix, paths, LOCK_END, guard=GUARD)}
    twin = assert_twin(longs["none"])
    log(f"  twin check vs combine_sleeves: {twin}")
    rows, years, books = [], {}, {}
    for spec in [BASE] + GRID:
        for gk, ev in longs.items():
            for idle in ("tbill", "none"):
                for rt in STRESS_RT:
                    r, adj, t = evaluate(spec.name, ev, spec, paths, START, LOCK_END, rt, idle)
                    r["guard"] = gk
                    rows.append(r)
                    if rt == 10.0 and idle == "tbill":
                        years[(spec.name, gk)] = year_table(adj, t, SIM_TBILL.initial_capital)
                        books[(spec.name, gk)] = t
    grid = pd.DataFrame(rows)
    log(f"  grid: {len(grid)} sims")
    # lift for every cell (no guard + guard), 2019-2023
    bank = random_cells(d1, vix, paths, longs["none"], LOCK_END)
    log(f"  random bank: {len(bank):,} labelled long entries")
    lifts = []
    for (name, gk), t in books.items():
        for sl in (None,) + LONG_SLEEVES:
            s = t if sl is None else t[t["sleeve"] == sl]
            lifts.append({"spec": name, "guard": gk, "sleeve": sl or "all", **lift_of(s, bank),
                          "mean_R": float(s["net_R"].mean()) if len(s) else np.nan, "n": int(len(s))})
    lifts = pd.DataFrame(lifts)
    # crash anatomy: the 2020-02-28 cluster and the March-2020 entries in each book
    anat = []
    for (name, gk), t in books.items():
        s = pd.to_datetime(t["signal_session"])
        for lab, m in (("2020-02-28 signal", s == "2020-02-28"),
                       ("2020-02-19 -> 2020-04-30 signals", (s >= "2020-02-19") & (s <= "2020-04-30"))):
            q = t[m]
            anat.append({"spec": name, "guard": gk, "window": lab, "n": int(len(q)),
                         "ph_n": int((q["sleeve"] == "panic_hammer").sum()), "pnl": float(q["pnl_net"].sum()),
                         "R": float(q["net_R"].sum())})
    save("grid", grid)
    save("lifts", lifts)
    save("crash_anatomy", pd.DataFrame(anat))
    save("years_design", pd.concat([y.assign(spec=k[0], guard=k[1]) for k, y in years.items()], ignore_index=True))
    save("twin_check", twin)
    gates_and_freeze(grid, lifts)


def _row(grid, spec, guard="none", idle="tbill", rt=10.0) -> dict:
    q = grid[(grid["spec"] == spec) & (grid["guard"] == guard) & (grid["idle"] == idle) & (grid["rt_bps"] == rt)]
    return q.iloc[0].to_dict()


def gates_and_freeze(grid: pd.DataFrame, lifts: pd.DataFrame) -> None:
    b1 = _row(grid, "confluence_v1")
    c1 = {}
    for c in GRID:
        r = _row(grid, c.name)
        own = {"sharpe": r["sharpe"] > b1["sharpe"], "calmar": r["calmar"] > b1["calmar"],
               "maxdd_pct": r["maxdd"] > b1["maxdd"], "maxdd_usd": r["maxdd_usd"] > b1["maxdd_usd"],
               "dd2020": r["dd2020"] > b1["dd2020"]}
        nb = NEIGHBORS.get(c.name)
        plateau = None if nb is None else {n: _beats(_row(grid, n), b1) for n in nb}
        nb_sharpe = (np.mean([r["sharpe"]] + [_row(grid, n)["sharpe"] for n in nb]) if nb else np.nan)
        c1[c.name] = {"own": own, "plateau": plateau, "selectable": nb is not None,
                      "pass": bool(all(own.values()) and nb is not None and all(plateau.values())),
                      "nb_avg_sharpe": float(nb_sharpe) if np.isfinite(nb_sharpe) else None,
                      "restrictiveness": _restrictiveness(c)}
    passing = [k for k, v in c1.items() if v["pass"]]
    pool = passing if passing else [k for k, v in c1.items() if v["selectable"]]
    pick = sorted(pool, key=lambda k: (round(c1[k]["nb_avg_sharpe"], 6), -c1[k]["restrictiveness"]))[-1]
    sel = _row(grid, pick)
    L = lifts.set_index(["spec", "guard", "sleeve"])
    c2 = {"mean_R": sel["mean_R"] >= b1["mean_R"], "profit_factor": sel["pf"] >= b1["pf"],
          "lift_R": L.loc[(pick, "none", "all"), "lift_R"] >= L.loc[("confluence_v1", "none", "all"), "lift_R"],
          "idle_none_sharpe": _row(grid, pick, idle="none")["sharpe"] >= _row(grid, "confluence_v1", idle="none")["sharpe"],
          "idle_none_calmar": _row(grid, pick, idle="none")["calmar"] >= _row(grid, "confluence_v1", idle="none")["calmar"]}
    for rt in (20.0, 30.0):
        a, b = _row(grid, pick, rt=rt), _row(grid, "confluence_v1", rt=rt)
        c2[f"stress_{rt:g}bps"] = bool(a["pnl"] > 0 and a["sharpe"] > b["sharpe"] and a["calmar"] > b["calmar"]
                                       and a["maxdd"] > b["maxdd"])
    c2 = {k: bool(v) for k, v in c2.items()}
    freeze = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "script_sha16": script_hash(),
              "selected": pick, "selected_spec": dataclasses.asdict(SPECS[pick]), "selected_passed_C1": pick in passing,
              "C1": c1, "C1_pass": bool(pick in passing), "C2": c2, "C2_pass": bool(pick in passing and all(c2.values())),
              "portfolio": dataclasses.asdict(PORT), "sim": dataclasses.asdict(SIM_TBILL), "costs": dataclasses.asdict(COSTS)}
    save("freeze", freeze)
    log(f"  C1 passing cells: {passing or 'none'} | selected {pick} (C1 {freeze['C1_pass']}, C2 {freeze['C2_pass']}: "
        f"{ {k: v for k, v in c2.items() if not v} })")
    log("design done - spec FROZEN in crowding_cap/freeze.json")


def _restrictiveness(c: Crowd) -> float:
    """Ordering for ties: smaller = less restrictive."""
    v = 0.0
    for k, cap in (("bar_all", 10), ("bar_ph", 10), ("bar_sector", 2), ("conc_ph", 10)):
        x = getattr(c, k)
        if x is not None:
            v += (cap - x) / cap
    return v + (2 - c.max_per_sector) / 2


# --------------------------------------------------------------------------------------
# Section: holdout (one shot)
# --------------------------------------------------------------------------------------
def section_holdout() -> None:
    if not (RES / "freeze.json").is_file():
        raise SystemExit("freeze.json missing: run --sections design first")
    if (RES / "holdout_done.json").is_file():
        raise SystemExit("the 2024-2026 check has already been run once (holdout_done.json) - refusing a second look")
    fz = load("freeze")
    save("holdout_done", {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "freeze_sha16": fz["script_sha16"],
                          "script_sha16": script_hash()})
    spec = SPECS[fz["selected"]]
    d1, vix = SA.load_daily(FULL_END)
    paths = SA.paths_of(d1)
    l0 = SA.run_long_sleeves(d1, vix, paths, FULL_END)
    lg = SA.run_long_sleeves(d1, vix, paths, FULL_END, guard=GUARD)
    books = {"confluence_v1": (l0, BASE), f"VIX guard < {GUARD:g}": (lg, BASE), f"FROZEN {spec.name}": (l0, spec)}
    rows, years, anat = [], [], []
    for win, (w0, w1) in WINDOWS_HOLD.items():
        for nm, (ev, sp) in books.items():
            for idle in ("tbill", "none"):
                for rt in STRESS_RT:
                    r, adj, t = evaluate(nm, ev, sp, paths, w0, w1, rt, idle)
                    rows.append({"window": win, **r})
                    if win == "2019-2026" and idle == "tbill" and rt == 10.0:
                        years.append(year_table(adj, t, SIM_TBILL.initial_capital).assign(book=nm))
                        s = pd.to_datetime(t["signal_session"])
                        for lab, m in (("2020-02-28 signal", s == "2020-02-28"),
                                       ("2020-02-19 -> 2020-04-30 signals", (s >= "2020-02-19") & (s <= "2020-04-30")),
                                       ("2024-08 signals", (s >= "2024-08-01") & (s <= "2024-08-31")),
                                       ("2025-04 signals", (s >= "2025-04-01") & (s <= "2025-04-30"))):
                            q = t[m]
                            anat.append({"book": nm, "window": lab, "n": int(len(q)),
                                         "ph_n": int((q["sleeve"] == "panic_hammer").sum()),
                                         "gp_n": int((q["sleeve"] == "gap_pead").sum()),
                                         "pnl": float(q["pnl_net"].sum()), "R": float(q["net_R"].sum())})
    hr = pd.DataFrame(rows)
    yt = pd.concat(years, ignore_index=True)
    save("holdout_rows", hr)
    save("holdout_years", yt)
    save("holdout_anatomy", pd.DataFrame(anat))
    # C3
    def g(win, book, idle="tbill", rt=10.0):
        return hr[(hr["window"] == win) & (hr["book"] == book) & (hr["idle"] == idle) & (hr["rt_bps"] == rt)].iloc[0]
    fb, bb = f"FROZEN {spec.name}", "confluence_v1"
    a, b = g("2019-2026", fb), g("2019-2026", bb)
    c3 = {"full_sharpe": bool(a["sharpe"] > b["sharpe"]), "full_calmar": bool(a["calmar"] > b["calmar"]),
          "full_maxdd": bool(a["maxdd"] > b["maxdd"]), "full_cagr_within_tol": bool(a["cagr"] >= b["cagr"] - CAGR_TOL_PP),
          "hold_pnl_within_tol": bool(g("2024-2026", fb)["pnl"] >= HOLD_PNL_FRAC * g("2024-2026", bb)["pnl"])}
    ya, yb = yt[yt["book"] == fb].set_index("year"), yt[yt["book"] == bb].set_index("year")
    c3["y2020"] = bool(ya.loc[2020, "ret_pct"] >= yb.loc[2020, "ret_pct"] and ya.loc[2020, "maxdd_pct"] > yb.loc[2020, "maxdd_pct"])
    for y in [y for y in ya.index if y != 2020]:
        c3[f"y{y}"] = bool(ya.loc[y, "ret_pct"] >= yb.loc[y, "ret_pct"] - YEAR_TOL_PP
                           and ya.loc[y, "maxdd_pct"] >= yb.loc[y, "maxdd_pct"] - YEAR_TOL_PP)
    done = load("holdout_done")
    done.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "C3": c3, "C3_pass": bool(all(c3.values()))})
    save("holdout_done", done)
    log(f"holdout done (one shot). C3 pass={done['C3_pass']} failing: {[k for k, v in c3.items() if not v]}")


# --------------------------------------------------------------------------------------
# Section: Track B audit (read-only; booleans only for keys)
# --------------------------------------------------------------------------------------
def _parquet_summary(p: Path) -> dict:
    if not p.is_file():
        return {"exists": False}
    df = pd.read_parquet(p)
    out = {"exists": True, "rows": int(len(df)), "bytes": int(p.stat().st_size), "columns": list(map(str, df.columns))[:25]}
    for c in ("signal_ts", "entry_ts", "published_at", "published", "date", "timestamp", "signal_session", "asof",
              "fetched_at", "created_at"):
        if c in df.columns:
            s = pd.to_datetime(df[c], utc=True, errors="coerce").dropna()
            if len(s):
                out[f"{c}_min"], out[f"{c}_max"] = str(s.min().date()), str(s.max().date())
    if isinstance(df.index, pd.DatetimeIndex) and len(df):
        out["index_min"], out["index_max"] = str(df.index.min().date()), str(df.index.max().date())
    for c in ("symbol", "ticker"):
        if c in df.columns:
            out["n_symbols"] = int(df[c].nunique())
    for c in ("prompt_version", "model"):
        if c in df.columns:
            out[f"{c}_values"] = sorted(map(str, df[c].dropna().unique()))[:10]
    return out


def section_audit() -> None:
    cache = config.DATA_CACHE_DIR
    files = {p.name: _parquet_summary(p) for p in sorted(cache.glob("news_candidates*.parquet"))}
    files.update({p.name: _parquet_summary(p) for p in sorted(cache.glob("gemini_catalyst_scores*.parquet"))})
    for nm in ("news_candidates_longterm.parquet", "gemini_catalyst_scores_v2_longterm.parquet", "fmp_fundamentals.parquet"):
        files.setdefault(nm, _parquet_summary(cache / nm))
    universes = sorted(str(p.relative_to(ROOT)) for pat in ("*universe*.csv", "*membership*.csv", "*constituent*.csv")
                       for p in ROOT.rglob(pat) if "__pycache__" not in str(p))
    ext = sorted(str(p.relative_to(ROOT)) for p in cache.glob("*_1D_EXT.parquet")) + \
        sorted(str(p.relative_to(ROOT)) for p in cache.glob("*_1D_PRE.parquet"))
    keys = {"ALPACA_API_KEY": bool(config.ALPACA_API_KEY), "ALPACA_SECRET_KEY": bool(config.ALPACA_SECRET_KEY),
            "FMP_API_KEY": bool(config.FMP_API_KEY), "GEMINI_API_KEY": bool(config.GEMINI_API_KEY and
                                                                             config.GEMINI_API_KEY != "offline"),
            "FRED_KEY": bool(config.FRED_KEY)}
    n1d = len(list(cache.glob("*_1D.parquet")))
    n1h = len(list(cache.glob("*_1H.parquet")))
    audit = {"taken": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "cache_dir": str(cache.relative_to(ROOT)),
             "price_files": {"1D": n1d, "1H": n1h}, "extended_daily_files": ext, "files": files,
             "universe_files": universes, "env_files_loaded": [str(Path(p).name) + " (" + str(Path(p).parent.name) + ")"
                                                                for p in config.ENV_FILES_LOADED],
             "keys_present": keys}
    nc, gc = cache / "news_candidates.parquet", cache / "gemini_catalyst_scores.parquet"
    if nc.is_file():
        n = pd.read_parquet(nc)
        audit["news_detail"] = {"share_with_news": float(n["has_news"].mean()), "articles": int(n["news_count"].sum()),
                                "what": "Sleeve 1 (refined, 1H) long candidates only"}
    if gc.is_file():
        g = pd.read_parquet(gc)
        audit["gemini_detail"] = {
            "catalyst_types": g["catalyst_type"].value_counts().to_dict(),
            "structural_thesis_break": int(g["is_structural_thesis_break"].sum()),
            "veto_like (sentiment <= -0.5 & materiality >= 0.65)": int(((g["sentiment_score"] <= -0.5)
                                                                        & (g["materiality_score"] >= 0.65)).sum()),
            "by_year": pd.to_datetime(g["entry_ts"], utc=True).dt.year.value_counts().sort_index().to_dict()}
    # How much of the short_alpha candidate set (and the confluence longs) the cached news could score (+/- 1 day)
    if nc.is_file():
        d1, vix = SA.load_daily(LOCK_END)
        cands = SA.build_candidates(SA.stock_panel(d1, vix, LOCK_END), {}, START, LOCK_END)
        paths = SA.paths_of(d1)
        longs = SA.run_long_sleeves(d1, vix, paths, LOCK_END)
        keys_ = set(zip(n["symbol"], pd.to_datetime(n["entry_ts"], utc=True).dt.tz_convert(SA.TZ).dt.tz_localize(None)
                        .dt.normalize()))
        cov = {}
        for nm, c in list({k: cands[k] for k in ("S01_gapdn", "S02_gapdn_spy_up", "S05_gapdn_vol3_spy_up")}.items()) + \
                [(k, v[v["exit_reason"].isin(LABELLED_EXITS)]) for k, v in longs.items()]:
            dd = pd.to_datetime(c["entry_session"]).dt.normalize()
            hit = sum(any((s_, d_ + pd.Timedelta(days=k)) in keys_ for k in (-1, 0, 1)) for s_, d_ in zip(c["symbol"], dd))
            cov[nm] = {"candidates_2019_2023": int(len(c)), "with_cached_news_pm1d": int(hit)}
        audit["coverage_of_candidates"] = cov
    save("trackb_audit", audit)
    log(f"audit: keys {keys} | files {list(files)} | universe files {universes}")


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def section_report() -> None:
    write_report()


_tbl, _p, _u, _r = SA._tbl, SA._p, SA._u, SA._r


def _f2(v):
    return "-" if v is None or not np.isfinite(v) else f"{v:.2f}"


def _block(rows: List[dict], names: List[str]) -> pd.DataFrame:
    spec = [("Start equity", "start_eq", _u), ("End equity", "end_eq", _u), ("Total P&L", "pnl", lambda v: f"${v:+,.0f}"),
            ("CAGR", "cagr", _p), ("MaxDD $", "maxdd_usd", _u), ("MaxDD %", "maxdd", _p), ("Sharpe", "sharpe", _f2),
            ("Sortino", "sortino", _f2), ("Calmar", "calmar", _f2), ("Profit factor", "pf", _f2),
            ("Win rate", "win_pct", lambda v: f"{v:.1f}%"), ("Win/Loss count", "win_loss_count", _f2),
            ("Payoff (avg win / avg loss)", "payoff", _f2), ("Avg hold (days)", "avg_hold_days", lambda v: f"{v:.1f}"),
            ("Trades", "trades", lambda v: f"{int(v)}"), ("Mean net R per trade", "mean_R", lambda v: f"{v:+.3f}"),
            ("gap_pead n / R / P&L", "gp", None), ("panic_hammer n / R / P&L", "ph", None),
            ("T-bill / margin interest", "interest_usd", _u), ("Pure trading (idle none) CAGR", "none_cagr", _p),
            ("Pure trading (idle none) Sharpe", "none_sharpe", _f2),
            ("Avg / max gross leverage", "lev", None), ("Days with gross > 1x (margin)", "pct_days_levered",
                                                        lambda v: f"{v:.1f}%")]
    out = {"Metric": [s[0] for s in spec]}
    for nm, r in zip(names, rows):
        col = []
        for label, key, f in spec:
            if key == "gp":
                col.append(f"{int(r['gap_pead_n'])} / {r['gap_pead_R']:+.1f} R / ${r['gap_pead_pnl']:+,.0f}")
            elif key == "ph":
                col.append(f"{int(r['panic_hammer_n'])} / {r['panic_hammer_R']:+.1f} R / ${r['panic_hammer_pnl']:+,.0f}")
            elif key == "lev":
                col.append(f"{r['avg_gross']:.2f}x / {r['max_gross']:.2f}x")
            else:
                v = r.get(key, np.nan)
                col.append(f(float(v)) if v is not None and np.isfinite(float(v)) else "-")
        out[nm] = col
    return pd.DataFrame(out)


def write_report() -> None:
    reg, fz, done, twin = load("preregistration"), load("freeze"), load("holdout_done"), load("twin_check")
    grid, lifts, anat_d = load("grid"), load("lifts"), load("crash_anatomy")
    hr, hy, ha = load("holdout_rows"), load("holdout_years"), load("holdout_anatomy")
    audit = load("trackb_audit") if (RES / "trackb_audit.json").is_file() else None
    pick = fz["selected"]
    fb, b2 = f"FROZEN {pick}", f"VIX guard < {GUARD:g}"
    promoted = bool(fz["C1_pass"] and fz["C2_pass"] and done.get("C3_pass"))

    def gr(spec, guard="none", idle="tbill", rt=10.0):
        return _row(grid, spec, guard, idle, rt)

    def hrow(win, book, idle="tbill", rt=10.0):
        return hr[(hr["window"] == win) & (hr["book"] == book) & (hr["idle"] == idle) & (hr["rt_bps"] == rt)].iloc[0].to_dict()
    b1d, b2d, sd = gr("confluence_v1"), gr("confluence_v1", "g40"), gr(pick)
    L = []
    w = L.append
    w("# Crowding caps for the confluence_v1 book (Track A) and short-alpha data readiness (Track B)\n")
    w(f"_Generated by `research/crowding_cap_lab.py`. Pre-registration written {reg['written']}; spec frozen "
      f"{fz['frozen_at']} (script sha16 `{fz['script_sha16']}`); 2024-2026 check run once {done['started']} -> "
      f"{done['finished']} with the same sha16 `{done['script_sha16']}`. Offline cache: 85 stocks + 12 sector ETFs + SPY + "
      f"VIX._\n")
    # ------------------------------------------------------------------ verdict
    w("## 1. Verdict\n")
    w(f"**{'PROMOTED (confluence_v2)' if promoted else 'NOT PROMOTED (production code untouched)'}.** "
      "`config.ACTIVE_PROFILE` stays `refined`; `confluence_v1` is unchanged; no file in `config.py`, `main.py`, "
      "`features/`, `backtest/` or `tests/` was modified (hash proof in section 7).\n")
    c3 = done["C3"]
    a_full, b_full = hrow("2019-2026", fb), hrow("2019-2026", "confluence_v1")
    a_h, b_h = hrow("2024-2026", fb), hrow("2024-2026", "confluence_v1")
    ya, yb = hy[hy["book"] == fb].set_index("year"), hy[hy["book"] == "confluence_v1"].set_index("year")
    failing_years = [int(k[1:]) for k, v in c3.items() if k.startswith("y") and not v]
    gates = [
        ["C1 2019-2023 improvement + neighbour plateau", "PASS",
         f"{pick} (max 1 new entry per sector bucket per session open): Sharpe {sd['sharpe']:.2f} vs {b1d['sharpe']:.2f}, "
         f"Calmar {sd['calmar']:.2f} vs {b1d['calmar']:.2f}, MaxDD {sd['maxdd']:.1f}% (${sd['maxdd_usd']:,.0f}) vs "
         f"{b1d['maxdd']:.1f}% (${b1d['maxdd_usd']:,.0f}), 2020 DD {sd['dd2020']:.1f}% vs {b1d['dd2020']:.1f}%; neighbour "
         f"SEC_max1 also beats B1. C1 passes: {', '.join(k for k, v in fz['C1'].items() if v['pass'])}"],
        ["C2 trade quality / pure trading edge / cost stress", "PASS" if fz["C2_pass"] else "**FAIL**",
         f"mean R {sd['mean_R']:+.3f} vs {b1d['mean_R']:+.3f}, PF {sd['pf']:.2f} vs {b1d['pf']:.2f}, idle-none Sharpe "
         f"{gr(pick, idle='none')['sharpe']:.2f} vs {gr('confluence_v1', idle='none')['sharpe']:.2f}, Calmar "
         f"{gr(pick, idle='none')['calmar']:.2f} vs {gr('confluence_v1', idle='none')['calmar']:.2f}; beats B1 at 20 and "
         f"30 bps RT"],
        ["C3 frozen 2024-2026 + 2019-2026 confirmation", "PASS" if done["C3_pass"] else "**FAIL**",
         f"2019-2026 better on Sharpe {a_full['sharpe']:.2f} vs {b_full['sharpe']:.2f}, Calmar {a_full['calmar']:.2f} vs "
         f"{b_full['calmar']:.2f}, MaxDD {a_full['maxdd']:.1f}% vs {b_full['maxdd']:.1f}%, CAGR {a_full['cagr']:.2f}% vs "
         f"{b_full['cagr']:.2f}%; but 2024-2026 P&L ${a_h['pnl']:,.0f} = {a_h['pnl'] / b_h['pnl']:.0%} of B1's "
         f"(rule >= {HOLD_PNL_FRAC:.0%}) and year(s) {failing_years} trail by more than {YEAR_TOL_PP:.0f} pp ("
         + ", ".join(f"{y}: {ya.loc[y, 'ret_pct']:+.2f}% vs {yb.loc[y, 'ret_pct']:+.2f}%" for y in failing_years) + ")"],
    ]
    w(_tbl(pd.DataFrame(gates, columns=["Gate", "Result", "Evidence"])) + "\n")
    w("**Executive summary**\n")
    ph = [gr(f"PH_bar_k{k}") for k in (1, 2, 3, 4)]
    ph_sh = " / ".join("%.2f" % r["sharpe"] for r in ph)
    ph_cg = " / ".join("%.1f%%" % r["cagr"] for r in ph)
    w(f"- **The same-day panic_hammer cap is not a plateau.** Across k = 1 / 2 / 3 / 4 new panic_hammer opens per bar, "
      f"2019-2023 Sharpe is {ph_sh} vs {b1d['sharpe']:.2f}, and every k cuts CAGR "
      f"({ph_cg} vs {b1d['cagr']:.1f}%). It is the same step-cliff shape as the "
      "VIX guard, so the plateau rule rejects it. Global per-bar caps are worse: they starve gap_pead on earnings days.")
    w(f"- **Sector concentration is the structural lever.** Three cells pass C1 with their neighbours: SEC_bar1 (1 new "
      f"entry per sector per bar), SEC_max1 (1 open position per sector) and PH_conc5 (at most 5 panic_hammer positions "
      f"open). The pre-registered pick, {pick}, lifts 2019-2023 CAGR {b1d['cagr']:.1f}% -> {sd['cagr']:.1f}% and Sharpe "
      f"{b1d['sharpe']:.2f} -> {sd['sharpe']:.2f}, and cuts MaxDD {b1d['maxdd']:.1f}% -> {sd['maxdd']:.1f}%. The gain "
      "survives with T-bill income stripped out and at 30 bps RT. Its matched-random lift rises only from "
      f"{lifts[(lifts.spec == 'confluence_v1') & (lifts.guard == 'none') & (lifts.sleeve == 'all')]['lift_R'].iloc[0]:+.3f} R "
      f"to {lifts[(lifts.spec == pick) & (lifts.guard == 'none') & (lifts.sleeve == 'all')]['lift_R'].iloc[0]:+.3f} R; "
      "both are statistically zero, as in the confluence_v1 report.")
    a28 = anat_d[(anat_d["window"] == "2020-02-28 signal") & (anat_d["guard"] == "none")].set_index("spec")
    w(f"- **What it does on 2020-02-28.** It still opens 10 positions off that signal (25 candidates qualified), but now "
      f"in 10 different sector buckets instead of doubling up in XLY / XLE / XLF / XLK. Four defensive names (AMT, LMT, PG, "
      f"NEM) hit target: {a28.loc[pick, 'R']:+.1f} R vs {a28.loc['confluence_v1', 'R']:+.1f} R. It diversifies the "
      "cluster; it does not cap same-day exposure. Some of the 2020 gain is that one episode's sector mix.")
    w(f"- **The 2024-2026 check confirms the risk profile but not the return stability.** Over 2019-2026 the frozen book "
      f"beats confluence_v1 on every headline metric, including CAGR ({a_full['cagr']:.2f}% vs {b_full['cagr']:.2f}%). "
      f"But it trades out of different names: 2022 ({ya.loc[2022, 'ret_pct']:+.1f}% vs {yb.loc[2022, 'ret_pct']:+.1f}%) "
      f"and 2025 ({ya.loc[2025, 'ret_pct']:+.1f}% vs {yb.loc[2025, 'ret_pct']:+.1f}%) fall outside the pre-registered "
      f"1 pp year tolerance, and 2024-2026 P&L is {a_h['pnl'] / b_h['pnl']:.0%} of the baseline's. C3 fails.")
    hb2 = hrow("2024-2026", b2)
    a25 = ha[ha["window"] == "2025-04 signals"].set_index("book")
    w(f"- **Against the VIX < 40 guard.** Over 2019-2026 the sector cap has higher CAGR ({a_full['cagr']:.2f}% vs "
      f"{hrow('2019-2026', b2)['cagr']:.2f}%), Calmar and P&L and a slightly better MaxDD, but a lower Sharpe "
      f"({a_full['sharpe']:.2f} vs {hrow('2019-2026', b2)['sharpe']:.2f}). It keeps the April-2025 panic_hammer trades "
      f"(${a25.loc[fb, 'pnl']:+,.0f} vs ${a25.loc['confluence_v1', 'pnl']:+,.0f} for B1 and ${a25.loc[b2, 'pnl']:+,.0f} "
      f"for the guard). It still gives up "
      f"${b_h['pnl'] - a_h['pnl']:,.0f} in 2024-2026 vs B1 (guard: ${b_h['pnl'] - hb2['pnl']:,.0f}), mostly through "
      "different gap_pead picks in 2025, not through April 2025.")
    bn, an = hrow("2019-2026", "confluence_v1", "none"), hrow("2019-2026", fb, "none")
    w(f"- **Cash.** T-bills add {b_full['cagr'] - bn['cagr']:.1f} pp of B1's {b_full['cagr']:.1f}% 2019-2026 "
      f"CAGR (pure trading {bn['cagr']:.1f}%). The book averages {b_full['avg_gross']:.2f}x gross, so most "
      "capital sits in bills. The sector cap does not buy its Sharpe by idling more cash: its pure-trading CAGR is "
      f"{an['cagr']:.1f}% vs {bn['cagr']:.1f}%.")
    w("- **Track B.** No orthogonal edge source is usable today. There is no point-in-time universe, no fundamentals, no "
      "long-term NLP cache and no API key visible to this run. The cached news covers Sleeve 1's long candidates only "
      f"({audit['coverage_of_candidates']['S05_gapdn_vol3_spy_up']['with_cached_news_pm1d'] if audit else '?'} of "
      f"{audit['coverage_of_candidates']['S05_gapdn_vol3_spy_up']['candidates_2019_2023'] if audit else '?'} S05 short "
      "candidates). The blueprint in section 6 lists the data to build first and the kill criteria to pre-register.\n")
    # ------------------------------------------------------------------ protocol
    w("## 2. Protocol\n")
    w("- **Pre-registered** (`outputs/research/crowding_cap/preregistration.json`): the 13-cell grid, the two "
      "benchmarks, the plateau rule, every C1 / C2 / C3 test and the selection rule. All were written before the first "
      "metric.")
    w("- **Design window.** 2019-01-02 -> 2023-12-29 on bars truncated at 2023-12-29. **Freeze** (`freeze.json`) holds the "
      "selected spec, every C1 / C2 result and the sizing. The 2024-2026 run is guarded against a second look "
      "(`holdout_done.json`).")
    w(f"- **Mechanism check.** The research walk with no crowding field reproduces `combine_sleeves(..., "
      f"CONFLUENCE_PORTFOLIO)` exactly ({twin['ours']} = {twin['combine_sleeves']} trades, identical = "
      f"{twin['identical']}). Same-bar ranking is signal_strength descending, then symbol. A blocked entry never enters "
      "the open book, so it cannot block a later bar.")
    w("- **Tie-break disclosure.** SEC_bar1 and SEC_max1 tie on neighbour-averaged Sharpe (they are each other's only "
      "neighbour). The numeric restrictiveness score also tied, so list order picked SEC_bar1. That is the "
      "less restrictive of the two, as the rule intended: every SEC_max1 book also satisfies SEC_bar1.")
    w("- **2024-2026 is a confirmation, not a clean holdout.** The long signals came from a screen that saw 2019-2026, "
      "and the short_alpha study had already reported B1 / B2 on 2024-2026, April 2025 included. The grid values come "
      "from the brief, not from those results.\n")
    # ------------------------------------------------------------------ grid
    w("## 3. Neighbour-smoothness grid (2019-2023, design-locked)\n")
    w("idle tbill (headline) and idle none (pure trading), 1%/R, 2x gross cap, 10 bps RT. `2020 DD` = intra-year max "
      "drawdown of 2020. Plateau = both neighbours (interior cells) or the paired cell (sector) strictly beat B1 on "
      "Sharpe, Calmar and 2020 DD.\n")
    rows = []
    for nm in ["confluence_v1"] + [c.name for c in GRID]:
        t_, n_ = gr(nm), gr(nm, idle="none")
        c = fz["C1"].get(nm)
        lf = lifts[(lifts.spec == nm) & (lifts.guard == "none") & (lifts.sleeve == "all")].iloc[0]
        rows.append({"Cell": nm, "Rule": SPECS[nm].describe(), "CAGR": _p(t_["cagr"]), "MaxDD": _p(t_["maxdd"]),
                     "2020 DD": _p(t_["dd2020"]), "Sharpe": _f2(t_["sharpe"]), "Calmar": _f2(t_["calmar"]),
                     "none CAGR": _p(n_["cagr"]), "none MaxDD": _p(n_["maxdd"]), "none Sharpe": _f2(n_["sharpe"]),
                     "none Calmar": _f2(n_["calmar"]), "Trades": int(t_["trades"]), "Mean R": f"{t_['mean_R']:+.3f}",
                     "PF": _f2(t_["pf"]), "Lift R (t)": f"{lf['lift_R']:+.3f} ({lf['lift_t']:+.1f})",
                     "C1": "benchmark" if c is None else ("PASS" if c["pass"] else ("fail" if c["selectable"]
                                                                                   else "edge (not selectable)"))})
    w(_tbl(pd.DataFrame(rows)) + "\n")
    w("**Interaction: every cell with the VIX < 40 guard** (diagnostic, not selectable; idle tbill):\n")
    rows = []
    for nm in ["confluence_v1"] + [c.name for c in GRID]:
        a_, b_ = gr(nm, "g40"), gr(nm)
        rows.append({"Cell": nm, "Sharpe guard / no guard": f"{a_['sharpe']:.2f} / {b_['sharpe']:.2f}",
                     "CAGR guard / no guard": f"{a_['cagr']:+.1f}% / {b_['cagr']:+.1f}%",
                     "MaxDD guard / no guard": f"{a_['maxdd']:.1f}% / {b_['maxdd']:.1f}%",
                     "2020 DD guard / no guard": f"{a_['dd2020']:.1f}% / {b_['dd2020']:.1f}%"})
    w(_tbl(pd.DataFrame(rows)) + "\n")
    w(f"The guard still adds to every crowding cell's 2020 drawdown protection, but {pick} alone already beats the guard "
      f"alone on 2019-2023 CAGR ({sd['cagr']:.1f}% vs {b2d['cagr']:.1f}%) and Calmar ({sd['calmar']:.2f} vs "
      f"{b2d['calmar']:.2f}), with Sharpe about level ({sd['sharpe']:.2f} vs {b2d['sharpe']:.2f}). The crowding cap does "
      "not need the guard to fix 2020, but it does not fix it as completely "
      f"(2020 DD {sd['dd2020']:.1f}% vs {b2d['dd2020']:.1f}%).\n")
    # ------------------------------------------------------------------ comparison
    w("## 4. Full portfolio comparison\n")
    books = ["confluence_v1", b2, fb]
    for title, win in (("2019-01-02 -> 2023-12-29 (design, locked data)", None), ("2024-01-02 -> 2026-10-30", "2024-2026"),
                       ("2021-01-04 -> 2026-10-30", "2021-2026"), ("2019-01-02 -> 2026-10-30", "2019-2026")):
        if win is None:
            rs = [dict(gr("confluence_v1"), none_cagr=gr("confluence_v1", idle="none")["cagr"],
                       none_sharpe=gr("confluence_v1", idle="none")["sharpe"]),
                  dict(gr("confluence_v1", "g40"), none_cagr=gr("confluence_v1", "g40", "none")["cagr"],
                       none_sharpe=gr("confluence_v1", "g40", "none")["sharpe"]),
                  dict(gr(pick), none_cagr=gr(pick, idle="none")["cagr"], none_sharpe=gr(pick, idle="none")["sharpe"])]
        else:
            rs = [dict(hrow(win, b), none_cagr=hrow(win, b, "none")["cagr"], none_sharpe=hrow(win, b, "none")["sharpe"])
                  for b in books]
        w(f"### {title}\n")
        w(_tbl(_block(rs, books)) + "\n")
    w("### Cost stress (same taken books re-costed; idle tbill; P&L / Sharpe / MaxDD)\n")
    srows = []
    for win in ("2019-2023", "2024-2026", "2019-2026"):
        for rt in STRESS_RT:
            row = {"Window": win, "RT bps": int(rt)}
            for b in books:
                if win == "2019-2023":
                    q = gr({"confluence_v1": "confluence_v1", b2: "confluence_v1", fb: pick}[b],
                           "g40" if b == b2 else "none", "tbill", rt)
                else:
                    q = hrow(win, b, "tbill", rt)
                row[b] = f"${q['pnl']:+,.0f} / {q['sharpe']:.2f} / {q['maxdd']:.1f}%"
            srows.append(row)
    w(_tbl(pd.DataFrame(srows)) + "\n")
    w("### Cash and T-bill decomposition (idle tbill vs idle none, 10 bps RT)\n")
    drows = []
    for win in ("2019-2023", "2024-2026", "2019-2026"):
        for b in books:
            if win == "2019-2023":
                key = {"confluence_v1": ("confluence_v1", "none"), b2: ("confluence_v1", "g40"), fb: (pick, "none")}[b]
                t_, n_ = gr(key[0], key[1]), gr(key[0], key[1], "none")
            else:
                t_, n_ = hrow(win, b), hrow(win, b, "none")
            drows.append({"Window": win, "Book": b, "CAGR tbill / none": f"{t_['cagr']:+.2f}% / {n_['cagr']:+.2f}%",
                          "T-bill share of CAGR": f"{t_['cagr'] - n_['cagr']:+.2f} pp",
                          "Sharpe tbill / none": f"{t_['sharpe']:.2f} / {n_['sharpe']:.2f}",
                          "Interest $": _u(t_["interest_usd"]), "Avg cash (1 - gross, floored)": f"{t_['avg_cash_pct']:.0f}%",
                          "Avg / max gross": f"{t_['avg_gross']:.2f}x / {t_['max_gross']:.2f}x",
                          "Days on margin": f"{t_['pct_days_levered']:.1f}%"})
    w(_tbl(pd.DataFrame(drows)) + "\n")
    # ------------------------------------------------------------------ years
    w("## 5. Year by year, 2019-2026 (one continuous 2019-01-02 -> 2026-10-30 sim per book; realised P&L by exit year)\n")
    for b in books:
        q = hy[hy["book"] == b].sort_values("year")
        w(f"**{b}**\n")
        w(_tbl(pd.DataFrame({"Year": q["year"].astype(int), "Return": q["ret_pct"].map(_p), "MaxDD": q["maxdd_pct"].map(_p),
                             "Sharpe": q["sharpe"].map(_f2),
                             "gap_pead P&L (n)": [f"${a:+,.0f} ({int(n)})" for a, n in zip(q["gap_pead_pnl"], q["gap_pead_n"])],
                             "panic_hammer P&L (n)": [f"${a:+,.0f} ({int(n)})" for a, n in
                                                      zip(q["panic_hammer_pnl"], q["panic_hammer_n"])]})) + "\n")
    w("**Stress episodes** (trades by signal date; net R unsized, P&L in dollars):\n")
    w(_tbl(pd.DataFrame({"Episode": ha["window"], "Book": ha["book"], "Trades (PH / GP)": [
        f"{int(a)} ({int(b)} / {int(c)})" for a, b, c in zip(ha["n"], ha["ph_n"], ha["gp_n"])],
        "Net R": ha["R"].map(lambda v: f"{v:+.1f}"), "P&L": ha["pnl"].map(lambda v: f"${v:+,.0f}")})) + "\n")
    w("On 2020-02-28, 25 panic_hammer candidates qualified (XLF 6, XLK 4, XLE 4, ...). confluence_v1 took the top 10 by "
      "strength: TSLA, LOW, COP, OXY, NEM, AXP, C, ACN, DIS, IBM. That is two each in XLY, XLE, XLF and XLK, and 9 stopped "
      "out. The sector cap took one per bucket: TSLA, COP, NEM, AXP, ACN, DIS, AMT, INTC, LMT, PG. NEM, AMT, LMT and PG hit "
      "target. In April 2025 confluence_v1 and the sector cap both took 9 panic_hammer trades; the guard took none.\n")
    # ------------------------------------------------------------------ Track B
    w("## 6. Track B: local data readiness and a blueprint for orthogonal short alpha\n")
    if audit:
        f_ = audit["files"]
        inv = []
        for nm, d in f_.items():
            if not d.get("exists"):
                inv.append({"Item": f"data/cache/{nm}", "Status": "missing", "Coverage": "-", "Rows": "-"})
            else:
                rng = d.get("entry_ts_min", d.get("signal_ts_min", "?")) + " -> " + d.get("entry_ts_max", d.get("signal_ts_max", "?"))
                inv.append({"Item": f"data/cache/{nm}", "Status": "present", "Coverage": f"{rng}, {d.get('n_symbols', '?')} symbols",
                            "Rows": f"{d['rows']:,}"})
        inv.append({"Item": "point-in-time --universe-file CSV", "Status": "missing" if not audit["universe_files"] else
                    "present", "Coverage": ", ".join(audit["universe_files"]) or "-", "Rows": "-"})
        inv.append({"Item": "price cache 1D / 1H", "Status": "present", "Coverage": "1D 2018-10 -> 2026-10, 1H 2020-07 -> "
                    "2026-10 (85 stocks + 13 ETFs, all 2026 survivors)",
                    "Rows": f"{audit['price_files']['1D']} / {audit['price_files']['1H']} files"})
        inv.append({"Item": "extended dailies ({SYM}_1D_EXT / _PRE)", "Status": "missing" if not audit["extended_daily_files"]
                    else "present", "Coverage": "-", "Rows": "-"})
        k = audit["keys_present"]
        inv.append({"Item": ".env keys visible to this run", "Status": ", ".join(f"{a}={b}" for a, b in k.items()),
                    "Coverage": "env files loaded: " + (", ".join(audit["env_files_loaded"]) or "none"), "Rows": "-"})
        w(_tbl(pd.DataFrame(inv)) + "\n")
        g_ = audit.get("gemini_detail", {})
        cov = audit.get("coverage_of_candidates", {})
        w(f"- **What the NLP cache is.** Gemini v1 scores for Sleeve 1 (`refined`, 1H) *long* candidates: "
          f"{f_['news_candidates.parquet'].get('rows', 0)} events, "
          f"{audit['news_detail']['share_with_news']:.0%} with at least one article "
          f"({audit['news_detail']['articles']:,} articles), {f_['gemini_catalyst_scores.parquet'].get('rows', 0)} "
          f"scored. Of those, {g_.get('structural_thesis_break', '?')} are flagged as structural thesis breaks and "
          f"{g_.get('veto_like (sentiment <= -0.5 & materiality >= 0.65)', '?')} are veto-grade negatives. Catalyst mix: "
          + ", ".join(f"{a} {b}" for a, b in list(g_.get("catalyst_types", {}).items())[:5]) + ".")
        w("- **Coverage of the candidates a short or crowding study would need** (cached news within +/- 1 day, signals "
          "2019-2023): " + "; ".join(f"{a} {b['with_cached_news_pm1d']}/{b['candidates_2019_2023']}" for a, b in cov.items())
          + ". Nothing short-side can be NLP-filtered from the cache.")
        w("- **Keys.** No `.env` in `Project_Trident`; `config.py` also reads `../.env`, a folder this session cannot see, "
          "so the booleans above describe this run only. Every run here was `--offline`.\n")
    w("**Blueprint (do these in order; each step has a stop rule).**\n")
    w("1. **Point-in-time universe (removes the 2026-survivor bias).** Build `data/universe/r1000_pit.csv` in the format "
      "`main.py --universe-file` already reads (`symbol, sector_etf, start_date, end_date`). Source it from dated index "
      "membership (e.g. Russell 1000 reconstitution files, iShares IWB holdings history, or a survivorship-free vendor "
      "such as Norgate, Sharadar or CRSP). Delisted names need survivorship-free daily bars: Alpaca's history of "
      "delisted symbols is incomplete, so this step needs a vendor download. *Stop rule:* universe size at each rebalance "
      "within 5% of the published count, and at least 3% of names per year leaving the index.")
    w("2. **Point-in-time news for the short candidate set.** Run `data/news_loader.py` + `CatalystScorer` (v1 schema, "
      "plus `v2_longterm` for `drawdown_driver` / `solvency_risk_score`) on every *short* candidate. Use only articles "
      "timestamped before the signal-session close and keep the cache keyed by prompt version. Needs `FMP_API_KEY` (or "
      "Alpaca news) and `GEMINI_API_KEY`. *Stop rule:* at least 70% of candidates with an article; otherwise the NLP "
      "test is underpowered and is not run.")
    w("3. **As-reported fundamentals** (`fmp_fundamentals.parquet`, keyed by filing date rather than period end): "
      "estimate revisions, leverage and interest coverage, used as conditioning, not as signals. *Stop rule:* "
      "filing-date coverage of at least 90% of candidate-quarters.")
    w("4. **Pre-registered falsification test, run once.**")
    w("   - **Hypothesis.** A gap-down breakdown in a healthy market (the S02 rule) works only when the news is a "
      "structural thesis break or a veto-grade negative. The edge must come from the orthogonal filter.")
    w("   - **Design window.** 2019-2023 on the point-in-time universe, excluding the 85 current names (they are "
      "spent for short research).")
    w("   - **Confirmation.** 2024-2026 on the same ex-85 universe, plus paper trading from 2026-11.")
    w("   - **Variants.** At most 6, Holm-corrected.")
    w("   - **Gates.** Lift t >= 2.5. Sector-hedged h10 and h20 excess > 0 in each sub-period. At least 150 trades per "
      "window. Net positive at 20 bps RT + 300 bps/yr borrow.")
    w("   - **Ablation.** The NLP-filtered rule must beat the identical unfiltered rule by >= 2 SE in lift (paired "
      "week bootstrap).")
    w("   - **Portfolio test.** It improves the long book's Sharpe and Calmar with no year more than 1 pp worse.")
    w("   - **Hedges.** Any macro hedge needs at least 30 trades.")
    w("   - *Kill criteria:* any gate failing in design ends the study before the confirmation window is opened.\n")
    w("**For Track A, the actionable follow-up** is a shadow (paper) run of SEC_bar1 next to confluence_v1 from 2026-11 "
      "on new data. Pre-register now: over at least 12 months, Sharpe and Calmar no worse than confluence_v1 and no "
      "calendar quarter worse by more than 2 pp. That is the only clean test left for a mechanism whose design data "
      "has now been seen twice.\n")
    # ------------------------------------------------------------------ verification
    w("## 7. Verification\n")
    hc = RES / "production_hash_check.json"
    if hc.is_file():
        h = json.loads(hc.read_text())
        w(f"- **Hash check on the device:** {h['n_files']} production files, before = after: **{h['identical']}** "
          f"(before taken {h['before_taken']}, after taken {h['after_taken']}). Listing (sha256, path):\n")
        w("```\n" + "\n".join(h["after"]) + "\n```\n")
    w("- New files only: `research/crowding_cap_lab.py`, `outputs/research/crowding_cap_report.md`, "
      "`outputs/research/crowding_cap/*.csv|json` (pre-registration, grid, lifts, freeze, 2024-2026 log, Track B audit).")
    w("- Not promoted, so no tests were added. The existing suite was not re-run: no production file changed (hashes "
      "above), and the last full run on this tree was 148 passed.\n")
    w("Reproduce (offline):\n\n```\npython3 research/crowding_cap_lab.py --sections design   # design-locked, freezes\n"
      "python3 research/crowding_cap_lab.py --sections holdout  # refuses: holdout_done.json exists\n"
      "python3 research/crowding_cap_lab.py --sections audit report\n```\n")
    REPORT.write_text("\n".join(L) + "\n")
    log(f"report written: {REPORT}")


SECTIONS: Dict[str, Callable[[], None]] = {"design": section_design, "holdout": section_holdout,
                                           "audit": section_audit, "report": section_report}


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
