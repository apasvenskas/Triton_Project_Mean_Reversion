"""wide_universe_lab: Recommendation #4 - does widening the confluence book from the 85 benchmark stocks to a
170-300-name point-in-time universe, with the SEC_bar1 sector crowding cap, improve the portfolio AND show real edge
on the newly added (ex-85) stocks? Research only: nothing here edits production code.

Needs the isolated cache built by research/wide_universe_fetch.py (data/cache_wide/ + data/universe/wide_pit.csv).

    python research/wide_universe_lab.py --sections preflight   # data checks + B1/B2 parity on the 85 (must match)
    python research/wide_universe_lab.py --sections design      # PRE-REGISTER -> 2019-2023 grid + ex-85 edge -> FREEZE
    python research/wide_universe_lab.py --sections holdout     # ONE-SHOT 2024-2026 / 2019-2026 + gates W0-W3 + verdict
    python research/wide_universe_lab.py --sections report      # outputs/research/wide_universe_report.md
    python research/wide_universe_lab.py --sections all         # the four in order

Method (fixed in the pre-registration before any wide-universe metric exists)
-------------------------------------------------------------------------
* Signals: the frozen confluence_v1 scanners (gap_pead: gap >= 1.5 ATR, green bar, volume >= vol_surge_min x 20d
  median; panic_hammer unchanged), $50M liquidity floor, $10 price floor, SL 2.0 / TP 3.0 ATR / 20 sessions, 1D path.
  Candidates outside a symbol's wide_pit.csv membership window are dropped (main.py's universe_member_mask).
* Book: research twin of combine_sleeves + apply_portfolio_caps (crowding_cap_lab.crowd_walk, verified identical to
  combine_sleeves(CONFLUENCE_PORTFOLIO) at run time) with the per-bar sector cap. Same-bar ranking signal_strength
  desc, then symbol; a blocked entry never occupies a slot. Every decision uses earlier accepted trades only.
* Grid (2019-2023 only, bars truncated at 2023-12-29): sleeves {GP+PH, GP} x vol_surge_min {2.0, 2.5, 3.0} x caps
  {SEC_bar1, SEC_max1, UNCAP} x max_concurrent {10, 12, 15} = 54 cells, idle tbill + none, 10 / 20 / 30 bps RT.
* Benchmarks: B1 = confluence_v1 on the 85, B2 = SEC_bar1 on the 85 (recomputed here from byte-identical bars and
  asserted equal to outputs/research/crowding_cap_report.md).
* ex-85 validation: pre-cap labelled signals on the new names only; k >= 20 matched random entries per symbol x
  period (same eligible pool, membership, geometry, costs); week-clustered t; SPY- and sector-hedged forward excess
  at h = 5 / 10 / 20 sessions. 2019-2023 is computed at design time; 2024-2026 only in the one-shot holdout.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass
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
from backtest.portfolio_sim import combine_sleeves, restate_costs, sleeve_candidates  # noqa: E402
from data.alpaca_loader import (AlpacaLoader, load_universe_file, load_vix_daily,  # noqa: E402
                                universe_is_point_in_time, universe_member_mask)
from research import crowding_cap_lab as CC  # noqa: E402
from research import short_alpha_lab as SA  # noqa: E402
from research.cagr30_diagnostic import cluster_mean_se  # noqa: E402

OUT = ROOT / "outputs" / "research"
RES = OUT / "wide_universe"
CACHE = RES / "_cache"
REPORT = OUT / "wide_universe_report.md"
START, LOCK_END, HOLD_START, FULL_END = SA.START, SA.LOCK_END, SA.HOLD_START, SA.FULL_END
FETCH_START = SA.FETCH_START
SEED = 20261118
PORT = CC.PORT                        # confluence_v1: 10 concurrent, 2 per sector, by signal_strength
SIM_TBILL = CC.SIM_TBILL              # 1%/R, idle tbill, 2x gross cap
SIM_NONE = CC.SIM_NONE                # pure trading
COSTS = config.COSTS                  # 10 bps RT
STRESS_RT = (10.0, 20.0, 30.0)
ETFS = [config.MARKET_BENCHMARK] + list(config.SECTOR_ETFS)
CORE: List[str] = sorted(config.UNIVERSE)

ARCHS = ("GP+PH", "GP")
VOLS = (2.0, 2.5, 3.0)
CONCS = (10, 12, 15)
CAPS: Dict[str, CC.Crowd] = {
    "SEC_bar1": CC.Crowd("SEC_bar1", "sector", max_per_sector=2, bar_sector=1),
    "SEC_max1": CC.Crowd("SEC_max1", "sector", max_per_sector=1),
    "UNCAP": CC.Crowd("UNCAP", "control", max_per_sector=2),
}
RISKS = (0.01, 0.0125, 0.015)
MAXDD_LIMIT = -21.0                   # MaxDD must not be worse than -21%
YEAR_TOL_PP = 2.0                     # no calendar year trailing B1 by more than 2 pp
W1_MIN_T = 2.0                        # pooled 2019-2026 ex-85 matched-random lift t
SKIP_FRAC_MAX, SCALED_FRAC_MAX = 0.02, 0.10   # "not clipping excessively on the 2x gross cap"
RISK_SHARPE_TOL = 0.05
EXPECTED_END_EQ = {"B1": {"2019-2023": 142634.0, "2019-2026": 256365.28},       # crowding_cap_report.md
                   "B2": {"2019-2023": 153113.0, "2019-2026": 264315.38}}
WINDOWS = {"2019-2023": (START, LOCK_END), "2024-2026": (HOLD_START, FULL_END), "2021-2026": ("2021-01-04", FULL_END),
           "2019-2026": (START, FULL_END)}
SIG_WINDOWS = {"2019-2023": ("pre", "design"), "2024-2026": ("holdout",), "2019-2026": ("pre", "design", "holdout")}
PROD_FILES = [
    "backtest/__init__.py", "backtest/portfolio_sim.py", "backtest/triple_barrier_engine.py", "config.py",
    "data/__init__.py", "data/alpaca_loader.py", "data/fundamentals_loader.py", "data/news_loader.py",
    "features/__init__.py", "features/divergence_scanner.py", "features/nlp_catalyst_stub.py", "features/text_scrubber.py",
    "main.py", "models/__init__.py", "models/ml_pipeline_stub.py", "pytest.ini", "requirements.txt",
    "research/cagr30_diagnostic.py", "research/confluence_v1.py", "research/phase3_tournament.py",
    "research/swing_v2_lab.py", "research/swing_v2_scorecard.py", "research/swing_v2_sweep.py",
    "tests/__init__.py", "tests/conftest.py", "tests/test_barrier_engine.py", "tests/test_confluence.py",
    "tests/test_loader.py", "tests/test_lookahead.py", "tests/test_ml_folds.py", "tests/test_nlp_longterm.py",
    "tests/test_scanner_parity.py", "tests/test_sleeve1_regression.py", "tests/test_swing_v2.py",
]

# runtime state (set by setup())
RUN: dict = {}
log = SA.log


@dataclass(frozen=True)
class Cell:
    arch: str
    vol: float
    caps: str
    conc: int

    @property
    def name(self) -> str:
        return f"{self.arch}/v{self.vol:.1f}/{self.caps}/c{self.conc}"

    @staticmethod
    def parse(name: str) -> "Cell":
        a, v, c, k = name.split("/")
        return Cell(a, float(v[1:]), c, int(k[1:]))


CELLS: List[Cell] = [Cell(a, v, c, k) for a in ARCHS for v in VOLS for c in CAPS for k in CONCS]


def neighbours(c: Cell) -> List[Cell]:
    """Adjacent cells along the two ordinal axes (vol_surge_min, max_concurrent), everything else fixed."""
    out = []
    vi, ki = VOLS.index(c.vol), CONCS.index(c.conc)
    for j in (vi - 1, vi + 1):
        if 0 <= j < len(VOLS):
            out.append(dataclasses.replace(c, vol=VOLS[j]))
    for j in (ki - 1, ki + 1):
        if 0 <= j < len(CONCS):
            out.append(dataclasses.replace(c, conc=CONCS[j]))
    return out


PREREG = {
    "written": None,
    "note": "Fixed before any wide-universe metric was computed; never edited afterwards.",
    "benchmarks": {"B1": "confluence_v1 on the 85 (gap_pead vol 2.0 + panic_hammer, 10 concurrent, 2 per sector)",
                   "B2": "SEC_bar1 on the 85 (same + max 1 new entry per sector bucket per bar)"},
    "grid": {"sleeves": list(ARCHS), "vol_surge_min": list(VOLS), "caps": {k: v.describe() for k, v in CAPS.items()},
             "max_concurrent": list(CONCS), "cells": len(CELLS)},
    "fixed": "gap >= 1.5 ATR + green bar (gap_pead), panic_hammer unchanged, $50M / $10 floors, SL 2.0 / TP 3.0 ATR / "
             "20 sessions, 1%/R, 2x gross cap; idle tbill (headline) and none (pure trading); 10 bps RT, 20 / 30 stress",
    "design_window": "2019-01-02 -> 2023-12-29 on bars truncated at 2023-12-29",
    "design_gates": {
        "D1": f"CAGR, Sharpe, Calmar strictly above max(B1, B2) and MaxDD >= {MAXDD_LIMIT}% (idle tbill, 10 bps)",
        "D2": "idle none CAGR and Sharpe strictly above max(B1, B2)",
        "D3": "at 20 bps RT: P&L > 0 and CAGR, Sharpe, Calmar strictly above max(B1, B2) at 20 bps",
        "D4": "avg_open_positions and avg_gross_leverage above max(B1, B2); pct_hours_flat below min(B1, B2)",
        "D5": "ex-85 pre-cap signals of the cell's sleeves (2019-2023): mean_R > 0, matched-random lift_R > 0, "
              "sector-hedged h=20 excess > 0, mean_R at 20 bps RT > 0",
        "D6": f"plateau: every adjacent vol / max_concurrent cell beats max(B1, B2) on Sharpe and Calmar with MaxDD >= "
              f"{MAXDD_LIMIT}%",
    },
    "selection": "among cells passing D1-D6: highest neighbour-averaged 2019-2023 Sharpe (cell + adjacent cells, 3 dp); "
                 "ties -> GP+PH over GP, lower vol_surge_min, SEC_bar1 > SEC_max1 > UNCAP, lower max_concurrent. "
                 "No pass -> 'best attempt' (highest neighbour-averaged Sharpe), reported, never promoted",
    "risk_rule": f"after selection, on 2019-2023: largest risk_pct in {list(RISKS)} with MaxDD >= {MAXDD_LIMIT}%, 2020 "
                 f"intra-year MaxDD >= {MAXDD_LIMIT}% and Sharpe >= Sharpe at 1%/R - {RISK_SHARPE_TOL}. Production "
                 "uses it only if it also passes W3; otherwise 1%/R",
    "holdout_gates": {
        "W0": "data integrity: point-in-time membership history available (pit_source not the curated static "
              "fallback), core-85 bars byte-identical to data/cache, B1 / B2 parity, data/cache unchanged",
        "W1": "ex-85 pre-cap signals of the frozen spec: mean_R > 0, lift_R > 0, sector-hedged h=20 excess > 0 and "
              "mean_R at 20 bps > 0 in BOTH 2019-2023 (frozen at design) and 2024-2026; pooled 2019-2026 lift t >= "
              f"{W1_MIN_T}",
        "W2": "2019-2026 (idle tbill, 10 bps): avg_open_positions and avg_gross_leverage above max(B1, B2), "
              f"pct_hours_flat below min(B1, B2), skipped_by_leverage_cap <= {SKIP_FRAC_MAX:.0%} of trades and entries "
              f"scaled down by the cap <= {SCALED_FRAC_MAX:.0%}",
        "W3": f"2019-2026 at 10 AND 20 bps RT: CAGR, Sharpe, Calmar strictly above B1 and B2, MaxDD >= {MAXDD_LIMIT}%; "
              f"idle none CAGR and Sharpe above B1 and B2; no calendar year 2019-2026 trailing B1 by > {YEAR_TOL_PP} pp; "
              "the frozen cell passed the design plateau (D6)",
    },
    "verdict": "PROMOTED (confluence_wide) only if the frozen cell passed D1-D6 and W0-W3 all pass; otherwise "
               "DISCARDED (production code untouched)",
    "holdout_caveat": "gap_pead / panic_hammer and their geometry came from a screen that saw 2019-2026 on the 85, and "
                      "B1 / B2 were already reported on 2024-2026. On the core 85, 2024-2026 is a confirmation run. On "
                      "the ex-85 names no metric of any period has been computed before this study.",
}


# --------------------------------------------------------------------------------------
# I/O, hashes
# --------------------------------------------------------------------------------------
def _jd(o):
    return SA._jd(o)


def save(name: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RES / f"{name}.csv", index=False)
    else:
        tmp = RES / f"{name}.json.tmp"
        tmp.write_text(json.dumps(obj, indent=2, default=_jd))
        tmp.replace(RES / f"{name}.json")


def load(name: str):
    p = RES / f"{name}.csv"
    return pd.read_csv(p) if p.is_file() else json.loads((RES / f"{name}.json").read_text())


def has(name: str) -> bool:
    return (RES / f"{name}.csv").is_file() or (RES / f"{name}.json").is_file()


def pk_save(name: str, obj) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def pk_load(name: str):
    p = CACHE / f"{name}.pkl"
    if not p.is_file():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def script_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def prod_hashes() -> Dict[str, Optional[str]]:
    return {f: (sha256_file(ROOT / f) if (ROOT / f).is_file() else None) for f in PROD_FILES}


def record_prod_hashes(stage: str) -> dict:
    """Append a snapshot of the 34 production files; compare with the first snapshot of this study."""
    p = RES / "production_hash_check.json"
    hist = json.loads(p.read_text()) if p.is_file() else {"snapshots": []}
    snap = {"stage": stage, "taken": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "hashes": prod_hashes()}
    hist["snapshots"].append(snap)
    first = hist["snapshots"][0]["hashes"]
    hist["n_files"] = len(PROD_FILES)
    hist["identical_to_first"] = all(s["hashes"] == first for s in hist["snapshots"])
    save("production_hash_check", hist)
    return hist


# --------------------------------------------------------------------------------------
# Universe + data
# --------------------------------------------------------------------------------------
def setup(args) -> None:
    cache_dir = Path(args.cache_dir)
    cache_dir = cache_dir if cache_dir.is_absolute() else ROOT / cache_dir
    uni = Path(args.universe_file)
    uni = uni if uni.is_absolute() else ROOT / uni
    RUN.update(cache_dir=cache_dir.resolve(), universe_file=uni.resolve())
    if cache_dir.resolve() == Path(config.DATA_CACHE_DIR).resolve():
        raise SystemExit("--cache-dir must be the isolated wide cache, not data/cache")
    if not uni.is_file() or not cache_dir.is_dir():
        raise SystemExit(f"wide universe data missing: {uni} / {cache_dir}. Run research/wide_universe_fetch.py first.")
    u = load_universe_file(uni)
    for row in u.dropna(subset=["sector_etf"]).itertuples(index=False):   # same as main.py --universe-file
        if row.symbol not in config.UNIVERSE:
            config.SECTOR_OVERRIDES[row.symbol] = row.sector_etf
    syms = list(dict.fromkeys(u["symbol"]))
    missing_core = sorted(set(CORE) - set(syms))
    if missing_core:
        raise SystemExit(f"wide_pit.csv lacks core names: {missing_core}")
    RUN.update(universe=u, symbols=syms, ex85=[s for s in syms if s not in config.UNIVERSE],
               universe_sha=sha256_file(uni))


def make_loader() -> AlpacaLoader:
    return AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=RUN["cache_dir"], offline=True,
                        feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT,
                        intraday_minutes=config.INTRADAY_FETCH_MINUTES,
                        alpaca_daily_start=config.ALPACA_DAILY_HISTORY_START)


def load_daily_wide(end: str) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Daily bars of the wide universe + ETFs from data/cache_wide, nothing after `end` (asserted)."""
    daily_start = (pd.Timestamp(START) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS_DAILY)).strftime("%Y-%m-%d")
    want = RUN["symbols"] + ETFS
    d1 = make_loader().get_daily_universe(want, min(daily_start, FETCH_START), end, refresh=False, warn_short=False)
    miss_core = [s for s in CORE + ETFS if s not in d1]
    assert not miss_core, f"missing core / ETF daily bars in {RUN['cache_dir']}: {miss_core}"
    miss_ex = [s for s in RUN["ex85"] if s not in d1]
    last = max(SA._last_date(v) for v in d1.values())
    assert last <= pd.Timestamp(end), f"bars after {end}: {last}"
    vix = load_vix_daily(config.VIX_CACHE_FILE)               # data/cache/vix_daily.parquet, read-only
    vix = vix[vix.index <= pd.Timestamp(end)]
    RUN["ex85_missing_bars"] = miss_ex
    log(f"daily bars: {len(d1)} tickers ({len(RUN['ex85']) - len(miss_ex)} ex-85 with bars, {len(miss_ex)} without), "
        f"last session {last.date()} (lock {end})")
    return d1, vix


def gp_profile(vol: float):
    return dataclasses.replace(config.SCANNER_PROFILES["gap_pead"], vol_surge_min=float(vol))


def scan_label(d1, vix, paths, prof, end) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """One sleeve's scan over the wide universe -> labelled events (membership-filtered) and, for gap_pead, the
    random-entry pool built from the same feature frames (same eligibility, same ATR)."""
    syms = [s for s in RUN["symbols"] if s in d1]
    feats, cands, elig = main.scan_universe(syms, {}, d1, prof, START, end, vix_daily=vix, daily_core_start=FETCH_START,
                                            require_1h=False)
    n_raw = len(cands)
    if len(cands):
        cands = cands[universe_member_mask(cands["symbol"], cands["signal_session"], RUN["universe"])].reset_index(drop=True)
    ev = SA.label_events(cands, paths, config.CONFLUENCE_BARRIERS, config.CONFLUENCE_PORTFOLIO)
    log(f"  {prof.signal_mode} vol>={prof.vol_surge_min if prof.signal_mode == 'gap_pead' else '-'}: {n_raw} raw "
        f"candidates, {len(cands)} inside membership, {len(sleeve_candidates(ev)) if len(ev) else 0} pre-cap trades")
    pool = entry_pool(feats, elig) if prof.signal_mode == "gap_pead" else None
    return ev, pool


def wide_events(d1, vix, paths, end: str) -> dict:
    """{'gap_pead@2.0': ev, 'gap_pead@2.5': ev, 'gap_pead@3.0': ev, 'panic_hammer': ev, 'pool': random-entry pool}."""
    key = f"events_{end}_{RUN['universe_sha'][:12]}_{script_hash()}"
    got = pk_load(key)
    if got is not None:
        log(f"  events from cache ({key})")
        return got
    out = {}
    for v in VOLS:
        ev, pool = scan_label(d1, vix, paths, gp_profile(v), end)
        out[f"gap_pead@{v:.1f}"] = ev
        if v == VOLS[0]:
            out["pool"] = pool
    out["panic_hammer"], _ = scan_label(d1, vix, paths, config.SCANNER_PROFILES["panic_hammer"], end)
    pk_save(key, out)
    return out


def entry_pool(feats: Dict[str, pd.DataFrame], elig: Dict[str, pd.Series]) -> pd.DataFrame:
    """Random-entry pool: every eligible (liquid, priced, ATR-ready) session inside the symbol's membership window,
    entered at the next session's open with that session's ATR (main.scan_universe eligibility, as for B1 / B2)."""
    parts = []
    for sym, f in feats.items():
        sess = f["session"]
        nxt = sess.shift(-1)
        sel = elig[sym].reindex(f.index).fillna(False).to_numpy(bool) & nxt.notna().to_numpy()
        idx = np.flatnonzero(sel)
        if not len(idx):
            continue
        idx = idx[universe_member_mask([sym] * len(idx), sess.iloc[idx].to_numpy(), RUN["universe"])]
        if not len(idx):
            continue
        parts.append(pd.DataFrame({"symbol": sym, "signal_session": pd.DatetimeIndex(sess.iloc[idx].to_numpy()),
                                   "entry_session": nxt.iloc[idx].to_numpy(),
                                   "atr_at_signal": f["atr"].to_numpy(float)[idx]}))
    pool = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["symbol", "signal_session", "entry_session", "atr_at_signal"])
    pool["period"] = pool["signal_session"].map(SA.PERIOD_FN) if len(pool) else []
    return pool


def signal_set(EV: dict, arch: str, vol: float, symbols=None) -> Dict[str, pd.DataFrame]:
    keep = None if symbols is None else set(symbols)
    out = {"gap_pead": EV[f"gap_pead@{vol:.1f}"]}
    if arch == "GP+PH":
        out["panic_hammer"] = EV["panic_hammer"]
    if keep is not None:
        out = {k: v[v["symbol"].isin(keep)] for k, v in out.items()}
    return {k: v for k, v in out.items() if v is not None and len(v)}


def precap(ev_by_sleeve: Dict[str, pd.DataFrame], symbols=None) -> pd.DataFrame:
    parts = [sleeve_candidates(v).assign(sleeve=k) for k, v in ev_by_sleeve.items()]
    s = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if symbols is not None and len(s):
        s = s[s["symbol"].isin(set(symbols))]
    return s.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Books and sims
# --------------------------------------------------------------------------------------
def build_book(ev: Dict[str, pd.DataFrame], crowd: CC.Crowd, conc: int) -> pd.DataFrame:
    b = combine_sleeves(ev, None, sector_of=config.cap_group_for)
    return CC.crowd_walk(b, crowd, conc)


def assert_twin(ev: Dict[str, pd.DataFrame]) -> dict:
    ours = build_book(ev, CAPS["UNCAP"], PORT.max_concurrent_positions)
    ours = ours[ours["taken"]]
    ref = combine_sleeves(ev, PORT, sector_of=config.cap_group_for)
    ref = ref[ref["taken"]]
    key = lambda d: set(zip(d["sleeve"], d["symbol"], pd.to_datetime(d["entry_ts"], utc=True)))  # noqa: E731
    ok = key(ours) == key(ref)
    assert ok, "crowd_walk(UNCAP, 10) diverges from combine_sleeves(CONFLUENCE_PORTFOLIO)"
    return {"walk": int(len(ours)), "combine_sleeves": int(len(ref)), "identical": bool(ok)}


def sim(book: pd.DataFrame, paths: dict, w0: str, w1: str, rt: float = 10.0, idle: str = "tbill",
        risk: float = 0.01) -> Tuple[dict, pd.Series, pd.DataFrame]:
    tk = book[book["taken"]].copy()
    cp = dataclasses.replace(COSTS, cost_bps_per_side=rt / 2.0)
    if rt != 10.0:
        tk = restate_costs(tk, cp)
    sp = dataclasses.replace(SIM_TBILL if idle == "tbill" else SIM_NONE, risk_pct=float(risk))
    res = CC.run_sim(tk, paths, w0, w1, sp, cp)
    row, adj, t = CC.metrics(res, paths)
    inwin = SA.in_window(book, w0, w1)
    n_tr = max(int(len(t)), 1)
    row.update({"pct_hours_flat": 100.0 * float((res.n_open == 0).mean()),
                "skipped_lev": int(res.trades["skipped"].sum()) if len(res.trades) else 0,
                "scaled_entries": int((t["lev_scale"].astype(float) < 0.999).sum()) if len(t) else 0,
                "cap_blocked": int(inwin["cap_blocked"].sum()) if len(inwin) else 0,
                "cross_blocked": int(inwin["cross_blocked"].sum()) if len(inwin) else 0,
                "candidates": int(len(inwin))})
    row["skipped_frac"] = row["skipped_lev"] / n_tr
    row["scaled_frac"] = row["scaled_entries"] / n_tr
    for k in ("dd2020",):
        row.setdefault(k, np.nan)
    return {"idle": idle, "rt_bps": rt, "risk_pct": risk, **row}, adj, t


def sim_grid(book, paths, w0, w1, risk=0.01) -> List[dict]:
    rows = []
    for idle in ("tbill", "none"):
        for rt in STRESS_RT:
            r, _, _ = sim(book, paths, w0, w1, rt, idle, risk)
            rows.append(r)
    return rows


def pick(rows: pd.DataFrame, idle="tbill", rt=10.0, **kw) -> dict:
    q = rows[(rows["idle"] == idle) & (rows["rt_bps"] == rt)]
    for k, v in kw.items():
        q = q[q[k] == v]
    assert len(q) == 1, f"pick({idle}, {rt}, {kw}) -> {len(q)} rows"
    return q.iloc[0].to_dict()


# --------------------------------------------------------------------------------------
# ex-85 signal validation
# --------------------------------------------------------------------------------------
def make_bank(EV: dict, paths: dict, d1, vix) -> pd.DataFrame:
    pool = EV["pool"]
    union = pd.concat([precap({"gap_pead": EV[f"gap_pead@{VOLS[0]:.1f}"]}), precap({"panic_hammer": EV["panic_hammer"]})],
                      ignore_index=True)
    need = {cell: max(SA.MIN_CELL, SA.K_RANDOM * len(g)) for cell, g in union.groupby(["symbol", "period"])}
    bank = SA.draw_bank(pool, need, paths, config.CONFLUENCE_BARRIERS, SEED, direction=1)
    log(f"  random bank: {len(bank):,} labelled entries over {len(need)} symbol x period cells (k >= {SA.K_RANDOM})")
    return bank


def signal_rows(s: pd.DataFrame, paths: dict, bank: pd.DataFrame, label: str, group: str,
                windows=("2019-2023", "2024-2026", "2019-2026")) -> List[dict]:
    rows = []
    if s is None or s.empty:
        return [{"set": label, "group": group, "window": w, "n": 0} for w in windows]
    s = s.reset_index(drop=True)
    cells = SA.cells_from(bank, s) if len(bank) else pd.DataFrame()
    t = (s.merge(cells, on=["symbol", "period"], how="left") if len(cells)
         else s.assign(base_R=np.nan, base_sd=np.nan, base_n=np.nan, base_R_stress=np.nan))
    t = t.join(SA.fwd_returns(s, paths))
    t["net_R_20"] = restate_costs(t, dataclasses.replace(COSTS, cost_bps_per_side=10.0))["net_R"].to_numpy(float)
    for win in windows:
        q = t[t["period"].isin(SIG_WINDOWS[win])]
        if q.empty:
            rows.append({"set": label, "group": group, "window": win, "n": 0})
            continue
        wk = SA.week_of(q["entry_ts"])
        mu, se, _ = cluster_mean_se(q["net_R"], wk)
        row = {"set": label, "group": group, "window": win, "n": int(len(q)), "symbols": int(q["symbol"].nunique()),
               "win_pct": 100 * float((q["net_R"] > 0).mean()), "mean_R": float(q["net_R"].mean()),
               "mean_R_t": mu / se if se else np.nan, "mean_R_20": float(q["net_R_20"].mean()),
               "avg_hold_days": float(((q["exit_ts"] - q["entry_ts"]).dt.total_seconds() / 86400).mean())}
        row.update(SA.lift_stats(q))
        for h in SA.HORIZONS:
            for nm, x in (("ex_spy", q[f"stk_{h}"] - q[f"spy_{h}"]), ("ex_sec", q[f"stk_{h}"] - q[f"sec_{h}"]),
                          ("raw", q[f"stk_{h}"])):
                m_, s_, _ = cluster_mean_se(x.to_numpy(float), wk)
                row[f"{nm}_{h}"] = 100 * m_ if np.isfinite(m_) else np.nan
                row[f"{nm}_{h}_t"] = m_ / s_ if s_ else np.nan
        rows.append(row)
    return rows


def validation_table(EV: dict, paths: dict, bank: pd.DataFrame, windows) -> pd.DataFrame:
    rows = []
    ex, core = RUN["ex85"], CORE
    for v in VOLS:
        gp = {"gap_pead": EV[f"gap_pead@{v:.1f}"]}
        both = signal_set(EV, "GP+PH", v)
        for grp, syms in (("ex85", ex), ("core85", core)):
            rows += signal_rows(precap(gp, syms), paths, bank, f"gap_pead v{v:.1f}", grp, windows)
            rows += signal_rows(precap(both, syms), paths, bank, f"GP+PH v{v:.1f}", grp, windows)
    for grp, syms in (("ex85", ex), ("core85", core)):
        rows += signal_rows(precap({"panic_hammer": EV["panic_hammer"]}, syms), paths, bank, "panic_hammer", grp, windows)
    return pd.DataFrame(rows)


def ex85_ok(row: dict) -> Dict[str, bool]:
    g = lambda k: row.get(k, np.nan)  # noqa: E731
    fin = lambda x: x is not None and np.isfinite(x)  # noqa: E731
    return {"mean_R": bool(fin(g("mean_R")) and g("mean_R") > 0), "lift_R": bool(fin(g("lift_R")) and g("lift_R") > 0),
            "ex_sec_20": bool(fin(g("ex_sec_20")) and g("ex_sec_20") > 0),
            "mean_R_20bps": bool(fin(g("mean_R_20")) and g("mean_R_20") > 0)}


def sig_label(cell: Cell) -> str:
    return f"{'GP+PH' if cell.arch == 'GP+PH' else 'gap_pead'} v{cell.vol:.1f}"


# --------------------------------------------------------------------------------------
# Section: preflight
# --------------------------------------------------------------------------------------
def section_preflight() -> dict:
    record_prod_hashes("preflight")
    cache, base = RUN["cache_dir"], Path(config.DATA_CACHE_DIR)
    ident, diff, absent = [], [], []
    for s in CORE + ETFS:
        a, b = cache / f"{s}_1D.parquet", base / f"{s}_1D.parquet"
        if not a.is_file():
            absent.append(s)
        elif sha256_file(a) == sha256_file(b):
            ident.append(s)
        else:
            diff.append(s)
    audit_p = RES / "fetch_audit.json"
    audit = json.loads(audit_p.read_text()) if audit_p.is_file() else {}
    pit_source = audit.get("pit_source", "unknown (fetch_audit.json missing)")
    # B1 / B2 parity on the 85 from the wide cache (byte-identical bars -> must equal the crowding_cap numbers)
    d1, vix = load_daily_wide(FULL_END)
    paths = SA.paths_of(d1)
    ev = SA.run_long_sleeves({k: d1[k] for k in CORE + ETFS}, vix, paths, FULL_END)
    parity = {}
    for nm, crowd in (("B1", CAPS["UNCAP"]), ("B2", CAPS["SEC_bar1"])):
        r, _, _ = sim(build_book(ev, crowd, 10), paths, START, FULL_END)
        parity[nm] = {"end_eq": r["end_eq"], "expected": EXPECTED_END_EQ[nm]["2019-2026"],
                      "match": bool(abs(r["end_eq"] - EXPECTED_END_EQ[nm]["2019-2026"]) < 1.0),
                      "cagr": r["cagr"], "sharpe": r["sharpe"], "maxdd": r["maxdd"]}
    info = {"taken": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "script_sha16": script_hash(),
            "cache_dir": str(cache), "universe_file": str(RUN["universe_file"]), "universe_sha256": RUN["universe_sha"],
            "symbols": len(RUN["symbols"]), "core85": len(CORE), "ex85": len(RUN["ex85"]),
            "ex85_missing_bars": RUN.get("ex85_missing_bars", []),
            "point_in_time": universe_is_point_in_time(RUN["universe"]),
            "core_etf_bars_identical_to_data_cache": len(ident), "core_etf_bars_different": diff,
            "core_etf_bars_absent": absent, "pit_source": pit_source,
            "fetch_warnings": audit.get("warnings", []), "data_cache_unchanged_during_fetch":
                audit.get("baseline_cache_integrity", {}).get("unchanged"),
            "parity": parity, "twin_check": assert_twin(ev)}
    info["ok"] = bool(not diff and not absent and all(p["match"] for p in parity.values()))
    save("preflight", info)
    log(f"preflight: {info['symbols']} symbols ({info['ex85']} ex-85), pit_source={pit_source}, core bars identical "
        f"{len(ident)}/{len(CORE + ETFS)}, parity {[(k, round(v['end_eq'], 2), v['match']) for k, v in parity.items()]}")
    if not info["ok"]:
        raise SystemExit("preflight FAILED (core bars differ from data/cache or B1/B2 parity broken) - see preflight.json")
    return info


# --------------------------------------------------------------------------------------
# Section: design (pre-register -> grid -> gates -> select -> risk -> FREEZE)
# --------------------------------------------------------------------------------------
def write_prereg() -> None:
    p = RES / "preregistration.json"
    if p.is_file():
        log("pre-registration exists - not overwritten")
        return
    save("preregistration", dict(PREREG, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha16=script_hash(),
                                 universe_sha256=RUN["universe_sha"], universe_file=str(RUN["universe_file"])))
    log("pre-registration written (before any wide-universe metric)")


def _beats_both(r: dict, b1: dict, b2: dict, keys) -> bool:
    return all(np.isfinite(r[k]) and r[k] > max(b1[k], b2[k]) for k in keys)


def section_design() -> None:
    if has("freeze"):
        raise SystemExit("freeze.json exists: the design is frozen. Delete outputs/research/wide_universe/ to restart "
                         "(the holdout guard is in the same folder).")
    pre = load("preflight") if has("preflight") else {}
    if not pre.get("ok"):
        log("preflight not passed yet - running it first (W0 depends on it)")
        section_preflight()
    write_prereg()
    record_prod_hashes("design start")
    d1, vix = load_daily_wide(LOCK_END)
    paths = SA.paths_of(d1)
    EV = wide_events(d1, vix, paths, LOCK_END)
    bench_ev = signal_set(EV, "GP+PH", 2.0, CORE)
    twin = assert_twin(bench_ev)
    w0, w1 = START, LOCK_END
    rows, books = [], {}
    for nm, crowd in (("B1", CAPS["UNCAP"]), ("B2", CAPS["SEC_bar1"])):
        bk = build_book(bench_ev, crowd, 10)
        books[nm] = bk
        rows += [dict(book=nm, cell="", **r) for r in sim_grid(bk, paths, w0, w1)]
    bench = pd.DataFrame(rows)
    for nm in ("B1", "B2"):
        e = pick(bench, book=nm)["end_eq"]
        ok = abs(e - EXPECTED_END_EQ[nm]["2019-2023"]) < 1.0
        log(f"  {nm} 2019-2023 end equity ${e:,.0f} (crowding_cap report ${EXPECTED_END_EQ[nm]['2019-2023']:,.0f}) "
            f"match={ok}")
        assert ok, f"{nm} design parity broken"
    log(f"  grid: {len(CELLS)} cells x 6 sims")
    t0 = time.time()
    for k, c in enumerate(CELLS, 1):
        bk = build_book(signal_set(EV, c.arch, c.vol), CAPS[c.caps], c.conc)
        books[c.name] = bk
        rows += [dict(book=c.name, cell=c.name, **r) for r in sim_grid(bk, paths, w0, w1)]
        if k % 9 == 0:
            log(f"    {k}/{len(CELLS)} cells ({time.time() - t0:.0f}s)")
    grid = pd.DataFrame(rows)
    save("design_grid", grid)
    # ex-85 (and core reference) signal validation, 2019-2023 only
    bank = make_bank(EV, paths, d1, vix)
    val = validation_table(EV, paths, bank, windows=("2019-2023",))
    save("validation_design", val)
    lifts = []
    for nm, bk in books.items():
        tk = bk[bk["taken"]]
        if (nm in ("B1", "B2") or nm.endswith("/c10")) and len(tk):
            cells = SA.cells_from(bank, tk)
            if len(cells):
                lifts.append({"book": nm, **SA.lift_stats(tk.merge(cells, on=["symbol", "period"], how="left"))})
    save("design_book_lifts", pd.DataFrame(lifts))
    gates_select_freeze(grid, val, books, paths, twin)


def gates_select_freeze(grid: pd.DataFrame, val: pd.DataFrame, books: dict, paths: dict, twin: dict) -> None:
    g = lambda book, idle="tbill", rt=10.0: pick(grid, idle, rt, book=book)  # noqa: E731
    b1, b2 = g("B1"), g("B2")
    b1n, b2n, b120, b220 = g("B1", "none"), g("B2", "none"), g("B1", rt=20.0), g("B2", rt=20.0)
    V = val[(val["group"] == "ex85") & (val["window"] == "2019-2023")].set_index("set")
    res = {}
    for c in CELLS:
        r, rn, r20 = g(c.name), g(c.name, "none"), g(c.name, rt=20.0)
        vrow = V.loc[sig_label(c)].to_dict() if sig_label(c) in V.index else {}
        d = {"D1": bool(_beats_both(r, b1, b2, ("cagr", "sharpe", "calmar")) and r["maxdd"] >= MAXDD_LIMIT),
             "D2": bool(_beats_both(rn, b1n, b2n, ("cagr", "sharpe"))),
             "D3": bool(r20["pnl"] > 0 and _beats_both(r20, b120, b220, ("cagr", "sharpe", "calmar"))),
             "D4": bool(r["avg_open"] > max(b1["avg_open"], b2["avg_open"])
                        and r["avg_gross"] > max(b1["avg_gross"], b2["avg_gross"])
                        and r["pct_hours_flat"] < min(b1["pct_hours_flat"], b2["pct_hours_flat"])),
             "D5_detail": ex85_ok(vrow)}
        d["D5"] = bool(all(d["D5_detail"].values()))
        res[c.name] = d
    for c in CELLS:
        nb = neighbours(c)
        plateau = {n.name: bool(_beats_both(g(n.name), b1, b2, ("sharpe", "calmar")) and g(n.name)["maxdd"] >= MAXDD_LIMIT)
                   for n in nb}
        res[c.name]["D6_detail"] = plateau
        res[c.name]["D6"] = bool(plateau and all(plateau.values()))
        res[c.name]["nb_avg_sharpe"] = float(np.mean([g(c.name)["sharpe"]] + [g(n.name)["sharpe"] for n in nb]))
        res[c.name]["pass"] = bool(all(res[c.name][k] for k in ("D1", "D2", "D3", "D4", "D5", "D6")))
    passing = [k for k, v in res.items() if v["pass"]]
    pool = passing if passing else list(res)
    arch_o, caps_o = {a: i for i, a in enumerate(ARCHS)}, {c: i for i, c in enumerate(CAPS)}

    def key(name):
        c = Cell.parse(name)
        return (-round(res[name]["nb_avg_sharpe"], 3), arch_o[c.arch], c.vol, caps_o[c.caps], c.conc)
    sel = sorted(pool, key=key)[0]
    cell = Cell.parse(sel)
    # risk sweep on 2019-2023 for the selected cell
    bk = books[sel]
    risk_rows = []
    for rk in RISKS:
        risk_rows += [dict(book=sel, **r) for r in sim_grid(bk, paths, START, LOCK_END, risk=rk)]
    risk_df = pd.DataFrame(risk_rows)
    save("design_risk", risk_df)
    base_sh = pick(risk_df, risk_pct=RISKS[0])["sharpe"]
    ok_r = [rk for rk in RISKS
            if (lambda r: r["maxdd"] >= MAXDD_LIMIT and (not np.isfinite(r["dd2020"]) or r["dd2020"] >= MAXDD_LIMIT)
                and r["sharpe"] >= base_sh - RISK_SHARPE_TOL)(pick(risk_df, risk_pct=rk))]
    risk = max(ok_r) if ok_r else RISKS[0]
    freeze = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "script_sha16": script_hash(),
              "universe_sha256": RUN["universe_sha"], "selected": sel, "selected_cell": dataclasses.asdict(cell),
              "selected_passed_design": sel in passing, "passing_cells": passing, "gates": res,
              "risk_pct": risk, "risk_candidates_ok": ok_r, "twin_check": twin,
              "benchmarks_design": {"B1": {k: b1[k] for k in ("end_eq", "cagr", "maxdd", "sharpe", "calmar")},
                                    "B2": {k: b2[k] for k in ("end_eq", "cagr", "maxdd", "sharpe", "calmar")}},
              "crowd": dataclasses.asdict(CAPS[cell.caps]), "max_concurrent": cell.conc,
              "sim": dataclasses.asdict(SIM_TBILL), "costs": dataclasses.asdict(COSTS)}
    save("freeze", freeze)
    record_prod_hashes("design frozen")
    log(f"  design gates: {len(passing)} / {len(CELLS)} cells pass D1-D6 | selected {sel} "
        f"({'PASSED' if sel in passing else 'best attempt, did not pass'}) | risk_pct {risk}")
    log("design done - spec FROZEN in wide_universe/freeze.json")


# --------------------------------------------------------------------------------------
# Section: holdout (one shot) + gates + verdict
# --------------------------------------------------------------------------------------
def section_holdout() -> None:
    if not has("freeze"):
        raise SystemExit("freeze.json missing: run --sections design first")
    if has("holdout_done"):
        raise SystemExit("the 2024-2026 run has already happened once (holdout_done.json) - refusing a second look")
    fz = load("freeze")
    if fz["universe_sha256"] != RUN["universe_sha"]:
        raise SystemExit("wide_pit.csv changed since the design was frozen - refusing")
    save("holdout_done", {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "freeze_sha16": fz["script_sha16"],
                          "script_sha16": script_hash()})
    record_prod_hashes("holdout start")
    cell, risk = Cell.parse(fz["selected"]), float(fz["risk_pct"])
    d1, vix = load_daily_wide(FULL_END)
    paths = SA.paths_of(d1)
    EV = wide_events(d1, vix, paths, FULL_END)
    bench_ev = signal_set(EV, "GP+PH", 2.0, CORE)
    wide_ev = signal_set(EV, cell.arch, cell.vol)
    books = {"B1 confluence_v1 [85]": build_book(bench_ev, CAPS["UNCAP"], 10),
             "B2 SEC_bar1 [85]": build_book(bench_ev, CAPS["SEC_bar1"], 10)}
    wb = build_book(wide_ev, CAPS[cell.caps], cell.conc)
    books[f"WIDE {cell.name} @1%"] = wb
    plan = [(nm, bk, 0.01) for nm, bk in books.items()]
    if risk != 0.01:
        plan.append((f"WIDE {cell.name} @{100 * risk:g}%", wb, risk))
    rows, years = [], []
    for win, (w0, w1) in WINDOWS.items():
        for nm, bk, rk in plan:
            for idle in ("tbill", "none"):
                for rt in STRESS_RT:
                    r, adj, t = sim(bk, paths, w0, w1, rt, idle, rk)
                    rows.append({"window": win, "book": nm, **r})
                    if win == "2019-2026" and idle == "tbill" and rt == 10.0:
                        years.append(CC.year_table(adj, t, SIM_TBILL.initial_capital).assign(book=nm))
    hr = pd.DataFrame(rows)
    yt = pd.concat(years, ignore_index=True)
    save("holdout_rows", hr)
    save("holdout_years", yt)
    for nm in ("B1", "B2"):
        e = pick(hr[hr["window"] == "2019-2026"], book=[b for b in books if b.startswith(nm)][0])["end_eq"]
        assert abs(e - EXPECTED_END_EQ[nm]["2019-2026"]) < 1.0, f"{nm} 2019-2026 parity broken: {e}"
    bank = make_bank(EV, paths, d1, vix)
    val = validation_table(EV, paths, bank, windows=("2019-2023", "2024-2026", "2019-2026"))
    save("validation_holdout", val)
    diag = diagnostics(EV, wide_ev, cell, risk, paths)
    save("diagnostics", diag)
    gates = holdout_gates(fz, hr, yt, val, list(books)[0], list(books)[1], f"WIDE {cell.name} @1%")
    risk_gate = None
    if risk != 0.01:
        risk_gate = holdout_gates(fz, hr, yt, val, list(books)[0], list(books)[1], f"WIDE {cell.name} @{100 * risk:g}%")
    promoted = bool(fz["selected_passed_design"] and all(gates[k]["pass"] for k in ("W0", "W1", "W2", "W3")))
    prod_risk = risk if (promoted and risk_gate is not None and risk_gate["W3"]["pass"]) else 0.01
    verdict = {"verdict": "PROMOTED (confluence_wide)" if promoted else "DISCARDED (production code untouched)",
               "selected": fz["selected"], "selected_passed_design": fz["selected_passed_design"],
               "gates": gates, "risk_gate": risk_gate, "production_risk_pct": prod_risk if promoted else None,
               "failed": [k for k in ("W0", "W1", "W2", "W3") if not gates[k]["pass"]]
                         + ([] if fz["selected_passed_design"] else ["design gates D1-D6"])}
    save("verdict", verdict)
    done = load("holdout_done")
    done.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "verdict": verdict["verdict"]})
    save("holdout_done", done)
    hist = record_prod_hashes("holdout done")
    log(f"holdout done (one shot): {verdict['verdict']} | failed: {verdict['failed'] or 'none'} | production files "
        f"unchanged: {hist['identical_to_first']}")


def holdout_gates(fz, hr, yt, val, b1n, b2n, wn) -> dict:
    full = hr[hr["window"] == "2019-2026"]
    g = lambda book, idle="tbill", rt=10.0: pick(full, idle, rt, book=book)  # noqa: E731
    pre = load("preflight") if has("preflight") else {}
    # W0
    w0 = {"pit_history": "curated_static" not in str(pre.get("pit_source", "")) and "unknown" not in str(pre.get(
              "pit_source", "unknown")),
          "core_bars_identical": bool(pre.get("ok", False)),
          "data_cache_unchanged_during_fetch": bool(pre.get("data_cache_unchanged_during_fetch", False))}
    # W1
    label = sig_label(Cell.parse(fz["selected"]))
    vd = load("validation_design")
    d_row = vd[(vd["group"] == "ex85") & (vd["set"] == label) & (vd["window"] == "2019-2023")]
    h_row = val[(val["group"] == "ex85") & (val["set"] == label) & (val["window"] == "2024-2026")]
    p_row = val[(val["group"] == "ex85") & (val["set"] == label) & (val["window"] == "2019-2026")]
    d_ok = ex85_ok(d_row.iloc[0].to_dict()) if len(d_row) else {"rows": False}
    h_ok = ex85_ok(h_row.iloc[0].to_dict()) if len(h_row) else {"rows": False}
    lt = float(p_row.iloc[0]["lift_t"]) if len(p_row) and "lift_t" in p_row and pd.notna(p_row.iloc[0].get("lift_t")) \
        else float("nan")
    w1 = {**{f"2019-2023 {k}": v for k, v in d_ok.items()}, **{f"2024-2026 {k}": v for k, v in h_ok.items()},
          f"pooled lift t >= {W1_MIN_T}": bool(np.isfinite(lt) and lt >= W1_MIN_T)}
    # W2
    a, x1, x2 = g(wn), g(b1n), g(b2n)
    w2 = {"avg_open": bool(a["avg_open"] > max(x1["avg_open"], x2["avg_open"])),
          "avg_gross": bool(a["avg_gross"] > max(x1["avg_gross"], x2["avg_gross"])),
          "pct_hours_flat": bool(a["pct_hours_flat"] < min(x1["pct_hours_flat"], x2["pct_hours_flat"])),
          "skipped_by_lev_cap": bool(a["skipped_frac"] <= SKIP_FRAC_MAX),
          "scaled_by_lev_cap": bool(a["scaled_frac"] <= SCALED_FRAC_MAX)}
    # W3
    w3 = {}
    for rt in (10.0, 20.0):
        a, x1, x2 = g(wn, rt=rt), g(b1n, rt=rt), g(b2n, rt=rt)
        for k in ("cagr", "sharpe", "calmar"):
            w3[f"{k} @{rt:g}bps"] = bool(a[k] > max(x1[k], x2[k]))
        w3[f"maxdd >= {MAXDD_LIMIT}% @{rt:g}bps"] = bool(a["maxdd"] >= MAXDD_LIMIT)
    a, x1, x2 = g(wn, "none"), g(b1n, "none"), g(b2n, "none")
    w3["idle none cagr"] = bool(a["cagr"] > max(x1["cagr"], x2["cagr"]))
    w3["idle none sharpe"] = bool(a["sharpe"] > max(x1["sharpe"], x2["sharpe"]))
    ya, yb = yt[yt["book"] == wn].set_index("year"), yt[yt["book"] == b1n].set_index("year")
    for y in sorted(set(ya.index) & set(yb.index)):
        w3[f"year {y} within {YEAR_TOL_PP:g} pp of B1"] = bool(ya.loc[y, "ret_pct"] >= yb.loc[y, "ret_pct"] - YEAR_TOL_PP)
    w3["design plateau (D6)"] = bool(fz["gates"][fz["selected"]]["D6"])
    out = {}
    for nm, d in (("W0", w0), ("W1", w1), ("W2", w2), ("W3", w3)):
        out[nm] = {"pass": bool(all(d.values())), "detail": d}
    out["W1"]["pooled_lift_t"] = lt
    return out


def diagnostics(EV, wide_ev, cell: Cell, risk: float, paths) -> dict:
    """Sensitivities of the frozen book on 2019-2026 (idle tbill, 10 bps): survivorship (strict PIT windows on the
    core 85 too), excluding FMP-sourced bars, core-only / ex-85-only books."""
    out = {}
    base = build_book(wide_ev, CAPS[cell.caps], cell.conc)
    out["frozen"] = sim(base, paths, START, FULL_END)[0]
    strict = RUN["universe_file"].with_name("wide_pit_strict.csv")
    if strict.is_file():
        us = load_universe_file(strict)
        ev_s = {k: v[universe_member_mask(v["symbol"], v["signal_session"], us)] for k, v in wide_ev.items()}
        out["strict_pit_core_windows"] = sim(build_book(ev_s, CAPS[cell.caps], cell.conc), paths, START, FULL_END)[0]
    meta = RUN["universe_file"].with_name("wide_pit_meta.csv")
    if meta.is_file():
        m = pd.read_csv(meta, keep_default_na=False)
        fmp = set(m.loc[m["bar_source"] == "fmp", "symbol"])
        out["fmp_bar_symbols"] = sorted(fmp)
        if fmp:
            ev_f = {k: v[~v["symbol"].isin(fmp)] for k, v in wide_ev.items()}
            out["ex_fmp_bars"] = sim(build_book(ev_f, CAPS[cell.caps], cell.conc), paths, START, FULL_END)[0]
    for nm, syms in (("core85_only", set(CORE)), ("ex85_only", set(RUN["ex85"]))):
        ev_x = {k: v[v["symbol"].isin(syms)] for k, v in wide_ev.items()}
        ev_x = {k: v for k, v in ev_x.items() if len(v)}
        if ev_x:
            out[nm] = sim(build_book(ev_x, CAPS[cell.caps], cell.conc), paths, START, FULL_END)[0]
    return out


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def _f(x, nd=2, pct=False, usd=False, sign=False):
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "-"
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if usd:
        return f"${x:+,.0f}" if sign else f"${x:,.0f}"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s + ("%" if pct else "")


def _tbl(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(none)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(":---" if i == 0 else "---:" for i in range(len(cols))) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out) + "\n"


def _metric_block(hr: pd.DataFrame, win: str, books: List[str]) -> pd.DataFrame:
    w = hr[hr["window"] == win]
    get = lambda b, idle="tbill", rt=10.0: pick(w, idle, rt, book=b)  # noqa: E731
    spec = [("Start equity", lambda r, n, s: _f(r["start_eq"], usd=True)), ("End equity", lambda r, n, s: _f(r["end_eq"], usd=True)),
            ("Total P&L", lambda r, n, s: _f(r["pnl"], usd=True, sign=True)), ("CAGR", lambda r, n, s: _f(r["cagr"], pct=True, sign=True)),
            ("MaxDD $", lambda r, n, s: _f(r["maxdd_usd"], usd=True, sign=True)), ("MaxDD %", lambda r, n, s: _f(r["maxdd"], pct=True)),
            ("Sharpe", lambda r, n, s: _f(r["sharpe"])), ("Sortino", lambda r, n, s: _f(r["sortino"])),
            ("Calmar", lambda r, n, s: _f(r["calmar"])), ("Profit factor", lambda r, n, s: _f(r["pf"])),
            ("Win rate", lambda r, n, s: _f(r["win_pct"], 1, pct=True)), ("Win/Loss count", lambda r, n, s: _f(r["win_loss_count"])),
            ("Payoff (avg win / avg loss)", lambda r, n, s: _f(r["payoff"])), ("Avg hold (days)", lambda r, n, s: _f(r["avg_hold_days"], 1)),
            ("Trades", lambda r, n, s: str(int(r["trades"]))), ("Mean net R", lambda r, n, s: _f(r["mean_R"], 3, sign=True)),
            ("gap_pead n / P&L", lambda r, n, s: f"{int(r['gap_pead_n'])} / {_f(r['gap_pead_pnl'], usd=True, sign=True)}"),
            ("panic_hammer n / P&L", lambda r, n, s: f"{int(r['panic_hammer_n'])} / {_f(r['panic_hammer_pnl'], usd=True, sign=True)}"),
            ("cap_blocked / cross_blocked", lambda r, n, s: f"{int(r['cap_blocked'])} / {int(r['cross_blocked'])}"),
            ("skipped_by_leverage_cap / scaled", lambda r, n, s: f"{int(r['skipped_lev'])} / {int(r['scaled_entries'])}"),
            ("avg_open_positions", lambda r, n, s: _f(r["avg_open"])), ("avg / max gross leverage", lambda r, n, s: f"{_f(r['avg_gross'])}x / {_f(r['max_gross'])}x"),
            ("pct_hours_flat", lambda r, n, s: _f(r["pct_hours_flat"], 1, pct=True)), ("days on margin (gross > 1x)", lambda r, n, s: _f(r["pct_days_levered"], 1, pct=True)),
            ("T-bill / margin interest", lambda r, n, s: _f(r["interest_usd"], usd=True)),
            ("idle none CAGR / Sharpe", lambda r, n, s: f"{_f(n['cagr'], pct=True, sign=True)} / {_f(n['sharpe'])}"),
            ("20 bps RT P&L / Sharpe / MaxDD", lambda r, n, s: f"{_f(s[20.0]['pnl'], usd=True, sign=True)} / {_f(s[20.0]['sharpe'])} / {_f(s[20.0]['maxdd'], 1, pct=True)}"),
            ("30 bps RT P&L / Sharpe / MaxDD", lambda r, n, s: f"{_f(s[30.0]['pnl'], usd=True, sign=True)} / {_f(s[30.0]['sharpe'])} / {_f(s[30.0]['maxdd'], 1, pct=True)}")]
    cols = {}
    for b in books:
        r, n = get(b), get(b, "none")
        s = {rt: get(b, rt=rt) for rt in (20.0, 30.0)}
        cols[b] = [f(r, n, s) for _, f in spec]
    return pd.DataFrame({"Metric": [k for k, _ in spec], **cols})


def write_report() -> None:
    pre = load("preflight") if has("preflight") else {}
    reg = load("preregistration") if has("preregistration") else {}
    fz = load("freeze") if has("freeze") else None
    vd = load("verdict") if has("verdict") else None
    audit = json.loads((RES / "fetch_audit.json").read_text()) if (RES / "fetch_audit.json").is_file() else {}
    L = ["# Wide universe (Recommendation #4): confluence + SEC_bar1 on 170-300 point-in-time stocks", ""]
    L.append(f"_Generated by `research/wide_universe_lab.py` (sha16 `{script_hash()}`). Pre-registration written "
             f"{reg.get('written', '-')}; frozen {fz['frozen_at'] if fz else '-'}; holdout "
             f"{load('holdout_done').get('finished', '-') if has('holdout_done') else 'not run'}. Offline cache "
             f"`{pre.get('cache_dir', '-')}`._")
    L += ["", "## 1. Verdict", ""]
    if vd:
        L.append(f"**{vd['verdict']}.** Frozen spec: `{vd['selected']}` "
                 f"({'passed' if vd['selected_passed_design'] else 'did NOT pass'} the 2019-2023 design gates); "
                 f"risk {_f(100 * (fz['risk_pct']), 2)}%/R frozen, production risk "
                 f"{'-' if vd['production_risk_pct'] is None else _f(100 * vd['production_risk_pct'], 2) + '%/R'}.")
        L.append("")
        gt = [{"Gate": k, "Result": "PASS" if v["pass"] else "**FAIL**",
               "Failing checks": ", ".join(kk for kk, vv in v["detail"].items() if not vv) or "-"}
              for k, v in vd["gates"].items()]
        L.append(_tbl(pd.DataFrame(gt)))
        if vd["failed"]:
            L.append(f"Failed: {', '.join(vd['failed'])}. `config.py`, `main.py`, `features/`, `backtest/` and `tests/` "
                     "were not modified (hash proof in section 7).")
    elif fz:
        L.append(f"Design frozen on `{fz['selected']}`; the one-shot 2024-2026 run has not been executed yet.")
    else:
        L.append("Not run yet.")
    # 2. universe audit
    L += ["", "## 2. Universe and survivorship audit", ""]
    if audit:
        u = audit.get("universe", {})
        sv = audit.get("survivorship", {})
        L.append(f"- Universe: **{u.get('total_symbols', '-')} symbols = {u.get('core85', '-')} core + "
                 f"{u.get('ex85', '-')} ex-85**; point-in-time windows: {u.get('point_in_time', '-')}; source "
                 f"`{audit.get('pit_source', '-')}`.")
        L.append(f"- ex-85 per sector: {u.get('sector_counts_ex85', {})}; all 12 sector ETFs present: "
                 f"{u.get('all_12_sectors_present', '-')}.")
        L.append(f"- Removed-from-index names in the pool: {sv.get('removed_from_index_in_window', '-')} "
                 f"({sv.get('removed_with_bars', '-')} with bars; missing: {sv.get('removed_missing_bars', [])}); "
                 f"removed member-sessions covered {_f(100 * (sv.get('pct_removed_member_sessions_covered') or float('nan')), 1, pct=True)}.")
        L.append(f"- Coverage of the selected universe: {audit.get('coverage_selected', {}).get('by_period', {})}.")
        L.append(f"- Liquidity pass rates (member sessions, $50M / $10): {audit.get('liquidity_pass_rate_member_sessions', {})}.")
        L.append(f"- Fetch warnings: {audit.get('warnings', [])}.")
    par = "; ".join(f"{k} end equity {_f(v.get('end_eq'), usd=True)} vs {_f(v.get('expected'), usd=True)} "
                    f"({'match' if v.get('match') else 'MISMATCH'})" for k, v in pre.get("parity", {}).items())
    L.append(f"- Preflight: core + ETF bars byte-identical to data/cache: {pre.get('core_etf_bars_identical_to_data_cache', '-')}"
             f" of {len(CORE) + len(ETFS)}; B1 / B2 parity on 2019-2026: {par or '-'}; ex-85 names without bars: "
             f"{len(pre.get('ex85_missing_bars', []))}.")
    # 3. ex-85 validation
    L += ["", "## 3. ex-85 validation (pre-cap signals on the new names only)", ""]
    vals = []
    if has("validation_design"):
        vals.append(load("validation_design").assign(source="design"))
    if has("validation_holdout"):
        vh = load("validation_holdout")
        vals.append(vh[vh["window"] != "2019-2023"].assign(source="holdout"))
    if vals:
        v = pd.concat(vals, ignore_index=True)
        need = ["win_pct", "mean_R", "mean_R_t", "mean_R_20", "lift_R", "lift_t"] + [
            f"{nm}_{h}{t}" for nm in ("ex_spy", "ex_sec") for h in SA.HORIZONS for t in ("", "_t")]
        v = v.reindex(columns=list(dict.fromkeys(list(v.columns) + need)))
        v = v[v["n"] > 0]
        show = pd.DataFrame({
            "Set": v["set"], "Group": v["group"], "Window": v["window"], "n": v["n"].astype(int),
            "Win %": v["win_pct"].map(lambda x: _f(x, 1)), "mean R (t)": [f"{_f(a, 3, sign=True)} ({_f(b, 1, sign=True)})" for a, b in zip(v["mean_R"], v["mean_R_t"])],
            "mean R @20bps": v["mean_R_20"].map(lambda x: _f(x, 3, sign=True)),
            "lift R (t)": [f"{_f(a, 3, sign=True)} ({_f(b, 1, sign=True)})" for a, b in zip(v["lift_R"], v["lift_t"])],
            **{f"ex-SPY h{h} %": v[f"ex_spy_{h}"].map(lambda x: _f(x, 2, sign=True)) for h in SA.HORIZONS},
            **{f"ex-sector h{h} % (t)": [f"{_f(a, 2, sign=True)} ({_f(b, 1, sign=True)})" for a, b in zip(v[f"ex_sec_{h}"], v[f"ex_sec_{h}_t"])] for h in SA.HORIZONS}})
        L.append(_tbl(show))
    # 4. design grid
    L += ["", "## 4. Optimisation matrix (2019-2023 selection, idle tbill, 10 bps unless noted)", ""]
    if has("design_grid") and fz:
        gr = load("design_grid")
        rows = []
        for b in ["B1", "B2"] + [c.name for c in CELLS]:
            r, n = pick(gr, book=b), pick(gr, "none", book=b)
            gg = fz["gates"].get(b, {})
            rows.append({"Cell": b, "CAGR": _f(r["cagr"], pct=True, sign=True), "MaxDD": _f(r["maxdd"], pct=True),
                         "2020 DD": _f(r["dd2020"], pct=True), "Sharpe": _f(r["sharpe"]), "Calmar": _f(r["calmar"]),
                         "none CAGR": _f(n["cagr"], pct=True, sign=True), "none Sharpe": _f(n["sharpe"]),
                         "avg open": _f(r["avg_open"]), "avg gross": _f(r["avg_gross"]),
                         "% flat": _f(r["pct_hours_flat"], 1), "trades": int(r["trades"]),
                         "nb Sharpe": _f(gg.get("nb_avg_sharpe")) if gg else "-",
                         "D1-D6": ("".join("x" if gg.get(k) else "." for k in ("D1", "D2", "D3", "D4", "D5", "D6"))
                                   if gg else "benchmark"),
                         "pass": ("PASS" if gg.get("pass") else "") if gg else ""})
        L.append("`D1-D6` flags in order (x = pass). Selection rule and plateau definition: preregistration.json.")
        L.append("")
        L.append(_tbl(pd.DataFrame(rows)))
        if has("design_risk"):
            rk = load("design_risk")
            rr = [{"risk %/R": _f(100 * x, 2), "CAGR": _f(pick(rk, risk_pct=x)["cagr"], pct=True, sign=True),
                   "MaxDD": _f(pick(rk, risk_pct=x)["maxdd"], pct=True), "2020 DD": _f(pick(rk, risk_pct=x)["dd2020"], pct=True),
                   "Sharpe": _f(pick(rk, risk_pct=x)["sharpe"]), "Calmar": _f(pick(rk, risk_pct=x)["calmar"]),
                   "avg gross": _f(pick(rk, risk_pct=x)["avg_gross"]), "skipped / scaled": f"{int(pick(rk, risk_pct=x)['skipped_lev'])} / {int(pick(rk, risk_pct=x)['scaled_entries'])}"}
                  for x in RISKS]
            L.append(f"Risk sweep of the selected cell (2019-2023): frozen risk_pct = {fz['risk_pct']}")
            L.append("")
            L.append(_tbl(pd.DataFrame(rr)))
    # 5. master comparison
    if has("holdout_rows"):
        hr = load("holdout_rows")
        books = list(dict.fromkeys(hr["book"]))
        L += ["", "## 5. Master comparison", ""]
        for win in WINDOWS:
            L += [f"### {win}", "", _tbl(_metric_block(hr, win, books))]
    # 6. years
    if has("holdout_years"):
        yt = load("holdout_years")
        L += ["", "## 6. Year by year (one continuous 2019-2026 sim per book, idle tbill, 10 bps)", ""]
        for b in dict.fromkeys(yt["book"]):
            y = yt[yt["book"] == b]
            L += [f"**{b}**", "", _tbl(pd.DataFrame({
                "Year": y["year"].astype(int), "Return": y["ret_pct"].map(lambda x: _f(x, pct=True, sign=True)),
                "MaxDD": y["maxdd_pct"].map(lambda x: _f(x, pct=True)), "Sharpe": y["sharpe"].map(_f),
                "gap_pead P&L (n)": [f"{_f(a, usd=True, sign=True)} ({int(b_)})" for a, b_ in zip(y["gap_pead_pnl"], y["gap_pead_n"])],
                "panic_hammer P&L (n)": [f"{_f(a, usd=True, sign=True)} ({int(b_)})" for a, b_ in zip(y["panic_hammer_pnl"], y["panic_hammer_n"])]}))]
    if has("diagnostics"):
        dg = load("diagnostics")
        L += ["", "**Sensitivities (frozen book, 2019-2026, idle tbill, 10 bps)**", ""]
        rows = [{"Variant": k, "CAGR": _f(v.get("cagr"), pct=True, sign=True), "MaxDD": _f(v.get("maxdd"), pct=True),
                 "Sharpe": _f(v.get("sharpe")), "Calmar": _f(v.get("calmar")), "Trades": v.get("trades")}
                for k, v in dg.items() if isinstance(v, dict)]
        L.append(_tbl(pd.DataFrame(rows)))
    # 7. verification
    L += ["", "## 7. Verification", ""]
    if has("production_hash_check"):
        ph = load("production_hash_check")
        snaps = ph["snapshots"]
        L.append(f"- {ph['n_files']} production files hashed at {len(snaps)} stages "
                 f"({', '.join(s['stage'] for s in snaps)}); identical across all stages: **{ph['identical_to_first']}**.")
        L.append("")
        L.append("```")
        L += [f"{h}  {f}" for f, h in snaps[-1]["hashes"].items()]
        L.append("```")
    if fz:
        L.append(f"- Twin check (walk with no crowding field vs combine_sleeves(CONFLUENCE_PORTFOLIO)): {fz['twin_check']}.")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"report written: {REPORT.relative_to(ROOT)}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sections", default="all", help="preflight,design,holdout,report or all")
    p.add_argument("--cache-dir", default="data/cache_wide")
    p.add_argument("--universe-file", default="data/universe/wide_pit.csv")
    a = p.parse_args(argv)
    secs = ["preflight", "design", "holdout", "report"] if a.sections == "all" else a.sections.split(",")
    setup(a)
    t0 = time.time()
    for s in secs:
        log(f"=== {s}")
        {"preflight": section_preflight, "design": section_design, "holdout": section_holdout,
         "report": write_report}[s]()
    log(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
