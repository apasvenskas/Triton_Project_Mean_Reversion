"""v4_audit_lab: pre-registered overfitting / survivorship / live-representativeness audit of L1 + R2 (Project Trident v4).

    python research/v4_audit_lab.py prereg            # ONE-SHOT: writes outputs/research/v4_preregistration.json
    python research/v4_audit_lab.py core              # books x windows x friction scenarios, calendar years, parity
    python research/v4_audit_lab.py core_a2           # 2020 exclusion, top overlay episodes / trades removed, breadth
    python research/v4_audit_lab.py plateau           # pre-registered neighbours + the PBO configuration universe
    python research/v4_audit_lab.py perm  [--budget S]# shuffled-regime (circular shift) permutation nulls, resumable
    python research/v4_audit_lab.py stats             # stationary block bootstrap, DSR, PBO (needs core + plateau + perm)
    python research/v4_audit_lab.py pre2019           # macro legs (R2-macro, V1_tsgate_eq50) on 2007-2018 only
    python research/v4_audit_lab.py surv  [--budget S]# PIT check, drop top-k winners, delisting / distress injection
    python research/v4_audit_lab.py realism           # fill timing, entry / overlay lag, dividend + manifest accounting
    python research/v4_audit_lab.py realism_h1        # 1D vs 1H barrier labelling (2020-08 -> 2026-10)
    python research/v4_audit_lab.py trunc             # truncated-bars == full-bars causality check at 3 cut-offs
    python research/v4_audit_lab.py verdict           # gates G1-G5 from the LOCKED definitions in the pre-registration

Frozen a-priori specs (never tuned here): L1 = confluence_v1 caps (max_concurrent 10, max_per_sector 2) + at most 1 new
entry per sector bucket per bar; R2 = BEAR_ACTIVE (SPY < SMA50, SMA50 < SMA50[t-10], breadth <= 45%, VIX >= 18,
VIX > SMA10 VIX) -> 50% equity SPY short at the next open; V1_tsgate_eq50 = R2 with breadth replaced by VIX >= VIX3M.
Every artifact is written under outputs/research/v4/ (inside v4_final/). ../data/cache is read only.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from research import v2_common as C  # noqa: E402
from research import v4_stats as S  # noqa: E402
from backtest import ls_book as LB  # noqa: E402
from backtest import v3b_book as VB  # noqa: E402
from backtest.portfolio_sim import (BookSimParams, OverlaySpec, book_metrics, book_year_table,  # noqa: E402
                                    combine_sleeves, simulate_book, tbill_apy_for)
from backtest.triple_barrier_engine import LABELLED_EXITS, prepare_path  # noqa: E402
from data.macro_loader import load_or_fetch_macro_regime  # noqa: E402
from features import regime_v3b as V  # noqa: E402
from features.market_regime import regime_overlay_ratio  # noqa: E402
from features.regime_features import compute_regime_features  # noqa: E402

OUT = config.RESEARCH_DIR / "v4"
PREREG = config.RESEARCH_DIR / "v4_preregistration.json"
VERDICT = OUT / "verdict.json"
SLEEVES = ("gap_pead", "panic_hammer")
CAP0 = 100_000.0

# ======================================================================================
# Frozen specifications
# ======================================================================================
V2_REG = {"trend_sma": 50, "slope_lookback": 10, "chop_period": 14, "chop_threshold": 55.0, "breadth_sma": 50,
          "bull_breadth_min": 0.50, "bear_breadth_max": 0.45, "vix_sma": 10, "vix_bear_min": 18.0, "min_persist": 1}
SIG_V1 = {"family": "ts_gate", "curve_min": 0.0, "soft_width": 0.0, "trend_sma": 50, "slope_lookback": 10,
          "require_trend": True, "impulse": "sma10"}
L0_CAPS = (2, None)                 # (max_per_sector, max_new_per_sector_per_bar); max_concurrent 10 always
L1_CAPS = (2, 1)
R2C = {"type": "r2", "weight": 0.50, "sma": 50, "vix_min": 18.0, "breadth": 0.45}
V1C = {"type": "v1", "weight": 0.50, "sig": dict(SIG_V1)}
R2MACRO = {"type": "r2macro", "weight": 0.50, "vix_min": 18.0}

BOOKS: Dict[str, dict] = {
    "L0": {"caps": L0_CAPS, "overlay": None},
    "L1": {"caps": L1_CAPS, "overlay": None},
    "L1+R2": {"caps": L1_CAPS, "overlay": dict(R2C)},
    "L1+V1": {"caps": L1_CAPS, "overlay": dict(V1C)},
}
EXTRA_BOOKS = {"L1+R2macro": {"caps": L1_CAPS, "overlay": dict(R2MACRO)}}     # breadth-dependence diagnostic only
CANDIDATE_ORDER = ["L1+R2", "L1+V1", "L1"]

WINDOWS = {"2019-2020": ("2019-01-02", "2020-12-31"), "2021-2023": ("2021-01-04", "2023-12-29"),
           "2021-2026": ("2021-01-04", "2026-10-30"), "2024-2026": ("2024-01-02", "2026-10-30"),
           "2019-2026": ("2019-01-02", "2026-10-30")}
FULL = WINDOWS["2019-2026"]
YEARS = list(range(2019, 2027))
COVID_EXCL = ("2020-03-01", "2020-04-30")
CRASH_2020 = ("2020-02-20", "2020-04-30")

# idle_frac = share of TB3MS paid on free cash (80% sweep); margin on gross > 1x = TB3MS + 150 bps in every scenario
SCENARIOS = {
    "base": {"rt": 10.0, "borrow": 100.0, "idle": "tbill", "idle_frac": 1.0, "entry_lag": 0, "ov_lag": 0},
    "base_none": {"rt": 10.0, "borrow": 100.0, "idle": "none", "idle_frac": 1.0, "entry_lag": 0, "ov_lag": 0},
    "realistic_none": {"rt": 20.0, "borrow": 200.0, "idle": "none", "idle_frac": 1.0, "entry_lag": 0, "ov_lag": 0},
    "realistic_sweep80": {"rt": 20.0, "borrow": 200.0, "idle": "tbill", "idle_frac": 0.8, "entry_lag": 0, "ov_lag": 0},
    "realistic_slip_none": {"rt": 30.0, "borrow": 200.0, "idle": "none", "idle_frac": 1.0, "entry_lag": 0, "ov_lag": 0},
    "adverse": {"rt": 30.0, "borrow": 300.0, "idle": "none", "idle_frac": 1.0, "entry_lag": 0, "ov_lag": 0},
    "adverse_lag": {"rt": 30.0, "borrow": 300.0, "idle": "none", "idle_frac": 1.0, "entry_lag": 1, "ov_lag": 1},
}

# plateau: one-at-a-time neighbours of each candidate (pre-registered)
L1_CAP_NEIGHBOURS = [(1, 1), (1, 2), (3, 1), (3, 2), (2, 2)]         # (2, 2) == L0's caps
R2_GRID = {"weight": [0.25, 0.375, 0.50, 0.625], "sma": [40, 50, 63], "vix_min": [15.0, 18.0, 21.0],
           "breadth": [0.40, 0.45, 0.50]}
V1_NEIGHBOURS = {"N_curve-0.05": {"curve_min": -0.05}, "N_curve+0.05": {"curve_min": 0.05}, "N_ema10": {"impulse": "ema10"},
                 "N_sma38": {"trend_sma": 38}, "N_sma63": {"trend_sma": 63}}
V1_WEIGHT_NEIGHBOURS = [0.375]

N_BOOT, BOOT_BLOCK, BOOT_BLOCK_SENS, BOOT_SEED = 2000, 10, (5, 20), 20261125
N_PERM, PERM_SEED = 1000, 20261125
PBO_BLOCKS = 16
MC_DRAWS, MC_SEED, MC_RATES, MC_POOLS, MC_LOSS = 300, 20261125, (0.02, 0.03), ("all", "panic_hammer"), (0.40, 0.70)
ADV_LOSS = 0.55
UNIVERSE_N = 85
TRUNC_CUTS = ("2020-06-30", "2022-06-30", "2024-06-28")
H1_START = "2020-08-03"

PRE_SPAN = ("2007-01-03", "2018-12-31")
PRE_WINDOWS = {"2007-2018": ("2007-01-03", "2018-12-31"), "2010-2018 (ex-GFC)": ("2010-01-04", "2018-12-31"),
               "GFC 2007-07..2009-06": ("2007-07-02", "2009-06-30"), "2010-2012": ("2010-01-04", "2012-12-31"),
               "2013-2014": ("2013-01-02", "2014-12-31"), "2015": ("2015-01-02", "2015-12-31"),
               "2016-2017": ("2016-01-04", "2017-12-29"), "2018": ("2018-01-02", "2018-12-31")}

# ======================================================================================
# Pre-registered gates (copied verbatim into the pre-registration; verdict asserts equality)
# ======================================================================================
GATES = {
    "G1_code_causality_parity": {
        "truncation": "for L1+R2 and L1+V1 at cut-offs " + ", ".join(TRUNC_CUTS) + ": every trade with exit < cut - 3d is "
                      "identical (symbol, entry_ts, exit_ts, exit_reason, prices) between bars truncated at the cut and the "
                      "full cache; overlay hedge ratio and R2 / V1 close signals identical on every session <= cut",
        "fill_timing": "every taken L1 trade enters at the OPEN of the session after its signal session (entry_price == "
                       "1D open of entry_session); R2 ratio at session s == weight x 1[sub_regime_close(s-1) == BEAR_ACTIVE]",
        "h1_vs_1d": "on candidates with entry_session in [" + H1_START + ", 2026-10-30] labelled on both 1D and 1H paths "
                     "(identical barriers): mean net_R(1H) - mean net_R(1D) >= -0.05 R on common trades AND book Sharpe "
                     "(base friction) with 1H labels >= Sharpe with 1D labels - 0.20, for the candidate book",
        "accounting": "SPY bars total-return adjusted (manifest adjustment == 'all' for SPY_1D AND ex-dividend overnight "
                      "gap test: median open/prev-close gap on 3rd-Friday quarter-end sessions minus median gap on other "
                      "sessions > -0.175 pp, the midpoint between 0 (adjusted) and ~-0.35 pp (unadjusted, SPY's quarterly "
                      "dividend)); simulated max gross <= 2.0 + 0.10 (mark-to-market drift) in every base / realistic run; "
                      "unit tests for short dividend, borrow and gross-cap accounting pass",
        "unit_tests": "0 failed / 0 errors in the full v4_final pytest run (junit XML)",
    },
    "G2_real_trading_alpha": {"scenario": "realistic_none (20 bps RT, 200 bps borrow, idle none, t+1 open entries)",
                              "sharpe_2019_2026_min": 0.75, "sharpe_2021_2026_min": 0.90,
                              "cagr_2019_2026_gt": 0.0, "cagr_2021_2026_gt": 0.0},
    "G3_not_single_event_or_parameter_mirage": {
        "scenario": "base", "excl_window": list(COVID_EXCL),
        "rule": "candidate Sharpe > L0 Sharpe AND candidate Calmar > L0 Calmar on 2019-2026 daily returns with "
                "2020-03-01..2020-04-30 removed (metrics_from_returns, chained)",
        "plateau_pass_share_min": 0.75,
        "neighbour_pass_rule": "neighbour satisfies the same ex-Mar/Apr-2020 rule vs L0"},
    "G4_overfitting": {"returns": "base_none (10 bps RT, 100 bps borrow, idle none) daily returns 2019-2026",
                       "dsr_min": 0.65, "n_trials_min": 50,
                       "n_trials_rule": "max(50, prior confluence-family trials counted from v1-v3b artifacts + v4 configs)",
                       "var_sr_rule": "max(variance of daily Sharpe across the v4 PBO universe, variance of annualised "
                                      "2019-2023 Sharpe across prior v2 / v3 / v3b design rows / 252)",
                       "bootstrap_p05_sharpe_gt": 0.0, "bootstrap": f"stationary, mean block {BOOT_BLOCK}, {N_BOOT} draws"},
    "G5_survivorship_honesty": {"rule": "a point-in-time universe file (data/universe/wide_pit.csv or --universe-file) "
                                        "must exist AND the candidate must be re-run on it; otherwise G5 FAILS and "
                                        "V4_LIVE_ELIGIBLE = False (status PAPER_TRADE_AND_PIT_VALIDATION_REQUIRED if G1-G4 pass)"},
}
STATUS_RULE = {
    "LIVE_ELIGIBLE": "first candidate (order " + " > ".join(CANDIDATE_ORDER) + ") passing G1-G5",
    "PAPER_TRADE_AND_PIT_VALIDATION_REQUIRED": "a candidate passes G1-G4 but G5 fails",
    "PAPER_ONLY": "no candidate passes G1-G4; the primary candidate L1+R2 passes G1 and G2",
    "NOT_ELIGIBLE": "no candidate passes G1-G4 and L1+R2 fails G1 or G2",
}


# ======================================================================================
# Small utilities
# ======================================================================================
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def save_json(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(obj, indent=2, default=C.jdefault))
    return p


def load_json(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text())


def save_csv(name: str, df: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


HASHED_FILES = ["research/v4_audit_lab.py", "research/v4_stats.py", "backtest/portfolio_sim.py", "backtest/ls_book.py",
                "backtest/v3b_book.py", "backtest/triple_barrier_engine.py", "features/market_regime.py",
                "features/regime_v3b.py", "features/divergence_scanner.py", "research/v2_common.py", "config.py",
                "main.py", "tests/test_v4_final.py"]


def code_hashes() -> Dict[str, str]:
    return {f: sha16(ROOT / f) for f in HASHED_FILES if (ROOT / f).is_file()}


def jround(o, nd=6):
    if isinstance(o, float):
        return round(o, nd) if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: jround(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jround(v, nd) for v in o]
    return o


# ======================================================================================
# Context / book construction
# ======================================================================================
_CTX: Dict[str, LB.BookContext] = {}


def make_ctx(end: str = C.FULL_END, stocks: Optional[List[str]] = None) -> LB.BookContext:
    key = f"{end}|{','.join(stocks) if stocks else 'ALL'}"
    if key in _CTX:
        return _CTX[key]
    d1, vix = C.load_daily(end, quiet=True)
    macro_df, _ = load_or_fetch_macro_regime(config.MACRO_REGIME_CACHE_FILE, d1[config.MARKET_BENCHMARK], vix,
                                             end=end, offline=True)
    assert macro_df.index.max() <= pd.Timestamp(end)
    ctx = LB.BookContext(cfg=config, d1=d1, vix=vix, paths=C.paths_of(d1), start=C.START, end=end,
                         period_fn=C.PERIOD_FN, fetch_start=C.FETCH_START, stocks=list(stocks or C.STOCKS),
                         etfs=C.ETFS, macro_df=macro_df)
    _CTX[key] = ctx
    return ctx


def spy_sessions(ctx) -> pd.DatetimeIndex:
    s = pd.DatetimeIndex(ctx.paths[config.MARKET_BENCHMARK].sessions)
    if s.tz is not None:
        s = s.tz_localize(None)
    return s.normalize()


def lagged_events(ctx, lag: int) -> Dict[str, pd.DataFrame]:
    """gap_pead / panic_hammer events with entry `lag` sessions LATER than the engine's t+1 open (same signals)."""
    if lag == 0:
        return LB.long_events(ctx)
    key = ("v4_lag_events", lag)
    if key not in ctx._cache:
        cal = spy_sessions(ctx)
        out = {}
        for sl in SLEEVES:
            _, cands, _ = LB._scan(ctx, ctx.stocks, config.SCANNER_PROFILES[sl])
            c = cands.copy()
            es = pd.DatetimeIndex(pd.to_datetime(c["entry_session"]))
            if es.tz is not None:
                es = es.tz_localize(None)
            pos = cal.get_indexer(es.normalize())
            new = pos + lag
            ok = (pos >= 0) & (new < len(cal))
            c = c[ok].copy()
            c["entry_session"] = cal[new[ok]]
            out[sl] = LB.label(ctx, c, config.profile_setting(sl, "barriers"), config.profile_setting(sl, "portfolio"))
        ctx._cache[key] = out
    return ctx._cache[key]


def long_trades(ctx, caps: Tuple[int, Optional[int]], events: Optional[Dict[str, pd.DataFrame]] = None,
                ev_key: str = "base") -> pd.DataFrame:
    key = ("v4_long", caps, ev_key)
    if key not in ctx._cache:
        ev = events if events is not None else LB.long_events(ctx)
        ev = {k: v for k, v in ev.items() if v is not None and len(v)}
        base = config.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio"]
        pp = dataclasses.replace(base, max_per_sector=caps[0], max_new_per_sector_per_bar=caps[1])
        b = combine_sleeves(ev, pp, sector_of=config.cap_group_for)
        tk = b[b["taken"]].copy()
        tk["size_mode"] = "risk"
        tk["sleeve"] = tk["sleeve"].astype(str)
        ctx._cache[key] = tk
    return ctx._cache[key].copy()


def r2_reg_cfg(ov: dict) -> dict:
    return dict(V2_REG, trend_sma=int(ov.get("sma", 50)), vix_bear_min=float(ov.get("vix_min", 18.0)),
                bear_breadth_max=float(ov.get("breadth", 0.45)))


def overlay_ratio(ctx, ov: dict) -> pd.Series:
    """Session-indexed target short ratio (value at s applied at s's OPEN, decided at the close of s-1)."""
    w = float(ov["weight"])
    if ov["type"] == "r2":
        reg = LB.regime(ctx, r2_reg_cfg(ov))
        h = regime_overlay_ratio(reg, ["BEAR_ACTIVE"], w, use_sub_regime=True)
    elif ov["type"] == "v1":
        h = V.to_session_ratio(VB.signal_close(ctx, ov["sig"], True), w)
    elif ov["type"] == "r2macro":
        h = V.to_session_ratio(VB.signal_close(ctx, {"family": "r2macro", "vix_min": float(ov.get("vix_min", 18.0))},
                                               True), w)
    else:
        raise ValueError(ov["type"])
    h = h.copy()
    h.index = pd.DatetimeIndex(h.index).normalize()
    return h


def overlay_spec(ctx, ov: Optional[dict], lag: int = 0, ratio_override: Optional[pd.Series] = None
                 ) -> Optional[OverlaySpec]:
    if ov is None:
        return None
    h = overlay_ratio(ctx, ov) if ratio_override is None else ratio_override
    if lag:
        h = h.shift(lag).fillna(0.0)
    w = float(ov["weight"])
    return OverlaySpec(hedge_ratio=h, symbol=config.MARKET_BENCHMARK, betas=LB.betas(ctx), max_frac_equity=w,
                       rebalance_band=0.01, mode="equity_short",
                       sleeve="v3b_overlay" if ov["type"] in ("v1", "r2macro") else "regime_overlay")


def run_book(ctx, book: dict, window: Tuple[str, str], scen: dict, trades: Optional[pd.DataFrame] = None,
             ratio_override: Optional[pd.Series] = None, ev_key: Optional[str] = None,
             events: Optional[Dict[str, pd.DataFrame]] = None):
    """Simulate one book on [w0, w1] (fresh $100k, trades selected by signal session)."""
    w0, w1 = window
    if trades is None:
        lag = int(scen.get("entry_lag", 0))
        if events is None and lag:
            events, ev_key = lagged_events(ctx, lag), f"lag{lag}"
        trades = long_trades(ctx, tuple(book["caps"]), events, ev_key or "base")
    costs = config.COSTS
    if float(scen["rt"]) != 2.0 * config.COSTS.cost_bps_per_side:
        costs = dataclasses.replace(config.COSTS, cost_bps_per_side=float(scen["rt"]) / 2.0)
        trades = LB.restate_book_costs(trades, costs)
    sim = dataclasses.replace(BookSimParams(**config.V2_BOOK_SIM_DEFAULTS), borrow_bps=float(scen["borrow"]),
                              idle=scen["idle"], idle_yield_frac=float(scen.get("idle_frac", 1.0)))
    ov = overlay_spec(ctx, book.get("overlay"), int(scen.get("ov_lag", 0)), ratio_override)
    t = LB.in_window(trades, w0, w1)
    return simulate_book(t, ctx.paths, ctx.paths[config.MARKET_BENCHMARK], sim, costs, start=LB._utc(w0),
                         end=LB._utc(w1, True), overlay=ov)


def rets(res) -> pd.Series:
    r = S.returns_from_equity(res.daily_equity, CAP0)
    r.index = pd.DatetimeIndex(r.index)
    return r


def excess_sharpe(r: pd.Series) -> float:
    rf = np.array([tbill_apy_for(pd.Timestamp(d)) for d in r.index]) / 252.0
    x = r.to_numpy() - rf
    sd = r.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(252.0)) if sd > 0 else float("nan")


def metrics(res) -> dict:
    m = book_metrics(res)
    keep = ("pnl", "cagr", "maxdd", "maxdd_usd", "sharpe", "sortino", "calmar", "vol", "pf", "win_pct", "trades",
            "interest_usd", "borrow_usd", "avg_gross", "max_gross", "avg_net", "max_net", "min_net", "avg_short_gross",
            "long_n", "long_R", "long_pnl", "overlay_pnl", "overlay_cost", "overlay_days")
    out = {k: m.get(k) for k in keep}
    out["max_short_gross"] = float(res.short_gross.max())
    out["bars_gross_gt_2"] = int((res.gross_lev > 2.0 + 1e-9).sum())
    out["excess_sharpe"] = excess_sharpe(rets(res))
    return out


def all_books() -> Dict[str, dict]:
    return {**BOOKS, **EXTRA_BOOKS}


# ======================================================================================
# Trial count (prior research artifacts, read only)
# ======================================================================================
def prior_trial_count() -> dict:
    v3 = config.RESEARCH_DIR                        # copies of version_3/outputs/research inside v4_final
    v1 = config.V1_ROOT / "outputs" / "research"    # read only
    out = {}

    def nuniq(p: Path, col: str) -> int:
        return int(pd.read_csv(p)[col].nunique()) if p.is_file() else 0

    def nrows(p: Path) -> int:
        return int(len(pd.read_csv(p))) if p.is_file() else 0
    out["crowding_cap_grid_books"] = nuniq(v1 / "crowding_cap" / "grid.csv", "book")
    out["v2_ls_design_books"] = nuniq(v3 / "v2_ls" / "design_portfolio_rows.csv", "book")
    out["v2_regime_design_books"] = nuniq(v3 / "v2_regime" / "design_portfolio_rows.csv", "book")
    rep = v3 / "v2_regime_report.md"
    nb = 0
    if rep.is_file():
        txt = rep.read_text(encoding="utf-8").split("**Neighbour plateau (2019-2023):**")
        if len(txt) > 1:
            block = txt[1].split("\n\n")[1] if "\n\n" in txt[1] else ""
            nb = sum(1 for ln in block.splitlines() if ln.startswith("| ") and "---" not in ln and "Candidate" not in ln)
    out["v2_regime_neighbours"] = nb
    out["v3_design_books"] = nuniq(v3 / "v3_regime" / "design_portfolio_rows.csv", "book")
    out["v3b_design_books"] = nuniq(v3 / "v3b_regime" / "design_rows.csv", "book")
    out["v3b_neighbours"] = nrows(v3 / "v3b_regime" / "design_neighbours.csv")
    out["v3b_macro_cal_grid"] = nrows(v3 / "v3b_regime" / "macro_cal_grid.csv")
    fam = int(sum(out.values()))
    s1 = {"sleeve1_r1_barrier_grid": nrows(v1 / "r1_barrier_grid_design.csv"),
          "sleeve1_r2_exit_variants": nrows(v1 / "r2_exit_variants_design.csv"),
          "sleeve1_r3_caps": nrows(v1 / "r3_caps_design.csv"), "sleeve1_r5_filters": nrows(v1 / "r5_filters_design.csv"),
          "sleeve1_liquidity": nrows(v1 / "liquidity_floor_design.csv"), "sleeve1_shorts": nrows(v1 / "shorts_design.csv")}
    return {"confluence_family": out, "confluence_family_total": fam, "sleeve1_family": s1,
            "project_total": fam + int(sum(s1.values())),
            "note": "lower bound: the external screen that produced gap_pead / panic_hammer saw 2019-2026 with an "
                    "unknown number of trials, and ad-hoc runs that left no artifact are not counted"}


def prior_sharpe_var() -> dict:
    v3 = config.RESEARCH_DIR
    vals = []
    for p in (v3 / "v2_ls" / "design_portfolio_rows.csv", v3 / "v2_regime" / "design_portfolio_rows.csv",
              v3 / "v3_regime" / "design_portfolio_rows.csv", v3 / "v3b_regime" / "design_rows.csv"):
        if p.is_file():
            df = pd.read_csv(p)
            vals += df.loc[df["window"] == "2019-2023", "sharpe"].dropna().tolist()
    v = np.asarray(vals, float)
    return {"n": int(len(v)), "var_ann": float(v.var(ddof=1)) if len(v) > 1 else 0.0,
            "var_daily": float(v.var(ddof=1) / 252.0) if len(v) > 1 else 0.0}


# ======================================================================================
# Section: prereg
# ======================================================================================
def section_prereg(args) -> None:
    if PREREG.is_file():
        raise SystemExit(f"{PREREG} exists: the pre-registration is one-shot (refusing to overwrite)")
    obj = {
        "title": "Project Trident v4_final - L1 + R2 overfitting / survivorship / live-readiness audit",
        "created": stamp(),
        "code_sha16": code_hashes(),
        "data": {"daily_cache": "../data/cache (read only)", "macro_cache": "v4_final/data/cache/macro_regime.parquet",
                 "macro_sha16": sha16(config.MACRO_REGIME_CACHE_FILE), "end": C.FULL_END},
        "frozen_specs": {"L0": {"max_concurrent_positions": 10, "max_per_sector": 2, "max_new_per_sector_per_bar": None},
                         "L1": {"max_concurrent_positions": 10, "max_per_sector": 2, "max_new_per_sector_per_bar": 1},
                         "R2": {"regime": V2_REG, "active": "BEAR_ACTIVE", "overlay": "equity_short", "weight": 0.5,
                                "max_frac_equity": 0.5, "band": 0.01, "execution": "decided at close s-1, traded at open s"},
                         "V1_tsgate_eq50": {"signal": SIG_V1, "weight": 0.5, "max_frac_equity": 0.5},
                         "R2macro_diagnostic": R2MACRO, "no_tuning": "none of these thresholds is changed by this audit"},
        "books": {k: v for k, v in all_books().items()}, "candidate_order": CANDIDATE_ORDER,
        "windows": WINDOWS, "calendar_years": YEARS, "covid_exclusion": COVID_EXCL, "crash_2020_window": CRASH_2020,
        "friction_scenarios": SCENARIOS,
        "tests": {
            "A1_window_year_stability": "4 books x 5 windows x 7 scenarios; calendar-year table from the 2019-2026 run",
            "A2_single_episode": "ex-2020-03/04 metrics; top-1 / top-3 overlay episodes zeroed (re-simulated); top-1 / "
                                 "top-3 long trades removed (re-simulated); share of the overlay P&L earned 2020-02-20.."
                                 "2020-04-30",
            "A3_pre2019": "R2-macro (no breadth) and V1 on 2007-2018 SPY proxy (0.5 SPY + overlay, open-to-open, 5 bps "
                          "/ side, 100 bps borrow); windows " + ", ".join(PRE_WINDOWS) + "; R2-macro grid sma {40,50,63} "
                          "x vix_min {15,18,21}; reading: positive expected value iff overlay %/yr > 0 on 2007-2018 AND "
                          "2010-2018",
            "A4_plateau": {"L1_caps": L1_CAP_NEIGHBOURS, "R2_one_at_a_time": R2_GRID, "V1": V1_NEIGHBOURS,
                           "V1_weight": V1_WEIGHT_NEIGHBOURS, "pbo_universe": "L0, L1-cap grid solo (6), L1-cap grid x "
                           "R2 centre (6), full R2 grid on L1 (108), V1 centre + neighbours on L1 (7); duplicates by "
                           "identical return series removed"},
            "A5_nulls": {"bootstrap": {"draws": N_BOOT, "mean_block": BOOT_BLOCK, "sensitivity_blocks": BOOT_BLOCK_SENS,
                                       "seed": BOOT_SEED, "paired_differences": ["L1+R2 - L1", "L1+R2 - L0", "L1+V1 - L1"]},
                         "permutation": {"draws": N_PERM, "kind": "circular shift of the session hedge ratio inside "
                                         "2019-2026, offsets U[21, m-21]", "statistic": "base_none Sharpe 2019-2026",
                                         "books": ["L1+R2", "L1+V1"], "seed": PERM_SEED},
                         "dsr": "Bailey & Lopez de Prado 2014 on base_none daily returns; N and V per G4; sensitivity N "
                                "in {50, 100, 200, counted}", "pbo": {"method": "CSCV", "blocks": PBO_BLOCKS,
                                                                      "metric": "Sharpe", "flag": "PBO > 0.5 = overfit warning"}},
            "B_survivorship": {"pit_check": "data/universe/wide_pit.csv, ../data/universe, env / .env keys",
                               "drop_top_k": "k in {3, 5} symbols ranked by L1 base 2019-2026 long P&L; removed from "
                                             "trading AND breadth; all 4 books re-run (base, realistic_none)",
                               "distress_mc": {"books": ["L1", "L1+R2", "L1+V1"], "rates_per_year_of_85": MC_RATES,
                                               "pools": MC_POOLS, "draws": MC_DRAWS, "loss_uniform": MC_LOSS,
                                               "seed": MC_SEED, "mechanics": "per calendar year K ~ Poisson(rate x 85 x "
                                               "year fraction) taken long trades (same draws for all books) get exit "
                                               "price = entry x (1 - L) at their exit time"},
                               "adversarial": f"per year ceil(rate x 85 x year fraction) worst-net_R trades of the pool -> "
                                              f"loss {ADV_LOSS}", "breaks_if": "median (or deterministic) 2019-2026 base "
                                              "CAGR <= 0 OR Sharpe < 0.5",
                               "breadth": "L1+R2 vs L1+R2macro sessions / P&L; share of macro-on sessions vetoed by breadth"},
            "C_realism": {"fill_timing": "verify t+1 open entries; one-session-later entry (t+2 open) variant; mean "
                                         "close(t)->open(t+1) of taken trades", "overlay_lag": "R2 / V1 one session later",
                          "h1_vs_1d": f"entry_session >= {H1_START}", "accounting": "manifest, ex-div gap test, gross audit",
                          "truncation": list(TRUNC_CUTS)},
        },
        "gates": GATES, "status_rule": STATUS_RULE,
        "trial_count_prior": prior_trial_count(), "prior_sharpe_var": prior_sharpe_var(),
        "bias_disclosure": [
            "2019-2026 was observed in v1, v2, v3 and v3b; L1 + R2 was itself assembled AFTER seeing the v3 informational "
            "L1 ablation (2019-2026 Sharpe 1.24) - this audit is a re-test of a post-hoc combination, not a clean holdout.",
            "gap_pead / panic_hammer thresholds came from an external screen that saw 2019-2026.",
            "config.UNIVERSE = 85 large caps that survived to 2026 (survivorship); R2 breadth is computed on them.",
            "Before this file was written, one smoke run of the fork reproduced the PUBLISHED v3b L1 + R2 2019-2026 base "
            "numbers (Sharpe 1.24, P&L $190,668, MaxDD -11.21%) to confirm the fork; no new metric was computed.",
            "Before this file was written, the v4 unit tests were run as code checks: synthetic accounting / statistics "
            "tests and the two real-cache causality tests (next-open entry timing; truncation invariance at 2022-06-30), "
            "which return booleans only. No performance metric of any v4 book was computed before pre-registration.",
        ],
        "amendment_policy": "Gate thresholds, scenarios, books and candidate order are immutable. If evaluation code must be "
                            "fixed after this file is written, the change, its reason and the new SHA-16 are appended to "
                            "outputs/research/v4/prereg_amendments.json; the verdict lists every hash difference.",
    }
    PREREG.parent.mkdir(parents=True, exist_ok=True)
    PREREG.write_text(json.dumps(obj, indent=2, default=C.jdefault))
    log(f"wrote {PREREG} ({len(PREREG.read_bytes())} bytes)")


def _prereg() -> dict:
    if not PREREG.is_file():
        raise SystemExit("run `prereg` first: no evaluation before the pre-registration exists")
    return json.loads(PREREG.read_text())


# ======================================================================================
# Section: core
# ======================================================================================
def overlay_episodes(res) -> List[dict]:
    ov = res.overlay
    if not len(ov):
        return []
    sess = pd.DatetimeIndex(ov["session"])
    act = (ov["shares"].to_numpy() != 0)
    pnl = ov["pnl_usd"].to_numpy(float)
    eps = []
    for a, b in S.run_episodes(act):
        b2 = min(b + 1, len(act) - 1)                 # the exit happens at the next open: include that bar's gap
        eps.append({"first": str(sess[a].date()), "last": str(sess[b].date()), "sessions": int(b - a + 1),
                    "pnl": float(pnl[a:b2 + 1].sum()), "i0": int(a), "i1": int(b)})
    return eps


def excl_metrics(r: pd.Series) -> dict:
    return {"full": S.metrics_from_returns(r), "ex_covid": S.metrics_from_returns(S.drop_sessions(r, *COVID_EXCL))}


def section_core(args) -> None:
    _prereg()
    ctx = make_ctx()
    t0 = time.time()
    # parity with the inherited builders (L0 / L1 / L1+R2 via ls_book, L1+V1 via v3b_book)
    ref_specs = {"L0": {"long": {"portfolio": "L0"}, "sleeves": [], "sim": {}},
                 "L1": {"long": {"portfolio": "L1"}, "sleeves": [], "sim": {}},
                 "L1+R2": copy.deepcopy(config.V4_BOOK_PROFILES["trident_v4_l1_r2"]),
                 "L1+V1": copy.deepcopy(config.V4_BOOK_PROFILES["trident_v4_l1_v1"])}
    parity = {}
    for nm, sp in ref_specs.items():
        a = book_metrics(VB.run_window(ctx, sp, *FULL))
        b = book_metrics(run_book(ctx, BOOKS[nm], FULL, SCENARIOS["base"]))
        parity[nm] = {"ref_pnl": a["pnl"], "v4_pnl": b["pnl"], "abs_diff": abs(a["pnl"] - b["pnl"])}
        assert abs(a["pnl"] - b["pnl"]) < 1e-6, (nm, a["pnl"], b["pnl"])
    log(f"parity ok {json.dumps({k: round(v['v4_pnl'], 2) for k, v in parity.items()})}")
    rows, years, retmat = [], [], {}
    for scen_name, scen in SCENARIOS.items():
        for bname, book in all_books().items():
            for wname, win in WINDOWS.items():
                res = run_book(ctx, book, win, scen)
                rows.append({"book": bname, "scenario": scen_name, "window": wname, **metrics(res)})
                if wname == "2019-2026":
                    if scen_name in ("base", "base_none", "realistic_none"):
                        yt = book_year_table(res)
                        yt.insert(0, "scenario", scen_name)
                        yt.insert(0, "book", bname)
                        years.append(yt)
                    if scen_name in ("base", "base_none", "realistic_none", "adverse"):
                        retmat[f"{bname}|{scen_name}"] = rets(res)
        log(f"scenario {scen_name} done ({time.time() - t0:.0f}s)")
    save_csv("core_rows", pd.DataFrame(rows))
    save_csv("core_years", pd.concat(years, ignore_index=True))
    rm = pd.DataFrame(retmat)
    rm.index.name = "session"
    rm.reset_index().to_csv(OUT / "core_returns.csv", index=False)
    save_json("core_parity", parity)
    log(f"core done in {time.time() - t0:.0f}s")


def section_core_a2(args) -> None:
    _prereg()
    ctx = make_ctx()
    t0 = time.time()
    # ---- A2: COVID exclusion, crash share, episode / trade removal (base, base_none, realistic_none) ----
    a2 = {}
    for scen_name in ("base", "base_none", "realistic_none"):
        scen = SCENARIOS[scen_name]
        blk = {}
        for bname, book in all_books().items():
            res = run_book(ctx, book, FULL, scen)
            r = rets(res)
            d = {"metrics": excl_metrics(r)}
            ov = res.overlay
            if len(ov):
                ses = pd.DatetimeIndex(ov["session"])
                p = ov["pnl_usd"].to_numpy(float)
                in_cr = (ses >= pd.Timestamp(CRASH_2020[0])) & (ses <= pd.Timestamp(CRASH_2020[1]))
                in_cv = (ses >= pd.Timestamp(COVID_EXCL[0])) & (ses <= pd.Timestamp(COVID_EXCL[1]))
                d["overlay"] = {"total": float(p.sum()), "crash_2020": float(p[in_cr].sum()),
                                "ex_covid": float(p[~in_cv].sum()), "active_sessions": int((ov["shares"] != 0).sum())}
                eps = overlay_episodes(res)
                d["episodes"] = [{k: v for k, v in e.items() if k not in ("i0", "i1")} for e in eps]
                ranked = sorted(eps, key=lambda e: -e["pnl"])
                for k in (1, 3):
                    h = overlay_ratio(ctx, book["overlay"]).copy()
                    for e in ranked[:k]:
                        a_, b_ = pd.Timestamp(e["first"]), pd.Timestamp(e["last"])
                        h.loc[(h.index >= a_) & (h.index <= b_)] = 0.0
                    rk = run_book(ctx, book, FULL, scen, ratio_override=h)
                    d[f"drop_top{k}_overlay_episodes"] = {"removed": [(e["first"], e["last"], e["pnl"]) for e in ranked[:k]],
                                                          "metrics": excl_metrics(rets(rk))["full"],
                                                          "pnl": float(book_metrics(rk)["pnl"])}
            tr = res.trades[(~res.trades["skipped"].astype(bool)) & (res.trades["side"] == "long")]
            top = tr.sort_values("pnl_net", ascending=False)
            base_tr = long_trades(ctx, tuple(book["caps"]))
            for k in (1, 3):
                rows_k = list(zip(top["symbol"].head(k), pd.to_datetime(top["entry_ts"].head(k), utc=True),
                                  top["pnl_net"].head(k)))
                drop = {(s_, e_) for s_, e_, _ in rows_k}
                keep = [(s_, e_) not in drop for s_, e_ in zip(base_tr["symbol"], pd.to_datetime(base_tr["entry_ts"], utc=True))]
                rk = run_book(ctx, book, FULL, scen, trades=base_tr[keep].copy())
                d[f"drop_top{k}_trades"] = {"removed": [(s_, str(e_.date()), float(p_)) for s_, e_, p_ in rows_k],
                                            "metrics": excl_metrics(rets(rk))["full"], "pnl": float(book_metrics(rk)["pnl"])}
            blk[bname] = d
        a2[scen_name] = blk
        log(f"A2 {scen_name} done ({time.time() - t0:.0f}s)")
    save_json("core_a2", jround(a2))

    # ---- breadth dependence of R2 ----
    reg = LB.regime(ctx, r2_reg_cfg(R2C))
    f = VB.v3b_features(ctx, True)
    sess = spy_sessions(ctx)
    sess = sess[(sess >= pd.Timestamp(FULL[0])) & (sess <= pd.Timestamp(FULL[1]))]
    r2_on = (reg["sub_regime_close"].reindex(sess) == "BEAR_ACTIVE").to_numpy()
    mac = VB.signal_close(ctx, {"family": "r2macro", "vix_min": 18.0}, True).reindex(sess).fillna(0).to_numpy() > 0.5
    v1 = VB.signal_close(ctx, SIG_V1, True).reindex(sess).fillna(0).to_numpy() > 0.5
    br = reg["breadth"].reindex(sess).to_numpy()
    breadth = {"sessions": int(len(sess)), "r2_on": int(r2_on.sum()), "r2macro_on": int(mac.sum()), "v1_on": int(v1.sum()),
               "both_r2_r2macro": int((r2_on & mac).sum()), "r2macro_on_breadth_veto": int((mac & ~r2_on).sum()),
               "r2_on_not_macro": int((r2_on & ~mac).sum()), "r2_and_v1": int((r2_on & v1).sum()),
               "breadth_median_when_macro_on": float(np.nanmedian(br[mac])) if mac.any() else None,
               "veto_share_of_macro_on": float((mac & ~r2_on).sum() / max(1, mac.sum()))}
    save_json("core_breadth", breadth)
    log(f"core_a2 done in {time.time() - t0:.0f}s")


# ======================================================================================
# Section: plateau (+ PBO universe)
# ======================================================================================
def r2_variant(**kw) -> dict:
    o = dict(R2C)
    o.update(kw)
    return o


def plateau_books() -> Dict[str, Dict[str, dict]]:
    out = {"L1+R2": {}, "L1+V1": {}, "L1": {}}
    for caps in L1_CAP_NEIGHBOURS:
        tag = f"caps{caps[0]}_{caps[1]}"
        out["L1+R2"][tag] = {"caps": caps, "overlay": dict(R2C)}
        out["L1+V1"][tag] = {"caps": caps, "overlay": copy.deepcopy(V1C)}
        out["L1"][tag] = {"caps": caps, "overlay": None}
    for k, vals in R2_GRID.items():
        for v in vals:
            if v == R2C[k]:
                continue
            out["L1+R2"][f"{k}{v:g}"] = {"caps": L1_CAPS, "overlay": r2_variant(**{k: v})}
    for nm, patch in V1_NEIGHBOURS.items():
        ov = copy.deepcopy(V1C)
        ov["sig"].update(patch)
        out["L1+V1"][nm] = {"caps": L1_CAPS, "overlay": ov}
    for w in V1_WEIGHT_NEIGHBOURS:
        ov = copy.deepcopy(V1C)
        ov["weight"] = w
        out["L1+V1"][f"N_w{w:g}"] = {"caps": L1_CAPS, "overlay": ov}
    return out


def pbo_universe() -> Dict[str, dict]:
    u = {"L0": BOOKS["L0"]}
    for caps in [L1_CAPS] + L1_CAP_NEIGHBOURS:
        u[f"solo_caps{caps[0]}_{caps[1]}"] = {"caps": caps, "overlay": None}
        u[f"r2c_caps{caps[0]}_{caps[1]}"] = {"caps": caps, "overlay": dict(R2C)}
    for w in R2_GRID["weight"]:
        for sma in R2_GRID["sma"]:
            for vm in R2_GRID["vix_min"]:
                for b in R2_GRID["breadth"]:
                    u[f"r2_w{w:g}_s{sma}_v{vm:g}_b{b:g}"] = {"caps": L1_CAPS,
                                                            "overlay": r2_variant(weight=w, sma=sma, vix_min=vm, breadth=b)}
    u["v1_centre"] = {"caps": L1_CAPS, "overlay": copy.deepcopy(V1C)}
    for nm, bk in plateau_books()["L1+V1"].items():
        if not nm.startswith("caps"):
            u[f"v1_{nm}"] = bk
    return u


def v4_config_count() -> int:
    """Distinct book configurations evaluated by v4 (books, plateau neighbours, PBO universe)."""
    allb = list(all_books().values()) + list(pbo_universe().values()) + \
        [bk for c in plateau_books().values() for bk in c.values()]
    return len({json.dumps(b, sort_keys=True, default=str) for b in allb})


def g3_rule(c: dict, l0: dict) -> bool:
    return bool(c["sharpe"] > l0["sharpe"] and c["calmar"] > l0["calmar"])


def section_plateau(args) -> None:
    _prereg()
    ctx = make_ctx()
    t0 = time.time()
    res_cache: Dict[str, dict] = {}

    def ev(book: dict, scen: str) -> dict:
        key = json.dumps(book, sort_keys=True, default=str) + scen
        if key not in res_cache:
            r = rets(run_book(ctx, book, FULL, SCENARIOS[scen]))
            res_cache[key] = {"r": r, **excl_metrics(r)}
        return res_cache[key]
    l0 = ev(BOOKS["L0"], "base")
    l1 = ev(BOOKS["L1"], "base")
    rows = []
    for cand, nbs in plateau_books().items():
        centre = ev(BOOKS[cand], "base")
        for nm, bk in nbs.items():
            e = ev(bk, "base")
            rows.append({"candidate": cand, "neighbour": nm, "sharpe": e["full"]["sharpe"], "calmar": e["full"]["calmar"],
                         "cagr": e["full"]["cagr"], "maxdd": e["full"]["maxdd"], "sharpe_ex": e["ex_covid"]["sharpe"],
                         "calmar_ex": e["ex_covid"]["calmar"], "maxdd_ex": e["ex_covid"]["maxdd"],
                         "pass_g3_rule_ex_covid": g3_rule(e["ex_covid"], l0["ex_covid"]),
                         "beats_L0_full": g3_rule(e["full"], l0["full"]),
                         "beats_L1_sharpe_full": bool(e["full"]["sharpe"] > l1["full"]["sharpe"]),
                         "beats_L1_sharpe_ex": bool(e["ex_covid"]["sharpe"] > l1["ex_covid"]["sharpe"]),
                         "centre_sharpe": centre["full"]["sharpe"], "centre_sharpe_ex": centre["ex_covid"]["sharpe"]})
    pl = pd.DataFrame(rows)
    save_csv("plateau_neighbours", pl)
    log(f"plateau neighbours done ({time.time() - t0:.0f}s)")
    # PBO universe (base_none returns, the G4 basis)
    u = pbo_universe()
    cols, seen = {}, {}
    for nm, bk in u.items():
        r = ev(bk, "base_none")["r"]
        sig = hashlib.sha256(np.round(r.to_numpy(), 12).tobytes()).hexdigest()
        if sig in seen:
            continue
        seen[sig] = nm
        cols[nm] = r
    M = pd.DataFrame(cols)
    M.index.name = "session"
    M.reset_index().to_csv(OUT / "pbo_universe_returns.csv", index=False)
    save_json("plateau_meta", {"pbo_universe_named": len(u), "pbo_universe_unique": int(M.shape[1]),
                               "duplicates": {nm: seen[h] for nm, h in
                                              ((n, hashlib.sha256(np.round(ev(b, 'base_none')['r'].to_numpy(), 12)
                                                                  .tobytes()).hexdigest()) for n, b in u.items())
                                              if seen.get(h) != nm},
                               "l0_base_full": l0["full"], "l0_base_ex": l0["ex_covid"]})
    log(f"plateau + PBO universe done in {time.time() - t0:.0f}s ({M.shape[1]} unique configs)")


# ======================================================================================
# Section: perm (resumable)
# ======================================================================================
def section_perm(args) -> None:
    _prereg()
    ctx = make_ctx()
    t0 = time.time()
    budget = float(args.budget)
    state_p = OUT / "perm_state.json"
    st = json.loads(state_p.read_text()) if state_p.is_file() else {}
    sess = spy_sessions(ctx)
    win = (sess >= pd.Timestamp(FULL[0])) & (sess <= pd.Timestamp(FULL[1]))
    rng = np.random.default_rng(PERM_SEED)
    m = int(win.sum())
    offs = rng.integers(21, m - 21, size=N_PERM)
    for bname in ("L1+R2", "L1+V1"):
        book = BOOKS[bname]
        s = st.setdefault(bname, {"null": [], "actual": None, "null_overlay": [], "actual_overlay": None})
        if s["actual"] is None:
            res = run_book(ctx, book, FULL, SCENARIOS["base_none"])
            s["actual"] = book_metrics(res)["sharpe"]
            s["actual_overlay"] = book_metrics(res)["overlay_pnl"]
        h = overlay_ratio(ctx, book["overlay"]).reindex(sess).fillna(0.0)
        vals = h[win].to_numpy()
        while len(s["null"]) < N_PERM:
            if time.time() - t0 > budget:
                state_p.write_text(json.dumps(st))
                log(f"PARTIAL {bname}: {len(s['null'])}/{N_PERM}")
                return
            k = int(offs[len(s["null"])])
            h2 = h.copy()
            h2[win] = np.roll(vals, k)
            mm = book_metrics(run_book(ctx, book, FULL, SCENARIOS["base_none"], ratio_override=h2))
            s["null"].append(mm["sharpe"])
            s["null_overlay"].append(mm["overlay_pnl"])
        state_p.write_text(json.dumps(st))
        log(f"{bname} permutation complete")
    out = {}
    for bname, s in st.items():
        nl = np.asarray(s["null"], float)
        out[bname] = {"n": int(len(nl)), "actual_sharpe": s["actual"], "p_value": float((1 + np.sum(nl >= s["actual"])) / (1 + len(nl))),
                      "null_mean": float(nl.mean()), "null_p50": float(np.median(nl)), "null_p90": float(np.quantile(nl, 0.9)),
                      "null_p95": float(np.quantile(nl, 0.95)), "actual_overlay_pnl": s["actual_overlay"],
                      "null_overlay_mean": float(np.mean(s["null_overlay"])),
                      "p_overlay": float((1 + np.sum(np.asarray(s["null_overlay"]) >= s["actual_overlay"])) / (1 + len(nl)))}
    save_json("perm", jround(out))
    log("DONE perm")


# ======================================================================================
# Section: stats (bootstrap, DSR, PBO)
# ======================================================================================
def section_stats(args) -> None:
    pr = _prereg()
    rm = pd.read_csv(OUT / "core_returns.csv", parse_dates=["session"]).set_index("session")
    books = ["L0", "L1", "L1+R2", "L1+V1"]
    R = rm[[f"{b}|base_none" for b in books]].dropna()
    out = {"bootstrap": {}, "paired": {}}
    for blk in (BOOT_BLOCK,) + tuple(BOOT_BLOCK_SENS):
        bs = S.bootstrap_sharpes(R.to_numpy(), blk, N_BOOT, BOOT_SEED)
        d = {}
        for j, b in enumerate(books):
            d[b] = {"p05": float(np.nanquantile(bs[:, j], 0.05)), "p50": float(np.nanquantile(bs[:, j], 0.50)),
                    "p95": float(np.nanquantile(bs[:, j], 0.95)), "share_le_0": float(np.mean(bs[:, j] <= 0))}
        out["bootstrap"][f"block{blk}"] = d
        pairs = {}
        for a, b in (("L1+R2", "L1"), ("L1+R2", "L0"), ("L1+V1", "L1"), ("L1", "L0")):
            diff = bs[:, books.index(a)] - bs[:, books.index(b)]
            pairs[f"{a} - {b}"] = {"p05": float(np.nanquantile(diff, 0.05)), "p50": float(np.nanquantile(diff, 0.5)),
                                   "share_gt_0": float(np.mean(diff > 0))}
        out["paired"][f"block{blk}"] = pairs
    # DSR
    M = pd.read_csv(OUT / "pbo_universe_returns.csv", parse_dates=["session"]).set_index("session").dropna()
    sr_d = M.mean() / M.std(ddof=1)
    var_v4 = float(sr_d.var(ddof=1))
    prior = pr["prior_sharpe_var"]
    var_used = max(var_v4, float(prior["var_daily"]))
    n_prior = int(pr["trial_count_prior"]["confluence_family_total"])
    n_v4 = v4_config_count()
    n_counted = n_prior + n_v4
    n_used = max(int(GATES["G4_overfitting"]["n_trials_min"]), n_counted)
    dsr = {"var_sr_daily_v4": var_v4, "var_sr_daily_prior": float(prior["var_daily"]), "var_used": var_used,
           "n_prior": n_prior, "n_v4": n_v4, "n_counted": n_counted, "n_used": n_used, "books": {}}
    for b in books:
        x = R[f"{b}|base_none"].to_numpy()
        dsr["books"][b] = {"main": S.deflated_sharpe(x, n_used, var_used),
                           "sensitivity": {str(n): S.deflated_sharpe(x, n, var_used)["dsr"] for n in (50, 100, 200, n_counted)},
                           "sensitivity_var_v4_only": {str(n): S.deflated_sharpe(x, n, var_v4)["dsr"]
                                                       for n in (50, 100, 200, n_counted)}}
    out["dsr"] = dsr
    out["pbo"] = S.pbo_cscv(M.to_numpy(), PBO_BLOCKS)
    # rank of the frozen candidates inside the PBO universe (full sample)
    ann = sr_d * math.sqrt(252.0)
    out["universe_rank"] = {"n": int(len(ann)), "r2c_caps2_1_rank": int((ann > ann.get("r2c_caps2_1", np.nan)).sum() + 1)
                            if "r2c_caps2_1" in ann else None,
                            "max_sharpe": float(ann.max()), "argmax": str(ann.idxmax()), "median_sharpe": float(ann.median())}
    save_json("stats", jround(out))
    log("DONE stats")


# ======================================================================================
# Section: pre2019 (macro only, <= 2018-12-31 asserted)
# ======================================================================================
def macro_upto(end: str) -> pd.DataFrame:
    m = pd.read_parquet(config.MACRO_REGIME_CACHE_FILE)
    m.index = pd.DatetimeIndex(m.index).normalize()
    m = m.loc[m.index <= pd.Timestamp(end)].copy()
    assert m.index.max() <= pd.Timestamp(end)
    return m


def r2macro_custom(f: pd.DataFrame, sma: int, vix_min: float) -> pd.Series:
    sm = f["close"].rolling(sma, min_periods=sma).mean()
    td = (f["close"] < sm) & ((sm / sm.shift(10) - 1.0) < 0.0)
    return (td & (f["vix"] >= vix_min) & (f["vix"] > f["vix_sma10"])).astype(float).fillna(0.0)


def proxy_eval(macro: pd.DataFrame, sig_close: pd.Series, weight: float, w0: str, w1: str) -> dict:
    """Overlay on SPY alone: h_t = weight x signal(close t-1), held open_t -> open_t+1; proxy = 0.5 SPY + overlay."""
    o = macro["open"].astype(float)
    h = V.to_session_ratio(sig_close.reindex(macro.index).fillna(0.0), weight)
    r = (o.shift(-1) / o - 1.0).fillna(0.0)
    ov = -h * r - 0.0005 * h.diff().abs().fillna(h.abs()) - h * 0.01 / 252.0
    base = 0.5 * r
    sel = (macro.index >= pd.Timestamp(w0)) & (macro.index <= pd.Timestamp(w1))
    ov, base, hs = ov[sel], base[sel], h[sel]
    yrs = len(ov) / 252.0
    m0, m1 = S.metrics_from_returns(base), S.metrics_from_returns(base + ov)
    act = hs > 1e-9
    fw = {}
    for hz in (5, 10, 20):
        fr = (o.shift(-hz) / o - 1.0).reindex(hs.index)
        ok = fr.notna() & act
        fw[f"fwd{hz}_on_pct"] = 100.0 * float(fr[ok].mean()) if ok.any() else None
        fw[f"fwd{hz}_off_pct"] = 100.0 * float(fr[(~act) & fr.notna()].mean())
    return {"span": [w0, w1], "on_pct": 100.0 * float(act.mean()), "active_sessions": int(act.sum()),
            "episodes": int((act & ~act.shift(1, fill_value=False)).sum()),
            "overlay_ret_pa_pct": 100.0 * float(ov.sum()) / yrs, "overlay_total_pct": 100.0 * float(ov.sum()),
            "proxy_sharpe_base": m0["sharpe"], "proxy_sharpe": m1["sharpe"], "proxy_dsharpe": m1["sharpe"] - m0["sharpe"],
            "proxy_maxdd_base": m0["maxdd"], "proxy_maxdd": m1["maxdd"], "proxy_calmar_base": m0["calmar"],
            "proxy_calmar": m1["calmar"], **fw}


def section_pre2019(args) -> None:
    _prereg()
    m = macro_upto(PRE_SPAN[1])
    f = V.add_v3b_features(compute_regime_features(m), m, use_vix3m=True)
    sigs = {"R2macro (sma50, vix>=18)": r2macro_custom(f, 50, 18.0), "V1_tsgate_eq50": V.signal_close(f, m, SIG_V1)}
    ref = V.r2macro_close(f, 18.0)
    assert float((ref - sigs["R2macro (sma50, vix>=18)"]).abs().max()) == 0.0
    out = {"windows": {}, "grid": [], "v1_neighbours": [], "macro_last": str(m.index.max().date())}
    for nm, sg in sigs.items():
        out["windows"][nm] = {wn: proxy_eval(m, sg, 0.5, *w) for wn, w in PRE_WINDOWS.items()}
    for sma in (40, 50, 63):
        for vm in (15.0, 18.0, 21.0):
            e = proxy_eval(m, r2macro_custom(f, sma, vm), 0.5, *PRE_WINDOWS["2007-2018"])
            e2 = proxy_eval(m, r2macro_custom(f, sma, vm), 0.5, *PRE_WINDOWS["2010-2018 (ex-GFC)"])
            out["grid"].append({"sma": sma, "vix_min": vm, "overlay_pa_0718": e["overlay_ret_pa_pct"],
                                "overlay_pa_1018": e2["overlay_ret_pa_pct"], "dsharpe_0718": e["proxy_dsharpe"],
                                "on_pct": e["on_pct"]})
    for nm, patch in V1_NEIGHBOURS.items():
        sp = dict(SIG_V1, **patch)
        e = proxy_eval(m, V.signal_close(f, m, sp), 0.5, *PRE_WINDOWS["2007-2018"])
        e2 = proxy_eval(m, V.signal_close(f, m, sp), 0.5, *PRE_WINDOWS["2010-2018 (ex-GFC)"])
        out["v1_neighbours"].append({"neighbour": nm, "overlay_pa_0718": e["overlay_ret_pa_pct"],
                                     "overlay_pa_1018": e2["overlay_ret_pa_pct"], "dsharpe_0718": e["proxy_dsharpe"]})
    out["reading"] = {nm: bool(out["windows"][nm]["2007-2018"]["overlay_ret_pa_pct"] > 0
                               and out["windows"][nm]["2010-2018 (ex-GFC)"]["overlay_ret_pa_pct"] > 0) for nm in sigs}
    save_json("pre2019", jround(out))
    log("DONE pre2019")


# ======================================================================================
# Section: surv (resumable)
# ======================================================================================
def pit_check() -> dict:
    cands = [ROOT / "data" / "universe" / "wide_pit.csv", config.V1_ROOT / "data" / "universe" / "wide_pit.csv",
             ROOT / "data" / "universe" / "wide_pit_strict.csv", config.V1_ROOT / "data" / "cache_wide"]
    env_files = [p for p in config.ENV_SEARCH_PATHS]
    return {"pit_files": {str(p.relative_to(config.V1_ROOT.parent)) if config.V1_ROOT.parent in p.parents else str(p):
                          p.exists() for p in cands},
            "env_files": {p.name + " @ " + p.parent.name: p.is_file() for p in env_files},
            "keys_available": {k: bool(v) for k, v in getattr(config, "KEYS_AVAILABLE", {}).items()},
            "alpaca_key_set": bool(config.ALPACA_API_KEY), "fmp_key_set": bool(getattr(config, "FMP_API_KEY", "")),
            "pit_available": any(p.exists() for p in cands[:3])}


def inject(trades: pd.DataFrame, hits: Dict[Tuple[str, str], float]) -> pd.DataFrame:
    t = trades.copy()
    key = list(zip(t["symbol"], pd.to_datetime(t["entry_ts"], utc=True).astype(str)))
    loss = np.array([hits.get(k, np.nan) for k in key])
    m = np.isfinite(loss)
    if m.any():
        t.loc[m, "exit_price"] = t.loc[m, "entry_price"].to_numpy(float) * (1.0 - loss[m])
        t.loc[m, "exit_reason"] = "sl"
        if "exit_legs" in t.columns:
            t.loc[m, "exit_legs"] = np.nan
        risk = (t.loc[m, "entry_price"] - t.loc[m, "sl_price"]).abs().to_numpy(float)
        t.loc[m, "net_R"] = (t.loc[m, "exit_price"].to_numpy(float) - t.loc[m, "entry_price"].to_numpy(float)) / risk
    return t


def year_frac(y: int) -> float:
    a, b = max(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(FULL[0])), min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp(FULL[1]))
    return max(0.0, (b - a).days + 1) / 365.0


def section_surv(args) -> None:
    _prereg()
    ctx = make_ctx()
    t0 = time.time()
    budget = float(args.budget)
    if not (OUT / "surv_static.json").is_file():
        out = {"pit": pit_check()}
        res = run_book(ctx, BOOKS["L1"], FULL, SCENARIOS["base"])
        tr = res.trades[(~res.trades["skipped"].astype(bool)) & (res.trades["side"] == "long")]
        by = tr.groupby("symbol")["pnl_net"].sum().sort_values(ascending=False)
        out["top_symbols"] = [(s, float(v)) for s, v in by.head(10).items()]
        out["sleeve_pnl"] = tr.groupby("sleeve")["pnl_net"].sum().to_dict()
        out["drop_top"] = {}
        for k in (3, 5):
            drop = list(by.index[:k])
            keep = [s for s in C.STOCKS if s not in drop]
            ctx2 = LB.BookContext(cfg=config, d1=ctx.d1, vix=ctx.vix, paths=ctx.paths, start=ctx.start, end=ctx.end,
                                  period_fn=ctx.period_fn, fetch_start=ctx.fetch_start, stocks=keep, etfs=ctx.etfs,
                                  macro_df=ctx.macro_df)
            ctx2._cache["long_events"] = {sl: ev[~ev["symbol"].isin(drop)].copy() for sl, ev in LB.long_events(ctx).items()}
            blk = {"dropped": drop}
            for bname, book in BOOKS.items():
                for scen in ("base", "realistic_none"):
                    for wn in ("2019-2026", "2021-2026"):
                        blk[f"{bname}|{scen}|{wn}"] = metrics(run_book(ctx2, book, WINDOWS[wn], SCENARIOS[scen]))
            out["drop_top"][str(k)] = blk
        # deterministic adversarial
        lt = long_trades(ctx, L1_CAPS)
        lt["entry_year"] = pd.to_datetime(lt["entry_ts"], utc=True).dt.tz_convert("America/New_York").dt.year
        lt = lt[(pd.to_datetime(lt["signal_session"]) >= pd.Timestamp(FULL[0]))]
        adv = {}
        for rate in MC_RATES:
            for pool in MC_POOLS:
                hits = {}
                for y in YEARS:
                    k = int(math.ceil(rate * UNIVERSE_N * year_frac(y)))
                    py = lt[(lt["entry_year"] == y) & ((lt["sleeve"] == pool) if pool != "all" else True)]
                    worst = py.sort_values("net_R").head(k)
                    for s, e in zip(worst["symbol"], pd.to_datetime(worst["entry_ts"], utc=True).astype(str)):
                        hits[(s, e)] = ADV_LOSS
                blk = {"n_hits": len(hits)}
                for bname in ("L1", "L1+R2", "L1+V1"):
                    blk[bname] = metrics(run_book(ctx, BOOKS[bname], FULL, SCENARIOS["base"], trades=inject(lt, hits)))
                adv[f"rate{rate:g}|{pool}"] = blk
        out["adversarial"] = adv
        save_json("surv_static", jround(out))
        log(f"surv static done ({time.time() - t0:.0f}s)")
    # Monte Carlo (paired across books)
    state_p = OUT / "surv_mc_state.json"
    st = json.loads(state_p.read_text()) if state_p.is_file() else {}
    lt = long_trades(ctx, L1_CAPS)
    lt["entry_year"] = pd.to_datetime(lt["entry_ts"], utc=True).dt.tz_convert("America/New_York").dt.year
    lt = lt[(pd.to_datetime(lt["signal_session"]) >= pd.Timestamp(FULL[0]))].reset_index(drop=True)
    keys = list(zip(lt["symbol"], pd.to_datetime(lt["entry_ts"], utc=True).astype(str)))
    for rate in MC_RATES:
        for pool in MC_POOLS:
            tag = f"rate{rate:g}|{pool}"
            rng = np.random.default_rng([MC_SEED, int(rate * 1000), MC_POOLS.index(pool)])
            draws = []
            for _ in range(MC_DRAWS):
                hits = {}
                for y in YEARS:
                    idx = np.flatnonzero((lt["entry_year"].to_numpy() == y)
                                         & ((lt["sleeve"].to_numpy() == pool) if pool != "all" else True))
                    k = min(len(idx), int(rng.poisson(rate * UNIVERSE_N * year_frac(y))))
                    for i in (rng.choice(idx, size=k, replace=False) if k else []):
                        hits[keys[int(i)]] = float(rng.uniform(*MC_LOSS))
                draws.append(hits)
            for bname in ("L1", "L1+R2", "L1+V1"):
                s = st.setdefault(tag, {}).setdefault(bname, [])
                while len(s) < MC_DRAWS:
                    if time.time() - t0 > budget:
                        state_p.write_text(json.dumps(st))
                        log(f"PARTIAL {tag} {bname}: {len(s)}/{MC_DRAWS}")
                        return
                    hits = draws[len(s)]
                    mm = book_metrics(run_book(ctx, BOOKS[bname], FULL, SCENARIOS["base"], trades=inject(lt, hits)))
                    s.append([mm["sharpe"], mm["cagr"], mm["maxdd"], mm["calmar"], len(hits)])
                state_p.write_text(json.dumps(st))
            log(f"{tag} complete ({time.time() - t0:.0f}s)")
    summ = {}
    for tag, bb in st.items():
        for bname, arr in bb.items():
            a = np.asarray(arr, float)
            summ[f"{tag}|{bname}"] = {"n": int(len(a)), "sharpe_p50": float(np.median(a[:, 0])),
                                      "sharpe_p05": float(np.quantile(a[:, 0], 0.05)),
                                      "cagr_p50": float(np.median(a[:, 1])), "cagr_p05": float(np.quantile(a[:, 1], 0.05)),
                                      "maxdd_p50": float(np.median(a[:, 2])), "maxdd_p05": float(np.quantile(a[:, 2], 0.05)),
                                      "calmar_p50": float(np.median(a[:, 3])), "share_cagr_le_0": float(np.mean(a[:, 1] <= 0)),
                                      "share_sharpe_lt_0.5": float(np.mean(a[:, 0] < 0.5)), "hits_mean": float(a[:, 4].mean())}
    save_json("surv_mc", jround(summ))
    log("DONE surv")


# ======================================================================================
# Section: realism
# ======================================================================================
def third_fridays(y0: int, y1: int) -> List[pd.Timestamp]:
    out = []
    for y in range(y0, y1 + 1):
        for mth in (3, 6, 9, 12):
            d = pd.Timestamp(year=y, month=mth, day=1)
            fr = d + pd.Timedelta(days=(4 - d.weekday()) % 7)
            out.append(fr + pd.Timedelta(days=14))
    return out


def label_on(paths: dict, cands: pd.DataFrame, sl: str) -> pd.DataFrame:
    return C.label_events(cands, paths, config.profile_setting(sl, "barriers"), config.profile_setting(sl, "portfolio"))


def trunc_compare(cut: str) -> dict:
    full, cctx = make_ctx(), make_ctx(cut)
    out = {}
    cut_utc = pd.Timestamp(cut, tz="UTC") - pd.Timedelta(days=3)
    for bname in ("L1+R2", "L1+V1"):
        book = BOOKS[bname]
        ta, tb = long_trades(cctx, L1_CAPS), long_trades(full, L1_CAPS)
        key = ["symbol", "entry_ts", "sleeve"]
        a = ta[ta["exit_ts"] < cut_utc].sort_values(key).reset_index(drop=True)
        b = tb[tb["exit_ts"] < cut_utc].sort_values(key).reset_index(drop=True)
        same = len(a) == len(b) and len(a) > 0
        if same:
            for c in ("symbol", "entry_ts", "exit_ts", "exit_reason", "sleeve"):
                same &= bool((a[c].astype(str) == b[c].astype(str)).all())
            same &= bool(np.allclose(a["entry_price"], b["entry_price"]) and np.allclose(a["exit_price"], b["exit_price"]))
        ha, hb = overlay_ratio(cctx, book["overlay"]), overlay_ratio(full, book["overlay"])
        com = ha.index[ha.index <= pd.Timestamp(cut)]
        h_same = bool(np.allclose(ha.loc[com].to_numpy(), hb.reindex(com).to_numpy()))
        out[bname] = {"trades_compared": int(len(a)), "trades_identical": bool(same), "ratio_sessions": int(len(com)),
                      "ratio_identical": h_same}
    ra = LB.regime(cctx, r2_reg_cfg(R2C))["sub_regime_close"]
    rb = LB.regime(full, r2_reg_cfg(R2C))["sub_regime_close"].reindex(ra.index)
    va = VB.signal_close(cctx, SIG_V1, True)
    vb = VB.signal_close(full, SIG_V1, True).reindex(va.index)
    out["r2_close_identical"] = bool((ra.astype(str) == rb.astype(str)).all())
    out["v1_close_identical"] = bool(float((va - vb).abs().max()) == 0.0)
    return out


def section_realism(args) -> None:
    _prereg()
    ctx = make_ctx()
    t0 = time.time()
    out = {}
    # ---- fill timing ----
    cal = spy_sessions(ctx)
    lt = long_trades(ctx, L1_CAPS)
    sig = pd.DatetimeIndex(pd.to_datetime(lt["signal_session"])).normalize()
    ent = pd.DatetimeIndex(pd.to_datetime(lt["entry_session"])).normalize()
    nxt = cal[np.minimum(cal.get_indexer(sig) + 1, len(cal) - 1)]
    opens = {s: pd.Series(ctx.paths[s].open, index=pd.DatetimeIndex(ctx.paths[s].sessions).normalize()) for s in set(lt["symbol"])}
    closes = {s: pd.Series(ctx.paths[s].close, index=pd.DatetimeIndex(ctx.paths[s].sessions).normalize()) for s in set(lt["symbol"])}
    ep = np.array([opens[s].get(e, np.nan) for s, e in zip(lt["symbol"], ent)])
    sc = np.array([closes[s].get(d, np.nan) for s, d in zip(lt["symbol"], sig)])
    on = ep / sc - 1.0
    out["fill_timing"] = {"taken_trades": int(len(lt)), "entry_is_next_session": int((ent == nxt).sum()),
                          "entry_price_is_open": int(np.isclose(ep, lt["entry_price"].to_numpy(float)).sum()),
                          "mean_close_to_next_open_pct": 100.0 * float(np.nanmean(on)),
                          "median_close_to_next_open_pct": 100.0 * float(np.nanmedian(on)),
                          "by_sleeve_mean_pct": {sl: 100.0 * float(np.nanmean(on[(lt["sleeve"] == sl).to_numpy()]))
                                                 for sl in SLEEVES}}
    reg = LB.regime(ctx, r2_reg_cfg(R2C))
    h = overlay_ratio(ctx, R2C)
    exp = 0.5 * (reg["sub_regime_close"].shift(1) == "BEAR_ACTIVE").astype(float)
    exp.index = pd.DatetimeIndex(exp.index).normalize()
    out["r2_execution"] = {"ratio_equals_shifted_close_state": bool(np.allclose(h.to_numpy(), exp.reindex(h.index).fillna(0).to_numpy())),
                           "note": "OverlaySpec ratio at s is traded at s's OPEN by simulate_book step 3"}
    # ---- entry lag / overlay lag variants ----
    lag = {}
    for bname in ("L0", "L1", "L1+R2", "L1+V1"):
        for scen_name in ("base", "realistic_none"):
            sc = dict(SCENARIOS[scen_name])
            for nm, patch in (("t1_open", {}), ("t2_open", {"entry_lag": 1}), ("t1_open_slip10", {"rt": sc["rt"] + 10.0}),
                              ("overlay_lag1", {"ov_lag": 1})):
                if nm == "overlay_lag1" and BOOKS[bname]["overlay"] is None:
                    continue
                s2 = dict(sc, **patch)
                for wn in ("2019-2026", "2021-2026"):
                    lag[f"{bname}|{scen_name}|{nm}|{wn}"] = metrics(run_book(ctx, BOOKS[bname], WINDOWS[wn], s2))
    out["lag"] = lag
    log(f"lag variants done ({time.time() - t0:.0f}s)")
    # ---- accounting ----
    man = json.loads((config.SHARED_CACHE_DIR / "_manifest.json").read_text())
    spy = ctx.d1[config.MARKET_BENCHMARK].copy()
    spy.index = pd.DatetimeIndex(spy.index).tz_localize(None).normalize() if pd.DatetimeIndex(spy.index).tz is not None \
        else pd.DatetimeIndex(spy.index).normalize()
    gap = spy["open"] / spy["close"].shift(1) - 1.0
    tf = [d for d in third_fridays(2019, 2026) if d in gap.index]
    on_tf = gap.loc[tf].dropna()
    off = gap.drop(index=tf, errors="ignore").dropna()
    out["accounting"] = {
        "manifest_adjustment": {k: man[k]["adjustment"] for k in ("SPY_1D", "SPY_1H") if k in man},
        "manifest_all_adjusted": bool(all(v.get("adjustment") == "all" for v in man.values() if isinstance(v, dict))),
        "exdiv_gap_test": {"n_third_fridays": int(len(on_tf)), "median_gap_third_friday_pct": 100.0 * float(on_tf.median()),
                           "median_gap_other_pct": 100.0 * float(off.median()),
                           "diff_median_pp": 100.0 * float(on_tf.median() - off.median()),
                           "mean_gap_third_friday_pct": 100.0 * float(on_tf.mean()), "mean_gap_other_pct": 100.0 * float(off.mean()),
                           "diff_mean_pp": 100.0 * float(on_tf.mean() - off.mean()),
                           "se_mean_pp": 100.0 * float(off.std(ddof=1) / math.sqrt(max(1, len(on_tf))))},
        "spy_adj_close_2019_01_02": float(spy.loc[pd.Timestamp("2019-01-02"), "close"]),
    }
    save_json("realism", jround(out))
    log(f"DONE realism ({time.time() - t0:.0f}s)")


def section_realism_h1(args) -> None:
    _prereg()
    ctx = make_ctx()
    t0 = time.time()
    out = {}
    # ---- 1D vs 1H barriers ----
    loader = C.make_loader()
    h1 = loader.get_universe(C.STOCKS, "1H", "2020-07-28", C.FULL_END)
    p1h = {k: prepare_path(v, "1H") for k, v in h1.items()}
    ev1d, ev1h = {}, {}
    for sl in SLEEVES:
        _, cands, _ = LB._scan(ctx, ctx.stocks, config.SCANNER_PROFILES[sl])
        c = cands[pd.to_datetime(cands["entry_session"]) >= pd.Timestamp(H1_START)].copy()
        ev1d[sl] = label_on(ctx.paths, c, sl)
        ev1h[sl] = label_on(p1h, c, sl)
    cmp_rows = []
    for sl in SLEEVES:
        a, b = ev1d[sl], ev1h[sl]
        k = ["symbol", "entry_session"]
        mg = a[k + ["exit_reason", "net_R", "exit_price", "sl_price", "entry_price"]].merge(
            b[k + ["exit_reason", "net_R", "exit_price", "sl_price", "entry_price"]], on=k, suffixes=("_1d", "_1h"))
        mg = mg[mg["exit_reason_1d"].isin(LABELLED_EXITS) & mg["exit_reason_1h"].isin(LABELLED_EXITS)]
        mg["sleeve"] = sl
        cmp_rows.append(mg)
    cm = pd.concat(cmp_rows, ignore_index=True)
    risk_1h = (cm["entry_price_1h"] - cm["sl_price_1h"]).abs()
    sl1h = cm["exit_reason_1h"] == "sl"
    sl1d = cm["exit_reason_1d"] == "sl"
    risk_1d = (cm["entry_price_1d"] - cm["sl_price_1d"]).abs()
    h1d = {"common_trades": int(len(cm)), "no_path_1h": int(sum((ev1h[s]["exit_reason"] == "no_path").sum() for s in SLEEVES)),
           "mean_netR_1d": float(cm["net_R_1d"].mean()), "mean_netR_1h": float(cm["net_R_1h"].mean()),
           "diff_mean_netR": float(cm["net_R_1h"].mean() - cm["net_R_1d"].mean()),
           "entry_price_equal": int(np.isclose(cm["entry_price_1d"], cm["entry_price_1h"]).sum()),
           "same_exit_reason": int((cm["exit_reason_1d"] == cm["exit_reason_1h"]).sum()),
           "sl_exits_1d": int(sl1d.sum()), "sl_exits_1h": int(sl1h.sum()),
           "sl_fill_R_1d_mean": float(((cm.loc[sl1d, "exit_price_1d"] - cm.loc[sl1d, "entry_price_1d"]) / risk_1d[sl1d]).mean()),
           "sl_fill_R_1h_mean": float(((cm.loc[sl1h, "exit_price_1h"] - cm.loc[sl1h, "entry_price_1h"]) / risk_1h[sl1h]).mean()),
           "share_R_below_-1.10_1d": float((cm["net_R_1d"] < -1.10).mean()),
           "share_R_below_-1.10_1h": float((cm["net_R_1h"] < -1.10).mean()),
           "exit_reason_crosstab": pd.crosstab(cm["exit_reason_1d"], cm["exit_reason_1h"]).to_dict()}
    save_csv("h1_vs_1d_trades", cm)
    win = (H1_START, C.FULL_END)
    book_cmp = {}
    for lab, ev in (("1D", ev1d), ("1H", ev1h)):
        evn = {k: v for k, v in ev.items() if v is not None and len(v)}
        for bname in ("L1", "L1+R2", "L1+V1"):
            tk = long_trades(ctx, L1_CAPS, evn, f"h1cmp_{lab}")
            book_cmp[f"{bname}|{lab}"] = metrics(run_book(ctx, BOOKS[bname], win, SCENARIOS["base"], trades=tk))
    h1d["books"] = book_cmp
    out = h1d
    log(f"1H vs 1D done ({time.time() - t0:.0f}s)")
    save_json("realism_h1", jround(out))
    log(f"DONE realism_h1 ({time.time() - t0:.0f}s)")


def section_trunc(args) -> None:
    _prereg()
    t0 = time.time()
    out = {cut: trunc_compare(cut) for cut in TRUNC_CUTS}
    save_json("trunc", jround(out))
    log(f"DONE trunc ({time.time() - t0:.0f}s)")


# ======================================================================================
# Section: verdict
# ======================================================================================
def _core_row(df, book, scen, win) -> dict:
    r = df[(df["book"] == book) & (df["scenario"] == scen) & (df["window"] == win)]
    assert len(r) == 1, (book, scen, win)
    return r.iloc[0].to_dict()


def junit_summary() -> dict:
    p = OUT / "pytest_junit.xml"
    if not p.is_file():
        return {"present": False}
    import xml.etree.ElementTree as ET
    root = ET.parse(p).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    tot = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    return {"present": True, **tot}


def section_verdict(args) -> None:
    pr = _prereg()
    assert json.loads(json.dumps(GATES)) == pr["gates"], "gate definitions drifted from the pre-registration"
    assert json.loads(json.dumps(SCENARIOS)) == pr["friction_scenarios"], "scenarios drifted"
    assert CANDIDATE_ORDER == pr["candidate_order"]
    core = pd.read_csv(OUT / "core_rows.csv")
    a2 = load_json("core_a2")
    pl = pd.read_csv(OUT / "plateau_neighbours.csv")
    st = load_json("stats")
    rl = load_json("realism")
    rl["h1_vs_1d"] = load_json("realism_h1")
    rl["truncation"] = load_json("trunc")
    sv = load_json("surv_static")
    ju = junit_summary()
    g = GATES
    # ---- G1 (shared code / data checks + candidate-specific 1H check) ----
    trunc_ok = all(v[b]["trades_identical"] and v[b]["ratio_identical"] for v in rl["truncation"].values()
                   for b in ("L1+R2", "L1+V1")) and all(v["r2_close_identical"] and v["v1_close_identical"]
                                                         for v in rl["truncation"].values())
    ft = rl["fill_timing"]
    timing_ok = (ft["entry_is_next_session"] == ft["taken_trades"] and ft["entry_price_is_open"] == ft["taken_trades"]
                 and rl["r2_execution"]["ratio_equals_shifted_close_state"])
    acc = rl["accounting"]
    gross_max = float(core[core["scenario"].isin(["base", "base_none", "realistic_none", "realistic_sweep80"])]["max_gross"].max())
    acc_ok = (acc["manifest_adjustment"].get("SPY_1D") == "all" and acc["exdiv_gap_test"]["diff_median_pp"] > -0.175
              and gross_max <= 2.10)
    tests_ok = bool(ju.get("present") and ju["failures"] == 0 and ju["errors"] == 0)
    h1 = rl["h1_vs_1d"]
    cands = {}
    for cand in CANDIDATE_ORDER:
        h1_ok = (h1["diff_mean_netR"] >= -0.05
                 and h1["books"][f"{cand}|1H"]["sharpe"] >= h1["books"][f"{cand}|1D"]["sharpe"] - 0.20)
        G1 = {"truncation": trunc_ok, "fill_timing": timing_ok, "h1_vs_1d": bool(h1_ok), "accounting": bool(acc_ok),
              "unit_tests": tests_ok}
        g1 = all(G1.values())
        rf = _core_row(core, cand, "realistic_none", "2019-2026")
        rm = _core_row(core, cand, "realistic_none", "2021-2026")
        G2 = {"sharpe_2019_2026": rf["sharpe"], "sharpe_2021_2026": rm["sharpe"], "cagr_2019_2026": rf["cagr"],
              "cagr_2021_2026": rm["cagr"]}
        g2 = (rf["sharpe"] >= g["G2_real_trading_alpha"]["sharpe_2019_2026_min"]
              and rm["sharpe"] >= g["G2_real_trading_alpha"]["sharpe_2021_2026_min"] and rf["cagr"] > 0 and rm["cagr"] > 0)
        cx, lx = a2["base"][cand]["metrics"]["ex_covid"], a2["base"]["L0"]["metrics"]["ex_covid"]
        nb = pl[pl["candidate"] == cand]
        share = float(nb["pass_g3_rule_ex_covid"].mean()) if len(nb) else 0.0
        G3 = {"cand_sharpe_ex": cx["sharpe"], "L0_sharpe_ex": lx["sharpe"], "cand_calmar_ex": cx["calmar"],
              "L0_calmar_ex": lx["calmar"], "beats_L0_ex_covid": g3_rule(cx, lx), "plateau_pass_share": share,
              "plateau_n": int(len(nb))}
        g3 = G3["beats_L0_ex_covid"] and share >= g["G3_not_single_event_or_parameter_mirage"]["plateau_pass_share_min"]
        dm = st["dsr"]["books"][cand]["main"]
        bp = st["bootstrap"][f"block{BOOT_BLOCK}"][cand]["p05"]
        G4 = {"dsr": dm["dsr"], "n_trials": st["dsr"]["n_used"], "sr0_ann": dm["sr0_ann"], "sr_ann": dm["sr_ann"],
              "bootstrap_p05_sharpe": bp}
        g4 = dm["dsr"] >= g["G4_overfitting"]["dsr_min"] and st["dsr"]["n_used"] >= 50 and bp > 0
        pit = sv["pit"]["pit_available"]
        G5 = {"pit_universe_available": bool(pit), "rerun_on_pit": False}
        g5 = bool(pit) and False          # no PIT re-run exists in this environment
        cands[cand] = {"G1": {"pass": bool(g1), **G1}, "G2": {"pass": bool(g2), **G2}, "G3": {"pass": bool(g3), **G3},
                       "G4": {"pass": bool(g4), **G4}, "G5": {"pass": bool(g5), **G5}}
    chosen, status = None, None
    for cand in CANDIDATE_ORDER:
        c = cands[cand]
        if all(c[k]["pass"] for k in ("G1", "G2", "G3", "G4", "G5")):
            chosen, status = cand, "LIVE_ELIGIBLE"
            break
    if status is None:
        for cand in CANDIDATE_ORDER:
            c = cands[cand]
            if all(c[k]["pass"] for k in ("G1", "G2", "G3", "G4")):
                chosen, status = cand, "PAPER_TRADE_AND_PIT_VALIDATION_REQUIRED"
                break
    if status is None:
        p = cands["L1+R2"]
        chosen = "L1+R2"
        status = "PAPER_ONLY" if (p["G1"]["pass"] and p["G2"]["pass"]) else "NOT_ELIGIBLE"
    hashes_now = code_hashes()
    diffs = {k: {"prereg": pr["code_sha16"].get(k), "now": v} for k, v in hashes_now.items() if pr["code_sha16"].get(k) != v}
    amend_p = OUT / "prereg_amendments.json"
    out = {"created": stamp(), "V4_LIVE_ELIGIBLE": status == "LIVE_ELIGIBLE", "status": status, "candidate": chosen,
           "candidates": cands, "pytest": ju, "gross_max_base_realistic": gross_max,
           "code_hash_diffs_vs_prereg": diffs,
           "amendments": json.loads(amend_p.read_text()) if amend_p.is_file() else []}
    save_json("verdict", jround(out))
    log(f"VERDICT: V4_LIVE_ELIGIBLE={out['V4_LIVE_ELIGIBLE']} status={status} candidate={chosen}")
    for cand, c in cands.items():
        log(f"  {cand}: " + " ".join(f"{k}={'PASS' if c[k]['pass'] else 'FAIL'}" for k in ("G1", "G2", "G3", "G4", "G5")))


# ======================================================================================
def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", choices=["prereg", "core", "core_a2", "plateau", "perm", "stats", "pre2019", "surv", "realism",
                                        "realism_h1", "trunc", "verdict"])
    ap.add_argument("--budget", type=float, default=150.0, help="seconds before a resumable section checkpoints")
    a = ap.parse_args(argv)
    {"prereg": section_prereg, "core": section_core, "core_a2": section_core_a2, "plateau": section_plateau, "perm": section_perm,
     "stats": section_stats, "pre2019": section_pre2019, "surv": section_surv, "realism": section_realism,
     "realism_h1": section_realism_h1, "trunc": section_trunc, "verdict": section_verdict}[a.section](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
