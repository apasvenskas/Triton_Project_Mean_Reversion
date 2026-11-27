"""v3_regime_lab: pre-registered comparison of Causal Gaussian HMM vs. Statistical Jump Model (Shu, Yu & Mulvey, 2024)
using market returns, Garman-Klass HAR-RV vol spreads, and CBOE VIX term structure on top of confluence_v1.

    python research/v3_regime_lab.py --sections prereg     # writes outputs/research/v3_regime/preregistration.json
    python research/v3_regime_lab.py --sections discovery  # <= 2023-12-29 only: turnover, G1/G2, plateau, FREEZE
    python research/v3_regime_lab.py --sections holdout    # ONE-SHOT 2024-01-02 -> 2026-10-30 (refuses a second run)
    python research/v3_regime_lab.py --sections report     # writes outputs/research/v3_regime_report.md
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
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

from research import v2_common as C  # noqa: E402
from research import v2_ls_lab as L  # noqa: E402
import config  # noqa: E402
from backtest import ls_book as LB  # noqa: E402
from backtest.portfolio_sim import (book_metrics, book_sleeve_attribution, book_year_table)  # noqa: E402
from data.macro_loader import load_or_fetch_macro_regime  # noqa: E402

OUT = config.RESEARCH_DIR
RES = OUT / "v3_regime"
PREREG = RES / "preregistration.json"
FREEZE = RES / "freeze.json"
HOLD_DONE = RES / "holdout_done.json"
REPORT = OUT / "v3_regime_report.md"

STRESS_RT = L.STRESS_RT
STRESS_BORROW = L.STRESS_BORROW
BULL_DESIGN = L.BULL_DESIGN
BULL_HOLD = L.BULL_HOLD
TOL_PP = L.TOL_PP
W_DESIGN = L.W_DESIGN
W_HOLD = L.W_HOLD
EPISODES_MIN = 3
HEDGED_DAYS_MIN = 25

# v2 rule-based benchmarks (identical specs to v2_regime_lab.py)
V2_REG = {
    "trend_sma": 50,
    "slope_lookback": 10,
    "chop_period": 14,
    "chop_threshold": 55.0,
    "breadth_sma": 50,
    "bull_breadth_min": 0.50,
    "bear_breadth_max": 0.45,
    "vix_sma": 10,
    "vix_bear_min": 18.0,
    "min_persist": 1,
}

BASELINES = {
    "R2_active_bear_overlay": {
        "long": {"portfolio": "L0"},
        "sleeves": [{
            "kind": "regime_overlay",
            "mode": "equity_short",
            "active_regimes": ["BEAR_ACTIVE"],
            "use_sub_regime": True,
            "weight": 0.50,
            "max_frac_equity": 0.50,
            "band": 0.01,
            "regime": dict(V2_REG),
        }],
        "sim": {},
    },
    "R3_active_bear_beta_hedge": {
        "long": {"portfolio": "L0"},
        "sleeves": [{
            "kind": "regime_overlay",
            "mode": "beta_hedge",
            "active_regimes": ["BEAR_ACTIVE"],
            "use_sub_regime": True,
            "weight": 1.0,
            "max_frac_equity": 1.0,
            "band": 0.01,
            "regime": dict(V2_REG),
        }],
        "sim": {},
    },
}


def _mspec(long: str = "L0", **sleeve_kw) -> dict:
    base_sl = {
        "kind": "stat_regime_overlay",
        "eval_start": "2018-10-29",
        "min_train_days": 252,
        "refit_every": 21,
        "z_clip": 5.0,
        "n_init": 3,
        "seed": 42,
        "band": 0.01,
    }
    base_sl.update(sleeve_kw)
    return {"long": {"portfolio": long}, "sleeves": [base_sl], "sim": {}}


def _nb(base: dict, **patch) -> dict:
    sp = copy.deepcopy(base)
    sl = sp["sleeves"][0]
    sl.update(patch)
    if "weight" in patch and sl.get("mode") == "equity_short":
        sl["max_frac_equity"] = float(patch["weight"])
    return sp


# Pre-2019 calibrated candidates (centers chosen exclusively from 2007-2018 calibration; zero 2019+ bars)
CANDIDATES = {
    "M1a_hmm2_eq50": {
        "family": "Gaussian HMM",
        "spec": _mspec(model_kind="hmm", n_states=2, sticky_kappa=50.0, cov_type="diag",
                       mode="equity_short", weight=0.50, max_frac_equity=0.50, use_prob=False),
    },
    "M1b_hmm2_bh100": {
        "family": "Gaussian HMM",
        "spec": _mspec(model_kind="hmm", n_states=2, sticky_kappa=50.0, cov_type="diag",
                       mode="beta_hedge", weight=1.0, max_frac_equity=1.0, use_prob=False),
    },
    "M2a_hmm3_eq50": {
        "family": "Gaussian HMM",
        "spec": _mspec(model_kind="hmm", n_states=3, sticky_kappa=50.0, cov_type="diag",
                       mode="equity_short", weight=0.50, max_frac_equity=0.50, use_prob=False),
    },
    "M2b_hmm3_bh100": {
        "family": "Gaussian HMM",
        "spec": _mspec(model_kind="hmm", n_states=3, sticky_kappa=50.0, cov_type="diag",
                       mode="beta_hedge", weight=1.0, max_frac_equity=1.0, use_prob=False),
    },
    "M3a_jm2_eq50": {
        "family": "Discrete JM",
        "spec": _mspec(model_kind="jm", n_states=2, lam=5.0,
                       mode="equity_short", weight=0.50, max_frac_equity=0.50, use_prob=False),
    },
    "M3b_jm3_eq50": {
        "family": "Discrete JM",
        "spec": _mspec(model_kind="jm", n_states=3, lam=5.0,
                       mode="equity_short", weight=0.50, max_frac_equity=0.50, use_prob=False),
    },
    "M3c_jm3_bh100": {
        "family": "Discrete JM",
        "spec": _mspec(model_kind="jm", n_states=3, lam=5.0,
                       mode="beta_hedge", weight=1.0, max_frac_equity=1.0, use_prob=False),
    },
    "M4a_cjm3_eq50": {
        "family": "Continuous JM",
        "spec": _mspec(model_kind="cjm", n_states=3, lam=15.0, grid_step=0.20,
                       mode="equity_short", weight=0.50, max_frac_equity=0.50, use_prob=True),
    },
    "M4b_cjm3_bh100": {
        "family": "Continuous JM",
        "spec": _mspec(model_kind="cjm", n_states=3, lam=15.0, grid_step=0.20,
                       mode="beta_hedge", weight=1.0, max_frac_equity=1.0, use_prob=True),
    },
}

NEIGHBOURS = {
    "M1a_hmm2_eq50": {
        "N_k0": _nb(CANDIDATES["M1a_hmm2_eq50"]["spec"], sticky_kappa=0.0),
        "N_k150": _nb(CANDIDATES["M1a_hmm2_eq50"]["spec"], sticky_kappa=150.0),
        "N_full": _nb(CANDIDATES["M1a_hmm2_eq50"]["spec"], cov_type="full"),
        "N_refit63": _nb(CANDIDATES["M1a_hmm2_eq50"]["spec"], refit_every=63),
        "N_w035": _nb(CANDIDATES["M1a_hmm2_eq50"]["spec"], weight=0.35),
    },
    "M1b_hmm2_bh100": {
        "N_k0": _nb(CANDIDATES["M1b_hmm2_bh100"]["spec"], sticky_kappa=0.0),
        "N_k150": _nb(CANDIDATES["M1b_hmm2_bh100"]["spec"], sticky_kappa=150.0),
        "N_full": _nb(CANDIDATES["M1b_hmm2_bh100"]["spec"], cov_type="full"),
        "N_refit63": _nb(CANDIDATES["M1b_hmm2_bh100"]["spec"], refit_every=63),
        "N_w050": _nb(CANDIDATES["M1b_hmm2_bh100"]["spec"], weight=0.50),
    },
    "M2a_hmm3_eq50": {
        "N_k0": _nb(CANDIDATES["M2a_hmm3_eq50"]["spec"], sticky_kappa=0.0),
        "N_k150": _nb(CANDIDATES["M2a_hmm3_eq50"]["spec"], sticky_kappa=150.0),
        "N_full": _nb(CANDIDATES["M2a_hmm3_eq50"]["spec"], cov_type="full"),
        "N_refit63": _nb(CANDIDATES["M2a_hmm3_eq50"]["spec"], refit_every=63),
        "N_w035": _nb(CANDIDATES["M2a_hmm3_eq50"]["spec"], weight=0.35),
    },
    "M2b_hmm3_bh100": {
        "N_k0": _nb(CANDIDATES["M2b_hmm3_bh100"]["spec"], sticky_kappa=0.0),
        "N_k150": _nb(CANDIDATES["M2b_hmm3_bh100"]["spec"], sticky_kappa=150.0),
        "N_full": _nb(CANDIDATES["M2b_hmm3_bh100"]["spec"], cov_type="full"),
        "N_refit63": _nb(CANDIDATES["M2b_hmm3_bh100"]["spec"], refit_every=63),
        "N_w050": _nb(CANDIDATES["M2b_hmm3_bh100"]["spec"], weight=0.50),
    },
    "M3a_jm2_eq50": {
        "N_lam2.5": _nb(CANDIDATES["M3a_jm2_eq50"]["spec"], lam=2.5),
        "N_lam8": _nb(CANDIDATES["M3a_jm2_eq50"]["spec"], lam=8.0),
        "N_lam12": _nb(CANDIDATES["M3a_jm2_eq50"]["spec"], lam=12.0),
        "N_refit63": _nb(CANDIDATES["M3a_jm2_eq50"]["spec"], refit_every=63),
        "N_w035": _nb(CANDIDATES["M3a_jm2_eq50"]["spec"], weight=0.35),
    },
    "M3b_jm3_eq50": {
        "N_lam2.5": _nb(CANDIDATES["M3b_jm3_eq50"]["spec"], lam=2.5),
        "N_lam8": _nb(CANDIDATES["M3b_jm3_eq50"]["spec"], lam=8.0),
        "N_lam12": _nb(CANDIDATES["M3b_jm3_eq50"]["spec"], lam=12.0),
        "N_refit63": _nb(CANDIDATES["M3b_jm3_eq50"]["spec"], refit_every=63),
        "N_w035": _nb(CANDIDATES["M3b_jm3_eq50"]["spec"], weight=0.35),
    },
    "M3c_jm3_bh100": {
        "N_lam2.5": _nb(CANDIDATES["M3c_jm3_bh100"]["spec"], lam=2.5),
        "N_lam8": _nb(CANDIDATES["M3c_jm3_bh100"]["spec"], lam=8.0),
        "N_lam12": _nb(CANDIDATES["M3c_jm3_bh100"]["spec"], lam=12.0),
        "N_refit63": _nb(CANDIDATES["M3c_jm3_bh100"]["spec"], refit_every=63),
        "N_w050": _nb(CANDIDATES["M3c_jm3_bh100"]["spec"], weight=0.50),
    },
    "M4a_cjm3_eq50": {
        "N_lam8": _nb(CANDIDATES["M4a_cjm3_eq50"]["spec"], lam=8.0),
        "N_lam25": _nb(CANDIDATES["M4a_cjm3_eq50"]["spec"], lam=25.0),
        "N_lam40": _nb(CANDIDATES["M4a_cjm3_eq50"]["spec"], lam=40.0),
        "N_refit63": _nb(CANDIDATES["M4a_cjm3_eq50"]["spec"], refit_every=63),
        "N_w075": _nb(CANDIDATES["M4a_cjm3_eq50"]["spec"], weight=0.75),
    },
    "M4b_cjm3_bh100": {
        "N_lam8": _nb(CANDIDATES["M4b_cjm3_bh100"]["spec"], lam=8.0),
        "N_lam25": _nb(CANDIDATES["M4b_cjm3_bh100"]["spec"], lam=25.0),
        "N_lam40": _nb(CANDIDATES["M4b_cjm3_bh100"]["spec"], lam=40.0),
        "N_refit63": _nb(CANDIDATES["M4b_cjm3_bh100"]["spec"], refit_every=63),
        "N_w050": _nb(CANDIDATES["M4b_cjm3_bh100"]["spec"], weight=0.50),
    },
}

PREREG_DOC = {
    "title": "Project Trident v3 - Causal Gaussian HMM vs Statistical Jump Model (Shu, Yu & Mulvey, 2024), pre-registration",
    "note": "Written before any 2019+ discovery statistic is computed; never edited afterwards. Centers calibrated solely on 2007-2018.",
    "data": "Long book: offline cache (85 surviving large caps + SPY + 12 ETFs, 1D 2018-10 -> 2026-10). Macro regime features: "
            "spliced SPY (2007-01-03 -> 2026-10-30, yfinance before 2018-10-29 scaled onto Alpaca SPY_1D) + CBOE VIX curve "
            "(^VIX, ^VIX3M, ^VIX6M, ^VIX9D) + daily Garman-Klass HAR-RV vol spreads & VRP, with deterministic offline fallback.",
    "features": ["ret_5d", "ret_21d", "dd_vol_21d", "har_spread_w_m", "har_spread_d_w", "vrp_22d", "vix_curve_1m3m", "vix_impulse_10d"],
    "baselines": BASELINES,
    "candidates": CANDIDATES,
    "neighbours": NEIGHBOURS,
    "G1_regime": [
        "added to L0, raises Sharpe AND Calmar AND reduces MaxDD % in 2019-20 AND in 2021-23",
        f">={EPISODES_MIN} overlay episodes and >={HEDGED_DAYS_MIN} hedged days in 2019-2023",
        "beats the constant-ratio timing null (same mode, constant h = 2019-2023 mean) on 2019-2023 Sharpe AND Calmar",
        "lower_turnover_vs_r2: switches_per_yr < R2 switches_per_yr OR tv_per_yr < R2 tv_per_yr on 2019-2023",
    ],
    "G2_portfolio": [
        "L0 + candidate vs L0 on 2019-2023 at base AND 20 bps RT + 100 bps borrow: strictly higher Sharpe, Sortino, Calmar, P&L; smaller MaxDD % and $",
        "bull years 2019 / 2021 / 2023: return >= L0's - 1.0 pp",
        "plateau: >= ceil(0.75 * n_neighbours) neighbours beat L0 on 2019-2023 Sharpe AND Calmar",
    ],
    "G3_holdout": [
        "frozen book vs confluence_v1 on 2024-2026, 2021-2026 and 2019-2026 at base AND 20 bps RT + 100 bps borrow: higher Sharpe, Sortino, Calmar, P&L and smaller MaxDD % and $",
        "net P&L > 0 at 30 bps RT + 300 bps borrow in every window",
        "bull years 2024 / 2025 / 2026: return >= confluence_v1's - 1.0 pp",
    ],
    "selection": "Select G1+G2 passer with highest 2019-2023 Calmar; if none passes both G1 and G2, select best G2-passer "
                 "(else highest 2019-2023 Sharpe among candidates reducing turnover vs R2, else overall highest 2019-2023 Sharpe) "
                 "as best_attempt_not_promoted.",
}


# ======================================================================================
# Helpers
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


def script_sha16() -> str:
    return C.file_sha16(Path(__file__))


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def make_ctx(end: str) -> LB.BookContext:
    d1, vix = C.load_daily(end)
    macro_df, meta = load_or_fetch_macro_regime(
        config.MACRO_REGIME_CACHE_FILE,
        d1[config.MARKET_BENCHMARK],
        vix,
        end=end,
        offline=True,
    )
    assert macro_df.index.max() <= pd.Timestamp(end), f"macro leaked past {end}: {macro_df.index.max()}"
    ctx = LB.BookContext(
        cfg=config,
        d1=d1,
        vix=vix,
        paths=C.paths_of(d1),
        start=C.START,
        end=end,
        period_fn=C.PERIOD_FN,
        fetch_start=C.FETCH_START,
        stocks=C.STOCKS,
        etfs=C.ETFS,
        macro_df=macro_df,
    )
    ctx._cache["macro_meta"] = meta
    return ctx


def metrics_row(ctx, spec, w0, w1, **kw) -> Tuple[dict, object]:
    res = LB.run_window(ctx, spec, w0, w1, **kw)
    return book_metrics(res), res


def turnover_and_vbottom_diag(ctx: LB.BookContext, spec: dict, res, w0: str, w1: str) -> dict:
    _, ov_built, _ = LB.build_book(ctx, spec)
    ov = res.overlay
    spy_sessions = pd.DatetimeIndex(ov.index).tz_localize(None).normalize()
    h_series = ov_built.hedge_ratio.copy()
    h_series.index = pd.DatetimeIndex(h_series.index).tz_localize(None).normalize()
    h_win = h_series.reindex(spy_sessions).fillna(0.0)
    h_vals = h_win.to_numpy(float)

    active = h_vals > 0.05
    switches_total = int(np.sum(active[1:] != active[:-1])) if len(active) > 1 else 0
    years = max(len(h_vals) / 252.0, 1e-6)
    switches_per_yr = float(switches_total / years)
    tv_per_yr = float(np.abs(np.diff(h_vals)).sum() / years) if len(h_vals) > 1 else 0.0

    exec_on = (ov["shares"] != 0).to_numpy()
    episodes = int(((exec_on[1:] & ~exec_on[:-1]).sum()) + (1 if len(exec_on) and exec_on[0] else 0))
    hedged_days = int(exec_on.sum())
    avg_ep_days = float(hedged_days / episodes) if episodes else 0.0

    # BEAR_RECOVERY overlap against v2 causal state
    v2_reg = LB.regime(ctx, V2_REG)
    v2_sub = v2_reg["sub_regime"].reindex(spy_sessions).fillna("CHOP")
    rec_mask = (v2_sub == "BEAR_RECOVERY").to_numpy()
    rec_days = int(rec_mask.sum())
    rec_short = int((active & rec_mask).sum())
    rec_short_pct = float(100.0 * rec_short / rec_days) if rec_days else 0.0

    # V-bottom 15-session post-trough persistence
    lags = []
    for dt_str in ("2020-03-23", "2022-10-14", "2025-04-08"):
        ts = pd.Timestamp(dt_str)
        if spy_sessions[0] <= ts <= spy_sessions[-1]:
            pos = int(spy_sessions.searchsorted(ts, side="left"))
            sl = active[pos + 1 : min(pos + 16, len(active))]
            lags.append(f"{dt_str}:{int(sl.sum())}/{len(sl)}")
    vbottom_15d = "; ".join(lags) if lags else "-"

    # Timing null: constant ratio = mean(h_win) with same overlay mode
    h_mean = float(h_vals.mean()) if len(h_vals) else 0.0
    const_ov = dataclasses.replace(ov_built, hedge_ratio=pd.Series(h_mean, index=ov_built.hedge_ratio.index))
    nm = book_metrics(LB.run_window(ctx, spec, w0, w1, overlay_override=const_ov))

    return {
        "switches_total": switches_total,
        "switches_per_yr": switches_per_yr,
        "tv_per_yr": tv_per_yr,
        "episodes": episodes,
        "hedged_days": hedged_days,
        "avg_episode_days": avg_ep_days,
        "overlay_pnl": float(ov["pnl_usd"].sum()),
        "overlay_cost": float(ov["cost_usd"].sum()),
        "overlay_borrow": float(ov["borrow_usd"].sum()),
        "mean_h_all_days": float(ov["hedge_ratio"].mean()) if len(ov) else 0.0,
        "mean_short_gross": float(res.short_gross.mean()),
        "bear_rec_days": rec_days,
        "bear_rec_short_days": rec_short,
        "bear_rec_short_pct": rec_short_pct,
        "vbottom_15d": vbottom_15d,
        "timing_null": {
            "h_const": h_mean,
            "sharpe": nm["sharpe"],
            "calmar": nm["calmar"],
            "pnl": nm["pnl"],
            "maxdd": nm["maxdd"],
        },
    }


def regime_fwd_table(ctx: LB.BookContext, candidates: dict, w0: str, w1: str) -> pd.DataFrame:
    """Summarize statistical model state occupancy, switches, and SPY forward returns over [w0, w1]."""
    spy = ctx.paths[config.MARKET_BENCHMARK]
    o = pd.Series(spy.open, index=spy.sessions)
    fwd5 = (o.shift(-6) / o.shift(-1) - 1.0)
    fwd10 = (o.shift(-11) / o.shift(-1) - 1.0)
    fwd20 = (o.shift(-21) / o.shift(-1) - 1.0)
    m = (o.index >= pd.Timestamp(w0)) & (o.index <= pd.Timestamp(w1))
    sess = o.index[m]
    yrs = max(len(sess) / 252.0, 1e-6)

    rows = []
    # Include R2 rule baseline
    v2r = LB.regime(ctx, V2_REG)
    sub_o = v2r["sub_regime"].reindex(sess).fillna("CHOP")
    on_r2 = (sub_o == "BEAR_ACTIVE").to_numpy()
    sw_r2 = int(np.sum(on_r2[1:] != on_r2[:-1]))
    ep_r2 = int(((on_r2[1:] & ~on_r2[:-1]).sum()) + (1 if len(on_r2) and on_r2[0] else 0))
    rows.append({
        "model": "R2_rule_BEAR_ACTIVE",
        "bear_days": int(on_r2.sum()),
        "bear_share_pct": 100.0 * float(on_r2.mean()),
        "switches_per_yr": float(sw_r2 / yrs),
        "episodes": ep_r2,
        "avg_ep_days": float(on_r2.sum() / ep_r2) if ep_r2 else 0.0,
        "spy_5d_bear_pct": 100.0 * float(fwd5.reindex(sess)[on_r2].mean()) if on_r2.any() else np.nan,
        "spy_10d_bear_pct": 100.0 * float(fwd10.reindex(sess)[on_r2].mean()) if on_r2.any() else np.nan,
        "spy_20d_bear_pct": 100.0 * float(fwd20.reindex(sess)[on_r2].mean()) if on_r2.any() else np.nan,
    })

    seen_wf = set()
    for name, c in candidates.items():
        sl = c["spec"]["sleeves"][0]
        wf_id = (sl["model_kind"], sl["n_states"], sl.get("lam"), sl.get("sticky_kappa"), sl.get("cov_type"))
        if wf_id in seen_wf:
            continue
        seen_wf.add(wf_id)
        st_df = LB.statistical_regime(ctx, sl)
        st_o = st_df["state"].reindex(sess).fillna(0).astype(int)
        bear_st = int(sl["n_states"]) - 1
        on = (st_o == bear_st).to_numpy()
        sw = int(np.sum(on[1:] != on[:-1]))
        ep = int(((on[1:] & ~on[:-1]).sum()) + (1 if len(on) and on[0] else 0))
        rows.append({
            "model": name,
            "bear_days": int(on.sum()),
            "bear_share_pct": 100.0 * float(on.mean()),
            "switches_per_yr": float(sw / yrs),
            "episodes": ep,
            "avg_ep_days": float(on.sum() / ep) if ep else 0.0,
            "spy_5d_bear_pct": 100.0 * float(fwd5.reindex(sess)[on].mean()) if on.any() else np.nan,
            "spy_10d_bear_pct": 100.0 * float(fwd10.reindex(sess)[on].mean()) if on.any() else np.nan,
            "spy_20d_bear_pct": 100.0 * float(fwd20.reindex(sess)[on].mean()) if on.any() else np.nan,
        })
    return pd.DataFrame(rows)


# ======================================================================================
# Sections
# ======================================================================================
def section_prereg() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if PREREG.is_file():
        C.log(f"preregistration.json exists ({json.loads(PREREG.read_text())['written']}) - not overwritten")
        return
    doc = dict(PREREG_DOC, written=stamp(), script_sha16=script_sha16())
    PREREG.write_text(json.dumps(doc, indent=2, default=C.jdefault))
    C.log(f"wrote {PREREG}")


def section_discovery() -> None:
    if not PREREG.is_file():
        raise SystemExit("refusing: preregistration.json missing (run --sections prereg first)")
    if FREEZE.is_file():
        raise SystemExit("refusing: freeze.json exists - discovery already ran and froze the architecture")
    t0 = time.time()
    ctx = make_ctx(C.LOCK_END)
    C.log(f"macro source: {ctx._cache.get('macro_meta')}")

    lo = L.spec_of([], "L0")
    base = {w: metrics_row(ctx, lo, a, b)[0] for w, (a, b) in W_DESIGN.items()}
    base_st = metrics_row(ctx, lo, C.START, C.LOCK_END, rt_bps=20.0, borrow_bps=100.0)[0]
    base_years = book_year_table(LB.run_window(ctx, lo, C.START, C.LOCK_END))

    save("regime_diag_design", regime_fwd_table(ctx, CANDIDATES, C.START, C.LOCK_END))

    port_rows, turn_rows, g = [], [], {}

    # Evaluate R2 & R3 baselines on design
    baseline_diag = {}
    for bname, bsp in BASELINES.items():
        br = {}
        for w, (a, b) in W_DESIGN.items():
            br[w] = metrics_row(ctx, bsp, a, b)[0]
            port_rows.append({"book": f"L0+{bname}", "window": w, **br[w]})
        res_b = LB.run_window(ctx, bsp, C.START, C.LOCK_END)
        d_b = turnover_and_vbottom_diag(ctx, bsp, res_b, C.START, C.LOCK_END)
        baseline_diag[bname] = d_b
        turn_rows.append({"window": "2019-2023", "model": bname, **{k: v for k, v in d_b.items() if k != "timing_null"}})
        C.log(f"  baseline {bname}: Sh={br['2019-2023']['sharpe']:.2f} MaxDD={br['2019-2023']['maxdd']:.1f}% "
              f"P&L=${br['2019-2023']['pnl']:+,.0f} sw/yr={d_b['switches_per_yr']:.1f}")

    r2_sw = baseline_diag["R2_active_bear_overlay"]["switches_per_yr"]
    r2_tv = baseline_diag["R2_active_bear_overlay"]["tv_per_yr"]

    for name, c in CANDIDATES.items():
        spec = c["spec"]
        r = {}
        for w, (a, b) in W_DESIGN.items():
            r[w] = metrics_row(ctx, spec, a, b)[0]
            port_rows.append({"book": f"L0+{name}", "window": w, **r[w]})
        res = LB.run_window(ctx, spec, C.START, C.LOCK_END)
        yrs = book_year_table(res)
        st = metrics_row(ctx, spec, C.START, C.LOCK_END, rt_bps=20.0, borrow_bps=100.0)[0]
        st30 = metrics_row(ctx, spec, C.START, C.LOCK_END, rt_bps=30.0, borrow_bps=300.0)[0]

        nb_rows = {}
        for nb, nb_sp in NEIGHBOURS[name].items():
            nm = metrics_row(ctx, nb_sp, C.START, C.LOCK_END)[0]
            nb_rows[nb] = {
                "sharpe": nm["sharpe"],
                "calmar": nm["calmar"],
                "cagr": nm["cagr"],
                "maxdd": nm["maxdd"],
                "pnl": nm["pnl"],
                "beats": bool(nm["sharpe"] > base["2019-2023"]["sharpe"]
                              and nm["calmar"] > base["2019-2023"]["calmar"]),
            }
            port_rows.append({"book": f"L0+{name}:{nb}", "window": "2019-2023", **nm})

        need = math.ceil(0.75 * len(nb_rows))
        plateau = sum(v["beats"] for v in nb_rows.values()) >= need
        g2_base = L.g2_check(r["2019-2023"], base["2019-2023"])
        g2_st = L.g2_check(st, base_st)
        bull = L.bull_check(yrs, base_years, BULL_DESIGN)

        d_ov = turnover_and_vbottom_diag(ctx, spec, res, C.START, C.LOCK_END)
        turn_rows.append({"window": "2019-2023", "model": name, **{k: v for k, v in d_ov.items() if k != "timing_null"}})
        tn = d_ov["timing_null"]

        sub_ok = {
            w: bool(r[w]["sharpe"] > base[w]["sharpe"] and r[w]["calmar"] > base[w]["calmar"]
                    and r[w]["maxdd"] > base[w]["maxdd"])
            for w in ("2019-20", "2021-23")
        }
        g1 = {
            "subwindows": all(sub_ok.values()),
            "episodes": d_ov["episodes"] >= EPISODES_MIN,
            "hedged_days": d_ov["hedged_days"] >= HEDGED_DAYS_MIN,
            "beats_timing_null": bool(r["2019-2023"]["sharpe"] > tn["sharpe"]
                                      and r["2019-2023"]["calmar"] > tn["calmar"]),
            "lower_turnover_vs_r2": bool(d_ov["switches_per_yr"] < r2_sw or d_ov["tv_per_yr"] < r2_tv),
        }

        g[name] = {
            "family": c["family"],
            "g1": g1,
            "G1": bool(all(g1.values())),
            "subwindows": sub_ok,
            "g2_base": g2_base,
            "g2_stress": g2_st,
            "bull": bull,
            "plateau": plateau,
            "plateau_need": need,
            "neighbours": nb_rows,
            "stress_20_100": st,
            "stress_30_300": st30,
            "years": yrs.to_dict("records"),
            "diag": d_ov,
            "G2": bool(all(g2_base.values()) and all(g2_st.values()) and all(bull.values()) and plateau),
        }
        C.log(
            f"  {name:15s}: Sh={r['2019-2023']['sharpe']:.2f} DD={r['2019-2023']['maxdd']:.1f}% "
            f"P&L=${r['2019-2023']['pnl']:+,.0f} | sw/yr={d_ov['switches_per_yr']:.1f} tv={d_ov['tv_per_yr']:.2f} "
            f"| G1={g[name]['G1']} G2={g[name]['G2']}"
        )

    included = [n for n in CANDIDATES if g[n]["G1"] and g[n]["G2"]]
    sel_log = []

    def row_of(nm: str) -> dict:
        return next(r for r in port_rows if r["book"] == f"L0+{nm}" and r["window"] == "2019-2023")

    if included:
        status = "selected"
        chosen = [max(included, key=lambda n: row_of(n)["calmar"])]
        sel_log.append({"included": included, "chosen": chosen[0], "by": "calmar"})
    else:
        status = "best_attempt_not_promoted"
        g2_pass = [n for n in CANDIDATES if g[n]["G2"]]
        if g2_pass:
            chosen = [max(g2_pass, key=lambda n: row_of(n)["calmar"])]
            sel_log.append({"best_attempt_from": g2_pass, "by": "calmar", "chosen": chosen[0]})
        else:
            low_to = [n for n in CANDIDATES if g[n]["g1"]["lower_turnover_vs_r2"]]
            pool = low_to or list(CANDIDATES)
            chosen = [max(pool, key=lambda n: row_of(n)["sharpe"])]
            sel_log.append({"best_attempt_from": pool, "by": "sharpe", "chosen": chosen[0]})

    sel_name = chosen[0]
    s0 = copy.deepcopy(CANDIDATES[sel_name]["spec"])
    s1 = copy.deepcopy(s0)
    s1["long"]["portfolio"] = "L1"
    m0, r0 = metrics_row(ctx, s0, C.START, C.LOCK_END)
    m1, r1 = metrics_row(ctx, s1, C.START, C.LOCK_END)
    y0, y1 = book_year_table(r0), book_year_table(r1)
    yr_ok = {int(y): bool(a >= b - TOL_PP) for y, a, b in zip(y1["year"], y1["ret_pct"], y0["ret_pct"])}
    l1_ok = bool(
        m1["sharpe"] > m0["sharpe"]
        and m1["sortino"] > m0["sortino"]
        and m1["calmar"] > m0["calmar"]
        and m1["maxdd"] > m0["maxdd"]
        and m1["pnl"] > m0["pnl"]
        and all(yr_ok.values())
    )
    l1_check = {"L0_plus_selected": m0, "L1_plus_selected": m1, "year_rule": yr_ok, "adopt_L1": l1_ok}
    for nm_, mrow in (("L0+selected", m0), ("L1+selected", m1)):
        port_rows.append({"book": nm_, "window": "2019-2023", **mrow})

    final = copy.deepcopy(s1 if l1_ok else s0)
    freeze = {
        "frozen": stamp(),
        "script_sha16": script_sha16(),
        "prereg_written": json.loads(PREREG.read_text())["written"],
        "macro_meta": ctx._cache.get("macro_meta"),
        "status": status,
        "chosen": chosen,
        "spec": final,
        "baselines_diag": baseline_diag,
        "gates": g,
        "selection_log": sel_log,
        "L1": l1_check,
        "base_L0": base,
        "base_L0_stress_20_100": base_st,
        "runtime_sec": round(time.time() - t0, 1),
    }
    FREEZE.write_text(json.dumps(freeze, indent=2, default=C.jdefault))
    save("design_portfolio_rows", pd.DataFrame(port_rows))
    save("design_turnover_rows", pd.DataFrame(turn_rows))
    save("design_base_years", base_years)
    C.log(f"FROZEN: status={status} chosen={chosen} long={'L1' if l1_ok else 'L0'} -> {FREEZE}")


def section_holdout() -> None:
    if not FREEZE.is_file():
        raise SystemExit("refusing: freeze.json missing (run discovery first)")
    if HOLD_DONE.is_file():
        raise SystemExit(f"refusing: the one-shot holdout already ran ({json.loads(HOLD_DONE.read_text())['finished']})")
    fz = json.loads(FREEZE.read_text())
    started = stamp()
    RES.mkdir(parents=True, exist_ok=True)
    HOLD_DONE.write_text(json.dumps({"started": started, "finished": None, "script_sha16": script_sha16()}))

    spec = fz["spec"]
    cv1 = L.spec_of([], "L0")
    r2_sp = BASELINES["R2_active_bear_overlay"]
    r3_sp = BASELINES["R3_active_bear_beta_hedge"]
    ctx_f, ctx_l = make_ctx(C.FULL_END), make_ctx(C.LOCK_END)

    save("regime_diag_holdout", regime_fwd_table(ctx_f, CANDIDATES, C.HOLD_START, C.FULL_END))

    books = {
        "L0 (confluence_v1 LO)": cv1,
        "v2 R2_active_bear_overlay": r2_sp,
        "v2 R3_active_bear_beta_hedge": r3_sp,
        "v3 Regime L+S (frozen)": spec,
    }
    rows = []
    for book, sp in books.items():
        for w, (a, b) in [("2019-2023", (C.START, C.LOCK_END))] + list(W_HOLD.items()):
            ctx = ctx_l if w == "2019-2023" else ctx_f
            m = metrics_row(ctx, sp, a, b)[0]
            mn = metrics_row(ctx, sp, a, b, idle="none")[0]
            rows.append({"book": book, "window": w, **m, "none_cagr": mn["cagr"], "none_sharpe": mn["sharpe"]})
    tab = pd.DataFrame(rows)
    save("final_table", tab)

    yrs = pd.concat(
        [book_year_table(LB.run_window(ctx_f, s, C.START, C.FULL_END)).assign(book=b) for b, s in books.items()],
        ignore_index=True,
    )
    save("final_years", yrs)

    st_rows = []
    for b, s in books.items():
        for w, (a, bb) in [("2019-2023", (C.START, C.LOCK_END))] + list(W_HOLD.items()):
            ctx = ctx_l if w == "2019-2023" else ctx_f
            for rt in STRESS_RT:
                for bo in STRESS_BORROW:
                    m = metrics_row(ctx, s, a, bb, rt_bps=rt, borrow_bps=bo)[0]
                    st_rows.append({
                        "book": b,
                        "window": w,
                        "rt_bps": rt,
                        "borrow_bps": bo,
                        "pnl": m["pnl"],
                        "cagr": m["cagr"],
                        "sharpe": m["sharpe"],
                        "calmar": m["calmar"],
                        "maxdd": m["maxdd"],
                        "maxdd_usd": m["maxdd_usd"],
                        "sortino": m["sortino"],
                    })
    st = pd.DataFrame(st_rows)
    save("final_stress", st)

    att = [
        book_sleeve_attribution(LB.run_window(ctx_l if w == "2019-2023" else ctx_f, spec, a, bb)).assign(window=w)
        for w, (a, bb) in [("2019-2023", (C.START, C.LOCK_END))] + list(W_HOLD.items())
    ]
    save("final_attribution", pd.concat(att, ignore_index=True))

    t = tab.set_index(["book", "window"])
    s20 = st.set_index(["book", "window", "rt_bps", "borrow_bps"])
    g3 = {}
    for w in W_HOLD:
        c_, b_ = t.loc[("v3 Regime L+S (frozen)", w)], t.loc[("L0 (confluence_v1 LO)", w)]
        cs, bs = s20.loc[("v3 Regime L+S (frozen)", w, 20.0, 100.0)], s20.loc[("L0 (confluence_v1 LO)", w, 20.0, 100.0)]
        g3[w] = {
            "base": L.g2_check(c_, b_),
            "stress_20_100": L.g2_check(cs, bs),
            "pos_30_300": bool(s20.loc[("v3 Regime L+S (frozen)", w, 30.0, 300.0)]["pnl"] > 0),
        }
    yb = yrs[yrs["book"] == "L0 (confluence_v1 LO)"]
    yc = yrs[yrs["book"] == "v3 Regime L+S (frozen)"]
    g3["bull_years"] = L.bull_check(yc, yb, BULL_HOLD)
    g3["pass"] = bool(
        all(all(v["base"].values()) and all(v["stress_20_100"].values()) and v["pos_30_300"]
            for k, v in g3.items() if k in W_HOLD)
        and all(g3["bull_years"].values())
    )

    # Full holdout & full-window turnover/diagnostics for R2, R3, and all M1..M4 candidates
    diag_hold = {}
    turn_rows = list(pd.read_csv(RES / "design_turnover_rows.csv").to_dict("records"))
    all_models = {**BASELINES, **{k: v["spec"] for k, v in CANDIDATES.items()}}
    for name, msp in all_models.items():
        res_h = LB.run_window(ctx_f, msp, C.HOLD_START, C.FULL_END)
        d_h = turnover_and_vbottom_diag(ctx_f, msp, res_h, C.HOLD_START, C.FULL_END)
        diag_hold[name] = d_h
        turn_rows.append({"window": "2024-2026", "model": name, **{k: v for k, v in d_h.items() if k != "timing_null"}})
        res_all = LB.run_window(ctx_f, msp, C.START, C.FULL_END)
        d_all = turnover_and_vbottom_diag(ctx_f, msp, res_all, C.START, C.FULL_END)
        turn_rows.append({"window": "2019-2026", "model": name, **{k: v for k, v in d_all.items() if k != "timing_null"}})
    save("turnover_table", pd.DataFrame(turn_rows))

    post = []
    for name, msp in all_models.items():
        for w, (a, bb) in W_HOLD.items():
            m = metrics_row(ctx_f, msp, a, bb)[0]
            post.append({"book": f"L0+{name}", "window": w, **m})
    save("post_freeze_candidates", pd.DataFrame(post))

    # Informational L1 crowding-cap ablation
    def _with_l1(sp):
        x = copy.deepcopy(sp)
        x["long"]["portfolio"] = "L1"
        return x

    ab_books = {
        "L1 (SEC_bar1 LO)": L.spec_of([], "L1"),
        "L1+R2_active_bear_overlay": _with_l1(r2_sp),
        "L1+R3_active_bear_beta_hedge": _with_l1(r3_sp),
        "L1+v3_frozen": _with_l1(spec),
    }
    ab_rows = []
    for ab_name, ab_sp in ab_books.items():
        for w, (a, bb) in [("2019-2023", (C.START, C.LOCK_END))] + list(W_HOLD.items()):
            ctx = ctx_l if w == "2019-2023" else ctx_f
            m = metrics_row(ctx, ab_sp, a, bb)[0]
            ab_rows.append({"book": ab_name, "window": w, **m})
    save("l1_ablation", pd.DataFrame(ab_rows))

    done = {
        "started": started,
        "finished": stamp(),
        "script_sha16": script_sha16(),
        "G3": g3,
        "diagnostics_holdout": diag_hold,
    }
    HOLD_DONE.write_text(json.dumps(done, indent=2, default=C.jdefault))
    C.log(f"holdout done: G3 pass = {g3['pass']}")


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="+", required=True, choices=["prereg", "discovery", "holdout", "report", "all"])
    a = ap.parse_args(argv)
    secs = ["prereg", "discovery", "holdout", "report"] if "all" in a.sections else a.sections
    for s in secs:
        C.log(f"=== section {s} ===")
        if s == "report":
            from research import v3_report
            v3_report.write_report()
        else:
            globals()[f"section_{s}"]()
    return 0


if __name__ == "__main__":
    sys.exit(cli())
