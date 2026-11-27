"""v2_regime_lab: pre-registered Bull / Bear / Chop market-regime study on top of the confluence_v1 long book.

    python research/v2_regime_lab.py --sections prereg     # writes outputs/research/v2_regime/preregistration.json
    python research/v2_regime_lab.py --sections discovery  # <= 2023-12-29 only: regime diag, G1 / G2, FREEZE
    python research/v2_regime_lab.py --sections holdout    # ONE-SHOT 2024-01-02 -> 2026-10-30 (refuses a second run)
    python research/v2_regime_lab.py --sections report     # writes outputs/research/v2_regime_report.md

Discipline
  * discovery loads bars TRUNCATED at 2023-12-29 (asserted): no 2024+ bar is in memory, so no regime indicator,
    label, forward return or selection can leak. Trades still open at the lock are censored.
  * every hypothesis, parameter, neighbour cell, gate and selection rule is written to
    outputs/research/v2_regime/preregistration.json before the first discovery metric is computed.
  * holdout refuses to run without v2_regime/freeze.json and refuses to run twice (v2_regime/holdout_done.json).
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
from research import v2_report as R  # noqa: E402
import config  # noqa: E402
from backtest import ls_book as LB  # noqa: E402
from backtest.portfolio_sim import (book_metrics, book_sleeve_attribution, book_year_table)  # noqa: E402
from backtest.triple_barrier_engine import LABELLED_EXITS, BarrierParams  # noqa: E402
from features.ls_overlays import pair_R  # noqa: E402
from features.market_regime import bear_etf_eligible_sessions  # noqa: E402

OUT = config.RESEARCH_DIR
RES = OUT / "v2_regime"
PREREG = RES / "preregistration.json"
FREEZE = RES / "freeze.json"
HOLD_DONE = RES / "holdout_done.json"
REPORT = OUT / "v2_regime_report.md"

SEED = 20261122
HORIZONS = L.HORIZONS
STRESS_RT = L.STRESS_RT
STRESS_BORROW = L.STRESS_BORROW
BULL_DESIGN = L.BULL_DESIGN
BULL_HOLD = L.BULL_HOLD
TOL_PP = L.TOL_PP
W_DESIGN = L.W_DESIGN
W_HOLD = L.W_HOLD
HEDGED_DAYS_MIN = 50
EPISODES_MIN = 5

DEFAULT_REG = {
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


def _spec(sleeves: List[dict], sim: Optional[dict] = None, long: str = "L0") -> dict:
    return {"long": {"portfolio": long}, "sleeves": copy.deepcopy(sleeves), "sim": dict(sim or {})}


def _nb_spec(base: dict, reg_patch: Optional[dict] = None, sleeve_idx: int = -1, **sleeve_patch) -> dict:
    sp = copy.deepcopy(base)
    if reg_patch:
        for sl in sp["sleeves"]:
            if "regime" in sl:
                sl["regime"].update(reg_patch)
    if sleeve_patch:
        sl = sp["sleeves"][sleeve_idx]
        sl.update(sleeve_patch)
    return sp


# ======================================================================================
# Pre-registered candidates and neighbour grids
# ======================================================================================
R1_SPEC = _spec([{
    "kind": "regime_overlay",
    "mode": "equity_short",
    "active_regimes": ["BEAR"],
    "use_sub_regime": False,
    "weight": 0.50,
    "max_frac_equity": 0.50,
    "band": 0.01,
    "regime": dict(DEFAULT_REG),
}])

R2_SPEC = _spec([{
    "kind": "regime_overlay",
    "mode": "equity_short",
    "active_regimes": ["BEAR_ACTIVE"],
    "use_sub_regime": True,
    "weight": 0.50,
    "max_frac_equity": 0.50,
    "band": 0.01,
    "regime": dict(DEFAULT_REG),
}])

R3_SPEC = _spec([{
    "kind": "regime_overlay",
    "mode": "beta_hedge",
    "active_regimes": ["BEAR_ACTIVE"],
    "use_sub_regime": True,
    "weight": 1.0,
    "max_frac_equity": 1.0,
    "band": 0.01,
    "regime": dict(DEFAULT_REG),
}])

R4_SPEC = _spec(
    [{
        "kind": "regime_etf_short",
        "active_regimes": ["BEAR_ACTIVE"],
        "etf_sma": 20,
        "mom_lookback": 20,
        "top_k": 3,
        "require_red_bar": True,
        "sl_atr": 1.5,
        "tp_atr": 2.0,
        "vertical_days": 5,
        "gap_exit_atr": 1.0,
        "max_concurrent": 4,
        "regime": dict(DEFAULT_REG),
    }],
    sim={"risk_pct_short": 0.005, "max_short_gross": 1.0},
)

R5_SPEC = _spec([
    {
        "kind": "regime_long_router",
        "pair_hedge_sleeves": ["panic_hammer"],
        "pair_hedge_regimes": ["BEAR_ACTIVE"],
        "hedge": "sector",
        "ratio_mode": "beta",
        "ratio_clip": [0.5, 1.5],
        "ratio_scale": 1.0,
        "regime": dict(DEFAULT_REG),
    },
    {
        "kind": "regime_overlay",
        "mode": "equity_short",
        "active_regimes": ["BEAR_ACTIVE"],
        "use_sub_regime": True,
        "weight": 0.35,
        "max_frac_equity": 0.50,
        "band": 0.01,
        "regime": dict(DEFAULT_REG),
    },
])

CANDIDATES = {
    "R1_bear_overlay": {"class": "hedge", "spec": R1_SPEC},
    "R2_active_bear_overlay": {"class": "hedge", "spec": R2_SPEC},
    "R3_active_bear_beta_hedge": {"class": "hedge", "spec": R3_SPEC},
    "R4_active_bear_etf_short": {"class": "alpha", "spec": R4_SPEC},
    "R5_dynamic_regime_router": {"class": "hedge", "spec": R5_SPEC},
}

NEIGHBOURS = {
    "R1_bear_overlay": {
        "N1a_sma40": _nb_spec(R1_SPEC, {"trend_sma": 40}),
        "N1b_sma100": _nb_spec(R1_SPEC, {"trend_sma": 100}),
        "N1c_w025": _nb_spec(R1_SPEC, weight=0.25, max_frac_equity=0.50),
        "N1d_w075": _nb_spec(R1_SPEC, weight=0.75, max_frac_equity=0.75),
    },
    "R2_active_bear_overlay": {
        "N2a_sma40": _nb_spec(R2_SPEC, {"trend_sma": 40}),
        "N2b_sma100": _nb_spec(R2_SPEC, {"trend_sma": 100}),
        "N2c_vix5": _nb_spec(R2_SPEC, {"vix_sma": 5}),
        "N2d_vix20": _nb_spec(R2_SPEC, {"vix_sma": 20}),
        "N2e_w025": _nb_spec(R2_SPEC, weight=0.25, max_frac_equity=0.50),
        "N2f_w075": _nb_spec(R2_SPEC, weight=0.75, max_frac_equity=0.75),
    },
    "R3_active_bear_beta_hedge": {
        "N3a_w050": _nb_spec(R3_SPEC, weight=0.50),
        "N3b_sma40": _nb_spec(R3_SPEC, {"trend_sma": 40}),
        "N3c_sma100": _nb_spec(R3_SPEC, {"trend_sma": 100}),
        "N3d_vix5": _nb_spec(R3_SPEC, {"vix_sma": 5}),
        "N3e_vix20": _nb_spec(R3_SPEC, {"vix_sma": 20}),
    },
    "R4_active_bear_etf_short": {
        "N4a_sma40": _nb_spec(R4_SPEC, {"trend_sma": 40}),
        "N4b_sma100": _nb_spec(R4_SPEC, {"trend_sma": 100}),
        "N4c_vix5": _nb_spec(R4_SPEC, {"vix_sma": 5}),
        "N4d_vix20": _nb_spec(R4_SPEC, {"vix_sma": 20}),
        "N4e_sl10": _nb_spec(R4_SPEC, sl_atr=1.0),
        "N4f_sl20": _nb_spec(R4_SPEC, sl_atr=2.0),
        "N4g_v3": _nb_spec(R4_SPEC, vertical_days=3),
        "N4h_v7": _nb_spec(R4_SPEC, vertical_days=7),
    },
    "R5_dynamic_regime_router": {
        "N5a_w020": _nb_spec(R5_SPEC, sleeve_idx=1, weight=0.20, max_frac_equity=0.50),
        "N5b_w050": _nb_spec(R5_SPEC, sleeve_idx=1, weight=0.50, max_frac_equity=0.50),
        "N5c_sma40": _nb_spec(R5_SPEC, {"trend_sma": 40}),
        "N5d_sma100": _nb_spec(R5_SPEC, {"trend_sma": 100}),
        "N5e_vix5": _nb_spec(R5_SPEC, {"vix_sma": 5}),
        "N5f_vix20": _nb_spec(R5_SPEC, {"vix_sma": 20}),
    },
}

PREREG_DOC = {
    "title": "Project Trident v2 - Bull / Bear / Chop market-regime study, pre-registration",
    "note": "Written before any R1-R5 discovery metric is computed; never overwritten afterwards.",
    "data": "offline cache only (85 surviving large caps + SPY + 12 sector ETFs + VIX, 1D 2018-10 -> 2026-10).",
    "windows": {
        "design": "2019-01-02 -> 2023-12-29, bars truncated at 2023-12-29 (sub-windows 2019-20 and 2021-23)",
        "holdout": "2024-01-02 -> 2026-10-30, evaluated ONCE after freeze.json",
        "also_reported": "2021-01-04 -> 2026-10-30 and 2019-01-02 -> 2026-10-30, every calendar year",
    },
    "transparency": "The 85-stock 2024-2026 window was previously visible in v1 and v2_ls reports; therefore 2024-2026 is "
                    "a one-shot confirmation with plateau, sub-window replication, timing/random nulls and per-year checks.",
    "regime_definition": DEFAULT_REG,
    "candidates": {
        "R1_bear_overlay": {
            "class": "hedge",
            "spec": R1_SPEC,
            "why": "Classic 3-state Bull/Bear/Chop SPY equity short (50% notional) active whenever regime == BEAR.",
        },
        "R2_active_bear_overlay": {
            "class": "hedge",
            "spec": R2_SPEC,
            "why": "Velocity-aware BEAR_ACTIVE SPY equity short (50% notional) while fear is expanding (VIX > SMA10), "
                   "flattening immediately in BEAR_RECOVERY to avoid getting run over by V-shaped rebounds.",
        },
        "R3_active_bear_beta_hedge": {
            "class": "hedge",
            "spec": R3_SPEC,
            "why": "Beta-hedges open longs 1.0x ONLY during BEAR_ACTIVE, releasing longs unhedged in BEAR_RECOVERY.",
        },
        "R4_active_bear_etf_short": {
            "class": "alpha",
            "spec": R4_SPEC,
            "why": "Discrete weak-sector / SPY breakdown shorts strictly inside BEAR_ACTIVE with tight 1.5/2.0 ATR "
                   "barriers, 5-day vertical, and 1.0 ATR gap circuit breaker.",
        },
        "R5_dynamic_regime_router": {
            "class": "hedge",
            "spec": R5_SPEC,
            "why": "Full 3-state Bull/Bear/Chop router: pair-hedges panic_hammer longs only in BEAR_ACTIVE while "
                   "leaving BEAR_RECOVERY/CHOP/BULL longs unhedged, plus a 35% SPY equity short during BEAR_ACTIVE.",
        },
    },
    "neighbours": NEIGHBOURS,
    "G1_hedge": [
        "added to L0, raises Sharpe AND Calmar AND reduces MaxDD % in 2019-20 AND in 2021-23 (separate sims)",
        f">={EPISODES_MIN} overlay episodes and >={HEDGED_DAYS_MIN} hedged days in 2019-2023",
        "beats the constant-ratio timing null (same mode, constant h = 2019-2023 mean) on 2019-2023 Sharpe AND Calmar",
    ],
    "G1_alpha": [
        "mean net R > 0 in 2019-20 AND 2021-23",
        "lift vs k>=20 matched random ETF shorts > 0 in 2019-20 AND 2021-23",
        "pooled 2019-2023 lift t >= 2.0 and Holm-adjusted one-sided p <= 0.05",
        "pooled mean net R at 20 bps RT + 100 bps borrow > 0; n >= 50 pooled and >= 15 per sub-window",
        "SPY-hedged h=5 excess (short sign, sector-ETF trades) > 0 in 2019-20 AND 2021-23",
    ],
    "G2_portfolio": [
        "L0 + candidate vs L0 on 2019-2023 (locked) at base AND 20 bps RT + 100 bps borrow: strictly higher Sharpe, "
        "Sortino, Calmar and P&L; strictly smaller MaxDD % and MaxDD $",
        "bull years 2019 / 2021 / 2023: return >= L0's - 1.0 pp",
        "plateau: >= ceil(0.75 * n_neighbours) pre-registered neighbours beat L0 on 2019-2023 Sharpe AND Calmar",
    ],
    "G3_holdout": [
        "frozen book vs confluence_v1 on 2024-2026, 2021-2026 and 2019-2026 at base AND 20 bps RT + 100 bps borrow: "
        "higher Sharpe, Sortino, Calmar, P&L and smaller MaxDD % and $",
        "net P&L > 0 at 30 bps RT + 300 bps borrow in every window",
        "bull years 2024 / 2025 / 2026: return >= confluence_v1's - 1.0 pp",
    ],
    "selection": "Include every candidate passing G1 + G2 (combining by greedy Calmar improvement if multiple); if none "
                 "passes both G1 and G2, select best attempt among G2-passers by Calmar (else highest 2019-2023 Sharpe) "
                 "as best_attempt_not_promoted.",
}


# ======================================================================================
# I/O helpers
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
    return LB.BookContext(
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
    )


def metrics_row(ctx, spec, w0, w1, **kw) -> Tuple[dict, object]:
    res = LB.run_window(ctx, spec, w0, w1, **kw)
    return book_metrics(res), res


# ======================================================================================
# Diagnostics
# ======================================================================================
def regime_diagnostics(ctx: LB.BookContext, w0: str, w1: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Causal regime summary (days, SPY forward returns), year x regime counts, and L0 longs by sleeve x regime."""
    reg = LB.regime(ctx, DEFAULT_REG).copy()
    spy = ctx.paths[config.MARKET_BENCHMARK]
    o = pd.Series(spy.open, index=spy.sessions)
    reg = reg.reindex(o.index)
    for h in (1, 5, 10, 20):
        reg[f"fwd_{h}d"] = o.shift(-1 - h) / o.shift(-1) - 1.0
    m = (reg.index >= pd.Timestamp(w0)) & (reg.index <= pd.Timestamp(w1))
    seg = reg.loc[m].copy()

    rows = []
    tot = len(seg)
    for sub, g in seg.groupby("sub_regime_close"):
        rows.append({
            "sub_regime": sub,
            "days": int(len(g)),
            "share_pct": 100.0 * len(g) / tot if tot else 0.0,
            "vix_med": float(g["vix_close"].median()),
            "breadth_med_pct": 100.0 * float(g["breadth"].median()),
            "spy_1d_pct": 100.0 * float(g["fwd_1d"].mean()),
            "spy_5d_pct": 100.0 * float(g["fwd_5d"].mean()),
            "spy_10d_pct": 100.0 * float(g["fwd_10d"].mean()),
            "spy_20d_pct": 100.0 * float(g["fwd_20d"].mean()),
        })
    reg_tbl = pd.DataFrame(rows).sort_values("days", ascending=False).reset_index(drop=True)

    yr_ct = pd.crosstab(seg.index.year, seg["sub_regime_close"]).reset_index().rename(columns={"row_0": "year", "index": "year"})
    if "year" not in yr_ct.columns:
        yr_ct = yr_ct.rename(columns={yr_ct.columns[0]: "year"})

    lb = LB.in_window(LB.long_book(ctx, "L0"), w0, w1).copy()
    sig_d = pd.to_datetime(lb["signal_session"]).dt.normalize()
    lb["sub_regime"] = reg["sub_regime_close"].reindex(sig_d).fillna("CHOP").to_numpy()
    lrows = []
    for (sl, sub), g in lb.groupby(["sleeve", "sub_regime"]):
        lrows.append({
            "sleeve": sl,
            "sub_regime": sub,
            "n": int(len(g)),
            "mean_R": float(g["net_R"].mean()),
            "total_R": float(g["net_R"].sum()),
            "win_pct": 100.0 * float((g["net_R"] > 0).mean()),
        })
    long_tbl = pd.DataFrame(lrows)
    return reg_tbl, yr_ct, long_tbl


def overlay_diagnostics(ctx: LB.BookContext, spec: dict, res, w0: str, w1: str) -> dict:
    ov = res.overlay
    on = (ov["shares"] != 0).to_numpy()
    episodes = int(((on[1:] & ~on[:-1]).sum()) + (1 if len(on) and on[0] else 0))
    _, ov_built, _ = LB.build_book(ctx, spec)
    h_series = ov_built.hedge_ratio
    h_win = h_series.loc[(h_series.index >= pd.Timestamp(w0)) & (h_series.index <= pd.Timestamp(w1))]
    h_mean = float(h_win.mean()) if len(h_win) else 0.0
    const_ov = dataclasses.replace(ov_built, hedge_ratio=pd.Series(h_mean, index=h_series.index))
    nm = book_metrics(LB.run_window(ctx, spec, w0, w1, overlay_override=const_ov))
    return {
        "hedged_days": int(on.sum()),
        "episodes": episodes,
        "overlay_pnl": float(ov["pnl_usd"].sum()),
        "overlay_cost": float(ov["cost_usd"].sum()),
        "overlay_borrow": float(ov["borrow_usd"].sum()),
        "mean_h_all_days": float(ov["hedge_ratio"].mean()) if len(ov) else 0.0,
        "mean_short_gross": float(res.short_gross.mean()),
        "timing_null": {
            "h_const": h_mean,
            "sharpe": nm["sharpe"],
            "calmar": nm["calmar"],
            "pnl": nm["pnl"],
            "maxdd": nm["maxdd"],
        },
    }


def r5_pair_diagnostics(ctx: LB.BookContext, spec: dict, w0: str, w1: str) -> pd.DataFrame:
    """Breakdown of R5's panic_hammer trades: pair-hedged in BEAR_ACTIVE vs unhedged in other regimes."""
    trades, _, _ = LB.build_book(ctx, spec)
    t_win = LB.in_window(trades, w0, w1).copy()
    ph_prim = t_win[(t_win["sleeve"] == "panic_hammer") & (t_win["size_mode"] != "hedge")].copy()
    legs = t_win[(t_win["sleeve"] == "panic_hammer") & (t_win["size_mode"] == "hedge")].copy()
    if ph_prim.empty:
        return pd.DataFrame()
    leg_map = legs.set_index("pair_id") if len(legs) else pd.DataFrame()
    eff_R = []
    hedged_flag = []
    for row in ph_prim.itertuples(index=False):
        pid = getattr(row, "pair_id", np.nan)
        if pd.notna(pid) and len(leg_map) and pid in leg_map.index:
            hg = leg_map.loc[pid]
            stop = abs(float(row.entry_price) - float(row.sl_price))
            days = max(0, (pd.Timestamp(row.exit_ts) - pd.Timestamp(row.entry_ts)).days)
            pr = float(pair_R(
                np.array([row.net_R]),
                np.array([row.entry_price]),
                np.array([stop]),
                np.array([hg["hedge_ratio"]]),
                np.array([hg["gross_ret"]]),
                np.array([days]),
                0.001,
                100.0,
            )[0])
            eff_R.append(pr)
            hedged_flag.append(True)
        else:
            eff_R.append(float(row.net_R))
            hedged_flag.append(False)
    ph_prim["eff_R"] = eff_R
    ph_prim["pair_hedged"] = hedged_flag
    rows = []
    for (sub, hd), g in ph_prim.groupby(["sub_regime_close", "pair_hedged"]):
        rows.append({
            "sub_regime": sub,
            "pair_hedged": bool(hd),
            "n": int(len(g)),
            "unhedged_mean_R": float(g["net_R"].mean()),
            "effective_mean_R": float(g["eff_R"].mean()),
            "win_pct": 100.0 * float((g["eff_R"] > 0).mean()),
        })
    return pd.DataFrame(rows)


def r4_diagnostics(ctx: LB.BookContext, sleeve: dict, hold: bool = False) -> pd.DataFrame:
    """R4 discrete BEAR_ACTIVE ETF short diagnostics: matched-random lift, stress R, SPY-hedged excess."""
    ev = LB.regime_etf_short_events(ctx, sleeve)
    if ev.empty:
        return pd.DataFrame([{"window": "n/a", "n": 0}])
    tk = ev[ev["taken"].astype(bool) & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
    if hold:
        tk = tk[tk["period"] == "holdout"]
    else:
        tk = tk[tk["period"].isin(["pre", "design"])]
    if tk.empty:
        return pd.DataFrame([{"window": "n/a", "n": 0}])

    pool = bear_etf_eligible_sessions(ctx.d1, ctx.etfs, C.START, ctx.end)
    pool["period"] = pool["signal_session"].map(C.PERIOD_FN)
    bp = BarrierParams(
        sl_atr_mult=float(sleeve.get("sl_atr", 1.5)),
        tp_atr_mult=float(sleeve.get("tp_atr", 2.0)),
        vertical_days=int(sleeve.get("vertical_days", 5)),
        tie_break="stop_first",
        tp_mode="fixed_atr",
        gap_exit_atr=sleeve.get("gap_exit_atr", 1.0),
    )
    bank = L.draw_random(pool, tk, ctx.paths, bp, -1, SEED + 40)
    cl = L.cells(bank)
    t = tk.merge(cl, on=["symbol", "period"], how="left")
    t.index = tk.index
    fr = C.fwd_returns(tk.assign(sector_etf=tk["symbol"]), ctx.paths, HORIZONS)
    t = t.join(fr)
    t["net_R_stress"] = L.stress_R(t)

    rows = []
    for win, pers in L.windows_of(t, hold):
        s = t[t["period"].isin(pers)]
        if s.empty:
            rows.append({"window": win, "n": 0})
            continue
        wk = C.week_of(s["entry_ts"])
        mu, se, _ = C.cluster_mean_se(s["net_R"], wk)
        row = {
            "window": win,
            "n": int(len(s)),
            "win_pct": 100.0 * float((s["net_R"] > 0).mean()),
            "mean_R": float(s["net_R"].mean()),
            "mean_R_t": mu / se if se and np.isfinite(se) else np.nan,
            "mean_R_stress": float(s["net_R_stress"].mean()),
            "avg_hold_days": float(((s["exit_ts"] - s["entry_ts"]).dt.total_seconds() / 86400).mean()),
            "exit_mix": json.dumps({k: int(v) for k, v in s["exit_reason"].value_counts().items()}),
        }
        row.update(L.lift_stats(s))
        sec = s[s["symbol"] != config.MARKET_BENCHMARK]
        wks = C.week_of(sec["entry_ts"]) if len(sec) else np.array([])
        for h in HORIZONS:
            x = -(sec[f"stk_{h}"] - sec[f"spy_{h}"]).to_numpy(float) if len(sec) else np.array([])
            m_, s_, _ = C.cluster_mean_se(x, wks) if len(sec) else (np.nan, np.nan, 0)
            row[f"exspy_{h}"] = 100.0 * m_ if np.isfinite(m_) else np.nan
            row[f"exspy_{h}_t"] = m_ / s_ if s_ and np.isfinite(s_) else np.nan
            raw = -(s[f"stk_{h}"]).to_numpy(float)
            m2, s2, _ = C.cluster_mean_se(raw, wk)
            row[f"raw_{h}"] = 100.0 * m2 if np.isfinite(m2) else np.nan
            row[f"raw_{h}_t"] = m2 / s2 if s2 and np.isfinite(s2) else np.nan
        ok = s[["stk_10", "spy_10"]].dropna()
        row["beta_spy_10"] = (
            float(np.cov(ok["stk_10"], ok["spy_10"])[0, 1] / ok["spy_10"].var())
            if len(ok) > 5 and ok["spy_10"].var() > 0 else np.nan
        )
        rows.append(row)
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
    reg_tbl, reg_yrs, long_tbl = regime_diagnostics(ctx, C.START, C.LOCK_END)
    save("regime_diag_design", reg_tbl)
    save("regime_years_design", reg_yrs)
    save("long_by_regime_design", long_tbl)

    lo = L.spec_of([], "L0")
    base = {w: metrics_row(ctx, lo, a, b)[0] for w, (a, b) in W_DESIGN.items()}
    base_st = metrics_row(ctx, lo, C.START, C.LOCK_END, rt_bps=20.0, borrow_bps=100.0)[0]
    base_res = LB.run_window(ctx, lo, C.START, C.LOCK_END)
    base_years = book_year_table(base_res)

    port_rows, g = [], {}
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
        g2_base, g2_st = L.g2_check(r["2019-2023"], base["2019-2023"]), L.g2_check(st, base_st)
        bull = L.bull_check(yrs, base_years, BULL_DESIGN)
        g[name] = {
            "class": c["class"],
            "g2_base": g2_base,
            "g2_stress": g2_st,
            "bull": bull,
            "plateau": plateau,
            "plateau_need": need,
            "neighbours": nb_rows,
            "stress_20_100": st,
            "stress_30_300": st30,
            "years": yrs.to_dict("records"),
            "G2": bool(all(g2_base.values()) and all(g2_st.values()) and all(bull.values()) and plateau),
        }
        sub_ok = {
            w: bool(r[w]["sharpe"] > base[w]["sharpe"] and r[w]["calmar"] > base[w]["calmar"]
                    and r[w]["maxdd"] > base[w]["maxdd"])
            for w in ("2019-20", "2021-23")
        }
        g[name]["subwindows"] = sub_ok

        if c["class"] == "hedge":
            d_ov = overlay_diagnostics(ctx, spec, res, C.START, C.LOCK_END)
            tn = d_ov["timing_null"]
            g1 = {
                "subwindows": all(sub_ok.values()),
                "episodes": d_ov["episodes"] >= EPISODES_MIN,
                "hedged_days": d_ov["hedged_days"] >= HEDGED_DAYS_MIN,
                "beats_timing_null": bool(r["2019-2023"]["sharpe"] > tn["sharpe"]
                                          and r["2019-2023"]["calmar"] > tn["calmar"]),
            }
            if name == "R5_dynamic_regime_router":
                r5p = r5_pair_diagnostics(ctx, spec, C.START, C.LOCK_END)
                save("r5_pairs_design", r5p)
                d_ov["pair_breakdown"] = r5p.to_dict("records")
            g[name]["diag"] = d_ov
        else:
            d4 = r4_diagnostics(ctx, spec["sleeves"][0], hold=False)
            save("r4_signal_design", d4)
            byw = d4.set_index("window")
            g1 = {
                "meanR_pos_both": bool(byw.loc["2019-20", "mean_R"] > 0 and byw.loc["2021-23", "mean_R"] > 0),
                "lift_pos_both": bool(byw.loc["2019-20", "lift_R"] > 0 and byw.loc["2021-23", "lift_R"] > 0),
                "lift_t_ge2": bool(byw.loc["2019-2023", "lift_t"] >= 2.0),
                "stress_R_pos": bool(byw.loc["2019-2023", "mean_R_stress"] > 0),
                "n_ok": bool(byw.loc["2019-2023", "n"] >= 50 and byw.loc["2019-20", "n"] >= 15
                             and byw.loc["2021-23", "n"] >= 15),
                "exspy5_pos_both": bool(byw.loc["2019-20", "exspy_5"] > 0 and byw.loc["2021-23", "exspy_5"] > 0),
            }
            g[name]["t_primary"] = float(byw.loc["2019-2023", "lift_t"])
            g[name]["diag"] = d4.to_dict("records")

        g[name]["g1"] = g1
        C.log(f"  {name}: G1 {g1} | G2 base {g2_base} stress {g2_st} bull {bull} plateau {plateau}")

    alpha = sorted([n for n in g if g[n]["class"] == "alpha"], key=lambda n: L.norm_sf(g[n]["t_primary"]))
    mm = len(alpha)
    prev = 0.0
    for i, n in enumerate(alpha):
        p = L.norm_sf(g[n]["t_primary"])
        adj = min(1.0, max(prev, (mm - i) * p))
        prev = adj
        g[n]["holm_p"] = adj
        g[n]["g1"]["holm_p_le_0.05"] = bool(adj <= 0.05)
    for n in g:
        g[n]["G1"] = bool(all(g[n]["g1"].values()))

    # Selection
    included = [n for n in CANDIDATES if g[n]["G1"] and g[n]["G2"]]
    sel_log = []

    def combine_specs(names: List[str], long_mode: str = "L0") -> dict:
        sleeves, sim = [], {}
        # order: router first, discrete shorts, overlay last
        order = ["R5_dynamic_regime_router", "R4_active_bear_etf_short", "R1_bear_overlay",
                 "R2_active_bear_overlay", "R3_active_bear_beta_hedge"]
        has_router = False
        has_overlay = False
        for nm in sorted(names, key=order.index):
            for sl in CANDIDATES[nm]["spec"]["sleeves"]:
                if sl["kind"] == "regime_long_router":
                    if not has_router:
                        sleeves.append(copy.deepcopy(sl))
                        has_router = True
                elif sl["kind"] == "regime_overlay":
                    if not has_overlay:
                        sleeves.append(copy.deepcopy(sl))
                        has_overlay = True
                else:
                    sleeves.append(copy.deepcopy(sl))
            sim.update(CANDIDATES[nm]["spec"]["sim"])
        return _spec(sleeves, sim, long=long_mode)

    def g2_of(names: List[str]):
        sp = combine_specs(names, "L0")
        mb = metrics_row(ctx, sp, C.START, C.LOCK_END)[0]
        ms = metrics_row(ctx, sp, C.START, C.LOCK_END, rt_bps=20.0, borrow_bps=100.0)[0]
        yr = book_year_table(LB.run_window(ctx, sp, C.START, C.LOCK_END))
        ok = (
            all(L.g2_check(mb, base["2019-2023"]).values())
            and all(L.g2_check(ms, base_st).values())
            and all(L.bull_check(yr, base_years, BULL_DESIGN).values())
        )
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
        chosen = [max(pool, key=lambda n: next(
            r for r in port_rows if r["book"] == f"L0+{n}" and r["window"] == "2019-2023"
        )[keymet])]
        sel_log.append({"best_attempt_from": pool, "by": keymet, "chosen": chosen})

    s0, s1 = combine_specs(chosen, "L0"), combine_specs(chosen, "L1")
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
    l1 = {"L0_plus_selected": m0, "L1_plus_selected": m1, "year_rule": yr_ok, "adopt_L1": l1_ok}
    for nm_, mrow in (("L0+selected", m0), ("L1+selected", m1)):
        port_rows.append({"book": nm_, "window": "2019-2023", **mrow})

    final = combine_specs(chosen, "L1" if l1_ok else "L0")
    freeze = {
        "frozen": stamp(),
        "script_sha16": script_sha16(),
        "prereg_written": json.loads(PREREG.read_text())["written"],
        "status": status,
        "chosen": chosen,
        "spec": final,
        "gates": g,
        "selection_log": sel_log,
        "L1": l1,
        "base_L0": base,
        "base_L0_stress_20_100": base_st,
        "runtime_sec": round(time.time() - t0, 1),
    }
    FREEZE.write_text(json.dumps(freeze, indent=2, default=C.jdefault))
    save("design_portfolio_rows", pd.DataFrame(port_rows))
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
    v2_ls = copy.deepcopy(config.V2_BOOK_PROFILES["trident_v2_ls"])
    ctx_f, ctx_l = make_ctx(C.FULL_END), make_ctx(C.LOCK_END)

    reg_h, reg_yh, long_h = regime_diagnostics(ctx_f, C.HOLD_START, C.FULL_END)
    save("regime_diag_holdout", reg_h)
    save("regime_years_holdout", reg_yh)
    save("long_by_regime_holdout", long_h)

    books = {
        "v1 confluence_v1 (L0)": cv1,
        "v2 H1 L+S (trident_v2_ls)": v2_ls,
        "v2 Regime L+S (frozen)": spec,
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
        c_, b_ = t.loc[("v2 Regime L+S (frozen)", w)], t.loc[("v1 confluence_v1 (L0)", w)]
        cs, bs = s20.loc[("v2 Regime L+S (frozen)", w, 20.0, 100.0)], s20.loc[("v1 confluence_v1 (L0)", w, 20.0, 100.0)]
        g3[w] = {
            "base": L.g2_check(c_, b_),
            "stress_20_100": L.g2_check(cs, bs),
            "pos_30_300": bool(s20.loc[("v2 Regime L+S (frozen)", w, 30.0, 300.0)]["pnl"] > 0),
        }
    yb = yrs[yrs["book"] == "v1 confluence_v1 (L0)"]
    yc = yrs[yrs["book"] == "v2 Regime L+S (frozen)"]
    g3["bull_years"] = L.bull_check(yc, yb, BULL_HOLD)
    g3["pass"] = bool(
        all(all(v["base"].values()) and all(v["stress_20_100"].values()) and v["pos_30_300"]
            for k, v in g3.items() if k in W_HOLD)
        and all(g3["bull_years"].values())
    )

    diag = {}
    for name, c in CANDIDATES.items():
        if c["class"] == "hedge":
            res_h = LB.run_window(ctx_f, c["spec"], C.HOLD_START, C.FULL_END)
            d_ov = overlay_diagnostics(ctx_f, c["spec"], res_h, C.HOLD_START, C.FULL_END)
            if name == "R5_dynamic_regime_router":
                r5p_h = r5_pair_diagnostics(ctx_f, c["spec"], C.HOLD_START, C.FULL_END)
                save("r5_pairs_holdout", r5p_h)
                d_ov["pair_breakdown"] = r5p_h.to_dict("records")
            diag[name] = d_ov
        else:
            d4h = r4_diagnostics(ctx_f, c["spec"]["sleeves"][0], hold=True)
            save("r4_signal_holdout", d4h)
            diag[name] = d4h.to_dict("records")

    post = []
    for name, c in CANDIDATES.items():
        for w, (a, bb) in W_HOLD.items():
            m = metrics_row(ctx_f, c["spec"], a, bb)[0]
            post.append({"book": f"L0+{name}", "window": w, **m})
    save("post_freeze_candidates", pd.DataFrame(post))

    done = {"started": started, "finished": stamp(), "script_sha16": script_sha16(), "G3": g3, "diagnostics": diag}
    HOLD_DONE.write_text(json.dumps(done, indent=2, default=C.jdefault))
    C.log(f"holdout done: G3 pass = {g3['pass']}")


# ======================================================================================
# Report
# ======================================================================================
def write_report() -> None:
    pre = json.loads(PREREG.read_text())
    fz = json.loads(FREEZE.read_text())
    hd = json.loads(HOLD_DONE.read_text())
    tab = pd.read_csv(RES / "final_table.csv")
    yrs = pd.read_csv(RES / "final_years.csv")
    st = pd.read_csv(RES / "final_stress.csv")
    att = pd.read_csv(RES / "final_attribution.csv")
    post = pd.read_csv(RES / "post_freeze_candidates.csv")
    dport = pd.read_csv(RES / "design_portfolio_rows.csv")
    reg_d = pd.read_csv(RES / "regime_diag_design.csv")
    reg_h = pd.read_csv(RES / "regime_diag_holdout.csv")
    reg_yd = pd.read_csv(RES / "regime_years_design.csv")
    reg_yh = pd.read_csv(RES / "regime_years_holdout.csv")
    long_d = pd.read_csv(RES / "long_by_regime_design.csv")
    long_h = pd.read_csv(RES / "long_by_regime_holdout.csv")
    r4d = pd.read_csv(RES / "r4_signal_design.csv")
    r4h = pd.read_csv(RES / "r4_signal_holdout.csv")

    g = fz["gates"]
    g3 = hd["G3"]
    spec = fz["spec"]
    promoted = bool(fz["status"] == "selected" and g3["pass"])

    # Compute stress episode drawdowns for LO, H1, and Frozen Regime book
    ctx_f = make_ctx(C.FULL_END)
    eps_defs = {
        "2020 crash (02-19 -> 04-30)": ("2020-02-19", "2020-04-30"),
        "2022 bear (01-03 -> 10-14)": ("2022-01-03", "2022-10-14"),
        "Aug 2024 (07-16 -> 09-13)": ("2024-07-16", "2024-09-13"),
        "Apr 2025 (02-19 -> 05-30)": ("2025-02-19", "2025-05-30"),
    }
    ep_books = {
        "LO": L.spec_of([], "L0"),
        "H1": copy.deepcopy(config.V2_BOOK_PROFILES["trident_v2_ls"]),
        "Regime": spec,
    }
    ep_curves = {}
    for bname, bsp in ep_books.items():
        d = LB.run_window(ctx_f, bsp, C.START, C.FULL_END).daily_equity.copy()
        d.index = pd.DatetimeIndex(d.index)
        ep_curves[bname] = d

    hedge_R = {}
    ctx_l = make_ctx(C.LOCK_END)
    for w, (a, b) in [("2019-2023", (C.START, C.LOCK_END))] + list(W_HOLD.items()):
        c_ = ctx_l if w == "2019-2023" else ctx_f
        hedge_R[w] = R.hedge_R_of(LB.run_window(c_, spec, a, b))

    Lines: List[str] = []
    A = Lines.append

    A("# Project Trident v2 - Bull / Bear / Chop Market Regime Report")
    A("")
    A(f"_Generated by `research/v2_regime_lab.py`. Pre-registration: {pre['written']} (`{pre['script_sha16']}`); "
      f"frozen: {fz['frozen']}; one-shot holdout: {hd['started']} -> {hd['finished']}. Offline daily cache: 85 stocks + "
      f"SPY + 12 sector ETFs + VIX._")
    A("")
    A("## 1. Executive Verdict")
    A("")
    verdict_line = (
        "**PROMOTED: Regime-routed Long+Short passed G1, G2, and G3.**"
        if promoted
        else "**NOT PROMOTED: No regime short mechanism passed all pre-registered gates (`V2_REGIME_PROMOTED = False`).**"
    )
    A(verdict_line)
    A("")

    hl = {r["window"]: r for r in tab[tab["book"] == "v2 Regime L+S (frozen)"].to_dict("records")}
    cv = {r["window"]: r for r in tab[tab["book"] == "v1 confluence_v1 (L0)"].to_dict("records")}
    h1b = {r["window"]: r for r in tab[tab["book"] == "v2 H1 L+S (trident_v2_ls)"].to_dict("records")}

    gate_rows = []
    for n, lab in (
        ("R1_bear_overlay", "R1 classic BEAR SPY short (50%)"),
        ("R2_active_bear_overlay", "R2 BEAR_ACTIVE SPY short (50%)"),
        ("R3_active_bear_beta_hedge", "R3 BEAR_ACTIVE beta hedge (100%)"),
        ("R4_active_bear_etf_short", "R4 BEAR_ACTIVE weak ETF breakdown short"),
        ("R5_dynamic_regime_router", "R5 dynamic router (PH BEAR_ACTIVE pair + 35% SPY short)"),
    ):
        gg = g[n]
        g1f = [k for k, v in gg["g1"].items() if not v]
        g2f = (
            [k for k, v in gg["g2_base"].items() if not v]
            + [f"stress:{k}" for k, v in gg["g2_stress"].items() if not v]
            + [f"bull {y}" for y, v in gg["bull"].items() if not v]
            + ([] if gg["plateau"] else ["plateau"])
        )
        gate_rows.append({
            "Candidate": lab,
            "G1 / G2": f"{R.yn(gg['G1'])} / {R.yn(gg['G2'])}",
            "Evidence": f"G1 failed: {', '.join(g1f) or 'none'}; G2 failed: {', '.join(g2f) or 'none'}",
        })
    gate_rows.append({
        "Candidate": f"G3 one-shot 2024-2026 (frozen: {', '.join(fz['chosen'])})",
        "G1 / G2": R.yn(g3["pass"]),
        "Evidence": (
            f"2024-2026: Sharpe {hl['2024-2026']['sharpe']:.2f} vs {cv['2024-2026']['sharpe']:.2f}, "
            f"CAGR {hl['2024-2026']['cagr']:.2f}% vs {cv['2024-2026']['cagr']:.2f}%, "
            f"MaxDD {hl['2024-2026']['maxdd']:.2f}% vs {cv['2024-2026']['maxdd']:.2f}%; "
            f"2019-2026: Sharpe {hl['2019-2026']['sharpe']:.2f} vs {cv['2019-2026']['sharpe']:.2f}, "
            f"P&L {R.usd(hl['2019-2026']['pnl'])} vs {R.usd(cv['2019-2026']['pnl'])}"
        ),
    })
    A(R.tbl(pd.DataFrame(gate_rows)))
    A("")

    # ---------------------------------------------------------------- 2. Regime diagnostics
    A("## 2. Causal Bull / Bear / Chop Market Regime Diagnostics")
    A("")
    A("Causal state at session `t` close (`regime_close` / `sub_regime_close`), shifted by 1 session (`regime` / "
      "`sub_regime`) for next-open overlay execution:")
    A("- `BEAR`: `SPY < SMA(50)` AND `SMA(50) < SMA(50)[t-10]` AND `stock_breadth <= 45%` AND `VIX >= 18`")
    A("  - `BEAR_ACTIVE`: `BEAR` and `VIX > SMA(10)` (vol expanding)")
    A("  - `BEAR_RECOVERY`: `BEAR` and `VIX <= SMA(10)` (vol receding / V-rebound window)")
    A("- `BULL`: not `BEAR`, `SPY > SMA(50)`, `stock_breadth >= 50%`, `Choppiness(14) < 55`")
    A("- `CHOP`: all remaining sessions")
    A("")
    for label, rdf, ydf, ldf in (
        ("2019-2023 (Design Lock)", reg_d, reg_yd, long_d),
        ("2024-2026 (Holdout)", reg_h, reg_yh, long_h),
    ):
        A(f"### {label}")
        A("")
        rrows = []
        for r in rdf.to_dict("records"):
            rrows.append({
                "Sub-regime": r["sub_regime"],
                "Days": int(r["days"]),
                "Share": f"{r['share_pct']:.1f}%",
                "VIX med": R.f2(r["vix_med"], 1),
                "Breadth med": f"{r['breadth_med_pct']:.0f}%",
                "SPY 1d": R.pct(r["spy_1d_pct"], 2),
                "SPY 5d": R.pct(r["spy_5d_pct"], 2),
                "SPY 10d": R.pct(r["spy_10d_pct"], 2),
                "SPY 20d": R.pct(r["spy_20d_pct"], 2),
            })
        A(R.tbl(pd.DataFrame(rrows)))
        A("")
        A("Days per calendar year:")
        A("")
        A(R.tbl(ydf))
        A("")
        A("L0 long trades by sleeve x sub-regime:")
        A("")
        lrows = [{
            "Sleeve": r["sleeve"],
            "Sub-regime": r["sub_regime"],
            "n": int(r["n"]),
            "Mean R": R.f2(r["mean_R"], 3, True),
            "Total R": R.f2(r["total_R"], 2, True),
            "Win %": f"{r['win_pct']:.1f}%",
        } for r in ldf.to_dict("records")]
        A(R.tbl(pd.DataFrame(lrows)))
        A("")

    # ---------------------------------------------------------------- 3. Discovery
    A("## 3. Pre-registered Discovery (2019-2023, bars truncated at 2023-12-29)")
    A("")
    base = fz["base_L0"]
    drows = []
    for w in ("2019-2023", "2019-20", "2021-23"):
        b = base[w]
        drows.append({
            "Book": "L0 (confluence_v1)",
            "Window": w,
            "CAGR": R.pct(b["cagr"]),
            "MaxDD": R.pct(b["maxdd"]),
            "MaxDD $": R.usd(b["maxdd_usd"]),
            "Sharpe": R.f2(b["sharpe"]),
            "Sortino": R.f2(b["sortino"]),
            "Calmar": R.f2(b["calmar"]),
            "P&L": R.usd(b["pnl"]),
            "Short P&L": R.usd(0.0),
            "Borrow": R.usd(0.0, False),
        })
    for r in dport.to_dict("records"):
        if ":" in r["book"] or r["book"].startswith("L1") or r["book"] == "L0+selected":
            continue
        drows.append({
            "Book": r["book"],
            "Window": r["window"],
            "CAGR": R.pct(r["cagr"]),
            "MaxDD": R.pct(r["maxdd"]),
            "MaxDD $": R.usd(r["maxdd_usd"]),
            "Sharpe": R.f2(r["sharpe"]),
            "Sortino": R.f2(r["sortino"]),
            "Calmar": R.f2(r["calmar"]),
            "P&L": R.usd(r["pnl"]),
            "Short P&L": R.usd(r["short_pnl"]),
            "Borrow": R.usd(r["borrow_usd"], False),
        })
    A(R.tbl(pd.DataFrame(drows)))
    A("")

    A(f"**Selection & L1 check.** Frozen choice: **{', '.join(fz['chosen'])}**, status `{fz['status']}`, "
      f"long caps: `{'L1' if fz['L1']['adopt_L1'] else 'L0'}` (L1+sel Sharpe {fz['L1']['L1_plus_selected']['sharpe']:.2f} "
      f"vs L0+sel {fz['L1']['L0_plus_selected']['sharpe']:.2f}, P&L {R.usd(fz['L1']['L1_plus_selected']['pnl'])} vs "
      f"{R.usd(fz['L1']['L0_plus_selected']['pnl'])}).")
    A("")
    nbrows = []
    for n, gg in g.items():
        for nb, v in gg["neighbours"].items():
            nbrows.append({
                "Candidate": n,
                "Neighbour": nb,
                "CAGR": R.pct(v["cagr"]),
                "MaxDD": R.pct(v["maxdd"]),
                "Sharpe": R.f2(v["sharpe"]),
                "Calmar": R.f2(v["calmar"]),
                "P&L": R.usd(v["pnl"]),
                "Beats L0": "yes" if v["beats"] else "no",
            })
    A("**Neighbour plateau (2019-2023):**")
    A("")
    A(R.tbl(pd.DataFrame(nbrows)))
    A("")

    # ---------------------------------------------------------------- 4. Standalone diagnostics
    A("## 4. Standalone Diagnostics (Overlays, Timing Nulls & R4 Short Signals)")
    A("")
    ov_rows = []
    for n in ("R1_bear_overlay", "R2_active_bear_overlay", "R3_active_bear_beta_hedge", "R5_dynamic_regime_router"):
        dd = g[n]["diag"]
        dh = hd["diagnostics"][n]
        for wlab, d in (("2019-2023 (design)", dd), ("2024-2026 (holdout)", dh)):
            tn = d["timing_null"]
            ov_rows.append({
                "Candidate": n,
                "Window": wlab,
                "Hedged days": d["hedged_days"],
                "Episodes": d["episodes"],
                "Overlay P&L": R.usd(d["overlay_pnl"]),
                "Cost / Borrow": f"{R.usd(d['overlay_cost'], False)} / {R.usd(d['overlay_borrow'], False)}",
                "Mean h": R.f2(d["mean_h_all_days"], 3),
                "Const-h Null (Sh / Cal / P&L)": f"{tn['sharpe']:.2f} / {tn['calmar']:.2f} / {R.usd(tn['pnl'])}",
            })
    A(R.tbl(pd.DataFrame(ov_rows)))
    A("")
    A("**R4 BEAR_ACTIVE weak-ETF breakdown short** (matched `k >= 20` random ETF shorts):")
    A("")
    r4rows = []
    for df in (r4d, r4h):
        for r in df.to_dict("records"):
            if not r.get("n"):
                continue
            r4rows.append({
                "Window": r["window"],
                "n": int(r["n"]),
                "Win %": f"{r['win_pct']:.0f}%",
                "Mean R (t)": f"{r['mean_R']:+.3f} ({r['mean_R_t']:+.1f})",
                "R @20+100": R.f2(r["mean_R_stress"], 3, True),
                "Random R": R.f2(r["base_R"], 3, True),
                "Lift (t)": f"{r['lift_R']:+.3f} ({r['lift_t']:+.2f})",
                "SPY-hedged h5/10/20": f"{r['exspy_5']:+.2f}% / {r['exspy_10']:+.2f}% / {r['exspy_20']:+.2f}%",
                "Exits": r["exit_mix"],
            })
    A(R.tbl(pd.DataFrame(r4rows)))
    A("")

    if (RES / "r5_pairs_design.csv").is_file() or (RES / "r5_pairs_holdout.csv").is_file():
        A("**R5 selective `panic_hammer` pair-hedging breakdown:**")
        A("")
        r5parts = []
        for wlab, fn in (("2019-2023", RES / "r5_pairs_design.csv"), ("2024-2026", RES / "r5_pairs_holdout.csv")):
            if fn.is_file():
                df = pd.read_csv(fn)
                if len(df):
                    df.insert(0, "Window", wlab)
                    r5parts.append(df)
        if r5parts:
            A(R.tbl(pd.concat(r5parts, ignore_index=True)))
            A("")

    # ---------------------------------------------------------------- 5. Side-by-side comparison
    A("## 5. Side-by-Side Comparison (`confluence_v1 LO` vs `trident_v2_ls H1` vs `v2 Regime L+S`)")
    A("")
    for w in ("2019-2023", "2024-2026", "2021-2026", "2019-2026"):
        A(f"### {w}")
        A("")
        cols = {}
        for label, bkey in (
            ("v1 confluence_v1 LO", "v1 confluence_v1 (L0)"),
            ("v2 H1 L+S (trident_v2_ls)", "v2 H1 L+S (trident_v2_ls)"),
            ("v2 Regime L+S (frozen)", "v2 Regime L+S (frozen)"),
        ):
            m = tab[(tab["book"] == bkey) & (tab["window"] == w)].iloc[0].to_dict()
            if bkey == "v2 Regime L+S (frozen)":
                m["short_R_total"] = m.get("short_R", 0.0) + hedge_R.get(w, 0.0)
            cols[label] = m
        A(R.tbl(R.metric_block(cols)))
        A("")

    A("Sleeve attribution of the frozen Regime L+S book:")
    A("")
    arows = [{
        "Window": r["window"],
        "Unit": r["unit"],
        "Trades": int(r["trades"]),
        "Total R": R.f2(r["total_R"], 1, True),
        "Net P&L": R.usd(r["pnl_net"]),
        "Borrow": R.usd(r["borrow_usd"], False),
    } for r in att.to_dict("records")]
    A(R.tbl(pd.DataFrame(arows)))
    A("")

    A("Crash / stress episodes (one continuous 2019-2026 run):")
    A("")
    eprows = []
    for lab, (a, b) in eps_defs.items():
        row = {"Episode": lab}
        for bname in ("LO", "H1", "Regime"):
            d = ep_curves[bname]
            seg = d[(d.index >= pd.Timestamp(a)) & (d.index <= pd.Timestamp(b))]
            prev = d[d.index < pd.Timestamp(a)]
            path = pd.concat([pd.Series([prev.iloc[-1]]), seg.reset_index(drop=True)], ignore_index=True)
            row[f"{bname} ret"] = R.pct(100.0 * (seg.iloc[-1] / prev.iloc[-1] - 1.0))
            row[f"{bname} MaxDD"] = R.pct(100.0 * float((path / path.cummax() - 1.0).min()))
        eprows.append(row)
    A(R.tbl(pd.DataFrame(eprows)))
    A("")

    # ---------------------------------------------------------------- 6. Years & Stress
    A("## 6. Calendar Years 2019-2026 & Cost/Borrow Stress Matrix")
    A("")
    yrows = []
    for y in sorted(yrs["year"].unique()):
        a = yrs[(yrs["book"] == "v1 confluence_v1 (L0)") & (yrs["year"] == y)].iloc[0]
        b = yrs[(yrs["book"] == "v2 Regime L+S (frozen)") & (yrs["year"] == y)].iloc[0]
        yrows.append({
            "Year": int(y),
            "LO ret": R.pct(a["ret_pct"]),
            "LO MaxDD": R.pct(a["maxdd_pct"]),
            "LO Sharpe": R.f2(a["sharpe"]),
            "Regime ret": R.pct(b["ret_pct"]),
            "Regime MaxDD": R.pct(b["maxdd_pct"]),
            "Regime Sharpe": R.f2(b["sharpe"]),
            "Regime L P&L": R.usd(b["long_pnl"]),
            "Regime S P&L": R.usd(b["short_pnl"]),
            "Delta": R.pct(b["ret_pct"] - a["ret_pct"]),
        })
    A(R.tbl(pd.DataFrame(yrows)))
    A("")

    srows = []
    for w in ("2019-2023", "2024-2026", "2021-2026", "2019-2026"):
        for rt in (10.0, 20.0, 30.0):
            for bo in (100.0, 300.0):
                r = {"Window": w, "RT bps": int(rt), "Borrow bps/yr": int(bo)}
                for book, lab in (("v1 confluence_v1 (L0)", "confluence_v1 LO"), ("v2 Regime L+S (frozen)", "v2 Regime L+S")):
                    s = st[(st["book"] == book) & (st["window"] == w) & (st["rt_bps"] == rt) & (st["borrow_bps"] == bo)].iloc[0]
                    r[lab] = f"{R.usd(s['pnl'])} / {s['sharpe']:.2f} / {s['maxdd']:.1f}%"
                srows.append(r)
    A(R.tbl(pd.DataFrame(srows)))
    A("")

    # ---------------------------------------------------------------- 7. Summary of all 5 candidates across all windows
    A("## 7. All 5 Regime Candidates Across Design and Holdout")
    A("")
    allrows = []
    for n in CANDIDATES:
        d_ = next(r for r in dport.to_dict("records") if r["book"] == f"L0+{n}" and r["window"] == "2019-2023")
        p_ = {r["window"]: r for r in post[post["book"] == f"L0+{n}"].to_dict("records")}
        allrows.append({
            "Candidate": n,
            "2019-2023 Sh / Cal / DD / P&L": f"{d_['sharpe']:.2f} / {d_['calmar']:.2f} / {d_['maxdd']:.1f}% / {R.usd(d_['pnl'])}",
            "2024-2026 Sh / Cal / DD / P&L": f"{p_['2024-2026']['sharpe']:.2f} / {p_['2024-2026']['calmar']:.2f} / {p_['2024-2026']['maxdd']:.1f}% / {R.usd(p_['2024-2026']['pnl'])}",
            "2019-2026 Sh / Cal / DD / P&L": f"{p_['2019-2026']['sharpe']:.2f} / {p_['2019-2026']['calmar']:.2f} / {p_['2019-2026']['maxdd']:.1f}% / {R.usd(p_['2019-2026']['pnl'])}",
        })
    allrows.append({
        "Candidate": "L0 (confluence_v1 LO)",
        "2019-2023 Sh / Cal / DD / P&L": f"{base['2019-2023']['sharpe']:.2f} / {base['2019-2023']['calmar']:.2f} / {base['2019-2023']['maxdd']:.1f}% / {R.usd(base['2019-2023']['pnl'])}",
        "2024-2026 Sh / Cal / DD / P&L": f"{cv['2024-2026']['sharpe']:.2f} / {cv['2024-2026']['calmar']:.2f} / {cv['2024-2026']['maxdd']:.1f}% / {R.usd(cv['2024-2026']['pnl'])}",
        "2019-2026 Sh / Cal / DD / P&L": f"{cv['2019-2026']['sharpe']:.2f} / {cv['2019-2026']['calmar']:.2f} / {cv['2019-2026']['maxdd']:.1f}% / {R.usd(cv['2019-2026']['pnl'])}",
    })
    A(R.tbl(pd.DataFrame(allrows)))
    A("")
    A("## 8. Reproduction")
    A("")
    A("```")
    A("python main.py --offline --profile trident_v2_regime_ls --start 2019-01-02 --cost-stress")
    A("python research/v2_regime_lab.py --sections prereg")
    A("python research/v2_regime_lab.py --sections discovery")
    A("python research/v2_regime_lab.py --sections holdout")
    A("python research/v2_regime_lab.py --sections report")
    A("```")
    REPORT.write_text("\n".join(Lines) + "\n")
    C.log(f"report written: {REPORT}")


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="+", required=True,
                    choices=["prereg", "discovery", "holdout", "report", "all"])
    a = ap.parse_args(argv)
    secs = ["prereg", "discovery", "holdout", "report"] if "all" in a.sections else a.sections
    for s in secs:
        C.log(f"=== section {s} ===")
        if s == "report":
            write_report()
        else:
            globals()[f"section_{s}"]()
    return 0


if __name__ == "__main__":
    sys.exit(cli())
