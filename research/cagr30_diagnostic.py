"""
Project Trident - forensic diagnostics + 30% CAGR feasibility (research only; ACTIVE_PROFILE is not touched).

    python research/cagr30_diagnostic.py                 # every section, then outputs/research/cagr30_feasibility.md
    python research/cagr30_diagnostic.py --section ablation filters horizon
    python research/cagr30_diagnostic.py --report-only   # rebuild the markdown from outputs/research/cagr30/*.json

Sections
    ablation     2^3 factorial (hold 5/15d x ML on/off x sector caps off/on) with exact Shapley attribution of the
                 refined -> refined_swing_v2 change on PnL / Sharpe / MaxDD / win% / lift_R, plus margin / leverage
                 effects, the paired 5d -> 15d exit transition on IDENTICAL entries, and the R1 grid's
                 design-vs-holdout rank stability with a Deflated Sharpe Ratio for the design pick.
    filters      base (z <= -2 dips) vs each _REFINED_SCANNER cutoff, design vs holdout, Phase 1 only (no NLP / ML),
                 independent candidate labels, matched random entries -> overfit-vs-regime decomposition.
    horizon      forward open-to-open excess return vs SPY and vs the stock's sector ETF (raw and beta-adjusted) at
                 +1 / +3 / +5 / +10 / +15 / +20 sessions for refined, base and matched random entries.
    leverage     risk_pct / leverage-cap sweep with margin at TB3MS + 1.5%, Kelly / half-Kelly from realised daily
                 returns, block-bootstrap probabilities of 30% / 50% drawdowns.
    feasibility  the 30% CAGR equation: minimum Sharpe per MaxDD budget (Monte Carlo) -> trade count / mean_R / cost
                 ceilings, against what this architecture measures.
    pathA        SPY overlay (portable alpha), SPY-core rotation, dual sleeve (Sleeve 1 + Sleeve 2 capitulation_etf)
                 + T-bill; alpha / beta regression; calendar-2022 drawdown.
    pathB        pre-registered alternative signals on the cached data (strength continuation, 12-1 momentum, gap
                 drift / PEAD proxy, positive-news dips, MR + momentum blend, short-hold turnover vs cost).
    pathC        universe-breadth arithmetic (fundamental law, effective N) and the data inventory.

Discipline: every rule / specification below is fixed before its numbers are read; holdout (>= 2024-01-01) numbers
are reported for diagnosis only and are never used to choose anything.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import logging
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
import main as trident  # noqa: E402
from backtest.portfolio_sim import (PortfolioSimParams, equity_metrics, simulate_portfolio,  # noqa: E402
                                    tbill_apy_for)
from backtest.triple_barrier_engine import (LABELLED_EXITS, SLOT_STRIDE, BarrierParams, CostParams,  # noqa: E402
                                            PortfolioParams, evaluate_events, prepare_path)
from data.alpaca_loader import AlpacaLoader  # noqa: E402
from research.swing_v2_lab import (DESIGN_WINDOW, FULL_WINDOW, HOLDOUT_WINDOW, Config, baseline_lift,  # noqa: E402
                                   build_state, label_events, simulate)

OUT = ROOT / "outputs" / "research"
RES = OUT / "cagr30"
REPORT = OUT / "cagr30_feasibility.md"
WINDOWS = {"design": DESIGN_WINDOW, "holdout": HOLDOUT_WINDOW, "full": FULL_WINDOW}
TZ = "America/New_York"
SIM = PortfolioSimParams()                                      # 1%/R, no idle yield, no leverage cap
CAPS = PortfolioParams(max_concurrent_positions=8, max_per_sector=1, priority_col="ou_score", priority_ascending=True)
HORIZONS = (1, 3, 5, 10, 15, 20)
logging.disable(logging.WARNING)


# --------------------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------------------
def week_of(ts) -> np.ndarray:
    return pd.to_datetime(pd.Series(ts), utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.to_period("W").astype(str).to_numpy()


def month_of(ts) -> np.ndarray:
    return pd.to_datetime(pd.Series(ts), utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.to_period("M").astype(str).to_numpy()


def cluster_mean_se(x, groups) -> Tuple[float, float, int]:
    """Mean and CR1 cluster-robust SE of the mean."""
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


def period_of(sess) -> np.ndarray:
    return np.where(pd.to_datetime(pd.Series(sess)).to_numpy() <= np.datetime64(config.DESIGN_END), "design", "holdout")


def save(name: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RES / f"{name}.csv", index=False)
    else:
        (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load(name: str):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def sim_metrics(st, ev, period: str, sim: PortfolioSimParams = SIM, extra_paths=None) -> dict:
    sub = ev if period == "full" else ev[ev["period"] == period]
    tk = sub[sub["taken"].astype(bool) & sub["exit_reason"].isin(LABELLED_EXITS)]
    paths = st["paths"] if extra_paths is None else {**st["paths"], **extra_paths}
    res = simulate_portfolio(tk, paths, st["spy_path"], sim, ev.attrs.get("costs", config.COSTS),
                             start=WINDOWS[period][0], end=WINDOWS[period][1])
    m = equity_metrics(res.daily_equity, res.equity, start_capital=sim.initial_capital)
    t = res.trades[~res.trades["skipped"]]
    mult = t["size_mult"].astype(float) if (sim.use_size_mult and "size_mult" in t) else 1.0
    r = t["net_R"].astype(float) * mult
    usd = t["pnl_usd"]
    return {"n": int(len(t)), "total_R": float(r.sum()), "mean_R": float(r.mean()) if len(r) else np.nan,
            "win%": 100 * float((usd > 0).mean()) if len(usd) else np.nan,
            "pf": float(usd[usd > 0].sum() / -usd[usd < 0].sum()) if (usd < 0).any() else np.inf,
            "pnl_usd": m["pnl_usd"], "ret%": m["total_return_pct"], "cagr%": m["cagr_pct"], "maxdd%": m["max_dd_pct"],
            "calmar": m["calmar"], "sharpe": m["sharpe"], "avg_lev": float(res.gross_lev.mean()),
            "margin_usd": float(-min(res.interest, 0.0)) if sim.idle == "none" else float("nan"),
            "interest_usd": float(res.interest), "flat%": 100 * float((res.n_open == 0).mean()),
            "_daily": res.daily_equity, "_res": res}


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def etf_paths(timeframe: str = "1H") -> Dict[str, object]:
    loader = AlpacaLoader(None, None, cache_dir=config.DATA_CACHE_DIR, offline=True, feed=config.DATA_FEED,
                          adjustment=config.DATA_ADJUSTMENT, intraday_minutes=config.INTRADAY_FETCH_MINUTES)
    start = (pd.Timestamp(config.START_DATE) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    bars = loader.get_universe(config.SECTOR_ETFS + [config.MARKET_BENCHMARK], timeframe, start, config.END_DATE)
    return {k: prepare_path(v, timeframe) for k, v in bars.items()}


def daily_bars(symbols, start="2018-10-01") -> Dict[str, pd.DataFrame]:
    loader = AlpacaLoader(None, None, cache_dir=config.DATA_CACHE_DIR, offline=True, feed=config.DATA_FEED,
                          adjustment=config.DATA_ADJUSTMENT, intraday_minutes=config.INTRADAY_FETCH_MINUTES)
    return loader.get_universe(list(symbols), "1D", start, config.END_DATE)


def states():
    ref = build_state()                                                    # refined scanner + Phase 2 annotations
    base = build_state(profile="base", scanner_overrides={"directions": ("long",)}, use_llm=False,
                       state_file=OUT / "state_base_long.pkl")
    return ref, base


# --------------------------------------------------------------------------------------
# 1.1 ablation attribution
# --------------------------------------------------------------------------------------
FACTORS = ("hold_15d", "ml_off", "caps_on")


def ablation_cell(st, changes: frozenset, cost_on_fill=False) -> Tuple[Config, pd.DataFrame]:
    bp = BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=15 if "hold_15d" in changes else 5)
    cfg = Config("+".join(sorted(changes)) or "refined", bp, portfolio=CAPS if "caps_on" in changes else PortfolioParams(),
                 use_ml="ml_off" not in changes, exit_cost_on_fill=cost_on_fill)
    return cfg, label_events(st, cfg, design_only_ml=False)


def shapley(values: Dict[frozenset, float], factors=FACTORS) -> Dict[str, float]:
    n = len(factors)
    out = {}
    for f in factors:
        phi = 0.0
        others = [x for x in factors if x != f]
        for k in range(n):
            for S in itertools.combinations(others, k):
                S = frozenset(S)
                w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
                phi += w * (values[S | {f}] - values[S])
        out[f] = phi
    return out


def section_ablation(ref):
    t0 = time.time()
    rows, vals = [], {}
    cells = [frozenset(c) for k in range(4) for c in itertools.combinations(FACTORS, k)]
    for ch in cells:
        cfg, ev = ablation_cell(ref, ch)
        for per in ("design", "holdout", "full"):
            m = sim_metrics(ref, ev, per)
            lift = baseline_lift(ref, ev, cfg, per) if per != "full" else {}
            row = {"cell": cfg.name, "period": per, **strip(m), "lift_R": lift.get("lift_R", np.nan),
                   "base_mean_R": lift.get("base_mean_R", np.nan)}
            rows.append(row)
            vals[(ch, per)] = row
    # the exact swing_v2 profile (cost on each fill) and its leverage-cap / T-bill siblings
    cfg, ev = ablation_cell(ref, frozenset(FACTORS), cost_on_fill=True)
    v2_extra = []
    for per in ("design", "holdout", "full"):
        for label, sim in (("v2 exact, no cap", SIM), ("v2 exact, 2x cap", dataclasses.replace(SIM, max_gross_leverage=2.0)),
                           ("v2 exact, 2x cap + tbill", dataclasses.replace(SIM, max_gross_leverage=2.0, idle="tbill"))):
            m = sim_metrics(ref, ev, per, sim)
            v2_extra.append({"variant": label, "period": per, **strip(m)})
    # main.py's k=3 baseline has a standard error of ~0.045 R (3 x ~170 draws); re-measure lift against a large
    # matched baseline (60 random entries per symbol x period cell, same geometry), noise ~0.01-0.015 R
    cand = ref["cands"].copy()
    big = {v: matched_random_means(ref, cand, BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=v))
           for v in (5, 15)}
    for ch in cells:
        cfg, ev = ablation_cell(ref, ch)
        v = cfg.barriers.vertical_days
        for per in ("design", "holdout"):
            tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS) & (ev["period"] == per)].copy()
            tk["net_R"] = tk["net_R"].astype(float) * tk["size_mult"].astype(float)
            lift, rb = matched_lift(tk, big[v])
            vals[(ch, per)]["lift_R_k3"] = vals[(ch, per)]["lift_R"]
            vals[(ch, per)]["lift_R"], vals[(ch, per)]["base_mean_R"] = lift, rb
            for r_ in rows:
                if r_["cell"] == cfg.name and r_["period"] == per:
                    r_.update(lift_R=lift, base_mean_R=rb, lift_R_k3=vals[(ch, per)]["lift_R_k3"])
    table = pd.DataFrame(rows)
    metrics = ("pnl_usd", "sharpe", "maxdd%", "win%", "lift_R", "mean_R", "avg_lev", "margin_usd")
    shap = []
    for per in ("design", "holdout"):
        for met in metrics:
            v = {ch: vals[(ch, per)][met] for ch in cells}
            phi = shapley(v)
            shap.append({"period": per, "metric": met, "refined": v[frozenset()], "swing_v2_cell": v[frozenset(FACTORS)],
                         "total_change": v[frozenset(FACTORS)] - v[frozenset()], **{f"phi_{k}": x for k, x in phi.items()}})
    shap = pd.DataFrame(shap)

    # paired 5d -> 15d on IDENTICAL entries (every labelled refined candidate, independent labels)
    c = ref["cands"].copy()
    c["p_confirm"], c["ml_confirmed"], c["size_mult"] = 1.0, True, 1.0
    l5 = evaluate_events(c, ref["paths"], BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=5), config.COSTS)
    l15 = evaluate_events(c, ref["paths"], BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=15), config.COSTS)
    pair = pd.DataFrame({"period": l5["period"], "exit5": l5["exit_reason"], "exit15": l15["exit_reason"],
                         "R5": l5["net_R"], "R15": l15["net_R"], "win5": l5["net_R"] > 0, "win15": l15["net_R"] > 0,
                         "mfe15": l15["mfe_atr"], "mae15": l15["mae_atr"]})
    pair = pair[pair["exit5"].isin(LABELLED_EXITS) & pair["exit15"].isin(LABELLED_EXITS)]
    trans = (pair.groupby(["period", "exit5", "exit15"]).agg(n=("R5", "size"), R5=("R5", "mean"), R15=("R15", "mean"))
             .reset_index())
    win = pair.groupby("period").agg(n=("R5", "size"), win5=("win5", "mean"), win15=("win15", "mean"),
                                     R5=("R5", "mean"), R15=("R15", "mean"),
                                     tp15=("exit15", lambda s: (s == "tp").mean()),
                                     sl15=("exit15", lambda s: (s == "sl").mean())).reset_index()
    vert = pair[pair["exit5"] == "vertical"].groupby("period").agg(
        n_vertical5=("R5", "size"), R5_at_vertical=("R5", "mean"), share_pos_at_5d=("win5", "mean"),
        R15_same_trades=("R15", "mean"), win15_same_trades=("win15", "mean")).reset_index()
    # the same paired comparison for matched random entries (does the market or the signal change?)
    rnd = random_entries(ref, ref["cands"], k=3, seed=7)
    r5 = evaluate_events(rnd, ref["paths"], BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=5), config.COSTS)
    r15 = evaluate_events(rnd, ref["paths"], BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=15), config.COSTS)
    ok = r5["exit_reason"].isin(LABELLED_EXITS) & r15["exit_reason"].isin(LABELLED_EXITS)
    rwin = pd.DataFrame({"period": r5["period"][ok], "win5": (r5["net_R"] > 0)[ok], "win15": (r15["net_R"] > 0)[ok],
                         "R5": r5["net_R"][ok], "R15": r15["net_R"][ok]}).groupby("period").mean().reset_index()

    # R1 grid: design vs holdout rank stability + deflated Sharpe of the design pick
    grid = r1_grid_both_periods(ref)
    rho = grid[["sharpe_design", "sharpe_holdout"]].corr(method="spearman").iloc[0, 1]
    pick = grid.loc[(grid.sl == 1.25) & (grid.tp == 2.0) & (grid.v == 15)].iloc[0]
    dsr = deflated_sharpe(grid, pick)
    yearly = yearly_sharpe(ref, [5, 15])
    out = {"table": table, "shapley": shap, "v2_extra": pd.DataFrame(v2_extra), "transition": trans,
           "win_paired": win, "vertical_trades": vert, "random_paired": rwin, "r1_grid": grid, "yearly": yearly,
           "meta": {"r1_spearman_design_vs_holdout": float(rho), "dsr": dsr,
                    "pick_holdout_rank": int((grid["sharpe_holdout"] > pick["sharpe_holdout"]).sum() + 1),
                    "pick_design_rank": int((grid["sharpe_design"] > pick["sharpe_design"]).sum() + 1),
                    "seconds": round(time.time() - t0, 1)}}
    for k, v in out.items():
        save(f"ablation_{k}", v)
    return out


def r1_grid_both_periods(st) -> pd.DataFrame:
    rows = []
    for sl, tp, v in itertools.product([1.25, 1.5, 2.0, 2.5], [2.0, 2.5, 3.0], [5, 10, 15, 20]):
        cfg = Config(f"{sl}/{tp}/{v}", BarrierParams(sl_atr_mult=sl, tp_atr_mult=tp, vertical_days=v))
        ev = label_events(st, cfg)
        row = {"sl": sl, "tp": tp, "v": v}
        for per in ("design", "holdout"):
            m = sim_metrics(st, ev, per)
            row[f"sharpe_{per}"] = m["sharpe"]
            row[f"ret%_{per}"] = m["ret%"]
            d = m["_daily"].pct_change().dropna()
            row[f"_d_{per}"] = d
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def deflated_sharpe(grid: pd.DataFrame, pick) -> dict:
    """Bailey & Lopez de Prado (2014) deflated Sharpe ratio of the design pick among the grid's trials."""
    from scipy.stats import norm
    srs = np.array([d.mean() / d.std(ddof=1) for d in grid["_d_design"]])          # daily, non-annualised
    d = pick["_d_design"]
    sr = d.mean() / d.std(ddof=1)
    T = len(d)
    skew = float(((d - d.mean()) ** 3).mean() / d.std(ddof=0) ** 3)
    kurt = float(((d - d.mean()) ** 4).mean() / d.std(ddof=0) ** 4)
    N = len(srs)
    g = 0.5772156649
    sr0 = math.sqrt(srs.var(ddof=1)) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * math.e)))
    z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    psr0 = (sr) * math.sqrt(T - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return {"trials": N, "sr_daily": float(sr), "sr_annual": float(sr * math.sqrt(252)),
            "sr0_daily_expected_max_of_noise": float(sr0), "sr0_annual": float(sr0 * math.sqrt(252)),
            "dsr_probability": float(norm.cdf(z)), "psr_vs_zero": float(norm.cdf(psr0)), "T_days": T,
            "skew": skew, "kurtosis": kurt}


def yearly_sharpe(st, holds) -> pd.DataFrame:
    rows = []
    for v in holds:
        cfg = Config(f"v{v}", BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=v))
        ev = label_events(st, cfg)
        m = sim_metrics(st, ev, "full")
        d = m["_daily"]
        r = d.pct_change().dropna()
        tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)]
        yr_tk = pd.to_datetime(tk["entry_ts"], utc=True).dt.year
        for y, g in r.groupby(pd.DatetimeIndex(r.index).year):
            t = tk[yr_tk == y]
            rows.append({"hold": v, "year": int(y), "sharpe": float(g.mean() / g.std(ddof=1) * math.sqrt(252)),
                         "ret%": 100 * float((1 + g).prod() - 1), "trades": int(len(t)),
                         "mean_R": float(t["net_R"].mean()), "win%": 100 * float((t["net_R"] > 0).mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# random entries (matched by symbol x period, drawn from the scanner's tradeable pool)
# --------------------------------------------------------------------------------------
def _draw(st, sym: str, per: str, size: int, rng) -> Optional[pd.DataFrame]:
    """`size` random tradeable signal bars of `sym` in `per` (entry at the next bar, same geometry inputs)."""
    f, m = st["features"].get(sym), st["eligible"].get(sym)
    if f is None or m is None or size <= 0:
        return None
    nxt_s, nxt_k = f["session"].shift(-1), f["slot"].shift(-1)
    sel = m & nxt_s.notna() & (pd.Series(period_of(f["session"]), index=f.index) == per)
    pool = np.flatnonzero(sel.to_numpy())
    if pool.size == 0:
        return None
    draw = rng.choice(pool, size=int(size), replace=pool.size < size)
    sub = f.iloc[draw]
    return pd.DataFrame({
        "symbol": sym, "direction": 1, "period": per, "signal_ts": sub.index,
        "signal_session": sub["session"].to_numpy(), "entry_session": nxt_s.iloc[draw].to_numpy(),
        "entry_slot": nxt_k.iloc[draw].astype(int).to_numpy(), "atr_at_signal": sub["atr"].to_numpy(),
        "beta": sub["beta"].to_numpy(), "sector_etf": config.sector_etf_for(sym),
        "swing_high_20": sub["swing_high_20"].to_numpy(), "swing_low_20": sub["swing_low_20"].to_numpy()})


def random_entries(st, events: pd.DataFrame, k: int = 3, seed: int = 42) -> pd.DataFrame:
    """k random entries per event, matched by symbol x period (main.py's sample_baseline logic, long side)."""
    rng = np.random.default_rng(seed)
    ev = events.copy()
    if "period" not in ev:
        ev["period"] = period_of(ev["signal_session"])
    parts = [_draw(st, sym, per, k * n, rng) for (sym, per), n in ev.groupby(["symbol", "period"]).size().items()]
    out = pd.concat([x for x in parts if x is not None], ignore_index=True)
    out["p_confirm"], out["ml_confirmed"], out["size_mult"], out["nlp_pass"] = 1.0, True, 1.0, True
    return out


def matched_random_means(st, events: pd.DataFrame, bp: BarrierParams, cp=config.COSTS, per_cell: int = 60,
                         seed: int = 11) -> pd.Series:
    """Mean net_R of `per_cell` random entries per (symbol, period). The matched random baseline of ANY subset is the
    subset-count-weighted average of these cells: exact symbol x period matching with one labelling pass."""
    rng = np.random.default_rng(seed)
    cells = events.groupby(["symbol", "period"]).size().index
    parts = [_draw(st, sym, per, per_cell, rng) for sym, per in cells]
    big = pd.concat([x for x in parts if x is not None], ignore_index=True)
    big["p_confirm"], big["ml_confirmed"], big["size_mult"], big["nlp_pass"] = 1.0, True, 1.0, True
    lab = evaluate_events(big, st["paths"], bp, cp)
    lab = lab[lab["exit_reason"].isin(LABELLED_EXITS)]
    return lab.groupby(["symbol", "period"])["net_R"].mean()


def matched_lift(sub: pd.DataFrame, cell_means: pd.Series) -> Tuple[float, float]:
    cnt = sub.groupby(["symbol", "period"]).size()
    cm = cell_means.reindex(cnt.index)
    ok = cm.notna()
    base = float((cm[ok] * cnt[ok]).sum() / cnt[ok].sum()) if ok.any() else np.nan
    return float(sub["net_R"].mean()) - base, base


# --------------------------------------------------------------------------------------
# 1.2 entry-filter decay
# --------------------------------------------------------------------------------------
REFINED_FILTERS = {
    "z_cap 4.0": lambda e: e["zscore"].abs() <= 4.0,
    "half_life 0.5-2.0d": lambda e: e["half_life_days"].between(0.5, 2.0),
    "natr_min 1.75": lambda e: e["natr_14"] >= 1.75,
    "gap_atr <= 0.15": lambda e: e["gap_atr"] <= 0.15,
    "retracement >= 0.25": lambda e: e["range_retracement_pct"] >= 0.25,
}


def section_filters(ref, base):
    t0 = time.time()
    bp = config.BARRIERS
    c = base["cands"].copy()
    c["p_confirm"], c["ml_confirmed"], c["size_mult"] = 1.0, True, 1.0
    lab = evaluate_events(c, base["paths"], bp, config.COSTS)
    lab = lab[lab["exit_reason"].isin(LABELLED_EXITS)].reset_index(drop=True)
    masks = {k: f(lab).fillna(False).to_numpy() for k, f in REFINED_FILTERS.items()}
    all5 = np.logical_and.reduce(list(masks.values()))
    ref_keys = set(zip(ref["cands"]["symbol"], pd.to_datetime(ref["cands"]["signal_ts"], utc=True)))
    lab_keys = list(zip(lab["symbol"], pd.to_datetime(lab["signal_ts"], utc=True)))
    in_ref = np.array([k in ref_keys for k in lab_keys])
    cell = matched_random_means(base, lab, bp)
    wk = week_of(lab["entry_ts"])

    def stats(mask, label):
        out = {"variant": label}
        for per in ("design", "holdout"):
            m = mask & (lab["period"] == per).to_numpy()
            sub = lab[m]
            mu, se, n = cluster_mean_se(sub["net_R"], wk[m])
            lift, rb = matched_lift(sub, cell) if n else (np.nan, np.nan)
            out.update({f"n_{per}": n, f"mean_R_{per}": mu, f"t_{per}": mu / se if se else np.nan,
                        f"random_R_{per}": rb, f"lift_R_{per}": lift, f"win%_{per}": 100 * float((sub["net_R"] > 0).mean())})
        return out
    everything = np.ones(len(lab), bool)
    rows = [stats(everything, "base (z <= -2 cross, base filters)")]
    rows += [stats(m, f"base + {k}") for k, m in masks.items()]
    rows.append(stats(all5, "base + all five (= refined scanner)"))
    for k in masks:
        rows.append(stats(np.logical_and.reduce([v for kk, v in masks.items() if kk != k]), f"refined - {k}"))
    # complement: what the filters THREW AWAY (base candidates rejected by refined)
    rows.append(stats(~all5, "rejected by refined (base minus refined)"))
    tab = pd.DataFrame(rows)
    b, r = tab.iloc[0], tab[tab["variant"].str.startswith("base + all five")].iloc[0]
    decomp = {}
    for met in ("mean_R", "lift_R"):
        d_base = b[f"{met}_holdout"] - b[f"{met}_design"]
        prem_d, prem_h = r[f"{met}_design"] - b[f"{met}_design"], r[f"{met}_holdout"] - b[f"{met}_holdout"]
        d_ref = r[f"{met}_holdout"] - r[f"{met}_design"]
        decomp[met] = {"refined_design": r[f"{met}_design"], "refined_holdout": r[f"{met}_holdout"],
                       "base_design": b[f"{met}_design"], "base_holdout": b[f"{met}_holdout"],
                       "refined_drop": d_ref, "structural_drop_base": d_base,
                       "filter_premium_design": prem_d, "filter_premium_holdout": prem_h,
                       "filter_premium_decay": prem_h - prem_d,
                       "share_structural": d_base / d_ref if d_ref else np.nan,
                       "share_filter_overfit": (prem_h - prem_d) / d_ref if d_ref else np.nan}
    meta = {"base_long_labelled": int(len(lab)), "refined_reconstructed": int(all5.sum()),
            "refined_in_cache": int(len(ref["cands"])), "reconstruction_matches": int((all5 & in_ref).sum()),
            "seconds": round(time.time() - t0, 1)}
    out = {"table": tab, "decomposition": decomp, "meta": meta}
    for k, v in out.items():
        save(f"filters_{k}", v)
    return out


# --------------------------------------------------------------------------------------
# 1.3 alpha vs beta horizon curve
# --------------------------------------------------------------------------------------
def forward_returns(events: pd.DataFrame, paths: Dict[str, object], etfs: Dict[str, object],
                    horizons=HORIZONS) -> pd.DataFrame:
    """Open-to-open forward returns of the stock, SPY and its sector ETF from the entry bar to the same intraday
    slot h sessions later (clipped to the last bar of the data)."""
    out = {f"{w}_{h}": np.full(len(events), np.nan) for h in horizons for w in ("stk", "spy", "sec")}
    ets = {k: (pd.DatetimeIndex(pd.to_datetime(p.ts, utc=True)).asi8, p.open) for k, p in etfs.items()}

    def px_at(sym_key, t_ns):
        a, o = ets[sym_key]
        j = np.searchsorted(a, t_ns, side="left")
        j = np.clip(j, 0, len(a) - 1)
        return o[j]
    ev = events.reset_index(drop=True)
    entry_ns = np.full(len(ev), 0, dtype=np.int64)
    exits = {h: np.full(len(ev), 0, dtype=np.int64) for h in horizons}
    ok = np.zeros(len(ev), bool)
    for sym, g in ev.groupby("symbol"):
        p = paths.get(sym)
        if p is None:
            continue
        s_idx = p.sessions.get_indexer(pd.to_datetime(g["entry_session"]))
        ts_ns = pd.DatetimeIndex(pd.to_datetime(p.ts, utc=True)).asi8
        for row, s, slot in zip(g.index, s_idx, g["entry_slot"].astype(int)):
            if s < 0:
                continue
            i0 = p.index_by_key.get(int(s * SLOT_STRIDE + slot))
            if i0 is None:
                continue
            ok[row] = True
            entry_ns[row] = ts_ns[i0]
            for h in horizons:
                j = int(np.searchsorted(p.key, (s + h) * SLOT_STRIDE + slot, side="left"))
                if j >= len(p.key):
                    out[f"stk_{h}"][row] = np.nan
                    continue
                out[f"stk_{h}"][row] = p.open[j] / p.open[i0] - 1.0
                exits[h][row] = ts_ns[j]
    for h in horizons:
        m = ok & (exits[h] > 0)
        idx = np.flatnonzero(m)
        out[f"spy_{h}"][idx] = px_at("SPY", exits[h][idx]) / px_at("SPY", entry_ns[idx]) - 1.0
        for etf, g in ev.iloc[idx].groupby("sector_etf"):
            ii = g.index.to_numpy()
            out[f"sec_{h}"][ii] = px_at(etf, exits[h][ii]) / px_at(etf, entry_ns[ii]) - 1.0
    fr = pd.DataFrame(out)
    fr["entry_ts"] = pd.to_datetime(entry_ns, utc=True)
    fr["period"] = ev["period"].to_numpy()
    fr["beta"] = pd.to_numeric(ev.get("beta", pd.Series(1.0, index=ev.index)), errors="coerce").fillna(1.0).to_numpy()
    return fr[ok].reset_index(drop=True)


def horizon_table(fr: pd.DataFrame, label: str) -> List[dict]:
    rows = []
    wk, mo = week_of(fr["entry_ts"]), month_of(fr["entry_ts"])
    for per in ("design", "holdout"):
        pm = (fr["period"] == per).to_numpy()
        for h in HORIZONS:
            g = wk if h <= 5 else mo
            row = {"set": label, "period": per, "h": h}
            for name, x in (("raw", fr[f"stk_{h}"]), ("ex_spy", fr[f"stk_{h}"] - fr[f"spy_{h}"]),
                            ("ex_sector", fr[f"stk_{h}"] - fr[f"sec_{h}"]),
                            ("resid_beta_sector", fr[f"stk_{h}"] - fr["beta"] * fr[f"sec_{h}"])):
                mu, se, n = cluster_mean_se(x.to_numpy()[pm], g[pm])
                row[f"{name}_bps"] = 1e4 * mu
                row[f"{name}_t"] = mu / se if se and se > 0 else np.nan
                row["n"] = n
            rows.append(row)
    return rows


def section_horizon(ref, base):
    t0 = time.time()
    etfs = etf_paths("1H")
    sets = {"refined": ref["cands"], "base": base["cands"]}
    frs = {k: forward_returns(v, ref["paths"] if k == "refined" else base["paths"], etfs) for k, v in sets.items()}
    _, ev = ablation_cell(ref, frozenset())                     # production refined: NLP veto + ML gate, 5d
    tk = ev[ev["taken"].astype(bool) & ev["exit_reason"].isin(LABELLED_EXITS)]
    frs["refined taken (NLP + ML)"] = forward_returns(tk, ref["paths"], etfs)
    rnd = random_entries(ref, ref["cands"], k=3, seed=21)
    frs["random (matched to refined)"] = forward_returns(rnd, ref["paths"], etfs)
    rows = []
    for k, fr in frs.items():
        rows += horizon_table(fr, k)
    tab = pd.DataFrame(rows)
    # signal minus random (alpha of the SELECTION) with an independent-samples SE
    diff = []
    for per, h, name, sset in itertools.product(("design", "holdout"), HORIZONS, ("raw", "ex_spy", "ex_sector"),
                                                ("refined", "refined taken (NLP + ML)")):
        if True:
            if True:
                a = tab[(tab.set == sset) & (tab.period == per) & (tab.h == h)].iloc[0]
                b = tab[(tab.set == "random (matched to refined)") & (tab.period == per) & (tab.h == h)].iloc[0]
                se_a = abs(a[f"{name}_bps"] / a[f"{name}_t"]) if a[f"{name}_t"] else np.nan
                se_b = abs(b[f"{name}_bps"] / b[f"{name}_t"]) if b[f"{name}_t"] else np.nan
                d = a[f"{name}_bps"] - b[f"{name}_bps"]
                diff.append({"set": sset, "period": per, "h": h, "measure": name, "signal_bps": a[f"{name}_bps"],
                             "random_bps": b[f"{name}_bps"], "selection_alpha_bps": d,
                             "t": d / math.sqrt(se_a ** 2 + se_b ** 2) if np.isfinite(se_a) and np.isfinite(se_b) else np.nan})
    out = {"table": tab, "selection_alpha": pd.DataFrame(diff), "meta": {"seconds": round(time.time() - t0, 1)}}
    for k, v in out.items():
        save(f"horizon_{k}", v)
    return out


# --------------------------------------------------------------------------------------
# 2.1 leverage, Kelly, drawdown probabilities
# --------------------------------------------------------------------------------------
def block_bootstrap_dd(daily_ret: np.ndarray, horizon: int = 756, n_paths: int = 2000, block: int = 10,
                       seed: int = 0) -> dict:
    """Stationary-block bootstrap of daily returns: distribution of MaxDD and CAGR over `horizon` days."""
    r = np.asarray(daily_ret, float)
    r = r[np.isfinite(r)]
    n = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(horizon / block))
    starts = rng.integers(0, n - block, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :horizon]
    paths = np.cumprod(1 + r[idx], axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), paths], axis=1), axis=1)[:, 1:]
    dd = (paths / peak - 1).min(axis=1)
    cagr = paths[:, -1] ** (252 / horizon) - 1
    return {"p_dd_gt_20": float((dd < -0.20).mean()), "p_dd_gt_30": float((dd < -0.30).mean()),
            "p_dd_gt_50": float((dd < -0.50).mean()), "median_maxdd": float(np.median(dd)),
            "median_cagr": float(np.median(cagr)), "p05_cagr": float(np.quantile(cagr, 0.05)),
            "p_cagr_ge_30": float((cagr >= 0.30).mean())}


def kelly_stats(daily: pd.Series, rf_annual: float) -> dict:
    r = daily.pct_change().dropna()
    mu, sd = float(r.mean() * 252), float(r.std(ddof=1) * math.sqrt(252))
    ex = mu - rf_annual
    f = ex / sd ** 2 if sd > 0 else np.nan
    return {"mu_ann": mu, "vol_ann": sd, "sharpe_rf0": mu / sd if sd else np.nan, "excess_vs_tbill": ex,
            "sharpe_excess": ex / sd if sd else np.nan, "kelly_mult": f, "half_kelly_mult": max(f, 0.0) / 2,
            # a long-only book with excess <= 0 has optimal size 0 and Kelly growth 0 (shorting it is not on offer)
            "kelly_growth_excess": 0.5 * (ex / sd) ** 2 if (sd and f > 0) else 0.0}


def avg_tbill(window) -> float:
    days = pd.bdate_range(window[0][:10], window[1][:10])
    return float(np.mean([tbill_apy_for(d) for d in days]))


def design_stable_pick(ref) -> Tuple[dict, pd.DataFrame]:
    """Pre-registered: among the R1 grid (no ML / caps), the cell with the highest MINIMUM yearly design Sharpe."""
    rows = []
    for sl, tp, v in itertools.product([1.25, 1.5, 2.0, 2.5], [2.0, 2.5, 3.0], [5, 10, 15, 20]):
        cfg = Config(f"{sl}/{tp}/{v}", BarrierParams(sl_atr_mult=sl, tp_atr_mult=tp, vertical_days=v))
        ev = label_events(ref, cfg)
        r = sim_metrics(ref, ev, "design")["_daily"].pct_change().dropna()
        ys = {int(y): float(g.mean() / g.std(ddof=1) * math.sqrt(252)) for y, g in r.groupby(pd.DatetimeIndex(r.index).year)}
        rows.append({"sl": sl, "tp": tp, "v": v, **{f"sharpe_{y}": x for y, x in ys.items() if y <= 2023},
                     "min_year": min(x for y, x in ys.items() if y <= 2023)})
    df = pd.DataFrame(rows).sort_values("min_year", ascending=False)
    best = df.iloc[0]
    return {"sl": float(best.sl), "tp": float(best.tp), "v": int(best.v), "min_year_sharpe": float(best.min_year)}, df


def section_leverage(ref):
    t0 = time.time()
    pick, stab = design_stable_pick(ref)
    save("leverage_design_stable_grid", stab)
    cfgs = {
        "refined (ML, 5d)": ablation_cell(ref, frozenset()),
        "refined_swing_v2": ablation_cell(ref, frozenset(FACTORS), cost_on_fill=True),
        f"design-stable {pick['sl']}/{pick['tp']}/{pick['v']}d (no ML)": (None, label_events(ref, Config(
            "stable", BarrierParams(sl_atr_mult=pick["sl"], tp_atr_mult=pick["tp"], vertical_days=pick["v"])))),
    }
    base_rows, sweep, mc = [], [], []
    for name, (_, ev) in cfgs.items():
        for idle in ("none", "tbill"):
            if idle == "tbill" and name != "refined (ML, 5d)":
                continue
            label = name + (" + tbill" if idle == "tbill" else "")
            for per in ("design", "holdout", "full"):
                m = sim_metrics(ref, ev, per, dataclasses.replace(SIM, idle=idle))
                k = kelly_stats(m["_daily"], avg_tbill(WINDOWS[per]))
                base_rows.append({"config": label, "period": per, **{x: m[x] for x in ("total_R", "cagr%", "maxdd%",
                                  "sharpe", "calmar", "avg_lev")}, **k,
                                  "kelly_risk_pct": 100 * 0.01 * max(k["kelly_mult"], 0.0) if np.isfinite(k["kelly_mult"]) else np.nan,
                                  "kelly_gross_lev": k["kelly_mult"] * m["avg_lev"] if np.isfinite(k["kelly_mult"]) else np.nan})
        for risk, cap in itertools.product((0.005, 0.01, 0.02, 0.03, 0.05, 0.08), (None, 2.0, 4.0)):
            sim = dataclasses.replace(SIM, risk_pct=risk, max_gross_leverage=cap, idle="tbill")
            row = {"config": name, "risk_pct": 100 * risk, "lev_cap": cap or "none"}
            for per in ("design", "holdout", "full"):
                m = sim_metrics(ref, ev, per, sim)
                row.update({f"cagr%_{per}": m["cagr%"], f"maxdd%_{per}": m["maxdd%"], f"sharpe_{per}": m["sharpe"],
                            f"calmar_{per}": m["calmar"], f"avg_lev_{per}": m["avg_lev"]})
                if per != "design" and cap == 4.0 and risk in (0.01, 0.02, 0.03, 0.05, 0.08):
                    bb = block_bootstrap_dd(m["_daily"].pct_change().dropna().to_numpy(), seed=int(risk * 1000))
                    mc.append({"config": name, "resampled_period": per, "risk_pct": 100 * risk, "lev_cap": cap, **bb})
            sweep.append(row)
    out = {"base": pd.DataFrame(base_rows), "sweep": pd.DataFrame(sweep), "mc": pd.DataFrame(mc),
           "meta": {"design_stable_pick": pick, "seconds": round(time.time() - t0, 1)}}
    for k, v in out.items():
        save(f"leverage_{k}", v)
    return out


# --------------------------------------------------------------------------------------
# 2.1b the 30% CAGR feasibility equation
# --------------------------------------------------------------------------------------
def section_feasibility(ref):
    """Minimum Sharpe for a CAGR target under a MaxDD budget (GBM Monte Carlo, least-volatility root of
    CAGR = rf + S*sigma - sigma^2/2), translated into trade count / net mean_R / risk / cost ceilings."""
    t0 = time.time()
    rf, years = 0.04, 5
    rng = np.random.default_rng(3)
    n_paths, T = 4000, 252 * years
    z = rng.standard_normal((n_paths, T))
    rows = []
    for target in (0.20, 0.30):
        for S in np.round(np.arange(0.55, 3.01, 0.05), 2):
            disc = S ** 2 - 2 * (target - rf)
            if disc < 0:
                continue
            sig = S - math.sqrt(disc)
            mu = rf + S * sig
            lr = (mu - 0.5 * sig ** 2) / 252 + sig / math.sqrt(252) * z
            eq = np.exp(np.cumsum(lr, axis=1))
            peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), eq], axis=1), axis=1)[:, 1:]
            dd = (eq / peak - 1).min(axis=1)
            cagr = eq[:, -1] ** (1 / years) - 1
            rows.append({"target_cagr": target, "sharpe": S, "vol_needed": sig, "arith_return": mu,
                         "median_cagr": float(np.median(cagr)), "median_maxdd": float(np.median(dd)),
                         "p95_maxdd": float(np.quantile(dd, 0.05)),
                         **{f"p_dd_le_{c}": float((dd >= -c / 100).mean()) for c in (15, 25, 35)}})
    curve = pd.DataFrame(rows)
    need = []
    for target in (0.20, 0.30):
        cv = curve[curve["target_cagr"] == target]
        for cap in (15, 25, 35):
            for conf in (0.5, 0.8, 0.95):
                ok = cv[cv[f"p_dd_le_{cap}"] >= conf]
                need.append({"target_cagr": target, "maxdd_cap%": cap, "confidence": conf,
                             "min_sharpe": float(ok["sharpe"].min()) if len(ok) else np.nan,
                             "vol_at_min": float(ok.loc[ok["sharpe"].idxmin(), "vol_needed"]) if len(ok) else np.nan})
    need = pd.DataFrame(need)
    _, ev = ablation_cell(ref, frozenset())
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
    tk["R_sized"] = tk["net_R"].astype(float) * tk["size_mult"].astype(float)
    stop_pct = (tk["entry_price"] - tk["sl_price"]).abs() / tk["entry_price"]
    cost_R_per_bp = float((1e-4 / stop_pct).mean())
    yrs = {"design": 3.0, "holdout": (pd.Timestamp(config.END_DATE) - pd.Timestamp("2024-01-01")).days / 365.25}
    measured = {}
    for per in ("design", "holdout"):
        g = tk[tk["period"] == per]
        gross = g["R"].astype(float) * g["size_mult"].astype(float)
        measured[per] = {"trades_per_year": len(g) / yrs[per], "mean_R_net": float(g["R_sized"].mean()),
                         "mean_R_gross": float(gross.mean()), "sd_R": float(g["R_sized"].std(ddof=1)),
                         "trade_sharpe": float(g["R_sized"].mean() / g["R_sized"].std(ddof=1)),
                         "implied_annual_sharpe_indep": float(g["R_sized"].mean() / g["R_sized"].std(ddof=1)
                                                              * math.sqrt(len(g) / yrs[per]))}
    sd_R = float(tk["R_sized"].std(ddof=1))
    req = []
    for _, n_row in need[need["confidence"] == 0.8].iterrows():
        S = n_row["min_sharpe"]
        for N in (67, 150, 300, 600, 1200, 2500):
            mean_req = S * sd_R / math.sqrt(N)                      # independent trades: the most generous case
            req.append({"target_cagr": n_row["target_cagr"], "maxdd_cap%": n_row["maxdd_cap%"], "min_sharpe@80%": S,
                        "trades_per_year": N, "required_net_mean_R": mean_req,
                        "risk_pct_per_trade": 100 * n_row["vol_at_min"] / (sd_R * math.sqrt(N)),
                        "rt_cost_ceiling_bps_at_design_gross": (measured["design"]["mean_R_gross"] - mean_req) / cost_R_per_bp,
                        "rt_cost_ceiling_bps_at_holdout_gross": (measured["holdout"]["mean_R_gross"] - mean_req) / cost_R_per_bp})
    out = {"curve": curve, "need": need, "requirements": pd.DataFrame(req),
           "meta": {"rf": rf, "years": years, "sd_R": sd_R, "cost_R_per_bp_rt": cost_R_per_bp,
                    "median_stop_pct": float(stop_pct.median()), "measured": measured,
                    "kelly_min_sharpe_30": math.sqrt(2 * (0.30 - rf)), "kelly_min_sharpe_20": math.sqrt(2 * (0.20 - rf)),
                    "seconds": round(time.time() - t0, 1)}}
    for k, v in out.items():
        save(f"feasibility_{k}", v)
    return out


# --------------------------------------------------------------------------------------
# 2.2 Path A: capital efficiency / overlays / dual sleeve
# --------------------------------------------------------------------------------------
def hac_alpha_beta(y: pd.Series, x: pd.Series, lags: int = 5) -> dict:
    df = pd.concat([y, x], axis=1, keys=["y", "x"]).dropna()
    X = np.column_stack([np.ones(len(df)), df["x"].to_numpy()])
    Y = df["y"].to_numpy()
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return {"alpha_ann%": 100 * b[0] * 252, "alpha_t": b[0] / math.sqrt(V[0, 0]), "beta": b[1],
            "r2": 1 - (e ** 2).sum() / ((Y - Y.mean()) ** 2).sum()}


def dd_in_year(daily: pd.Series, year: int) -> float:
    d = daily[pd.DatetimeIndex(daily.index).year == year]
    return float((d / d.cummax() - 1).min()) * 100 if len(d) else np.nan


def sleeve2_events(etfs_1h) -> Dict[str, pd.DataFrame]:
    """Sleeve 2 capitulation_etf trades (production main.py run, outputs kept in RES), mapped onto the 1H clock:
    entry = the session's first 1H bar (the 1D path's 09:30 open), exit = the exit session's LAST 1H bar."""
    import main as m
    out = {}
    for tier, extra in (("vix50 (production rule)", []), ("vix35 (sensitivity)", ["--vix-min", "35"])):
        tag = "cagr30_s2_" + tier.split()[0]
        orig = config.SIGNALS_DIR
        config.SIGNALS_DIR = RES
        try:
            m.main(["--offline", "--profile", "capitulation_etf", "--tag", tag, "--no-portfolio-sim", *extra])
        finally:
            config.SIGNALS_DIR = orig
        ev = pd.read_csv(RES / f"{tag}_events.csv")
        ev = ev[ev["taken"].astype(bool) & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
        for c in ("entry_ts", "exit_ts"):
            ev[c] = pd.to_datetime(ev[c], utc=True)
        last_bar = {}
        for sym, g in ev.groupby("symbol"):
            p = etfs_1h[sym]
            ts = pd.DatetimeIndex(pd.to_datetime(p.ts, utc=True))
            sess = ts.tz_convert(TZ).normalize()
            last = pd.Series(ts, index=sess).groupby(level=0).max()
            last_bar[sym] = last
        ev["exit_ts"] = [last_bar[s].get(pd.Timestamp(t).tz_convert(TZ).normalize(), t) for s, t in zip(ev["symbol"], ev["exit_ts"])]
        ev["size_mult"] = 1.0
        ev["exit_legs"] = np.nan
        out[tier] = ev
    return out


def section_pathA(ref):
    t0 = time.time()
    etfs = etf_paths("1H")
    _, ev1 = ablation_cell(ref, frozenset())                      # production refined sleeve
    tk1 = ev1[ev1["taken"].astype(bool) & ev1["exit_reason"].isin(LABELLED_EXITS)].copy()
    stress_ev = evaluate_events(ev1, ref["paths"], config.BARRIERS, CostParams(10.0), eligible_col="eligible")
    tk1_20 = stress_ev[stress_ev["taken"].astype(bool) & stress_ev["exit_reason"].isin(LABELLED_EXITS)].copy()
    s2 = sleeve2_events(etfs)
    combos = {
        "SPY buy & hold": None,
        "Sleeve 1 refined, idle cash 0%": (tk1, "none"),
        "Sleeve 1 + T-bill sweep": (tk1, "tbill"),
        "Sleeve 1 + SPY core (rotate out on signals)": (tk1, "spy_core"),
        "100% SPY + Sleeve 1 overlay (margin TB3MS+1.5%)": (tk1, "spy_overlay"),
        "Dual sleeve (S1 + S2 vix50) + T-bill": (pd.concat([tk1, s2["vix50 (production rule)"]], ignore_index=True), "tbill"),
        "Dual sleeve (S1 + S2 vix35) + T-bill": (pd.concat([tk1, s2["vix35 (sensitivity)"]], ignore_index=True), "tbill"),
        "100% SPY + dual-sleeve (vix50) overlay": (pd.concat([tk1, s2["vix50 (production rule)"]], ignore_index=True), "spy_overlay"),
    }
    stress = {"Sleeve 1 + T-bill sweep": (tk1_20, "tbill"), "100% SPY + Sleeve 1 overlay (margin TB3MS+1.5%)": (tk1_20, "spy_overlay")}
    paths = {**ref["paths"], **etfs}
    spy = ref["spy_path"]
    rows = []
    full_daily = {}
    for name, spec in combos.items():
        for per in ("design", "holdout", "full"):
            w = WINDOWS[per]
            if spec is None:
                from backtest.portfolio_sim import benchmark_buy_hold
                m, daily = benchmark_buy_hold(spy, w[0], w[1])
                n_s2 = 0
            else:
                tk, idle = spec
                sub = tk if per == "full" else tk[tk["period"] == per]
                res = simulate_portfolio(sub, paths, spy, dataclasses.replace(SIM, idle=idle), config.COSTS, start=w[0], end=w[1])
                daily = res.daily_equity
                m = equity_metrics(daily, res.equity, start_capital=SIM.initial_capital)
                n_s2 = int(sub["symbol"].isin(config.SLEEVE2_ETF_UNIVERSE).sum()) if "Dual" in name or "dual" in name else 0
            _, spy_daily = __import__("backtest.portfolio_sim", fromlist=["x"]).benchmark_buy_hold(spy, w[0], w[1])
            ab = (hac_alpha_beta(daily.pct_change(), spy_daily.pct_change().reindex(daily.index)) if spec is not None
                  else {"alpha_ann%": 0.0, "alpha_t": np.nan, "beta": 1.0, "r2": 1.0})
            row = {"stack": name, "period": per, "cagr%": m["cagr_pct"], "ret%": m["total_return_pct"],
                   "maxdd%": m["max_dd_pct"], "sharpe": m["sharpe"], "calmar": m["calmar"], **ab, "s2_trades": n_s2}
            if spec is not None and name in stress:
                tk20, idle = stress[name]
                sub = tk20 if per == "full" else tk20[tk20["period"] == per]
                r20 = simulate_portfolio(sub, paths, spy, dataclasses.replace(SIM, idle=idle), CostParams(10.0), start=w[0], end=w[1])
                m20 = equity_metrics(r20.daily_equity, r20.equity, start_capital=SIM.initial_capital)
                row.update({"cagr%_20bps": m20["cagr_pct"], "sharpe_20bps": m20["sharpe"]})
            rows.append(row)
            if per == "full":
                full_daily[name] = daily
    tab = pd.DataFrame(rows)
    dd22 = pd.DataFrame([{"stack": k, "maxdd_2022%": dd_in_year(v, 2022),
                          "ret_2022%": 100 * float(v[pd.DatetimeIndex(v.index).year == 2022].iloc[-1] /
                                                   v[pd.DatetimeIndex(v.index).year < 2022].iloc[-1] - 1)}
                         for k, v in full_daily.items()])
    s2_list = pd.concat([v.assign(tier=k)[["tier", "symbol", "entry_ts", "exit_ts", "exit_reason", "net_R"]]
                         for k, v in s2.items()], ignore_index=True)
    out = {"table": tab, "dd2022": dd22, "sleeve2_trades": s2_list, "meta": {"seconds": round(time.time() - t0, 1)}}
    for k, v in out.items():
        save(f"pathA_{k}", v)
    return out


# --------------------------------------------------------------------------------------
# 2.2 Path B: alternative signal paradigms on the cached data (pre-registered, design gate t >= 2)
# --------------------------------------------------------------------------------------
def monthly_t(x: pd.Series) -> Tuple[float, float]:
    x = x.dropna()
    return float(x.mean()), float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 2 else np.nan


def momentum_portfolio(d1: Dict[str, pd.DataFrame], universe: List[str], top: int = 10, cost_bps: float = 5.0):
    """12-1 cross-sectional momentum on the 85 stocks: rank on the close 21 -> 252 sessions back, buy the top `top`
    at the first session of each month (equal weight), hold to the next rebalance. Daily returns of the portfolio,
    of the equal-weight universe (monthly rebalanced) and turnover-cost-adjusted."""
    close = pd.DataFrame({s: d1[s]["close"] for s in universe if s in d1}).sort_index()
    opn = pd.DataFrame({s: d1[s]["open"] for s in universe if s in d1}).reindex(close.index)
    ret = close.pct_change()
    mom = close.shift(21) / close.shift(252) - 1                    # known at the prior close
    months = pd.Series(close.index, index=close.index).groupby(close.index.to_period("M")).first()
    w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    prev = pd.Series(0.0, index=close.columns)
    turnover = pd.Series(0.0, index=close.index)
    for d in months:
        loc = close.index.get_loc(d)
        if loc == 0:
            continue
        sig = mom.iloc[loc - 1].dropna()
        if len(sig) < top:
            continue
        pick = sig.sort_values(ascending=False).index[:top]
        new = pd.Series(0.0, index=close.columns)
        new[pick] = 1.0 / top
        turnover.loc[d] = float((new - prev).abs().sum())
        prev = new
        w.loc[d:] = new.to_numpy()
    w = w.where(w.cumsum().gt(0) | True)
    port = (w.shift(1) * ret).sum(axis=1) - turnover.shift(0).fillna(0) * cost_bps / 1e4
    ew = ret.mean(axis=1)
    return port, ew, mom.notna().sum(axis=1)


def section_pathB(ref, base):
    t0 = time.time()
    etfs = etf_paths("1H")
    out = {}
    # ---- B1 strength continuation (z >= +2 cross, traded LONG), 1H, a-priori SL 1.25 / TP 2.0 / 10d -------------
    strong = build_state(profile="base", scanner_overrides={"directions": ("short",)}, use_llm=False,
                         state_file=OUT / "state_base_short.pkl")
    c = strong["cands"].copy()
    c["direction"] = 1
    c["p_confirm"], c["ml_confirmed"], c["size_mult"], c["nlp_pass"] = 1.0, True, 1.0, True
    bp10 = BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=10)
    lab = evaluate_events(c, strong["paths"], bp10, config.COSTS)
    lab = lab[lab["exit_reason"].isin(LABELLED_EXITS)].reset_index(drop=True)
    cell = matched_random_means(strong, lab, bp10)
    wk = week_of(lab["entry_ts"])
    b1 = []
    for label, mask in (("B1 strength continuation (all z>=+2 crosses)", np.ones(len(lab), bool)),
                        ("B1b + SPY above 200d SMA", None)):
        if mask is None:
            spy_d = daily_bars(["SPY"])["SPY"]["close"]
            ctx = (spy_d / spy_d.rolling(200, min_periods=150).mean() - 1).shift(1)
            ctx.index = pd.to_datetime(ctx.index).normalize()
            mask = (pd.to_datetime(lab["signal_session"]).dt.normalize().map(ctx).fillna(0) > 0).to_numpy()
        row = {"spec": label}
        for per in ("design", "holdout"):
            m = mask & (lab["period"] == per).to_numpy()
            mu, se, n = cluster_mean_se(lab.loc[m, "net_R"], wk[m])
            lift, rb = matched_lift(lab[m], cell)
            row.update({f"n_{per}": n, f"mean_R_{per}": mu, f"t_{per}": mu / se, f"random_R_{per}": rb,
                        f"lift_R_{per}": lift})
        b1.append(row)
    fr = forward_returns(lab.assign(beta=lab.get("beta", 1.0)), strong["paths"], etfs)
    b1h = pd.DataFrame(horizon_table(fr, "B1 strength continuation"))
    out["b1"], out["b1_horizon"] = pd.DataFrame(b1), b1h

    # ---- B2 12-1 momentum, top 10 of 85, monthly ------------------------------------------------------------------
    d1 = daily_bars(list(config.UNIVERSE) + ["SPY"])
    port, ew, _ = momentum_portfolio(d1, list(config.UNIVERSE))
    spy_r = d1["SPY"]["close"].pct_change()
    b2 = []
    for per, (a, b) in (("design", (config.START_DATE, config.DESIGN_END)), ("holdout", ("2024-01-01", config.END_DATE)),
                        ("full", (config.START_DATE, config.END_DATE))):
        sl = slice(a, b)
        p, e, sp = port.loc[sl], ew.loc[sl], spy_r.loc[sl]
        eq = (1 + p).cumprod()
        mm = equity_metrics(eq * 100_000, start_capital=100_000)
        ex_m = (1 + (p - e)).groupby(p.index.to_period("M")).prod() - 1
        mu_ex, t_ex = monthly_t(ex_m)
        exs = (1 + (p - sp)).groupby(p.index.to_period("M")).prod() - 1
        mu_s, t_s = monthly_t(exs)
        b2.append({"spec": "B2 12-1 momentum top-10/85 monthly", "period": per, "cagr%": mm["cagr_pct"],
                   "maxdd%": mm["max_dd_pct"], "sharpe": mm["sharpe"],
                   "ew_universe_cagr%": equity_metrics((1 + e).cumprod() * 1e5, start_capital=1e5)["cagr_pct"],
                   "spy_cagr%": equity_metrics((1 + sp.fillna(0)).cumprod() * 1e5, start_capital=1e5)["cagr_pct"],
                   "excess_vs_EW_monthly%": 100 * mu_ex, "t_vs_EW": t_ex, "excess_vs_SPY_monthly%": 100 * mu_s, "t_vs_SPY": t_s})
    out["b2"] = pd.DataFrame(b2)

    # ---- B3 gap drift / PEAD proxy (1D): gap >= 1.5 ATR up, close > open, volume >= 2x 20d median -> 20d hold -----
    rows, rnd_rows = [], []
    rng = np.random.default_rng(5)
    for sym in config.UNIVERSE:
        d = d1.get(sym)
        if d is None:
            continue
        d = d.loc["2020-06-01":]
        pc = d["close"].shift(1)
        tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)
        gap = (d["open"] - pc) / atr
        vol_ok = d["volume"] >= 2 * d["volume"].rolling(20).median().shift(1)
        ev_mask = (gap >= 1.5) & (d["close"] > d["open"]) & vol_ok
        sec = config.sector_etf_for(sym)
        for h in (5, 10, 20):
            fwd = d["open"].shift(-1 - h) / d["open"].shift(-1) - 1        # enter next open, exit open h later
            spy_f = d1["SPY"]["open"].reindex(d.index).shift(-1 - h) / d1["SPY"]["open"].reindex(d.index).shift(-1) - 1
            sec_d = d1.get(sec) if sec in d1 else daily_bars([sec])[sec]
            sec_f = sec_d["open"].reindex(d.index).shift(-1 - h) / sec_d["open"].reindex(d.index).shift(-1) - 1
            idx = np.flatnonzero(ev_mask.to_numpy() & (d.index >= pd.Timestamp(config.START_DATE)) & np.isfinite(fwd.to_numpy()))
            for i in idx:
                rows.append({"symbol": sym, "date": d.index[i], "h": h, "raw": fwd.iloc[i], "ex_spy": fwd.iloc[i] - spy_f.iloc[i],
                             "ex_sector": fwd.iloc[i] - sec_f.iloc[i]})
            pool = np.flatnonzero((d.index >= pd.Timestamp(config.START_DATE)) & np.isfinite(fwd.to_numpy()))
            for i in rng.choice(pool, size=min(len(pool), 3 * max(1, len(idx))), replace=False):
                rnd_rows.append({"symbol": sym, "date": d.index[i], "h": h, "raw": fwd.iloc[i], "ex_spy": fwd.iloc[i] - spy_f.iloc[i],
                                 "ex_sector": fwd.iloc[i] - sec_f.iloc[i]})
    gp, rp = pd.DataFrame(rows), pd.DataFrame(rnd_rows)
    b3 = []
    for per in ("design", "holdout"):
        for h in (5, 10, 20):
            for nm, df in (("gap events", gp), ("random days", rp)):
                g = df[(df["h"] == h) & (period_of(df["date"]) == per)]
                mo = month_of(pd.to_datetime(g["date"]).dt.tz_localize("UTC"))
                r_ = {"set": nm, "period": per, "h": h, "n": len(g)}
                for meas in ("raw", "ex_spy", "ex_sector"):
                    mu, se, _ = cluster_mean_se(g[meas], mo)
                    r_[f"{meas}_bps"], r_[f"{meas}_t"] = 1e4 * mu, mu / se if se else np.nan
                b3.append(r_)
    out["b3"] = pd.DataFrame(b3)

    # ---- B4 positive non-vetoed news on refined dips ----------------------------------------------------------------
    c = ref["cands"].copy()
    c["p_confirm"], c["ml_confirmed"], c["size_mult"] = 1.0, True, 1.0
    l5 = evaluate_events(c, ref["paths"], config.BARRIERS, config.COSTS)
    l5 = l5[l5["exit_reason"].isin(LABELLED_EXITS) & l5["nlp_pass"].astype(bool)].reset_index(drop=True)
    cell5 = matched_random_means(ref, l5, config.BARRIERS)
    pos = (l5["has_news"].astype(bool) & (l5["sentiment_score"].astype(float) > 0)).to_numpy()
    wk5 = week_of(l5["entry_ts"])
    b4 = []
    for label, m0 in (("positive non-vetoed news", pos), ("rest of non-vetoed dips", ~pos)):
        row = {"subset": label}
        for per in ("design", "holdout"):
            m = m0 & (l5["period"] == per).to_numpy()
            mu, se, n = cluster_mean_se(l5.loc[m, "net_R"], wk5[m])
            lift, _ = matched_lift(l5[m], cell5)
            row.update({f"n_{per}": n, f"mean_R_{per}": mu, f"t_{per}": mu / se if se else np.nan, f"lift_R_{per}": lift})
        b4.append(row)
    out["b4"] = pd.DataFrame(b4)

    # ---- B5 MR + momentum blend (equal design volatility) ------------------------------------------------------------
    _, ev1 = ablation_cell(ref, frozenset())
    mr = sim_metrics(ref, ev1, "full")["_daily"].pct_change().dropna()
    mr.index = pd.DatetimeIndex(mr.index)
    mo_r = port.reindex(mr.index).fillna(0)
    des = mr.index <= pd.Timestamp(config.DESIGN_END)
    w_mo = float(mr[des].std() / mo_r[des].std())                     # vol-match on design only
    b5 = []
    for per, msk in (("design", des), ("holdout", ~des), ("full", np.ones(len(mr), bool))):
        a, b = mr[msk], mo_r[msk]
        blend = 0.5 * a + 0.5 * w_mo * b
        sh = lambda x: float(x.mean() / x.std(ddof=1) * math.sqrt(252))
        b5.append({"period": per, "corr_MR_MOM": float(a.corr(b)), "sharpe_MR": sh(a), "sharpe_MOM": sh(b),
                   "sharpe_blend": sh(blend), "blend_cagr%": 100 * float((1 + blend).prod() ** (252 / len(blend)) - 1)})
    out["b5"] = pd.DataFrame(b5)

    # ---- turnover: shorter holds of the refined signal vs cost ---------------------------------------------------
    tv = []
    for v in (1, 2, 3, 5):
        for rt in (10, 20, 30):
            bpv = BarrierParams(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=v)
            lab_v = evaluate_events(c, ref["paths"], bpv, CostParams(rt / 2))
            lab_v = lab_v[lab_v["exit_reason"].isin(LABELLED_EXITS) & lab_v["nlp_pass"].astype(bool)]
            row = {"hold_sessions": v, "rt_cost_bps": rt}
            for per in ("design", "holdout"):
                g = lab_v[lab_v["period"] == per]
                row.update({f"gross_bps_{per}": 1e4 * float(g["gross_ret"].mean()), f"net_mean_R_{per}": float(g["net_R"].mean()),
                            f"n_{per}": len(g)})
            tv.append(row)
    out["turnover"] = pd.DataFrame(tv)
    inv = []
    for f in sorted(config.DATA_CACHE_DIR.glob("*_1*.parquet")):
        sym, tf = f.stem.rsplit("_", 1)
        idx = pd.read_parquet(f, columns=["close"]).index
        inv.append({"symbol": sym, "tf": tf, "first": str(idx.min())[:10], "last": str(idx.max())[:10], "rows": len(idx)})
    inv = pd.DataFrame(inv)
    out["inventory"] = inv.groupby("tf").agg(symbols=("symbol", "nunique"), first_min=("first", "min"),
                                             first_max=("first", "max"), last=("last", "max"),
                                             rows_median=("rows", "median")).reset_index()
    out["meta"] = {"b1_candidates": int(len(lab)), "momentum_vol_match_weight": w_mo, "seconds": round(time.time() - t0, 1)}
    for k, v in out.items():
        save(f"pathB_{k}", v)
    return out


# --------------------------------------------------------------------------------------
# 2.2 Path C: universe breadth arithmetic
# --------------------------------------------------------------------------------------
def section_pathC(ref, base):
    """Breadth arithmetic from MEASURED inputs: per-trade Sharpe, ranking IC (+ its t), score-quintile selectivity,
    cross-correlation of concurrent long positions, holding period -> projected annual Sharpe for 85 / 300 / 500 names.
    Long-only: annual Sharpe ~ s_trade * sqrt(N / (1 + (k - 1) * rho)), k = concurrent positions = N * hold / 252."""
    t0 = time.time()
    _, ev = ablation_cell(ref, frozenset())
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
    tk["R_sized"] = tk["net_R"].astype(float) * tk["size_mult"].astype(float)
    years = {"design": 3.0, "holdout": (pd.Timestamp(config.END_DATE) - pd.Timestamp("2024-01-01")).days / 365.25}
    etfs = etf_paths("1H")
    cands = ref["cands"].reset_index(drop=True)
    fr = forward_returns(cands, ref["paths"], etfs, horizons=(5,))
    ex_sec = (fr["stk_5"] - fr["sec_5"]).to_numpy()
    c = cands.copy()
    c["p_confirm"], c["ml_confirmed"], c["size_mult"] = 1.0, True, 1.0
    lab = evaluate_events(c, ref["paths"], config.BARRIERS, config.COSTS).reset_index(drop=True)
    cell = matched_random_means(ref, lab[lab["exit_reason"].isin(LABELLED_EXITS)], config.BARRIERS)
    ic, quint = {}, []
    for per in ("design", "holdout"):
        m = (fr["period"] == per).to_numpy()
        for score_name, score in (("-zscore", -pd.to_numeric(cands["zscore"])), ("-ou_score", -pd.to_numeric(cands["ou_score"]))):
            x = score.to_numpy()[m]
            r = pd.Series(x).corr(pd.Series(ex_sec[m]), method="spearman")
            n = int(np.isfinite(ex_sec[m]).sum())
            ic[f"{per}|{score_name}"] = {"IC": float(r), "t": float(r * math.sqrt(n - 2) / math.sqrt(1 - r ** 2)), "n": n}
        sub = lab[(lab["period"] == per) & lab["exit_reason"].isin(LABELLED_EXITS)].copy()
        sub["q"] = pd.qcut(-pd.to_numeric(sub["zscore"]), 5, labels=False) + 1
        for q, g in sub.groupby("q"):
            lift, _ = matched_lift(g, cell)
            mu, se, nn = cluster_mean_se(g["net_R"], week_of(g["entry_ts"]))
            quint.append({"period": per, "stretch_quintile(5=deepest)": int(q), "n": nn, "mean_R": mu,
                          "t": mu / se if se else np.nan, "lift_R": lift})
    d1 = daily_bars(list(config.UNIVERSE))
    rets = pd.DataFrame({s_: d1[s_]["close"].pct_change() for s_ in config.UNIVERSE if s_ in d1}).loc[config.START_DATE:]
    cm = rets.corr().to_numpy()
    rho = float(cm[np.triu_indices_from(cm, 1)].mean())
    resid = rets.sub(rets.mean(axis=1), axis=0)
    crm = resid.corr().to_numpy()
    rho_res = float(crm[np.triu_indices_from(crm, 1)].mean())
    hold = float(tk["sessions_held"].mean())
    rows = []
    for per in ("design", "holdout"):
        g = tk[tk["period"] == per]
        s_long = float(g["R_sized"].mean() / g["R_sized"].std(ddof=1))
        n_now = len(g) / years[per]
        m = (fr["period"] == per).to_numpy()
        s_hedged = float(np.nanmean(ex_sec[m]) / np.nanstd(ex_sec[m], ddof=1))    # per-trade, 5d, sector-hedged
        for U in (85, 300, 500):
            N = n_now * U / 85
            k = N * hold / 252
            neff_long = N / (1 + max(k - 1, 0) * rho)
            neff_hedged = N / (1 + max(k - 1, 0) * max(rho_res, 0.0))
            rows.append({"period_inputs": per, "universe": U, "trades_per_year": N, "avg_concurrent": k,
                         "trade_sharpe_long": s_long, "N_eff_long": neff_long, "annual_sharpe_long": s_long * math.sqrt(neff_long),
                         "trade_sharpe_sector_hedged": s_hedged, "N_eff_hedged": neff_hedged,
                         "annual_sharpe_hedged": s_hedged * math.sqrt(neff_hedged)})
    out = {"table": pd.DataFrame(rows), "quintiles": pd.DataFrame(quint),
           "meta": {"ic": ic, "avg_pair_corr_daily": rho, "avg_pair_corr_ex_market": rho_res, "avg_hold_sessions": hold,
                    "candidates_per_stock_year": len(cands) / len(config.UNIVERSE) /
                    ((pd.Timestamp(config.END_DATE) - pd.Timestamp(config.START_DATE)).days / 365.25),
                    "seconds": round(time.time() - t0, 1)}}
    for k_, v in out.items():
        save(f"pathC_{k_}", v)
    return out


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
def _csv(name):
    p = RES / f"{name}.csv"
    return pd.read_csv(p) if p.is_file() else None


def md(df: pd.DataFrame, cols=None, fmt=None, rename=None) -> str:
    if df is None or len(df) == 0:
        return "_(not run)_"
    d = df[cols].copy() if cols else df.copy()
    numeric = {c: pd.api.types.is_numeric_dtype(d[c]) for c in d.columns}
    fmt = fmt or {}
    for c in d.columns:
        f = fmt.get(c)
        if f is None and pd.api.types.is_float_dtype(d[c]):
            f = "{:.2f}"
        if f is not None:
            fn = f if callable(f) else (lambda v, f=f: f.format(v))
            d[c] = d[c].map(lambda v: "" if (not isinstance(v, str) and pd.isna(v)) else (fn(v) if not isinstance(v, str) else v))
    if rename:
        d = d.rename(columns=rename)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---:" if numeric[c] else "---" for c in (cols or list(df.columns))) + "|"
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def smart(v) -> str:
    return f"{v:+,.0f}" if abs(v) >= 100 else (f"{v:+.2f}" if abs(v) >= 10 else f"{v:+.3f}")


def g(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return df[m].iloc[0]


def write_report() -> None:
    ab, sh, v2x = _csv("ablation_table"), _csv("ablation_shapley"), _csv("ablation_v2_extra")
    meta_ab = load("ablation_meta") or {}
    win, vert, rwin, trans, yearly = (_csv("ablation_win_paired"), _csv("ablation_vertical_trades"),
                                      _csv("ablation_random_paired"), _csv("ablation_transition"), _csv("ablation_yearly"))
    grid = _csv("ablation_r1_grid")
    ft, fdec, fmeta = _csv("filters_table"), load("filters_decomposition"), load("filters_meta")
    ht, hs = _csv("horizon_table"), _csv("horizon_selection_alpha")
    lb, lsw, lmc, lmeta = _csv("leverage_base"), _csv("leverage_sweep"), _csv("leverage_mc"), load("leverage_meta")
    fneed, freq, fmeta2 = _csv("feasibility_need"), _csv("feasibility_requirements"), load("feasibility_meta")
    pa, pa22 = _csv("pathA_table"), _csv("pathA_dd2022")
    b1, b1h, b2, b3, b4, b5, tv, inv = (_csv("pathB_b1"), _csv("pathB_b1_horizon"), _csv("pathB_b2"), _csv("pathB_b3"),
                                        _csv("pathB_b4"), _csv("pathB_b5"), _csv("pathB_turnover"), _csv("pathB_inventory"))
    pc, pcq, pcm = _csv("pathC_table"), _csv("pathC_quintiles"), load("pathC_meta")
    L = []
    w = L.append

    # ---------------- headline numbers -------------------------------------------------------------------------------
    shh = sh[sh["period"] == "holdout"].set_index("metric")
    phi = lambda met, f: float(shh.loc[met, f"phi_{f}"])
    tot = lambda met: float(shh.loc[met, "total_change"])
    ref_h, v2_h = g(ab, cell="refined", period="holdout"), g(ab, cell="caps_on+hold_15d+ml_off", period="holdout")
    h15_h = g(ab, cell="hold_15d", period="holdout")
    tb = {k: avg_tbill(v) for k, v in WINDOWS.items()}
    lbf = lb.set_index(["config", "period"])
    ref_tb_h = lbf.loc[("refined (ML, 5d) + tbill", "holdout")]
    ref_tb_f = lbf.loc[("refined (ML, 5d) + tbill", "full")]
    dual_f, dual_h = g(pa, stack="Dual sleeve (S1 + S2 vix50) + T-bill", period="full"), g(pa, stack="Dual sleeve (S1 + S2 vix50) + T-bill", period="holdout")
    ovl_f = g(pa, stack="100% SPY + dual-sleeve (vix50) overlay", period="full")
    spy_f, spy_h = g(pa, stack="SPY buy & hold", period="full"), g(pa, stack="SPY buy & hold", period="holdout")
    sig_pos = int(((ht["set"].str.startswith("refined")) & (ht["period"] == "holdout") & (ht["ex_spy_t"] >= 2)).sum()
                  + ((ht["set"].str.startswith("refined")) & (ht["period"] == "holdout") & (ht["ex_sector_t"] >= 2)).sum())
    best_lev = lsw[lsw["config"] == "refined (ML, 5d)"].sort_values("cagr%_full", ascending=False).iloc[0]
    need30_25 = g(fneed, target_cagr=0.3, **{"maxdd_cap%": 25, "confidence": 0.8})["min_sharpe"]
    need30_15 = g(fneed, target_cagr=0.3, **{"maxdd_cap%": 15, "confidence": 0.8})["min_sharpe"]
    need30_35 = g(fneed, target_cagr=0.3, **{"maxdd_cap%": 35, "confidence": 0.8})["min_sharpe"]
    need20_25 = g(fneed, target_cagr=0.2, **{"maxdd_cap%": 25, "confidence": 0.8})["min_sharpe"]
    ms = fmeta2["measured"]
    dsr = meta_ab.get("dsr", {})

    w(f"# Project Trident: forensic diagnostics and 30% CAGR feasibility")
    w(f"_Generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC by `research/cagr30_diagnostic.py`. Research only: "
      f"`ACTIVE_PROFILE` stays `refined`; nothing was tuned on the holdout (>= 2024-01-01). "
      f"Simulator basis unless stated: $100k, 1% equity per R, idle cash 0%, margin TB3MS + 1.5% above 1x._")
    w("")
    w("## Executive summary")
    w("")
    w("**1. Why `refined_swing_v2` lost on the holdout** (exact Shapley attribution over the 2x2x2 factorial; "
      "the three effects sum to the total):")
    w("")
    w(f"| Holdout 2024-2026 | refined | swing_v2 | Δ total | 5 → 15-day hold | ML off | 1/sector caps |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for met, lab_, f_ in (("pnl_usd", "P&L $", "{:+,.0f}"), ("sharpe", "Sharpe", "{:+.2f}"), ("win%", "Win %", "{:+.1f}"),
                          ("maxdd%", "MaxDD %", "{:+.1f}"), ("lift_R", "lift_R vs random (large-sample)", "{:+.3f}")):
        w(f"| {lab_} | {f_.format(shh.loc[met, 'refined'])} | {f_.format(shh.loc[met, 'swing_v2_cell'])} | {f_.format(tot(met))} | "
          f"{f_.format(phi(met, 'hold_15d'))} | {f_.format(phi(met, 'ml_off'))} | {f_.format(phi(met, 'caps_on'))} |")
    w("")
    w(f"- **Turning ML off did the damage** ({phi('pnl_usd', 'ml_off'):+,.0f} $, {phi('sharpe', 'ml_off'):+.2f} Sharpe). "
      f"The Phase 3 gate's holdout contribution was positive but weak (production run, holdout confirmed-minus-rejected spread t ≈ 0.7). The design OOF test (R4) "
      f"could not see it, so the rule switched it off. That was correct by the rule and unlucky in outcome.")
    w(f"- **The 15-day hold alone helped** ({phi('pnl_usd', 'hold_15d'):+,.0f} $; refined + 15d with ML on made "
      f"{h15_h['total_R']:+.1f} R / ${h15_h['pnl_usd']:+,.0f}, Sharpe {h15_h['sharpe']:.2f}). That was a single holdout "
      f"reading, so it can't be selected. It also cost 5.0 points of win rate: on identical entries, "
      f"{g(vert, period='holdout')['n_vertical5']:.0f} trades that were time-exited at day 5 "
      f"({100 * g(vert, period='holdout')['share_pos_at_5d']:.0f}% of them in profit) faded. "
      f"{int(g(trans, period='holdout', exit5='vertical', exit15='sl')['n'])} of them went on to hit the stop by day 15 "
      f"(design: {int(g(trans, period='design', exit5='vertical', exit15='sl')['n'])}).")
    w(f"- **Sector caps cost {phi('pnl_usd', 'caps_on'):+,.0f} $.** Leverage and margin were a symptom, not a cause: "
      f"average gross went {ref_h['avg_lev']:.2f}x → {v2_h['avg_lev']:.2f}x because of more concurrent positions, margin "
      f"paid rose ${ref_h['margin_usd']:,.0f} → ${v2_h['margin_usd']:,.0f} (≈{100 * (v2_h['margin_usd'] - ref_h['margin_usd']) / abs(tot('pnl_usd')):.0f}% "
      f"of the drop), and the 2x cap changed nothing.")
    w(f"- **Why the 15-day pick overfit Design:** across the 48 R1 barrier cells, Design vs Holdout Sharpe rank "
      f"correlation is **{meta_ab.get('r1_spearman_design_vs_holdout', float('nan')):+.2f}** (inverted). The Design #1 "
      f"cell ranks #{meta_ab.get('pick_holdout_rank')} of 48 on Holdout. Its Deflated Sharpe probability is "
      f"{dsr.get('dsr_probability', float('nan')):.2f}, below the 0.95 bar. The selection was made without ML, "
      f"and that pairing (15-day hold, no ML) is exactly the cell that failed.")
    w("")
    w(f"**2. Is ~30% CAGR possible with the current contrarian algorithm? NO.**")
    w("")
    w(f"- **The signal has no out-of-sample edge.** The raw z ≤ −2 dip signal lost to matched random entries in "
      f"*both* periods (lift {g(ft, variant='base (z <= -2 cross, base filters)')['lift_R_design']:+.3f} R on Design, "
      f"{g(ft, variant='base (z <= -2 cross, base filters)')['lift_R_holdout']:+.3f} R on Holdout). Refined's Design "
      f"edge was the in-sample cutoff premium (+{fdec['lift_R']['filter_premium_design']:.3f} R), which went to "
      f"{fdec['lift_R']['filter_premium_holdout']:+.3f} R on Holdout. That decay explains "
      f"{100 * fdec['lift_R']['share_filter_overfit']:.0f}% of the drop; the remaining "
      f"{100 * fdec['lift_R']['share_structural']:.0f}% is regime. No horizon from +1 to +20 sessions shows "
      f"statistically positive excess return over SPY or the sector post-2023 ({sig_pos} cells with t ≥ 2).")
    w(f"- **The math rules it out.** 30% CAGR within a 25% MaxDD budget needs a realised Sharpe of about "
      f"**{need30_25:.2f}** ({need30_15:.2f} for ≤ 15%, {need30_35:.2f} for ≤ 35%; 80% confidence, 5 years). "
      f"The book measures {ms['holdout']['implied_annual_sharpe_indep']:.2f} on Holdout "
      f"({ms['holdout']['trades_per_year']:.0f} trades/yr, net mean {ms['holdout']['mean_R_net']:+.3f} R) and "
      f"{ms['design']['implied_annual_sharpe_indep']:.2f} in-sample. Kelly on Holdout returns is "
      f"{lbf.loc[('refined (ML, 5d)', 'holdout'), 'kelly_mult']:+.1f}x, i.e. the optimal leverage is zero.")
    w(f"- **Leverage can't fix it.** The best full-period CAGR of the refined book in the sweep is "
      f"{best_lev['cagr%_full']:.1f}% at {best_lev['risk_pct']:.0f}%/R with a {best_lev['maxdd%_full']:.0f}% MaxDD. "
      f"Above that, volatility drag wins: at 5%/R full-period CAGR is "
      f"{g(lsw, config='refined (ML, 5d)', risk_pct=5.0, lev_cap='none')['cagr%_full']:.1f}% with a "
      f"{g(lsw, config='refined (ML, 5d)', risk_pct=5.0, lev_cap='none')['maxdd%_full']:.0f}% MaxDD.")
    w(f"- **Realistic sustainable ceiling of this architecture: about T-bill + 0–4%, i.e. ~4–8% CAGR at ≤ 10% MaxDD.** "
      f"Refined + T-bill made {ref_tb_h['cagr%']:.1f}% CAGR on Holdout against an average T-bill of {100 * tb['holdout']:.1f}%. "
      f"Adding the a-priori Sleeve 2 crisis rule gives {dual_f['cagr%']:.1f}% full-period with a {dual_f['maxdd%']:.1f}% MaxDD "
      f"(alpha t {dual_f['alpha_t']:.2f}), but only two VIX ≥ 50 episodes stand behind it. Anything near 15–18% "
      f"(e.g. 100% SPY + overlay: {ovl_f['cagr%']:.1f}%, {ovl_f['maxdd%']:.0f}% MaxDD, beta {ovl_f['beta']:.2f}, "
      f"alpha t {ovl_f['alpha_t']:.2f}) is SPY's equity premium, not this algorithm.")
    w(f"- **What a genuine 20–30% target would need:**")
    w(f"  - A signal with a demonstrated, sector-hedged positive IC, giving portfolio Sharpe ≥ {need20_25:.2f} for 20% "
      f"or ≥ {need30_25:.2f} for 30% at a 25% drawdown budget.")
    r300 = g(freq, target_cagr=0.3, **{"maxdd_cap%": 25.0, "trades_per_year": 300})
    r1200 = g(freq, target_cagr=0.3, **{"maxdd_cap%": 25.0, "trades_per_year": 1200})
    w(f"  - About 300–1,200 independent trades a year at net ≈ {r1200['required_net_mean_R']:.2f}–"
      f"{r300['required_net_mean_R']:.2f} R. Even with the in-sample gross edge, the round-trip cost ceiling would be "
      f"only {r300['rt_cost_ceiling_bps_at_design_gross']:.0f}–{r1200['rt_cost_ceiling_bps_at_design_gross']:.0f} bps.")
    up_long = g(pc, period_inputs="design", universe=500)["annual_sharpe_long"] / g(pc, period_inputs="design", universe=85)["annual_sharpe_long"]
    up_h = math.sqrt(g(pc, period_inputs="design", universe=500)["N_eff_hedged"] / g(pc, period_inputs="design", universe=85)["N_eff_hedged"])
    w(f"  - A survivorship-free universe of 300–500 names. That scales a real per-trade edge by about ×{up_long:.1f} "
      f"in Sharpe long-only (concurrent positions share the market factor), or ×{up_h:.1f} if market-hedged. It "
      f"scales zero by zero.")
    w(f"  - Or an explicit beta budget: accept SPY-like 25–35% drawdowns.")
    w("")
    w("**3. Top 3 highest-ROI next steps**")
    w("")
    w("1. **Fix the data before more signal work.**")
    w("   - Fetch Alpaca SIP daily (and 1H) history back to 2016 for a point-in-time, survivorship-free S&P 500 "
      "membership list (Norgate / Sharadar / CRSP).")
    w("   - Every number here rests on a 3-year design window (2021–2023) and 85 of today's survivors. Longer history "
      "roughly triples the design sample and adds the 2018 and 2020 selloffs.")
    w("2. **Re-aim research at the only leads with consistent sign across both periods, under the same design-gate "
      "protocol, sector-hedged:**")
    w(f"   - The gap-drift / PEAD proxy: +20-day excess over SPY t = "
      f"{g(b3, set='gap events', period='design', h=20)['ex_spy_t']:.2f} on Design and "
      f"{g(b3, set='gap events', period='holdout', h=20)['ex_spy_t']:.2f} on Holdout, about 100 events per period.")
    w(f"   - 12-1 momentum: excess vs equal-weight t = {g(b2, period='design')['t_vs_EW']:.2f} on Design and "
      f"{g(b2, period='holdout')['t_vs_EW']:.2f} on Holdout.")
    w("   - Stop treating the z ≤ −2 dip sleeve as alpha: its base signal loses to random entries in both periods. "
      "If you keep it, keep the ML gate on.")
    w(f"3. **Run capital honestly now and fix the lift measurement.**")
    w(f"   - Deploy any sleeve with `--idle tbill` plus the a-priori Sleeve 2 crisis rule: {dual_f['cagr%']:.1f}% CAGR, "
      f"{dual_f['maxdd%']:.1f}% MaxDD, Sharpe {dual_f['sharpe']:.2f} full-period, treated as crisis optionality.")
    w("   - If higher absolute return is the goal, size an explicit SPY beta budget rather than levering a Sharpe-≈0 "
      "sleeve.")
    w(f"   - Replace `main.py`'s k=3 matched baseline with a large-sample one. Its ~0.045 R standard error moved "
      f"refined's Holdout lift between {g(ab, cell='refined', period='holdout')['lift_R_k3']:+.3f} and −0.118 across "
      f"runs; the large-sample value is {ref_h['lift_R']:+.3f}.")
    w("")

    # ---------------- Task 1 ------------------------------------------------------------------------------------------
    w("---")
    w("## 1. Forensic root-cause diagnostics")
    w("")
    w("### 1.1 Ablation: 2x2x2 factorial (hold 5/15 × ML on/off × caps off/on)")
    w("SL 1.25 / TP 2.0 ATR, NLP veto on, production costs. ML is refitted on each cell's own labels (design purged "
      "CV + holdout walk-forward, as `main.py`). `lift_R` uses a large-sample matched random baseline (60 random "
      "entries per symbol × period cell, same geometry); `lift_R_k3` is `main.py`'s k=3 sampler, shown for its noise.")
    w("")
    w(md(ab[ab["period"] != "full"], ["cell", "period", "n", "total_R", "win%", "pnl_usd", "maxdd%", "sharpe", "avg_lev",
                                      "margin_usd", "lift_R", "lift_R_k3"],
         {"n": "{:.0f}", "pnl_usd": "{:+,.0f}", "margin_usd": "{:,.0f}", "total_R": "{:+.2f}", "win%": "{:.1f}",
          "lift_R": "{:+.3f}", "lift_R_k3": "{:+.3f}"}))
    w("")
    w("**Shapley attribution (refined → swing_v2 cell), per metric:**")
    w("")
    w(md(sh, ["period", "metric", "refined", "swing_v2_cell", "total_change", "phi_hold_15d", "phi_ml_off", "phi_caps_on"],
         {c: smart for c in ("refined", "swing_v2_cell", "total_change", "phi_hold_15d", "phi_ml_off", "phi_caps_on")}))
    w("")
    w("**Leverage / margin / cost convention** (exact swing_v2 profile):")
    w("")
    w(md(v2x, ["variant", "period", "total_R", "pnl_usd", "maxdd%", "sharpe", "avg_lev", "interest_usd"],
         {"pnl_usd": "{:+,.0f}", "interest_usd": "{:+,.0f}"}))
    w("")
    w("**Win-rate forensics on IDENTICAL entries** (every labelled refined candidate, 5-day vs 15-day barriers):")
    w("")
    w(md(win, None, {"n": "{:.0f}", "win5": "{:.3f}", "win15": "{:.3f}", "R5": "{:+.3f}", "R15": "{:+.3f}",
                     "tp15": "{:.3f}", "sl15": "{:.3f}"}))
    w("")
    w(md(vert, None, {"n_vertical5": "{:.0f}", "R5_at_vertical": "{:+.3f}", "share_pos_at_5d": "{:.3f}",
                      "R15_same_trades": "{:+.3f}", "win15_same_trades": "{:.3f}"}))
    w("")
    w("Matched random entries under the same change (market drift, not signal):")
    w("")
    w(md(rwin, None, {c: "{:+.3f}" for c in ("win5", "win15", "R5", "R15")}))
    w("")
    w("- The signal's 15-day R barely moves on Holdout (" + f"{g(win, period='holdout')['R5']:+.3f} → "
      f"{g(win, period='holdout')['R15']:+.3f}), while random entries roughly double ({g(rwin, period='holdout')['R5']:+.3f} → "
      f"{g(rwin, period='holdout')['R15']:+.3f}). The selected stocks lag the market from day 5 to day 15.")
    w(f"- Break-even TP share for 1.25 / 2.0 is 38.5% of resolved exits. Holdout at 15 days sits at "
      f"{100 * g(win, period='holdout')['tp15'] / (g(win, period='holdout')['tp15'] + g(win, period='holdout')['sl15']):.1f}%; "
      f"Design at {100 * g(win, period='design')['tp15'] / (g(win, period='design')['tp15'] + g(win, period='design')['sl15']):.1f}%.")
    w("")
    w(f"**Overfitting tests:** R1 grid Design vs Holdout Sharpe Spearman = {meta_ab.get('r1_spearman_design_vs_holdout'):+.2f}. "
      f"Deflated Sharpe of the Design pick: SR {dsr.get('sr_annual'):.2f} against an expected-max-of-noise SR0 of "
      f"{dsr.get('sr0_annual'):.2f} over {dsr.get('trials')} trials → DSR probability {dsr.get('dsr_probability'):.2f} "
      f"(PSR vs 0: {dsr.get('psr_vs_zero'):.2f}).")
    w("")
    gg = grid[["sl", "tp", "v", "sharpe_design", "sharpe_holdout"]].sort_values("sharpe_design", ascending=False).head(8)
    w(md(gg, None, {"v": "{:.0f}"}))
    w("")
    w("Yearly Sharpe, 5-day vs 15-day (no ML, no caps):")
    w("")
    w(md(yearly.pivot(index="year", columns="hold", values="sharpe").reset_index().rename(columns={5: "5d Sharpe", 15: "15d Sharpe"}),
         None, {"year": "{:.0f}"}))
    w("")
    w("### 1.2 Entry-filter decay: `_BASE_SCANNER` vs `_REFINED_SCANNER`")
    w(f"Phase 1 only (no NLP / ML), long side, every labelled candidate at the production 5-day barriers. "
      f"Matched random baseline per symbol × period. The five masks on the {fmeta['base_long_labelled']} base candidates "
      f"reproduce the refined set exactly ({fmeta['reconstruction_matches']}/{fmeta['refined_in_cache']}).")
    w("")
    w(md(ft, ["variant", "n_design", "mean_R_design", "lift_R_design", "t_design", "n_holdout", "mean_R_holdout",
              "lift_R_holdout", "t_holdout"],
         {"n_design": "{:.0f}", "n_holdout": "{:.0f}", "mean_R_design": "{:+.3f}", "mean_R_holdout": "{:+.3f}",
          "lift_R_design": "{:+.3f}", "lift_R_holdout": "{:+.3f}"}))
    w("")
    d = fdec["lift_R"]
    w(f"**Decomposition of refined's Design → Holdout lift drop ({d['refined_drop']:+.3f} R):**")
    w(f"- Structural regime change of the raw dip signal: {d['structural_drop_base']:+.3f} R "
      f"({100 * d['share_structural']:.0f}%).")
    w(f"- Decay of the filter premium: {d['filter_premium_design']:+.3f} → {d['filter_premium_holdout']:+.3f} R "
      f"({100 * d['share_filter_overfit']:.0f}%).")
    w(f"- In mean-R terms the drop is {100 * fdec['mean_R']['share_filter_overfit']:.0f}% filter decay; the base signal's "
      f"mean R was flat across periods.")
    w("- Only the half-life band improved base in both periods, and Holdout lift stayed negative even with it. "
      "`natr_min 1.75` made Holdout worse than base.")
    w("")
    w("### 1.3 Pure alpha vs beta horizon curve")
    w("Open-to-open forward return from the entry bar to the same slot h sessions later; excess vs SPY, vs the "
      "stock's sector ETF, and the beta-adjusted sector residual. Gross of costs (a round trip costs about 10 bps). "
      "t is clustered by entry week (h ≤ 5) or month (h > 5).")
    w("")
    for st_ in ("refined", "refined taken (NLP + ML)", "base", "random (matched to refined)"):
        sub = ht[ht["set"] == st_]
        w(f"**{st_}**")
        w("")
        w(md(sub, ["period", "h", "n", "raw_bps", "ex_spy_bps", "ex_spy_t", "ex_sector_bps", "ex_sector_t",
                   "resid_beta_sector_bps", "resid_beta_sector_t"],
             {"h": "{:.0f}", "n": "{:.0f}", "raw_bps": "{:+.1f}", "ex_spy_bps": "{:+.1f}", "ex_sector_bps": "{:+.1f}",
              "resid_beta_sector_bps": "{:+.1f}"}))
        w("")
    w("**Selection alpha (signal minus matched random, bps; t from independent-sample SEs):**")
    w("")
    piv = hs.pivot_table(index=["set", "period", "h"], columns="measure", values=["selection_alpha_bps", "t"]).reset_index()
    piv.columns = [" ".join(c).strip() if isinstance(c, tuple) else c for c in piv.columns]
    w(md(piv, None, {"h": "{:.0f}"}))
    w("")
    w(f"**Verdict:** {sig_pos} refined holdout cells show positive excess with t ≥ 2. The significant cells are "
      f"*negative* at +1 session (the dip keeps falling the next day). There is no positive idiosyncratic alpha at "
      f"any horizon post-2023.")
    w("")

    # ---------------- Task 2 ------------------------------------------------------------------------------------------
    w("---")
    w("## 2. Feasibility of ~30% CAGR")
    w("")
    w("### 2.1 Leverage, Kelly and drawdown risk (realised returns)")
    w(f"Kelly multiple = (μ − T-bill) / σ² applied to the 1%/R book (μ, σ from that period's daily equity). "
      f"Design-stable config (pre-registered: highest minimum yearly Design Sharpe in the R1 grid) = "
      f"{lmeta['design_stable_pick']['sl']}/{lmeta['design_stable_pick']['tp']}/{lmeta['design_stable_pick']['v']}d "
      f"(minimum yearly Design Sharpe {lmeta['design_stable_pick']['min_year_sharpe']:.2f}). It is the same cell R1 picked.")
    w("")
    w(md(lb, ["config", "period", "cagr%", "maxdd%", "sharpe", "avg_lev", "mu_ann", "vol_ann", "excess_vs_tbill",
              "kelly_mult", "kelly_risk_pct", "kelly_growth_excess"],
         {"mu_ann": "{:+.3f}", "vol_ann": "{:.3f}", "excess_vs_tbill": "{:+.3f}", "kelly_mult": "{:+.2f}",
          "kelly_risk_pct": "{:+.2f}", "kelly_growth_excess": "{:.3f}"}))
    w("")
    w("Risk sweep (idle cash in T-bills, margin TB3MS + 1.5%):")
    w("")
    w(md(lsw[lsw["lev_cap"].astype(str).isin(["none", "4.0"])],
         ["config", "risk_pct", "lev_cap", "cagr%_design", "maxdd%_design", "cagr%_holdout", "maxdd%_holdout",
          "sharpe_holdout", "cagr%_full", "maxdd%_full", "calmar_full", "avg_lev_full"], {"risk_pct": "{:.1f}"}))
    w("")
    w("Block-bootstrap (10-day blocks, 3-year paths, 2,000 draws; 4x cap) of the realised daily returns:")
    w("")
    w(md(lmc, ["config", "resampled_period", "risk_pct", "p_dd_gt_20", "p_dd_gt_30", "p_dd_gt_50", "median_maxdd",
               "median_cagr", "p05_cagr", "p_cagr_ge_30"], {"risk_pct": "{:.0f}", **{c: "{:.2f}" for c in
               ("p_dd_gt_20", "p_dd_gt_30", "p_dd_gt_50", "median_maxdd", "median_cagr", "p05_cagr", "p_cagr_ge_30")}}))
    w("")
    hit = lmc[(lmc["resampled_period"] == "full") & (lmc["p_cagr_ge_30"] >= 0.15)]
    w(f"Leverage multiplies the mean and the variance together. With Holdout excess return ≤ 0, Kelly is ≤ 0 "
      f"(optimal long size zero). Even on full-period returns, which include the in-sample design years, every "
      f"configuration with at least a 15% chance of 30% CAGR over 3 years carries a "
      f"{100 * hit['p_dd_gt_30'].min():.0f}–{100 * hit['p_dd_gt_30'].max():.0f}% chance of a > 30% drawdown and a "
      f"{100 * hit['p_dd_gt_50'].min():.0f}–{100 * hit['p_dd_gt_50'].max():.0f}% chance of > 50%.")
    w("")
    w("### 2.2 The feasibility equation")
    w(f"Geometric CAGR ≈ r_f + S·σ − σ²/2 (r_f = {fmeta2['rf']:.0%}). For a target g the least-volatility solution is "
      f"σ = S − √(S² − 2(g − r_f)), which needs S ≥ √(2(g − r_f)): **{fmeta2['kelly_min_sharpe_30']:.2f} for 30%**, "
      f"{fmeta2['kelly_min_sharpe_20']:.2f} for 20%, at full Kelly with ruinous drawdowns. Adding a drawdown budget "
      f"(GBM Monte Carlo, 5 years):")
    w("")
    w(md(fneed, None, {"target_cagr": "{:.0%}", "maxdd_cap%": "{:.0f}", "confidence": "{:.0%}", "vol_at_min": "{:.1%}"}))
    w("")
    w(f"Trade-level translation, using the measured trade σ_R = {fmeta2['sd_R']:.2f}. Annual Sharpe ≈ (mean_R / σ_R)·√N "
      f"for independent trades, which is the most generous case. Cost in R per bp of round trip = "
      f"{fmeta2['cost_R_per_bp_rt']:.4f} (median stop {100 * fmeta2['median_stop_pct']:.1f}% of price). A negative cost "
      f"ceiling means the gross edge is too small even at zero cost:")
    w("")
    w(md(freq[freq["trades_per_year"].isin([67, 150, 300, 600, 1200])], None,
         {"target_cagr": "{:.0%}", "maxdd_cap%": "{:.0f}", "trades_per_year": "{:.0f}", "required_net_mean_R": "{:.3f}",
          "risk_pct_per_trade": "{:.2f}", "rt_cost_ceiling_bps_at_design_gross": "{:+.0f}",
          "rt_cost_ceiling_bps_at_holdout_gross": "{:+.0f}"}))
    w("")
    w(f"**What the architecture measures:**")
    w(f"- Holdout: {ms['holdout']['trades_per_year']:.0f} trades/yr, net mean {ms['holdout']['mean_R_net']:+.3f} R "
      f"(gross {ms['holdout']['mean_R_gross']:+.3f}), trade Sharpe {ms['holdout']['trade_sharpe']:.3f} → annual "
      f"≈ {ms['holdout']['implied_annual_sharpe_indep']:.2f}.")
    w(f"- Design (in-sample): {ms['design']['trades_per_year']:.0f} trades/yr, {ms['design']['mean_R_net']:+.3f} R → "
      f"≈ {ms['design']['implied_annual_sharpe_indep']:.2f}.")
    w(f"- **Neither satisfies a 30% row.** For the 30% target, the holdout gross edge per trade is below the "
      f"required net edge at every N ≤ 600, even at zero cost. Raising leverage on a Sharpe-< 1 or zero-alpha stream raises σ, so the −σ²/2 drag "
      f"term grows faster than S·σ, and drawdown probability rises without CAGR following.")
    w("")
    w("### 2.3 Path A: capital efficiency and overlays")
    w("Alpha / beta: daily OLS of the account on SPY, Newey-West (5) t. The 20 bps column re-labels Sleeve 1 at "
      "10 bps per side.")
    w("")
    w(md(pa, ["stack", "period", "cagr%", "maxdd%", "sharpe", "calmar", "alpha_ann%", "alpha_t", "beta", "r2",
              "s2_trades", "cagr%_20bps", "sharpe_20bps"], {"s2_trades": "{:.0f}", "alpha_ann%": "{:+.2f}"}))
    w("")
    w("Calendar 2022 (SPY's −24.5% drawdown year):")
    w("")
    w(md(pa22, None, {"maxdd_2022%": "{:+.1f}", "ret_2022%": "{:+.1f}"}))
    w("")
    w(f"- **Passive beta vs true alpha:** every stack above ~11% CAGR has beta ≥ 0.95 and alpha t near zero; the "
      f"return is SPY's.")
    w(f"- **Tactical alpha:** it shows up only in the low-beta T-bill stacks, and even there alpha t is ≤ "
      f"{max(dual_f['alpha_t'], g(pa, stack='Sleeve 1 + T-bill sweep', period='full')['alpha_t']):.2f}.")
    w(f"- **Sleeve 2's contribution** ({int(dual_h['s2_trades'])} Holdout trades, all on two VIX ≥ 50 episodes, every one "
      f"a target hit) lifts Holdout CAGR from {g(pa, stack='Sleeve 1 + T-bill sweep', period='holdout')['cagr%']:.1f}% to "
      f"{dual_h['cagr%']:.1f}%. The VIX ≥ 35 sensitivity tier shows the cost of loosening the rule: 2022 stop-outs and a "
      f"{g(pa, stack='Dual sleeve (S1 + S2 vix35) + T-bill', period='design')['maxdd%']:.0f}% Design MaxDD.")
    w("")
    w("### 2.4 Path B: other signal paradigms on the cached data")
    w("Pre-registered specifications, no parameter search. Design gate: alpha / lift t ≥ 2 on Design before the single "
      "Holdout check. Holdout values for specs that fail the gate are shown for diagnosis only.")
    w("")
    w("**B1 strength continuation (long the z ≥ +2 crosses, SL 1.25 / TP 2.0 / 10d):**")
    w("")
    w(md(b1, None, {c: "{:.0f}" for c in ("n_design", "n_holdout")} | {c: "{:+.3f}" for c in
         ("mean_R_design", "lift_R_design", "mean_R_holdout", "lift_R_holdout", "random_R_design", "random_R_holdout")}))
    w("")
    w(md(b1h, ["period", "h", "n", "raw_bps", "ex_spy_bps", "ex_spy_t", "ex_sector_bps", "ex_sector_t"],
         {"h": "{:.0f}", "n": "{:.0f}"}))
    w("")
    w("**B2 12-1 cross-sectional momentum (top 10 of 85, monthly, 5 bps/side on turnover).** Survivorship-biased "
      "universe; the equal-weight universe is the fair benchmark:")
    w("")
    w(md(b2, ["period", "cagr%", "maxdd%", "sharpe", "ew_universe_cagr%", "spy_cagr%", "excess_vs_EW_monthly%",
              "t_vs_EW", "excess_vs_SPY_monthly%", "t_vs_SPY"]))
    w("")
    w("**B3 gap drift / PEAD proxy (1D: open ≥ 1.5 ATR above the prior close, close > open, volume ≥ 2× the 20d "
      "median; buy the next open, fixed horizon):**")
    w("")
    w(md(b3, None, {"h": "{:.0f}", "n": "{:.0f}", "raw_bps": "{:+.0f}", "ex_spy_bps": "{:+.0f}", "ex_sector_bps": "{:+.0f}"}))
    w("")
    w("**B4 positive non-vetoed news on refined dips** (Phase 2 scores are cached only for the 921 refined "
      "candidates, so PEAD on momentum events cannot be scored offline):")
    w("")
    w(md(b4, None, {c: "{:.0f}" for c in ("n_design", "n_holdout")} | {c: "{:+.3f}" for c in
         ("mean_R_design", "lift_R_design", "mean_R_holdout", "lift_R_holdout")}))
    w("")
    w("**B5 mean-reversion + momentum blend** (50/50 after matching volatility on Design only):")
    w("")
    w(md(b5))
    w("")
    w("**Turnover / cadence: refined (NLP-passed) candidates with shorter holds:**")
    w("")
    w(md(tv, None, {"hold_sessions": "{:.0f}", "rt_cost_bps": "{:.0f}", "n_design": "{:.0f}", "n_holdout": "{:.0f}",
                    "gross_bps_design": "{:+.1f}", "gross_bps_holdout": "{:+.1f}", "net_mean_R_design": "{:+.3f}",
                    "net_mean_R_holdout": "{:+.3f}"}))
    w("")
    w("**Local data inventory** (`data/cache`):")
    w("")
    w(md(inv, None, {"symbols": "{:.0f}", "rows_median": "{:.0f}"}))
    w("")
    w(f"Path B verdict:")
    w(f"- Nothing clears the Design gate.")
    w(f"- Strength continuation has no lift.")
    w(f"- Momentum's Design excess over equal-weight is t = {g(b2, period='design')['t_vs_EW']:.2f}; its Holdout CAGR "
      f"({g(b2, period='holdout')['cagr%']:.0f}%) is mostly mega-cap beta in a survivor universe.")
    w(f"- The gap-drift proxy is the only spec with the same positive sign and t ≈ 2 in both periods, which makes it "
      f"a research lead, not a deployable edge.")
    w(f"- Cadence: 1–2 day holds have ~±10 bps gross edge per trade, which 10–20 bps costs erase.")
    w(f"- Data: only 1H (from 2020-07) and 1D (from 2018-10) bars exist locally. Nothing finer, and nothing earlier "
      f"for 1H.")
    w("")
    w("### 2.5 Path C: universe breadth")
    ic = pcm["ic"]
    w(f"Measured inputs:")
    w(f"- Average pairwise daily correlation of the 85 names: {pcm['avg_pair_corr_daily']:.2f} "
      f"({pcm['avg_pair_corr_ex_market']:+.3f} after removing the equal-weight market).")
    w(f"- Average hold: {pcm['avg_hold_sessions']:.1f} sessions.")
    w(f"- Candidates: {pcm['candidates_per_stock_year']:.2f} per stock-year.")
    w(f"- Ranking IC of the stretch (−z) vs 5-day sector-excess return: {ic['design|-zscore']['IC']:+.3f} on Design "
      f"(t {ic['design|-zscore']['t']:.2f}) and {ic['holdout|-zscore']['IC']:+.3f} on Holdout "
      f"(t {ic['holdout|-zscore']['t']:.2f}). Positive but not significant.")
    w("")
    w("Projection: Sharpe ≈ s_trade·√N_eff, N_eff = N / (1 + (k − 1)ρ), k = concurrent positions. Long-only uses ρ = raw "
      "correlation; sector-hedged uses the ex-market ρ and the measured per-trade sector-excess Sharpe (5-day).")
    w("")
    w(md(pc, None, {"universe": "{:.0f}", "trades_per_year": "{:.0f}", "avg_concurrent": "{:.1f}", "N_eff_long": "{:.0f}",
                    "N_eff_hedged": "{:.0f}", "trade_sharpe_long": "{:+.3f}", "trade_sharpe_sector_hedged": "{:+.3f}"}))
    w("")
    w("Score quintiles (5 = deepest stretch), 5-day barriers, matched-random lift:")
    w("")
    w(md(pcq, None, {"stretch_quintile(5=deepest)": "{:.0f}", "n": "{:.0f}", "mean_R": "{:+.3f}", "lift_R": "{:+.3f}"}))
    w("")
    w("Path C verdict:")
    w("- Breadth multiplies whatever per-trade edge exists.")
    w("- With Holdout inputs, a 500-name long-only version projects to Sharpe ≈ "
      f"{g(pc, period_inputs='holdout', universe=500)['annual_sharpe_long']:.2f}. The sector-hedged version is "
      f"negative, because the selected stocks underperform their sectors.")
    w("- Top-decile selection only helps with a real IC, and the quintile table is non-monotonic.")
    w(f"- Expansion needs survivorship-free constituents, 1H and 1D bars for 300–500 names (online Alpaca, not in "
      f"this cache), and news coverage. At the measured {pcm['candidates_per_stock_year']:.2f} candidates per "
      f"stock-year, a Gemini-scored Phase 2 layer would score about {pcm['candidates_per_stock_year'] * 500:,.0f} "
      f"candidates a year for 500 names.")
    w("- **None of that is worth paying for until a signal shows a significant hedged IC on longer history.**")
    w("")
    w("---")
    w("## Method notes and caveats")
    w("- Design (2021-01-04 → 2023-12-29) drove every rule here. Holdout numbers are diagnostic. The brief itself "
      "quoted Holdout findings, so the Holdout is not untouched.")
    w("- **Survivorship:** the universe is 85 of today's large caps. Random-entry drift and momentum returns are "
      "inflated by it; lift vs matched random partly cancels it.")
    w("- **Independence:** the trade-level Sharpe translations assume independent trades, which is optimistic. The "
      "simulator's daily-equity Sharpe is the realised figure.")
    w("- The Sleeve 2 events were generated by `main.py --profile capitulation_etf` (outputs kept in "
      "`outputs/research/cagr30/`) and mapped onto the 1H clock: entry at the session's first bar, exit at the exit "
      "session's last bar.")
    w("- Reproduce with `python research/cagr30_diagnostic.py` (about 4 minutes; tables in `outputs/research/cagr30/`).")
    REPORT.write_text("\n".join(L) + "\n")
    print(f"wrote {REPORT}")


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
SECTIONS = ("ablation", "filters", "horizon", "leverage", "feasibility", "pathA", "pathB", "pathC")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="forensic diagnostics + 30% CAGR feasibility (research only)")
    ap.add_argument("--section", nargs="+", default=["all"], choices=["all", *SECTIONS])
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    todo = SECTIONS if "all" in a.section else tuple(a.section)
    t0 = time.time()
    if not a.report_only:
        ref, base = states()
        for sec in todo:
            t = time.time()
            fn = globals().get(f"section_{sec}")
            if fn is None:
                print(f"[{sec}] not implemented yet")
                continue
            fn(ref, base) if sec in ("filters", "horizon", "pathB", "pathC") else fn(ref)
            save("timestamp", {"section": sec, "utc": pd.Timestamp.now("UTC").isoformat()})
            print(f"[{sec}] done in {time.time() - t:.0f}s", flush=True)
    if "write_report" in globals():
        write_report()
    print(f"total {time.time() - t0:.0f}s")
