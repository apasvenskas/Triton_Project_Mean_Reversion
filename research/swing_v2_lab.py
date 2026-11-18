"""
Project Trident - swing v2 research lab (DESIGN-ONLY selection, one final holdout read).

The scanner, NLP layer and paths are built once with the production code (main.py's functions); every
barrier / cap / ML / filter variant is then re-labelled with evaluate_events and simulated with the portfolio
simulator. Selection functions only ever see period == "design" rows: `design_only()` drops the rest before a
single metric is computed. The holdout is read by `final_read()` alone, for the configurations fixed in advance.

Pre-registered selection rules (written before any sweep result existed)
    R1  barrier grid (SL x TP x hold): objective = design daily-MTM Sharpe at 1%/R, no idle yield, no caps,
        no ML. The pick is the cell with the highest NEIGHBOUR-AVERAGED Sharpe (mean over the cell and its +/-1
        grid steps), not the single best cell - a plateau, not a spike.
    R2  exit variants (milestones, armed trail, hybrid TP) on the R1 geometry: adopted only if the design Sharpe
        improves by >= 1 week-cluster bootstrap SE AND design mean R does not fall.
    R3  portfolio caps: the simplest cap set (largest cap) whose design MaxDD <= 12% at 1%/R and whose Sharpe is
        within 0.05 of the best cap set.
    R4  ML guardrail: minimal model (<= 5 sign-stable features, chosen on design) must beat no-ML by >= 2 SE on
        design OOF (sized R minus flat R, week-cluster bootstrap) - else USE_ML = False.
    R5  regime / catalyst filters: each filter must improve design mean R by >= 2 SE (paired week-cluster
        bootstrap of the kept-minus-all difference) and keep >= 60% of design trades - else not used.
"""
from __future__ import annotations

import dataclasses
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import main as trident  # noqa: E402
from backtest.portfolio_sim import PortfolioSimParams, equity_metrics, scorecard, simulate_portfolio  # noqa: E402
from backtest.triple_barrier_engine import (LABELLED_EXITS, SLOT_STRIDE, BarrierParams, CostParams,  # noqa: E402
                                            PortfolioParams, apply_portfolio_caps, evaluate_events, prepare_path,
                                            sample_baseline, summarize)
from data.alpaca_loader import AlpacaLoader, load_vix_daily  # noqa: E402
from features.nlp_catalyst_stub import CatalystScorer  # noqa: E402
from models.ml_pipeline_stub import pipeline_from_config  # noqa: E402

STATE_FILE = ROOT / "outputs" / "research" / "swing_v2_state.pkl"
DESIGN_WINDOW = (config.START_DATE, config.DESIGN_END + " 23:59")
HOLDOUT_WINDOW = ("2024-01-01", config.END_DATE + " 23:59")
FULL_WINDOW = (config.START_DATE, config.END_DATE + " 23:59")
N_BOOT = 1000


# --------------------------------------------------------------------------------------
# State: scanner candidates + NLP annotations + paths, built once with the production code
# --------------------------------------------------------------------------------------
def build_state(profile: str = "refined", min_dollar_volume: Optional[float] = None, rebuild: bool = False,
                state_file: Path = STATE_FILE, scanner_overrides: Optional[dict] = None, use_llm: bool = True) -> dict:
    if state_file.is_file() and not rebuild:
        with open(state_file, "rb") as fh:
            st = pickle.load(fh)
        if (st.get("profile") == profile and st.get("min_dollar_volume") == min_dollar_volume
                and st.get("scanner_overrides") == scanner_overrides and st.get("use_llm", True) == use_llm):
            return st
    params = config.SCANNER_PROFILES[profile]
    if min_dollar_volume is not None:
        params = dataclasses.replace(params, min_dollar_volume=min_dollar_volume)
    if scanner_overrides:
        params = dataclasses.replace(params, **scanner_overrides)
    symbols = list(config.UNIVERSE)
    fetch_start = (pd.Timestamp(config.START_DATE) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    daily_start = (pd.Timestamp(config.START_DATE) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS_DAILY)).strftime("%Y-%m-%d")
    loader = AlpacaLoader(None, None, cache_dir=config.DATA_CACHE_DIR, offline=True, feed=config.DATA_FEED,
                          adjustment=config.DATA_ADJUSTMENT, intraday_minutes=config.INTRADAY_FETCH_MINUTES,
                          alpaca_daily_start=config.ALPACA_DAILY_HISTORY_START)
    bars_1h, bars_1d = trident.load_market_data(loader, symbols, fetch_start, config.END_DATE, False,
                                                daily_start=daily_start, need_1h=True)
    vix = load_vix_daily(config.VIX_CACHE_FILE, refresh=False)
    features, cands, eligible = trident.scan_universe(symbols, bars_1h, bars_1d, params, config.START_DATE,
                                                      config.END_DATE, vix_daily=vix, daily_core_start=fetch_start)
    period_of = trident.make_period_fn(config.DESIGN_END)
    cands["period"] = cands["signal_session"].map(period_of)
    cands["cap_group"] = cands["symbol"].map(config.cap_group_for)
    paths = {s: prepare_path(bars_1h[s], "1H") for s in features if s in bars_1h}
    ets = []
    for rec in cands.itertuples(index=False):
        pth = paths[rec.symbol]
        s_idx = pth.sessions.get_indexer([pd.Timestamp(rec.entry_session)])[0]
        i0 = pth.index_by_key.get(int(s_idx * SLOT_STRIDE + rec.entry_slot)) if s_idx >= 0 else None
        ets.append(pd.Timestamp(pth.ts[i0]) if i0 is not None else pd.Timestamp(rec.signal_ts) + pd.Timedelta(hours=1))
    cands["entry_ts"] = ets
    scorer = CatalystScorer(use_llm=use_llm, api_key="offline", offline=True, veto_mode="refined",
                            prompt_version=config.NLP_PROMPT_VERSION)
    scorer._call_gemini = lambda payload: (_ for _ in ()).throw(RuntimeError("research lab never calls Gemini"))
    cands = scorer.annotate_events(cands)
    # market context known at the signal: SPY close vs its 200-session SMA as of the PREVIOUS session close
    spy_d = bars_1d["SPY"]["close"].astype(float)
    spy_ctx = (spy_d / spy_d.rolling(200, min_periods=150).mean() - 1.0).shift(1)
    sess = pd.to_datetime(cands["signal_session"]).dt.normalize()
    spy_ctx.index = pd.to_datetime(spy_ctx.index).normalize()
    cands["spy_vs_sma200"] = sess.map(spy_ctx).astype(float).to_numpy()
    st = {"profile": profile, "min_dollar_volume": min_dollar_volume, "scanner_overrides": scanner_overrides,
          "use_llm": use_llm, "params": params, "cands": cands, "paths": paths,
          "spy_path": prepare_path(bars_1h["SPY"], "1H"), "features": features, "eligible": eligible,
          "period_of_cut": config.DESIGN_END}
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with open(state_file, "wb") as fh:
        pickle.dump(st, fh)
    return st


# --------------------------------------------------------------------------------------
# One configuration
# --------------------------------------------------------------------------------------
@dataclasses.dataclass
class Config:
    name: str
    barriers: BarrierParams
    portfolio: PortfolioParams = dataclasses.field(default_factory=PortfolioParams)
    use_ml: bool = False
    ml_features: Optional[tuple] = None          # None = production default features
    filters: Dict[str, float] = dataclasses.field(default_factory=dict)
    cost_bps_per_side: float = 5.0
    exit_cost_on_fill: bool = False


def filter_mask(ev: pd.DataFrame, filters: Dict[str, float]) -> pd.Series:
    m = pd.Series(True, index=ev.index)
    for k, v in (filters or {}).items():
        if k == "vix_min":
            m &= ev["vix_level"].astype(float) > v
        elif k == "vix_max":
            m &= ev["vix_level"].astype(float) <= v
        elif k == "spy_trend_min":
            m &= ev["spy_vs_sma200"].astype(float).fillna(0.0) > v
        elif k == "require_news":
            m &= ev["has_news"].astype(bool) == bool(v)
        elif k == "zscore_max":
            m &= ev["zscore"].astype(float) <= v
        else:
            raise KeyError(f"unknown filter {k}")
    return m


def label_events(st: dict, cfg: Config, design_only_ml: bool = True) -> pd.DataFrame:
    """Barrier-label every candidate and form the taken set (NLP veto, optional ML, filters, caps)."""
    cands = st["cands"].copy()
    cp = CostParams(cfg.cost_bps_per_side, exit_cost_on_fill=cfg.exit_cost_on_fill)
    cands["p_confirm"], cands["ml_confirmed"], cands["size_mult"] = 1.0, True, 1.0
    cands["filter_pass"] = filter_mask(cands, cfg.filters)
    cands["eligible"] = cands["nlp_pass"].astype(bool) & cands["filter_pass"]
    out = evaluate_events(cands, st["paths"], cfg.barriers, cp, eligible_col="eligible", portfolio=None)
    if cfg.use_ml:
        ev = out[out["period"] == "design"].copy() if design_only_ml else out.copy()
        overrides = {"features": tuple(cfg.ml_features)} if cfg.ml_features else {}
        ml = pipeline_from_config(config, use_ml=True, **overrides)
        ev = ml.run_oos(ev)
        out = out.loc[ev.index].copy() if design_only_ml else out
        for c in ("p_confirm", "ml_confirmed", "size_mult", "sized_net_R"):
            out[c] = ev[c]
        out["eligible"] = out["nlp_pass"].astype(bool) & out["ml_confirmed"].astype(bool) & out["filter_pass"]
    out["taken"] = out["base_taken"].astype(bool) & out["eligible"].astype(bool)
    if cfg.portfolio.active:
        out = apply_portfolio_caps(out, cfg.portfolio)
    out.attrs["costs"] = cp
    return out


def design_only(ev: pd.DataFrame) -> pd.DataFrame:
    d = ev[ev["period"] == "design"]
    assert (pd.to_datetime(d["signal_session"]) <= pd.Timestamp(config.DESIGN_END)).all()
    return d


def simulate(st: dict, ev: pd.DataFrame, window, sim: Optional[PortfolioSimParams] = None,
             use_size_mult: Optional[bool] = None):
    sim = sim or PortfolioSimParams()
    if use_size_mult is not None:
        sim = dataclasses.replace(sim, use_size_mult=use_size_mult)
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS)]
    res = simulate_portfolio(tk, st["paths"], st["spy_path"], sim, ev.attrs.get("costs", config.COSTS),
                             start=window[0], end=window[1])
    return res


def quick_metrics(st: dict, ev: pd.DataFrame, window, sim: Optional[PortfolioSimParams] = None) -> dict:
    res = simulate(st, ev, window, sim)
    m = equity_metrics(res.daily_equity, res.equity, start_capital=res.params.initial_capital)
    tk = res.trades[~res.trades["skipped"]]
    r = tk["net_R"].astype(float) * (tk["size_mult"].astype(float) if res.params.use_size_mult else 1.0)
    usd = tk["pnl_usd"]
    week = pd.to_datetime(tk["entry_ts"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.to_period("W").astype(str)
    return {"n": int(len(tk)), "total_R": float(r.sum()), "mean_R": float(r.mean()) if len(r) else np.nan,
            "t_week": float(_cluster_t(r.to_numpy(), week.to_numpy())),
            "pf": float(usd[usd > 0].sum() / -usd[usd < 0].sum()) if (usd < 0).any() else np.inf,
            "win%": 100 * float((usd > 0).mean()) if len(usd) else np.nan,
            "pnl_usd": m["pnl_usd"], "ret%": m["total_return_pct"], "cagr%": m["cagr_pct"], "maxdd%": m["max_dd_pct"],
            "calmar": m["calmar"], "sharpe": m["sharpe"], "sortino": m["sortino"],
            "flat%": 100 * float((res.n_open == 0).mean()), "avg_lev": float(res.gross_lev.mean()),
            "max_lev": float(res.gross_lev.max()), "max_open": int(res.n_open.max()),
            "hold_sess": float(tk["sessions_held"].mean()) if len(tk) else np.nan,
            "daily": res.daily_equity}


def _cluster_t(x: np.ndarray, g: np.ndarray) -> float:
    if len(x) < 3:
        return np.nan
    s = pd.Series(x)
    mu = s.mean()
    sums = (s - mu).groupby(g).sum()
    G = len(sums)
    var = (sums ** 2).sum() / len(x) ** 2 * G / (G - 1)
    return float(mu / np.sqrt(var)) if var > 0 else np.nan


def week_boot_sharpe_se(daily_a: pd.Series, daily_b: pd.Series, n_boot: int = N_BOOT, seed: int = 0) -> float:
    """SE of Sharpe(a) - Sharpe(b) by resampling calendar weeks of paired daily returns."""
    ra, rb = daily_a.pct_change(), daily_b.pct_change()
    df = pd.concat([ra, rb], axis=1, keys=["a", "b"]).dropna()
    wk = pd.to_datetime(df.index).to_period("W").astype(str)
    codes, uniq = pd.factorize(wk)
    rng = np.random.default_rng(seed)
    diffs = []
    A, B = df["a"].to_numpy(), df["b"].to_numpy()
    groups = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([groups[k] for k in pick])
        a, b = A[idx], B[idx]
        sa = a.mean() / a.std(ddof=1) * np.sqrt(252) if a.std(ddof=1) > 0 else 0.0
        sb = b.mean() / b.std(ddof=1) * np.sqrt(252) if b.std(ddof=1) > 0 else 0.0
        diffs.append(sa - sb)
    return float(np.std(diffs, ddof=1))


def week_boot_mean_diff(r_keep: np.ndarray, keep: np.ndarray, week: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
    """Point and SE of mean(r | keep) - mean(r) under a week-cluster bootstrap (paired: same draws)."""
    codes, uniq = pd.factorize(week)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    point = r_keep[keep].mean() - r_keep.mean()
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(uniq), len(uniq))])
        kk = keep[idx]
        if kk.sum() < 5:
            continue
        diffs.append(r_keep[idx][kk].mean() - r_keep[idx].mean())
    return float(point), float(np.std(diffs, ddof=1))


def baseline_lift(st: dict, ev: pd.DataFrame, cfg: Config, period: str) -> dict:
    """Matched random-entry null (main.py's sampler) with the configuration's barrier geometry."""
    tk = ev[ev["taken"] & ev["exit_reason"].isin(LABELLED_EXITS) & (ev["period"] == period)]
    if tk.empty:
        return {}
    period_of = trident.make_period_fn(config.DESIGN_END)
    base_c = sample_baseline(st["features"], tk, st["eligible"], period_of, config.BASELINE_SAMPLES_PER_EVENT,
                             config.RANDOM_SEED)
    cp = ev.attrs.get("costs", config.COSTS)
    b = evaluate_events(base_c, st["paths"], cfg.barriers, cp)
    b = b[b["exit_reason"].isin(LABELLED_EXITS)]
    mult = tk["size_mult"].astype(float) if "size_mult" in tk else 1.0
    m_sized = float((tk["net_R"].astype(float) * mult).mean())
    m_flat = float(tk["net_R"].astype(float).mean())
    return {"mean_R": m_sized, "mean_R_flat": m_flat, "base_mean_R": float(b["net_R"].mean()),
            "lift_R": m_sized - float(b["net_R"].mean()), "lift_R_flat": m_flat - float(b["net_R"].mean()),
            "n_base": int(len(b))}
