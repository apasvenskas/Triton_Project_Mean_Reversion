"""
Project Trident VERSION 2 - orchestrator (v1 profiles unchanged + the v2 long / short books).

Version 2 long + short books (backtest/ls_book.py; one shared capital pool on the SPY daily clock)
    python main.py --offline --profile trident_v2_lo --start 2019-01-02   # v2 long-only = confluence_v1 (regression lock)
    python main.py --offline --profile trident_v2_ls --start 2019-01-02   # frozen v2 long + short book (NOT promoted)
    python main.py --offline --profile trident_v2_ls --cost-stress        # + 10/20/30 bps RT x 100/300 bps borrow matrix
    python main.py --offline --profile etf_rally_fade                     # the v2 ETF short sleeve on its own
    python main.py --offline --profile trident_v3b_regime --start 2019-01-02 --cost-stress   # frozen v3b regime book (research/v3b_regime_lab.py)

    1. Fetch / load cached Alpaca SIP bars (RTH 1H + daily) for the universe, sector ETFs and SPY
    2. Scan each symbol for sector-detrended price dislocations (|z| beyond band, OU half-life, NATR, RVOL)
    3. NLP catalyst layer   (Phase 2 stub: neutral passthrough while USE_LLM=False)
    4. ML layer             (Phase 3, on by default: the gate and sizer are fitted out-of-sample AFTER step 5
                             has labelled every candidate; --no-ml gives confirm-all / 1.0x size)
    5. Triple-barrier audit on the 1H path: +2.0 ATR TP / -1.25 ATR SL / 5-session vertical
    6. Matched random-entry baseline with identical geometry -> lift of the scanner over chance
    7. Diagnostics (design vs holdout) and CSV export to outputs/signals/

Usage
    python main.py                       # full run, fetches anything not cached
    python main.py --offline             # cache only, never calls the API
    python main.py --symbols NVDA AMD    # subset (sector ETFs are added automatically)
    python main.py --timeframe 1D        # scan on daily bars instead of 1H
    python main.py --offline --tag phase1_refined                  # refined filter set (config.ACTIVE_PROFILE)
    python main.py --offline --profile base --tag phase1_base      # original Phase 1 filters, both sides
    python main.py --offline --side both                           # refined filters, long + short
    python main.py --offline --tp-mode retracement_50              # TP = 50% of the swing drop (>= 0.75 ATR)
    python main.py --offline --no-ml                               # Phase 1 + 2 only (ML ablation)
    python main.py --offline --ml-arch ens_linear                  # Phase 3 with another Stage 1 model
    python main.py --offline --vix-guard 40                        # Sleeve 1 + crisis guard: no entry while VIX >= 40

Swing v2 (Sleeve 1 scanner, 15-session hold, one position per sector, no ML; chosen on the design window only)
    python main.py --offline --profile refined_swing_v2            # + portfolio scorecard (T-bill sweep) + cost stress
    python main.py --offline --profile refined_swing_v2 --idle spy_core      # idle capital in SPY instead of T-bills
    python main.py --offline --sl-atr 2.0 --tp-atr 3.0 --vertical-days 20    # barrier overrides on any profile
    python main.py --offline --risk-pct 1.5 --idle tbill --max-leverage 2    # portfolio simulator settings

Sleeve 2 (strategic 1D capitulation & recovery; rule-based, multi-month barriers on the 1D path)
    python main.py --offline --profile capitulation_etf            # Trigger B: VIX >= 50 pierce + curl-down, SPY + sector ETFs
    python main.py --profile capitulation_etf --start 2008-01-01 --daily-start 2005-06-01   # GFC / COVID / 2025 history
    python main.py --offline --profile capitulation_etf --vix-min 40 --vertical-days 60     # lower stress tier, 3-month hold
    python main.py --offline --profile capitulation_stock          # Trigger A: -45% from the 2y peak (SURVIVORSHIP-BIASED)
    python main.py --offline --profile capitulation_stock --max-concurrent 5 --nlp-prompt-version v2_longterm
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
from backtest.portfolio_sim import (combine_sleeves, format_scorecard, restate_costs, scorecard, simulate_portfolio,
                                    sleeve_attribution)
from backtest.triple_barrier_engine import (LABELLED_EXITS, SLOT_STRIDE, TP_MODES, apply_portfolio_caps,
                                            daily_bar_close_ts, evaluate_events, prepare_path, sample_baseline,
                                            summarize)
from data.alpaca_loader import (AlpacaLoader, daily_from_intraday, load_universe_file, load_vix_daily, splice_daily,
                                universe_is_point_in_time, universe_member_mask)
from features.divergence_scanner import (CONFLUENCE_MODES, DAILY_EVENT_MODES, LONGTERM_FEATURE_COLUMNS,
                                         compute_daily_context, compute_symbol_features, generate_candidates)
from features.nlp_catalyst_stub import CatalystScorer
from models.ml_pipeline_stub import ML_ARCHITECTURES, audit_folds, pipeline_from_config, print_ml_report

logger = logging.getLogger("trident")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Project Trident - Phase 1 dislocation scanner + barrier audit")
    p.add_argument("--offline", action="store_true", help="use cached parquet only; never call Alpaca")
    p.add_argument("--refresh", action="store_true", help="ignore cache and refetch everything")
    p.add_argument("--symbols", nargs="+", help="override universe (must exist in config.UNIVERSE or use SPY as sector)")
    p.add_argument("--start", default=config.START_DATE)
    p.add_argument("--end", default=config.END_DATE)
    p.add_argument("--profile", choices=sorted(config.SCANNER_PROFILES) + sorted(config.MULTI_SLEEVE_PROFILES)
                   + sorted(config.V2_BOOK_PROFILES) + sorted(config.V3_BOOK_PROFILES)
                   + sorted(config.V3B_BOOK_PROFILES) + sorted(config.V4_BOOK_PROFILES),
                   default=config.ACTIVE_PROFILE,
                   help=f"scanner filter set from config.SCANNER_PROFILES, or a multi-sleeve book from "
                        f"config.MULTI_SLEEVE_PROFILES (default: {config.ACTIVE_PROFILE})")
    p.add_argument("--with-capitulation", action="store_true",
                   help="multi-sleeve profiles: add the optional sleeves (Sleeve 2 capitulation_etf) to the shared book")
    p.add_argument("--universe-file", default=None,
                   help="CSV universe: symbol[,sector_etf][,start_date,end_date] - point-in-time membership windows "
                        "(a candidate counts only while its symbol was a member); replaces config.UNIVERSE")
    p.add_argument("--min-price", type=float, default=None, help="override the scanner's min_price floor ($)")
    p.add_argument("--min-dollar-volume", type=float, default=None,
                   help="override the scanner's min_dollar_volume floor ($, 20d median)")
    p.add_argument("--tp-mode", choices=list(TP_MODES), default=None,
                   help="fixed_atr: +2.0 ATR | retracement_50: max(0.75 ATR, 50%% of swing drop) | "
                        "hybrid: min(2.0 ATR, retracement_50) | peak_recovery_50: 50%% of the way back to the "
                        "long-term peak (default: the profile's barriers)")
    p.add_argument("--path-timeframe", choices=["1H", "1D"], default=None,
                   help="bars the barriers are raced on (default 1H; 1D for the capitulation profiles)")
    p.add_argument("--vertical-days", type=int, default=None, help="override the time barrier in sessions (Sleeve 2: 60-252)")
    p.add_argument("--sl-atr", type=float, default=None, help="override the stop distance (sl_atr_mult, ATR)")
    p.add_argument("--tp-atr", type=float, default=None, help="override the take-profit distance (tp_atr_mult, ATR)")
    p.add_argument("--cost-bps", type=float, default=None, help="override the all-in cost per side (bps)")
    p.add_argument("--risk-pct", type=float, default=None, help="portfolio sim: %% of equity risked per 1R (default 1.0)")
    p.add_argument("--sizing", choices=["risk", "fixed_slot"], default=None, help="portfolio sim sizing mode")
    p.add_argument("--n-slots", type=int, default=None, help="portfolio sim: slots for --sizing fixed_slot")
    p.add_argument("--idle", choices=["none", "tbill", "spy_core"], default=None,
                   help="portfolio sim: idle capital earns nothing | the 3m T-bill (FRED TB3MS) | is held in SPY")
    p.add_argument("--tbill-apy", type=float, default=None, help="portfolio sim: flat T-bill APY in %% instead of TB3MS")
    p.add_argument("--max-leverage", type=float, default=None, help="portfolio sim: gross leverage cap (0 = none)")
    p.add_argument("--borrow-bps", type=float, default=None,
                   help="v2 books: annual short borrow fee on open short notional, bps (default 100)")
    p.add_argument("--no-portfolio-sim", action="store_true", help="skip the dollar MTM scorecard")
    p.add_argument("--cost-stress", action="store_true", help="add the 10 / 20 / 30 bps round-trip slippage stress")
    p.add_argument("--friction", choices=sorted(config.V4_FRICTION_PRESETS), default=None,
                   help="book profiles: base | realistic | adverse preset (round-trip bps, borrow bps, idle cash)")
    p.add_argument("--vix-min", type=float, default=None,
                   help="override the profile's vix_min_level (Sleeve 2 stress tier, e.g. 35 / 40 / 50)")
    p.add_argument("--vix-guard", type=float, default=None,
                   help="crisis guard (vix_max_for_entry): no entry while VIX is at/above this level")
    p.add_argument("--drawdown-max", type=float, default=None,
                   help="override max_drawdown_from_peak (e.g. -0.45: enter only at least 45%% below the long-term peak)")
    p.add_argument("--cooldown-days", type=int, default=None, help="override signal_cooldown_days (sessions)")
    p.add_argument("--max-concurrent", type=int, default=None, help="portfolio cap on open positions (0 = no cap)")
    p.add_argument("--max-per-sector", type=int, default=None, help="portfolio cap per sector bucket (0 = no cap)")
    p.add_argument("--daily-start", default=None,
                   help="first date of 1D history to load (default: --start minus WARMUP_CALENDAR_DAYS_DAILY)")
    p.add_argument("--nlp-prompt-version", choices=list(config.NLP_PROMPT_VERSIONS), default=None,
                   help="Phase 2 prompt / cache family (default v1; v2_longterm for the capitulation profiles)")
    p.add_argument("--side", choices=["long", "short", "both"], default=None,
                   help="override the profile's trade directions")
    p.add_argument("--timeframe", choices=["1H", "1D"], default=None, help="override the profile's scan timeframe")
    p.add_argument("--use-llm", action="store_true", help="enable Phase 2 Gemini LLM catalyst scoring and veto")
    p.add_argument("--no-llm", action="store_true", help="disable Phase 2 Gemini LLM catalyst scoring (override config.USE_LLM)")
    p.add_argument("--use-ml", action="store_true", help="enable Phase 3 ML confirmation and meta-labeling sizer")
    p.add_argument("--no-ml", action="store_true", help="disable Phase 3 ML (override config.USE_ML) for ablation")
    p.add_argument("--ml-arch", choices=list(ML_ARCHITECTURES), default=config.ML_ARCHITECTURE,
                   help=f"Phase 3 Stage 1 architecture (default: {config.ML_ARCHITECTURE})")
    p.add_argument("--nlp-veto-mode", choices=["refined", "longterm", "none"], default=None,
                   help="NLP veto rule set: refined (Rule 1 & 2, default with v1) | longterm (solvency shield + "
                        "macro-panic adaptation, default with v2_longterm) | none")
    p.add_argument("--verify-ready", action="store_true", help="run strict pre-flight assertions for Phase 3 readiness")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--tag", default=None, help="output file prefix (default: phase1_<profile>)")
    p.add_argument("--cache-dir", default=str(config.DATA_CACHE_DIR))
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stdout)


def make_period_fn(design_end: str, pre_end: str = None):
    """design <= design_end < holdout; sessions before config.START_DATE (only a run started earlier, e.g. the
    confluence sleeves' 2019-2020 robustness window) are labelled "pre"."""
    cut = pd.Timestamp(design_end).normalize()
    pre = pd.Timestamp(pre_end or config.START_DATE).normalize()
    return lambda d: "pre" if pd.Timestamp(d) < pre else ("design" if pd.Timestamp(d) <= cut else "holdout")


# --------------------------------------------------------------------------------------
# Pipeline steps
# --------------------------------------------------------------------------------------
def load_market_data(loader: AlpacaLoader, symbols: List[str], fetch_start, end, refresh: bool,
                     daily_start=None, need_1h: bool = True):
    """1H bars from `fetch_start`; 1D bars from `daily_start` (longer warm-up for the 252d / 504d peaks).

    The {SYM}_1H / {SYM}_1D files the tactical sleeve was built on are only ever read over their original
    window [fetch_start, end]. Older sessions come from AlpacaLoader.get_daily_history - its own {SYM}_1D_EXT
    cache (Alpaca from 2016) plus the pre-2016 fallback - and are spliced in front, re-based onto the
    standard bars, which win wherever both exist. Offline with no extended cache this adds nothing.
    need_1h=False (Sleeve 2 on the 1D path) takes the whole daily history from get_daily_history.
    """
    sectors = sorted({config.sector_etf_for(s) for s in symbols} | {config.MARKET_BENCHMARK})
    tickers = list(dict.fromkeys(symbols + sectors))
    d_start = daily_start or fetch_start
    if need_1h:
        bars_1h = loader.get_universe(tickers, "1H", fetch_start, end, refresh=refresh)
        bars_1d = loader.get_universe(tickers, "1D", fetch_start, end, refresh=refresh)
        if pd.Timestamp(d_start) < pd.Timestamp(fetch_start):
            older = loader.get_daily_universe(list(bars_1d), d_start, end, refresh=refresh, warn_short=False)
            for t, ext in older.items():
                bars_1d[t] = splice_daily(ext, bars_1d[t])
    else:
        bars_1h = {}
        bars_1d = loader.get_daily_universe(tickers, d_start, end, refresh=refresh)
    for t in tickers:
        if t not in bars_1d and t in bars_1h:
            logger.warning("[%s] no daily bars - deriving sessions from RTH 1H bars", t)
            bars_1d[t] = daily_from_intraday(bars_1h[t])
    return bars_1h, bars_1d


def scan_universe(symbols, bars_1h, bars_1d, params, start, end, vix_daily=None, daily_core_start=None,
                  require_1h: bool = True):
    """daily_core_start: date the short-horizon daily context (ATR, NATR, ...) is seeded from - see
    compute_daily_context. require_1h=False lets a daily scan on the 1D path run without 1H bars."""
    features: Dict[str, pd.DataFrame] = {}
    candidates: List[pd.DataFrame] = []
    eligible: Dict[str, pd.Series] = {}
    use_daily = params.scan_timeframe == "1D"
    for sym in symbols:
        if sym not in bars_1d or (require_1h and sym not in bars_1h):
            logger.warning("[%s] missing data - skipped", sym)
            continue
        etf = config.sector_etf_for(sym)
        src = bars_1d if use_daily else bars_1h
        sector = src.get(etf)
        if sector is None:
            logger.warning("[%s] sector ETF %s unavailable - detrending vs %s", sym, etf, config.MARKET_BENCHMARK)
            sector = src.get(config.MARKET_BENCHMARK)
        ctx = compute_daily_context(bars_1d[sym], params.atr_period, params.dollar_volume_window_days,
                                    vix_daily=vix_daily, peak_lookback_days=params.peak_lookback_days,
                                    core_start=daily_core_start)
        f = compute_symbol_features(src[sym], sector, ctx, params, market_bars=src.get(config.MARKET_BENCHMARK))
        features[sym] = f
        c = generate_candidates(sym, f, params, start, end)
        if not c.empty:
            c.insert(2, "sector_etf", etf)
            candidates.append(c)
        s0, e0 = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        if params.signal_mode == "capitulation":
            # random-entry pool for Sleeve 2: any tradeable bar whose barriers can be built (ATR + long-term peak)
            tradeable = pd.Series(np.isfinite(f["lt_swing_peak"].to_numpy(dtype=float)), index=f.index)
        elif params.signal_mode in DAILY_EVENT_MODES:
            # random-entry pool for the confluence / rally_fade sleeves: any liquid, priced, ATR-ready session
            tradeable = pd.Series(np.isfinite(f["atr"].to_numpy(dtype=float)), index=f.index)
            if params.min_price is not None:
                tradeable &= f["close"] >= params.min_price
        else:
            tradeable = f["warm"].fillna(False).astype(bool)
        eligible[sym] = (tradeable & (f["atr"] > 0)
                         & f["natr_14"].between(params.natr_min, params.natr_max)
                         & (f["dollar_vol_med"] >= params.min_dollar_volume)
                         & (f["session"] >= s0) & (f["session"] <= e0))
    cands = pd.concat(candidates, ignore_index=True) if candidates else pd.DataFrame()
    return features, cands, eligible


def universe_status(args, symbols: List[str], loaded: List[str], universe: Optional[pd.DataFrame]) -> dict:
    """Coverage + survivorship status of the universe a run actually traded (printed and kept in the summary)."""
    etfs = set(config.SLEEVE2_ETF_UNIVERSE) | set(config.SLEEVE2_OPTIONAL_ETFS)
    if universe is not None:
        pit = universe_is_point_in_time(universe)
        status = (f"point-in-time membership windows from {Path(args.universe_file).name} ({len(universe)} windows)"
                  if pit else f"static list from {Path(args.universe_file).name}: no membership windows, survivorship "
                              f"status UNKNOWN")
        biased = not pit
    elif all(s_ in etfs for s_ in symbols):
        status, biased = "ETFs only (no survivorship selection)", False
    else:
        status, biased = "static config.UNIVERSE (today's large caps): SURVIVORSHIP-BIASED", True
    missing = sorted(set(symbols) - set(loaded))
    return {"requested": len(symbols), "with_data": len(loaded), "missing": missing[:25], "n_missing": len(missing),
            "status": status, "survivorship_biased": biased}


ENTRY_FILTERS = ("vix_min", "vix_max", "require_news")


def entry_filter_mask(events: pd.DataFrame, filters: Dict[str, float]) -> pd.Series:
    """Event-level entry filters (profile `entry_filters`); every input is known at signal_ts."""
    m = pd.Series(True, index=events.index)
    for k, v in (filters or {}).items():
        if k == "vix_min":
            m &= pd.to_numeric(events["vix_level"], errors="coerce") > v
        elif k == "vix_max":
            m &= pd.to_numeric(events["vix_level"], errors="coerce") <= v
        elif k == "require_news":
            m &= events["has_news"].astype(bool) == bool(v)
        else:
            raise KeyError(f"unknown entry filter {k!r} (supported: {ENTRY_FILTERS})")
    return m


def period_windows(start: str, end: str, design_end: str) -> Dict[str, tuple]:
    """design / holdout / full (full = config.START_DATE onwards, i.e. 2021-2026); plus "pre" when the run starts
    before config.START_DATE (the confluence sleeves' 2019-2020 robustness window)."""
    first_holdout = (pd.Timestamp(design_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    core = max(pd.Timestamp(start), pd.Timestamp(config.START_DATE)).strftime("%Y-%m-%d")
    out = {"design": (core, f"{design_end} 23:59"), "holdout": (first_holdout, f"{end} 23:59"),
           "full": (core, f"{end} 23:59")}
    if pd.Timestamp(start) < pd.Timestamp(config.START_DATE):
        pre_end = (pd.Timestamp(config.START_DATE) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        out = {"pre": (start, f"{pre_end} 23:59"), **out}
    return out


def run_portfolio_scorecards(out: pd.DataFrame, base: pd.DataFrame, paths, clock_path, sim_params, costs,
                             args, quiet: bool = False) -> dict:
    """Dollar MTM scorecard per period (design / holdout / full) for the taken, labelled events."""
    tk_all = out[out["taken"].astype(bool) & out["exit_reason"].isin(LABELLED_EXITS)]
    base_means = {}
    if base is not None and not base.empty:
        b = base[base["exit_reason"].isin(LABELLED_EXITS)]
        base_means = b.groupby("period")["net_R"].mean().to_dict()
        base_means["full"] = float(b["net_R"].mean())
    cards = {}
    for name, (w0, w1) in period_windows(args.start, args.end, config.DESIGN_END).items():
        tk = tk_all if name == "full" else tk_all[tk_all["period"] == name]
        if tk.empty:
            continue
        res = simulate_portfolio(tk, paths, clock_path, sim_params, costs, start=w0, end=w1)
        mult = tk["size_mult"].astype(float) if (sim_params.use_size_mult and "size_mult" in tk) else 1.0
        strat_mean = float((tk["net_R"].astype(float) * mult).mean())
        lift = ({"mean_R": strat_mean, "base_mean_R": base_means[name], "lift_R": strat_mean - base_means[name]}
                if name in base_means else None)
        cards[name] = scorecard(res, clock_path, lift)
        if not quiet:
            print(format_scorecard(name.upper(), cards[name]))
    return cards


# --------------------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------------------
def _fmt_table(rows: List[dict], index_cols: List[str]) -> str:
    if not rows:
        return "  (no events)"
    df = pd.DataFrame(rows).set_index(index_cols)
    pct = [c for c in ("win_rate", "tp_rate", "sl_rate", "vert_rate") if c in df]
    for c in pct:
        df[c] = (df[c] * 100).round(1)
    for c in ("mean_R", "median_R", "lift_R", "base_mean_R"):
        if c in df:
            df[c] = df[c].round(3)
    for c in ("t_naive", "t_week_clustered", "profit_factor", "mean_net_ret_pct", "avg_sessions_held", "avg_tp_atr"):
        if c in df:
            df[c] = df[c].round(2)
    df = df.rename(columns={"win_rate": "win%", "tp_rate": "tp%", "sl_rate": "sl%", "vert_rate": "vb%",
                            "t_week_clustered": "t_clust", "profit_factor": "PF",
                            "mean_net_ret_pct": "ret%", "avg_sessions_held": "days", "avg_tp_atr": "tp_atr"})
    return "\n".join("  " + line for line in df.to_string().splitlines())


def _group_rows(df: pd.DataFrame, keys: List[str], extra=None) -> List[dict]:
    rows = []
    for k, g in df.groupby(keys, observed=True, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        s = summarize(g)
        if s.get("n", 0) == 0:
            continue
        row = dict(zip(keys, k))
        row.update(s)
        if extra:
            row.update(extra(k, g))
        rows.append(row)
    return rows


def print_diagnostics(out: pd.DataFrame, base: pd.DataFrame, args, n_loaded: int) -> dict:
    line = "=" * 108
    taken = out[out["taken"]].copy()
    taken["side"] = np.where(taken["direction"] > 0, "long", "short")
    print("\n" + line)
    p = args.params
    sleeve2 = p.signal_mode == "capitulation"
    path_tf = getattr(args, "path_timeframe", "1H")
    title = "Sleeve 2 capitulation scanner" if sleeve2 else "Phase 1 dislocation scanner"
    print(f" PROJECT TRIDENT | {title} | scan {args.timeframe} | path {path_tf}{' RTH' if path_tf == '1H' else ''} | "
          f"{args.start} -> {args.end} | design <= {config.DESIGN_END}")
    bp = args.barriers
    floor_desc = f"{bp.tp_floor_atr:g} ATR" + (f", {bp.tp_floor_pct:.0%} of entry" if bp.tp_floor_pct else "")
    tp_desc = {"fixed_atr": f"+{bp.tp_atr_mult:g} ATR",
               "retracement_50": f"max({bp.tp_floor_atr:g} ATR, {bp.tp_retrace_frac:g} x swing drop)",
               "hybrid": f"min({bp.tp_atr_mult:g} ATR, max({bp.tp_floor_atr:g} ATR, {bp.tp_retrace_frac:g} x swing drop))",
               "peak_recovery_50": f"max({floor_desc}, {bp.tp_retrace_frac:g} x (long-term peak - entry))"}[bp.tp_mode]
    sl_desc = {"atr": f"-{bp.sl_atr_mult} ATR", "pct": f"-{bp.sl_pct or 0:.0%}",
               "wider": f"-max({bp.sl_atr_mult:g} ATR, {bp.sl_pct or 0:.0%})"}[bp.sl_mode]
    if bp.trailing:
        sl_desc += (f" + trail {bp.trail_atr_mult:g} ATR" if bp.trail_atr_mult is not None else f" + trail {bp.trail_pct:.0%}")
    use_llm = bool(getattr(args, "use_llm", config.USE_LLM))     # main() stores the resolved flags on args
    use_ml = bool(getattr(args, "use_ml", config.USE_ML))
    print(f" barriers: TP [{bp.tp_mode}] {tp_desc} / SL {sl_desc} / "
          f"{bp.vertical_days} sessions | tie-break {bp.tie_break} | "
          f"cost {getattr(args, 'costs', config.COSTS).cost_bps_per_side:g} bps/side | USE_LLM={use_llm} USE_ML={use_ml}")
    if getattr(args, "entry_filters", None):
        print(f" entry filters: {args.entry_filters}")
    overlay = []
    if p.max_drawdown_from_peak is not None or p.min_drawdown_from_peak is not None:
        anchor = f"{p.peak_lookback_days}d" if p.peak_lookback_days else "all-time"
        overlay.append(f"drawdown from {anchor} peak in [{p.min_drawdown_from_peak}, {p.max_drawdown_from_peak}]")
    if p.vix_min_level is not None:
        src = "session high" if p.vix_use_intraday_high else "close"
        overlay.append(f"VIX {src} >= {p.vix_min_level:g}" + (" within 20 sessions + curl-down" if p.require_vix_reversal else ""))
    if p.vix_max_for_entry is not None:
        overlay.append(f"crisis guard: no entry while VIX >= {p.vix_max_for_entry:g}")
    if p.require_trend_stabilization:
        overlay.append(f"close > SMA({p.stabilization_sma_bars})")
    if p.signal_cooldown_days:
        overlay.append(f"cooldown {p.signal_cooldown_days} sessions")
    if sleeve2:
        print(f" profile '{args.profile}': sides {'+'.join(p.directions)} | capitulation mode | NATR {p.natr_min:g}-{p.natr_max:g}% | "
              + " | ".join(overlay))
    else:
        retrace_str = f" | min_retrace {p.min_range_retracement_pct:.2f}" if getattr(p, "min_range_retracement_pct", None) is not None else ""
        print(f" profile '{args.profile}': sides {'+'.join(p.directions)} | |z| {p.z_entry:g}-{p.z_cap if p.z_cap else 'inf'} "
              f"({p.trigger}) | half-life {p.half_life_min_days:g}-{p.half_life_max_days:g}d | NATR {p.natr_min:g}-{p.natr_max:g}% | "
              f"gap_atr long<={p.max_gap_atr_long} short>={p.min_gap_atr_short} | RVOL z {p.rvol_z_min}..{p.rvol_z_max}{retrace_str}")
        if overlay:
            print(" overlays: " + " | ".join(overlay))
    us = getattr(args, "universe_status", None)
    if us:
        print(f" universe: {us['with_data']}/{us['requested']} symbols with data"
              + (f" (missing {us['n_missing']}: {', '.join(us['missing'][:8])}{', ...' if us['n_missing'] > 8 else ''})"
                 if us["n_missing"] else "") + f" | survivorship: {us['status']}")
    pp = getattr(args, "portfolio", None)
    if pp is not None and pp.active:
        print(f" portfolio caps: max {pp.max_concurrent_positions} concurrent | max {pp.max_per_sector} per sector bucket | "
              f"same-bar entries ranked by {pp.priority_col} ({'ascending' if pp.priority_ascending else 'descending'})")
    tk = out[out["taken"] & out["exit_reason"].isin(LABELLED_EXITS)]
    avg_tp = float(tk["tp_dist_atr"].mean()) if len(tk) else bp.tp_atr_mult
    if bp.sl_mode == "atr":
        be = bp.sl_atr_mult / (bp.sl_atr_mult + avg_tp)
        print(f" avg TP distance {avg_tp:.2f} ATR -> break-even TP-vs-SL hit rate (gross, no vertical exits) ~{be*100:.1f}%")
    else:
        print(f" avg TP distance {avg_tp:.2f} ATR")
    survivorship = bool(getattr(args, "survivorship_biased", False))
    if survivorship:
        print(" " + "!" * 106)
        print(" SURVIVORSHIP BIAS: config.UNIVERSE is a 2026 large-cap list. Every stock that fell ~50% and is scanned here")
        print(" is one that survived and stayed large; the delisted, acquired-in-distress and bankrupt names are missing.")
        print(" Single-stock deep-drawdown results below OVERSTATE what was achievable in real time. Trust the ETF sleeve")
        print(" (capitulation_etf: SPY + sector ETFs, no survivorship selection) and point-in-time membership instead.")
        print(" " + "!" * 106)
    print(line)

    base_tk = out["base_taken"] if "base_taken" in out.columns else out["taken"]
    funnel = {
        "symbols_scanned": n_loaded,
        "candidates": int(len(out)),
        "base_taken": int(base_tk.sum()),
        "nlp_vetoed": int((~out["nlp_pass"] & base_tk).sum()) if "nlp_pass" in out.columns else 0,
        "ml_rejected": int((out["nlp_pass"] & ~out["ml_confirmed"] & base_tk).sum()) if "ml_confirmed" in out.columns else 0,
        "no_path": int((out["exit_reason"] == "no_path").sum()),
        **({"cap_blocked": int(out["cap_blocked"].sum())} if "cap_blocked" in out.columns else {}),
        "taken_non_overlapping": int(out["taken"].sum()),
        "taken_censored": int((out["taken"] & (out["exit_reason"] == "censored")).sum()),
    }
    print(" FUNNEL  " + " | ".join(f"{k}={v}" for k, v in funnel.items()))

    base_means = {}
    if base is not None and not base.empty:
        b = base[base["exit_reason"].isin(LABELLED_EXITS)]
        base_means = b.groupby(["period", "direction"])["net_R"].agg(["mean", "count"]).to_dict("index")

    def lift(k, g):
        period, side = k[0], k[1]
        bm = base_means.get((period, 1 if side == "long" else -1))
        if not bm:
            return {}
        return {"base_mean_R": bm["mean"], "lift_R": g.loc[g["exit_reason"].isin(LABELLED_EXITS), "net_R"].mean() - bm["mean"]}

    r_unit = f"the {bp.sl_atr_mult} ATR stop distance" if bp.sl_mode == "atr" else "the initial stop distance"
    print(f"\n TAKEN EVENTS (net of costs, R = multiple of {r_unit})")
    print(_fmt_table(_group_rows(taken, ["period", "side"], extra=lift), ["period", "side"]))
    print("\n ALL PERIODS")
    print(_fmt_table(_group_rows(taken.assign(all="all"), ["all", "side"]), ["all", "side"]))

    if sleeve2:
        # Multi-month holds entered on the same panic days are one bet, not n bets: show how many
        # independent entry clusters stand behind each n (week-clustered t only removes same-week overlap).
        done = taken[taken["exit_reason"].isin(LABELLED_EXITS)]
        ent = pd.to_datetime(done["entry_ts"], utc=True)
        clus = (done.assign(entry_day=ent.dt.strftime("%Y-%m-%d"), entry_month=ent.dt.strftime("%Y-%m"))
                .groupby("period").agg(n=("symbol", "size"), symbols=("symbol", "nunique"),
                                       entry_days=("entry_day", "nunique"), entry_months=("entry_month", "nunique")))
        print("\n ENTRY CLUSTERS (completed taken events; entries sharing a month are close to one observation)")
        print("\n".join("  " + l for l in clus.to_string().splitlines()) if len(clus) else "  (no events)")
        if "cap_blocked" in out.columns and out["cap_blocked"].any():
            uncapped = out[(out["taken"] | out["cap_blocked"])].copy()
            uncapped["side"] = np.where(uncapped["direction"] > 0, "long", "short")
            print("\n BEFORE PORTFOLIO CAPS (taken + cap-blocked events, for reference)")
            print(_fmt_table(_group_rows(uncapped, ["period", "side"]), ["period", "side"]))

    if base is not None and not base.empty:
        b = base[base["exit_reason"].isin(LABELLED_EXITS)].copy()
        b["side"] = np.where(b["direction"] > 0, "long", "short")
        print(f"\n RANDOM-ENTRY BASELINE ({config.BASELINE_SAMPLES_PER_EVENT}x matched by symbol/side/period, same geometry)")
        print(_fmt_table(_group_rows(b, ["period", "side"]), ["period", "side"]))

    design = taken[taken["period"] == "design"].copy()
    print("\n DESIGN-SAMPLE BREAKDOWNS (holdout deliberately hidden - choose filters here only)")
    if design.empty:
        print("  (no design-period events)")
    else:
        design["abs_z"] = design["zscore"].abs()
        buckets = {
            "abs_z": [2.0, 2.5, 3.0, 4.0, np.inf],
            "half_life_days": [0, 0.5, 1, 2, 3, 5.0001],
            "rvol_z": [-np.inf, -1, 0, 1, 2, np.inf],
            "natr_14": [0, 1.5, 2.5, 4, np.inf],
            "gap_atr": [-np.inf, -1, -0.25, 0.25, 1, np.inf],
            "range_retracement_pct": [0, 0.25, 0.40, 0.65, 0.85, 1.0001],
            "drop_from_high_atr": [-np.inf, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf],
            "vix_level": [0, 16, 20, 25, 32, np.inf],
            "vix_zscore_20d": [-np.inf, -0.5, 0.5, 1.5, np.inf],
        }
        if sleeve2:     # the z-score buckets do not describe a capitulation entry
            buckets = {"natr_14": [0, 1.5, 2.5, 4, 6, np.inf],
                       "drawdown_from_lt_peak": [-1.0, -0.65, -0.55, -0.45, -0.30, -0.15, 0.0001],
                       "rebound_from_52w_low": [-0.0001, 0.05, 0.10, 0.20, 0.40, np.inf],
                       "days_since_peak_252d": [-0.5, 21, 63, 126, 189, 252.5]}
        # Long-horizon structure and crisis regimes (same buckets for both sleeves). The crisis-regime table
        # re-cuts vix_level on the [0, 20, 30, 40, 50, inf] edges of vix_regime; the 40+ rows are empty on the
        # design window by construction (max VIX close 37.21), which is why VIX >= 50 stays rule-based.
        longterm = [("drawdown_from_peak_504d", "drawdown_from_peak_504d", [-1.0, -0.50, -0.35, -0.20, -0.10, 0.0001]),
                    ("crisis vix_level regime", "vix_level", [0, 20, 30, 40, 50, np.inf])]
        for label, col, edges in [(c, c, e) for c, e in buckets.items()] + longterm:
            if col not in design.columns:
                continue
            d = design.copy()
            bin_col = label.replace(" ", "_") + "_bin"
            d[bin_col] = pd.cut(d[col], edges, include_lowest=True)
            print(f"\n  by {label}")
            print(_fmt_table(_group_rows(d, ["side", bin_col]), ["side", bin_col]))
        if path_tf == "1H":
            d = design.copy()
            d["entry_hour_et"] = pd.to_datetime(d["entry_ts"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%H:%M")
            print("\n  by entry bar (ET)")
            print(_fmt_table(_group_rows(d, ["side", "entry_hour_et"]), ["side", "entry_hour_et"]))

        if use_llm:
            print("\n  --- PHASE 2: NLP CATALYST BREAKDOWNS (Design Sample) ---")
            if "has_news" in design.columns:
                print("\n  by has_news")
                print(_fmt_table(_group_rows(design, ["side", "has_news"]), ["side", "has_news"]))

            if "catalyst_type" in design.columns:
                print("\n  by catalyst_type")
                print(_fmt_table(_group_rows(design, ["side", "catalyst_type"]), ["side", "catalyst_type"]))

            if "sentiment_score" in design.columns:
                ds = design.copy()
                ds["sentiment_bin"] = pd.cut(ds["sentiment_score"], [-1.0, -0.5, -0.15, 0.15, 0.5, 1.0], include_lowest=True)
                print("\n  by sentiment_score")
                print(_fmt_table(_group_rows(ds, ["side", "sentiment_bin"]), ["side", "sentiment_bin"]))

            if "materiality_score" in design.columns:
                dm = design.copy()
                dm["materiality_bin"] = pd.cut(dm["materiality_score"], [0.0, 0.3, 0.6, 1.0], include_lowest=True)
                print("\n  by materiality_score")
                print(_fmt_table(_group_rows(dm, ["side", "materiality_bin"]), ["side", "materiality_bin"]))

            if "bad_news_absorption" in design.columns:
                print("\n  by bad_news_absorption")
                print(_fmt_table(_group_rows(design, ["side", "bad_news_absorption"]), ["side", "bad_news_absorption"]))

            all_design = out[(out["period"] == "design") & out["exit_reason"].isin(LABELLED_EXITS)].copy()
            if not all_design.empty and "is_structural_thesis_break" in all_design.columns:
                all_design["side"] = np.where(all_design["direction"] > 0, "long", "short")
                print("\n  by is_structural_thesis_break (PRE-VETO on all design candidates)")
                print(_fmt_table(_group_rows(all_design, ["side", "is_structural_thesis_break"]), ["side", "is_structural_thesis_break"]))

    taken["year"] = pd.to_datetime(taken["entry_ts"], utc=True).dt.year
    print("\n BY YEAR (stability check)")
    print(_fmt_table(_group_rows(taken, ["year", "side"]), ["year", "side"]))

    top = (taken[taken["exit_reason"].isin(LABELLED_EXITS)]
           .groupby("symbol")["net_R"].agg(["count", "mean", "sum"]).sort_values("count", ascending=False))
    print("\n MOST ACTIVE SYMBOLS (taken events)")
    print("\n".join("  " + l for l in top.head(12).round(3).to_string().splitlines()))
    print(line)

    summary = {"funnel": funnel}
    for (period, side), g in taken.groupby(["period", "side"]):
        summary[f"{period}_{side}"] = summarize(g)
    for side, g in taken.groupby("side"):
        summary[f"all_{side}"] = summarize(g)
    return summary


def verify_pipeline_readiness(events: pd.DataFrame, news_cache_file: Path, ml=None,
                              phase3_file: Path = None, sleeve2: bool = False, signal_mode: str = "zscore") -> None:
    """Strict pre-flight assertions for Phase 3 readiness; with `ml` (an MLPipeline after run_oos) the
    Phase 3 outputs and the fold audit are verified too. sleeve2=True swaps the z-score scanner
    features (undefined for a capitulation entry) for the capitulation inputs."""
    print("\n" + "=" * 100)
    print(" PROJECT TRIDENT | Phase 3 Pre-Flight Readiness Verification")
    print("=" * 100)

    # 1. Feature completeness assertions
    numeric_features = [
        "zscore", "half_life_days", "natr_14", "rvol_z", "rsi_14",
        "gap_atr", "range_retracement_pct", "drop_from_high_atr",
        "vix_level", "vix_zscore_20d",
        "sentiment_score", "materiality_score", "novelty_score", "is_oversold_overreaction",
        "bad_news_absorption", "absorption_score",
    ]
    if sleeve2:
        numeric_features = ["natr_14", "vix_level", "vix_zscore_20d", "drawdown_from_lt_peak", "lt_swing_peak",
                            "sentiment_score", "materiality_score", "novelty_score", "is_oversold_overreaction"]
    if signal_mode in CONFLUENCE_MODES:           # the inputs the confluence rule actually reads
        numeric_features = ["natr_14", "gap_atr", "vol_ratio", "bar_close_pos", "signal_strength", "dollar_vol_med"]
        numeric_features += ["ret_washout", "mkt_ret_stress"] if signal_mode == "panic_hammer" else []
    if signal_mode in CONFLUENCE_MODES:
        # long-horizon state only feeds the (disabled) meta-labeler here: report warm-up gaps, do not fail on them
        lt = [c for c in LONGTERM_FEATURE_COLUMNS if c in events.columns]
        lt_nan = {c: int(n) for c, n in events[lt].isna().sum().items() if n}
        if lt_nan:
            print(f" [info] long-horizon features not yet warm on {max(lt_nan.values())} events (rule does not read "
                  f"them; ML is off): {lt_nan}")
    else:
        numeric_features = numeric_features + LONGTERM_FEATURE_COLUMNS     # long-horizon drawdown / VIX stress state
    missing_cols = [c for c in numeric_features if c not in events.columns]
    if missing_cols:
        raise AssertionError(f"Missing required numeric feature columns: {missing_cols}")

    nans = events[numeric_features].isna().sum()
    nan_cols = nans[nans > 0].to_dict()
    if nan_cols:
        raise AssertionError(f"NaNs detected in numeric features: {nan_cols}")

    num_df = events[numeric_features].select_dtypes(include=[np.number])
    infs = num_df.apply(lambda s: np.isinf(s).sum())
    inf_cols = infs[infs > 0].to_dict()
    if inf_cols:
        raise AssertionError(f"Infinities detected in numeric features: {inf_cols}")

    print(f" [PASS] Feature Completeness: 0 NaNs and 0 Infs across all {len(numeric_features)} numeric features ({len(events)} rows)")
    if "lt_hist_days" in events.columns and len(events):
        hist = pd.to_numeric(events["lt_hist_days"], errors="coerce")
        w252, w504 = float((hist >= 252).mean()), float((hist >= 504).mean())
        note = "" if w504 >= 0.999 else (" - until a window is full the peak is the high of the history seen so far; "
                                         "an online run fills the extended daily cache ({SYM}_1D_EXT) back to "
                                         "--daily-start / WARMUP_CALENDAR_DAYS_DAILY")
        print(f" [INFO] Long-term window coverage: 252d peak fully warm for {w252:.1%} of candidates, 504d for {w504:.1%} "
              f"(shortest daily history {int(hist.min())} sessions){note}")

    # 2. Temporal integrity: entry_ts > signal_ts for 100% of rows
    sig_ts = pd.to_datetime(events["signal_ts"])
    ent_ts = pd.to_datetime(events["entry_ts"])
    bad_entry = (ent_ts <= sig_ts).sum()
    if bad_entry > 0:
        raise AssertionError(f"Temporal leakage detected: {bad_entry} rows have entry_ts <= signal_ts")

    min_lead = (ent_ts - sig_ts).min()
    print(f" [PASS] Temporal Integrity: entry_ts > signal_ts for 100% of candidates (min lead: {min_lead})")

    # 3. News look-ahead verification
    if news_cache_file.exists():
        news_df = pd.read_parquet(news_cache_file)
        news_violations = 0
        total_articles = 0
        for _, row in news_df.iterrows():
            ent = pd.to_datetime(row["entry_ts"])
            try:
                articles = json.loads(row["articles_json"])
            except Exception:
                continue
            for a in articles:
                total_articles += 1
                pub = pd.to_datetime(a["published_at"])
                if pub >= ent:
                    news_violations += 1
        if news_violations > 0:
            raise AssertionError(f"Look-ahead bias in news cache: {news_violations} articles published at or after entry_ts")
        print(f" [PASS] Zero Look-Ahead Bias: {total_articles} news articles strictly published before entry_ts (0 violations)")
    else:
        print(f" [WARN] News cache file not found at {news_cache_file} (skipped news article audit)")

    # 4. Selection order bug verification: base_taken lock
    if "base_taken" not in events.columns:
        raise AssertionError("base_taken column is missing - selection order bug unfixed")
    expected_taken = events["base_taken"] & events["nlp_pass"].astype(bool) & events["ml_confirmed"].astype(bool)
    if "filter_pass" in events.columns:
        expected_taken = expected_taken & events["filter_pass"].astype(bool)
    capped = "cap_blocked" in events.columns
    if capped:
        expected_taken = expected_taken & ~events["cap_blocked"].astype(bool)
    if not events["taken"].equals(expected_taken):
        raise AssertionError("taken does not match base_taken & nlp_pass & ml_confirmed" + (" & ~cap_blocked" if capped else ""))
    print(f" [PASS] Non-Overlapping Lock: base_taken preserved independently; taken = base_taken & nlp_pass & ml_confirmed"
          f"{' & ~cap_blocked' if capped else ''} ({events['taken'].sum()} taken / {events['base_taken'].sum()} base_taken)")

    # 5. Phase 3 ML: output columns, sizing identities, fold audit and export
    if ml is not None:
        ml_cols = ["p_confirm", "ml_confirmed", "size_mult", "sized_net_R", "sized_net_ret", "ml_fold"]
        missing_ml = [c for c in ml_cols if c not in events.columns]
        if missing_ml:
            raise AssertionError(f"Missing Phase 3 ML columns: {missing_ml}")
        fold = events["ml_fold"].astype(str)
        scored = (fold != "unscored").to_numpy()
        has_span = (events["entry_ts"].notna() & events["exit_ts"].notna()).to_numpy()
        if not (scored == has_span).all():
            raise AssertionError(f"{int((scored != has_span).sum())} labelled candidates have no out-of-sample ML score")
        if events.loc[scored, "p_confirm"].isna().any():
            raise AssertionError("NaN p_confirm on scored candidates")
        conf = events["ml_confirmed"].astype(bool)
        size = events["size_mult"].astype(float)
        fitted = conf & ~fold.str.endswith("_passthrough")
        lo, hi = (1.0, 1.0) if ml.spec.sizer == "flat" else ml.spec.size_range
        if (size[~conf] != 0).any() or not size[fitted].between(lo - 1e-9, hi + 1e-9).all():
            raise AssertionError(f"size_mult must be 0 for rejected and within [{lo}, {hi}] for confirmed events")
        if not (np.allclose(events["sized_net_R"], size * events["net_R"], equal_nan=True)
                and np.allclose(events["sized_net_ret"], size * events["net_ret"], equal_nan=True)):
            raise AssertionError("sized_net_R / sized_net_ret do not equal size_mult * net_R / net_ret")
        print(f" [PASS] Phase 3 ML Columns: {int(conf.sum())}/{len(events)} candidates confirmed; size_mult in "
              f"[{size[fitted].min():.2f}, {size[fitted].max():.2f}] (mean {size[fitted].mean():.3f}) on confirmed, "
              f"0 on rejected; sized_net_R == size_mult * net_R")
        n_folds = audit_folds(ml.folds_, events["signal_ts"], events["entry_ts"], events["exit_ts"], scored,
                              ml.embargo_days)
        print(f" [PASS] ALL {n_folds} FOLDS PASSED ZERO-LEAKAGE AUDIT: no training interval overlaps a validation "
              f"span or embargo; {int(scored.sum())}/{len(events)} candidates scored out-of-sample exactly once")
        if phase3_file is not None:
            if not Path(phase3_file).is_file():
                raise AssertionError(f"Phase 3 export not found: {phase3_file}")
            p3 = pd.read_csv(phase3_file, usecols=ml_cols + ["taken"])
            if (len(p3) != len(events) or not np.allclose(p3["size_mult"], size)
                    or not (p3["taken"].astype(bool).to_numpy() == events["taken"].to_numpy()).all()):
                raise AssertionError(f"{Path(phase3_file).name} does not match the in-memory Phase 3 events")
            print(f" [PASS] Phase 3 Export: {Path(phase3_file).name} holds {len(p3)} rows with the ML columns and "
                  f"the same taken set ({int(p3['taken'].sum())} taken)")
    print("=" * 100)


# --------------------------------------------------------------------------------------
# Multi-sleeve book (config.MULTI_SLEEVE_PROFILES)
# --------------------------------------------------------------------------------------
def sleeve_strength(profile: str, ev: pd.DataFrame) -> pd.Series:
    """Cross-sleeve ranking score for a sleeve without its own `signal_strength` (1 = just at its trigger).
    Sleeve 2 capitulation: the 20d VIX peak over its trigger level (vix_rolling_max_20d / vix_min_level, or the
    close-based max when the profile triggers on closes); anything else ranks at 1.0."""
    p = config.SCANNER_PROFILES.get(profile)
    if p is not None and p.signal_mode == "capitulation" and p.vix_min_level:
        col = "vix_rolling_max_20d" if p.vix_use_intraday_high else "vix_close_max_20d"
        if col in ev.columns:
            return (pd.to_numeric(ev[col], errors="coerce") / float(p.vix_min_level)).fillna(1.0)
    return pd.Series(1.0, index=ev.index)


def run_multi_sleeve(args) -> int:
    """Run every sleeve with its own profile (scanner, barriers, layers), then trade the union out of ONE capital
    pool: backtest.portfolio_sim.combine_sleeves applies the one-position-per-symbol rule across sleeves and the
    profile's global caps (ranked by signal_strength), simulate_portfolio shares equity, margin and idle cash."""
    mp = config.MULTI_SLEEVE_PROFILES[args.profile]
    sleeves = list(mp["sleeves"]) + (list(mp.get("optional_sleeves", ())) if args.with_capitulation else [])
    tag = args.tag or args.profile + ("_cap" if args.with_capitulation else "")
    t0 = time.time()
    events, bases, barriers = {}, [], {}
    for sl in sleeves:
        if config.profile_setting(sl, "path_timeframe", "1H") != "1D":
            logger.error("sleeve %s is not on the 1D path: a shared book needs one clock", sl)
            return 2
        sub = ["--profile", sl, "--tag", f"{tag}__{sl}", "--start", args.start, "--end", args.end, "--no-portfolio-sim"]
        sub += ["--offline"] if args.offline else []
        sub += ["--refresh"] if args.refresh else []
        sub += ["--cost-bps", str(args.cost_bps)] if args.cost_bps is not None else []
        if args.universe_file and sl not in config.SLEEVE2_PROFILES:
            sub += ["--universe-file", args.universe_file]
        for flag, v in (("--min-price", args.min_price), ("--min-dollar-volume", args.min_dollar_volume)):
            if v is not None and sl not in config.SLEEVE2_PROFILES:
                sub += [flag, str(v)]
        print(f"\n>>> sleeve {sl}")
        rc = main(sub)
        if rc not in (0, None):
            logger.error("sleeve %s failed (%s)", sl, rc)
            return rc
        ev = pd.read_csv(config.SIGNALS_DIR / f"{tag}__{sl}_events.csv")
        if "signal_strength" not in ev.columns:
            ev["signal_strength"] = sleeve_strength(sl, ev)
        events[sl] = ev
        barriers[sl] = config.profile_setting(sl, "barriers", config.BARRIERS)
        b_path = config.SIGNALS_DIR / f"{tag}__{sl}_baseline.csv"
        if b_path.is_file():
            bases.append(pd.read_csv(b_path).assign(sleeve=sl))
    book = combine_sleeves(events, mp["portfolio"], sector_of=config.cap_group_for)
    taken = book[book["taken"]]
    costs = config.profile_setting(sleeves[0], "costs", config.COSTS)
    if args.cost_bps is not None:
        costs = dataclasses.replace(costs, cost_bps_per_side=args.cost_bps)
    sim_params = mp["portfolio_sim"]
    sim_over = {k: v for k, v in (("risk_pct", None if args.risk_pct is None else args.risk_pct / 100.0),
                                  ("sizing", args.sizing), ("n_slots", args.n_slots), ("idle", args.idle),
                                  ("tbill_apy", None if args.tbill_apy is None else args.tbill_apy / 100.0)) if v is not None}
    if args.max_leverage is not None:
        sim_over["max_gross_leverage"] = args.max_leverage or None
    sim_params = dataclasses.replace(sim_params, **sim_over)
    loader = AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=args.cache_dir,
                          feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT, offline=True,
                          intraday_minutes=config.INTRADAY_FETCH_MINUTES, read_dirs=config.READ_ONLY_CACHE_DIRS)
    syms = sorted(set(book["symbol"]) | {config.MARKET_BENCHMARK})
    fetch_start = (pd.Timestamp(args.start) - pd.Timedelta(days=40)).strftime("%Y-%m-%d")
    d1 = loader.get_universe(syms, "1D", fetch_start, args.end)
    paths = {k: prepare_path(v, "1D") for k, v in d1.items()}
    clock = paths[config.MARKET_BENCHMARK]
    windows = period_windows(args.start, args.end, config.DESIGN_END)
    line = "=" * 108
    print("\n" + line)
    print(f" PROJECT TRIDENT | multi-sleeve book '{args.profile}' | sleeves {' + '.join(sleeves)} | 1D clock | "
          f"{args.start} -> {args.end}")
    pp = mp["portfolio"]
    print(f" shared pool: max {pp.max_concurrent_positions} concurrent | max {pp.max_per_sector} per sector | one position "
          f"per symbol across sleeves | same-bar ties by signal_strength | sim {sim_params.sizing} "
          f"{100 * sim_params.risk_pct:.2g}%/R idle={sim_params.idle} lev cap {sim_params.max_gross_leverage}")
    print(f" pre-cap candidates {len(book)} | cross-sleeve blocked {int(book['cross_blocked'].sum())} | "
          f"cap blocked {int(book['cap_blocked'].sum())} | taken {len(taken)}")
    print(line)
    base_all = pd.concat(bases, ignore_index=True) if bases else pd.DataFrame()
    cards, attrib = {}, {}
    for name, (w0, w1) in windows.items():
        tk = taken if name == "full" else taken[taken["period"] == name]
        if name == "full":
            tk = tk[tk["period"].isin(["design", "holdout"])]
        if tk.empty:
            continue
        res = simulate_portfolio(tk, paths, clock, sim_params, costs, start=w0, end=w1)
        b = base_all[base_all["exit_reason"].isin(LABELLED_EXITS)] if not base_all.empty else base_all
        if name != "full" and not b.empty:
            b = b[b["period"] == name]
        elif not b.empty:
            b = b[b["period"].isin(["design", "holdout"])]
        lift = ({"mean_R": float(tk["net_R"].mean()), "base_mean_R": float(b["net_R"].mean()),
                 "lift_R": float(tk["net_R"].mean() - b["net_R"].mean())} if not b.empty else None)
        cards[name] = scorecard(res, clock, lift)
        attrib[name] = sleeve_attribution(res)
        print(format_scorecard(name.upper(), cards[name]))
        print("    by sleeve: " + " | ".join(f"{r.sleeve} n={int(r.trades)} {r.total_R:+.2f} R ${r.pnl_usd:+,.0f}"
                                            for r in attrib[name].itertuples() if r.sleeve != "(interest / margin)")
              + f" | interest/margin ${float(attrib[name].iloc[-1]['pnl_usd']):+,.0f}")
    stress = {}
    if mp.get("cost_stress", False) or args.cost_stress:
        print("\n COST STRESS (round-trip bps; same taken book re-costed)")
        for rt in config.COST_STRESS_ROUND_TRIP_BPS:
            cp = dataclasses.replace(costs, cost_bps_per_side=rt / 2.0)
            tk_s = restate_costs(taken, cp)
            row = {}
            for name, (w0, w1) in windows.items():
                tk = tk_s if name == "full" else tk_s[tk_s["period"] == name]
                if name == "full":
                    tk = tk[tk["period"].isin(["design", "holdout"])]
                if tk.empty:
                    continue
                r = simulate_portfolio(tk, paths, clock, sim_params, cp, start=w0, end=w1)
                row[name] = scorecard(r, clock)
            stress[f"{rt:g}bps_rt"] = row
            print("  " + f"{rt:>4g} bps RT | " + " | ".join(
                f"{k}: {c['trades']['total_R']:+7.2f} R ${c['equity']['pnl_usd']:+10,.0f} Sharpe {c['equity']['sharpe']:.2f}"
                for k, c in row.items()))
    print(line)
    config.SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    book.to_csv(config.SIGNALS_DIR / f"{tag}_events.csv", index=False)
    summary = {"run": {"tag": tag, "profile": args.profile, "sleeves": sleeves, "start": args.start, "end": args.end,
                       "portfolio": dataclasses.asdict(pp), "portfolio_sim_params": dataclasses.asdict(sim_params),
                       "costs": dataclasses.asdict(costs), "runtime_sec": round(time.time() - t0, 1)},
               "funnel": {"pre_cap_candidates": int(len(book)), "cross_blocked": int(book["cross_blocked"].sum()),
                          "cap_blocked": int(book["cap_blocked"].sum()), "taken": int(len(taken))},
               "portfolio_sim": cards, "by_sleeve": {k: v.to_dict("records") for k, v in attrib.items()},
               "cost_stress": stress}
    (config.SIGNALS_DIR / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f" wrote: {config.SIGNALS_DIR / (tag + '_events.csv')}\n        {config.SIGNALS_DIR / (tag + '_summary.json')}")
    return 0


# --------------------------------------------------------------------------------------
# Version 2: long + short books (config.V2_BOOK_PROFILES)
# --------------------------------------------------------------------------------------
def run_v2_book(args) -> int:
    """Build a v2 book spec (backtest.ls_book) on the offline daily cache and print / save its scorecards for the
    windows inside [--start, --end]: the start of the run -> DESIGN_END (design, bars truncated at DESIGN_END so no
    later bar is in memory), DESIGN_END+1 -> --end (holdout), 2021-01-04 -> --end and --start -> --end."""
    from backtest import ls_book as LB
    from backtest.portfolio_sim import book_metrics, book_sleeve_attribution, book_year_table
    from data.alpaca_loader import load_vix_daily as _lvd
    from data.macro_loader import load_or_fetch_macro_regime
    from backtest import v3b_book as VB
    is_v4 = args.profile in config.V4_BOOK_PROFILES
    is_v3b = args.profile in config.V3B_BOOK_PROFILES
    is_v3 = args.profile in config.V3_BOOK_PROFILES
    spec = (config.V4_BOOK_PROFILES[args.profile] if is_v4 else
            config.V3B_BOOK_PROFILES[args.profile] if is_v3b else
            config.V3_BOOK_PROFILES[args.profile] if is_v3 else config.V2_BOOK_PROFILES[args.profile])
    tag = args.tag or args.profile
    t0 = time.time()
    loader = AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=args.cache_dir,
                          feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT, offline=True,
                          intraday_minutes=config.INTRADAY_FETCH_MINUTES, read_dirs=config.READ_ONLY_CACHE_DIRS)
    stocks = sorted(config.UNIVERSE)
    etfs = [config.MARKET_BENCHMARK] + list(config.SECTOR_ETFS)
    fetch_start = (pd.Timestamp(args.start) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    daily_start = (pd.Timestamp(args.start) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS_DAILY)).strftime("%Y-%m-%d")
    vix_all = _lvd(config.VIX_CACHE_FILE, read_fallback=config.SHARED_CACHE_DIR / "vix_daily.parquet")
    period_of = make_period_fn(config.DESIGN_END)
    need_macro = (is_v3 or is_v3b or "v3b" in spec
                  or any(sl.get("kind") == "stat_regime_overlay" for sl in spec.get("sleeves", [])))

    def ctx_for(end: str):
        d1 = loader.get_daily_universe(stocks + etfs, min(daily_start, fetch_start), end, warn_short=False)
        missing = [s_ for s_ in stocks + etfs if s_ not in d1]
        if missing:
            raise SystemExit(f"missing daily bars for {missing} (offline cache)")
        vix_cut = vix_all[vix_all.index <= pd.Timestamp(end)]
        macro_df = None
        if need_macro:
            macro_df, _ = load_or_fetch_macro_regime(
                config.MACRO_REGIME_CACHE_FILE,
                d1[config.MARKET_BENCHMARK],
                vix_cut,
                end=end,
                offline=args.offline,
            )
        return LB.BookContext(cfg=config, d1=d1, vix=vix_cut,
                              paths={k: prepare_path(v, "1D") for k, v in d1.items()}, start=args.start, end=end,
                              period_fn=period_of, fetch_start=fetch_start, stocks=stocks, etfs=etfs,
                              macro_df=macro_df)

    design_end = min(pd.Timestamp(config.DESIGN_END), pd.Timestamp(args.end)).strftime("%Y-%m-%d")
    hold_start = config.HOLDOUT_START
    windows = []
    if pd.Timestamp(args.start) <= pd.Timestamp(design_end):
        windows.append(("design", args.start, design_end, "lock"))
    if pd.Timestamp(args.end) > pd.Timestamp(config.DESIGN_END):
        windows.append(("holdout", max(hold_start, args.start), args.end, "full"))
        if pd.Timestamp(args.start) <= pd.Timestamp("2021-01-04"):
            windows.append(("2021-end", "2021-01-04", args.end, "full"))
        windows.append(("full", args.start, args.end, "full"))
    ctxs = {}
    over = {}
    if args.borrow_bps is not None:
        over["borrow_bps"] = args.borrow_bps
    if args.idle is not None:
        over["idle"] = args.idle
    rt = None if args.cost_bps is None else 2.0 * args.cost_bps
    if args.friction is not None:
        fp = config.V4_FRICTION_PRESETS[args.friction]
        rt = rt if rt is not None else float(fp["rt_bps"])
        over.setdefault("borrow_bps", float(fp["borrow_bps"]))
        over.setdefault("idle", fp["idle"])
    if is_v4:
        promoted_flag = config.V4_LIVE_ELIGIBLE
        ver_label, def_book = "v4", config.V4_LIVE_DEFAULT_BOOK
    elif is_v3b:
        promoted_flag = config.V3B_PROMOTED
        ver_label, def_book = "v3b", config.V3B_DEFAULT_BOOK
    elif is_v3:
        promoted_flag = config.V3_PROMOTED
        ver_label, def_book = "v3", config.V3_DEFAULT_BOOK
    else:
        promoted_flag = config.V2_REGIME_PROMOTED if args.profile == "trident_v2_regime_ls" else config.V2_LS_PROMOTED
        ver_label, def_book = "v2", config.V2_DEFAULT_BOOK
    line = "=" * 108
    print("\n" + line)
    print(f" PROJECT TRIDENT {ver_label} | book '{args.profile}' | {json.dumps(spec)}")
    if is_v4 and not config.V4_LIVE_ELIGIBLE:
        print(f" RESEARCH / PAPER ONLY - NOT LIVE ELIGIBLE (V4_STATUS={config.V4_STATUS}). This run never places orders.")
    print(f" promoted: {promoted_flag} ({ver_label} default book: {def_book}) | offline daily cache | "
          f"{args.start} -> {args.end}")
    print(line)
    cards, years, attrib, stress = {}, None, {}, {}
    for name, w0, w1, which in windows:
        if which not in ctxs:
            ctxs[which] = ctx_for(design_end if which == "lock" else args.end)
        ctx = ctxs[which]
        res = VB.run_window(ctx, spec, w0, w1, rt_bps=rt, borrow_bps=over.get("borrow_bps"), idle=over.get("idle"))
        m = book_metrics(res)
        cards[name] = {"window": [w0, w1], **m}
        attrib[name] = book_sleeve_attribution(res).to_dict("records")
        print(f"  [{name.upper()}] {w0} -> {w1}: P&L ${m['pnl']:+,.0f} | CAGR {m['cagr']:+.2f}% | MaxDD "
              f"${m['maxdd_usd']:,.0f} ({m['maxdd']:.2f}%) | Sharpe {m['sharpe']:.2f} | Sortino {m['sortino']:.2f} | "
              f"Calmar {m['calmar']:.2f} | PF {m['pf']:.2f} | trades {m['trades']}")
        print(f"      long n={m['long_n']} {m['long_R']:+.1f} R ${m['long_pnl']:+,.0f} | short n={m['short_n']} "
              f"hedge legs n={m['hedge_n']} ${m['hedge_pnl']:+,.0f} | overlay ${m['overlay_pnl']:+,.0f} | short side "
              f"${m['short_pnl']:+,.0f} | borrow ${m['borrow_usd']:,.0f} | interest ${m['interest_usd']:,.0f} | "
              f"gross avg/max {m['avg_gross']:.2f}/{m['max_gross']:.2f}x | net avg {m['avg_net']:+.2f}x")
        if name == "full":
            years = book_year_table(res)
    if years is not None:
        print("  calendar years (full run): " + " | ".join(
            f"{int(r.year)} {r.ret_pct:+.1f}% (L ${r.long_pnl:+,.0f} / S ${r.short_pnl:+,.0f})" for r in years.itertuples()))
    if args.cost_stress or config.profile_setting(args.profile, "cost_stress", False):
        print("\n COST + BORROW STRESS (same books re-costed)")
        for rt_ in config.COST_STRESS_ROUND_TRIP_BPS:
            for bb in config.V2_BORROW_STRESS_BPS:
                row = {}
                for name, w0, w1, which in windows:
                    r = VB.run_window(ctxs[which], spec, w0, w1, rt_bps=rt_, borrow_bps=bb, idle=over.get("idle"))
                    mm = book_metrics(r)
                    row[name] = {k: mm[k] for k in ("pnl", "cagr", "sharpe", "calmar", "maxdd", "maxdd_usd")}
                stress[f"{rt_:g}bps_rt_{bb:g}bps_borrow"] = row
                print(f"  {rt_:>4g} bps RT / {bb:>4g} bps borrow | " + " | ".join(
                    f"{k}: ${v['pnl']:+,.0f} Sharpe {v['sharpe']:.2f} MaxDD {v['maxdd']:.1f}%" for k, v in row.items()))
    print(line)
    config.SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"run": {"profile": args.profile, "spec": spec, "promoted": promoted_flag, "start": args.start,
                   "end": args.end, "keys_available": config.KEYS_AVAILABLE, "runtime_sec": round(time.time() - t0, 1)},
           "scorecards": cards, "attribution": attrib, "cost_stress": stress,
           "years": years.to_dict("records") if years is not None else []}
    path = config.SIGNALS_DIR / f"{tag}_summary.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print(f" wrote: {path}\n runtime {time.time() - t0:.1f}s")
    return 0


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    t0 = time.time()
    for w in config.validate():
        logger.warning(w)
    if not args.offline and not (config.ALPACA_API_KEY and config.ALPACA_SECRET_KEY):
        logger.warning("no Alpaca keys in .env: running OFFLINE on the cached bars")
        args.offline = True
    if args.profile in config.MULTI_SLEEVE_PROFILES:
        return run_multi_sleeve(args)
    if (args.profile in config.V2_BOOK_PROFILES or args.profile in config.V3_BOOK_PROFILES
            or args.profile in config.V3B_BOOK_PROFILES or args.profile in config.V4_BOOK_PROFILES):
        return run_v2_book(args)

    # ---- scanner profile + CLI overrides -------------------------------------------------------
    params = config.SCANNER_PROFILES[args.profile]
    if args.side is not None:
        params = dataclasses.replace(params, directions=("long", "short") if args.side == "both" else (args.side,))
    if args.timeframe is not None:
        params = dataclasses.replace(params, scan_timeframe=args.timeframe)
    overlay = {k: v for k, v in (("vix_min_level", args.vix_min), ("vix_max_for_entry", args.vix_guard),
                                 ("max_drawdown_from_peak", args.drawdown_max),
                                 ("signal_cooldown_days", args.cooldown_days), ("min_price", args.min_price),
                                 ("min_dollar_volume", args.min_dollar_volume)) if v is not None}
    if overlay:
        params = dataclasses.replace(params, **overlay)
    args.timeframe = params.scan_timeframe
    sleeve2 = params.signal_mode == "capitulation"
    path_tf = args.path_timeframe or config.profile_setting(args.profile, "path_timeframe", "1H")
    if path_tf == "1D" and params.scan_timeframe != "1D":
        logger.error("--path-timeframe 1D needs a daily scan (--timeframe 1D): an intraday signal cannot enter on a session bar")
        return 2
    args.path_timeframe = path_tf

    # ---- barriers, portfolio caps, layer switches (per-profile defaults; Sleeve 1 keeps config.*) ----
    profile_barriers = config.profile_setting(args.profile, "barriers", config.BARRIERS)
    b_over = {k: v for k, v in (("tp_mode", args.tp_mode), ("vertical_days", args.vertical_days),
                                ("sl_atr_mult", args.sl_atr), ("tp_atr_mult", args.tp_atr)) if v is not None}
    args.barriers = dataclasses.replace(profile_barriers, **b_over)
    args.tp_mode = args.barriers.tp_mode
    portfolio = config.profile_setting(args.profile, "portfolio", config.PORTFOLIO)
    if args.max_concurrent is not None:
        portfolio = dataclasses.replace(portfolio, max_concurrent_positions=args.max_concurrent or None)
    if args.max_per_sector is not None:
        portfolio = dataclasses.replace(portfolio, max_per_sector=args.max_per_sector or None)
    args.portfolio = portfolio
    costs = config.profile_setting(args.profile, "costs", config.COSTS)
    if args.cost_bps is not None:
        costs = dataclasses.replace(costs, cost_bps_per_side=args.cost_bps)
    args.costs = costs
    args.entry_filters = dict(config.profile_setting(args.profile, "entry_filters", {}) or {})
    separate_outputs = bool(config.profile_setting(args.profile, "separate_outputs", False))
    sim_params = config.profile_setting(args.profile, "portfolio_sim", config.PORTFOLIO_SIM)
    sim_over = {k: v for k, v in (("risk_pct", None if args.risk_pct is None else args.risk_pct / 100.0),
                                  ("sizing", args.sizing), ("n_slots", args.n_slots), ("idle", args.idle),
                                  ("tbill_apy", None if args.tbill_apy is None else args.tbill_apy / 100.0)) if v is not None}
    if args.max_leverage is not None:
        sim_over["max_gross_leverage"] = args.max_leverage or None
    sim_params = dataclasses.replace(sim_params, **sim_over)
    use_llm = False if args.no_llm else bool(args.use_llm or config.profile_setting(args.profile, "use_llm", config.USE_LLM))
    use_ml = False if args.no_ml else bool(args.use_ml or config.profile_setting(args.profile, "use_ml", config.USE_ML))
    args.use_llm = use_llm
    args.use_ml = use_ml
    prompt_version = args.nlp_prompt_version or config.profile_setting(args.profile, "nlp_prompt_version",
                                                                       config.NLP_PROMPT_VERSION)
    longterm_nlp = prompt_version == config.NLP_PROMPT_VERSION_LONGTERM
    veto_mode = args.nlp_veto_mode or ("longterm" if longterm_nlp else getattr(config, "NLP_VETO_MODE", "refined"))
    default_tp = profile_barriers.tp_mode if sleeve2 else "fixed_atr"
    default_prefix = (f"sleeve2_{args.profile}" if sleeve2 else args.profile if separate_outputs else
                      f"phase3_ml_{args.profile}" if use_ml else
                      f"phase2_nlp_{args.profile}" if use_llm else f"phase1_{args.profile}")
    args.tag = args.tag or (default_prefix + ("" if args.tp_mode == default_tp else f"_{args.tp_mode}"))
    args.params = params
    universe = None
    if args.universe_file:
        universe = load_universe_file(args.universe_file)
        for row in universe.dropna(subset=["sector_etf"]).itertuples(index=False):
            if row.symbol not in config.UNIVERSE:
                config.SECTOR_OVERRIDES[row.symbol] = row.sector_etf
        symbols = list(dict.fromkeys(universe["symbol"]))
        if args.symbols:
            symbols = [s_ for s_ in symbols if s_ in {x.upper() for x in args.symbols}]
    else:
        symbols = [s.upper() for s in (args.symbols or config.profile_setting(args.profile, "universe", list(config.UNIVERSE)))]
    etfs = set(config.SLEEVE2_ETF_UNIVERSE) | set(config.SLEEVE2_OPTIONAL_ETFS)
    args.survivorship_biased = bool((sleeve2 or params.max_drawdown_from_peak is not None)
                                    and any(s not in etfs for s in symbols))

    # ---- history windows: 1H warm-up is unchanged; dailies get a longer one for the 252d / 504d peaks ----
    start_ts = pd.Timestamp(args.start)
    fetch_start = (start_ts - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    daily_start = (args.daily_start or config.DAILY_HISTORY_START
                   or (start_ts - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS_DAILY)).strftime("%Y-%m-%d"))
    if pd.Timestamp(daily_start) > pd.Timestamp(fetch_start):
        daily_start = fetch_start
    need_1h = path_tf == "1H" or params.scan_timeframe == "1H"
    period_of = make_period_fn(config.DESIGN_END)

    loader = AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=args.cache_dir,
                          feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT, offline=args.offline,
                          intraday_minutes=config.INTRADAY_FETCH_MINUTES, fmp_key=config.FMP_API_KEY,
                          alpaca_daily_start=config.ALPACA_DAILY_HISTORY_START, read_dirs=config.READ_ONLY_CACHE_DIRS)
    if use_llm and not config.LLM_API_KEY and not args.offline:
        logger.warning("no Gemini key: Phase 2 scores come from the cache only (news fetch and scoring skipped)")
    scorer = CatalystScorer(use_llm=use_llm, api_key=config.LLM_API_KEY,
                            offline=args.offline or not config.LLM_API_KEY,
                            veto_mode=veto_mode, prompt_version=prompt_version)
    ml = pipeline_from_config(config, use_ml=use_ml, model=args.ml_arch)

    logger.info("loading %d symbols (+ sector ETFs) %s -> %s (1D history from %s)", len(symbols), fetch_start, args.end,
                daily_start)
    bars_1h, bars_1d = load_market_data(loader, symbols, fetch_start, args.end, args.refresh, daily_start=daily_start,
                                        need_1h=need_1h)
    vix_daily = load_vix_daily(config.VIX_CACHE_FILE, fred_key=config.FRED_KEY,
                               fmp_key=config.FMP_API_KEY, refresh=args.refresh,
                               read_fallback=config.SHARED_CACHE_DIR / "vix_daily.parquet")

    logger.info("scanning on %s bars", params.scan_timeframe)
    # The tactical sleeve keeps its daily ATR seeded at the 1H warm-up start, however much 1D history is loaded.
    features, cands, eligible = scan_universe(symbols, bars_1h, bars_1d, params, args.start, args.end, vix_daily=vix_daily,
                                              daily_core_start=None if sleeve2 else fetch_start, require_1h=need_1h)
    n_loaded = len(features)
    args.universe_status = universe_status(args, symbols, list(features), universe)
    if universe is not None and not cands.empty:
        member = universe_member_mask(cands["symbol"], cands["signal_session"], universe)
        args.universe_status["candidates_outside_membership"] = int((~member).sum())
        cands = cands[member].reset_index(drop=True)
    if cands.empty:
        logger.error("no candidates produced - check data coverage and scanner thresholds")
        return 1
    cands["period"] = cands["signal_session"].map(period_of)
    if params.scan_timeframe == "1D":
        # a daily signal is known at the session close (16:00 ET), not at midnight of its date
        cands["signal_ts"] = daily_bar_close_ts(cands["signal_session"])
    if portfolio.active:
        cands["cap_group"] = cands["symbol"].map(config.cap_group_for)
    logger.info("%d candidates across %d symbols", len(cands), cands["symbol"].nunique())

    path_bars = bars_1d if path_tf == "1D" else bars_1h
    paths = {s: prepare_path(path_bars[s], path_tf) for s in features if s in path_bars}
    entry_ts_list = []
    for rec in cands.itertuples(index=False):
        path = paths.get(rec.symbol)
        ts_val = None
        if path is not None:
            s_idx = path.sessions.get_indexer([pd.Timestamp(rec.entry_session)])[0]
            if s_idx >= 0:
                i0 = path.index_by_key.get(int(s_idx * SLOT_STRIDE + rec.entry_slot))
                if i0 is not None:
                    ts_val = pd.Timestamp(path.ts[i0])
        if ts_val is None:
            ts_val = pd.Timestamp(rec.signal_ts) + pd.Timedelta(hours=1)
        entry_ts_list.append(ts_val)
    cands["entry_ts"] = entry_ts_list

    cands = scorer.annotate_events(cands)
    cands = ml.apply(cands)
    cands["eligible"] = cands["nlp_pass"] & cands["ml_confirmed"]
    if args.entry_filters:
        cands["filter_pass"] = entry_filter_mask(cands, args.entry_filters)
        cands["eligible"] &= cands["filter_pass"]

    out = evaluate_events(cands, paths, args.barriers, costs, eligible_col="eligible", portfolio=portfolio)
    pre_ml = out.drop(columns=["eligible"]).copy()     # Phase 1 + 2 state: what --no-ml would export
    if use_ml:
        # The ML layer trains on barrier outcomes, so it runs after every candidate has been labelled.
        # base_taken (the physical one-position-per-symbol path) is unchanged; the gate only removes from it.
        out = ml.run_oos(out)
        out["eligible"] = out["nlp_pass"].astype(bool) & out["ml_confirmed"].astype(bool)
        if "filter_pass" in out.columns:
            out["eligible"] &= out["filter_pass"].astype(bool)
        out["taken"] = out["base_taken"].astype(bool) & out["eligible"]
        if portfolio.active:
            out = apply_portfolio_caps(out, portfolio)

    base_out = pd.DataFrame()
    if config.RUN_BASELINE and not args.no_baseline:
        taken_ok = out[out["taken"] & out["exit_reason"].isin(LABELLED_EXITS)]
        base_c = sample_baseline(features, taken_ok, eligible, period_of,
                                 config.BASELINE_SAMPLES_PER_EVENT, config.RANDOM_SEED)
        if not base_c.empty:
            base_out = evaluate_events(base_c, paths, args.barriers, costs)   # same path, same barriers

    summary = print_diagnostics(out, base_out, args, n_loaded)
    if use_ml:
        print_ml_report(ml.report_)
        summary["ml"] = ml.report_

    clock_bars = (bars_1d if path_tf == "1D" else bars_1h).get(config.MARKET_BENCHMARK)
    if not args.no_portfolio_sim and clock_bars is not None:
        clock_path = prepare_path(clock_bars, path_tf)
        line = "=" * 108
        print(f"\n PORTFOLIO SCORECARD (bar-by-bar MTM on the {path_tf} clock, ${sim_params.initial_capital:,.0f} start per "
              f"period; Sharpe / Sortino on daily equity, rf = 0; MaxDD on daily closes)")
        summary["portfolio_sim"] = run_portfolio_scorecards(out, base_out, paths, clock_path, sim_params, costs, args)
        if sim_params.idle != "none":
            plain = dataclasses.replace(sim_params, idle="none")
            print(" strategy only (idle capital earns nothing):")
            summary["portfolio_sim_idle_none"] = run_portfolio_scorecards(out, base_out, paths, clock_path, plain,
                                                                          costs, args)
        if args.cost_stress or config.profile_setting(args.profile, "cost_stress", False):
            print("\n COST STRESS (round-trip bps; same taken set, re-labelled net of the stressed costs; "
                  f"sim idle={sim_params.idle})")
            stress = {}
            for rt in config.COST_STRESS_ROUND_TRIP_BPS:
                cp = dataclasses.replace(costs, cost_bps_per_side=rt / 2.0)
                ev_s = evaluate_events(out, paths, args.barriers, cp, eligible_col="eligible", portfolio=portfolio)
                cards = run_portfolio_scorecards(ev_s, None, paths, clock_path, sim_params, cp, args, quiet=True)
                stress[f"{rt:g}bps_rt"] = cards
                print("  " + f"{rt:>4g} bps RT | " + " | ".join(
                    f"{k}: {c['trades']['total_R']:+7.2f} R ${c['equity']['pnl_usd']:+10,.0f} "
                    f"PF {c['trades']['profit_factor']:.2f} Sharpe {c['equity']['sharpe']:.2f}" for k, c in cards.items()))
            summary["cost_stress"] = stress
        print(line)

    config.SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    ev_path = config.SIGNALS_DIR / f"{args.tag}_events.csv"
    out.drop(columns=["eligible"]).to_csv(ev_path, index=False)
    paths_written = [str(ev_path)]
    # phase2_nlp_events.csv / phase3_ml_events.csv are the tactical sleeve's ML training files: a Sleeve 2 run
    # never writes them (its events live in sleeve2_<profile>_events.csv only).
    # The Sleeve 1 ML training files are only (re)written by a run with the profile's own barriers and costs: a
    # --sl-atr / --tp-atr / --vertical-days / --tp-mode / --cost-bps experiment must not relabel them.
    training_files = not (sleeve2 or separate_outputs or b_over or args.cost_bps is not None or args.entry_filters)
    p3_path = config.SIGNALS_DIR / "phase3_ml_events.csv" if training_files else ev_path
    if use_llm and training_files:  # the ML training file is always the pre-ML (Phase 1 + 2) state, never the ML-gated events
        p2_path = config.SIGNALS_DIR / "phase2_nlp_events.csv"
        pre_ml.to_csv(p2_path, index=False)
        paths_written.append(str(p2_path))
    if use_ml and training_files:
        out.drop(columns=["eligible"]).to_csv(p3_path, index=False)
        paths_written.append(str(p3_path))
    if not base_out.empty:
        b_path = config.SIGNALS_DIR / f"{args.tag}_baseline.csv"
        base_out.to_csv(b_path, index=False)
        paths_written.append(str(b_path))
    summary["run"] = {
        "tag": args.tag, "profile": args.profile, "start": args.start, "end": args.end, "design_end": config.DESIGN_END,
        "symbols": symbols, "symbols_scanned": n_loaded,
        "scanner": dataclasses.asdict(params), "barriers": dataclasses.asdict(args.barriers),
        "costs": dataclasses.asdict(costs), "use_llm": use_llm, "use_ml": use_ml,
        "entry_filters": args.entry_filters, "portfolio_sim_params": dataclasses.asdict(sim_params),
        "path_timeframe": path_tf, "daily_start": daily_start, "portfolio": dataclasses.asdict(portfolio),
        "nlp_prompt_version": prompt_version, "nlp_veto_mode": veto_mode,
        "universe": args.universe_status,
        "runtime_sec": round(time.time() - t0, 1),
    }
    s_path = config.SIGNALS_DIR / f"{args.tag}_summary.json"
    s_path.write_text(json.dumps(summary, indent=2, default=str))
    paths_written.append(str(s_path))
    print(" wrote: " + "\n        ".join(paths_written))
    print(f" runtime {time.time() - t0:.1f}s")
    if args.verify_ready or use_llm or use_ml:
        news_read = Path(scorer.news_cache_file)
        if not news_read.is_file() and getattr(scorer.news_loader, "read_fallback", None) is not None:
            news_read = Path(scorer.news_loader.read_fallback)     # v2: the shared v1 cache (read-only)
        verify_pipeline_readiness(out, news_read, ml=ml if use_ml else None, phase3_file=p3_path,
                                  sleeve2=sleeve2, signal_mode=params.signal_mode)

    return 0


if __name__ == "__main__":
    sys.exit(main())
