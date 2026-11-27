"""
Project Trident v2 - long + short book assembly (shared by main.py --profile trident_v2_ls and research/v2_ls_lab.py).

A v2 book spec (a plain dict, so it can be frozen to JSON and compared byte-for-byte with config) has:

    long        {"portfolio": "L0" | "L1"}            L0 = confluence_v1 caps; L1 = + 1 new entry / sector / bar
    sleeves     ordered list of add-on mechanisms, each {"kind": ..., **params}:
        ph_pair       panic_hammer longs paired with a short hedge leg (sector ETF or SPY), ratio = clip(beta) x scale
                      or fixed; hedge opens with the long and is covered MOC on the long's exit session
        beta_overlay  daily SPY hedge of the long book's beta-weighted notional x h_s (features.ls_overlays)
        etf_fade      bear-rally fade shorts on SPY + sector ETFs (scanner mode 'rally_fade'), own geometry and caps
        sector_mom    dollar-neutral sector-ETF momentum legs (notional rows)
    sim         BookSimParams overrides (e.g. risk_pct_short, max_short_gross)

Every input to every decision is known at the prior close; the book is simulated by
backtest.portfolio_sim.simulate_book on the SPY daily clock.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backtest.portfolio_sim import (BookSimParams, OverlaySpec, combine_sleeves, restate_costs, simulate_book)
from backtest.triple_barrier_engine import (LABELLED_EXITS, BarrierParams, CostParams, PortfolioParams,
                                            daily_bar_close_ts, evaluate_events)
from features.ls_overlays import (SectorMomParams, StressParams, attach_pair_hedges, sector_momentum_rows,
                                  spy_beta_series, stress_state)
from features.market_regime import (RegimeParams, compute_market_regime, generate_bear_etf_shorts,
                                    regime_overlay_ratio)
from features.regime_features import CORE_FEATURE_COLS, compute_regime_features
from features.statistical_regimes import WalkForwardConfig, statistical_overlay_ratio, walk_forward_regime


# --------------------------------------------------------------------------------------
# Context: one data load, reused by every book built on it
# --------------------------------------------------------------------------------------
@dataclasses.dataclass
class BookContext:
    cfg: object                     # the config module
    d1: Dict[str, pd.DataFrame]
    vix: pd.DataFrame
    paths: dict
    start: str
    end: str
    period_fn: object
    fetch_start: str
    stocks: List[str]
    etfs: List[str]                 # SPY + sector ETFs
    macro_df: Optional[pd.DataFrame] = None
    _cache: dict = dataclasses.field(default_factory=dict)

    @property
    def sector_etfs(self) -> List[str]:
        return [e for e in self.etfs if e != self.cfg.MARKET_BENCHMARK]


def _scan(ctx: BookContext, symbols, params):
    import main as _main
    return _main.scan_universe(symbols, {}, ctx.d1, params, ctx.start, ctx.end, vix_daily=ctx.vix,
                               daily_core_start=ctx.fetch_start, require_1h=False)


def label(ctx: BookContext, cands: pd.DataFrame, barriers: BarrierParams, portfolio=None,
          costs: Optional[CostParams] = None) -> pd.DataFrame:
    """Single-sleeve labelling (NLP / ML off), identical to main.py's daily path."""
    cfg = ctx.cfg
    if cands is None or cands.empty:
        return pd.DataFrame()
    c = cands.copy().reset_index(drop=True)
    c["period"] = c["signal_session"].map(ctx.period_fn)
    c["signal_ts"] = daily_bar_close_ts(c["signal_session"])
    c["cap_group"] = c["symbol"].map(cfg.cap_group_for)
    if "entry_slot" not in c.columns:
        c["entry_slot"] = 0
    c["eligible"] = True
    out = evaluate_events(c, ctx.paths, barriers, costs or cfg.COSTS, eligible_col="eligible", portfolio=portfolio)
    out = out.drop(columns=["eligible"])
    for k in ("entry_ts", "exit_ts"):
        out[k] = pd.to_datetime(out[k], utc=True)
    return out


def long_events(ctx: BookContext) -> Dict[str, pd.DataFrame]:
    """gap_pead + panic_hammer pre-cap events (cached on the context)."""
    if "long_events" not in ctx._cache:
        cfg = ctx.cfg
        out = {}
        for sl in ("gap_pead", "panic_hammer"):
            _, cands, _ = _scan(ctx, ctx.stocks, cfg.SCANNER_PROFILES[sl])
            out[sl] = label(ctx, cands, cfg.profile_setting(sl, "barriers"), cfg.profile_setting(sl, "portfolio"))
        ctx._cache["long_events"] = out
    return ctx._cache["long_events"]


def long_portfolio(cfg, which: str) -> PortfolioParams:
    base = cfg.MULTI_SLEEVE_PROFILES["confluence_v1"]["portfolio"]
    if which == "L0":
        return base
    if which == "L1":
        return dataclasses.replace(base, max_new_per_sector_per_bar=1)
    raise ValueError(f"unknown long portfolio {which!r}")


def long_book(ctx: BookContext, which: str = "L0") -> pd.DataFrame:
    key = f"long_book_{which}"
    if key not in ctx._cache:
        ev = {k: v for k, v in long_events(ctx).items() if v is not None and len(v)}
        b = combine_sleeves(ev, long_portfolio(ctx.cfg, which), sector_of=ctx.cfg.cap_group_for)
        tk = b[b["taken"]].copy()
        tk["size_mode"] = "risk"
        ctx._cache[key] = tk
    return ctx._cache[key].copy()


# --------------------------------------------------------------------------------------
# Add-on sleeves
# --------------------------------------------------------------------------------------
def fade_params(cfg, s: dict):
    base = cfg.SCANNER_PROFILES["etf_rally_fade"]
    return dataclasses.replace(base, fade_trend_sma=int(s.get("trend_sma", base.fade_trend_sma)),
                               fade_slope_lookback=int(s.get("slope_lookback", base.fade_slope_lookback)),
                               fade_rsi_period=int(s.get("rsi_period", base.fade_rsi_period)),
                               fade_rsi_min=float(s.get("rsi_min", base.fade_rsi_min)))


def fade_barriers(s: dict) -> BarrierParams:
    return BarrierParams(sl_atr_mult=float(s["sl_atr"]), tp_atr_mult=float(s["tp_atr"]),
                         vertical_days=int(s["vertical_days"]), tie_break="stop_first", tp_mode="fixed_atr",
                         gap_exit_atr=s.get("gap_exit_atr"))


def fade_events(ctx: BookContext, s: dict) -> pd.DataFrame:
    key = ("fade", tuple(sorted((k, str(v)) for k, v in s.items())))
    if key not in ctx._cache:
        _, cands, elig = _scan(ctx, ctx.etfs, fade_params(ctx.cfg, s))
        port = PortfolioParams(max_concurrent_positions=int(s["max_concurrent"]), priority_col="signal_strength",
                               priority_ascending=False)
        ev = label(ctx, cands, fade_barriers(s), port)
        ctx._cache[key] = (ev, elig)
    return ctx._cache[key][0]


def betas(ctx: BookContext) -> Dict[str, pd.Series]:
    if "betas" not in ctx._cache:
        ctx._cache["betas"] = spy_beta_series(ctx.d1, ctx.stocks, benchmark=ctx.cfg.MARKET_BENCHMARK)
    return ctx._cache["betas"]


def stress(ctx: BookContext, s: dict) -> pd.DataFrame:
    sp = StressParams(trend_sma=int(s["trend_sma"]), trend_ramp=float(s["trend_ramp"]), vol_short=int(s["vol_short"]),
                      vol_long=int(s["vol_long"]), vol_ramp=float(s["vol_ramp"]), breadth_sma=int(s["breadth_sma"]),
                      breadth_hi=float(s["breadth_hi"]), breadth_ramp=float(s["breadth_ramp"]),
                      h_max=float(s["h_max"]))
    key = ("stress", sp)
    if key not in ctx._cache:
        ctx._cache[key] = stress_state(ctx.d1, ctx.stocks, sp, benchmark=ctx.cfg.MARKET_BENCHMARK)
    return ctx._cache[key]


def overlay_spec(ctx: BookContext, s: dict, hedge_ratio: Optional[pd.Series] = None) -> OverlaySpec:
    h = stress(ctx, s)["hedge_ratio"] if hedge_ratio is None else hedge_ratio
    return OverlaySpec(hedge_ratio=h, symbol=ctx.cfg.MARKET_BENCHMARK, betas=betas(ctx),
                       max_frac_equity=float(s.get("max_frac_equity", 1.0)), rebalance_band=float(s.get("band", 0.01)))


def sector_mom(ctx: BookContext, s: dict) -> pd.DataFrame:
    sp = SectorMomParams(lookback=int(s["lookback"]), skip=int(s["skip"]), k=int(s["k"]),
                         notional_per_side=float(s["notional_per_side"]))
    key = ("smom", sp)
    if key not in ctx._cache:
        ctx._cache[key] = sector_momentum_rows(ctx.d1, ctx.sector_etfs, ctx.paths, ctx.start, ctx.end, sp,
                                               period_fn=ctx.period_fn)
    return ctx._cache[key].copy()


def regime_params(r_cfg: Optional[dict] = None) -> RegimeParams:
    if not r_cfg:
        return RegimeParams()
    fields = {f.name for f in dataclasses.fields(RegimeParams)}
    return RegimeParams(**{k: v for k, v in r_cfg.items() if k in fields})


def regime(ctx: BookContext, r_cfg: Optional[dict] = None) -> pd.DataFrame:
    rp = regime_params(r_cfg)
    key = ("regime", rp)
    if key not in ctx._cache:
        ctx._cache[key] = compute_market_regime(ctx.d1, ctx.vix, ctx.stocks, rp, benchmark=ctx.cfg.MARKET_BENCHMARK)
    return ctx._cache[key]


def macro_features(ctx: BookContext) -> pd.DataFrame:
    if "macro_features" not in ctx._cache:
        if ctx.macro_df is not None:
            mdf = ctx.macro_df.loc[ctx.macro_df.index <= pd.Timestamp(ctx.end)].copy()
        else:
            from data.macro_loader import load_or_fetch_macro_regime
            mdf, _ = load_or_fetch_macro_regime(
                ctx.cfg.MACRO_REGIME_CACHE_FILE,
                ctx.d1[ctx.cfg.MARKET_BENCHMARK],
                ctx.vix,
                end=ctx.end,
                offline=True,
            )
        ctx._cache["macro_features"] = compute_regime_features(mdf)
    return ctx._cache["macro_features"]


def statistical_regime(ctx: BookContext, s: dict) -> pd.DataFrame:
    feat_cols = tuple(s.get("feature_cols") or CORE_FEATURE_COLS)
    wf_cfg = WalkForwardConfig(
        model_kind=str(s.get("model_kind", "jm")),
        n_states=int(s.get("n_states", 2)),
        lam=float(s.get("lam", 15.0)),
        sticky_kappa=float(s.get("sticky_kappa", 10.0)),
        cov_type=str(s.get("cov_type", "diag")),
        grid_step=s.get("grid_step", None),
        refit_every=int(s.get("refit_every", 21)),
        min_train_days=int(s.get("min_train_days", 252)),
        eval_start=str(s.get("eval_start", "2018-10-29")),
        z_clip=float(s.get("z_clip", 5.0)),
        n_init=int(s.get("n_init", 3)),
        seed=int(s.get("seed", 42)),
        feature_cols=feat_cols,
    )
    key = ("stat_regime", wf_cfg)
    if key not in ctx._cache:
        ctx._cache[key] = walk_forward_regime(macro_features(ctx), wf_cfg)
    return ctx._cache[key]


def regime_etf_short_events(ctx: BookContext, s: dict) -> pd.DataFrame:
    r_cfg = s.get("regime", {})
    rp = regime_params(r_cfg)
    active_regimes = tuple(s.get("active_regimes", ("BEAR_ACTIVE",)))
    etfs = tuple(s.get("etfs") or ctx.etfs)
    cache_items = tuple((k, str(v)) for k, v in sorted(s.items()))
    key = ("regime_etf_short", rp, active_regimes, etfs, cache_items)
    if key not in ctx._cache:
        reg_df = regime(ctx, r_cfg)
        cands = generate_bear_etf_shorts(
            ctx.d1,
            ctx.vix,
            reg_df,
            list(etfs),
            ctx.start,
            ctx.end,
            active_regimes=active_regimes,
            etf_sma=int(s.get("etf_sma", 20)),
            mom_lookback=int(s.get("mom_lookback", 20)),
            top_k=int(s.get("top_k", 3)),
            require_red_bar=bool(s.get("require_red_bar", True)),
            atr_period=int(s.get("atr_period", 14)),
            min_dollar_volume=float(s.get("min_dollar_volume", 50e6)),
            cooldown_days=int(s.get("cooldown_days", 0)),
        )
        bp = BarrierParams(
            sl_atr_mult=float(s.get("sl_atr", 1.5)),
            tp_atr_mult=float(s.get("tp_atr", 2.0)),
            vertical_days=int(s.get("vertical_days", 5)),
            tie_break="stop_first",
            tp_mode="fixed_atr",
            gap_exit_atr=s.get("gap_exit_atr", 1.0),
        )
        port = PortfolioParams(
            max_concurrent_positions=int(s.get("max_concurrent", 4)),
            priority_col="signal_strength",
            priority_ascending=False,
        )
        ctx._cache[key] = label(ctx, cands, bp, port)
    return ctx._cache[key]


# --------------------------------------------------------------------------------------
# Book
# --------------------------------------------------------------------------------------
def build_book(ctx: BookContext, spec: dict) -> Tuple[pd.DataFrame, Optional[OverlaySpec], BookSimParams]:
    """(trade rows, overlay or None, BookSimParams) for a v2 book spec."""
    trades = long_book(ctx, spec.get("long", {}).get("portfolio", "L0"))
    trades["sleeve"] = trades["sleeve"].astype(str)
    parts: List[pd.DataFrame] = []
    overlay = None
    for s in spec.get("sleeves", []):
        kind = s["kind"]
        if kind == "ph_pair":
            ph = trades["sleeve"] == "panic_hammer"
            prim, legs = attach_pair_hedges(trades[ph], ctx.paths, hedge=s["hedge"], ratio_mode=s["ratio_mode"],
                                            ratio_clip=tuple(s.get("ratio_clip", (0.5, 1.5))),
                                            ratio_scale=float(s.get("ratio_scale", 1.0)),
                                            fixed_ratio=float(s.get("fixed_ratio", 1.0)),
                                            benchmark=ctx.cfg.MARKET_BENCHMARK, id_offset=1_000_000)
            trades = pd.concat([trades[~ph], prim], ignore_index=True)
            if len(legs):
                legs["sleeve"] = "panic_hammer"
                parts.append(legs)
        elif kind == "beta_overlay":
            overlay = overlay_spec(ctx, s)
        elif kind == "etf_fade":
            ev = fade_events(ctx, s)
            if len(ev):
                tk = ev[ev["taken"].astype(bool) & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
                tk["sleeve"] = "etf_fade"
                tk["size_mode"] = "risk"
                parts.append(tk)
        elif kind == "sector_mom":
            rows = sector_mom(ctx, s)
            if len(rows):
                parts.append(rows)
        elif kind == "regime_long_router":
            reg_df = regime(ctx, s.get("regime", {}))
            sig_sess = pd.to_datetime(trades["signal_session"])
            if sig_sess.dt.tz is not None:
                sig_sess = sig_sess.dt.tz_convert("America/New_York").dt.tz_localize(None)
            sig_sess = sig_sess.dt.normalize()
            trades["regime_close"] = reg_df["regime_close"].reindex(sig_sess).fillna("CHOP").to_numpy()
            trades["sub_regime_close"] = reg_df["sub_regime_close"].reindex(sig_sess).fillna("CHOP").to_numpy()
            sm_map = s.get("size_mult_by_regime") or {}
            if sm_map:
                base_mult = (pd.to_numeric(trades["size_mult"], errors="coerce").fillna(1.0)
                             if "size_mult" in trades.columns else pd.Series(1.0, index=trades.index))
                scale = np.array(
                    [float(sm_map.get(sub, sm_map.get(reg, 1.0)))
                     for sub, reg in zip(trades["sub_regime_close"], trades["regime_close"])],
                    dtype=float,
                )
                trades["size_mult"] = base_mult * scale
                trades = trades[trades["size_mult"] > 0].copy()
            ph_sleeves = set(s.get("pair_hedge_sleeves") or ())
            ph_regimes = set(s.get("pair_hedge_regimes") or ())
            if ph_sleeves and ph_regimes:
                match = (
                    trades["sleeve"].isin(ph_sleeves)
                    & (trades["sub_regime_close"].isin(ph_regimes) | trades["regime_close"].isin(ph_regimes))
                )
                if match.any():
                    prim, legs = attach_pair_hedges(
                        trades[match],
                        ctx.paths,
                        hedge=s.get("hedge", "sector"),
                        ratio_mode=s.get("ratio_mode", "beta"),
                        ratio_clip=tuple(s.get("ratio_clip", (0.5, 1.5))),
                        ratio_scale=float(s.get("ratio_scale", 1.0)),
                        fixed_ratio=float(s.get("fixed_ratio", 1.0)),
                        benchmark=ctx.cfg.MARKET_BENCHMARK,
                        id_offset=2_000_000,
                    )
                    trades = pd.concat([trades[~match], prim], ignore_index=True)
                    if len(legs):
                        sl_map = prim.set_index("pair_id")["sleeve"].to_dict()
                        legs["sleeve"] = legs["pair_id"].map(sl_map).fillna("pair")
                        parts.append(legs)
        elif kind == "regime_overlay":
            reg_df = regime(ctx, s.get("regime", {}))
            use_sub = bool(s.get("use_sub_regime", True))
            h = regime_overlay_ratio(reg_df, s["active_regimes"], float(s["weight"]), use_sub_regime=use_sub)
            eq_ratio = (
                regime_overlay_ratio(reg_df, s["equity_active_regimes"], float(s.get("equity_weight", 0.0)),
                                     use_sub_regime=use_sub)
                if s.get("mode") == "hybrid" and s.get("equity_active_regimes") is not None else None
            )
            overlay = OverlaySpec(
                hedge_ratio=h,
                symbol=s.get("symbol", ctx.cfg.MARKET_BENCHMARK),
                betas=betas(ctx),
                max_frac_equity=float(s.get("max_frac_equity", 1.0)),
                rebalance_band=float(s.get("band", 0.01)),
                mode=s.get("mode", "equity_short"),
                equity_ratio=eq_ratio,
                sleeve=s.get("sleeve", "regime_overlay"),
            )
        elif kind == "stat_regime_overlay":
            st_df = statistical_regime(ctx, s)
            active_states = tuple(int(x) for x in s["active_states"]) if s.get("active_states") is not None else None
            h = statistical_overlay_ratio(
                st_df,
                float(s.get("weight", 0.5)),
                active_states=active_states,
                use_prob=bool(s.get("use_prob", False)),
                prob_threshold=float(s.get("prob_threshold", 0.0)),
            )
            overlay = OverlaySpec(
                hedge_ratio=h,
                symbol=s.get("symbol", ctx.cfg.MARKET_BENCHMARK),
                betas=betas(ctx),
                max_frac_equity=float(s.get("max_frac_equity", 1.0)),
                rebalance_band=float(s.get("band", 0.01)),
                mode=s.get("mode", "equity_short"),
                sleeve=s.get("sleeve", "stat_regime_overlay"),
            )
        elif kind == "regime_etf_short":
            ev = regime_etf_short_events(ctx, s)
            if len(ev):
                tk = ev[ev["taken"].astype(bool) & ev["exit_reason"].isin(LABELLED_EXITS)].copy()
                if len(tk):
                    tk["sleeve"] = "regime_etf_short"
                    tk["size_mode"] = "risk"
                    parts.append(tk)
        else:
            raise ValueError(f"unknown sleeve kind {kind!r}")
    allt = pd.concat([trades] + parts, ignore_index=True) if parts else trades
    sim = dataclasses.replace(BookSimParams(**ctx.cfg.V2_BOOK_SIM_DEFAULTS), **spec.get("sim", {}))
    return allt, overlay, sim


def restate_book_costs(trades: pd.DataFrame, costs: CostParams) -> pd.DataFrame:
    """Re-cost the barrier (risk) rows' net_R at another CostParams (same exits); notional / hedge rows carry no R."""
    t = trades.copy()
    risk = t["size_mode"].fillna("risk") == "risk"
    if risk.any():
        rs = restate_costs(t[risk], costs)
        t.loc[risk, "net_R"] = rs["net_R"].to_numpy(float)
        t.loc[risk, "net_ret"] = rs["net_ret"].to_numpy(float)
    return t


def in_window(tk: pd.DataFrame, w0: str, w1: str) -> pd.DataFrame:
    s = pd.to_datetime(tk["signal_session"])
    return tk[(s >= pd.Timestamp(w0)) & (s <= pd.Timestamp(w1))]


def _utc(x, eod=False):
    t = pd.Timestamp(x)
    if eod:
        t = t.normalize() + pd.Timedelta(hours=23, minutes=59)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def run_window(ctx: BookContext, spec: dict, w0: str, w1: str, rt_bps: Optional[float] = None,
               borrow_bps: Optional[float] = None, idle: Optional[str] = None, overlay_override=None):
    """Simulate a spec on [w0, w1] (trades by signal session; fresh $100k at w0)."""
    trades, overlay, sim = build_book(ctx, spec)
    costs = ctx.cfg.COSTS
    if rt_bps is not None:
        costs = dataclasses.replace(costs, cost_bps_per_side=rt_bps / 2.0)
        trades = restate_book_costs(trades, costs)
    over = {}
    if borrow_bps is not None:
        over["borrow_bps"] = float(borrow_bps)
    if idle is not None:
        over["idle"] = idle
    if over:
        sim = dataclasses.replace(sim, **over)
    if overlay_override is not None:
        overlay = overlay_override
    t = in_window(trades, w0, w1)
    return simulate_book(t, ctx.paths, ctx.paths[ctx.cfg.MARKET_BENCHMARK], sim, costs, start=_utc(w0),
                         end=_utc(w1, True), overlay=overlay)
