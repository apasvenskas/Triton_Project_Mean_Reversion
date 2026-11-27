"""
Project Trident v3b - book builder for macro-only regime signals (features.regime_v3b) on top of the confluence_v1 book.

A v3b spec is a v2 spec plus a "v3b" block (baseline v2 / v3 specs pass straight through to backtest.ls_book):

    {"long": {"portfolio": "L0" | "L1"},
     "v3b": {"signal": {...regime_v3b signal spec...},
             "use_vix3m": true,                                     # false = offline proxy curve (fallback check)
             "overlay": {"mode": "equity_short" | "beta_hedge", "weight": 0.5, "band": 0.01} | null,
             "throttle": {"sleeves": ["gap_pead"], "mult": 0.0} | null},
     "sim": {}}

Causality: the macro frame is ctx.macro_df truncated at ctx.end; the overlay ratio at session s is weight x the signal at
the close of s-1 (to_session_ratio); a throttled long trade reads the signal at the close of its signal session (the
entry is the next open). backtest.ls_book is not modified.
"""
from __future__ import annotations

import dataclasses
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from backtest import ls_book as LB
from backtest.portfolio_sim import BookSimParams, OverlaySpec, simulate_book
from features import regime_v3b as V
from features.regime_features import compute_regime_features


def is_v3b(spec: dict) -> bool:
    return "v3b" in spec


def macro_frame(ctx: LB.BookContext) -> pd.DataFrame:
    if "v3b_macro" not in ctx._cache:
        if ctx.macro_df is None:
            raise ValueError("v3b books need ctx.macro_df (data.macro_loader.load_or_fetch_macro_regime)")
        m = ctx.macro_df.loc[ctx.macro_df.index <= pd.Timestamp(ctx.end)].copy()
        ctx._cache["v3b_macro"] = m
    return ctx._cache["v3b_macro"]


def v3b_features(ctx: LB.BookContext, use_vix3m: bool = True) -> pd.DataFrame:
    key = ("v3b_feat", bool(use_vix3m))
    if key not in ctx._cache:
        m = macro_frame(ctx)
        ctx._cache[key] = V.add_v3b_features(compute_regime_features(m), m, use_vix3m=use_vix3m)
    return ctx._cache[key]


def _freeze(o):
    if isinstance(o, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in o.items()))
    if isinstance(o, (list, tuple)):
        return tuple(_freeze(v) for v in o)
    return o


def signal_close(ctx: LB.BookContext, sig: dict, use_vix3m: bool = True) -> pd.Series:
    key = ("v3b_sig", _freeze(sig), bool(use_vix3m))
    if key not in ctx._cache:
        f = v3b_features(ctx, use_vix3m)
        ctx._cache[key] = V.signal_close(f, macro_frame(ctx), sig)
    return ctx._cache[key]


def _session_dates(ts) -> pd.DatetimeIndex:
    s = pd.to_datetime(ts)
    s = pd.DatetimeIndex(s)
    if s.tz is not None:
        s = s.tz_convert("America/New_York").tz_localize(None)
    return s.normalize()


def apply_throttle(trades: pd.DataFrame, gate_close: pd.Series, sleeves, mult: float) -> pd.DataFrame:
    """Scale (mult > 0) or drop (mult == 0) trades of `sleeves` whose signal-session close has gate >= 0.5."""
    t = trades.copy()
    sig = _session_dates(t["signal_session"])
    g = gate_close.reindex(sig).fillna(0.0).to_numpy(float)
    hit = t["sleeve"].isin(list(sleeves)).to_numpy() & (g >= 0.5)
    t["v3b_throttled"] = hit
    if mult <= 0.0:
        return t[~hit].copy()
    base = pd.to_numeric(t["size_mult"], errors="coerce").fillna(1.0) if "size_mult" in t.columns \
        else pd.Series(1.0, index=t.index)
    t["size_mult"] = np.where(hit, base * float(mult), base)
    return t


def build_book(ctx: LB.BookContext, spec: dict, signal_override: Optional[pd.Series] = None
               ) -> Tuple[pd.DataFrame, Optional[OverlaySpec], BookSimParams]:
    """(trades, overlay, sim) for a v3b spec; `signal_override` (close-indexed) replaces the computed signal (nulls)."""
    if not is_v3b(spec):
        return LB.build_book(ctx, spec)
    trades = LB.long_book(ctx, spec.get("long", {}).get("portfolio", "L0"))
    trades["sleeve"] = trades["sleeve"].astype(str)
    v = spec["v3b"]
    sig = signal_override if signal_override is not None else signal_close(ctx, v["signal"], v.get("use_vix3m", True))
    overlay = None
    ov = v.get("overlay")
    if ov:
        w = float(ov.get("weight", 0.5))
        mode = ov.get("mode", "equity_short")
        overlay = OverlaySpec(hedge_ratio=V.to_session_ratio(sig, w), symbol=ctx.cfg.MARKET_BENCHMARK,
                              betas=LB.betas(ctx), max_frac_equity=float(ov.get("max_frac_equity", w if mode ==
                                                                                   "equity_short" else 1.0)),
                              rebalance_band=float(ov.get("band", 0.01)), mode=mode, sleeve="v3b_overlay")
    th = v.get("throttle")
    if th:
        trades = apply_throttle(trades, sig, th.get("sleeves", ["gap_pead"]), float(th.get("mult", 0.0)))
    sim = dataclasses.replace(BookSimParams(**ctx.cfg.V2_BOOK_SIM_DEFAULTS), **spec.get("sim", {}))
    return trades, overlay, sim


def run_window(ctx: LB.BookContext, spec: dict, w0: str, w1: str, rt_bps: Optional[float] = None,
               borrow_bps: Optional[float] = None, idle: Optional[str] = None, overlay_override=None,
               signal_override: Optional[pd.Series] = None, size_scale: Optional[dict] = None):
    """Simulate any spec (v3b or v2/v3) on [w0, w1]; fresh $100k at w0, trades selected by signal session.

    size_scale={"sleeves": [...], "mult": x} uniformly rescales those sleeves (constant-ratio null for throttles)."""
    if not is_v3b(spec) and signal_override is None and size_scale is None:
        return LB.run_window(ctx, spec, w0, w1, rt_bps=rt_bps, borrow_bps=borrow_bps, idle=idle,
                             overlay_override=overlay_override)
    trades, overlay, sim = build_book(ctx, spec, signal_override=signal_override)
    if size_scale:
        hit = trades["sleeve"].isin(list(size_scale["sleeves"]))
        base = pd.to_numeric(trades["size_mult"], errors="coerce").fillna(1.0) if "size_mult" in trades.columns \
            else pd.Series(1.0, index=trades.index)
        trades = trades.copy()
        trades["size_mult"] = np.where(hit, base * float(size_scale["mult"]), base)
    costs = ctx.cfg.COSTS
    if rt_bps is not None:
        costs = dataclasses.replace(costs, cost_bps_per_side=rt_bps / 2.0)
        trades = LB.restate_book_costs(trades, costs)
    over = {}
    if borrow_bps is not None:
        over["borrow_bps"] = float(borrow_bps)
    if idle is not None:
        over["idle"] = idle
    if over:
        sim = dataclasses.replace(sim, **over)
    if overlay_override is not None:
        overlay = overlay_override
    t = LB.in_window(trades, w0, w1)
    return simulate_book(t, ctx.paths, ctx.paths[ctx.cfg.MARKET_BENCHMARK], sim, costs, start=LB._utc(w0),
                         end=LB._utc(w1, True), overlay=overlay)
