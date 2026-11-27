"""
Project Trident v2 - strictly causal Bull / Bear / Chop market regime classifier and regime-conditioned signals.

Every regime indicator at session t close uses ONLY market, stock breadth, and VIX bars up to and including t.
Actions taken at session s's OPEN always read the shifted `regime` / `sub_regime` columns (decided at s-1's close).
Signals decided at session t's close (`regime_close` / `sub_regime_close`) enter at t+1's open.

States
------
    BEAR           spy_close < SMA(trend_sma), SMA falling vs slope_lookback ago, stock breadth <= bear_breadth_max,
                   and VIX >= vix_bear_min
      BEAR_ACTIVE    BEAR and VIX > SMA(vix_sma)  (fear expanding / active selloff)
      BEAR_RECOVERY  BEAR and VIX <= SMA(vix_sma) (fear receding / rebound risk)
    BULL           not BEAR, spy_close > SMA(trend_sma), stock breadth >= bull_breadth_min, chop_idx < chop_threshold
    CHOP           all remaining sessions (sideways, choppy, transitional, or warmup)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd

from features.divergence_scanner import apply_signal_cooldown, wilder_atr
from features.ls_overlays import _daily_close

TZ_ET = "America/New_York"


@dataclass(frozen=True)
class RegimeParams:
    trend_sma: int = 50
    slope_lookback: int = 10
    chop_period: int = 14
    chop_threshold: float = 55.0
    breadth_sma: int = 50
    bull_breadth_min: float = 0.50
    bear_breadth_max: float = 0.45
    vix_sma: int = 10
    vix_bear_min: float = 18.0
    min_persist: int = 1

    def __post_init__(self) -> None:
        if self.trend_sma < 2 or self.slope_lookback < 1 or self.chop_period < 2:
            raise ValueError("trend_sma >= 2, slope_lookback >= 1, chop_period >= 2")
        if self.breadth_sma < 2 or self.vix_sma < 1 or self.min_persist < 1:
            raise ValueError("breadth_sma >= 2, vix_sma >= 1, min_persist >= 1")


def _norm_daily(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ_ET).tz_localize(None)
    out = df.copy()
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def compute_market_regime(
    d1: Dict[str, pd.DataFrame],
    vix: pd.DataFrame,
    stocks: Iterable[str],
    params: RegimeParams = RegimeParams(),
    benchmark: str = "SPY",
) -> pd.DataFrame:
    """Compute causal Bull / Bear / Chop state at each session close and next-open shifted state."""
    spy = _norm_daily(d1[benchmark])
    spy_close = spy["close"].astype(float)
    spy_high = spy["high"].astype(float)
    spy_low = spy["low"].astype(float)

    spy_sma = spy_close.rolling(params.trend_sma, min_periods=params.trend_sma).mean()
    spy_sma_slope = spy_sma / spy_sma.shift(params.slope_lookback) - 1.0

    prev_c = spy_close.shift(1)
    tr = pd.concat([(spy_high - spy_low), (spy_high - prev_c).abs(), (spy_low - prev_c).abs()], axis=1).max(axis=1)
    tr_sum = tr.rolling(params.chop_period, min_periods=params.chop_period).sum()
    hh = spy_high.rolling(params.chop_period, min_periods=params.chop_period).max()
    ll = spy_low.rolling(params.chop_period, min_periods=params.chop_period).min()
    span = (hh - ll).replace(0.0, np.nan)
    ratio = (tr_sum / span).where(lambda s: s > 0)
    chop_idx = 100.0 * np.log10(ratio) / math.log10(params.chop_period)

    above, valid = None, None
    for sym in stocks:
        if sym not in d1:
            continue
        c = _daily_close(d1[sym]).reindex(spy_close.index)
        sm = c.rolling(params.breadth_sma, min_periods=params.breadth_sma).mean()
        a = ((c > sm) & sm.notna()).astype(float)
        v = sm.notna().astype(float)
        above = a if above is None else above + a
        valid = v if valid is None else valid + v
    breadth = (above / valid.replace(0.0, np.nan)) if above is not None else pd.Series(np.nan, index=spy_close.index)

    if vix is not None and not vix.empty:
        vn = _norm_daily(vix)
        col = "vix_level" if "vix_level" in vn.columns else ("vix_close" if "vix_close" in vn.columns else "close")
        vix_close = vn[col].astype(float).reindex(spy_close.index).ffill()
    else:
        vix_close = pd.Series(np.nan, index=spy_close.index)
    vix_sma_val = vix_close.rolling(params.vix_sma, min_periods=params.vix_sma).mean()
    vol_expanding = (vix_close > vix_sma_val).fillna(False)

    is_bear = (
        (spy_close < spy_sma)
        & (spy_sma_slope < 0.0)
        & (breadth <= params.bear_breadth_max)
        & (vix_close >= params.vix_bear_min)
    ).fillna(False)
    is_bull = (
        (~is_bear)
        & (spy_close > spy_sma)
        & (breadth >= params.bull_breadth_min)
        & (chop_idx < params.chop_threshold)
    ).fillna(False)

    raw_reg = np.where(is_bear.to_numpy(), "BEAR", np.where(is_bull.to_numpy(), "BULL", "CHOP"))
    if params.min_persist > 1:
        cur = "CHOP"
        pending = None
        streak = 0
        persisted = []
        for r in raw_reg:
            if r == cur:
                pending = None
                streak = 0
            else:
                if r == pending:
                    streak += 1
                else:
                    pending = r
                    streak = 1
                if streak >= params.min_persist:
                    cur = r
                    pending = None
                    streak = 0
            persisted.append(cur)
        regime_close = pd.Series(persisted, index=spy_close.index, dtype=object)
    else:
        regime_close = pd.Series(raw_reg, index=spy_close.index, dtype=object)

    sub_regime_close = pd.Series(
        np.where(
            regime_close == "BEAR",
            np.where(vol_expanding, "BEAR_ACTIVE", "BEAR_RECOVERY"),
            regime_close,
        ),
        index=spy_close.index,
        dtype=object,
    )

    out = pd.DataFrame(
        {
            "spy_close": spy_close,
            "spy_sma": spy_sma,
            "spy_sma_slope": spy_sma_slope,
            "chop_idx": chop_idx,
            "breadth": breadth,
            "vix_close": vix_close,
            "vix_sma": vix_sma_val,
            "vol_expanding": vol_expanding,
            "regime_close": regime_close,
            "sub_regime_close": sub_regime_close,
            "regime": regime_close.shift(1).fillna("CHOP"),
            "sub_regime": sub_regime_close.shift(1).fillna("CHOP"),
            "vol_expanding_open": vol_expanding.shift(1, fill_value=False).astype(bool),
        },
        index=spy_close.index,
    )
    return out


def regime_overlay_ratio(
    reg_df: pd.DataFrame,
    active_regimes: Sequence[str],
    weight: float,
    use_sub_regime: bool = True,
) -> pd.Series:
    """Session-indexed target ratio applied at session s's OPEN (reads shifted regime/sub_regime from s-1 close)."""
    col = "sub_regime" if use_sub_regime else "regime"
    active = set(active_regimes)
    return pd.Series(np.where(reg_df[col].isin(active), float(weight), 0.0), index=reg_df.index, dtype=float)


def bear_etf_eligible_sessions(
    d1: Dict[str, pd.DataFrame],
    etfs: Sequence[str],
    start,
    end,
    atr_period: int = 14,
    min_dollar_volume: float = 50e6,
) -> pd.DataFrame:
    """Eligible liquid ETF sessions (for matched random-short baseline draws)."""
    s0, e0 = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    parts = []
    for sym in etfs:
        if sym not in d1:
            continue
        df = _norm_daily(d1[sym])
        atr = wilder_atr(df["high"].astype(float), df["low"].astype(float), df["close"].astype(float), atr_period)
        dv = (df["close"].astype(float) * df["volume"].astype(float)).rolling(20, min_periods=10).median()
        nxt = pd.Series(df.index, index=df.index).shift(-1)
        ok = (
            atr.notna()
            & np.isfinite(atr)
            & (atr > 0)
            & dv.notna()
            & (dv >= min_dollar_volume)
            & nxt.notna()
            & (df.index >= s0)
            & (df.index <= e0)
        )
        if not ok.any():
            continue
        parts.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "signal_session": pd.DatetimeIndex(df.index[ok]),
                    "entry_session": nxt[ok].to_numpy(),
                    "atr_at_signal": atr.to_numpy(float)[ok.to_numpy()],
                    "sector_etf": sym,
                }
            )
        )
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def generate_bear_etf_shorts(
    d1: Dict[str, pd.DataFrame],
    vix: pd.DataFrame,
    reg_df: pd.DataFrame,
    etfs: Sequence[str],
    start,
    end,
    active_regimes: Sequence[str] = ("BEAR_ACTIVE",),
    etf_sma: int = 20,
    mom_lookback: int = 20,
    top_k: int = 3,
    require_red_bar: bool = True,
    atr_period: int = 14,
    min_dollar_volume: float = 50e6,
    cooldown_days: int = 0,
) -> pd.DataFrame:
    """Generate causal ETF breakdown short candidates strictly in `active_regimes` (at signal session close)."""
    del vix  # reg_df already carries causal regime_close / sub_regime_close incorporating VIX
    s0, e0 = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    active = set(active_regimes)
    rc_series = reg_df["regime_close"]
    sub_series = reg_df["sub_regime_close"]

    rows = []
    for sym in etfs:
        if sym not in d1:
            continue
        df = _norm_daily(d1[sym])
        opn = df["open"].astype(float)
        hi = df["high"].astype(float)
        lo = df["low"].astype(float)
        cl = df["close"].astype(float)
        vol = df["volume"].astype(float)

        atr = wilder_atr(hi, lo, cl, atr_period)
        natr = atr / cl * 100.0
        dv = (cl * vol).rolling(20, min_periods=10).median()
        sma = cl.rolling(etf_sma, min_periods=etf_sma).mean()
        ret_mom = cl / cl.shift(mom_lookback) - 1.0
        nxt = pd.Series(df.index, index=df.index).shift(-1)

        rc = rc_series.reindex(df.index)
        sub_rc = sub_series.reindex(df.index)
        reg_ok = sub_rc.isin(active) | (rc.isin(active) if "BEAR" in active else False)

        ok = (
            reg_ok
            & atr.notna()
            & np.isfinite(atr)
            & (atr > 0)
            & dv.notna()
            & (dv >= min_dollar_volume)
            & sma.notna()
            & (cl < sma)
            & ret_mom.notna()
            & (ret_mom < 0.0)
            & nxt.notna()
            & (df.index >= s0)
            & (df.index <= e0)
        )
        if require_red_bar:
            ok &= cl < opn

        if cooldown_days > 0 and ok.any():
            sig = pd.Series(np.where(ok.to_numpy(), -1, 0), index=df.index, dtype=np.int64)
            sig = apply_signal_cooldown(sig, pd.Series(df.index, index=df.index), cooldown_days)
            ok = sig == -1

        if not ok.any():
            continue

        idx = df.index[ok]
        part = pd.DataFrame(
            {
                "symbol": sym,
                "signal_session": pd.DatetimeIndex(idx),
                "entry_session": nxt.loc[idx].to_numpy(),
                "direction": -1,
                "sector_etf": sym,
                "atr": atr.loc[idx].to_numpy(float),
                "atr_at_signal": atr.loc[idx].to_numpy(float),
                "natr_14": natr.loc[idx].to_numpy(float),
                "dollar_vol_med": dv.loc[idx].to_numpy(float),
                "ret_mom": ret_mom.loc[idx].to_numpy(float),
                "signal_strength": (-ret_mom.loc[idx]).to_numpy(float),
                "close": cl.loc[idx].to_numpy(float),
                "signal_close": cl.loc[idx].to_numpy(float),
                "entry_slot": 0,
                "regime_close": rc.loc[idx].to_numpy(),
                "sub_regime_close": sub_rc.loc[idx].to_numpy(),
            }
        )
        rows.append(part)

    if not rows:
        return pd.DataFrame()
    all_cands = pd.concat(rows, ignore_index=True)
    all_cands = all_cands.sort_values(
        ["signal_session", "signal_strength", "symbol"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    if top_k is not None and top_k > 0:
        all_cands = all_cands.groupby("signal_session", sort=False).head(int(top_k))
    return all_cands.reset_index(drop=True)
