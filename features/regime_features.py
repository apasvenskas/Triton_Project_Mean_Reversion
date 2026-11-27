"""
Project Trident v3 - strictly causal market return, Garman-Klass HAR-RV, and VIX term-structure features.

Every row at index t depends exclusively on bars <= t.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

CORE_FEATURE_COLS: Tuple[str, ...] = (
    "ret_5d",
    "ret_21d",
    "dd_vol_21d",
    "har_spread_w_m",
    "har_spread_d_w",
    "vrp_22d",
    "vix_curve_1m3m",
    "vix_impulse_10d",
)


def compute_regime_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal return, daily Garman-Klass HAR-RV vol spread, and VIX curve features."""
    df = macro_df.sort_index().copy()
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    vix = df["vix"].astype(float).ffill()

    prev_c = c.shift(1)
    r_1d = np.log(c / prev_c)
    ret_5d = np.log(c / c.shift(5))
    ret_21d = np.log(c / c.shift(21))

    # Overnight-augmented Garman-Klass variance estimator on daily OHLC bars
    u = np.log(h / o)
    d = np.log(l / o)
    co = np.log(c / o)
    gk_intraday = 0.5 * (u - d) ** 2 - (2.0 * np.log(2.0) - 1.0) * (co ** 2)
    gk_intraday = np.maximum(gk_intraday, 1e-10)
    oc = (np.log(o / prev_c) ** 2).fillna(0.0)
    var_1d = np.maximum(gk_intraday + oc, 1e-10)

    var_5d = var_1d.rolling(5, min_periods=5).mean()
    var_22d = var_1d.rolling(22, min_periods=22).mean()

    rv_1d = 100.0 * np.sqrt(252.0 * var_1d)
    rv_5d = 100.0 * np.sqrt(252.0 * var_5d)
    rv_22d = 100.0 * np.sqrt(252.0 * var_22d)

    # 21-day downside semivariance -> log annualized downside vol (%)
    neg_r = np.minimum(r_1d, 0.0)
    dd_var_21d = (neg_r ** 2).rolling(21, min_periods=21).mean()
    dd_vol_21d = np.log(100.0 * np.sqrt(252.0 * dd_var_21d + 1e-8))

    har_spread_w_m = np.log(rv_5d / rv_22d)
    har_spread_d_w = np.log(rv_1d / rv_5d)
    vrp_22d = np.log(vix / rv_22d)

    vix_sma63 = vix.rolling(63, min_periods=22).mean()
    vix_curve_proxy = np.log(vix / vix_sma63)
    has_vix3m = "vix3m" in df.columns and int(df["vix3m"].notna().sum()) >= 63
    if has_vix3m:
        vix3m = df["vix3m"].astype(float).ffill()
        real_curve = np.log(vix / vix3m)
        vix_curve_1m3m = real_curve.where(real_curve.notna(), vix_curve_proxy)
    else:
        vix_curve_1m3m = vix_curve_proxy

    vix_ema10 = vix.ewm(span=10, adjust=False, min_periods=10).mean()
    vix_impulse_10d = np.log(vix / vix_ema10)

    vix_curve_9d1m = (
        np.log(df["vix9d"].astype(float) / vix)
        if "vix9d" in df.columns and int(df["vix9d"].notna().sum()) >= 22
        else pd.Series(np.nan, index=df.index)
    )
    vix_curve_3m6m = (
        np.log(df["vix3m"].astype(float) / df["vix6m"].astype(float))
        if has_vix3m and "vix6m" in df.columns and int(df["vix6m"].notna().sum()) >= 22
        else pd.Series(np.nan, index=df.index)
    )

    stress_proxy = -ret_21d + 0.25 * dd_vol_21d + 0.5 * vix_curve_1m3m

    out = pd.DataFrame(
        {
            "close": c,
            "vix": vix,
            "r_1d": r_1d,
            "ret_5d": ret_5d,
            "ret_21d": ret_21d,
            "rv_1d": rv_1d,
            "rv_5d": rv_5d,
            "rv_22d": rv_22d,
            "dd_vol_21d": dd_vol_21d,
            "har_spread_w_m": har_spread_w_m,
            "har_spread_d_w": har_spread_d_w,
            "vrp_22d": vrp_22d,
            "vix_curve_1m3m": vix_curve_1m3m,
            "vix_curve_proxy": vix_curve_proxy,
            "vix_curve_9d1m": vix_curve_9d1m,
            "vix_curve_3m6m": vix_curve_3m6m,
            "vix_impulse_10d": vix_impulse_10d,
            "stress_proxy": stress_proxy,
        },
        index=df.index,
    )
    return out
