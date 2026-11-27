"""
Project Trident - Phase 1 price-dislocation scanner.

Computes, per symbol, on the scan timeframe ("1H" RTH bars or "1D" bars):

    ret            log return of the stock
    sector_ret     log return of its sector ETF on the same bar
    beta           rolling OLS beta of ret on sector_ret, estimated through t-1 (strictly causal)
    resid          sector-detrended residual return: ret - beta_{t-1} * sector_ret
    resid_cum      cumulative residual "spread" X_t = sum(resid)
    zscore         rolling Z-score of X_t over `zscore_window_days`
    ou_b/ou_score  rolling AR(1) fit X_t = a + b X_{t-1} + e  ->  Ornstein-Uhlenbeck parameters
    half_life_days OU half-life ln(2) / -ln(b), expressed in trading days
    natr_14        daily ATR(14) / close * 100 (prior completed session when scanning intraday)
    rvol_z         Z-score of log volume vs. the same intraday slot over the trailing N sessions
    gap_atr        today's opening gap vs. yesterday's close, in units of yesterday's ATR

Long-horizon context (daily; mapped with the same causality rule as ATR - the PRIOR completed session
for an intraday scan, the signal session itself for a daily scan):

    drawdown_from_peak_252d / _504d   close / rolling high - 1 (rolling highs report from LT_MIN_PERIODS sessions)
    days_since_peak_252d              sessions since the 252-session high was set
    rebound_from_52w_low              close / 252-session low - 1
    lt_swing_peak                     rolling high over ScannerParams.peak_lookback_days (0 = all-time): the
                                      anchor of drawdown_from_lt_peak and of the "peak_recovery_50" take-profit
    vix_high, vix_rolling_max_20d, vix_pct_252d, vix_peak_reversal, vix_regime   VIX stress state

Signal modes (ScannerParams.signal_mode)
----------------------------------------
"zscore"        Sleeve 1: the sector-detrended dislocation rule. The long-horizon fields act as optional
                overlays (e.g. vix_max_for_entry = crisis guard); all are off by default.
"capitulation"  Sleeve 2: long-only, no z-score. Fires on every bar where the enabled conditions hold
                (deep drawdown from the long-term peak and/or VIX stress, optionally a stabilisation
                confirmation), de-duplicated by signal_cooldown_days.
"gap_pead"      Confluence A (daily scan): opening gap >= gap_atr_min x the PRIOR session's ATR + a continuation
                bar (close > open) + a volume surge (session volume >= vol_surge_min x the median of the prior
                vol_surge_window_days sessions). confluence_side "short" mirrors it (gap down, red bar).
"panic_hammer"  Confluence B (daily scan, long): broad stress (market close-to-close return over
                mkt_stress_lookback_days <= mkt_stress_drop) + idiosyncratic washout (the stock's return over
                washout_lookback_days <= washout_drop) + a reversal candle (close > open and close in the top
                (1 - hammer_close_pos_min) of the session range).
                Both confluence modes are decided at the signal session's close and entered at the next
                session's open (or after its first RTH hour with daily_entry_slot = 1 on the 1H path).
"rally_fade"    v2 short sleeve (daily scan, SHORT only; meant for SPY + the sector ETFs): a bear-market rally
                fade. The instrument is in a downtrend (close < SMA(fade_trend_sma) and that SMA is lower than
                fade_slope_lookback sessions ago) and has just rallied hard (Wilder RSI(fade_rsi_period) >=
                fade_rsi_min). Decided at the signal close, entered short at the next open.

Every feature on a bar uses only data available at that bar's close. An event fires on a bar
and is entered at the OPEN of the next bar.

QuantConnect portability
------------------------
Nothing here touches files, APIs or global config. In a QCAlgorithm you can pull a history
window with self.History(...), call `compute_symbol_features` on it and pass the last row to
`evaluate_entry`, which is the scalar twin of the vectorised rule used in the backtest
(parity is asserted in tests).

Note on the OU half-life: on a finite window OLS biases b below 1 even for a pure random walk
(Dickey-Fuller bias), so a random walk fitted on W bars shows a half-life of roughly W/8 bars.
Treat half-life as a ranking feature and read the diagnostics before trusting it as a filter.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TZ_ET = "America/New_York"
RTH_OPEN_MINUTE = 9 * 60 + 30
BARS_PER_DAY = {"1H": 7, "1D": 1}

LONG = 1
SHORT = -1

VIX_CRISIS_LEVEL = 50.0                       # vix_peak_reversal looks for a pierce of this level
VIX_REGIME_EDGES = (20.0, 30.0, 40.0, 50.0)   # vix_regime = number of edges <= VIX close (0 calm ... 4 capitulation)
LT_MIN_PERIODS = 63                           # sessions before a long-term rolling extreme is reported; until the
                                              # full window is available it is the extreme of the history seen so far
SIGNAL_MODES = ("zscore", "capitulation", "gap_pead", "panic_hammer", "rally_fade")
CONFLUENCE_MODES = ("gap_pead", "panic_hammer")
FADE_MODES = ("rally_fade",)
DAILY_EVENT_MODES = CONFLUENCE_MODES + FADE_MODES      # daily-bar event sleeves (random pool = any liquid session)
# columns the confluence modes add to their candidates (zscore / capitulation exports are unchanged)
CONFLUENCE_COLUMNS = ["vol_ratio", "ret_washout", "mkt_ret_stress", "gap_pct", "signal_strength"]
FADE_COLUMNS = ["sma_trend", "trend_slope", "rsi_fast", "signal_strength"]


@dataclass
class ScannerParams:
    """All scanner knobs. Windows are in trading days and converted to bars internally."""

    scan_timeframe: str = "1H"
    beta_window_days: int = 60
    zscore_window_days: int = 20
    ou_window_days: int = 30
    rvol_lookback_days: int = 20
    atr_period: int = 14
    dollar_volume_window_days: int = 20
    swing_window_bars: int = 20            # pre-drop swing high/low lookback (bars, incl. signal bar)
    range_window_days: int = 20            # range used for range_retracement_pct

    z_entry: float = 2.0
    z_cap: Optional[float] = None          # ignore |z| above this (None = no cap)
    trigger: str = "cross"                 # "cross": fire when z crosses the band; "level": every bar beyond it

    half_life_min_days: float = 0.0
    half_life_max_days: float = 5.0
    rvol_z_min: Optional[float] = None
    rvol_z_max: Optional[float] = None
    natr_min: float = 0.75                 # percent
    natr_max: float = 12.0                 # percent
    min_dollar_volume: float = 25e6        # trailing median daily dollar volume
    max_gap_atr_long: Optional[float] = None   # reject longs if today's opening gap_atr > this (None = off)
    min_gap_atr_short: Optional[float] = None  # reject shorts if today's opening gap_atr < this (None = off)
    min_range_retracement_pct: Optional[float] = None  # reject longs if range_retracement_pct < this (None = off)

    directions: Tuple[str, ...] = ("long", "short")

    # ---- long-horizon overlays / Sleeve 2 (every default is "off": base and refined are unaffected) ----
    signal_mode: str = "zscore"                      # "zscore" | "capitulation" (see module docstring)
    max_drawdown_from_peak: Optional[float] = None   # longs need drawdown_from_lt_peak <= this (e.g. -0.45)
    min_drawdown_from_peak: Optional[float] = None   # ... and >= this catastrophic floor (e.g. -0.80)
    peak_lookback_days: int = 504                    # lt_swing_peak anchor: rolling high over N sessions (0 = all-time)
    vix_min_level: Optional[float] = None            # longs need VIX stress >= this
    vix_use_intraday_high: bool = False              # VIX stress = the session HIGH instead of the close
    require_vix_reversal: bool = False               # with vix_min_level: VIX pierced the level within 20 sessions
                                                     # and has curled down (lower close, off its 5-session high)
    vix_max_for_entry: Optional[float] = None        # crisis guard, both sides: no entry while VIX stress >= this
    require_trend_stabilization: bool = False        # longs need close > SMA(stabilization_sma_bars) on the scan bars
    stabilization_sma_bars: int = 10
    signal_cooldown_days: int = 0                    # sessions to stay silent after a signal fires (0 = off)

    # ---- confluence modes (gap_pead / panic_hammer); inert for zscore and capitulation ----
    gap_atr_min: float = 1.5               # gap_pead: |opening gap| >= this many prior-session ATRs
    require_green_bar: bool = True          # close > open on the signal session (close < open for a short gap_pead)
    vol_surge_min: float = 2.0              # gap_pead: session volume >= this x the prior-session median volume
    vol_surge_window_days: int = 20         # ... median over this many sessions, the signal session excluded
    confluence_side: str = "long"           # gap_pead: "long" (gap-up continuation) | "short" (gap-down breakdown)
    mkt_stress_lookback_days: int = 5       # panic_hammer: market close-to-close return over N sessions ...
    mkt_stress_drop: float = -0.04          # ... at or below this (broad stress)
    washout_lookback_days: int = 3          # panic_hammer: the stock's close-to-close return over N sessions ...
    washout_drop: float = -0.06             # ... at or below this (idiosyncratic washout)
    hammer_close_pos_min: float = 0.60      # panic_hammer: (close - low) / (high - low) at or above this
    min_price: Optional[float] = None       # reject a signal whose signal-session close is below this (None = off)
    daily_entry_slot: int = 0               # daily scans: 1H slot entered next session (0 = the open; 1 = after the
                                            # first RTH hour, which needs the 1H path)
    # ---- v2 rally_fade (short); inert for every other mode ----
    fade_trend_sma: int = 100               # downtrend: close < SMA(this) ...
    fade_slope_lookback: int = 20           # ... and SMA(this) today < SMA 20 sessions ago (falling)
    fade_rsi_period: int = 2                # Wilder RSI period of the rally trigger
    fade_rsi_min: float = 90.0              # rally: RSI >= this at the signal close

    def __post_init__(self) -> None:
        if self.scan_timeframe not in BARS_PER_DAY:
            raise ValueError(f"scan_timeframe must be one of {list(BARS_PER_DAY)}")
        if self.trigger not in ("cross", "level"):
            raise ValueError("trigger must be 'cross' or 'level'")
        bad = set(self.directions) - {"long", "short"}
        if bad:
            raise ValueError(f"unknown directions: {bad}")
        if self.z_entry <= 0:
            raise ValueError("z_entry must be positive")
        if self.signal_mode not in SIGNAL_MODES:
            raise ValueError(f"signal_mode must be one of {SIGNAL_MODES}")
        if self.signal_mode == "capitulation":
            if self.max_drawdown_from_peak is None and self.vix_min_level is None:
                raise ValueError("capitulation mode needs max_drawdown_from_peak and/or vix_min_level")
            if tuple(self.directions) != ("long",):
                raise ValueError("capitulation mode is long-only: directions must be ('long',)")
        for name in ("max_drawdown_from_peak", "min_drawdown_from_peak"):
            v = getattr(self, name)
            if v is not None and not -1.0 <= v <= 0.0:
                raise ValueError(f"{name} is a drawdown fraction in [-1, 0], got {v}")
        if (self.max_drawdown_from_peak is not None and self.min_drawdown_from_peak is not None
                and self.min_drawdown_from_peak > self.max_drawdown_from_peak):
            raise ValueError("min_drawdown_from_peak (floor) must be <= max_drawdown_from_peak")
        if self.require_vix_reversal and self.vix_min_level is None:
            raise ValueError("require_vix_reversal needs vix_min_level")
        if (self.vix_min_level is not None and self.vix_max_for_entry is not None
                and self.vix_max_for_entry <= self.vix_min_level and not self.require_vix_reversal):
            raise ValueError("vix_max_for_entry <= vix_min_level can never fire")
        if self.peak_lookback_days < 0 or self.signal_cooldown_days < 0 or self.stabilization_sma_bars < 2:
            raise ValueError("peak_lookback_days / signal_cooldown_days must be >= 0 and stabilization_sma_bars >= 2")
        if self.signal_mode in CONFLUENCE_MODES:
            if self.scan_timeframe != "1D":
                raise ValueError(f"{self.signal_mode} is a daily-bar confluence: scan_timeframe must be '1D'")
            if self.confluence_side not in ("long", "short"):
                raise ValueError("confluence_side must be 'long' or 'short'")
            if self.signal_mode == "panic_hammer" and (tuple(self.directions) != ("long",) or self.confluence_side != "long"):
                raise ValueError("panic_hammer is long-only")
            if tuple(self.directions) != (self.confluence_side,):
                raise ValueError("a confluence profile trades one side: directions must equal (confluence_side,)")
        if self.gap_atr_min <= 0 or self.vol_surge_min <= 0 or self.vol_surge_window_days < 3:
            raise ValueError("gap_atr_min and vol_surge_min must be > 0 and vol_surge_window_days >= 3")
        if self.mkt_stress_drop >= 0 or self.washout_drop >= 0:
            raise ValueError("mkt_stress_drop and washout_drop are drops: they must be negative")
        if self.mkt_stress_lookback_days < 1 or self.washout_lookback_days < 1:
            raise ValueError("stress / washout lookbacks must be >= 1 session")
        if not 0.0 <= self.hammer_close_pos_min <= 1.0:
            raise ValueError("hammer_close_pos_min must be in [0, 1]")
        if self.min_price is not None and self.min_price <= 0:
            raise ValueError("min_price must be > 0 or None")
        if not 0 <= self.daily_entry_slot <= 6:
            raise ValueError("daily_entry_slot must be an RTH 1H slot in 0..6")
        if self.signal_mode in FADE_MODES:
            if self.scan_timeframe != "1D":
                raise ValueError("rally_fade is a daily-bar sleeve: scan_timeframe must be '1D'")
            if tuple(self.directions) != ("short",):
                raise ValueError("rally_fade is short-only: directions must be ('short',)")
            if self.fade_trend_sma < 5 or self.fade_slope_lookback < 1 or self.fade_rsi_period < 2:
                raise ValueError("fade_trend_sma >= 5, fade_slope_lookback >= 1, fade_rsi_period >= 2")
            if not 50.0 < self.fade_rsi_min < 100.0:
                raise ValueError("fade_rsi_min must be in (50, 100)")

    @property
    def has_overlays(self) -> bool:
        """True when any long-horizon filter is switched on."""
        return (self.max_drawdown_from_peak is not None or self.min_drawdown_from_peak is not None
                or self.vix_min_level is not None or self.vix_max_for_entry is not None
                or self.require_trend_stabilization)

    @property
    def bars_per_day(self) -> int:
        return BARS_PER_DAY[self.scan_timeframe]

    def bars(self, days: float) -> int:
        return max(2, int(round(days * self.bars_per_day)))


# --------------------------------------------------------------------------------------
# Primitive indicators
# --------------------------------------------------------------------------------------
def wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rolling_beta(y: pd.Series, x: pd.Series, window: int, min_frac: float = 0.8) -> pd.Series:
    mp = max(3, int(window * min_frac))
    cov = y.rolling(window, min_periods=mp).cov(x)
    var = x.rolling(window, min_periods=mp).var()
    return cov / var.replace(0.0, np.nan)


def rolling_ou(x_series: pd.Series, window: int) -> pd.DataFrame:
    """Rolling AR(1) fit of X_t on X_{t-1}; returns b, half-life (bars), equilibrium s-score."""
    y = x_series
    x = x_series.shift(1)
    roll_y = y.rolling(window, min_periods=window)
    roll_x = x.rolling(window, min_periods=window)
    cov = roll_y.cov(x)
    var_x = roll_x.var()
    var_y = roll_y.var()
    b = cov / var_x.replace(0.0, np.nan)
    a = roll_y.mean() - b * roll_x.mean()
    sse = ((var_y - b * cov) * (window - 1)).clip(lower=0.0)
    var_e = sse / max(window - 2, 1)

    mean_reverting = (b > 0) & (b < 1)
    b_mr = b.where(mean_reverting)
    kappa = -np.log(b_mr)
    half_life = np.log(2.0) / kappa
    half_life = half_life.where(mean_reverting, np.where(b >= 1, np.inf, np.nan))
    m = a / (1.0 - b_mr)
    sigma_eq = np.sqrt(var_e / (1.0 - b_mr ** 2))
    s_score = (y - m) / sigma_eq.replace(0.0, np.nan)
    return pd.DataFrame({"ou_b": b, "half_life_bars": half_life, "ou_score": s_score}, index=x_series.index)


def slot_rvol_zscore(volume: pd.Series, slot: pd.Series, lookback: int) -> pd.Series:
    """log-volume Z-score vs. the same slot over the previous `lookback` sessions (current bar excluded)."""
    lv = np.log1p(volume.astype(float))
    grouped = lv.groupby(slot)
    mp = max(3, lookback // 2)
    mu = grouped.transform(lambda s: s.shift(1).rolling(lookback, min_periods=mp).mean())
    sd = grouped.transform(lambda s: s.shift(1).rolling(lookback, min_periods=mp).std())
    return (lv - mu) / sd.replace(0.0, np.nan)


# --------------------------------------------------------------------------------------
# Daily context
# --------------------------------------------------------------------------------------
VIX_STRESS_COLUMNS = ["vix_high", "vix_rolling_max_20d", "vix_close_max_20d", "vix_pct_252d", "vix_curl_down",
                      "vix_peak_reversal", "vix_regime"]
_VIX_NEUTRAL = {"vix_high": 20.0, "vix_rolling_max_20d": 20.0, "vix_close_max_20d": 20.0, "vix_pct_252d": 0.5,
                "vix_curl_down": 0.0, "vix_peak_reversal": 0.0, "vix_regime": 1.0}
LT_STRUCTURE_COLUMNS = ["peak_252d", "peak_504d", "low_252d", "drawdown_from_peak_252d", "drawdown_from_peak_504d",
                        "days_since_peak_252d", "rebound_from_52w_low", "lt_swing_peak", "drawdown_from_lt_peak",
                        "lt_hist_days"]
LONGTERM_CTX_COLUMNS = LT_STRUCTURE_COLUMNS + VIX_STRESS_COLUMNS


def vix_stress_features(close: pd.Series, high: Optional[pd.Series] = None) -> pd.DataFrame:
    """Causal VIX stress state on the series' own calendar (row t uses closes / highs through t only)."""
    close = close.astype(float)
    high = close if high is None else high.astype(float).fillna(close)
    out = pd.DataFrame(index=close.index)
    out["vix_high"] = high
    out["vix_rolling_max_20d"] = high.rolling(20, min_periods=1).max()
    out["vix_close_max_20d"] = close.rolling(20, min_periods=1).max()
    out["vix_pct_252d"] = close.rolling(252, min_periods=126).rank(pct=True)
    curl = (close < close.shift(1)) & (close < high.rolling(5, min_periods=1).max())
    out["vix_curl_down"] = curl.astype(float)
    out["vix_peak_reversal"] = (curl & (out["vix_rolling_max_20d"] >= VIX_CRISIS_LEVEL)).astype(float)
    regime = np.searchsorted(np.asarray(VIX_REGIME_EDGES), close.to_numpy(dtype=float), side="right").astype(float)
    out["vix_regime"] = np.where(close.notna().to_numpy(), regime, np.nan)
    return out


def long_term_structure(d: pd.DataFrame, peak_lookback_days: int = 504) -> pd.DataFrame:
    """Rolling long-term extremes and drawdowns of one symbol's daily bars (row t uses bars through t only)."""
    high, low, close = d["high"].astype(float), d["low"].astype(float), d["close"].astype(float)
    mp = LT_MIN_PERIODS
    out = pd.DataFrame(index=d.index)
    out["peak_252d"] = high.rolling(252, min_periods=mp).max()
    out["peak_504d"] = high.rolling(504, min_periods=mp).max()
    out["low_252d"] = low.rolling(252, min_periods=mp).min()
    out["drawdown_from_peak_252d"] = close / out["peak_252d"] - 1.0
    out["drawdown_from_peak_504d"] = close / out["peak_504d"] - 1.0
    # sessions since the most recent occurrence of the 252-session high (0 = today set it)
    out["days_since_peak_252d"] = high.rolling(252, min_periods=mp).apply(lambda x: float(np.argmax(x[::-1])), raw=True)
    out["rebound_from_52w_low"] = close / out["low_252d"] - 1.0
    n = int(peak_lookback_days or 0)
    peak = high.rolling(n, min_periods=min(mp, n)).max() if n > 0 else high.expanding(min_periods=mp).max()
    out["lt_swing_peak"] = peak
    out["drawdown_from_lt_peak"] = close / peak - 1.0
    out["lt_hist_days"] = np.arange(1, len(d) + 1, dtype=float)     # daily sessions of history behind each row
    return out


def compute_daily_context(daily: pd.DataFrame, atr_period: int = 14, dv_window: int = 20,
                          vix_daily: Optional[pd.DataFrame] = None, peak_lookback_days: int = 504,
                          core_start=None) -> pd.DataFrame:
    """Daily ATR, NATR, trailing median dollar volume, opening gap, VIX regime and long-term structure.
    Index = session date.

    core_start (optional): the short-horizon columns (atr, natr_14, dollar_vol_med, gap_atr, vix_level,
    vix_zscore_20d) are computed from this date on, exactly as if `daily` began there, and are NaN
    before it. The long-term columns always use the whole frame. This lets a run load years of extra
    daily warm-up for the 252d / 504d peaks without moving the Wilder ATR seed of the tactical sleeve.
    """
    full = daily.sort_index()
    d = full if core_start is None else full.loc[full.index >= pd.Timestamp(core_start)]
    atr = wilder_atr(d["high"], d["low"], d["close"], atr_period)
    out = pd.DataFrame(index=d.index)
    out["atr"] = atr
    out["natr_14"] = atr / d["close"] * 100.0
    out["dollar_vol_med"] = (d["close"] * d["volume"]).rolling(dv_window, min_periods=max(3, dv_window // 2)).median()
    out["gap_atr"] = (d["open"] - d["close"].shift(1)) / atr.shift(1)
    if vix_daily is not None and not vix_daily.empty:
        vix = vix_daily.sort_index()
        vx = vix.reindex(d.index).ffill(limit=5)
        out["vix_level"] = vx["vix_level"].fillna(20.0)
        out["vix_zscore_20d"] = vx["vix_zscore_20d"].fillna(0.0)
        # stress state is computed on the VIX's own calendar, then aligned to this symbol's sessions
        stress = vix_stress_features(vix["vix_level"], vix["vix_high"] if "vix_high" in vix else None)
        stress = stress.reindex(full.index).ffill(limit=5)
    else:
        # Fallback if VIX is not provided: annualized 20d realized vol proxy
        rv = np.log(d["close"]).diff().rolling(20, min_periods=5).std() * np.sqrt(252.0) * 100.0
        rv_mu = rv.rolling(20, min_periods=5).mean()
        rv_sd = rv.rolling(20, min_periods=5).std().replace(0.0, np.nan)
        out["vix_level"] = rv.fillna(20.0)
        out["vix_zscore_20d"] = ((rv - rv_mu) / rv_sd).fillna(0.0)
        rv_full = np.log(full["close"]).diff().rolling(20, min_periods=5).std() * np.sqrt(252.0) * 100.0
        stress = vix_stress_features(rv_full.fillna(20.0))
    if core_start is not None:
        out = out.reindex(full.index)
    for c in VIX_STRESS_COLUMNS:
        out[c] = stress[c].fillna(_VIX_NEUTRAL[c])
    lt = long_term_structure(full, peak_lookback_days)
    for c in LT_STRUCTURE_COLUMNS:
        out[c] = lt[c]
    return out


def session_and_slot(index: pd.DatetimeIndex, timeframe: str) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    if timeframe == "1D":
        sess = pd.DatetimeIndex(index).normalize()
        if sess.tz is not None:
            sess = sess.tz_localize(None)
        return sess, np.zeros(len(index), dtype=np.int64)
    et = index.tz_convert(TZ_ET)
    sess = et.normalize().tz_localize(None)
    minutes = et.hour * 60 + et.minute
    slot = ((np.asarray(minutes) - RTH_OPEN_MINUTE) // 60).astype(np.int64)
    return sess, slot


# --------------------------------------------------------------------------------------
# Feature panel
# --------------------------------------------------------------------------------------
FEATURE_COLUMNS = [
    "zscore", "ou_score", "ou_b", "half_life_days", "beta", "rvol_z", "natr_14", "rsi_14",
    "gap_atr", "resid_ret_1d", "resid_ret_5d", "sector_ret_5d", "dollar_vol_med",
    "drop_from_high_atr", "rally_from_low_atr", "retracement_50_atr", "range_retracement_pct",
    "vix_level", "vix_zscore_20d", "bar_close_pos", "bar_is_green",
]
# Long-horizon drawdown / VIX stress state (appended, so the columns above keep their order in every export).
LONGTERM_FEATURE_COLUMNS = [
    "drawdown_from_peak_252d", "drawdown_from_peak_504d", "days_since_peak_252d", "rebound_from_52w_low",
    "vix_high", "vix_rolling_max_20d", "vix_pct_252d", "vix_peak_reversal", "vix_regime",
]
FEATURE_COLUMNS = FEATURE_COLUMNS + LONGTERM_FEATURE_COLUMNS
# price levels the engine needs: swing_* for the retracement TPs, lt_swing_peak for "peak_recovery_50"
SWING_COLUMNS = ["swing_high_20", "swing_low_20", "lt_swing_peak"]
# inputs of the overlay / capitulation rules + the warm-up audit column, exported with every candidate
AUX_EVENT_COLUMNS = ["drawdown_from_lt_peak", "close_vs_sma", "vix_close_max_20d", "vix_curl_down", "lt_hist_days"]


def compute_symbol_features(
    bars: pd.DataFrame,
    sector_bars: Optional[pd.DataFrame],
    daily_context: pd.DataFrame,
    params: ScannerParams,
    market_bars: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Vectorised feature panel for one symbol on the scan timeframe.

    market_bars (optional, the benchmark's bars on the same timeframe) feeds panic_hammer's broad-stress
    leg; the other modes ignore it."""
    tf = params.scan_timeframe
    bpd = params.bars_per_day
    df = bars[["open", "high", "low", "close", "volume"]].copy().sort_index()
    df = df[~df.index.duplicated(keep="last")]
    sess, slot = session_and_slot(df.index, tf)
    df["session"] = sess
    df["slot"] = slot

    df["ret"] = np.log(df["close"]).diff()
    if sector_bars is not None and not sector_bars.empty:
        sec_close = sector_bars["close"].sort_index()
        sec_close = sec_close[~sec_close.index.duplicated(keep="last")].reindex(df.index).ffill(limit=2)
        df["sector_ret"] = np.log(sec_close).diff()
    else:
        df["sector_ret"] = 0.0

    bw = params.bars(params.beta_window_days)
    zw = params.bars(params.zscore_window_days)
    ow = params.bars(params.ou_window_days)

    beta = rolling_beta(df["ret"], df["sector_ret"], bw).shift(1)
    if sector_bars is None or sector_bars.empty:
        beta = beta.fillna(0.0).where(df["ret"].notna())
    df["beta"] = beta
    resid = df["ret"] - beta * df["sector_ret"]
    df["resid"] = resid
    df["resid_cum"] = resid.fillna(0.0).cumsum()

    x = df["resid_cum"]
    df["zscore"] = (x - x.rolling(zw, min_periods=zw).mean()) / x.rolling(zw, min_periods=zw).std().replace(0.0, np.nan)
    ou = rolling_ou(x, ow)
    df["ou_b"] = ou["ou_b"]
    df["ou_score"] = ou["ou_score"]
    df["half_life_days"] = ou["half_life_bars"] / bpd

    df["rvol_z"] = slot_rvol_zscore(df["volume"], pd.Series(slot, index=df.index), params.rvol_lookback_days)

    # 14-period RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / params.atr_period, min_periods=params.atr_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / params.atr_period, min_periods=params.atr_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    df["resid_ret_1d"] = resid.rolling(bpd, min_periods=bpd).sum()
    df["resid_ret_5d"] = resid.rolling(5 * bpd, min_periods=5 * bpd).sum()
    df["sector_ret_5d"] = df["sector_ret"].rolling(5 * bpd, min_periods=5 * bpd).sum()

    # Daily context: intraday bars only know the PRIOR completed session's ATR / NATR / dollar volume / VIX;
    # a daily bar knows its own (decision at the close, entry next open). The opening gap is known
    # from the session's first print, so it maps to the same session in both cases.
    ctx = daily_context.sort_index()
    level_cols = ["atr", "natr_14", "dollar_vol_med", "vix_level", "vix_zscore_20d"]
    ctx_levels = ctx[level_cols].shift(1) if tf == "1H" else ctx[level_cols]
    mapped = ctx_levels.reindex(df["session"].values)
    for c in level_cols:
        df[c] = mapped[c].to_numpy()
    df["vix_level"] = df["vix_level"].ffill().bfill().fillna(20.0)
    df["vix_zscore_20d"] = df["vix_zscore_20d"].ffill().bfill().fillna(0.0)
    df["gap_atr"] = ctx["gap_atr"].reindex(df["session"].values).to_numpy()

    # Long-horizon context, same causality rule as the levels above (prior session for 1H, own session for 1D).
    lt_cols = [c for c in LONGTERM_CTX_COLUMNS if c in ctx.columns]
    if lt_cols:
        lt_levels = ctx[lt_cols].shift(1) if tf == "1H" else ctx[lt_cols]
        lt_mapped = lt_levels.reindex(df["session"].values)
        for c in lt_cols:
            col = pd.Series(lt_mapped[c].to_numpy(), index=df.index)
            df[c] = col.ffill().bfill().fillna(_VIX_NEUTRAL[c]) if c in _VIX_NEUTRAL else col
    # Trend stabilisation input: close relative to its own SMA on the scan bars (known at the bar's close).
    sma_n = params.stabilization_sma_bars
    df["close_vs_sma"] = df["close"] / df["close"].rolling(sma_n, min_periods=sma_n).mean() - 1.0

    # Signal-bar intrabar rejection / absorption geometry (known at signal bar close)
    bar_rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    df["bar_close_pos"] = ((df["close"] - df["low"]) / bar_rng).fillna(0.5).clip(0.0, 1.0)
    df["bar_is_green"] = (df["close"] > df["open"]).astype(int)

    # Swing structure. Rolling windows include the signal bar (its high/low is known at its close).
    sw = params.swing_window_bars
    df["swing_high_20"] = df["high"].rolling(sw, min_periods=sw).max()
    df["swing_low_20"] = df["low"].rolling(sw, min_periods=sw).min()
    atr_safe = df["atr"].where(df["atr"] > 0)
    df["drop_from_high_atr"] = (df["swing_high_20"] - df["close"]) / atr_safe
    df["rally_from_low_atr"] = (df["close"] - df["swing_low_20"]) / atr_safe
    df["retracement_50_atr"] = 0.5 * df["drop_from_high_atr"]
    rw = params.bars(params.range_window_days)
    hi = df["high"].rolling(rw, min_periods=rw).max()
    lo = df["low"].rolling(rw, min_periods=rw).min()
    # 0 = at the 20-day high, 1 = at the 20-day low; 0.40-0.65 = about half of the range given back
    df["range_retracement_pct"] = (hi - df["close"]) / (hi - lo).replace(0.0, np.nan)

    window_need = max(zw, ow) + 1
    beta_ok = df["beta"].notna().astype(float)
    df["warm"] = beta_ok.rolling(window_need, min_periods=window_need).sum().eq(window_need)
    if params.signal_mode in CONFLUENCE_MODES:
        add_confluence_features(df, params, market_bars)
    elif params.signal_mode in FADE_MODES:
        add_fade_features(df, params)
    return df


def wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI (alpha = 1 / period), NaN until `period` changes are seen; known at each bar's close."""
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    ag = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    al = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = ag / al.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.where(al > 0, np.where(ag > 0, 100.0, 50.0)).where(ag.notna())


def add_fade_features(df: pd.DataFrame, params: ScannerParams) -> pd.DataFrame:
    """rally_fade inputs, all known at the signal session's close (in place; returns df).

    sma_trend       SMA(fade_trend_sma) of the close (signal bar included)
    trend_slope     sma_trend - sma_trend fade_slope_lookback sessions earlier (< 0 = falling)
    rsi_fast        Wilder RSI(fade_rsi_period)
    signal_strength rsi_fast / fade_rsi_min (>= 1 on a signal; ranking key for portfolio caps)
    """
    close = df["close"].astype(float)
    n = params.fade_trend_sma
    df["sma_trend"] = close.rolling(n, min_periods=n).mean()
    df["trend_slope"] = df["sma_trend"] - df["sma_trend"].shift(params.fade_slope_lookback)
    df["rsi_fast"] = wilder_rsi(close, params.fade_rsi_period)
    df["signal_strength"] = df["rsi_fast"] / params.fade_rsi_min
    return df


def add_confluence_features(df: pd.DataFrame, params: ScannerParams,
                            market_bars: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Daily confluence inputs, all known at the signal session's close (in place; returns df).

    vol_ratio       volume / median volume of the PRIOR vol_surge_window_days sessions (signal session excluded)
    ret_washout     close / close N sessions back - 1 (N = washout_lookback_days)
    mkt_ret_stress  the benchmark's close / close M sessions back - 1 on the same session (M = mkt_stress_lookback_days)
    gap_pct         open / prior close - 1
    signal_strength how far past its own trigger the event is (ranking key for portfolio caps; >= 1 on a signal):
                    gap_pead vol_ratio / vol_surge_min, panic_hammer ret_washout / washout_drop
    """
    vw = params.vol_surge_window_days
    vol = df["volume"].astype(float)
    df["vol_ratio"] = vol / vol.shift(1).rolling(vw, min_periods=max(3, vw // 2)).median().replace(0.0, np.nan)
    close = df["close"].astype(float)
    df["ret_washout"] = close / close.shift(params.washout_lookback_days) - 1.0
    df["gap_pct"] = df["open"].astype(float) / close.shift(1) - 1.0
    if market_bars is not None and not market_bars.empty:
        mc = market_bars["close"].sort_index()
        mc = mc[~mc.index.duplicated(keep="last")].astype(float)
        mret = (mc / mc.shift(params.mkt_stress_lookback_days) - 1.0).reindex(df.index)
        df["mkt_ret_stress"] = mret.to_numpy()
    else:
        df["mkt_ret_stress"] = np.nan
    if params.signal_mode == "gap_pead":
        df["signal_strength"] = df["vol_ratio"] / params.vol_surge_min
    else:
        df["signal_strength"] = df["ret_washout"] / params.washout_drop
    return df


# --------------------------------------------------------------------------------------
# Entry rules (vectorised + scalar twin)
# --------------------------------------------------------------------------------------
def _band_ok(value, lo, hi) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if lo is not None and value < lo:
        return False
    if hi is not None and value > hi:
        return False
    return True


def _is_num(v) -> bool:
    """A real, finite number (None / NaN / inf all fail)."""
    try:
        return v is not None and math.isfinite(v)
    except TypeError:
        return False


def _overlay_ok(row: Mapping, params: ScannerParams, direction: int) -> bool:
    """Long-horizon overlays for one bar. A missing input fails an enabled filter (conservative).

    vix_max_for_entry (crisis guard) applies to both sides; the drawdown band, the VIX stress trigger
    and the stabilisation confirmation apply to longs only.
    """
    stress = row.get("vix_high") if params.vix_use_intraday_high else row.get("vix_level")
    if params.vix_max_for_entry is not None:
        if not _is_num(stress) or stress >= params.vix_max_for_entry:
            return False
    if direction != LONG:
        return True
    if params.max_drawdown_from_peak is not None or params.min_drawdown_from_peak is not None:
        dd = row.get("drawdown_from_lt_peak")
        if not _is_num(dd):
            return False
        if params.max_drawdown_from_peak is not None and dd > params.max_drawdown_from_peak:
            return False
        if params.min_drawdown_from_peak is not None and dd < params.min_drawdown_from_peak:
            return False
    if params.vix_min_level is not None:
        if params.require_vix_reversal:
            peak = row.get("vix_rolling_max_20d") if params.vix_use_intraday_high else row.get("vix_close_max_20d")
            curl = row.get("vix_curl_down")
            if not _is_num(peak) or peak < params.vix_min_level or not _is_num(curl) or curl < 0.5:
                return False
        elif not _is_num(stress) or stress < params.vix_min_level:
            return False
    if params.require_trend_stabilization:
        s = row.get("close_vs_sma")
        if not _is_num(s) or s <= 0.0:
            return False
    return True


def _capitulation_entry(row: Mapping, params: ScannerParams) -> int:
    """Sleeve 2 scalar rule: tradeable bar (ATR, NATR band, liquidity) on which every enabled condition holds."""
    atr = row.get("atr")
    if not _is_num(atr) or atr <= 0:
        return 0
    if not _band_ok(row.get("natr_14"), params.natr_min, params.natr_max):
        return 0
    dv = row.get("dollar_vol_med")
    if not _is_num(dv) or dv < params.min_dollar_volume:
        return 0
    return LONG if _overlay_ok(row, params, LONG) else 0


def _confluence_entry(row: Mapping, params: ScannerParams) -> int:
    """Scalar gap_pead / panic_hammer rule for one daily bar (twin of the vectorised branch)."""
    atr = row.get("atr")
    if not _is_num(atr) or atr <= 0:
        return 0
    if not _band_ok(row.get("natr_14"), params.natr_min, params.natr_max):
        return 0
    dv = row.get("dollar_vol_med")
    if not _is_num(dv) or dv < params.min_dollar_volume:
        return 0
    c, o = row.get("close"), row.get("open")
    if params.min_price is not None and (not _is_num(c) or c < params.min_price):
        return 0
    side = LONG if params.confluence_side == "long" else SHORT
    if params.require_green_bar:
        if not (_is_num(c) and _is_num(o)) or (c <= o if side == LONG else c >= o):
            return 0
    if params.signal_mode == "gap_pead":
        gap, vr = row.get("gap_atr"), row.get("vol_ratio")
        if not _is_num(gap) or not _is_num(vr) or vr < params.vol_surge_min:
            return 0
        if (side == LONG and gap < params.gap_atr_min) or (side == SHORT and gap > -params.gap_atr_min):
            return 0
    else:
        m, w, cp = row.get("mkt_ret_stress"), row.get("ret_washout"), row.get("bar_close_pos")
        if not (_is_num(m) and _is_num(w) and _is_num(cp)):
            return 0
        if m > params.mkt_stress_drop or w > params.washout_drop or cp < params.hammer_close_pos_min:
            return 0
    if params.has_overlays and not _overlay_ok(row, params, side):
        return 0
    return side


def _fade_entry(row: Mapping, params: ScannerParams) -> int:
    """Scalar rally_fade rule for one daily bar (twin of `_fade_direction`)."""
    atr = row.get("atr")
    if not _is_num(atr) or atr <= 0:
        return 0
    if not _band_ok(row.get("natr_14"), params.natr_min, params.natr_max):
        return 0
    dv = row.get("dollar_vol_med")
    if not _is_num(dv) or dv < params.min_dollar_volume:
        return 0
    c = row.get("close")
    if params.min_price is not None and (not _is_num(c) or c < params.min_price):
        return 0
    sma, slope, rsi = row.get("sma_trend"), row.get("trend_slope"), row.get("rsi_fast")
    if not (_is_num(c) and _is_num(sma) and _is_num(slope) and _is_num(rsi)):
        return 0
    if not (c < sma and slope < 0 and rsi >= params.fade_rsi_min):
        return 0
    if params.has_overlays and not _overlay_ok(row, params, SHORT):
        return 0
    return SHORT


def evaluate_entry(row: Mapping, z_prev: Optional[float], params: ScannerParams,
                   sessions_since_signal: Optional[int] = None) -> int:
    """Scalar entry rule for one bar. Returns +1 (long), -1 (short) or 0.

    `row` needs: zscore, half_life_days, natr_14, dollar_vol_med, rvol_z, gap_atr, atr, warm - plus, for
    any overlay that is switched on: vix_level / vix_high, vix_rolling_max_20d / vix_close_max_20d,
    vix_curl_down, drawdown_from_lt_peak, close_vs_sma.

    sessions_since_signal: sessions elapsed since this symbol's last signal (None = never fired). The
    caller keeps that one integer of state; a signal inside params.signal_cooldown_days is suppressed.
    """
    if params.signal_mode == "capitulation":
        d = _capitulation_entry(row, params)
    elif params.signal_mode in CONFLUENCE_MODES:
        d = _confluence_entry(row, params)
    elif params.signal_mode in FADE_MODES:
        d = _fade_entry(row, params)
    else:
        d = _zscore_entry(row, z_prev, params)
    if (d != 0 and params.signal_cooldown_days > 0 and sessions_since_signal is not None
            and sessions_since_signal < params.signal_cooldown_days):
        return 0
    return d


def _zscore_entry(row: Mapping, z_prev: Optional[float], params: ScannerParams) -> int:
    """Sleeve 1 scalar rule: sector-detrended z-score band + filters (+ optional overlays)."""
    if not bool(row.get("warm", False)):
        return 0
    z = row.get("zscore")
    atr = row.get("atr")
    if z is None or atr is None or not np.isfinite(z) or not np.isfinite(atr) or atr <= 0:
        return 0
    if not _band_ok(row.get("natr_14"), params.natr_min, params.natr_max):
        return 0
    dv = row.get("dollar_vol_med")
    if dv is None or not np.isfinite(dv) or dv < params.min_dollar_volume:
        return 0
    if not _band_ok(row.get("half_life_days"), params.half_life_min_days, params.half_life_max_days):
        return 0
    if params.rvol_z_min is not None or params.rvol_z_max is not None:
        if not _band_ok(row.get("rvol_z"), params.rvol_z_min, params.rvol_z_max):
            return 0
    if params.z_cap is not None and abs(z) > params.z_cap:
        return 0
    zp = z_prev if (z_prev is not None and np.isfinite(z_prev)) else None
    if "long" in params.directions and z <= -params.z_entry:
        if params.trigger == "level" or (zp is not None and zp > -params.z_entry):
            if _gap_ok(row.get("gap_atr"), None, params.max_gap_atr_long):
                if params.min_range_retracement_pct is not None:
                    rr = row.get("range_retracement_pct")
                    if rr is None or not np.isfinite(rr) or rr < params.min_range_retracement_pct:
                        return 0
                if params.has_overlays and not _overlay_ok(row, params, LONG):
                    return 0
                return LONG
    if "short" in params.directions and z >= params.z_entry:
        if params.trigger == "level" or (zp is not None and zp < params.z_entry):
            if _gap_ok(row.get("gap_atr"), params.min_gap_atr_short, None):
                if params.has_overlays and not _overlay_ok(row, params, SHORT):
                    return 0
                return SHORT
    return 0


def _gap_ok(gap, lo, hi) -> bool:
    """Gap filter is a no-op when disabled; when enabled a missing gap fails (conservative)."""
    if lo is None and hi is None:
        return True
    return _band_ok(gap, lo, hi)


def _finite(s: pd.Series) -> pd.Series:
    return pd.Series(np.isfinite(s.to_numpy(dtype=float)), index=s.index)


def _overlay_mask(f: pd.DataFrame, params: ScannerParams, direction: int) -> pd.Series:
    """Vectorised twin of `_overlay_ok`."""
    ok = pd.Series(True, index=f.index)
    stress = f["vix_high"] if params.vix_use_intraday_high else f["vix_level"]
    if params.vix_max_for_entry is not None:
        ok &= _finite(stress) & (stress < params.vix_max_for_entry)
    if direction != LONG:
        return ok
    if params.max_drawdown_from_peak is not None or params.min_drawdown_from_peak is not None:
        dd = f["drawdown_from_lt_peak"]
        m = _finite(dd)
        if params.max_drawdown_from_peak is not None:
            m &= dd <= params.max_drawdown_from_peak
        if params.min_drawdown_from_peak is not None:
            m &= dd >= params.min_drawdown_from_peak
        ok &= m
    if params.vix_min_level is not None:
        if params.require_vix_reversal:
            peak = f["vix_rolling_max_20d"] if params.vix_use_intraday_high else f["vix_close_max_20d"]
            curl = f["vix_curl_down"]
            ok &= _finite(peak) & (peak >= params.vix_min_level) & _finite(curl) & (curl >= 0.5)
        else:
            ok &= _finite(stress) & (stress >= params.vix_min_level)
    if params.require_trend_stabilization:
        s = f["close_vs_sma"]
        ok &= _finite(s) & (s > 0.0)
    return ok


def apply_signal_cooldown(direction: pd.Series, session: pd.Series, cooldown_days: int) -> pd.Series:
    """Keep a signal only if at least `cooldown_days` sessions have passed since the last KEPT signal.

    Sequential by construction (each decision depends on earlier kept signals only), so it is causal
    and matches the scalar rule fed with `sessions_since_signal`.
    """
    if cooldown_days <= 0:
        return direction
    out = direction.to_numpy().copy()
    sess_ord = pd.factorize(pd.DatetimeIndex(session.to_numpy()), sort=True)[0]
    last = None
    for i in np.flatnonzero(out != 0):
        if last is not None and sess_ord[i] - last < cooldown_days:
            out[i] = 0
        else:
            last = sess_ord[i]
    return pd.Series(out, index=direction.index, dtype=np.int64)


def entry_direction_vectorized(f: pd.DataFrame, params: ScannerParams) -> pd.Series:
    """Vectorised twin of `evaluate_entry` over a feature panel (cooldown included)."""
    if params.signal_mode == "capitulation":
        atr, dv = f["atr"], f["dollar_vol_med"]
        ok = _finite(atr) & (atr > 0) & f["natr_14"].between(params.natr_min, params.natr_max)
        ok &= _finite(dv) & (dv >= params.min_dollar_volume)
        ok &= _overlay_mask(f, params, LONG)
        direction = pd.Series(np.where(ok.to_numpy(), LONG, 0), index=f.index, dtype=np.int64)
        return apply_signal_cooldown(direction, f["session"], params.signal_cooldown_days)
    if params.signal_mode in CONFLUENCE_MODES:
        return _confluence_direction(f, params)
    if params.signal_mode in FADE_MODES:
        return _fade_direction(f, params)
    z = f["zscore"]
    zp = z.shift(1)
    ok = f["warm"].fillna(False).astype(bool) & np.isfinite(z) & (f["atr"] > 0)
    ok &= f["natr_14"].between(params.natr_min, params.natr_max)
    ok &= f["dollar_vol_med"] >= params.min_dollar_volume
    hl = f["half_life_days"]
    ok &= hl.notna() & (hl >= params.half_life_min_days) & (hl <= params.half_life_max_days)
    if params.rvol_z_min is not None or params.rvol_z_max is not None:
        rv = f["rvol_z"]
        rv_ok = rv.notna()
        if params.rvol_z_min is not None:
            rv_ok &= rv >= params.rvol_z_min
        if params.rvol_z_max is not None:
            rv_ok &= rv <= params.rvol_z_max
        ok &= rv_ok
    if params.z_cap is not None:
        ok &= z.abs() <= params.z_cap

    direction = pd.Series(0, index=f.index, dtype=np.int64)
    gap = f["gap_atr"]
    if "long" in params.directions:
        trig = z <= -params.z_entry
        if params.trigger == "cross":
            trig &= zp > -params.z_entry
        if params.max_gap_atr_long is not None:
            trig &= gap.notna() & (gap <= params.max_gap_atr_long)
        if params.min_range_retracement_pct is not None:
            rr = f["range_retracement_pct"]
            trig &= rr.notna() & (rr >= params.min_range_retracement_pct)
        if params.has_overlays:
            trig &= _overlay_mask(f, params, LONG)
        direction[ok & trig] = LONG
    if "short" in params.directions:
        trig = z >= params.z_entry
        if params.trigger == "cross":
            trig &= zp < params.z_entry
        if params.min_gap_atr_short is not None:
            trig &= gap.notna() & (gap >= params.min_gap_atr_short)
        if params.has_overlays:
            trig &= _overlay_mask(f, params, SHORT)
        direction[ok & trig & (direction == 0)] = SHORT
    if params.signal_cooldown_days > 0:
        direction = apply_signal_cooldown(direction, f["session"], params.signal_cooldown_days)
    return direction


def _confluence_direction(f: pd.DataFrame, params: ScannerParams) -> pd.Series:
    """Vectorised gap_pead / panic_hammer rule (twin of `_confluence_entry`, cooldown included)."""
    atr, dv, close, opn = f["atr"], f["dollar_vol_med"], f["close"], f["open"]
    ok = _finite(atr) & (atr > 0) & f["natr_14"].between(params.natr_min, params.natr_max)
    ok &= _finite(dv) & (dv >= params.min_dollar_volume)
    if params.min_price is not None:
        ok &= _finite(close) & (close >= params.min_price)
    side = LONG if params.confluence_side == "long" else SHORT
    if params.require_green_bar:
        ok &= (close > opn) if side == LONG else (close < opn)
    if params.signal_mode == "gap_pead":
        gap, vr = f["gap_atr"], f["vol_ratio"]
        ok &= _finite(gap) & _finite(vr) & (vr >= params.vol_surge_min)
        ok &= (gap >= params.gap_atr_min) if side == LONG else (gap <= -params.gap_atr_min)
    else:
        m, w, cp = f["mkt_ret_stress"], f["ret_washout"], f["bar_close_pos"]
        ok &= _finite(m) & _finite(w) & _finite(cp)
        ok &= (m <= params.mkt_stress_drop) & (w <= params.washout_drop) & (cp >= params.hammer_close_pos_min)
    if params.has_overlays:
        ok &= _overlay_mask(f, params, side)
    direction = pd.Series(np.where(ok.to_numpy(), side, 0), index=f.index, dtype=np.int64)
    return apply_signal_cooldown(direction, f["session"], params.signal_cooldown_days)


def _fade_direction(f: pd.DataFrame, params: ScannerParams) -> pd.Series:
    """Vectorised rally_fade rule (twin of `_fade_entry`, cooldown included)."""
    atr, dv, close = f["atr"], f["dollar_vol_med"], f["close"]
    ok = _finite(atr) & (atr > 0) & f["natr_14"].between(params.natr_min, params.natr_max)
    ok &= _finite(dv) & (dv >= params.min_dollar_volume)
    if params.min_price is not None:
        ok &= _finite(close) & (close >= params.min_price)
    sma, slope, rsi = f["sma_trend"], f["trend_slope"], f["rsi_fast"]
    ok &= _finite(close) & _finite(sma) & _finite(slope) & _finite(rsi)
    ok &= (close < sma) & (slope < 0) & (rsi >= params.fade_rsi_min)
    if params.has_overlays:
        ok &= _overlay_mask(f, params, SHORT)
    direction = pd.Series(np.where(ok.to_numpy(), SHORT, 0), index=f.index, dtype=np.int64)
    return apply_signal_cooldown(direction, f["session"], params.signal_cooldown_days)


def generate_candidates(symbol: str, features: pd.DataFrame, params: ScannerParams,
                        start: Optional[pd.Timestamp] = None, end: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Turn a feature panel into candidate events (signal bar -> entry at next bar's open)."""
    direction = entry_direction_vectorized(features, params)
    nxt_session = features["session"].shift(-1)
    nxt_slot = features["slot"].shift(-1)
    mask = (direction != 0) & nxt_session.notna()
    if start is not None:
        mask &= features["session"] >= pd.Timestamp(start).normalize()
    if end is not None:
        mask &= features["session"] <= pd.Timestamp(end).normalize()
    if not mask.any():
        return pd.DataFrame()
    extra = (CONFLUENCE_COLUMNS if params.signal_mode in CONFLUENCE_MODES
             else FADE_COLUMNS if params.signal_mode in FADE_MODES else [])
    ev = features.loc[mask, FEATURE_COLUMNS + SWING_COLUMNS + AUX_EVENT_COLUMNS + extra
                      + ["atr", "close", "session", "slot"]].copy()
    ev.insert(0, "symbol", symbol)
    ev.insert(1, "direction", direction[mask].astype(int))
    ev["signal_ts"] = ev.index
    ev["signal_close"] = ev.pop("close")
    ev["signal_session"] = ev.pop("session")
    ev["signal_slot"] = ev.pop("slot").astype(int)
    ev["entry_session"] = nxt_session[mask].to_numpy()
    # A daily scan enters at the first 1H bar of the next session; an intraday scan at the next bar.
    ev["entry_slot"] = params.daily_entry_slot if params.scan_timeframe == "1D" else nxt_slot[mask].astype(int).to_numpy()
    ev["atr_at_signal"] = ev.pop("atr")
    return ev.reset_index(drop=True)


@dataclass
class DivergenceScanner:
    """Thin stateful wrapper so main.py / a QCAlgorithm can hold params and call one method."""

    params: ScannerParams = field(default_factory=ScannerParams)

    def scan(self, symbol: str, bars: pd.DataFrame, sector_bars: Optional[pd.DataFrame],
             daily: pd.DataFrame, start=None, end=None,
             vix_daily: Optional[pd.DataFrame] = None,
             market_bars: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        ctx = compute_daily_context(daily, self.params.atr_period, self.params.dollar_volume_window_days,
                                    vix_daily=vix_daily, peak_lookback_days=self.params.peak_lookback_days)
        feats = compute_symbol_features(bars, sector_bars, ctx, self.params, market_bars=market_bars)
        cands = generate_candidates(symbol, feats, self.params, start, end)
        return feats, cands
