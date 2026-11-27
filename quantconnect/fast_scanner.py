"""
Incremental, O(1)/slice NumPy scanner and Phase 2 lookup for QuantConnect OnData loops.

Matches `features.divergence_scanner` (`compute_daily_context` + `compute_symbol_features`) and
`features.nlp_catalyst_stub` (`CatalystScorer`, v1 refined veto) while avoiding per-bar full-history
Pandas recomputations. Parity against the batch Pandas code is verified in `tests/test_qc_parity.py`.
"""
from __future__ import annotations

import math
from collections import deque
from datetime import date
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from features.divergence_scanner import ScannerParams


class VixTracker:
    """Causal daily VIX level and 20-day rolling Z-score (matching `data.alpaca_loader.load_vix_daily`)."""

    def __init__(self, window: int = 20, min_periods: int = 10) -> None:
        self.window = int(window)
        self.min_periods = int(min_periods)
        self._by_date: Dict[date, float] = {}
        self._dates: deque = deque(maxlen=window)
        self._closes: deque = deque(maxlen=window)
        self._last_date: Optional[date] = None

    def update(self, session_date: date, vix_close: float) -> None:
        if vix_close is None or not math.isfinite(vix_close):
            return
        val = float(vix_close)
        if session_date in self._by_date:
            # Update existing session entry if re-sent
            self._by_date[session_date] = val
            for i, d in enumerate(self._dates):
                if d == session_date:
                    closes = list(self._closes)
                    closes[i] = val
                    self._closes = deque(closes, maxlen=self.window)
                    break
            return
        if self._last_date is not None and session_date < self._last_date:
            return
        self._by_date[session_date] = val
        self._dates.append(session_date)
        self._closes.append(val)
        self._last_date = session_date

    def state_before(self, session_date: date, max_ffill_days: int = 5) -> Tuple[float, float]:
        """Return (vix_level, vix_zscore_20d) from completed VIX sessions strictly before `session_date`."""
        # Fast path: the latest recorded VIX date is strictly before session_date
        if not self._dates:
            return 20.0, 0.0
        # Collect closes strictly before session_date
        idx_end = len(self._dates)
        while idx_end > 0 and self._dates[idx_end - 1] >= session_date:
            idx_end -= 1
        if idx_end == 0:
            return 20.0, 0.0
        last_vix_date = self._dates[idx_end - 1]
        # Respect ffill(limit=5) business-day staleness guard (~7 calendar days)
        if (session_date - last_vix_date).days > max_ffill_days + 4:
            return 20.0, 0.0
        arr = np.asarray(list(self._closes)[:idx_end], dtype=float)
        level = float(arr[-1])
        if len(arr) < self.min_periods:
            return level, 0.0
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        z = (level - mu) / sd if sd > 0.0 else 0.0
        return level, z


class FastSymbolState:
    """Per-symbol incremental state reproducing `compute_daily_context` + `compute_symbol_features` on 1H bars."""

    def __init__(self, symbol: str, params: Optional[ScannerParams] = None,
                 vix_tracker: Optional[VixTracker] = None) -> None:
        self.symbol = symbol
        self.params = params or ScannerParams(
            directions=("long",), z_entry=2.0, z_cap=4.0,
            half_life_min_days=0.5, half_life_max_days=2.0,
            natr_min=1.75, max_gap_atr_long=0.15, min_range_retracement_pct=0.25,
        )
        self.vix_tracker = vix_tracker

        p = self.params
        bpd = p.bars_per_day
        self._bpd = bpd
        self._bw = p.bars(p.beta_window_days)
        self._beta_mp = max(3, int(self._bw * 0.8))
        self._zw = p.bars(p.zscore_window_days)
        self._ow = p.bars(p.ou_window_days)
        self._rw = p.bars(p.range_window_days)
        self._sw = p.swing_window_bars
        self._warm_need = max(self._zw, self._ow) + 1
        self._atr_alpha = 1.0 / p.atr_period
        self._dv_mp = max(3, p.dollar_volume_window_days // 2)

        # Daily context accumulators
        self._cur_sess: Optional[date] = None
        self._d_open = math.nan
        self._d_high = -math.inf
        self._d_low = math.inf
        self._d_close = math.nan
        self._d_vol = 0.0

        self._n_daily = 0
        self._prev_d_close = math.nan
        self._ewm_atr = math.nan
        self._dv_ring: deque = deque(maxlen=p.dollar_volume_window_days)

        # Prior completed session values (what 1H bars on the current session see)
        self._prior_atr = math.nan
        self._prior_natr = math.nan
        self._prior_dv_med = math.nan
        self._prior_vix_level = 20.0
        self._prior_vix_z = 0.0
        self._today_gap_atr = math.nan

        # 1H bar state
        self._n_bars = 0
        self._prev_close = math.nan
        self._prev_sec_close = math.nan
        self._last_valid_sec_close = math.nan
        self._sec_stale = 0

        self._ret_ring: deque = deque(maxlen=self._bw)
        self._sec_ret_ring: deque = deque(maxlen=self._bw)
        self._beta_raw_prev = math.nan
        self._consec_beta = 0

        self._resid_cum = 0.0
        self._x_ring: deque = deque(maxlen=max(self._zw, self._ow + 1))
        self._resid_ring: deque = deque(maxlen=5 * bpd)
        self._sec_ret_5d_ring: deque = deque(maxlen=5 * bpd)

        self._slot_lv: Tuple[deque, ...] = tuple(
            deque(maxlen=p.rvol_lookback_days) for _ in range(8)
        )
        self._rvol_mp = max(3, p.rvol_lookback_days // 2)

        self._rsi_deltas = 0
        self._rsi_gain = math.nan
        self._rsi_loss = math.nan

        self._high_ring: deque = deque(maxlen=max(self._sw, self._rw))
        self._low_ring: deque = deque(maxlen=max(self._sw, self._rw))

        self.z_prev: Optional[float] = None
        self.last_signal_session_idx: Optional[int] = None
        self._session_idx = -1

    def _finalize_day(self) -> None:
        """Close out `_cur_sess`'s OHLCV bar into Wilder ATR(14) & 20d dollar volume."""
        if self._cur_sess is None or not math.isfinite(self._d_close):
            return
        self._n_daily += 1
        if self._n_daily == 1:
            tr = self._d_high - self._d_low
            self._ewm_atr = tr
        else:
            tr = max(
                self._d_high - self._d_low,
                abs(self._d_high - self._prev_d_close),
                abs(self._d_low - self._prev_d_close),
            )
            self._ewm_atr = self._atr_alpha * tr + (1.0 - self._atr_alpha) * self._ewm_atr

        self._prev_d_close = self._d_close
        self._dv_ring.append(self._d_close * self._d_vol)

        if self._n_daily >= self.params.atr_period:
            self._prior_atr = self._ewm_atr
            self._prior_natr = self._ewm_atr / self._d_close * 100.0
        else:
            self._prior_atr = math.nan
            self._prior_natr = math.nan

        if len(self._dv_ring) >= self._dv_mp:
            self._prior_dv_med = float(np.median(self._dv_ring))
        else:
            self._prior_dv_med = math.nan

    def update(
        self,
        session_date: date,
        slot: int,
        o: float,
        h: float,
        l: float,
        c: float,
        v: float,
        sec_close: Optional[float],
    ) -> Dict[str, float]:
        """Advance state by one completed RTH 1H bar and return the feature dictionary for `evaluate_entry`."""
        # 1. Roll daily context if entering a new trading session
        if self._cur_sess is None or session_date != self._cur_sess:
            if self._cur_sess is not None:
                self._finalize_day()
            self._cur_sess = session_date
            self._session_idx += 1
            self._d_open = o
            self._d_high = h
            self._d_low = l
            self._d_close = c
            self._d_vol = v

            if self.vix_tracker is not None:
                self._prior_vix_level, self._prior_vix_z = self.vix_tracker.state_before(session_date)

            if math.isfinite(self._prior_atr) and self._prior_atr > 0.0 and math.isfinite(self._prev_d_close):
                self._today_gap_atr = (o - self._prev_d_close) / self._prior_atr
            else:
                self._today_gap_atr = math.nan
        else:
            if h > self._d_high:
                self._d_high = h
            if l < self._d_low:
                self._d_low = l
            self._d_close = c
            self._d_vol += v

        # 2. Returns & sector ffill(limit=2)
        if sec_close is not None and math.isfinite(sec_close):
            sc = float(sec_close)
            self._last_valid_sec_close = sc
            self._sec_stale = 0
        elif math.isfinite(self._last_valid_sec_close) and self._sec_stale < 2:
            sc = self._last_valid_sec_close
            self._sec_stale += 1
        else:
            sc = math.nan
            self._sec_stale += 1

        if self._n_bars == 0:
            ret = math.nan
            sec_ret = math.nan
        else:
            ret = math.log(c / self._prev_close) if (c > 0 and self._prev_close > 0) else math.nan
            sec_ret = math.log(sc / self._prev_sec_close) if (
                math.isfinite(sc) and math.isfinite(self._prev_sec_close) and sc > 0 and self._prev_sec_close > 0
            ) else math.nan

        self._prev_close = c
        self._prev_sec_close = sc
        self._n_bars += 1

        # 3. Causal beta (shifted by 1: uses beta_raw from t-1)
        beta = self._beta_raw_prev
        if math.isfinite(beta):
            self._consec_beta += 1
        else:
            self._consec_beta = 0

        self._ret_ring.append(ret)
        self._sec_ret_ring.append(sec_ret)

        # Compute beta_raw[t] for use at t+1
        if len(self._ret_ring) >= self._beta_mp:
            r_arr = np.asarray(self._ret_ring, dtype=float)
            s_arr = np.asarray(self._sec_ret_ring, dtype=float)
            mask = np.isfinite(r_arr) & np.isfinite(s_arr)
            if int(mask.sum()) >= self._beta_mp:
                rm = r_arr[mask]
                sm = s_arr[mask]
                ds = sm - sm.mean()
                denom = float(ds @ ds)
                if denom > 0.0:
                    dr = rm - rm.mean()
                    self._beta_raw_prev = float((dr @ ds) / denom)
                else:
                    self._beta_raw_prev = math.nan
            else:
                self._beta_raw_prev = math.nan
        else:
            self._beta_raw_prev = math.nan

        # 4. Residual & cumulative residual
        resid = (ret - beta * sec_ret) if (math.isfinite(ret) and math.isfinite(beta) and math.isfinite(sec_ret)) else math.nan
        if math.isfinite(resid):
            self._resid_cum += resid
        self._x_ring.append(self._resid_cum)
        self._resid_ring.append(resid)
        self._sec_ret_5d_ring.append(sec_ret)

        # 5. Z-score of resid_cum over zw bars
        zscore = math.nan
        if len(self._x_ring) >= self._zw:
            xz = np.asarray(self._x_ring, dtype=float)[-self._zw:]
            sd = float(np.std(xz, ddof=1))
            if sd > 0.0:
                zscore = float((xz[-1] - np.mean(xz)) / sd)

        # 6. Rolling OU over ow pairs
        ou_b = math.nan
        ou_score = math.nan
        half_life_days = math.nan
        if len(self._x_ring) >= self._ow + 1:
            xa = np.asarray(self._x_ring, dtype=float)
            y_ou = xa[-self._ow:]
            x_lag = xa[-self._ow - 1:-1]
            my = float(y_ou.mean())
            mx = float(x_lag.mean())
            dy = y_ou - my
            dx = x_lag - mx
            denom_ou = self._ow - 1
            cov_ou = float(dy @ dx) / denom_ou
            var_x = float(dx @ dx) / denom_ou
            var_y = float(dy @ dy) / denom_ou
            if var_x > 0.0:
                ou_b = cov_ou / var_x
                a_ou = my - ou_b * mx
                sse = max(0.0, (var_y - ou_b * cov_ou) * denom_ou)
                var_e = sse / max(self._ow - 2, 1)
                if 0.0 < ou_b < 1.0:
                    kappa = -math.log(ou_b)
                    half_life_days = (math.log(2.0) / kappa) / self._bpd
                    m_eq = a_ou / (1.0 - ou_b)
                    sigma_eq = math.sqrt(var_e / (1.0 - ou_b * ou_b))
                    if sigma_eq > 0.0:
                        ou_score = (y_ou[-1] - m_eq) / sigma_eq
                elif ou_b >= 1.0:
                    half_life_days = math.inf

        # 7. Slot RVOL Z-score (strictly excluding current bar)
        rvol_z = math.nan
        lv = math.log1p(max(0.0, float(v)))
        s_idx = max(0, min(7, int(slot)))
        s_ring = self._slot_lv[s_idx]
        if len(s_ring) >= self._rvol_mp:
            arr_lv = np.asarray(s_ring, dtype=float)
            sd_lv = float(np.std(arr_lv, ddof=1))
            if sd_lv > 0.0:
                rvol_z = float((lv - np.mean(arr_lv)) / sd_lv)
        s_ring.append(lv)

        # 8. Wilder RSI(14)
        rsi_14 = 50.0
        if self._n_bars >= 2:
            # _prev_close was already updated to c, so recompute via close diff tracked cleanly
            pass  # handled below via _rsi_prev_c

        # Track RSI close explicitly before overwriting: done cleanly via _update_rsi
        rsi_14 = self._update_rsi(c)

        # 9. Multi-bar residual & sector returns
        resid_ret_1d = math.nan
        if len(self._resid_ring) >= self._bpd:
            r1 = np.asarray(self._resid_ring, dtype=float)[-self._bpd:]
            if np.isfinite(r1).all():
                resid_ret_1d = float(r1.sum())

        resid_ret_5d = math.nan
        if len(self._resid_ring) == 5 * self._bpd:
            r5 = np.asarray(self._resid_ring, dtype=float)
            if np.isfinite(r5).all():
                resid_ret_5d = float(r5.sum())

        sector_ret_5d = math.nan
        if len(self._sec_ret_5d_ring) == 5 * self._bpd:
            sr5 = np.asarray(self._sec_ret_5d_ring, dtype=float)
            if np.isfinite(sr5).all():
                sector_ret_5d = float(sr5.sum())

        # 10. Bar geometry & swing structure
        bar_rng = h - l
        bar_close_pos = min(1.0, max(0.0, (c - l) / bar_rng)) if bar_rng > 0.0 else 0.5
        bar_is_green = 1 if c > o else 0

        self._high_ring.append(h)
        self._low_ring.append(l)
        swing_high_20 = math.nan
        swing_low_20 = math.nan
        drop_from_high_atr = math.nan
        rally_from_low_atr = math.nan
        if len(self._high_ring) >= self._sw:
            ha_sw = np.asarray(self._high_ring, dtype=float)[-self._sw:]
            la_sw = np.asarray(self._low_ring, dtype=float)[-self._sw:]
            swing_high_20 = float(ha_sw.max())
            swing_low_20 = float(la_sw.min())
            if math.isfinite(self._prior_atr) and self._prior_atr > 0.0:
                drop_from_high_atr = (swing_high_20 - c) / self._prior_atr
                rally_from_low_atr = (c - swing_low_20) / self._prior_atr

        range_retracement_pct = math.nan
        if len(self._high_ring) >= self._rw:
            hi_rw = float(max(self._high_ring))
            lo_rw = float(min(self._low_ring))
            span = hi_rw - lo_rw
            if span > 0.0:
                range_retracement_pct = (hi_rw - c) / span

        warm = self._consec_beta >= self._warm_need

        return {
            "zscore": zscore,
            "ou_score": ou_score,
            "ou_b": ou_b,
            "half_life_days": half_life_days,
            "beta": beta,
            "rvol_z": rvol_z,
            "natr_14": self._prior_natr,
            "rsi_14": rsi_14,
            "gap_atr": self._today_gap_atr,
            "resid_ret_1d": resid_ret_1d,
            "resid_ret_5d": resid_ret_5d,
            "sector_ret_5d": sector_ret_5d,
            "dollar_vol_med": self._prior_dv_med,
            "drop_from_high_atr": drop_from_high_atr,
            "rally_from_low_atr": rally_from_low_atr,
            "range_retracement_pct": range_retracement_pct,
            "swing_high_20": swing_high_20,
            "swing_low_20": swing_low_20,
            "vix_level": self._prior_vix_level,
            "vix_zscore_20d": self._prior_vix_z,
            "bar_close_pos": bar_close_pos,
            "bar_is_green": bar_is_green,
            "atr": self._prior_atr,
            "close": c,
            "warm": warm,
        }

    def _update_rsi(self, close_now: float) -> float:
        """Exact twin of Pandas `gain.ewm(alpha=1/atr_period, min_periods=atr_period, adjust=False)`."""
        if not hasattr(self, "_rsi_prev_close"):
            self._rsi_prev_close = close_now
            return 50.0
        delta = close_now - self._rsi_prev_close
        self._rsi_prev_close = close_now
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        self._rsi_deltas += 1
        if self._rsi_deltas == 1:
            self._rsi_gain = gain
            self._rsi_loss = loss
        else:
            a = self._atr_alpha
            self._rsi_gain = a * gain + (1.0 - a) * self._rsi_gain
            self._rsi_loss = a * loss + (1.0 - a) * self._rsi_loss
        if self._rsi_deltas < self.params.atr_period or self._rsi_loss == 0.0:
            return 50.0
        rs = self._rsi_gain / self._rsi_loss
        return 100.0 - (100.0 / (1.0 + rs))


def score_phase2_from_lookup(
    row: Mapping[str, float],
    symbol: str,
    entry_ts_utc_iso: str,
    scores_map: Mapping[str, dict],
) -> dict:
    """Apply Phase 2 Gemini scores + refined Rule 1 & Rule 2 vetoes from an ObjectStore dict.

    Matches `features.nlp_catalyst_stub.CatalystScorer.annotate_events` (prompt v1, veto_mode='refined').
    """
    key = f"{symbol.upper()}|{entry_ts_utc_iso}"
    rec = scores_map.get(key)
    if rec is None:
        return {
            "has_news": 0,
            "news_count_24h": 0,
            "catalyst_type": "no_news",
            "sentiment_score": 0.0,
            "materiality_score": 0.0,
            "novelty_score": 0.0,
            "is_oversold_overreaction": 0.0,
            "is_structural_thesis_break": False,
            "bad_news_absorption": 0,
            "absorption_score": 0.0,
            "nlp_pass": True,
        }

    sentiment = float(rec["sentiment_score"])
    materiality = float(rec["materiality_score"])
    novelty = float(rec["novelty_score"])
    overreaction = float(rec["is_oversold_overreaction"])
    thesis_break = bool(rec["is_structural_thesis_break"])
    cat_type = str(rec["catalyst_type"])
    n_articles = int(rec.get("n_articles", 1))

    is_green = bool(row.get("bar_is_green", 0))
    close_pos = float(row.get("bar_close_pos", 0.5))
    if not math.isfinite(close_pos):
        close_pos = 0.5

    neg_news = sentiment <= -0.15
    rejects_lows = is_green or (close_pos >= 0.40)
    bad_news_absorption = int(neg_news and rejects_lows)
    if bad_news_absorption:
        s_clip = min(1.0, max(0.0, -sentiment))
        m_clip = min(1.0, max(0.0, materiality))
        absorption_score = round(s_clip * (0.5 + 0.5 * m_clip) * close_pos, 4)
    else:
        absorption_score = 0.0

    gap = row.get("gap_atr", 0.0)
    if gap is None or not math.isfinite(gap):
        gap = 0.0

    # Refined Veto Logic (Rule 1 + Rule 2 from features/nlp_catalyst_stub.py)
    rule1_veto = sentiment > 0.45
    is_product = cat_type == "product_contract"
    is_high_mat_neg = (materiality >= 0.50) and (sentiment <= -0.35)
    not_deep_gap = gap > -0.75
    rule2_veto = (thesis_break or is_product or is_high_mat_neg) and not_deep_gap
    nlp_pass = not (rule1_veto or rule2_veto)

    return {
        "has_news": 1,
        "news_count_24h": n_articles,
        "catalyst_type": cat_type,
        "sentiment_score": sentiment,
        "materiality_score": materiality,
        "novelty_score": novelty,
        "is_oversold_overreaction": overreaction,
        "is_structural_thesis_break": thesis_break,
        "bad_news_absorption": bad_news_absorption,
        "absorption_score": absorption_score,
        "nlp_pass": nlp_pass,
    }
