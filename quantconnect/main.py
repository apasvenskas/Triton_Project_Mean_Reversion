"""
Triton Mean-Reversion (Project Trident) - QuantConnect Cloud Algorithm (`refined` profile).

Runs the full 3-phase `refined` pipeline inside QuantConnect LEAN:
    Phase 1: RTH-anchored 1H sector-detrended price-dislocation scanner (85 stocks across 12 sector ETFs)
    Phase 2: Point-in-time Gemini AI catalyst lookup from QuantConnect ObjectStore (`trident_gemini_scores.json`)
    Phase 3: Causal expanding walk-forward ML confirmation gate & meta-sizer (`ridge_logistic`, 27 features)
    Exits  : Triple-barrier management (TP +2.0 ATR LimitOrder, SL -1.25 ATR StopMarketOrder, 5-session vertical)

QuantConnect Cloud upload files (flat or preserving repo folders):
    - quantconnect/main.py          (paste/rename as main.py in QC project)
    - quantconnect/fast_scanner.py
    - features/divergence_scanner.py
    - backtest/triple_barrier_engine.py
    - models/ml_pipeline_stub.py
    - ObjectStore key: trident_gemini_scores.json (via Organization -> Object Store)
"""
from __future__ import annotations

from AlgorithmImports import *

import json
import math
import os
import sys
import types
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from features.divergence_scanner import LONG, ScannerParams, evaluate_entry
except ImportError:
    # Support flat-file uploads in the QuantConnect Cloud Web IDE
    import divergence_scanner

    if "features" not in sys.modules:
        _feat_pkg = types.ModuleType("features")
        _feat_pkg.divergence_scanner = divergence_scanner
        sys.modules["features"] = _feat_pkg
    sys.modules.setdefault("features.divergence_scanner", divergence_scanner)
    from divergence_scanner import LONG, ScannerParams, evaluate_entry

try:
    from backtest.triple_barrier_engine import BarrierParams, BarrierPosition, CostParams, compute_barriers
except ImportError:
    from triple_barrier_engine import BarrierParams, BarrierPosition, CostParams, compute_barriers

try:
    from models.ml_pipeline_stub import ML_MIN_TRAIN_EVENTS, MLPipeline, MLSpec
except ImportError:
    from ml_pipeline_stub import ML_MIN_TRAIN_EVENTS, MLPipeline, MLSpec

try:
    from quantconnect.fast_scanner import FastSymbolState, VixTracker, score_phase2_from_lookup
except ImportError:
    from fast_scanner import FastSymbolState, VixTracker, score_phase2_from_lookup


# --------------------------------------------------------------------------------------
# Strategy configuration (matches config.py `refined` profile)
# --------------------------------------------------------------------------------------
START_DATE = (2021, 1, 4)
END_DATE = (2026, 10, 30)
INITIAL_CASH = 100_000
WARMUP_CALENDAR_DAYS = 160

RISK_PCT = 0.01                  # risk 1% of portfolio equity per 1R stop distance
COST_BPS_PER_SIDE = 5.0          # 5 bps all-in slippage per side (10 bps round-trip)
ENABLE_NLP = True                # Phase 2 Gemini scores from ObjectStore / local file
OBJECTSTORE_SCORES_KEY = "trident_gemini_scores.json"
ENABLE_ML = True                 # Phase 3 walk-forward ML confirmation + sizing
ML_REFIT_DATES = (
    "2021-07-01", "2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01",
    "2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01",
)

SECTOR_MEMBERS: Dict[str, List[str]] = {
    "XLK": ["AAPL", "MSFT", "ORCL", "CRM", "ADBE", "NOW", "INTU", "CSCO", "IBM", "ACN"],
    "SMH": ["NVDA", "AMD", "AVGO", "QCOM", "TXN", "MU", "AMAT", "LRCX", "KLAC", "INTC"],
    "XLC": ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "T", "VZ"],
    "XLY": ["AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "BKNG"],
    "XLF": ["JPM", "BAC", "WFC", "GS", "MS", "C", "V", "MA", "AXP", "BLK"],
    "XLV": ["UNH", "LLY", "JNJ", "PFE", "MRK", "ABBV", "TMO", "ABT", "AMGN", "ISRG"],
    "XLE": ["XOM", "CVX", "COP", "SLB", "EOG", "OXY"],
    "XLI": ["CAT", "DE", "GE", "HON", "UNP", "BA", "RTX", "LMT", "UPS"],
    "XLP": ["PG", "KO", "PEP", "WMT", "COST", "PM"],
    "XLU": ["NEE", "DUK", "SO"],
    "XLB": ["LIN", "FCX", "NEM"],
    "XLRE": ["PLD", "AMT", "EQIX"],
}

REFINED_PARAMS = ScannerParams(
    scan_timeframe="1H",
    beta_window_days=60,
    zscore_window_days=20,
    ou_window_days=30,
    rvol_lookback_days=20,
    atr_period=14,
    dollar_volume_window_days=20,
    z_entry=2.0,
    z_cap=4.0,
    trigger="cross",
    half_life_min_days=0.5,
    half_life_max_days=2.0,
    natr_min=1.75,
    natr_max=12.0,
    min_dollar_volume=25e6,
    max_gap_atr_long=0.15,
    min_range_retracement_pct=0.25,
    directions=("long",),
)

REFINED_BARRIERS = BarrierParams(
    tp_atr_mult=2.0,
    sl_atr_mult=1.25,
    vertical_days=5,
    tie_break="stop_first",
    tp_mode="fixed_atr",
)
REFINED_COSTS = CostParams(cost_bps_per_side=COST_BPS_PER_SIDE)


@dataclass
class PendingEntry:
    symbol: object
    ticker: str
    atr: float
    size_mult: float
    entry_session_idx: int
    entry_slot: int
    is_moo: bool
    signal_end_time: datetime


@dataclass
class ActivePosition:
    symbol: object
    ticker: str
    qty: int
    entry_price: float
    atr: float
    tp_price: float
    sl_price: float
    entry_session_idx: int
    entry_slot: int
    tp_ticket: Optional[object] = None
    sl_ticket: Optional[object] = None
    closing: bool = False


@dataclass
class ShadowCandidate:
    ticker: str
    event_record: dict
    atr: float
    entry_ts_utc: str
    entry_session_idx: int
    entry_slot: int
    is_base_shadow: bool = False
    position: Optional[BarrierPosition] = None


class TritonMeanReversionAlgorithm(QCAlgorithm):
    """QuantConnect implementation of Project Trident (`refined` profile)."""

    def initialize(self) -> None:
        self.set_start_date(*START_DATE)
        self.set_end_date(*END_DATE)
        self.set_cash(INITIAL_CASH)
        self.set_security_initializer(self._init_security)
        self.set_warm_up(timedelta(days=WARMUP_CALENDAR_DAYS))

        self._spy_symbol = self.add_equity("SPY", Resolution.MINUTE).symbol
        self.set_benchmark(self._spy_symbol)
        self._us_exchange_hours = self.securities[self._spy_symbol].exchange.hours

        self._vix_symbol = self.add_data(CBOE, "VIX", Resolution.DAILY).symbol
        self._vix_tracker = VixTracker()

        self._ticker_to_symbol: Dict[str, object] = {"SPY": self._spy_symbol}
        self._symbol_to_ticker: Dict[object, str] = {self._spy_symbol: "SPY"}
        self._stock_to_sector: Dict[str, str] = {}
        self._sector_tickers = sorted(SECTOR_MEMBERS.keys())
        self._stock_tickers: List[str] = []
        self._consolidators: Dict[object, object] = {}

        for etf in self._sector_tickers:
            sym = self.add_equity(etf, Resolution.MINUTE).symbol
            self._ticker_to_symbol[etf] = sym
            self._symbol_to_ticker[sym] = etf
            self._register_rth_1h_consolidator(sym)

        for etf, members in SECTOR_MEMBERS.items():
            for ticker in members:
                sym = self.add_equity(ticker, Resolution.MINUTE).symbol
                self._ticker_to_symbol[ticker] = sym
                self._symbol_to_ticker[sym] = ticker
                self._stock_to_sector[ticker] = etf
                self._stock_tickers.append(ticker)
                self._register_rth_1h_consolidator(sym)

        self._states: Dict[str, FastSymbolState] = {
            t: FastSymbolState(t, REFINED_PARAMS, self._vix_tracker) for t in self._stock_tickers
        }

        self._gemini_scores = self._load_gemini_scores() if ENABLE_NLP else {}
        self._ml_spec = MLSpec(model="ridge_logistic", weighting="abs_r", confirm_quantile=0.35,
                               sizer="linear", size_range=(0.75, 1.25))
        self._ml_pipeline = MLPipeline(use_ml=ENABLE_ML, spec=self._ml_spec)
        self._ml_fitted = False
        self._refit_dates = [pd.Timestamp(d).date() for d in ML_REFIT_DATES]
        self._next_refit_idx = 0

        # Hourly synchronization buffers
        self._latest_1h_bars: Dict[object, object] = {}
        self._dirty_1h_end: Optional[datetime] = None
        self._last_processed_end: Optional[datetime] = None

        # Session calendar counter for exact 5-session vertical barriers
        self._cur_sess_date: Optional[date] = None
        self._global_session_idx = -1

        # Shadow labelers & active trading state
        self._pending_shadows: Dict[str, List[ShadowCandidate]] = {t: [] for t in self._stock_tickers}
        self._active_shadows: Dict[str, List[ShadowCandidate]] = {t: [] for t in self._stock_tickers}
        self._base_busy: Dict[str, bool] = {t: False for t in self._stock_tickers}
        self._completed_events: List[dict] = []

        self._pending_entries: Dict[object, PendingEntry] = {}
        self._pending_entry_by_symbol: Dict[object, PendingEntry] = {}
        self._open_positions: Dict[object, ActivePosition] = {}
        self._traded_symbols: set = set()
        self._slot_counts: List[int] = [0] * 7
        self._stats = {
            "candidates": 0, "base_taken": 0, "nlp_hits": 0, "nlp_vetoed": 0,
            "ml_rejected": 0, "entries": 0, "tp": 0, "sl": 0, "vertical": 0,
        }

        self.schedule.on(
            self.date_rules.every_day(self._spy_symbol),
            self.time_rules.before_market_close(self._spy_symbol, 1),
            self._on_before_market_close,
        )
        self.schedule.on(
            self.date_rules.every_day(self._spy_symbol),
            self.time_rules.after_market_close(self._spy_symbol, 0),
            self._on_market_close_flush,
        )

    def _init_security(self, security: Security) -> None:
        if security.type == SecurityType.EQUITY:
            security.set_data_normalization_mode(DataNormalizationMode.ADJUSTED)
            security.set_slippage_model(ConstantSlippageModel(COST_BPS_PER_SIDE / 1e4))
            security.set_fee_model(ConstantFeeModel(0.0, "USD"))

    def _register_rth_1h_consolidator(self, symbol) -> None:
        consolidator = TradeBarConsolidator(self._rth_1h_period)
        consolidator.data_consolidated += self._on_1h_bar
        self.subscription_manager.add_consolidator(symbol, consolidator)
        self._consolidators[symbol] = consolidator

    def _rth_1h_period(self, dt: datetime) -> CalendarInfo:
        """Align 1H bars to 09:30 ET open (09:30..15:30 starts; 30m closing bar; handles early closes).

        Returns CalendarInfo(market_close, 1m) once dt >= market_close so LEAN's
        PeriodCountConsolidatorBase.Scan(market_close) sees GetRoundedBarTime(market_close) > _lastEmit
        and flushes the final 15:30->16:00 (or half-day 12:30->13:00) bar on time instead of next morning.
        """
        market_open = dt.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = self._us_exchange_hours.get_next_market_close(market_open, False)
        if dt >= market_close:
            return CalendarInfo(market_close, timedelta(minutes=1))
        minutes = dt.hour * 60 + dt.minute
        if minutes < 570:
            return CalendarInfo(dt, timedelta(minutes=1))
        slot = (minutes - 570) // 60
        start = market_open + timedelta(hours=slot)
        end = min(start + timedelta(hours=1), market_close)
        period = max(timedelta(minutes=1), end - start)
        return CalendarInfo(start, period)

    def _load_gemini_scores(self) -> Dict[str, dict]:
        raw = None
        local_beside_main = os.path.join(os.path.dirname(os.path.abspath(__file__)), OBJECTSTORE_SCORES_KEY)
        if self.object_store.contains_key(OBJECTSTORE_SCORES_KEY):
            raw = self.object_store.read_string(OBJECTSTORE_SCORES_KEY)
            source = f"ObjectStore[{OBJECTSTORE_SCORES_KEY}]"
        elif os.path.isfile(OBJECTSTORE_SCORES_KEY):
            with open(OBJECTSTORE_SCORES_KEY, "r", encoding="utf-8") as fh:
                raw = fh.read()
            source = f"local file [{OBJECTSTORE_SCORES_KEY}]"
        elif os.path.isfile(local_beside_main):
            with open(local_beside_main, "r", encoding="utf-8") as fh:
                raw = fh.read()
            source = f"local file [{local_beside_main}]"
        else:
            self.debug(f"WARNING: {OBJECTSTORE_SCORES_KEY} not found in ObjectStore or workspace; Phase 2 runs neutral.")
            return {}
        payload = json.loads(raw)
        scores = payload.get("scores", payload)
        self.debug(f"Loaded {len(scores)} Phase 2 Gemini scores from {source}.")
        return scores

    def _on_1h_bar(self, sender, bar) -> None:
        self._latest_1h_bars[bar.symbol] = bar
        self._dirty_1h_end = bar.end_time

    def _flush_hourly_batch(self, target_end: Optional[datetime] = None) -> None:
        end_ts = target_end if target_end is not None else self._dirty_1h_end
        if end_ts is None or end_ts == self._last_processed_end:
            return
        self._dirty_1h_end = None
        self._last_processed_end = end_ts
        batch = {sym: bar for sym, bar in self._latest_1h_bars.items() if bar.end_time == end_ts}
        if batch:
            self._process_hourly_batch(end_ts, batch)

    def _scan_and_flush_boundary(self, boundary_et: datetime) -> None:
        """Force-flush all 97 consolidators at an RTH 1H boundary so quiet symbols/ETFs never drop bars."""
        if boundary_et == self._last_processed_end:
            return
        for consolidator in self._consolidators.values():
            consolidator.scan(boundary_et)
        self._flush_hourly_batch(target_end=boundary_et)

    def _on_market_close_flush(self) -> None:
        """Backup flush at market close (16:00 or 13:00 on half-days)."""
        self._scan_and_flush_boundary(self.time)

    def on_data(self, slice: Slice) -> None:
        if slice.contains_key(self._vix_symbol):
            vix_bar = slice[self._vix_symbol]
            self._vix_tracker.update(vix_bar.time.date(), float(vix_bar.close))

        # Flush ALL 97 RTH 1H consolidators synchronously at every hour boundary (works during warmup too)
        t = self.time
        if self._us_exchange_hours.is_open(t - timedelta(minutes=1), False):
            market_close = self._us_exchange_hours.get_next_market_close(t - timedelta(minutes=1), False)
            if t == market_close or (t < market_close and t.minute == 30 and 10 <= t.hour <= 15):
                self._scan_and_flush_boundary(t)

        if self.is_warming_up:
            return

        # Execute pending intraday entries at the first minute bar of the target entry hour
        if self._pending_entries:
            self._submit_pending_intraday_entries()

    def _et_to_utc_iso(self, dt_et: datetime) -> str:
        ts = pd.Timestamp(dt_et)
        if ts.tzinfo is None:
            ts = ts.tz_localize("America/New_York")
        return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")

    def _maybe_refit_ml(self, session_date: date, now_utc: pd.Timestamp) -> None:
        if not ENABLE_ML:
            return
        triggered = False
        while self._next_refit_idx < len(self._refit_dates) and session_date >= self._refit_dates[self._next_refit_idx]:
            self._next_refit_idx += 1
            triggered = True
        if not triggered or not self._completed_events:
            return

        df = pd.DataFrame(self._completed_events)
        known = df[pd.to_datetime(df["exit_ts"], utc=True) < now_utc]
        if len(known) < ML_MIN_TRAIN_EVENTS or (known["net_R"] > 0).nunique() < 2:
            self.debug(f"[{session_date}] ML refit skipped: {len(known)} completed training events (need >= {ML_MIN_TRAIN_EVENTS}).")
            return
        try:
            self._ml_pipeline.fit(known)
            self._ml_fitted = True
            self.debug(f"[{session_date}] ML walk-forward refit OK on {len(known)} completed events (gate={self._ml_pipeline.model1.threshold_:.4f}).")
        except Exception as exc:
            self.debug(f"[{session_date}] ML refit failed ({exc}); keeping prior state.")

    def _process_hourly_batch(self, batch_end_et: datetime, batch_bars: Dict[object, object]) -> None:
        ref_bar = next(iter(batch_bars.values()))
        bar_start_et = ref_bar.time
        sess_date = bar_start_et.date()
        slot = max(0, min(6, (bar_start_et.hour * 60 + bar_start_et.minute - 570) // 60))
        if not self.is_warming_up:
            self._slot_counts[slot] += 1

        if self._cur_sess_date is None or sess_date != self._cur_sess_date:
            self._cur_sess_date = sess_date
            self._global_session_idx += 1

        market_close = self._us_exchange_hours.get_next_market_close(bar_start_et, False)
        is_closing_bar = batch_end_et >= market_close
        if is_closing_bar:
            next_entry_et = self._us_exchange_hours.get_next_market_open(batch_end_et, False)
            next_entry_slot = 0
            next_entry_sess_idx = self._global_session_idx + 1
        else:
            next_entry_et = batch_end_et
            next_entry_slot = slot + 1
            next_entry_sess_idx = self._global_session_idx

        now_utc = pd.Timestamp(self._et_to_utc_iso(batch_end_et))
        batch_start_utc = self._et_to_utc_iso(bar_start_et)
        next_entry_utc_iso = self._et_to_utc_iso(next_entry_et)

        if not self.is_warming_up:
            self._maybe_refit_ml(sess_date, now_utc)
            self._check_intraday_vertical_exits(slot, batch_end_et)

        # 1. Sector closes for this bar
        sec_closes: Dict[str, Optional[float]] = {}
        for etf in self._sector_tickers:
            sym = self._ticker_to_symbol[etf]
            b = batch_bars.get(sym)
            sec_closes[etf] = float(b.close) if b is not None else None

        # 2. Update scanner state, advance shadow labelers, and collect new Phase 1+2 candidates
        candidates_to_trade: List[Tuple[object, str, dict, float, float]] = []
        for ticker in self._stock_tickers:
            sym = self._ticker_to_symbol[ticker]
            bar = batch_bars.get(sym)
            if bar is None:
                continue
            o, h, l, c, v = float(bar.open), float(bar.high), float(bar.low), float(bar.close), float(bar.volume)
            bar_start_utc = batch_start_utc if bar.time == bar_start_et else self._et_to_utc_iso(bar.time)

            # Advance shadow barrier labelers (labels every Phase 1 candidate causally for ML training)
            self._step_shadows(ticker, o, h, l, c, bar_start_utc, now_utc, is_closing_bar, slot)

            state = self._states[ticker]
            row = state.update(sess_date, slot, o, h, l, c, v, sec_closes[self._stock_to_sector[ticker]])
            z_prev = state.z_prev
            state.z_prev = row["zscore"]

            if self.is_warming_up:
                continue

            direction = evaluate_entry(row, z_prev, REFINED_PARAMS)
            if direction != LONG:
                continue

            self._stats["candidates"] += 1
            nlp = score_phase2_from_lookup(row, ticker, next_entry_utc_iso, self._gemini_scores)
            if nlp["has_news"]:
                self._stats["nlp_hits"] += 1

            # Non-overlapping lock on raw Phase 1 candidates (`base_taken` parity with triple_barrier_engine.py)
            is_base_taken = not self._base_busy[ticker]
            if is_base_taken:
                self._base_busy[ticker] = True
                self._stats["base_taken"] += 1

            ev_rec = {
                **row, **nlp,
                "symbol": ticker, "direction": LONG,
                "signal_ts": bar_start_utc, "entry_ts": next_entry_utc_iso,
                "atr_at_signal": row["atr"],
            }
            self._pending_shadows[ticker].append(
                ShadowCandidate(
                    ticker=ticker, event_record=ev_rec, atr=float(row["atr"]),
                    entry_ts_utc=next_entry_utc_iso, entry_session_idx=next_entry_sess_idx,
                    entry_slot=next_entry_slot, is_base_shadow=is_base_taken,
                )
            )

            if not is_base_taken:
                continue

            if not nlp["nlp_pass"]:
                self._stats["nlp_vetoed"] += 1
                continue

            candidates_to_trade.append((sym, ticker, ev_rec, float(row["atr"]), c))

        if self.is_warming_up or not candidates_to_trade:
            return

        # 3. Phase 3 ML scoring + entry queuing
        ml_confirmed_list, size_mult_list = self._score_candidates_ml([c[2] for c in candidates_to_trade])
        for (sym, ticker, ev_rec, atr, _), ml_ok, size_mult in zip(candidates_to_trade, ml_confirmed_list, size_mult_list):
            if not ml_ok:
                self._stats["ml_rejected"] += 1
                continue
            if (sym in self._open_positions or sym in self._pending_entries
                    or sym in self._pending_entry_by_symbol or self.portfolio[sym].invested):
                continue

            pe = PendingEntry(
                symbol=sym, ticker=ticker, atr=atr, size_mult=float(size_mult),
                entry_session_idx=next_entry_sess_idx, entry_slot=next_entry_slot,
                is_moo=is_closing_bar, signal_end_time=batch_end_et,
            )
            if is_closing_bar:
                self._submit_entry_order(pe, est_price=float(self.securities[sym].price))
            else:
                self._pending_entries[sym] = pe

    def _score_candidates_ml(self, records: List[dict]) -> Tuple[List[bool], List[float]]:
        if not ENABLE_ML or not self._ml_fitted:
            return [True] * len(records), [1.0] * len(records)
        scored = self._ml_pipeline.predict(pd.DataFrame(records))
        return [bool(x) for x in scored["ml_confirmed"]], [float(x) for x in scored["size_mult"]]

    def _step_shadows(
        self, ticker: str, o: float, h: float, l: float, c: float,
        bar_start_utc: str, bar_end_utc: pd.Timestamp, is_closing_bar: bool, slot: int,
    ) -> None:
        # Activate pending shadows whose entry bar just arrived
        pending = self._pending_shadows[ticker]
        if pending:
            still_pending = []
            for sh in pending:
                if bar_start_utc >= sh.entry_ts_utc:
                    sh.position = BarrierPosition(
                        ticker, LONG, o, sh.atr, bars_until_vertical=999, params=REFINED_BARRIERS,
                    )
                    sh.event_record["entry_price"] = o
                    self._active_shadows[ticker].append(sh)
                else:
                    still_pending.append(sh)
            self._pending_shadows[ticker] = still_pending

        active = self._active_shadows[ticker]
        if not active:
            return
        keep = []
        for sh in active:
            pos = sh.position
            res = pos.update(o, h, l, c)
            if res is None and self._vertical_reached(sh.entry_session_idx, sh.entry_slot, slot, is_closing_bar):
                res = ("vertical", c)
            if res is not None:
                reason, exit_price = res
                risk = REFINED_BARRIERS.sl_atr_mult * sh.atr
                r_mult = (exit_price - pos.entry_price) / risk
                cost_r = REFINED_COSTS.round_trip * pos.entry_price / risk
                rec = dict(sh.event_record)
                rec["exit_ts"] = bar_end_utc.isoformat()
                rec["exit_reason"] = reason
                rec["net_R"] = float(r_mult - cost_r)
                self._completed_events.append(rec)
                if sh.is_base_shadow:
                    self._base_busy[ticker] = False
            else:
                keep.append(sh)
        self._active_shadows[ticker] = keep

    def _vertical_reached(self, entry_sess_idx: int, entry_slot: int, cur_slot: int, is_closing_bar: bool) -> bool:
        elapsed = self._global_session_idx - entry_sess_idx
        if entry_slot == 0:
            return (elapsed >= REFINED_BARRIERS.vertical_days - 1 and is_closing_bar) or elapsed >= REFINED_BARRIERS.vertical_days
        if elapsed > REFINED_BARRIERS.vertical_days:
            return True
        if elapsed == REFINED_BARRIERS.vertical_days:
            return cur_slot >= (entry_slot - 1) or is_closing_bar
        return False

    def _submit_pending_intraday_entries(self) -> None:
        to_remove = []
        for sym, pe in list(self._pending_entries.items()):
            if self.time <= pe.signal_end_time:
                continue
            to_remove.append(sym)
            if sym in self._open_positions or sym in self._pending_entry_by_symbol or self.portfolio[sym].invested:
                continue
            px = float(self.securities[sym].price)
            self._submit_entry_order(pe, est_price=px)
        for sym in to_remove:
            self._pending_entries.pop(sym, None)

    def _submit_entry_order(self, pe: PendingEntry, est_price: float) -> None:
        if est_price <= 0 or not math.isfinite(pe.atr) or pe.atr <= 0:
            return
        if pe.symbol in self._open_positions or pe.symbol in self._pending_entry_by_symbol or self.portfolio[pe.symbol].invested:
            return
        equity = float(self.portfolio.total_portfolio_value)
        stop_dist = REFINED_BARRIERS.sl_atr_mult * pe.atr
        risk_dollars = equity * RISK_PCT * pe.size_mult
        qty = int(risk_dollars / stop_dist)
        leverage = max(1.0, float(self.securities[pe.symbol].leverage))
        max_qty = int((float(self.portfolio.margin_remaining) * leverage * 0.90) / est_price)
        qty = min(qty, max_qty)
        if qty <= 0:
            return

        # Register BEFORE calling market_order, because LEAN fills market orders synchronously inside the call
        self._pending_entry_by_symbol[pe.symbol] = pe
        ticket = self.market_on_open_order(pe.symbol, qty, tag=f"MOO size={pe.size_mult:.2f}") if pe.is_moo \
            else self.market_order(pe.symbol, qty, tag=f"MKT size={pe.size_mult:.2f}")
        if ticket.status == OrderStatus.INVALID:
            self._pending_entry_by_symbol.pop(pe.symbol, None)
            return
        self._traded_symbols.add(pe.ticker)
        self._stats["entries"] += 1

    def on_order_event(self, order_event: OrderEvent) -> None:
        oid = order_event.order_id
        sym = order_event.symbol
        if order_event.status in (OrderStatus.CANCELED, OrderStatus.INVALID):
            if sym not in self._open_positions:
                self._pending_entry_by_symbol.pop(sym, None)
            return
        if order_event.status != OrderStatus.FILLED:
            return

        # Entry fill (buy) -> place OCO Take-Profit + Stop-Loss orders
        if order_event.fill_quantity > 0:
            pe = self._pending_entry_by_symbol.pop(sym, None)
            if pe is None:
                return
            fill_px = float(order_event.fill_price)
            fill_qty = int(order_event.fill_quantity)
            tp_px, sl_px = compute_barriers(fill_px, pe.atr, LONG, REFINED_BARRIERS)
            tp_px = round(tp_px, 2)
            sl_px = round(sl_px, 2)
            pos = ActivePosition(
                symbol=sym, ticker=pe.ticker, qty=fill_qty, entry_price=fill_px, atr=pe.atr,
                tp_price=tp_px, sl_price=sl_px,
                entry_session_idx=pe.entry_session_idx, entry_slot=pe.entry_slot,
            )
            self._open_positions[sym] = pos
            pos.tp_ticket = self.limit_order(sym, -fill_qty, tp_px, tag="TP")
            if not pos.closing and sym in self._open_positions:
                pos.sl_ticket = self.stop_market_order(sym, -fill_qty, sl_px, tag="SL")
            return

        # Exit fill (sell) -> cancel sibling OCO order and close position record
        pos = self._open_positions.get(sym)
        if pos is None:
            return
        order = self.transactions.get_order_by_id(oid) if hasattr(self, "transactions") else None
        tag = getattr(order, "tag", "") or ""
        is_tp = (tag == "TP") or (pos.tp_ticket is not None and oid == pos.tp_ticket.order_id)
        is_sl = (tag == "SL") or (pos.sl_ticket is not None and oid == pos.sl_ticket.order_id)
        if is_tp:
            if not pos.closing:
                pos.closing = True
                self._stats["tp"] += 1
            self._cancel_ticket(pos.sl_ticket)
            self._open_positions.pop(sym, None)
        elif is_sl:
            if not pos.closing:
                pos.closing = True
                self._stats["sl"] += 1
            self._cancel_ticket(pos.tp_ticket)
            self._open_positions.pop(sym, None)
        elif not self.portfolio[sym].invested:
            pos.closing = True
            self._cancel_ticket(pos.tp_ticket)
            self._cancel_ticket(pos.sl_ticket)
            self._open_positions.pop(sym, None)

    def _cancel_ticket(self, ticket) -> None:
        if ticket is None:
            return
        if ticket.status not in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.INVALID):
            ticket.cancel()

    def _close_vertical(self, pos: ActivePosition) -> None:
        if pos.closing:
            return
        pos.closing = True
        self._cancel_ticket(pos.tp_ticket)
        self._cancel_ticket(pos.sl_ticket)
        if self.portfolio[pos.symbol].invested:
            self.liquidate(pos.symbol, tag="Vertical")
        self._open_positions.pop(pos.symbol, None)
        self._stats["vertical"] += 1

    def _check_intraday_vertical_exits(self, cur_slot: int, batch_end_et: datetime) -> None:
        market_close = self._us_exchange_hours.get_next_market_close(batch_end_et - timedelta(minutes=1), False)
        is_closing_bar = batch_end_et >= market_close
        if is_closing_bar:
            return  # Handled 1 min before close by _on_before_market_close so exit fills before the bell
        for pos in list(self._open_positions.values()):
            if pos.entry_slot > 0 and self._vertical_reached(pos.entry_session_idx, pos.entry_slot, cur_slot, False):
                self._close_vertical(pos)

    def _on_before_market_close(self) -> None:
        if self.is_warming_up:
            return
        for pos in list(self._open_positions.values()):
            if self._vertical_reached(pos.entry_session_idx, pos.entry_slot, 6, True):
                self._close_vertical(pos)

    def on_end_of_algorithm(self) -> None:
        self.debug(
            f"TRIDENT SUMMARY | candidates={self._stats['candidates']} | "
            f"base_taken={self._stats['base_taken']} | nlp_hits={self._stats['nlp_hits']} | "
            f"nlp_vetoed={self._stats['nlp_vetoed']} | ml_rejected={self._stats['ml_rejected']} | "
            f"entries={self._stats['entries']} (syms={len(self._traded_symbols)}/85) | "
            f"exits(tp={self._stats['tp']}, sl={self._stats['sl']}, vertical={self._stats['vertical']}) | "
            f"slots={self._slot_counts} | shadow_labelled={len(self._completed_events)} | "
            f"vix_days={len(self._vix_tracker._by_date)} | "
            f"equity=${float(self.portfolio.total_portfolio_value):,.2f}"
        )
