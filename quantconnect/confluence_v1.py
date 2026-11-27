"""
Triton Mean-Reversion (Project Trident) - QuantConnect Cloud Algorithm (`confluence_v1` profile).

Self-contained single-file QuantConnect implementation of Project Trident's `confluence_v1` multi-sleeve
strategy using native `Resolution.DAILY` official consolidated OHLCV bars (NO extra helper files,
NO Gemini JSON, NO ML refits needed - just paste as `main.py` in QC; completes in ~2-5 seconds):

    Sleeve 1 (`gap_pead`):
        Overnight gap >= 1.5 prior-session ATR + green continuation bar (close > open)
        + volume >= 2.0x prior 20-day median volume. Ranked by `vol_ratio / 2.0`.
    Sleeve 2 (`panic_hammer`):
        SPY 5-session return <= -4.0% + stock 3-session return <= -6.0%
        + green hammer bar (close > open, closing in top 40% of daily range). Ranked by `ret_washout / -0.06`.
    Common filters:
        85 large-cap US stocks across 12 sector buckets, 20-day median dollar volume >= $50M,
        close >= $10, NATR(14) in [0%, 25%], valid Wilder ATR(14) > 0.
    Portfolio rules:
        Shared capital pool, max 10 concurrent positions, max 2 per sector, max 2.0x gross leverage,
        1% equity risk per 1R stop distance (2.0 * ATR), compounding.
    Triple-barrier exits:
        Take-Profit +3.0 ATR (LimitOrder), Stop-Loss -2.0 ATR (StopMarketOrder),
        20-session vertical exit (MarketOnOpenOrder after the 20th session closes if still open).
    Idle cash sweep:
        Uninvested cash automatically parked in 1-3 month US T-bills (`BIL`) to match local `idle="tbill"`.
        Set `ENABLE_TBILL_SWEEP = False` for pure stock-trading returns only.
"""
from __future__ import annotations

from AlgorithmImports import *

import math
from collections import deque
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------------------
# Strategy configuration (matches config.py `confluence_v1` profile)
# --------------------------------------------------------------------------------------
START_DATE = (2020, 1, 2)
END_DATE = (2026, 11, 18)
INITIAL_CASH = 100_000
WARMUP_CALENDAR_DAYS = 180       # converges Wilder ATR(14) + 20d medians before START_DATE

RISK_PCT = 0.01                  # risk 1% of current portfolio equity per 1R stop distance
COST_BPS_PER_SIDE = 5.0          # 5 bps slippage per side (10 bps round-trip) on stock trades
MAX_CONCURRENT_POSITIONS = 10
MAX_PER_SECTOR = 2
MAX_GROSS_LEVERAGE = 2.0

TP_ATR_MULT = 3.0                # Take-Profit = entry + 3.0 * ATR(14)
SL_ATR_MULT = 2.0                # Stop-Loss   = entry - 2.0 * ATR(14)
VERTICAL_SESSIONS = 20           # 20 trading sessions (entry session = 1)

ATR_PERIOD = 14
DV_WINDOW = 20
VOL_SURGE_WINDOW = 20
MIN_DOLLAR_VOL = 50_000_000.0
MIN_PRICE = 10.0
NATR_MIN = 0.0
NATR_MAX = 25.0

GAP_ATR_MIN = 1.5                # gap_pead: overnight gap >= 1.5 prior-day ATR
VOL_SURGE_MIN = 2.0              # gap_pead: volume >= 2.0x prior 20-day median
MKT_STRESS_DAYS = 5              # panic_hammer: SPY 5-session return <= -4%
MKT_STRESS_DROP = -0.04
WASHOUT_DAYS = 3                 # panic_hammer: stock 3-session return <= -6%
WASHOUT_DROP = -0.06
HAMMER_CLOSE_POS_MIN = 0.60      # panic_hammer: close in top 40% of daily range

ENABLE_TBILL_SWEEP = True        # park idle cash in BIL (1-3m T-Bill ETF) to match local idle="tbill"
TBILL_TICKER = "BIL"
TBILL_MIN_REBALANCE_USD = 2_000.0
TBILL_CASH_BUFFER_FRAC = 0.01    # keep 1% cash buffer so rounding never triggers margin rejections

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


@dataclass
class PendingEntry:
    symbol: object
    ticker: str
    sector: str
    sleeve: str
    atr: float
    signal_strength: float
    entry_session_idx: int
    est_notional: float


@dataclass
class ActivePosition:
    symbol: object
    ticker: str
    sector: str
    sleeve: str
    qty: int
    entry_price: float
    atr: float
    tp_price: float
    sl_price: float
    entry_session_idx: int
    tp_ticket: Optional[object] = None
    sl_ticket: Optional[object] = None
    exit_ticket: Optional[object] = None
    exiting_next_open: bool = False
    closing: bool = False


class DailyConfluenceState:
    """Incremental daily indicator state matching `features/divergence_scanner.py` exactly."""

    def __init__(self, ticker: str) -> None:
        self.ticker = ticker
        self._n = 0
        self._alpha = 1.0 / ATR_PERIOD
        self._ewm_atr = math.nan
        self._atr_prev = math.nan
        self._prev_close = math.nan
        self._closes: deque = deque(maxlen=WASHOUT_DAYS + 1)
        self._dv_ring: deque = deque(maxlen=DV_WINDOW)
        self._vol_prior: deque = deque(maxlen=VOL_SURGE_WINDOW)
        self._dv_mp = max(3, DV_WINDOW // 2)
        self._vol_mp = max(3, VOL_SURGE_WINDOW // 2)

    def update(self, o: float, h: float, l: float, c: float, v: float) -> Dict[str, float]:
        self._n += 1
        prev_close = self._prev_close
        prev_atr = self._atr_prev

        vol_ratio = math.nan
        if len(self._vol_prior) >= self._vol_mp:
            med_v = float(np.median(self._vol_prior))
            if med_v > 0.0:
                vol_ratio = v / med_v

        # Wilder ATR(14) matching Pandas ewm(alpha=1/14, min_periods=14, adjust=False)
        if self._n == 1:
            tr = h - l
            self._ewm_atr = tr
        else:
            tr = max(h - l, abs(h - prev_close), abs(l - prev_close))
            self._ewm_atr = self._alpha * tr + (1.0 - self._alpha) * self._ewm_atr
        atr_now = self._ewm_atr if self._n >= ATR_PERIOD else math.nan

        gap_atr = ((o - prev_close) / prev_atr) if (
            math.isfinite(prev_close) and math.isfinite(prev_atr) and prev_atr > 0.0
        ) else math.nan

        self._dv_ring.append(c * v)
        dv_med = float(np.median(self._dv_ring)) if len(self._dv_ring) >= self._dv_mp else math.nan

        self._closes.append(c)
        ret_washout = (c / self._closes[0] - 1.0) if (
            len(self._closes) == WASHOUT_DAYS + 1 and self._closes[0] > 0.0
        ) else math.nan

        rng = h - l
        bar_close_pos = min(1.0, max(0.0, (c - l) / rng)) if rng > 0.0 else 0.5
        natr = (atr_now / c * 100.0) if (math.isfinite(atr_now) and c > 0.0) else math.nan

        self._prev_close = c
        self._atr_prev = atr_now
        self._vol_prior.append(v)

        return {
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "atr": atr_now,
            "natr_14": natr,
            "dollar_vol_med": dv_med,
            "gap_atr": gap_atr,
            "vol_ratio": vol_ratio,
            "ret_washout": ret_washout,
            "bar_close_pos": bar_close_pos,
        }


class TritonConfluenceV1Algorithm(QCAlgorithm):
    """QuantConnect implementation of Project Trident `confluence_v1` on native official `Resolution.DAILY` bars."""

    def initialize(self) -> None:
        self.set_start_date(*START_DATE)
        self.set_end_date(*END_DATE)
        self.set_cash(INITIAL_CASH)
        # Match Project_Trident's rf = 0% Sharpe/Sortino convention (comment out to use QC's default FOMC rate)
        self.set_risk_free_interest_rate_model(ConstantRiskFreeRateInterestRateModel(0.0))
        self.set_security_initializer(self._init_security)
        self.set_warm_up(timedelta(days=WARMUP_CALENDAR_DAYS))

        self._spy_symbol = self.add_equity("SPY", Resolution.DAILY).symbol
        self.set_benchmark(self._spy_symbol)

        self._bil_symbol = None
        if ENABLE_TBILL_SWEEP:
            self._bil_symbol = self.add_equity(TBILL_TICKER, Resolution.DAILY).symbol

        self._stock_tickers: List[str] = []
        self._ticker_to_symbol: Dict[str, object] = {}
        self._stock_to_sector: Dict[str, str] = {}

        for sector_etf, members in SECTOR_MEMBERS.items():
            for ticker in members:
                sym = self.add_equity(ticker, Resolution.DAILY).symbol
                self._stock_tickers.append(ticker)
                self._ticker_to_symbol[ticker] = sym
                self._stock_to_sector[ticker] = sector_etf

        self._states: Dict[str, DailyConfluenceState] = {
            t: DailyConfluenceState(t) for t in self._stock_tickers
        }
        self._spy_closes: deque = deque(maxlen=MKT_STRESS_DAYS + 1)

        self._cur_sess_date: Optional[date] = None
        self._session_idx = -1
        self._year_end_eq: Dict[int, float] = {}
        self._daily_eq: List[float] = []

        self._pending_entry_by_symbol: Dict[object, PendingEntry] = {}
        self._open_positions: Dict[object, ActivePosition] = {}
        self._traded_symbols: set = set()
        self._stats = {
            "gap_pead_cands": 0, "panic_hammer_cands": 0,
            "cap_blocked": 0, "entries": 0, "gap_pead_entries": 0, "panic_hammer_entries": 0,
            "tp": 0, "sl": 0, "vertical": 0, "wins": 0, "losses": 0, "days_finalized": 0,
        }

    def _init_security(self, security: Security) -> None:
        if security.type != SecurityType.EQUITY:
            return
        security.set_data_normalization_mode(DataNormalizationMode.ADJUSTED)
        security.set_fee_model(ConstantFeeModel(0.0, "USD"))
        # Transient margin headroom when BIL sells and stock MOOs execute in the same opening auction;
        # our own order sizer strictly enforces MAX_GROSS_LEVERAGE = 2.0x on stocks and <= 1.0x unlevered BIL.
        security.set_leverage(4.0)
        if security.symbol.value == TBILL_TICKER:
            security.set_slippage_model(ConstantSlippageModel(0.0))
        else:
            security.set_slippage_model(ConstantSlippageModel(COST_BPS_PER_SIDE / 1e4))

    def on_data(self, slice: Slice) -> None:
        if len(slice.bars) == 0:
            return

        today = self.time.date()
        if self._cur_sess_date is not None and today == self._cur_sess_date:
            return
        self._cur_sess_date = today
        self._session_idx += 1

        if not self.is_warming_up:
            self._stats["days_finalized"] += 1
            cur_eq = float(self.portfolio.total_portfolio_value)
            self._year_end_eq[today.year] = cur_eq
            self._daily_eq.append(cur_eq)

        # 1. Manage existing open positions at today's close (after LEAN has resolved Day 2..20 TP/SL orders)
        if not self.is_warming_up:
            for sym, pos in list(self._open_positions.items()):
                if pos.closing or pos.exiting_next_open:
                    continue
                if not self.portfolio[sym].invested:
                    self._cancel_ticket(pos.tp_ticket)
                    self._cancel_ticket(pos.sl_ticket)
                    self._open_positions.pop(sym, None)
                    continue
                qty = int(self.portfolio[sym].quantity)
                if qty <= 0:
                    self._open_positions.pop(sym, None)
                    continue

                elapsed = self._session_idx - pos.entry_session_idx
                bar = slice.bars[sym] if sym in slice.bars else None

                # Day-1 barrier check: MOO filled at today's open so TP/SL tickets activate tomorrow;
                # if today's bar itself already breached SL or TP, queue exit at tomorrow's open.
                if elapsed == 0 and bar is not None:
                    if float(bar.low) <= pos.sl_price:
                        self._queue_next_open_exit(pos, qty, tag="SL")
                        continue
                    if float(bar.high) >= pos.tp_price:
                        self._queue_next_open_exit(pos, qty, tag="TP")
                        continue

                # Day-20 vertical barrier: 20th session just closed without hitting TP or SL -> exit next open
                if elapsed >= VERTICAL_SESSIONS - 1:
                    self._queue_next_open_exit(pos, qty, tag="Vertical")

        # 2. Update SPY 5-day stress return from official daily bar
        mkt_ret_stress = math.nan
        if self._spy_symbol in slice.bars:
            spy_c = float(slice.bars[self._spy_symbol].close)
            if spy_c > 0.0:
                self._spy_closes.append(spy_c)
                if len(self._spy_closes) == MKT_STRESS_DAYS + 1 and self._spy_closes[0] > 0.0:
                    mkt_ret_stress = self._spy_closes[-1] / self._spy_closes[0] - 1.0

        # 3. Update all 85 stocks' daily indicators & collect confluence candidates
        day_candidates: List[Tuple[float, int, str, str, float, float]] = []
        for ticker in self._stock_tickers:
            sym = self._ticker_to_symbol[ticker]
            if sym not in slice.bars:
                continue
            bar = slice.bars[sym]
            row = self._states[ticker].update(
                float(bar.open), float(bar.high), float(bar.low), float(bar.close), float(bar.volume)
            )
            if self.is_warming_up:
                continue

            atr = row["atr"]
            natr = row["natr_14"]
            dv = row["dollar_vol_med"]
            c, o = row["close"], row["open"]
            if (not math.isfinite(atr) or atr <= 0.0
                    or not math.isfinite(natr) or natr < NATR_MIN or natr > NATR_MAX
                    or not math.isfinite(dv) or dv < MIN_DOLLAR_VOL
                    or c < MIN_PRICE or c <= o):
                continue

            best_for_sym: Optional[Tuple[float, int, str, str, float, float]] = None

            # Sleeve 1: gap_pead
            gap_atr, vr = row["gap_atr"], row["vol_ratio"]
            if math.isfinite(gap_atr) and math.isfinite(vr) and gap_atr >= GAP_ATR_MIN and vr >= VOL_SURGE_MIN:
                self._stats["gap_pead_cands"] += 1
                strength = vr / VOL_SURGE_MIN
                best_for_sym = (strength, 0, ticker, "gap_pead", atr, c)

            # Sleeve 2: panic_hammer
            rw, cp = row["ret_washout"], row["bar_close_pos"]
            if (math.isfinite(mkt_ret_stress) and math.isfinite(rw) and math.isfinite(cp)
                    and mkt_ret_stress <= MKT_STRESS_DROP and rw <= WASHOUT_DROP and cp >= HAMMER_CLOSE_POS_MIN):
                self._stats["panic_hammer_cands"] += 1
                strength = rw / WASHOUT_DROP
                cand = (strength, 1, ticker, "panic_hammer", atr, c)
                if best_for_sym is None or strength > best_for_sym[0]:
                    best_for_sym = cand

            if best_for_sym is not None:
                day_candidates.append(best_for_sym)

        if self.is_warming_up:
            return

        # 4. Rank candidates, enforce global caps & 2.0x gross leverage, submit MOO entries
        carrying = [p for p in self._open_positions.values() if not p.exiting_next_open and not p.closing]
        open_count = len(carrying)
        sector_counts: Dict[str, int] = {}
        gross_now = 0.0
        for p in carrying:
            sector_counts[p.sector] = sector_counts.get(p.sector, 0) + 1
            gross_now += abs(p.qty) * float(self.securities[p.symbol].price)

        equity = float(self.portfolio.total_portfolio_value)
        if equity <= 0.0:
            return

        new_moo_orders: List[Tuple[PendingEntry, int]] = []
        if day_candidates:
            day_candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
            for strength, _, ticker, sleeve, atr, close_px in day_candidates:
                sym = self._ticker_to_symbol[ticker]
                sector = self._stock_to_sector[ticker]

                # Skip if already open, pending exit tomorrow, or pending entry tomorrow
                if sym in self._open_positions or sym in self._pending_entry_by_symbol or self.portfolio[sym].invested:
                    continue

                if open_count >= MAX_CONCURRENT_POSITIONS or sector_counts.get(sector, 0) >= MAX_PER_SECTOR:
                    self._stats["cap_blocked"] += 1
                    continue

                stop_dist = SL_ATR_MULT * atr
                shares_f = (equity * RISK_PCT) / stop_dist
                want_notional = shares_f * close_px
                room = MAX_GROSS_LEVERAGE * equity - gross_now
                if want_notional > room:
                    scale = max(0.0, room / want_notional) if want_notional > 0.0 else 0.0
                    shares_f *= scale
                qty = int(shares_f)
                if qty <= 0:
                    continue

                est_notional = qty * close_px
                pe = PendingEntry(
                    symbol=sym, ticker=ticker, sector=sector, sleeve=sleeve, atr=atr,
                    signal_strength=strength, entry_session_idx=self._session_idx + 1,
                    est_notional=est_notional,
                )
                new_moo_orders.append((pe, qty))
                open_count += 1
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
                gross_now += est_notional

        # 5. Rebalance BIL T-bill sweep via MOO (sell before stock buys, or park newly freed cash)
        if ENABLE_TBILL_SWEEP and self._bil_symbol is not None:
            bil_px = float(self.securities[self._bil_symbol].price)
            if bil_px > 0.0:
                target_bil_val = max(0.0, (equity - gross_now) * (1.0 - TBILL_CASH_BUFFER_FRAC))
                cur_bil_qty = int(self.portfolio[self._bil_symbol].quantity)
                target_bil_qty = int(target_bil_val / bil_px)
                delta = target_bil_qty - cur_bil_qty
                if abs(delta) * bil_px >= TBILL_MIN_REBALANCE_USD:
                    self.market_on_open_order(self._bil_symbol, delta, tag="BIL_SWEEP")

        # 6. Submit tomorrow's MOO stock entries
        for pe, qty in new_moo_orders:
            self._pending_entry_by_symbol[pe.symbol] = pe
            ticket = self.market_on_open_order(pe.symbol, qty, tag=f"{pe.sleeve} s={pe.signal_strength:.2f}")
            if ticket.status == OrderStatus.INVALID:
                self._pending_entry_by_symbol.pop(pe.symbol, None)
                continue
            self._traded_symbols.add(pe.ticker)
            self._stats["entries"] += 1
            self._stats[f"{pe.sleeve}_entries"] += 1

    def _queue_next_open_exit(self, pos: ActivePosition, qty: int, tag: str) -> None:
        pos.exiting_next_open = True
        self._cancel_ticket(pos.tp_ticket)
        self._cancel_ticket(pos.sl_ticket)
        pos.exit_ticket = self.market_on_open_order(pos.symbol, -qty, tag=tag)

    def on_order_event(self, order_event: OrderEvent) -> None:
        oid = order_event.order_id
        sym = order_event.symbol
        if self._bil_symbol is not None and sym == self._bil_symbol:
            return

        if order_event.status in (OrderStatus.CANCELED, OrderStatus.INVALID):
            if sym not in self._open_positions:
                self._pending_entry_by_symbol.pop(sym, None)
            return
        if order_event.status != OrderStatus.FILLED:
            return

        # Entry fill (buy) -> register position and place OCO Stop-Loss (-2 ATR) + Take-Profit (+3 ATR)
        if order_event.fill_quantity > 0:
            pe = self._pending_entry_by_symbol.pop(sym, None)
            if pe is None:
                return
            fill_px = float(order_event.fill_price)
            fill_qty = int(order_event.fill_quantity)
            tp_px = round(fill_px + TP_ATR_MULT * pe.atr, 2)
            sl_px = round(fill_px - SL_ATR_MULT * pe.atr, 2)
            pos = ActivePosition(
                symbol=sym, ticker=pe.ticker, sector=pe.sector, sleeve=pe.sleeve,
                qty=fill_qty, entry_price=fill_px, atr=pe.atr,
                tp_price=tp_px, sl_price=sl_px, entry_session_idx=pe.entry_session_idx,
            )
            self._open_positions[sym] = pos
            pos.sl_ticket = self.stop_market_order(sym, -fill_qty, sl_px, tag="SL")
            if not pos.closing and sym in self._open_positions:
                pos.tp_ticket = self.limit_order(sym, -fill_qty, tp_px, tag="TP")
            return

        # Exit fill (sell) -> cancel sibling ticket and record outcome
        pos = self._open_positions.get(sym)
        if pos is None:
            return
        fill_px = float(order_event.fill_price)
        order = self.transactions.get_order_by_id(oid) if hasattr(self, "transactions") else None
        tag = getattr(order, "tag", "") or ""
        is_tp = (tag == "TP") or (pos.tp_ticket is not None and oid == pos.tp_ticket.order_id)
        is_sl = (tag == "SL") or (pos.sl_ticket is not None and oid == pos.sl_ticket.order_id)
        is_vert = (tag == "Vertical") or (pos.exit_ticket is not None and oid == pos.exit_ticket.order_id and tag == "Vertical")

        if not pos.closing:
            pos.closing = True
            if fill_px > pos.entry_price:
                self._stats["wins"] += 1
            else:
                self._stats["losses"] += 1
            if is_tp:
                self._stats["tp"] += 1
            elif is_sl:
                self._stats["sl"] += 1
            elif is_vert:
                self._stats["vertical"] += 1

        self._cancel_ticket(pos.tp_ticket)
        self._cancel_ticket(pos.sl_ticket)
        self._cancel_ticket(pos.exit_ticket)
        self._open_positions.pop(sym, None)

    def _cancel_ticket(self, ticket) -> None:
        if ticket is None:
            return
        if ticket.status not in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.INVALID):
            ticket.cancel()

    def on_end_of_algorithm(self) -> None:
        n_closed = self._stats["wins"] + self._stats["losses"]
        wr = (100.0 * self._stats["wins"] / n_closed) if n_closed > 0 else 0.0
        eq = float(self.portfolio.total_portfolio_value)
        ret_pct = (eq / INITIAL_CASH - 1.0) * 100.0
        sharpe_rf0 = 0.0
        max_dd = 0.0
        if len(self._daily_eq) > 2:
            arr = np.asarray(self._daily_eq, dtype=float)
            rets = np.diff(arr) / arr[:-1]
            sd = float(np.std(rets, ddof=1))
            if sd > 0.0:
                sharpe_rf0 = float(np.mean(rets) / sd * math.sqrt(252.0))
            peak = np.maximum.accumulate(arr)
            max_dd = float(((arr - peak) / peak).min() * 100.0)
        yr_str = " | ".join(f"{y}:${v/1000:.1f}k" for y, v in sorted(self._year_end_eq.items()))
        self.debug(
            f"CONFLUENCE_V1 SUMMARY | days={self._stats['days_finalized']} | "
            f"cands(gap={self._stats['gap_pead_cands']}, panic={self._stats['panic_hammer_cands']}) | "
            f"cap_blocked={self._stats['cap_blocked']} | "
            f"entries={self._stats['entries']} (gap={self._stats['gap_pead_entries']}, "
            f"panic={self._stats['panic_hammer_entries']}, syms={len(self._traded_symbols)}/85) | "
            f"exits(tp={self._stats['tp']}, sl={self._stats['sl']}, vert={self._stats['vertical']}) | "
            f"win_rate={wr:.1f}% ({self._stats['wins']}W/{self._stats['losses']}L) | "
            f"sharpe_rf0={sharpe_rf0:.2f} | max_dd={max_dd:.2f}% | "
            f"equity=${eq:,.2f} ({ret_pct:+.2f}%)"
        )
        self.debug(f"YEARLY EQUITY | {yr_str}")
