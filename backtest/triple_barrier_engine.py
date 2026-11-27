"""
Project Trident - Phase 1 triple-barrier engine.

Each candidate is entered at the OPEN of its entry bar (1H RTH path, or the 1D session path for the
multi-month Sleeve 2 horizons) and raced against:

    stop loss (`sl_mode`)
        "atr"    (default)  entry -/+ 1.25 * ATR
        "pct"               entry -/+ sl_pct * entry
        "wider"             the wider of the two (multi-month holds: daily ATR alone is too tight)
        optional trailing stop (`trail_atr_mult` or `trail_pct`): the stop ratchets behind the best
        price of the bars already completed, never loosens; an exit on a ratcheted stop is "trail"
    take profit (`tp_mode`)
        "fixed_atr"         entry +/- 2.0 * ATR
        "retracement_50"    50% of the swing move still to recover: 0.5 * (swing_high_20 - entry) for longs,
                            0.5 * (entry - swing_low_20) for shorts, floored at 0.75 * ATR
        "hybrid"            min(2.0 * ATR, max(0.75 * ATR, 0.5 * swing move))
        "peak_recovery_50"  50% of the way from entry back to the long-term peak:
                            tp_retrace_frac * (lt_swing_peak - entry), floored at
                            max(tp_floor_atr * ATR, tp_floor_pct * entry). Long side only.
    vertical barrier        `vertical_days` trading sessions after entry, same intraday slot

R is always (exit - entry) * direction / INITIAL stop distance, so R, PF and lift vs. the random
baseline stay comparable across TP modes (the baseline uses the same TP rule from its own swing levels).

Fill rules (conservative by default):
    * a bar that OPENS beyond a barrier fills at the open (gap-through, can be worse than -1R)
    * a bar whose range touches both barriers is resolved by `tie_break`:
        "stop_first"   (default)  book the stop
        "target_first"            book the target
        "nearest_open"            whichever barrier is closer to the bar's open is assumed first
    * vertical exits fill at the close of the last bar inside the window
    * an event whose window runs past the end of the data without touching a barrier is "censored"
      and excluded from statistics

Every candidate is labelled independently (good for ML training). The `taken` flag marks the
non-overlapping subset a single-position-per-symbol trader could actually have held.

`BarrierPosition.update()` is the same per-bar exit logic the backtest uses, packaged for a live
or QuantConnect OnData loop.

Version 2 additions (all default OFF, so every v1 geometry labels byte-identically):
    gap_exit_atr      squeeze / gap circuit breaker: a bar that OPENS at least this many ATR beyond the previous
                      bar's close AGAINST the position (a gap up for a short) closes it at that open ("gap")
    time_stop_bars    time stop: at the close of the N-th bar (entry bar = 1), a position whose open profit is
    time_stop_min_R   below time_stop_min_R (in initial-risk units) is closed at that close ("time")
    Both run through the shared _ExitBook state machine, so backtest and BarrierPosition.update() cannot drift.
    PairedPosition    a primary BarrierPosition plus a notional hedge leg (e.g. long stock / short sector ETF):
                      the hedge opens at the primary's entry open and is covered market-on-close on the session the
                      primary exits. build_pair_hedges() is its vectorised backtest twin.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from features.divergence_scanner import RTH_OPEN_MINUTE, TZ_ET, session_and_slot

RTH_CLOSE_MINUTE = 16 * 60

logger = logging.getLogger(__name__)

SLOT_STRIDE = 100  # key = session_index * SLOT_STRIDE + slot


@dataclass
class BarrierParams:
    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.25
    vertical_days: int = 5
    tie_break: str = "stop_first"
    tp_mode: str = "fixed_atr"
    tp_retrace_frac: float = 0.5     # share of the swing move targeted in retracement modes
    tp_floor_atr: float = 0.75       # minimum TP distance in retracement modes (ATR)
    tp_floor_pct: Optional[float] = None    # additional TP floor as a fraction of the entry price (None = off)
    sl_mode: str = "atr"                    # atr | pct | wider (see module docstring)
    sl_pct: Optional[float] = None          # stop distance as a fraction of the entry price (pct / wider)
    trail_atr_mult: Optional[float] = None  # trailing stop: best price -/+ this many ATR (None = off)
    trail_pct: Optional[float] = None       # trailing stop: this fraction off the best price (None = off)
    # --- extended exits (swing v2). Both default off: with neither set the legacy loop runs untouched. ---
    # tp_milestones: ((atr_mult, fraction), ...) ascending. Each milestone books `fraction` of the ORIGINAL size
    # at entry +/- atr_mult * ATR. Fractions sum to <= 1; any remainder is a runner with no target (it leaves
    # on the stop / trailing stop / vertical barrier). When set, tp_mode / tp_atr_mult are not used.
    tp_milestones: Optional[Tuple[Tuple[float, float], ...]] = None
    milestone_stop: str = "breakeven"       # stop step after milestone fills, applied from the NEXT bar:
                                            # none | breakeven (entry after the 1st fill) |
                                            # ladder (entry after the 1st, then the previous milestone price)
    trail_arm_atr: Optional[float] = None   # armed trailing stop: the ratchet starts only once the best price of
                                            # the completed bars is >= this many ATR in favour (None = from bar 0)
    # --- v2 short-side protections (default off) ---
    gap_exit_atr: Optional[float] = None    # exit at the open of a bar gapping >= this many ATR against the position
                                            # vs the previous bar's close (squeeze circuit breaker), reason "gap"
    time_stop_bars: Optional[int] = None    # at the close of this bar (entry bar = 1) ...
    time_stop_min_R: float = 0.0            # ... exit if open profit < this many R, reason "time"

    def __post_init__(self) -> None:
        if self.tp_milestones is not None:
            ms = tuple((float(a), float(f)) for a, f in self.tp_milestones)
            if not ms:
                raise ValueError("tp_milestones must be None or non-empty")
            if any(a <= 0 or not 0 < f <= 1 for a, f in ms):
                raise ValueError("tp_milestones need atr_mult > 0 and fraction in (0, 1]")
            if any(ms[k + 1][0] <= ms[k][0] for k in range(len(ms) - 1)):
                raise ValueError("tp_milestones must be strictly ascending in atr_mult")
            if sum(f for _, f in ms) > 1.0 + 1e-9:
                raise ValueError("tp_milestones fractions must sum to <= 1")
            self.tp_milestones = ms
        if self.milestone_stop not in MILESTONE_STOPS:
            raise ValueError(f"milestone_stop must be one of {MILESTONE_STOPS}")
        if self.trail_arm_atr is not None:
            if self.trail_arm_atr <= 0:
                raise ValueError("trail_arm_atr must be > 0")
            if self.trail_atr_mult is None and self.trail_pct is None:
                raise ValueError("trail_arm_atr needs trail_atr_mult or trail_pct")
        if self.tie_break not in ("stop_first", "target_first", "nearest_open"):
            raise ValueError("tie_break must be stop_first | target_first | nearest_open")
        if self.tp_mode not in TP_MODES:
            raise ValueError(f"tp_mode must be one of {TP_MODES}")
        if self.tp_atr_mult <= 0 or self.sl_atr_mult <= 0 or self.vertical_days < 1:
            raise ValueError("barrier multipliers must be > 0 and vertical_days >= 1")
        if not 0 < self.tp_retrace_frac <= 1 or self.tp_floor_atr <= 0:
            raise ValueError("tp_retrace_frac must be in (0, 1] and tp_floor_atr > 0")
        if self.tp_floor_pct is not None and self.tp_floor_pct <= 0:
            raise ValueError("tp_floor_pct must be > 0 or None")
        if self.sl_mode not in SL_MODES:
            raise ValueError(f"sl_mode must be one of {SL_MODES}")
        if self.sl_mode != "atr" and not (self.sl_pct is not None and 0 < self.sl_pct < 1):
            raise ValueError(f"sl_mode={self.sl_mode} needs sl_pct in (0, 1)")
        if self.trail_atr_mult is not None and self.trail_pct is not None:
            raise ValueError("set trail_atr_mult or trail_pct, not both")
        if (self.trail_atr_mult is not None and self.trail_atr_mult <= 0) or (
                self.trail_pct is not None and not 0 < self.trail_pct < 1):
            raise ValueError("trail_atr_mult must be > 0 and trail_pct in (0, 1)")
        if self.gap_exit_atr is not None and self.gap_exit_atr <= 0:
            raise ValueError("gap_exit_atr must be > 0 or None")
        if self.time_stop_bars is not None and self.time_stop_bars < 1:
            raise ValueError("time_stop_bars must be >= 1 or None")

    @property
    def trailing(self) -> bool:
        return self.trail_atr_mult is not None or self.trail_pct is not None

    @property
    def extended(self) -> bool:
        """True when milestone partials, an armed trailing stop or a v2 protection (gap circuit breaker, time stop)
        is on: those run on the shared _ExitBook path."""
        return (self.tp_milestones is not None or self.trail_arm_atr is not None
                or self.gap_exit_atr is not None or self.time_stop_bars is not None)

    @property
    def runner_fraction(self) -> float:
        if self.tp_milestones is None:
            return 0.0
        return max(0.0, 1.0 - sum(f for _, f in self.tp_milestones))


TP_MODES = ("fixed_atr", "retracement_50", "hybrid", "peak_recovery_50")
SL_MODES = ("atr", "pct", "wider")
MILESTONE_STOPS = ("none", "breakeven", "ladder")
LABELLED_EXITS = ("tp", "sl", "vertical", "trail", "gap", "time")   # completed outcomes ("censored" / "no_path" are not)


@dataclass
class PortfolioParams:
    """Portfolio-level caps applied on top of the per-symbol non-overlap rule (None = no cap)."""
    max_concurrent_positions: Optional[int] = None
    max_per_sector: Optional[int] = None
    max_new_per_sector_per_bar: Optional[int] = None   # v2: at most this many NEW entries per sector bucket per
                                                       # entry bar (crowding_cap SEC_bar1 = 1); None = off
    sector_col: str = "cap_group"            # events column holding the sector bucket
    priority_col: Optional[str] = None       # same-bar entries are ranked by this column, then by symbol
    priority_ascending: bool = True

    def __post_init__(self) -> None:
        for name in ("max_concurrent_positions", "max_per_sector", "max_new_per_sector_per_bar"):
            v = getattr(self, name)
            if v is not None and v < 1:
                raise ValueError(f"{name} must be >= 1 or None")

    @property
    def active(self) -> bool:
        return (self.max_concurrent_positions is not None or self.max_per_sector is not None
                or self.max_new_per_sector_per_bar is not None)


@dataclass
class CostParams:
    cost_bps_per_side: float = 5.0  # commissions + fees + slippage, all-in
    exit_cost_on_fill: bool = False  # False (legacy): both sides charged on the entry notional.
                                     # True: the exit side is charged on each fill's own notional (exact for partials)

    @property
    def round_trip(self) -> float:
        return 2.0 * self.cost_bps_per_side / 1e4

    @property
    def per_side(self) -> float:
        return self.cost_bps_per_side / 1e4

    def cost_ret(self, entry: float, legs) -> float:
        """Round-trip cost as a fraction of the entry notional; legs = [(price, fraction of original size), ...]."""
        if not self.exit_cost_on_fill:
            return self.round_trip      # entry side on the full size + exit sides summing to the full size
        return self.per_side * (1.0 + sum(f * p for p, f in legs) / entry)


# --------------------------------------------------------------------------------------
# Scalar barrier logic (shared by backtest and live / QC)
# --------------------------------------------------------------------------------------
def tp_distance(entry_price: float, atr: float, direction: int, bp: BarrierParams,
                swing_ref: Optional[float] = None) -> float:
    """Take-profit distance in price units.

    swing_ref = swing_high_20 for longs, swing_low_20 for shorts (known at the signal bar's close);
    in "peak_recovery_50" it is lt_swing_peak (longs only - a short has no peak to recover to and
    gets the floor). A missing swing level falls back to the floor in the retracement modes.
    """
    fixed = bp.tp_atr_mult * atr
    if bp.tp_mode == "fixed_atr":
        return fixed
    move = 0.0
    if swing_ref is not None and np.isfinite(swing_ref):
        move = (swing_ref - entry_price) if direction > 0 else (entry_price - swing_ref)
    floor = bp.tp_floor_atr * atr
    if bp.tp_floor_pct is not None:
        floor = max(floor, bp.tp_floor_pct * entry_price)
    retr = max(floor, bp.tp_retrace_frac * move)
    return min(fixed, retr) if bp.tp_mode == "hybrid" else retr


def swing_ref_column(tp_mode: str, direction: int) -> Optional[str]:
    """Events column that feeds tp_distance's swing_ref (None = the mode needs no level)."""
    if tp_mode == "fixed_atr":
        return None
    if tp_mode == "peak_recovery_50":
        return "lt_swing_peak" if direction > 0 else None
    return "swing_high_20" if direction > 0 else "swing_low_20"


def stop_distance(entry_price: float, atr: float, bp: BarrierParams) -> float:
    """INITIAL stop distance in price units; also the unit of R."""
    if bp.sl_mode == "atr":
        return bp.sl_atr_mult * atr
    pct = bp.sl_pct * entry_price
    return pct if bp.sl_mode == "pct" else max(bp.sl_atr_mult * atr, pct)


def ratchet_stop(direction: int, sl: float, extreme: float, atr: float, bp: BarrierParams) -> float:
    """Trailing stop for the NEXT bar given the best price of the bars completed so far (never loosens)."""
    if bp.trail_atr_mult is not None:
        level = extreme - direction * bp.trail_atr_mult * atr
    elif bp.trail_pct is not None:
        level = extreme * (1.0 - direction * bp.trail_pct)
    else:
        return sl
    return max(sl, level) if direction > 0 else min(sl, level)


def compute_barriers(entry_price: float, atr: float, direction: int, bp: BarrierParams,
                     swing_ref: Optional[float] = None) -> Tuple[float, float]:
    """Return (take_profit, initial stop_loss) prices."""
    tp_d = tp_distance(entry_price, atr, direction, bp, swing_ref)
    sl_d = stop_distance(entry_price, atr, bp)
    if direction > 0:
        return entry_price + tp_d, entry_price - sl_d
    return entry_price - tp_d, entry_price + sl_d


def resolve_bar(direction: int, tp: float, sl: float, o: float, h: float, l: float,
                tie_break: str = "stop_first") -> Optional[Tuple[str, float]]:
    """Check one bar against the horizontal barriers. Returns (reason, fill_price) or None."""
    if direction > 0:
        if o <= sl:
            return "sl", o
        if o >= tp:
            return "tp", o
        hit_sl, hit_tp = l <= sl, h >= tp
    else:
        if o >= sl:
            return "sl", o
        if o <= tp:
            return "tp", o
        hit_sl, hit_tp = h >= sl, l <= tp
    if hit_sl and hit_tp:
        if tie_break == "target_first":
            return "tp", tp
        if tie_break == "nearest_open" and abs(tp - o) < abs(o - sl):
            return "tp", tp
        return "sl", sl
    if hit_sl:
        return "sl", sl
    if hit_tp:
        return "tp", tp
    return None


class _ExitBook:
    """Extended exit state machine (milestone partials, stop steps, armed trailing stop).

    One instance per position; step() is called once per completed bar, in order, starting with the entry bar.
    Shared verbatim by the backtest (_evaluate_one) and the live manager (BarrierPosition), so the two cannot
    drift. Intra-bar rules, all conservative:
      * a bar that OPENS beyond the stop closes everything left at the open (gap-through);
      * a bar that OPENS beyond one or more pending milestones books them at the open (gap in favour);
      * stop and a milestone both inside the bar's range -> `tie_break` (stop_first books the stop for the whole
        remainder and no milestone; target_first books the milestones first, then the remainder at the stop;
        nearest_open picks by distance from the open);
      * stop steps (breakeven / ladder) and the trailing ratchet use COMPLETED bars only: a fill or a new best
        price on bar i moves the stop for bar i + 1.
    """

    __slots__ = ("d", "entry", "atr", "bp", "sl", "sl_initial", "m_px", "m_frac", "next_m", "remaining",
                 "best", "armed", "legs", "prev_close", "risk")

    def __init__(self, direction: int, entry: float, atr: float, bp: BarrierParams, sl: float, tp: float) -> None:
        self.d, self.entry, self.atr, self.bp = direction, entry, atr, bp
        self.sl = self.sl_initial = sl
        if bp.tp_milestones is not None:
            self.m_px = [entry + direction * a * atr for a, _ in bp.tp_milestones]
            self.m_frac = [f for _, f in bp.tp_milestones]
        else:                       # armed trailing stop only: the tp_mode target is one full-size "milestone"
            self.m_px, self.m_frac = [tp], [1.0]
        self.next_m = 0
        self.remaining = 1.0
        self.best = entry
        self.armed = bp.trail_arm_atr is None
        self.legs: List[Tuple[str, float, float, int]] = []   # (reason, price, fraction of original size, bar no.)
        self.prev_close: Optional[float] = None    # close of the last completed bar (gap circuit breaker reference)
        self.risk = abs(entry - sl)                # initial stop distance = 1R (time stop)

    @property
    def is_open(self) -> bool:
        return self.remaining > 1e-12

    def _stop_reason(self) -> str:
        return "sl" if self.sl == self.sl_initial else "trail"

    def _book(self, reason: str, price: float, frac: float, bar: int) -> None:
        frac = min(frac, self.remaining)
        if frac <= 0:
            return
        self.legs.append((reason, float(price), float(frac), bar))
        self.remaining -= frac
        if self.remaining < 1e-12:
            self.remaining = 0.0

    def _book_milestone(self, price: float, bar: int) -> None:
        k = self.next_m
        last = k == len(self.m_px) - 1 and self.bp.runner_fraction <= 1e-12
        self._book("tp" if last else f"tp{k + 1}", price, self.m_frac[k], bar)
        self.next_m += 1

    def close_rest(self, reason: str, price: float, bar: int) -> None:
        self._book(reason, price, self.remaining, bar)

    def step(self, o: float, h: float, l: float, bar: int) -> None:
        """Process one completed bar (horizontal barriers only; the caller handles the vertical barrier)."""
        d = self.d
        if d * (o - self.sl) <= 0:                         # gap through the stop
            self.close_rest(self._stop_reason(), o, bar)
            return
        ga = self.bp.gap_exit_atr
        if ga is not None and self.prev_close is not None and d * (self.prev_close - o) >= ga * self.atr:
            self.close_rest("gap", o, bar)                 # v2 squeeze circuit breaker: adverse gap vs prior close
            return
        while self.next_m < len(self.m_px) and d * (o - self.m_px[self.next_m]) >= 0:
            self._book_milestone(o, bar)                   # gap through one or more milestones
        if not self.is_open:
            return
        extreme_adv = l if d > 0 else h                    # adverse extreme of the bar
        extreme_fav = h if d > 0 else l
        hit_sl = d * (extreme_adv - self.sl) <= 0
        pend = self.next_m < len(self.m_px) and d * (extreme_fav - self.m_px[self.next_m]) >= 0
        if hit_sl and pend:
            tb = self.bp.tie_break
            if tb == "nearest_open" and abs(self.m_px[self.next_m] - o) < abs(o - self.sl):
                tb = "target_first"
            if tb == "target_first":
                while self.next_m < len(self.m_px) and d * (extreme_fav - self.m_px[self.next_m]) >= 0 and self.is_open:
                    self._book_milestone(self.m_px[self.next_m], bar)
            if self.is_open:
                self.close_rest(self._stop_reason(), self.sl, bar)
            return
        if hit_sl:
            self.close_rest(self._stop_reason(), self.sl, bar)
            return
        while pend and self.is_open:
            self._book_milestone(self.m_px[self.next_m], bar)
            pend = self.next_m < len(self.m_px) and d * (extreme_fav - self.m_px[self.next_m]) >= 0

    def time_stop_hit(self, c: float, bar: int) -> bool:
        """v2 time stop, checked at the close of bar `bar` (0 = entry bar) while the position is open."""
        n = self.bp.time_stop_bars
        if n is None or bar != n - 1 or not self.is_open or self.risk <= 0:
            return False
        return self.d * (c - self.entry) / self.risk < self.bp.time_stop_min_R

    def after_bar(self, h: float, l: float, c: Optional[float] = None) -> None:
        """Move the stop for the NEXT bar from completed-bar information (never loosens)."""
        d, bp = self.d, self.bp
        if c is not None:
            self.prev_close = float(c)
        filled = self.next_m
        if filled and bp.milestone_stop != "none":
            level = self.entry if (bp.milestone_stop == "breakeven" or filled == 1) else self.m_px[filled - 2]
            self.sl = max(self.sl, level) if d > 0 else min(self.sl, level)
        if bp.trailing:
            self.best = max(self.best, h) if d > 0 else min(self.best, l)
            if not self.armed and d * (self.best - self.entry) >= bp.trail_arm_atr * self.atr:
                self.armed = True
            if self.armed:
                self.sl = ratchet_stop(d, self.sl, self.best, self.atr, bp)

    def final_reason(self) -> str:
        return self.legs[-1][0] if self.legs else ""

    def blended_price(self) -> float:
        tot = sum(f for _, _, f, _ in self.legs)
        return sum(p * f for _, p, f, _ in self.legs) / tot if tot > 0 else float("nan")


def _final_label_reason(reason: str) -> str:
    """Milestone legs 'tp1', 'tp2', ... only ever appear as partials; the final leg is tp | sl | trail | vertical."""
    return "tp" if reason.startswith("tp") else reason


@dataclass
class BarrierPosition:
    """Live/QC position manager: call update() on every completed bar after the fill.

    Legacy params: update() returns (reason, fill) once, when the position is closed.
    Extended params (tp_milestones / trail_arm_atr): partial fills are appended to `fills` as
    (reason, price, fraction of the original size) as they happen - read `last_fills` after every update() -
    and update() returns (final reason, final leg price) when nothing is left; `blended_exit_price` is the
    size-weighted exit over all legs (what _evaluate_one reports as exit_price).
    """

    symbol: str
    direction: int
    entry_price: float
    atr: float
    bars_until_vertical: int
    params: BarrierParams = field(default_factory=BarrierParams)
    swing_ref: Optional[float] = None   # level named by swing_ref_column(tp_mode, direction) at signal time
    tp: float = field(init=False)
    sl: float = field(init=False)       # stop in force for the next bar (ratchets when trailing is on)
    sl_initial: float = field(init=False)
    best_price: float = field(init=False)
    bars_seen: int = field(init=False, default=0)
    fills: List[Tuple[str, float, float]] = field(init=False, default_factory=list)
    last_fills: List[Tuple[str, float, float]] = field(init=False, default_factory=list)
    _book: Optional[_ExitBook] = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.tp, self.sl = compute_barriers(self.entry_price, self.atr, self.direction, self.params, self.swing_ref)
        self.sl_initial = self.sl
        self.best_price = self.entry_price
        if self.params.extended:
            self._book = _ExitBook(self.direction, self.entry_price, self.atr, self.params, self.sl, self.tp)
            if self.params.tp_milestones is not None:
                self.tp = self._book.m_px[-1] if self.params.runner_fraction <= 1e-12 else float("nan")

    @property
    def remaining(self) -> float:
        return self._book.remaining if self._book is not None else (1.0 if not self.fills else 0.0)

    @property
    def blended_exit_price(self) -> float:
        tot = sum(f for _, _, f in self.fills)
        return sum(p * f for _, p, f in self.fills) / tot if tot > 0 else float("nan")

    def _update_extended(self, o: float, h: float, l: float, c: float) -> Optional[Tuple[str, float]]:
        book = self._book
        n_before = len(book.legs)
        bar = self.bars_seen - 1
        book.step(o, h, l, bar)
        if book.is_open and book.time_stop_hit(c, bar):
            book.close_rest("time", c, bar)
        if book.is_open and self.bars_seen >= self.bars_until_vertical:
            book.close_rest("vertical", c, bar)
        if book.is_open:
            book.after_bar(h, l, c)
        new = [(r, p, f) for r, p, f, _ in book.legs[n_before:]]
        self.last_fills = new
        self.fills.extend(new)
        self.sl, self.best_price = book.sl, book.best
        if not book.is_open:
            return _final_label_reason(book.final_reason()), book.legs[-1][1]
        return None

    def update(self, o: float, h: float, l: float, c: float) -> Optional[Tuple[str, float]]:
        self.bars_seen += 1
        if self._book is not None:
            return self._update_extended(o, h, l, c)
        hit = resolve_bar(self.direction, self.tp, self.sl, o, h, l, self.params.tie_break)
        if hit is not None:
            if hit[0] == "sl" and self.sl != self.sl_initial:
                return "trail", hit[1]
            return hit
        if self.bars_seen >= self.bars_until_vertical:
            return "vertical", c
        if self.params.trailing:
            self.best_price = max(self.best_price, h) if self.direction > 0 else min(self.best_price, l)
            self.sl = ratchet_stop(self.direction, self.sl, self.best_price, self.atr, self.params)
        return None


# --------------------------------------------------------------------------------------
# Path preparation
# --------------------------------------------------------------------------------------
@dataclass
class PricePath:
    ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    sessions: pd.DatetimeIndex     # unique session dates in order
    session_idx: np.ndarray
    slot: np.ndarray
    key: np.ndarray
    index_by_key: Dict[int, int]


def daily_bar_open_ts(sessions) -> pd.DatetimeIndex:
    """Session dates -> the 09:30 ET open of each session, in UTC (the timestamp a 1D path bar carries)."""
    idx = pd.DatetimeIndex(pd.to_datetime(sessions))
    if idx.tz is not None:
        idx = idx.tz_convert(TZ_ET).tz_localize(None)
    return (idx.normalize() + pd.Timedelta(minutes=RTH_OPEN_MINUTE)).tz_localize(TZ_ET).tz_convert("UTC")


def daily_bar_close_ts(sessions) -> pd.DatetimeIndex:
    """Session dates -> 16:00 ET in UTC: when a daily bar (and a signal computed on it) is known."""
    return daily_bar_open_ts(sessions) + pd.Timedelta(minutes=RTH_CLOSE_MINUTE - RTH_OPEN_MINUTE)


def prepare_path(bars: pd.DataFrame, timeframe: str = "1H") -> PricePath:
    """Price path the barriers are raced on.

    "1H"  RTH hourly bars (index = bar start, UTC): 7 slots per session.
    "1D"  session bars (index = session date): one slot per session; each bar is stamped with its
          09:30 ET open in UTC, so entry_ts / exit_ts stay tz-aware and comparable with the 1H path.
    """
    if timeframe not in ("1H", "1D"):
        raise ValueError("path timeframe must be '1H' or '1D'")
    df = bars.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    sess, slot = session_and_slot(df.index, timeframe)
    uniq = pd.DatetimeIndex(pd.unique(sess))
    sidx = uniq.get_indexer(sess).astype(np.int64)
    key = sidx * SLOT_STRIDE + slot
    ts = df.index.to_numpy() if timeframe == "1H" else daily_bar_open_ts(sess).to_numpy()
    return PricePath(
        ts=ts, open=df["open"].to_numpy(float), high=df["high"].to_numpy(float),
        low=df["low"].to_numpy(float), close=df["close"].to_numpy(float), sessions=uniq,
        session_idx=sidx, slot=slot, key=key, index_by_key={int(k): i for i, k in enumerate(key)},
    )


# --------------------------------------------------------------------------------------
# Event evaluation
# --------------------------------------------------------------------------------------
OUTCOME_COLUMNS = [
    "entry_ts", "entry_price", "tp_price", "sl_price", "exit_ts", "exit_price", "exit_reason",
    "bars_held", "sessions_held", "gross_ret", "net_ret", "R", "net_R", "mfe_atr", "mae_atr",
    "tp_dist_atr", "label", "meta_label",
]
EXT_OUTCOME_COLUMNS = ["milestones_hit", "final_exit_price", "exit_legs"]   # extended exits only


def _evaluate_one(path: PricePath, direction: int, entry_session: pd.Timestamp, entry_slot: int,
                  atr: float, bp: BarrierParams, cp: CostParams,
                  swing_ref: Optional[float] = None) -> Optional[dict]:
    s = path.sessions.get_indexer([pd.Timestamp(entry_session)])[0]
    if s < 0:
        return None
    i0 = path.index_by_key.get(int(s * SLOT_STRIDE + entry_slot))
    if i0 is None:
        # entry slot missing (rare data gap) -> next available bar in the same session
        j = int(np.searchsorted(path.key, s * SLOT_STRIDE + entry_slot, side="left"))
        if j >= len(path.key) or path.session_idx[j] != s:
            return None
        i0 = j
    entry = path.open[i0]
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr) or atr <= 0:
        return None
    tp, sl = compute_barriers(entry, atr, direction, bp, swing_ref)
    target_key = (path.session_idx[i0] + bp.vertical_days) * SLOT_STRIDE + path.slot[i0]
    complete = target_key <= path.key[-1]
    i_end = int(np.searchsorted(path.key, target_key, side="left")) - 1
    i_end = min(i_end, len(path.key) - 1)
    if bp.extended:
        return _evaluate_extended(path, direction, i0, i_end, complete, entry, atr, tp, sl, bp, cp)

    reason, fill, i_exit = None, None, i_end
    sl_live, best, trailing = sl, entry, bp.trailing
    for i in range(i0, i_end + 1):
        hit = resolve_bar(direction, tp, sl_live, path.open[i], path.high[i], path.low[i], bp.tie_break)
        if hit is not None:
            reason, fill = hit
            if reason == "sl" and sl_live != sl:
                reason = "trail"
            i_exit = i
            break
        if trailing:      # the ratchet uses completed bars only: bar i's high moves the stop for bar i + 1
            best = max(best, path.high[i]) if direction > 0 else min(best, path.low[i])
            sl_live = ratchet_stop(direction, sl_live, best, atr, bp)
    if reason is None:
        if not complete:
            reason, fill = "censored", path.close[i_end]
        else:
            reason, fill = "vertical", path.close[i_end]

    seg_h = path.high[i0:i_exit + 1]
    seg_l = path.low[i0:i_exit + 1]
    if direction > 0:
        mfe = (seg_h.max() - entry) / atr
        mae = (entry - seg_l.min()) / atr
    else:
        mfe = (entry - seg_l.min()) / atr
        mae = (seg_h.max() - entry) / atr

    gross = direction * (fill / entry - 1.0)
    risk = stop_distance(entry, atr, bp)
    r_mult = direction * (fill - entry) / risk
    cost = cp.cost_ret(entry, [(fill, 1.0)]) if cp.exit_cost_on_fill else cp.round_trip
    cost_r = cost * entry / risk
    label = {"tp": 1, "sl": -1}.get(reason, 0)
    net_r = r_mult - cost_r
    return {
        "entry_ts": pd.Timestamp(path.ts[i0]), "entry_price": entry, "tp_price": tp, "sl_price": sl,
        "exit_ts": pd.Timestamp(path.ts[i_exit]), "exit_price": fill, "exit_reason": reason,
        "bars_held": int(i_exit - i0 + 1), "sessions_held": int(path.session_idx[i_exit] - path.session_idx[i0] + 1),
        "gross_ret": gross, "net_ret": gross - cost, "R": r_mult, "net_R": net_r,
        "mfe_atr": mfe, "mae_atr": mae, "tp_dist_atr": abs(tp - entry) / atr,
        "label": label, "meta_label": int(net_r > 0),
    }


def _evaluate_extended(path: PricePath, direction: int, i0: int, i_end: int, complete: bool, entry: float,
                       atr: float, tp: float, sl: float, bp: BarrierParams, cp: CostParams) -> dict:
    """Milestone partials / armed trailing stop: the same _ExitBook BarrierPosition.update() drives.

    exit_price is the size-weighted exit over all legs, R = sum_k fraction_k * direction * (fill_k - entry) / risk,
    and costs are charged per leg (CostParams.cost_ret). exit_legs is a JSON list of
    [exit bar UTC timestamp, reason, price, fraction of the original size] for the portfolio simulator.
    """
    book = _ExitBook(direction, entry, atr, bp, sl, tp)
    i_exit = i_end
    for i in range(i0, i_end + 1):
        book.step(path.open[i], path.high[i], path.low[i], i - i0)
        if not book.is_open:
            i_exit = i
            break
        if book.time_stop_hit(path.close[i], i - i0):
            book.close_rest("time", path.close[i], i - i0)
            i_exit = i
            break
        if i < i_end:
            book.after_bar(path.high[i], path.low[i], path.close[i])
    if book.is_open:
        book.close_rest("vertical" if complete else "censored", path.close[i_end], i_end - i0)
        i_exit = i_end
    reason = _final_label_reason(book.final_reason())

    seg_h = path.high[i0:i_exit + 1]
    seg_l = path.low[i0:i_exit + 1]
    if direction > 0:
        mfe, mae = (seg_h.max() - entry) / atr, (entry - seg_l.min()) / atr
    else:
        mfe, mae = (entry - seg_l.min()) / atr, (seg_h.max() - entry) / atr
    risk = stop_distance(entry, atr, bp)
    legs = [(p, f) for _, p, f, _ in book.legs]
    gross = sum(f * direction * (p / entry - 1.0) for p, f in legs)
    r_mult = sum(f * direction * (p - entry) / risk for p, f in legs)
    cost = cp.cost_ret(entry, legs)
    net_r = r_mult - cost * entry / risk
    tp_full = book.m_px[-1] if bp.runner_fraction <= 1e-12 else np.nan
    leg_json = json.dumps([[pd.Timestamp(path.ts[i0 + b]).isoformat(), r, float(p), float(f)]
                           for r, p, f, b in book.legs])
    return {
        "entry_ts": pd.Timestamp(path.ts[i0]), "entry_price": entry, "tp_price": tp_full, "sl_price": sl,
        "exit_ts": pd.Timestamp(path.ts[i_exit]), "exit_price": book.blended_price(), "exit_reason": reason,
        "bars_held": int(i_exit - i0 + 1), "sessions_held": int(path.session_idx[i_exit] - path.session_idx[i0] + 1),
        "gross_ret": gross, "net_ret": gross - cost, "R": r_mult, "net_R": net_r,
        "mfe_atr": mfe, "mae_atr": mae,
        "tp_dist_atr": (abs(tp_full - entry) / atr) if np.isfinite(tp_full) else np.nan,
        "label": {"tp": 1, "sl": -1}.get(reason, 0), "meta_label": int(net_r > 0),
        "milestones_hit": int(book.next_m) if bp.tp_milestones is not None else int(reason == "tp"),
        "final_exit_price": book.legs[-1][1], "exit_legs": leg_json,
    }


def evaluate_events(events: pd.DataFrame, paths: Dict[str, PricePath], bp: BarrierParams,
                    cp: CostParams, eligible_col: Optional[str] = None,
                    portfolio: Optional[PortfolioParams] = None) -> pd.DataFrame:
    """Label every candidate independently, then mark the non-overlapping `taken` subset.

    `eligible_col` (bool) lets upstream layers (NLP veto, ML gate) exclude candidates from being
    taken; ineligible candidates are still labelled so they remain usable as training data.
    `portfolio` (optional) then applies concurrency / sector caps to the taken set (apply_portfolio_caps).
    """
    if events.empty:
        return events.assign(**{c: pd.Series(dtype=object) for c in OUTCOME_COLUMNS + ["base_taken", "taken"]})
    rows: List[dict] = []
    need = {c for d in (1, -1) if (events["direction"] == d).any()
            for c in [swing_ref_column(bp.tp_mode, d)] if c is not None}
    if not need <= set(events.columns):
        raise KeyError(f"tp_mode={bp.tp_mode} needs {sorted(need - set(events.columns))} columns on the events")
    for rec in events.itertuples(index=False):
        path = paths.get(rec.symbol)
        res = None
        if path is not None:
            d = int(rec.direction)
            col = swing_ref_column(bp.tp_mode, d)
            swing = float(getattr(rec, col)) if col is not None else None
            res = _evaluate_one(path, d, rec.entry_session, int(rec.entry_slot),
                                float(rec.atr_at_signal), bp, cp, swing)
        rows.append(res if res is not None else {"exit_reason": "no_path"})
    drop = set(OUTCOME_COLUMNS) | set(EXT_OUTCOME_COLUMNS) | {"base_taken", "taken"}
    ev_clean = events[[c for c in events.columns if c not in drop]].reset_index(drop=True)
    out = pd.concat([ev_clean, pd.DataFrame(rows)], axis=1)

    # 1. Physical non-overlapping path selection on raw scanner candidates (base_taken)
    out["base_taken"] = False
    valid = out["exit_reason"].isin(list(LABELLED_EXITS) + ["censored"])
    for sym, grp in out[valid].sort_values("entry_ts").groupby("symbol", sort=False):
        last_exit = None
        for idx, r in grp.iterrows():
            if last_exit is None or r["entry_ts"] > last_exit:
                out.at[idx, "base_taken"] = True
                last_exit = r["exit_ts"]

    # 2. Taken events apply upstream eligibility strictly on top of base_taken
    if eligible_col and eligible_col in out.columns:
        eligible = out[eligible_col].astype(bool)
    elif {"nlp_pass", "ml_confirmed"} <= set(out.columns):
        eligible = out["nlp_pass"].astype(bool) & out["ml_confirmed"].astype(bool)
    else:
        eligible = pd.Series(True, index=out.index)
    out["taken"] = out["base_taken"] & eligible
    if portfolio is not None and portfolio.active:
        out = apply_portfolio_caps(out, portfolio)
    return out


def apply_portfolio_caps(events: pd.DataFrame, pp: PortfolioParams, taken_col: str = "taken") -> pd.DataFrame:
    """Enforce max_concurrent_positions / max_per_sector on the would-be-taken events.

    Events are walked in entry order (same-bar entries ranked by `priority_col`, then symbol). An entry
    is blocked when the positions still open at its entry bar (exit_ts >= entry_ts: a position that
    exits later in the same bar still occupies its slot at the open) already fill a cap. Blocking is
    decided from earlier accepted trades only, so it is causal. Adds `cap_blocked`; `taken_col` loses
    the blocked events.
    """
    out = events.copy()
    out["cap_blocked"] = False
    if not pp.active:
        return out
    if (pp.max_per_sector is not None or pp.max_new_per_sector_per_bar is not None) and pp.sector_col not in out.columns:
        raise KeyError(f"max_per_sector needs a '{pp.sector_col}' column on the events")
    cand = out[out[taken_col].astype(bool) & out["entry_ts"].notna() & out["exit_ts"].notna()].copy()
    if cand.empty:
        return out
    cand["_entry"] = pd.to_datetime(cand["entry_ts"], utc=True)
    cand["_exit"] = pd.to_datetime(cand["exit_ts"], utc=True)
    keys, asc = ["_entry"], [True]
    if pp.priority_col is not None:
        if pp.priority_col not in cand.columns:
            raise KeyError(f"priority_col '{pp.priority_col}' is not an events column")
        keys.append(pp.priority_col)
        asc.append(pp.priority_ascending)
    cand = cand.sort_values(keys + ["symbol"], ascending=asc + [True], kind="mergesort", na_position="last")
    sectors = cand[pp.sector_col].astype(str).to_numpy() if pp.sector_col in cand.columns else None
    open_pos: List[Tuple[pd.Timestamp, Optional[str]]] = []
    blocked = []
    new_on_bar: Dict[Tuple[pd.Timestamp, Optional[str]], int] = {}
    for k, (idx, entry, exit_) in enumerate(zip(cand.index, cand["_entry"], cand["_exit"])):
        open_pos = [p for p in open_pos if p[0] >= entry]
        sec = sectors[k] if sectors is not None else None
        full = pp.max_concurrent_positions is not None and len(open_pos) >= pp.max_concurrent_positions
        crowded = (pp.max_per_sector is not None
                   and sum(1 for p in open_pos if p[1] == sec) >= pp.max_per_sector)
        bar_crowded = (pp.max_new_per_sector_per_bar is not None
                       and new_on_bar.get((entry, sec), 0) >= pp.max_new_per_sector_per_bar)
        if full or crowded or bar_crowded:
            blocked.append(idx)
        else:
            open_pos.append((exit_, sec))
            new_on_bar[(entry, sec)] = new_on_bar.get((entry, sec), 0) + 1
    out.loc[blocked, "cap_blocked"] = True
    out[taken_col] = out[taken_col].astype(bool) & ~out["cap_blocked"]
    return out


def sample_baseline(features_by_symbol: Dict[str, pd.DataFrame], events: pd.DataFrame,
                    eligible_masks: Dict[str, pd.Series], period_of, k: int, seed: int) -> pd.DataFrame:
    """Matched random-entry null: for each (symbol, direction, period) with n taken events draw k*n
    random eligible bars from the same symbol/period and enter at the next bar with the same geometry."""
    rng = np.random.default_rng(seed)
    rows = []
    if events.empty:
        return pd.DataFrame()
    counts = events.groupby(["symbol", "direction", "period"]).size()
    for (sym, direction, period), n in counts.items():
        f = features_by_symbol.get(sym)
        m = eligible_masks.get(sym)
        if f is None or m is None:
            continue
        nxt_sess = f["session"].shift(-1)
        nxt_slot = f["slot"].shift(-1)
        sel = m & nxt_sess.notna() & (f["session"].map(period_of) == period)
        pool = np.flatnonzero(sel.to_numpy())
        if pool.size == 0:
            continue
        draw = rng.choice(pool, size=int(k * n), replace=pool.size < k * n)
        sub = f.iloc[draw]
        rows.append(pd.DataFrame({
            "symbol": sym, "direction": int(direction), "period": period,
            "signal_ts": sub.index, "entry_session": nxt_sess.iloc[draw].to_numpy(),
            "entry_slot": nxt_slot.iloc[draw].astype(int).to_numpy() if f["slot"].max() > 0 else 0,
            "atr_at_signal": sub["atr"].to_numpy(),
            "swing_high_20": sub["swing_high_20"].to_numpy(),
            "swing_low_20": sub["swing_low_20"].to_numpy(),
            **({"lt_swing_peak": sub["lt_swing_peak"].to_numpy()} if "lt_swing_peak" in sub.columns else {}),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# --------------------------------------------------------------------------------------
# v2 paired legs: primary barrier trade + notional hedge leg
# --------------------------------------------------------------------------------------
@dataclass
class PairedPosition:
    """Live / QC manager of a hedged pair (e.g. a panic_hammer long + a short in its sector ETF).

    The primary leg is an ordinary BarrierPosition. The hedge leg is opened at the same open as the primary
    (hedge_entry_price = the hedge instrument's open on the entry bar), sized hedge_ratio x the primary's entry
    notional, in direction hedge_direction (normally -primary.direction), and is covered MARKET-ON-CLOSE on the
    session the primary exits. update() takes the primary's bar and the hedge instrument's close of that bar and
    returns None while open, else {"primary": (reason, fill), "hedge": ("pair_moc", hedge_close)}.
    build_pair_hedges() is the vectorised twin used by the backtest (parity asserted in tests).
    """

    primary: BarrierPosition
    hedge_symbol: str
    hedge_ratio: float
    hedge_entry_price: float
    hedge_direction: int = 0
    closed: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if self.hedge_direction == 0:
            self.hedge_direction = -int(self.primary.direction)
        if not self.hedge_ratio > 0 or not self.hedge_entry_price > 0:
            raise ValueError("hedge_ratio and hedge_entry_price must be > 0")

    def hedge_shares(self, primary_shares: float) -> float:
        return self.hedge_ratio * primary_shares * self.primary.entry_price / self.hedge_entry_price

    def update(self, o: float, h: float, l: float, c: float, hedge_close: float) -> Optional[dict]:
        if self.closed:
            return None
        res = self.primary.update(o, h, l, c)
        if res is None:
            return None
        self.closed = True
        return {"primary": res, "hedge": ("pair_moc", float(hedge_close))}


def build_pair_hedges(primary: pd.DataFrame, paths: Dict[str, PricePath], hedge_symbol_col: str = "hedge_symbol",
                      hedge_ratio_col: str = "hedge_ratio") -> pd.DataFrame:
    """Hedge-leg rows for labelled primary trades (vectorised twin of PairedPosition).

    Each primary row needs symbol, direction, entry_ts, exit_ts, pair_id and the hedge columns. The hedge row enters at
    the hedge instrument's OPEN on the primary's entry bar and exits at its CLOSE on the primary's exit bar (MOC),
    direction = -primary direction, size_mode 'hedge' (the simulator sizes it as hedge_ratio x the primary's realised
    entry notional). Rows whose hedge bar is missing are dropped (the pair then trades unhedged and is flagged)."""
    rows = []
    for r in primary.itertuples(index=False):
        hp = paths.get(getattr(r, hedge_symbol_col))
        if hp is None:
            continue
        ts = pd.DatetimeIndex(pd.to_datetime(hp.ts, utc=True))
        ie = ts.get_indexer([pd.Timestamp(r.entry_ts)])[0]
        ix = ts.get_indexer([pd.Timestamp(r.exit_ts)])[0]
        if ie < 0 or ix < 0:
            continue
        rows.append({
            "symbol": getattr(r, hedge_symbol_col), "direction": -int(r.direction), "pair_id": r.pair_id,
            "pair_symbol": r.symbol, "hedge_ratio": float(getattr(r, hedge_ratio_col)),
            "entry_ts": ts[ie], "entry_price": float(hp.open[ie]), "exit_ts": ts[ix], "exit_price": float(hp.close[ix]),
            "exit_reason": "pair_moc", "size_mode": "hedge", "sl_price": np.nan, "net_R": np.nan, "R": np.nan,
            "gross_ret": -int(r.direction) * (float(hp.close[ix]) / float(hp.open[ie]) - 1.0),
            "signal_session": getattr(r, "signal_session", None), "period": getattr(r, "period", None),
            "bars_held": int(ix - ie + 1), "sessions_held": int(ix - ie + 1),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
def cluster_t_stat(x: pd.Series, clusters: pd.Series) -> float:
    """t-stat of mean(x) with cluster-robust (CR1) standard error."""
    x = pd.Series(x).astype(float)
    mask = x.notna()
    x, clusters = x[mask], pd.Series(clusters)[mask]
    n = len(x)
    g = clusters.nunique()
    if n < 3 or g < 3:
        return float("nan")
    mu = x.mean()
    sums = (x - mu).groupby(clusters.to_numpy()).sum()
    var = (sums ** 2).sum() / n ** 2 * g / (g - 1)
    return float(mu / np.sqrt(var)) if var > 0 else float("nan")


def summarize(df: pd.DataFrame, r_col: str = "net_R") -> Dict[str, float]:
    d = df[df["exit_reason"].isin(LABELLED_EXITS)]
    n = len(d)
    if n == 0:
        return {"n": 0}
    r = d[r_col].astype(float)
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    week = pd.to_datetime(d["entry_ts"], utc=True).dt.tz_convert(TZ_ET).dt.tz_localize(None).dt.to_period("W").astype(str)
    sd = r.std(ddof=1)
    return {
        "n": n,
        "win_rate": float((r > 0).mean()),
        "tp_rate": float((d["exit_reason"] == "tp").mean()),
        "sl_rate": float((d["exit_reason"] == "sl").mean()),
        "vert_rate": float((d["exit_reason"] == "vertical").mean()),
        "mean_R": float(r.mean()),
        "median_R": float(r.median()),
        "t_naive": float(r.mean() / (sd / np.sqrt(n))) if n > 2 and sd > 0 else float("nan"),
        "t_week_clustered": cluster_t_stat(r, week),
        "profit_factor": float(wins / losses) if losses > 0 else float("inf"),
        "mean_net_ret_pct": float(d["net_ret"].mean() * 100),
        "avg_tp_atr": float(d["tp_dist_atr"].mean()) if "tp_dist_atr" in d else float("nan"),
        "avg_sessions_held": float(d["sessions_held"].mean()),
        **({"trail_rate": float((d["exit_reason"] == "trail").mean())} if (d["exit_reason"] == "trail").any() else {}),
    }
