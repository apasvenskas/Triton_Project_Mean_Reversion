"""
Project Trident - central configuration.

Edit parameters here; main.py CLI flags override a few of them per run.
Credentials come from .env (project root first, then the parent Tesla-Stock-Analysis folder).
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Dict, List, Optional

from backtest.portfolio_sim import PortfolioSimParams
from backtest.triple_barrier_engine import BarrierParams, CostParams, PortfolioParams
from features.divergence_scanner import ScannerParams

# --------------------------------------------------------------------------------------
# Paths & credentials
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
PARENT_DIR = PROJECT_ROOT.parent
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
SIGNALS_DIR = PROJECT_ROOT / "outputs" / "signals"


def _load_env() -> List[str]:
    """Load .env from the project root, then the parent folder. Earlier files win (override=False)."""
    loaded: List[str] = []
    try:
        from dotenv import load_dotenv
    except ImportError:
        return loaded
    for p in (PROJECT_ROOT / ".env", PARENT_DIR / ".env"):
        if p.is_file():
            load_dotenv(p, override=False)
            loaded.append(str(p))
    return loaded


ENV_FILES_LOADED = _load_env()


def _env(name: str) -> Optional[str]:
    v = os.getenv(name)
    return v.strip() if v and v.strip() else None


ALPACA_API_KEY = _env("ALPACA_API_KEY")
ALPACA_SECRET_KEY = _env("ALPACA_SECRET_KEY")
FMP_API_KEY = _env("FMP_API_KEY")      # Phase 2: fundamentals / news
FRED_KEY = _env("FRED_KEY")            # Macro regime: VIXCLS fallback
GEMINI_API_KEY = _env("GEMINI_API_KEY") or _env("LLM_API_KEY")  # Phase 2: Gemini LLM catalyst scoring
LLM_API_KEY = GEMINI_API_KEY
GEMINI_MODEL = _env("GEMINI_MODEL") or "gemini-3.8-flash"
GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"

# --------------------------------------------------------------------------------------
# Feature flags
# --------------------------------------------------------------------------------------
USE_LLM = True           # Phase 2 NLP/LLM catalyst layer (active by default; --no-llm disables)
USE_ML = True            # Phase 3 Model 1 (confirmation) + Model 2 (meta sizer) (--no-ml = passthrough)
RUN_BASELINE = True      # matched random-entry null with identical barrier geometry

# Phase 2: NLP / LLM Catalyst & Macro Settings
NEWS_LOOKBACK_HOURS = 24
MAX_NEWS_ARTICLES = 8
NEWS_CACHE_FILE = DATA_CACHE_DIR / "news_candidates.parquet"
CATALYST_CACHE_FILE = DATA_CACHE_DIR / "gemini_catalyst_scores.parquet"
VIX_CACHE_FILE = DATA_CACHE_DIR / "vix_daily.parquet"
NLP_PROMPT_VERSION = "v1"         # Sleeve 1. Part of the Gemini cache key: changing it voids gemini_catalyst_scores.parquet
NLP_VETO_MODE = "refined"         # "refined" (Rule 1 distribution trap & Rule 2 thesis break/high mat bleed) or "none"
NLP_VETO_SENTIMENT_MAX = -0.50
NLP_VETO_MATERIALITY_MIN = 0.65

# Phase 2, long-term shield for Sleeve 2 ("v2_longterm"). Separate prompt, lookback and cache files, so the
# v1 caches above are never read with another key or rewritten by a Sleeve 2 run.
NLP_PROMPT_VERSION_LONGTERM = "v2_longterm"
NLP_PROMPT_VERSIONS = (NLP_PROMPT_VERSION, NLP_PROMPT_VERSION_LONGTERM)
NEWS_LOOKBACK_DAYS_LONGTERM = 21           # point-in-time news window [entry_ts - 21 days, entry_ts)
MAX_NEWS_ARTICLES_LONGTERM = 20            # after ranking fundamental / earnings / balance-sheet headlines first
NEWS_CACHE_FILE_LONGTERM = DATA_CACHE_DIR / "news_candidates_longterm.parquet"
CATALYST_CACHE_FILE_LONGTERM = DATA_CACHE_DIR / "gemini_catalyst_scores_v2_longterm.parquet"
FUNDAMENTALS_CACHE_FILE = DATA_CACHE_DIR / "fmp_fundamentals.parquet"   # optional FMP solvency snapshot (needs FMP_API_KEY)
NLP_SOLVENCY_VETO_MIN = 0.60               # v2 Rule 3: veto when solvency_risk_score >= this
NLP_MACRO_PANIC_VIX = 50.0                 # v2 macro-panic adaptation: at/above this VIX, Rule 2 does not veto

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
DATA_FEED = "sip"
DATA_ADJUSTMENT = "all"          # split + dividend adjusted
INTRADAY_FETCH_MINUTES = 30      # 30-min SIP bars aggregated to RTH-anchored 1H bars

START_DATE = "2021-01-04"        # first session eligible for signals
END_DATE = "2026-10-30"          # pinned: a floating "today" makes runs non-reproducible
DESIGN_END = "2023-12-29"        # design sample <= this date; holdout after. Tune on design only.
WARMUP_CALENDAR_DAYS = 160       # extra history fetched before START_DATE for rolling windows (1H bars, and the
                                 # date the tactical sleeve's daily ATR is seeded from - changing it moves Sleeve 1)
WARMUP_CALENDAR_DAYS_DAILY = 800 # 1D bars only: ~550 sessions, so the 252d / 504d rolling peaks are warm on START_DATE
DAILY_HISTORY_START = None       # optional absolute first date of 1D history for Sleeve 2 crisis tests, e.g.
                                 # "2016-01-01" (COVID 2020) or "2007-01-01" (GFC, needs the pre-2016 fallback);
                                 # main.py --daily-start overrides. Stored in its own cache files ({SYM}_1D_EXT).
ALPACA_DAILY_HISTORY_START = "2016-01-01"   # first date Alpaca SIP serves; older dailies come from the fallback

# --------------------------------------------------------------------------------------
# Universe: symbol -> sector ETF used for detrending
# Current large-cap constituents => survivorship-biased (long-side reversion looks better than
# it would have in real time). Swap in point-in-time membership before trusting long-side stats.
# --------------------------------------------------------------------------------------
MARKET_BENCHMARK = "SPY"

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
UNIVERSE: Dict[str, str] = {sym: etf for etf, members in SECTOR_MEMBERS.items() for sym in members}
SECTOR_ETFS: List[str] = sorted(SECTOR_MEMBERS)


# Filled by main.py --universe-file for names outside config.UNIVERSE (symbol -> sector ETF).
SECTOR_OVERRIDES: Dict[str, str] = {}


def sector_etf_for(symbol: str) -> str:
    sym = symbol.upper()
    return UNIVERSE.get(sym) or SECTOR_OVERRIDES.get(sym) or MARKET_BENCHMARK


# --------------------------------------------------------------------------------------
# Scanner, barriers, costs
# --------------------------------------------------------------------------------------
_BASE_SCANNER = ScannerParams(
    scan_timeframe="1H",
    beta_window_days=60,
    zscore_window_days=20,
    ou_window_days=30,
    rvol_lookback_days=20,
    atr_period=14,
    dollar_volume_window_days=20,
    z_entry=2.0,
    z_cap=None,
    trigger="cross",
    half_life_min_days=0.0,
    half_life_max_days=5.0,
    rvol_z_min=None,
    rvol_z_max=None,
    natr_min=0.75,
    natr_max=12.0,
    min_dollar_volume=25e6,
    max_gap_atr_long=None,
    min_gap_atr_short=None,
    directions=("long", "short"),
)

# Refined set chosen from the phase1_base DESIGN-sample (<= DESIGN_END) breakdowns only.
# Every value below was read off design buckets, so design-period stats for this profile are
# in-sample by construction; the holdout is the only unbiased read.
_REFINED_SCANNER = dataclasses.replace(
    _BASE_SCANNER,
    directions=("long",),        # design shorts: -0.113 R, t=-4.25 (no-catalyst fades of strength lose)
    z_entry=2.0,                 # z_min: |z| >= 2.0 band entry
    z_cap=4.0,                   # z_max: reject |z| > 4.0 (design longs: 30.5% win, -0.272 R)
    half_life_min_days=0.5,      # design longs (0.5, 2.0] positive; (2.0, 5.0] negative
    half_life_max_days=2.0,      # tightened from 2.25: (2.0, 2.25] had 77 trades, -0.146 R, PF 0.71
    natr_min=1.75,               # design longs natr <= 1.5%: 49.7% stop-outs, -0.137 R
    max_gap_atr_long=0.15,       # design longs after gap-ups (0.25, 1.0]: -0.117 R
    min_range_retracement_pct=0.25,  # filters out top-of-range shallow dips: <=0.25 had 6.7% TP, -0.216 R
)

# --------------------------------------------------------------------------------------
# Sleeve 2: strategic 1D capitulation & recovery (multi-month horizon).
# Rule-based by design. VIX >= 50 has ZERO closes in the design window (max 37.21) and one in 2021-2026,
# so nothing here can be fitted or tuned: every number is an a-priori choice, to be validated on
# extended daily history (--daily-start) and never adjusted against the holdout.
# --------------------------------------------------------------------------------------
_CAPITULATION_COMMON = dict(
    scan_timeframe="1D",
    signal_mode="capitulation",  # no z-score: the event is the capitulation state itself
    directions=("long",),
    natr_min=0.0,                # no volatility floor (defensive ETFs qualify) ...
    natr_max=25.0,               # ... and a ceiling wide enough for panic-level ATR
    signal_cooldown_days=40,     # one signal per symbol per ~2 months (spec range 20-60 sessions)
)
# Trigger B - whole-market capitulation on broad ETFs: VIX traded at/above 50 within 20 sessions and has
# curled down (first lower close off its 5-session high). ETFs cannot go bankrupt and are not survivorship-picked.
_CAPITULATION_ETF = dataclasses.replace(
    _BASE_SCANNER, **_CAPITULATION_COMMON,
    vix_min_level=50.0,          # --vix-min 35 / 40 for the lower stress tiers (sensitivity only)
    vix_use_intraday_high=True,
    require_vix_reversal=True,
)
# Trigger A - single-stock ~50% drawdown from the 2-year peak + stabilisation. SURVIVORSHIP-BIASED on
# config.UNIVERSE (2026 large caps: every one of them recovered enough to still be here).
_CAPITULATION_STOCK = dataclasses.replace(
    _BASE_SCANNER, **_CAPITULATION_COMMON,
    max_drawdown_from_peak=-0.45,
    min_drawdown_from_peak=-0.80,    # catastrophic floor: deeper than -80% is treated as distress, not a reset
    peak_lookback_days=504,
    require_trend_stabilization=True,  # close back above its 10-day SMA
)

# Swing v2 scanner = the refined scanner with a $100M median dollar-volume floor (raised from $25M as the safeguard
# for any wider universe). Every current candidate trades >= $167M/day, so on the 85 names this changes nothing.
_SWING_V2_SCANNER = dataclasses.replace(_REFINED_SCANNER, min_dollar_volume=100e6)

# --------------------------------------------------------------------------------------
# Confluence sleeves (daily scan, 1D barrier path). Thresholds are the a-priori specification handed over with the
# confluence screen: they are FROZEN, not tuned here. Caveat recorded in outputs/research/confluence_v1_report.md:
# the screen that surfaced them looked at 2019-2026, so 2024-2026 is not a clean holdout for these two signals.
# --------------------------------------------------------------------------------------
_CONFLUENCE_COMMON = dict(
    scan_timeframe="1D",
    natr_min=0.0, natr_max=25.0,  # no volatility band: the confluence itself is the filter
    min_dollar_volume=50e6,       # $50M median daily dollar volume (wider-universe readiness)
    min_price=10.0,               # no sub-$10 names
    signal_cooldown_days=0,       # overlapping repeats are handled by the one-position-per-symbol rule
)
# Confluence A: overnight gap >= 1.5 prior-session ATR + green continuation bar + volume >= 2.0x the 20d median.
_GAP_PEAD = dataclasses.replace(
    _BASE_SCANNER, **_CONFLUENCE_COMMON, signal_mode="gap_pead", directions=("long",), confluence_side="long",
    gap_atr_min=1.5, require_green_bar=True, vol_surge_min=2.0, vol_surge_window_days=20,
)
# Confluence B: SPY 5-session return <= -4% + stock 3-session return <= -6% + green bar closing in the top 40%.
_PANIC_HAMMER = dataclasses.replace(
    _BASE_SCANNER, **_CONFLUENCE_COMMON, signal_mode="panic_hammer", directions=("long",), confluence_side="long",
    mkt_stress_lookback_days=5, mkt_stress_drop=-0.04, washout_lookback_days=3, washout_drop=-0.06,
    hammer_close_pos_min=0.60, require_green_bar=True,
)

SCANNER_PROFILES: Dict[str, ScannerParams] = {
    "base": _BASE_SCANNER, "refined": _REFINED_SCANNER,
    "refined_swing_v2": _SWING_V2_SCANNER,    # refined filters + $100M liquidity floor; barriers / caps / layers differ
    "capitulation_etf": _CAPITULATION_ETF, "capitulation_stock": _CAPITULATION_STOCK,
    "gap_pead": _GAP_PEAD, "panic_hammer": _PANIC_HAMMER,
}
ACTIVE_PROFILE = "refined"       # main.py --profile overrides
SCANNER = SCANNER_PROFILES[ACTIVE_PROFILE]

BARRIERS = BarrierParams(
    tp_atr_mult=2.0,      # take profit  = +2.0 x daily ATR(14)
    sl_atr_mult=1.25,     # stop loss    = -1.25 x daily ATR(14)
    vertical_days=5,      # time barrier = 5 trading sessions
    tie_break="stop_first",
    tp_mode="fixed_atr",  # fixed_atr | retracement_50 | hybrid   (main.py --tp-mode overrides)
    tp_retrace_frac=0.5,  # retracement modes: target 50% of the swing drop (swing_high_20 - entry)
    tp_floor_atr=0.75,    # retracement modes: TP never closer than 0.75 x ATR
)

# Sleeve 2 barriers on the 1D path (a-priori, see the Sleeve 2 note above).
SLEEVE2_BARRIERS = BarrierParams(
    tp_mode="peak_recovery_50",   # TP = entry + 50% of the way back to lt_swing_peak ...
    tp_retrace_frac=0.5,
    tp_floor_atr=2.0,             # ... never closer than max(2 ATR, 5% of the entry price)
    tp_floor_pct=0.05,
    tp_atr_mult=2.0,              # (unused by peak_recovery_50)
    sl_mode="wider",              # stop = the wider of 3 ATR and 15%: room for panic-level daily ranges
    sl_atr_mult=3.0,
    sl_pct=0.15,
    vertical_days=126,            # ~6 months of sessions (main.py --vertical-days: 60-252)
    tie_break="stop_first",
)

# --------------------------------------------------------------------------------------
# refined_swing_v2: Sleeve 1 scanner with a longer hold, sector caps and no ML. Every choice below was made on the
# DESIGN window only, by rules written before the sweep (research/swing_v2_lab.py R1-R5; tables in
# outputs/research/*_design.csv). The holdout was read once, after this block was frozen.
#   R1 barrier grid SL {1.25,1.5,2.0,2.5} x TP {2.0,2.5,3.0} x hold {5,10,15,20}: plateau pick 1.25 / 2.0 / 15
#      (neighbour-averaged design Sharpe 0.90 vs 0.67 for 1.25 / 2.0 / 5). Wider stops lost on design
#      (SL 2.5 / TP 3.0 / 20d: design Sharpe 0.36).
#   R2 milestone partials (25/50/25 etc.), armed trailing runners, hybrid TP: none improved design Sharpe by >= 1 SE
#      without lowering mean R -> off (the engine supports them: tp_milestones / trail_arm_atr).
#   R3 caps: one position per sector bucket (design MaxDD -14.1% -> -10.9%, Sharpe 1.01 -> 1.18); the
#      8-position cap never binds on design and is a safeguard for a larger universe. Same-bar ties: ou_score.
#   R4 ML: neither the production 25-feature model nor a minimal 5-feature sign-stable model beat no-ML by
#      >= 2 SE on design OOF -> use_ml=False.
#   R5 filters (VIX floor 15/16/18, SPY > 200d SMA, news-only): none >= 2 SE on design -> no entry filters.
# --------------------------------------------------------------------------------------
SWING_V2_BARRIERS = BarrierParams(
    tp_atr_mult=2.0, sl_atr_mult=1.25, vertical_days=15, tie_break="stop_first", tp_mode="fixed_atr",
)
SWING_V2_COSTS = CostParams(cost_bps_per_side=5.0, exit_cost_on_fill=True)   # exit side on each fill's notional
SWING_V2_PORTFOLIO = PortfolioParams(max_concurrent_positions=8, max_per_sector=1, priority_col="ou_score",
                                     priority_ascending=True)
SWING_V2_SIM = PortfolioSimParams(risk_pct=0.01, sizing="risk", idle="tbill", max_gross_leverage=2.0)

# Portfolio simulator defaults for every other profile: 1% of equity per R, no idle yield, no leverage cap
# (the setting the legacy baseline numbers were quoted in). main.py --risk-pct / --idle / --max-leverage override.
PORTFOLIO_SIM = PortfolioSimParams(risk_pct=0.01, sizing="risk", idle="none", max_gross_leverage=None)
COST_STRESS_ROUND_TRIP_BPS = (10.0, 20.0, 30.0)   # slippage stress (round trip); the strategy must stay net positive at 20

# Confluence sleeves: SL 2.0 / TP 3.0 ATR / 20 sessions on the 1D path (the screen's geometry), a-priori caps.
CONFLUENCE_BARRIERS = BarrierParams(tp_atr_mult=3.0, sl_atr_mult=2.0, vertical_days=20, tie_break="stop_first",
                                    tp_mode="fixed_atr")
CONFLUENCE_PORTFOLIO = PortfolioParams(max_concurrent_positions=10, max_per_sector=2, priority_col="signal_strength",
                                       priority_ascending=False)
CONFLUENCE_SIM = PortfolioSimParams(risk_pct=0.01, sizing="risk", idle="tbill", max_gross_leverage=2.0)
CONFLUENCE_PRE_START = "2019-01-02"   # first session of the pre-design robustness window (1D cache from 2018-10-29)

# Portfolio caps. Sleeve 1 runs uncapped (unchanged). Sleeve 2 signals arrive together - a VIX >= 50 day
# fires on every symbol at once - so entries are capped and same-day entries ranked deepest-drawdown-first.
PORTFOLIO = PortfolioParams()
SLEEVE2_ETF_UNIVERSE: List[str] = [MARKET_BENCHMARK] + SECTOR_ETFS
SLEEVE2_OPTIONAL_ETFS: List[str] = ["QQQ", "IWM"]    # scanned when their daily bars are cached or fetchable
SLEEVE2_PROFILES = ("capitulation_etf", "capitulation_stock")
PROFILE_SETTINGS: Dict[str, dict] = {
    "capitulation_etf": dict(
        universe=SLEEVE2_ETF_UNIVERSE + SLEEVE2_OPTIONAL_ETFS, path_timeframe="1D", barriers=SLEEVE2_BARRIERS,
        portfolio=PortfolioParams(max_concurrent_positions=6, max_per_sector=1, priority_col="drawdown_from_peak_252d"),
        use_llm=False,            # an ETF has no solvency risk for the shield to find
        use_ml=False,             # rule-based: never ML-fit a VIX >= 50 trigger (0 design events)
        nlp_prompt_version=NLP_PROMPT_VERSION_LONGTERM, survivorship_biased=False),
    "capitulation_stock": dict(
        universe=list(UNIVERSE), path_timeframe="1D", barriers=SLEEVE2_BARRIERS,
        portfolio=PortfolioParams(max_concurrent_positions=10, max_per_sector=2, priority_col="drawdown_from_lt_peak"),
        use_llm=True,             # v2_longterm solvency / fraud / obsolescence shield
        use_ml=False,
        nlp_prompt_version=NLP_PROMPT_VERSION_LONGTERM, survivorship_biased=True),
    "refined_swing_v2": dict(
        barriers=SWING_V2_BARRIERS, portfolio=SWING_V2_PORTFOLIO, costs=SWING_V2_COSTS, portfolio_sim=SWING_V2_SIM,
        use_llm=True,             # the Phase 2 veto stays (Sleeve 1 v1 prompt and caches, 100% cache hits)
        use_ml=False,             # R4
        entry_filters={},         # R5: none cleared the design gate
        separate_outputs=True,    # never overwrites the Sleeve 1 ML training files (phase2_nlp / phase3_ml_events)
        cost_stress=True),
    "gap_pead": dict(
        universe=list(UNIVERSE), path_timeframe="1D", barriers=CONFLUENCE_BARRIERS, portfolio=CONFLUENCE_PORTFOLIO,
        portfolio_sim=CONFLUENCE_SIM, use_llm=False, use_ml=False, separate_outputs=True, cost_stress=True),
    "panic_hammer": dict(
        universe=list(UNIVERSE), path_timeframe="1D", barriers=CONFLUENCE_BARRIERS, portfolio=CONFLUENCE_PORTFOLIO,
        portfolio_sim=CONFLUENCE_SIM, use_llm=False, use_ml=False, separate_outputs=True, cost_stress=True),
}

# Multi-sleeve profiles: each sleeve runs its own scanner / barriers, then every taken trade competes for ONE shared
# capital pool under the global caps (backtest.portfolio_sim.combine_sleeves). main.py --profile confluence_v1.
MULTI_SLEEVE_PROFILES: Dict[str, dict] = {
    "confluence_v1": dict(
        sleeves=("gap_pead", "panic_hammer"),
        optional_sleeves=("capitulation_etf",),   # main.py --with-capitulation adds the Sleeve 2 crisis rule
        portfolio=CONFLUENCE_PORTFOLIO,           # global caps across sleeves, same-bar ties by signal_strength
        portfolio_sim=CONFLUENCE_SIM,
        cost_stress=True),
}


def profile_setting(profile: str, key: str, default=None):
    """Per-profile override (Sleeve 2) or `default` (Sleeve 1 keeps the module-level settings)."""
    return PROFILE_SETTINGS.get(profile, {}).get(key, default)


def cap_group_for(symbol: str) -> str:
    """Sector bucket for max_per_sector: a stock's sector ETF; an ETF / the benchmark is its own bucket."""
    sym = symbol.upper()
    return UNIVERSE.get(sym) or SECTOR_OVERRIDES.get(sym) or sym


COSTS = CostParams(cost_bps_per_side=5.0)

BASELINE_SAMPLES_PER_EVENT = 3
RANDOM_SEED = 42

# Phase 3: ML layer (models/ml_pipeline_stub.py). On by default (USE_ML); main.py --no-ml switches it off.
# The formulation below is what research/phase3_tournament.py selects on the DESIGN sample only: no
# alternative level of any factor beat these defaults by 2 bootstrap standard errors, so the simplest
# formulation stands. Do not tune any of these against the holdout.
ML_ARCHITECTURE = "ridge_logistic"   # ridge_logistic | elastic_net | ridge_reg | huber_reg | stab_rank |
                                     # hist_gbdt | rf_shallow | ens_linear | ensemble
ML_EXCLUDE_FEATURES = ()             # names dropped from ML_FEATURE_COLUMNS, e.g. ("natr_14",)
ML_EXTRA_FEATURES = ()               # long-term candidates (ml_pipeline_stub.LONGTERM_FEATURES) added to the model.
                                     # Empty on purpose: research/phase3_tournament.py --ablate-longterm (design
                                     # only) has to show a >= 2 SE main effect before any of them is switched on.
ML_WEIGHTING = "abs_r"               # sample weights: none | abs_r (|net_R| clipped) | dead_zone
ML_STABILITY = "none"                # in-fold temporal stability weighting: none | soft | hard
ML_TRAIN_POPULATION = "all"          # all | nlp_pass | veto_downweight
ML_DECAY_HALFLIFE_DAYS = None        # recency half-life of training weights in days (None = off)
ML_CONFIRM_QUANTILE = 0.35           # gate = this quantile of the TRAINING fold's scores (never a fixed 0.5)
ML_SIZER = "linear"                  # linear | plateau | natr_damped | flat
ML_MIN_SIZE = 0.75                   # Stage 2 conviction multiplier range for confirmed events; the map is
ML_MAX_SIZE = 1.25                   # rescaled in-fold so the training mean is exactly 1.00x
ML_EMBARGO_DAYS = 5                  # business days embargoed after each design validation fold
ML_CV_FOLDS = 5                      # purged & embargoed blocked CV folds inside the design sample
ML_WF_REFIT_DATES = ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")



def validate() -> List[str]:
    """Return human-readable warnings; raise on settings that cannot run."""
    warnings: List[str] = []
    if USE_LLM and not LLM_API_KEY:
        warnings.append("USE_LLM=True but no GEMINI_API_KEY / LLM_API_KEY: Phase 2 runs from the cached scores only "
                        "(cache misses score neutral)")
    if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
        warnings.append("Alpaca keys not found in .env - only cached data can be used (--offline)")
    if not ENV_FILES_LOADED:
        warnings.append("no .env file found in project root or parent folder")
    for name, p in SCANNER_PROFILES.items():
        if p.signal_mode != "zscore":
            continue
        if BARRIERS.vertical_days < p.half_life_max_days:
            warnings.append(f"[{name}] half_life_max_days exceeds the vertical barrier: slow reverters cannot complete")
        if p.z_cap is not None and p.z_cap <= p.z_entry:
            raise ValueError(f"[{name}] z_cap must be greater than z_entry")
    if ACTIVE_PROFILE not in SCANNER_PROFILES:
        raise ValueError(f"ACTIVE_PROFILE must be one of {list(SCANNER_PROFILES)}")
    if not 0.0 <= ML_CONFIRM_QUANTILE < 1.0:
        raise ValueError("ML_CONFIRM_QUANTILE must be in [0, 1)")
    if min(ML_WF_REFIT_DATES) <= DESIGN_END:
        raise ValueError("ML_WF_REFIT_DATES must all fall after DESIGN_END (holdout walk-forward only)")
    if WARMUP_CALENDAR_DAYS_DAILY < WARMUP_CALENDAR_DAYS:
        raise ValueError("WARMUP_CALENDAR_DAYS_DAILY must be >= WARMUP_CALENDAR_DAYS")
    if NLP_PROMPT_VERSION != "v1":
        warnings.append("NLP_PROMPT_VERSION is not 'v1': the cached Sleeve 1 Gemini scores will all miss")
    for name, st in PROFILE_SETTINGS.items():
        bp = st.get("barriers")
        sp = SCANNER_PROFILES.get(name)
        if bp is not None and sp is not None and sp.signal_mode == "zscore" and bp.vertical_days < sp.half_life_max_days:
            warnings.append(f"[{name}] half_life_max_days exceeds the vertical barrier")
    for name, mp in MULTI_SLEEVE_PROFILES.items():
        missing = [s_ for s_ in tuple(mp["sleeves"]) + tuple(mp.get("optional_sleeves", ())) if s_ not in SCANNER_PROFILES]
        if missing:
            raise ValueError(f"multi-sleeve profile {name} names unknown sleeves {missing}")
        if name in SCANNER_PROFILES:
            raise ValueError(f"multi-sleeve profile {name} collides with a scanner profile")
    unknown = set(PROFILE_SETTINGS) - set(SCANNER_PROFILES)
    if unknown:
        raise ValueError(f"PROFILE_SETTINGS names unknown profiles: {sorted(unknown)}")
    return warnings
