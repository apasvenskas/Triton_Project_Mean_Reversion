"""
Project Trident - Phase 3: two-stage ML layer (purged & embargoed).

    Stage 1  SignalConfirmationModel  regularised conviction score for the event's net R  -> entry gate
    Stage 2  MetaPositionSizer        confirmed events -> conviction risk multiplier (training mean 1.0x)

Out-of-sample protocol (MLPipeline.run_oos) - every row is scored by a model that never saw it:

    design   (period == "design")   5-fold purged & embargoed blocked CV (Lopez de Prado ch. 7):
                                    a training event is dropped if [entry_ts, exit_ts] overlaps the
                                    validation span, or if it enters within ML_EMBARGO_DAYS business
                                    days after the span ends. 100% of design rows get an OOF score.
    holdout  (period == "holdout")  expanding walk-forward, refit on ML_WF_REFIT_DATES using only
                                    events with exit_ts < refit date (labels already known).

Everything that is estimated - scaling, stability weights, sample weights, the gate threshold and the
size map - is fitted inside the training fold only. The gate is a quantile of the TRAINING fold's
scores and the multiplier is the event's rank among the training fold's confirmed scores, so no
operating point is ever read off out-of-sample data.

One MLSpec describes a formulation (model, features, target weighting, stability handling, training
population, recency decay, gate, sizer). Production and research/phase3_tournament.py both go through
score_folds(), so what the tournament measures is what main.py runs.

The fit/predict core has no project imports, so it can be lifted into a QCAlgorithm unchanged.
USE_ML=False keeps the Phase 1/2 passthrough (confirm all, 1.0x).

Standalone (trains directly on a labelled events file):
    python models/ml_pipeline_stub.py --events outputs/signals/phase2_nlp_events.csv
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Defaults (config.py overrides these through spec_from_config / MLPipeline arguments)
# --------------------------------------------------------------------------------------
ML_EMBARGO_DAYS = 5
ML_CONFIRM_QUANTILE = 0.35
ML_CV_FOLDS = 5
ML_WF_REFIT_DATES: Tuple[str, ...] = ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01",
                                      "2026-01-01", "2026-07-01")
ENSEMBLES: Dict[str, Tuple[str, ...]] = {
    "ens_linear": ("ridge_logistic", "ridge_reg", "stab_rank"),
    "ensemble": ("ridge_logistic", "hist_gbdt", "rf_shallow", "ridge_reg"),
}
REGRESSORS: Tuple[str, ...] = ("ridge_reg", "huber_reg")
TREE_MODELS: Tuple[str, ...] = ("hist_gbdt", "rf_shallow")
ML_ARCHITECTURES: Tuple[str, ...] = ("ridge_logistic", "elastic_net", "ridge_reg", "huber_reg", "stab_rank",
                                     "hist_gbdt", "rf_shallow", "ens_linear", "ensemble")
ML_DEFAULT_ARCHITECTURE = "ridge_logistic"
ML_WEIGHTINGS = ("none", "abs_r", "dead_zone")
ML_STABILITY_MODES = ("none", "soft", "hard")
ML_POPULATIONS = ("all", "nlp_pass", "veto_downweight")
ML_SIZERS = ("linear", "plateau", "natr_damped", "flat")
ML_RANDOM_STATE = 42
ML_MIN_TRAIN_EVENTS = 60            # below this a fold falls back to passthrough (tiny --symbols runs)
ML_MIN_SIZE, ML_MAX_SIZE = 0.75, 1.25
ML_STABILITY_BLOCKS = 3             # chronological sub-epochs inside a training fold
ML_STABILITY_SHRINK = 0.10          # soft weight = |mean IC| / (std IC + shrink)
ML_VETO_WEIGHT = 0.25               # training weight of NLP-vetoed events under "veto_downweight"
ML_DEAD_ZONE_R = 0.15               # |net_R| below this gets zero weight under "dead_zone"
ML_PLATEAU_Q = 2.0 / 3.0            # "plateau" sizer stops rising above this conviction rank
TARGET_CLIP = (-1.25, 2.0)          # y_reg = net_R clipped
WEIGHT_CLIP = (0.15, 2.0)           # "abs_r" sample weight = |net_R| clipped
TRAINABLE_EXITS = ("tp", "sl", "vertical", "trail")     # = triple_barrier_engine.LABELLED_EXITS
MARKET_TZ = "America/New_York"

ML_OUTPUT_COLUMNS = ["p_confirm", "ml_confirmed", "size_mult"]
ML_OOS_COLUMNS = ML_OUTPUT_COLUMNS + ["ml_score_rank", "ml_rank_q", "ml_threshold", "ml_fold",
                                      "sized_net_R", "sized_net_ret"]

# --------------------------------------------------------------------------------------
# Feature contract: everything here is known at signal_ts
# --------------------------------------------------------------------------------------
SCANNER_FEATURES: List[str] = [
    "zscore", "ou_score", "half_life_days", "beta", "rvol_z", "natr_14", "rsi_14", "gap_atr",
    "resid_ret_1d", "resid_ret_5d", "sector_ret_5d", "drop_from_high_atr", "rally_from_low_atr",
    "range_retracement_pct", "bar_close_pos", "bar_is_green",
]   # excluded on purpose: ou_b (monotone twin of half_life_days), retracement_50_atr (= 0.5 * drop_from_high_atr)
MACRO_FEATURES: List[str] = ["vix_level", "vix_zscore_20d"]
NLP_FEATURES: List[str] = [
    "has_news", "news_count_24h", "sentiment_score", "materiality_score", "novelty_score",
    "is_oversold_overreaction", "bad_news_absorption", "absorption_score",
]
INTERACTION_FEATURES: List[str] = ["overreaction_x_gap"]
CORE_FEATURES: List[str] = SCANNER_FEATURES + MACRO_FEATURES + NLP_FEATURES
ML_FEATURE_COLUMNS: List[str] = CORE_FEATURES + INTERACTION_FEATURES

# Long-horizon candidates (dual-sleeve Milestone 1). Continuous state only: no threshold flags, and
# nothing keyed to VIX >= 50 (zero design events - that trigger stays rule-based). They are built into
# the feature matrix whenever the events carry them, but they are NOT part of the default model:
# a formulation uses them only when its MLSpec.features names them (config.ML_EXTRA_FEATURES), and the
# default changes only if research/phase3_tournament.py --ablate-longterm clears the 2 SE rule on design.
LONGTERM_FEATURES: List[str] = [
    "drawdown_from_peak_252d", "drawdown_from_peak_504d", "days_since_peak_252d", "rebound_from_52w_low",
    "vix_pct_252d", "vix_rolling_max_20d",
]

# Removed from the model: binary flags whose cut-offs were read off design-sample outcome buckets.
# They are only built on request (legacy_flags=True) to reproduce the v1 baseline in research.
LEGACY_FLAG_FEATURES: List[str] = [
    "is_midday_sweet_spot", "is_open_or_late_slot", "vix_expansion_trap", "vix_capitulation_spike",
    "vix_crash_regime", "is_gap_down_sweet_spot", "is_mid_retracement",
]
LEGACY_V1_FEATURES: List[str] = CORE_FEATURES + LEGACY_FLAG_FEATURES + INTERACTION_FEATURES   # v1 column order

# Fixed neutral fills (constants, not fitted statistics, so filling cannot leak across folds).
_NEUTRAL_FILL: Dict[str, float] = {
    "rsi_14": 50.0, "bar_close_pos": 0.5, "beta": 1.0, "vix_level": 20.0,
    # long-horizon candidates: "at the peak / at the low, median VIX percentile, calm VIX"
    "drawdown_from_peak_252d": 0.0, "drawdown_from_peak_504d": 0.0, "days_since_peak_252d": 0.0,
    "rebound_from_52w_low": 0.0, "vix_pct_252d": 0.5, "vix_rolling_max_20d": 20.0,
}


def build_feature_matrix(events: pd.DataFrame, legacy_flags: bool = False) -> pd.DataFrame:
    """Deterministic, NaN-safe feature matrix (ML_FEATURE_COLUMNS, float64) from candidate events,
    followed by whichever LONGTERM_FEATURES the events carry (files written before the dual-sleeve
    change have none; the default model does not use them either way).

    Row-wise only: no cross-sectional or fitted transforms, so a row's features are identical
    whether it is built alone (live) or inside a batch (backtest).
    """
    need = CORE_FEATURES + (["entry_slot"] if legacy_flags else [])
    missing = [c for c in need if c not in events.columns]
    if missing:
        raise KeyError(f"events frame is missing ML feature inputs: {missing}")
    raw = events[CORE_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    raw = raw.replace([np.inf, -np.inf], np.nan)
    gap = raw["gap_atr"]

    X = raw.copy()
    X["overreaction_x_gap"] = raw["is_oversold_overreaction"] * np.clip(-gap, 0.0, 3.0)
    columns = list(ML_FEATURE_COLUMNS)
    if legacy_flags:    # comparisons against NaN are False, so a missing input yields a 0.0 flag
        slot = pd.to_numeric(events["entry_slot"], errors="coerce")
        vix, vix_z, retr = raw["vix_level"], raw["vix_zscore_20d"], raw["range_retracement_pct"]
        X["is_midday_sweet_spot"] = slot.isin([1, 2, 3]).astype(float)
        X["is_open_or_late_slot"] = ((slot == 0) | (slot >= 4)).astype(float)
        X["vix_expansion_trap"] = ((vix_z > 0.5) & (vix_z <= 1.5)).astype(float)
        X["vix_capitulation_spike"] = ((vix_z > 1.5) & (vix <= 32.0)).astype(float)
        X["vix_crash_regime"] = (vix > 32.0).astype(float)
        X["is_gap_down_sweet_spot"] = (gap <= -0.25).astype(float)
        X["is_mid_retracement"] = ((retr > 0.40) & (retr <= 0.65)).astype(float)
        columns = list(LEGACY_V1_FEATURES)
    longterm = [c for c in LONGTERM_FEATURES if c in events.columns]
    for c in longterm:
        X[c] = pd.to_numeric(events[c], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    columns = columns + longterm

    n_nan = int(X.isna().sum().sum())
    if n_nan:
        bad = X.isna().sum()
        logger.warning("build_feature_matrix: filled %d NaN/inf cells with neutral constants %s",
                       n_nan, bad[bad > 0].to_dict())
    for col in X.columns:
        X[col] = X[col].fillna(_NEUTRAL_FILL.get(col, 0.0))
    return X[columns].astype(float)


def make_targets(net_R) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(y_cls, y_reg, |net_R| magnitude weight) from realised net R."""
    r = np.asarray(net_R, dtype=float)
    return (r > 0.0).astype(int), np.clip(r, *TARGET_CLIP), np.clip(np.abs(r), *WEIGHT_CLIP)


@dataclass(frozen=True)
class MLSpec:
    """One complete formulation of the ML layer. Every estimated quantity is fitted in-fold."""
    model: str = ML_DEFAULT_ARCHITECTURE
    features: Tuple[str, ...] = tuple(ML_FEATURE_COLUMNS)
    weighting: str = "abs_r"                       # sample weights by |net_R|: none | abs_r | dead_zone
    stability: str = "none"                        # in-fold temporal stability handling: none | soft | hard
    train_population: str = "all"                  # all | nlp_pass | veto_downweight
    decay_halflife_days: Optional[float] = None    # recency half-life of training weights (None = off)
    confirm_quantile: float = ML_CONFIRM_QUANTILE
    sizer: str = "linear"                          # linear | plateau | natr_damped | flat
    size_range: Tuple[float, float] = (ML_MIN_SIZE, ML_MAX_SIZE)
    random_state: int = ML_RANDOM_STATE

    def __post_init__(self) -> None:
        checks = ((self.model, ML_ARCHITECTURES, "model"), (self.weighting, ML_WEIGHTINGS, "weighting"),
                  (self.stability, ML_STABILITY_MODES, "stability"),
                  (self.train_population, ML_POPULATIONS, "train_population"), (self.sizer, ML_SIZERS, "sizer"))
        for value, allowed, name in checks:
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if not 0.0 <= self.confirm_quantile < 1.0:
            raise ValueError("confirm_quantile must be in [0, 1)")
        if not 0.0 <= self.size_range[0] <= self.size_range[1]:
            raise ValueError("need 0 <= min_size <= max_size")
        if self.decay_halflife_days is not None and self.decay_halflife_days <= 0:
            raise ValueError("decay_halflife_days must be positive or None")
        if not self.features:
            raise ValueError("features is empty")


# --------------------------------------------------------------------------------------
# Splitters
# --------------------------------------------------------------------------------------
def _to_utc(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(values, dtype=object)), utc=True, errors="coerce"))


_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def _days(ts) -> np.ndarray:
    """Timestamps -> float days since the epoch (NaN for NaT); independent of the index resolution."""
    return np.asarray((pd.DatetimeIndex(ts) - _EPOCH) / pd.Timedelta(days=1), dtype=float)


@dataclass
class Fold:
    name: str
    kind: str                    # "cv" | "wf"
    train_idx: np.ndarray        # positions into the arrays handed to the splitter
    val_idx: np.ndarray
    val_start_ts: pd.Timestamp
    val_end_ts: pd.Timestamp
    n_purged: int = 0
    n_embargoed: int = 0


class PurgedEmbargoSplitter:
    """Blocked K-fold over chronologically ordered events with purging and a post-fold embargo.

    For a validation block spanning [val_start_ts, val_end_ts] = [min entry_ts, max exit_ts]:
        purge    training event i if (entry_ts_i <= val_end_ts) & (exit_ts_i >= val_start_ts)
        embargo  training event i if val_end_ts < entry_ts_i <= val_end_ts + embargo_days BDays
    """

    def __init__(self, n_splits: int = ML_CV_FOLDS, embargo_days: int = ML_EMBARGO_DAYS) -> None:
        if n_splits < 2 or embargo_days < 0:
            raise ValueError("n_splits must be >= 2 and embargo_days >= 0")
        self.n_splits = n_splits
        self.embargo_days = embargo_days

    def split(self, entry_ts, exit_ts) -> List[Fold]:
        entry, exit_ = _to_utc(entry_ts), _to_utc(exit_ts)
        if entry.hasnans or exit_.hasnans:
            raise ValueError("PurgedEmbargoSplitter needs a valid entry_ts and exit_ts for every event")
        n = len(entry)
        if n < self.n_splits:
            raise ValueError(f"cannot make {self.n_splits} folds from {n} events")
        order = np.lexsort((exit_.asi8, entry.asi8))      # chronological by entry, then exit
        folds: List[Fold] = []
        for k, block in enumerate(np.array_split(order, self.n_splits), start=1):
            is_val = np.zeros(n, dtype=bool)
            is_val[block] = True
            val_start, val_end = entry[block].min(), exit_[block].max()
            overlap = np.asarray((entry <= val_end) & (exit_ >= val_start)) & ~is_val
            embargo_end = val_end + pd.offsets.BDay(self.embargo_days)
            embargo = np.asarray((entry > val_end) & (entry <= embargo_end)) & ~is_val
            train = ~is_val & ~overlap & ~embargo
            folds.append(Fold(f"cv{k}", "cv", np.flatnonzero(train), np.sort(block), val_start, val_end,
                              int(overlap.sum()), int(embargo.sum())))
        return folds


class ExpandingWalkForward:
    """Refit on each date in `refit_dates`; score events whose signal falls before the next refit.

    Training set for a refit at fold_start_ts: every labelled event with exit_ts < fold_start_ts.
    Events still open at the refit date are dropped (their label is not known yet).
    """

    def __init__(self, refit_dates: Sequence[str] = ML_WF_REFIT_DATES, tz: str = MARKET_TZ) -> None:
        starts = sorted(pd.Timestamp(d).tz_localize(tz).tz_convert("UTC") for d in refit_dates)
        if not starts:
            raise ValueError("refit_dates is empty")
        self.starts = starts

    def split(self, signal_ts, entry_ts, exit_ts, predict_mask, train_mask) -> List[Fold]:
        signal, entry, exit_ = _to_utc(signal_ts), _to_utc(entry_ts), _to_utc(exit_ts)
        predict_mask, train_mask = np.asarray(predict_mask, bool), np.asarray(train_mask, bool)
        folds: List[Fold] = []
        for k, start in enumerate(self.starts):
            in_win = np.asarray(signal >= start)
            if k + 1 < len(self.starts):
                in_win &= np.asarray(signal < self.starts[k + 1])
            val = np.flatnonzero(predict_mask & in_win)
            if val.size == 0:
                continue
            known = np.asarray(exit_ < start)                       # NaT compares False
            open_at_refit = np.asarray(entry < start) & ~known
            folds.append(Fold(f"wf_{start.tz_convert(MARKET_TZ).date()}", "wf",
                              np.flatnonzero(train_mask & known), val, start, exit_[val].max(),
                              int((train_mask & open_at_refit).sum()), 0))
        return folds


def audit_folds(folds: Sequence[Fold], signal_ts, entry_ts, exit_ts, must_score, embargo_days: int) -> int:
    """Re-derive the no-leakage conditions from raw timestamps on the final index sets.

    Raises AssertionError on any breach; returns the number of folds that passed."""
    signal, entry, exit_ = _to_utc(signal_ts), _to_utc(entry_ts), _to_utc(exit_ts)
    seen = np.zeros(len(entry), dtype=int)
    for f in folds:
        tr, va = f.train_idx, f.val_idx
        if np.intersect1d(tr, va).size:
            raise AssertionError(f"[{f.name}] train and validation sets intersect")
        seen[va] += 1
        if tr.size == 0:
            continue
        if f.kind == "cv":
            vs, ve = entry[va].min(), exit_[va].max()
            if bool(((entry[tr] <= ve) & (exit_[tr] >= vs)).any()):
                raise AssertionError(f"[{f.name}] a training event overlaps the validation span")
            if bool(((entry[tr] > ve) & (entry[tr] <= ve + pd.offsets.BDay(embargo_days))).any()):
                raise AssertionError(f"[{f.name}] a training event sits inside the embargo window")
        elif not (exit_[tr].max() < f.val_start_ts <= signal[va].min()):
            raise AssertionError(f"[{f.name}] walk-forward training labels are not strictly before the fold")
    must = np.asarray(must_score, bool)
    if not (seen[must] == 1).all():
        raise AssertionError(f"{int((seen[must] != 1).sum())} events were not scored exactly once out-of-sample "
                             "(holdout signals before the first walk-forward refit date?)")
    return len(folds)


# --------------------------------------------------------------------------------------
# In-fold building blocks
# --------------------------------------------------------------------------------------
def _sklearn_version() -> Tuple[int, int]:
    import sklearn
    major, minor = sklearn.__version__.split(".")[:2]
    return int(major), int("".join(ch for ch in minor if ch.isdigit()) or 0)


def _logistic(C: float, l1_ratio: float, **kw):
    from sklearn.linear_model import LogisticRegression
    if _sklearn_version() >= (1, 8):     # `penalty` deprecated in 1.8 (removed in 1.10): l1_ratio alone sets the mix
        return LogisticRegression(C=C, l1_ratio=l1_ratio, **kw)
    if l1_ratio == 0.0:
        return LogisticRegression(C=C, penalty="l2", **kw)
    return LogisticRegression(C=C, penalty="elasticnet", l1_ratio=l1_ratio, **kw)


def make_estimator(name: str, random_state: int = ML_RANDOM_STATE):
    """Bare regularised estimator; linear ones expect robust-scaled inputs (the fold fit does the scaling)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import HuberRegressor, Ridge
    if name == "ridge_logistic":
        return _logistic(0.08, 0.0, max_iter=1000, random_state=random_state)
    if name == "elastic_net":
        return _logistic(0.12, 0.5, solver="saga", max_iter=2000, random_state=random_state)
    if name == "ridge_reg":
        return Ridge(alpha=100.0)
    if name == "huber_reg":
        return HuberRegressor(epsilon=1.35, alpha=100.0, max_iter=1000)
    if name == "hist_gbdt":
        return HistGradientBoostingClassifier(max_depth=2, min_samples_leaf=25, l2_regularization=10.0,
                                              learning_rate=0.03, max_iter=80, random_state=random_state)
    if name == "rf_shallow":
        return RandomForestClassifier(n_estimators=300, max_depth=2, min_samples_leaf=25, max_features="sqrt",
                                      random_state=random_state)
    raise ValueError(f"unknown estimator '{name}'")


def _raw_score(est, X: np.ndarray) -> np.ndarray:
    return est.predict_proba(X)[:, 1] if hasattr(est, "predict_proba") else np.asarray(est.predict(X), float)


def _ecdf_rank(ref_sorted: np.ndarray, x) -> np.ndarray:
    """Mid-rank of x in the empirical CDF of ref_sorted, in [0, 1]."""
    x = np.asarray(x, dtype=float)
    if ref_sorted.size == 0:
        return np.full(x.shape, 0.5)
    lo = np.searchsorted(ref_sorted, x, side="left")
    hi = np.searchsorted(ref_sorted, x, side="right")
    return (lo + hi) / (2.0 * ref_sorted.size)


def _robust_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Median / IQR of each column (same statistics as sklearn's RobustScaler defaults)."""
    q75, q25 = np.percentile(X, [75.0, 25.0], axis=0)
    scale = q75 - q25
    scale[scale < 10 * np.finfo(float).eps] = 1.0
    return np.median(X, axis=0), scale


def _rank_ic(X: np.ndarray, r: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted correlation of every column's RANK with the clipped net R VALUE (0.0 for a constant column).

    The outcome is deliberately not ranked. Stop-loss exits all sit at gross -1.0 R and take-profits at
    +1.6 R; the 5 bps/side cost is 0.08 / natr_14 in R, so inside those tied clusters net_R is a strictly
    increasing function of natr_14. Ranking net_R turns that 0.01-0.05 R cost difference into a large
    spurious rank IC for natr_14 (design: +0.17 against net_R, +0.02 against gross R).
    """
    R = pd.DataFrame(X).rank().to_numpy()
    rr = np.clip(np.asarray(r, dtype=float), *TARGET_CLIP)
    w = w / w.sum() if w.sum() > 0 else np.full(len(r), 1.0 / len(r))
    dx, dr = R - (w[:, None] * R).sum(0), rr - (w * rr).sum()
    den = np.sqrt((w[:, None] * dx ** 2).sum(0) * (w * dr ** 2).sum())
    cov = (w[:, None] * dx * dr[:, None]).sum(0)
    return np.where(den > 0, cov / np.where(den > 0, den, 1.0), 0.0)


def stability_profile(X: np.ndarray, r: np.ndarray, order_key: np.ndarray, w: Optional[np.ndarray] = None,
                      n_blocks: int = ML_STABILITY_BLOCKS) -> Dict[str, np.ndarray]:
    """Per-feature rank IC over chronological sub-epochs of ONE training fold.

    soft  = |mean IC| / (std IC + ML_STABILITY_SHRINK): features whose IC wanders across sub-epochs are damped.
    hard  = 1 where the IC keeps the same sign in every sub-epoch, else 0.
    """
    w = np.ones(len(r)) if w is None else np.asarray(w, float)
    order = np.argsort(order_key, kind="stable")
    ics = np.vstack([_rank_ic(X[b], r[b], w[b]) for b in np.array_split(order, n_blocks)])
    mean, std = ics.mean(axis=0), ics.std(axis=0, ddof=1)
    consistent = (np.sign(ics) == np.sign(mean)).all(axis=0) & (mean != 0)
    return {"ic_full": _rank_ic(X, r, w), "mean": mean, "std": std,
            "soft": np.abs(mean) / (std + ML_STABILITY_SHRINK), "hard": consistent.astype(float)}


# --------------------------------------------------------------------------------------
# Stage 1 / Stage 2
# --------------------------------------------------------------------------------------
class SignalConfirmationModel:
    """Stage 1. Conviction score + training-quantile gate (inactive = passthrough, confirms everything).

    score: the model's own output for a single model (probability or expected R); for an ensemble the
    equal-weighted mean of each component's percentile rank in its own training-score distribution.
    """

    def __init__(self, spec: Optional[MLSpec] = None, active: bool = False) -> None:
        self.spec = spec or MLSpec()
        self.active = active
        self._center = self._scale = None
        self._components: List[Tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], np.ndarray]] = []
        self._ref = np.array([], dtype=float)
        self.column_weights_: Optional[np.ndarray] = None
        self.train_scores_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None

    # -- fitting ----------------------------------------------------------------------
    def fit(self, X, net_R, base_weight=None, order_key=None) -> "SignalConfirmationModel":
        """X: (n, len(spec.features)) training rows; base_weight: recency / population weights;
        order_key: anything that sorts the rows chronologically (entry time)."""
        if not self.active:
            return self
        spec = self.spec
        Xa, r = np.asarray(X, dtype=float), np.asarray(net_R, dtype=float)
        n, p = Xa.shape
        bw = np.ones(n) if base_weight is None else np.asarray(base_weight, dtype=float)
        key = np.arange(n) if order_key is None else np.asarray(order_key, dtype=float)
        y_cls, y_reg, mag = make_targets(r)
        w_cls = bw * {"none": np.ones(n), "abs_r": mag,          # sample weight of every fitted estimator
                      "dead_zone": (np.abs(r) >= ML_DEAD_ZONE_R).astype(float)}[spec.weighting]

        names = ENSEMBLES.get(spec.model, (spec.model,))
        prof = stability_profile(Xa, r, key, bw) if (spec.stability != "none" or "stab_rank" in names) else None
        colw = np.ones(p)
        if spec.stability != "none":
            raw = prof[spec.stability]
            colw = raw / raw.max() if raw.max() > 0 else np.ones(p)     # nothing stable -> keep everything
        keep = colw > 0
        self.column_weights_ = colw
        self._center, self._scale = _robust_fit(Xa)
        Z = (Xa - self._center) / self._scale

        self._components = []
        for name in names:
            if name == "stab_rank":
                fn = self._fit_rank_score(Xa, prof)
            elif name in TREE_MODELS:                    # trees are scale-free: only the hard filter applies
                est = make_estimator(name, spec.random_state)
                est.fit(Xa[:, keep], y_cls, sample_weight=w_cls)
                fn = (lambda est, keep: lambda Xa_, Z_: _raw_score(est, Xa_[:, keep]))(est, keep)
            else:                                        # linear: column weight = feature-specific shrinkage
                est = make_estimator(name, spec.random_state)
                est.fit(Z[:, keep] * colw[keep], y_reg if name in REGRESSORS else y_cls, sample_weight=w_cls)
                fn = (lambda est, keep, cw: lambda Xa_, Z_: _raw_score(est, Z_[:, keep] * cw))(est, keep, colw[keep])
            self._components.append((fn, np.sort(fn(Xa, Z))))
        self.train_scores_ = self._score_arrays(Xa, Z)
        self._ref = np.sort(self.train_scores_)
        self.threshold_ = float(np.quantile(self.train_scores_, spec.confirm_quantile))
        return self

    def _fit_rank_score(self, Xa: np.ndarray, prof: Dict[str, np.ndarray]):
        """Stability-weighted linear rank score: sum_j w_j * sign_j * (ECDF_j(x_j) - 0.5), nothing else fitted."""
        mode = self.spec.stability
        base = prof["ic_full"] if mode == "none" else prof["mean"]
        w = np.abs(base) if mode == "none" else (prof["soft"] if mode == "soft" else np.abs(base) * prof["hard"])
        if w.sum() <= 0:
            w = np.abs(prof["ic_full"])
        if w.sum() <= 0:
            w = np.ones(len(base))
        w, sign, cols = w / w.sum(), np.sign(base), [np.sort(Xa[:, j]) for j in range(Xa.shape[1])]

        def score(Xa_: np.ndarray, Z_: np.ndarray) -> np.ndarray:
            out = np.zeros(len(Xa_))
            for j in np.flatnonzero(w > 0):
                out += w[j] * sign[j] * (_ecdf_rank(cols[j], Xa_[:, j]) - 0.5)
            return out
        return score

    # -- scoring ----------------------------------------------------------------------
    def _score_arrays(self, Xa: np.ndarray, Z: np.ndarray) -> np.ndarray:
        if len(self._components) == 1:
            return self._components[0][0](Xa, Z)
        return np.mean([_ecdf_rank(ref, fn(Xa, Z)) for fn, ref in self._components], axis=0)

    def score(self, X) -> np.ndarray:
        Xa = np.asarray(X, dtype=float)
        if not self.active:
            return np.ones(len(Xa))
        if not self._components:
            raise RuntimeError("SignalConfirmationModel is not fitted")
        return self._score_arrays(Xa, (Xa - self._center) / self._scale)

    def rank(self, scores) -> np.ndarray:
        """Percentile of a score in the training fold's score distribution (comparable across folds)."""
        return _ecdf_rank(self._ref, scores)

    def predict_proba(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.score(X[list(self.spec.features)]), index=X.index, name="p_confirm")

    def confirm(self, X: pd.DataFrame) -> pd.Series:
        s = self.predict_proba(X)
        return (s >= self.threshold_ if self.active else s > 0).rename("ml_confirmed")


class MetaPositionSizer:
    """Stage 2. Conviction multiplier for confirmed events, 0.0 for rejected ones.

    q = rank of the score among the training fold's CONFIRMED scores, then
        linear       lo + (hi - lo) * q
        plateau      linear up to q = ML_PLATEAU_Q, flat above it (no extra size for the extreme top tail)
        natr_damped  linear * (1.15 - 0.30 * natr rank in the training fold's confirmed events)
        flat         1.0
    The map is rescaled (inside the [lo, hi] clip) so the training fold's confirmed events average exactly
    1.00x. Inactive = passthrough (base_size for every confirmed event)."""

    def __init__(self, active: bool = False, mode: str = "linear", size_range: Tuple[float, float] = (ML_MIN_SIZE, ML_MAX_SIZE),
                 base_size: float = 1.0) -> None:
        if mode not in ML_SIZERS:
            raise ValueError(f"mode must be one of {ML_SIZERS}")
        self.active, self.mode, self.base_size = active, mode, base_size
        self.min_size, self.max_size = size_range
        self._ref = np.array([], dtype=float)
        self._natr_ref = np.array([], dtype=float)
        self._norm = 1.0

    def _raw(self, scores, natr) -> np.ndarray:
        q = _ecdf_rank(self._ref, scores)
        lo, hi = self.min_size, self.max_size
        if self.mode == "flat":
            return np.ones(len(q))
        if self.mode == "plateau":
            return lo + (hi - lo) * np.minimum(q, ML_PLATEAU_Q) / ML_PLATEAU_Q
        mult = lo + (hi - lo) * q
        if self.mode == "natr_damped":
            mult = mult * (1.15 - 0.30 * _ecdf_rank(self._natr_ref, natr))
        return mult

    def fit(self, confirmed_train_scores, confirmed_train_natr=None) -> "MetaPositionSizer":
        self._ref = np.sort(np.asarray(confirmed_train_scores, dtype=float))
        natr = np.zeros(len(self._ref)) if confirmed_train_natr is None else np.asarray(confirmed_train_natr, float)
        self._natr_ref = np.sort(natr)
        self._norm = 1.0
        if len(self._ref) and self.mode != "flat" and self.min_size <= 1.0 <= self.max_size:
            raw = self._raw(confirmed_train_scores, natr)
            mean = lambda k: float(np.mean(np.clip(raw * k, self.min_size, self.max_size)))
            if abs(mean(1.0) - 1.0) > 1e-12:            # bisection: clipped mean is monotone in the scale k
                lo_k, hi_k = 0.25, 4.0
                for _ in range(60):
                    mid = 0.5 * (lo_k + hi_k)
                    lo_k, hi_k = (mid, hi_k) if mean(mid) < 1.0 else (lo_k, mid)
                self._norm = 0.5 * (lo_k + hi_k)
        return self

    def rank(self, scores) -> np.ndarray:
        return _ecdf_rank(self._ref, scores)

    def size(self, scores, confirmed, natr=None) -> np.ndarray:
        confirmed = np.asarray(confirmed, dtype=bool)
        if not self.active:
            return np.where(confirmed, self.base_size, 0.0)
        natr = np.zeros(len(confirmed)) if natr is None else np.asarray(natr, dtype=float)
        mult = self._raw(scores, natr) * self._norm
        if self.mode != "flat":
            mult = np.clip(mult, self.min_size, self.max_size)
        return np.where(confirmed, mult, 0.0)


# --------------------------------------------------------------------------------------
# Fold scoring (shared by MLPipeline and the research harness)
# --------------------------------------------------------------------------------------
@dataclass
class MLData:
    """Arrays the fold loop needs, aligned to the events frame."""
    X: pd.DataFrame                 # build_feature_matrix output (optionally with the legacy flags)
    net_R: np.ndarray
    signal: pd.DatetimeIndex
    entry: pd.DatetimeIndex
    exit_: pd.DatetimeIndex
    t_days: np.ndarray              # entry time, days since epoch
    exit_days: np.ndarray
    nlp_pass: np.ndarray
    natr: np.ndarray
    period: np.ndarray
    scoreable: np.ndarray           # has an [entry_ts, exit_ts] span
    trainable: np.ndarray           # labelled (tp / sl / vertical)


def prepare_data(events: pd.DataFrame, design_end: Optional[str] = None, legacy_flags: bool = False) -> MLData:
    net_R = pd.to_numeric(events["net_R"], errors="coerce").to_numpy(dtype=float)
    signal, entry, exit_ = _to_utc(events["signal_ts"]), _to_utc(events["entry_ts"]), _to_utc(events["exit_ts"])
    scoreable = np.asarray(entry.notna() & exit_.notna())
    trainable = events["exit_reason"].isin(TRAINABLE_EXITS).to_numpy() & scoreable & np.isfinite(net_R)
    nlp = events["nlp_pass"].astype(bool).to_numpy() if "nlp_pass" in events.columns else np.ones(len(events), bool)
    X = build_feature_matrix(events, legacy_flags=legacy_flags)
    return MLData(X, net_R, signal, entry, exit_, _days(entry), _days(exit_), nlp, X["natr_14"].to_numpy(float),
                  _period_labels(events, design_end), scoreable, trainable)


def make_folds(data: MLData, n_splits: int = ML_CV_FOLDS, embargo_days: int = ML_EMBARGO_DAYS,
               wf_refit_dates: Sequence[str] = ML_WF_REFIT_DATES) -> List[Fold]:
    """Design purged CV folds + holdout walk-forward folds, audited. Indices are full-frame positions."""
    is_design = (data.period == "design") & data.scoreable
    is_holdout = (data.period == "holdout") & data.scoreable
    folds: List[Fold] = []
    d_pos = np.flatnonzero(is_design)
    if d_pos.size >= n_splits:
        for f in PurgedEmbargoSplitter(n_splits, embargo_days).split(data.entry[d_pos], data.exit_[d_pos]):
            f.train_idx, f.val_idx = d_pos[f.train_idx], d_pos[f.val_idx]
            f.train_idx = f.train_idx[data.trainable[f.train_idx]]
            folds.append(f)
    elif d_pos.size:
        # Fewer design events than folds (tiny --symbols runs, Sleeve 2's rare triggers): one fold with an
        # empty training set, so every row is still scored exactly once and score_folds leaves it as
        # passthrough (confirm all, 1.0x) instead of fitting on a handful of events.
        folds.append(Fold("cv_all", "cv", np.array([], dtype=np.int64), d_pos,
                          data.entry[d_pos].min(), data.exit_[d_pos].max()))
    if is_holdout.any():
        folds += ExpandingWalkForward(wf_refit_dates).split(data.signal, data.entry, data.exit_, is_holdout,
                                                            data.trainable)
    audit_folds(folds, data.signal, data.entry, data.exit_, is_design | is_holdout, embargo_days)
    return folds


def _training_rows(spec: MLSpec, data: MLData, train_idx: np.ndarray, span: Tuple[float, float]):
    """Rows + base weights for one fit. span = (start, end) of the period being predicted, in days;
    recency decay uses each training event's distance to that span (for walk-forward: its age)."""
    rows = train_idx[data.nlp_pass[train_idx]] if spec.train_population == "nlp_pass" else train_idx
    bw = np.ones(rows.size)
    if spec.train_population == "veto_downweight":
        bw[~data.nlp_pass[rows]] = ML_VETO_WEIGHT
    if spec.decay_halflife_days:
        t = data.t_days[rows]
        dist = np.maximum(0.0, np.maximum(span[0] - t, t - span[1]))
        bw = bw * 0.5 ** (dist / spec.decay_halflife_days)
    return rows, bw


def fit_stages(spec: MLSpec, data: MLData, train_idx: np.ndarray, span: Tuple[float, float],
               min_train: int = ML_MIN_TRAIN_EVENTS):
    """Fit Stage 1 + Stage 2 on one training set. Returns (model1, model2, n_rows) or None if unusable."""
    rows, bw = _training_rows(spec, data, train_idx, span)
    r = data.net_R[rows]
    if rows.size < min_train or np.unique(r > 0).size < 2:
        return None
    cols = _feature_positions(spec, data)
    Xtr = data.X.to_numpy(dtype=float)[np.ix_(rows, cols)]
    m1 = SignalConfirmationModel(spec, active=True).fit(Xtr, r, bw, data.t_days[rows])
    conf = m1.train_scores_ >= m1.threshold_
    m2 = MetaPositionSizer(True, spec.sizer, spec.size_range).fit(m1.train_scores_[conf], data.natr[rows][conf])
    return m1, m2, int(rows.size)


def _feature_positions(spec: MLSpec, data: MLData) -> List[int]:
    missing = [c for c in spec.features if c not in data.X.columns]
    if missing:
        raise KeyError(f"the events carry no {missing}: re-run main.py to export the long-term features "
                       "before using them in a formulation")
    return [data.X.columns.get_loc(c) for c in spec.features]


def predict_stages(spec: MLSpec, m1: SignalConfirmationModel, m2: MetaPositionSizer, data: MLData,
                   idx: np.ndarray) -> Dict[str, np.ndarray]:
    cols = _feature_positions(spec, data)
    score = m1.score(data.X.to_numpy(dtype=float)[np.ix_(idx, cols)])
    confirmed = score >= m1.threshold_
    return {"score": score, "score_rank": m1.rank(score), "confirmed": confirmed,
            "q": np.where(confirmed, m2.rank(score), np.nan), "size": m2.size(score, confirmed, data.natr[idx])}


def score_folds(spec: MLSpec, data: MLData, folds: Sequence[Fold]) -> Tuple[Dict[str, np.ndarray], List[dict]]:
    """Out-of-sample outputs for every validation row of every fold, plus a per-fold log."""
    n = len(data.net_R)
    out = {"score": np.full(n, np.nan), "score_rank": np.full(n, np.nan), "confirmed": np.zeros(n, dtype=bool),
           "q": np.full(n, np.nan), "size": np.zeros(n), "threshold": np.full(n, np.nan),
           "fold": np.full(n, "unscored", dtype=object)}
    logs: List[dict] = []
    for f in folds:
        va = f.val_idx
        span = (_days([f.val_start_ts])[0], _days([f.val_end_ts])[0] if f.kind == "cv" else np.inf)
        log = {"fold": f.name, "kind": f.kind, "val_start": str(f.val_start_ts), "val_end": str(f.val_end_ts),
               "n_val": int(va.size), "n_train": int(f.train_idx.size), "n_purged": f.n_purged,
               "n_embargoed": f.n_embargoed, "fitted": False}
        fitted = fit_stages(spec, data, f.train_idx, span)
        if fitted is None:
            logger.warning("[%s] too few usable training events - fold left as passthrough (1.0x)", f.name)
            out["score"][va], out["confirmed"][va], out["size"][va] = 1.0, True, 1.0
            out["fold"][va] = f.name + "_passthrough"
        else:
            m1, m2, n_fit = fitted
            p = predict_stages(spec, m1, m2, data, va)
            for k in ("score", "score_rank", "confirmed", "q", "size"):
                out[k][va] = p[k]
            out["threshold"][va], out["fold"][va] = m1.threshold_, f.name
            log.update(fitted=True, n_fit=n_fit, threshold=round(m1.threshold_, 6),
                       val_confirm_rate=float(p["confirmed"].mean()),
                       val_avg_size=float(p["size"][p["confirmed"]].mean()) if p["confirmed"].any() else np.nan)
        logs.append(log)
    return out, logs


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------
class MLPipeline:
    def __init__(self, use_ml: bool = False, spec: Optional[MLSpec] = None, embargo_days: int = ML_EMBARGO_DAYS,
                 n_splits: int = ML_CV_FOLDS, wf_refit_dates: Sequence[str] = ML_WF_REFIT_DATES,
                 design_end: Optional[str] = None, compare: Sequence[str] = ()) -> None:
        self.use_ml = use_ml
        self.spec = spec or MLSpec()
        self.embargo_days = embargo_days
        self.n_splits = n_splits
        self.wf_refit_dates = tuple(wf_refit_dates)
        self.design_end = design_end
        self.compare = tuple(compare)                       # extra models scored on DESIGN folds only
        self.model1 = SignalConfirmationModel(self.spec, active=False)
        self.model2 = MetaPositionSizer(False)
        self.folds_: List[Fold] = []
        self.fold_log_: List[dict] = []
        self.design_oof_: Optional[pd.DataFrame] = None     # per-model design OOF score/gate/size (compare only)
        self.report_: dict = {}

    def feature_matrix(self, events: pd.DataFrame) -> pd.DataFrame:
        return build_feature_matrix(events)

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        """Passthrough placeholders (confirm all, 1.0x) so the barrier engine labels every candidate.

        With use_ml=True the real gate needs those labels: call run_oos() on the labelled events
        (backtest) or fit() + predict() (live)."""
        out = events.copy()
        out["p_confirm"] = 1.0
        out["ml_confirmed"] = True
        out["size_mult"] = 1.0
        return out

    def fit(self, labelled_events: pd.DataFrame) -> "MLPipeline":
        """Fit both stages on every non-censored event (the model a live / QC deployment would carry)."""
        data = prepare_data(labelled_events, design_end="2100-01-01")
        rows = np.flatnonzero(data.trainable)
        fitted = fit_stages(self.spec, data, rows, (float(np.nanmax(data.t_days[rows])), np.inf), min_train=2)
        if fitted is None:
            raise ValueError("not enough labelled events to fit the ML layer")
        self.model1, self.model2, _ = fitted
        return self

    def predict(self, events: pd.DataFrame) -> pd.DataFrame:
        """Score new candidates with the fitted stages (features only; no outcome columns needed)."""
        if not self.model1.active:
            raise RuntimeError("MLPipeline.fit() has not been called")
        out = events.copy()
        X = build_feature_matrix(out)
        score = self.model1.score(X[list(self.spec.features)].to_numpy(dtype=float))
        confirmed = score >= self.model1.threshold_
        out["p_confirm"], out["ml_confirmed"] = score, confirmed
        out["size_mult"] = self.model2.size(score, confirmed, X["natr_14"].to_numpy(dtype=float))
        out["ml_score_rank"] = self.model1.rank(score)
        out["ml_rank_q"] = np.where(confirmed, self.model2.rank(score), np.nan)
        out["ml_threshold"] = self.model1.threshold_
        return out

    def run_oos(self, events: pd.DataFrame) -> pd.DataFrame:
        """Design purged/embargoed CV + holdout expanding walk-forward. Returns events + ML_OOS_COLUMNS."""
        ev = events.copy()
        data = prepare_data(ev, self.design_end)
        folds = make_folds(data, self.n_splits, self.embargo_days, self.wf_refit_dates)
        out, self.fold_log_ = score_folds(self.spec, data, folds)
        for log in self.fold_log_:
            logger.info("[%s] train %d (purged %d, embargoed %d) -> val %d | gate %.4f | confirmed %.1f%%",
                        log["fold"], log.get("n_fit", log["n_train"]), log["n_purged"], log["n_embargoed"],
                        log["n_val"], log.get("threshold", np.nan), 100 * log.get("val_confirm_rate", np.nan))

        ev["p_confirm"], ev["ml_confirmed"], ev["size_mult"] = out["score"], out["confirmed"], out["size"]
        ev["ml_score_rank"], ev["ml_rank_q"] = out["score_rank"], out["q"]
        ev["ml_threshold"], ev["ml_fold"] = out["threshold"], out["fold"]
        ev["sized_net_R"] = out["size"] * data.net_R
        ev["sized_net_ret"] = out["size"] * pd.to_numeric(ev["net_ret"], errors="coerce").to_numpy(dtype=float)

        self.folds_ = folds
        self.design_oof_ = None
        if self.compare:        # design folds only, so the holdout is never used to choose a model
            cv = [f for f in folds if f.kind == "cv"]
            cols = {}
            for name in dict.fromkeys((self.spec.model,) + self.compare):
                o = out if name == self.spec.model else score_folds(_replace(self.spec, model=name), data, cv)[0]
                for k in ("score", "confirmed", "size"):
                    cols[f"{name}__{k}"] = np.where(data.period == "design", np.asarray(o[k], dtype=float), np.nan)
            self.design_oof_ = pd.DataFrame(cols, index=ev.index)
        self.report_ = build_ml_report(ev, self)
        return ev


def _replace(spec: MLSpec, **changes) -> MLSpec:
    import dataclasses
    return dataclasses.replace(spec, **changes)


def spec_from_config(cfg, **overrides) -> MLSpec:
    """MLSpec from config.py's ML_* knobs (module defaults where a knob is absent)."""
    excluded = set(getattr(cfg, "ML_EXCLUDE_FEATURES", ()))
    extra = [c for c in getattr(cfg, "ML_EXTRA_FEATURES", ()) if c not in ML_FEATURE_COLUMNS]
    unknown = [c for c in extra if c not in LONGTERM_FEATURES]
    if unknown:
        raise ValueError(f"ML_EXTRA_FEATURES must come from LONGTERM_FEATURES, got {unknown}")
    kw = dict(
        model=getattr(cfg, "ML_ARCHITECTURE", ML_DEFAULT_ARCHITECTURE),
        features=tuple(c for c in ML_FEATURE_COLUMNS + extra if c not in excluded),
        weighting=getattr(cfg, "ML_WEIGHTING", "abs_r"),
        stability=getattr(cfg, "ML_STABILITY", "none"),
        train_population=getattr(cfg, "ML_TRAIN_POPULATION", "all"),
        decay_halflife_days=getattr(cfg, "ML_DECAY_HALFLIFE_DAYS", None),
        confirm_quantile=getattr(cfg, "ML_CONFIRM_QUANTILE", ML_CONFIRM_QUANTILE),
        sizer=getattr(cfg, "ML_SIZER", "linear"),
        size_range=(getattr(cfg, "ML_MIN_SIZE", ML_MIN_SIZE), getattr(cfg, "ML_MAX_SIZE", ML_MAX_SIZE)),
        random_state=getattr(cfg, "RANDOM_SEED", ML_RANDOM_STATE),
    )
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return MLSpec(**kw)


def pipeline_from_config(cfg, use_ml: bool, compare: Sequence[str] = (), embargo_days: Optional[int] = None,
                         **overrides) -> MLPipeline:
    """embargo_days overrides config.ML_EMBARGO_DAYS (e.g. a longer embargo for multi-month labels)."""
    return MLPipeline(use_ml=use_ml, spec=spec_from_config(cfg, **overrides),
                      embargo_days=(embargo_days if embargo_days is not None
                                    else getattr(cfg, "ML_EMBARGO_DAYS", ML_EMBARGO_DAYS)),
                      n_splits=getattr(cfg, "ML_CV_FOLDS", ML_CV_FOLDS),
                      wf_refit_dates=getattr(cfg, "ML_WF_REFIT_DATES", ML_WF_REFIT_DATES),
                      design_end=getattr(cfg, "DESIGN_END", None), compare=compare)


def _period_labels(events: pd.DataFrame, design_end: Optional[str]) -> np.ndarray:
    if "period" in events.columns:
        return events["period"].astype(str).to_numpy()
    if design_end is None:
        raise KeyError("events have no 'period' column and no design_end was given")
    sess = _to_utc(events["signal_ts"]).tz_convert(MARKET_TZ).tz_localize(None).normalize()
    return np.where(sess <= pd.Timestamp(design_end).normalize(), "design", "holdout")


# --------------------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------------------
def _welch_t(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float((a.mean() - b.mean()) / se) if se > 0 else float("nan")


def _week_t(r: pd.Series, entry_ts: pd.Series) -> float:
    from backtest.triple_barrier_engine import cluster_t_stat
    week = _to_utc(entry_ts).tz_convert(MARKET_TZ).tz_localize(None).to_period("W").astype(str)
    return cluster_t_stat(pd.Series(r.to_numpy(float)), pd.Series(np.asarray(week)))


def evaluate_gate(df: pd.DataFrame, score, confirmed, size) -> dict:
    """Gate + sizer statistics on labelled events: equal-weighted (1.0x net_R) and conviction-sized."""
    from sklearn.metrics import roc_auc_score
    gross = df["R"] if "R" in df.columns else df["net_R"]     # IC target: gross R (see _rank_ic on why not net)
    d = pd.DataFrame({"r": pd.to_numeric(df["net_R"], errors="coerce").to_numpy(float),
                      "r_gross": pd.to_numeric(gross, errors="coerce").to_numpy(float),
                      "entry_ts": df["entry_ts"].to_numpy(), "fold": df["ml_fold"].to_numpy(),
                      "score": np.asarray(score, float), "conf": np.asarray(confirmed, float) > 0.5,
                      "size": np.asarray(size, float)})
    d = d[df["exit_reason"].isin(TRAINABLE_EXITS).to_numpy() & d["score"].notna().to_numpy()]
    if d.empty:
        return {"n": 0}
    aucs, ics = [], []
    for _, g in d.groupby("fold"):          # per fold: scores from different fold models are not pooled
        if g["r"].gt(0).nunique() == 2 and g["score"].nunique() > 1:
            aucs.append(roc_auc_score(g["r"] > 0, g["score"]))
            ics.append(g["score"].corr(g["r_gross"], method="spearman"))
    conf, rej = d[d["conf"]], d[~d["conf"]]
    sized = conf["size"] * conf["r"]
    tilt = (conf["size"] - conf["size"].mean()) * conf["r"]     # what the sizer adds over flat sizing
    out = {
        "n": int(len(d)), "base_R": float(d["r"].mean()), "base_t": _week_t(d["r"], d["entry_ts"]),
        "auc": float(np.mean(aucs)) if aucs else float("nan"), "ic": float(np.mean(ics)) if ics else float("nan"),
        "n_conf": int(len(conf)), "conf_rate": float(len(conf) / len(d)),
        "conf_win": float((conf["r"] > 0).mean()) if len(conf) else float("nan"),
        "conf_R": float(conf["r"].mean()) if len(conf) else float("nan"),
        "conf_t": _week_t(conf["r"], conf["entry_ts"]) if len(conf) else float("nan"),
        "rej_R": float(rej["r"].mean()) if len(rej) else float("nan"),
        "spread_t": _welch_t(conf["r"], rej["r"]),
        "sized_R": float(sized.mean()) if len(conf) else float("nan"),
        "sized_t": _week_t(sized, conf["entry_ts"]) if len(conf) else float("nan"),
        "avg_size": float(conf["size"].mean()) if len(conf) else float("nan"),
        "sizing_alpha_R": float(tilt.mean()) if len(conf) else float("nan"),
        "sizing_alpha_t": _week_t(tilt, conf["entry_ts"]) if len(conf) else float("nan"),
    }
    out["spread_R"] = out["conf_R"] - out["rej_R"]
    return out


def _tradeable(ev: pd.DataFrame) -> np.ndarray:
    """Events the pre-ML system would actually hold: non-overlapping and not NLP-vetoed."""
    m = np.ones(len(ev), dtype=bool)
    for c in ("base_taken", "nlp_pass"):
        if c in ev.columns:
            m &= ev[c].astype(bool).to_numpy()
    return m


def performance_ladder(ev: pd.DataFrame, period: np.ndarray) -> List[dict]:
    """Phase 1 -> +Phase 2 -> +Phase 3 confirmed -> +Phase 3 sized, per period (week-clustered t)."""
    from backtest.triple_barrier_engine import summarize
    base = ev["base_taken"].astype(bool).to_numpy() if "base_taken" in ev.columns else np.ones(len(ev), bool)
    trade, conf = _tradeable(ev), ev["ml_confirmed"].astype(bool).to_numpy()
    rows: List[dict] = []
    for name in ("design", "holdout"):
        m = period == name
        steps = (("Phase 1 only (base_taken)", m & base, "net_R"),
                 ("+ Phase 2 NLP (base_taken & nlp_pass)", m & trade, "net_R"),
                 ("+ Phase 3 confirmed (taken, 1.0x)", m & trade & conf, "net_R"),
                 ("+ Phase 3 meta-sized (taken, sized)", m & trade & conf, "sized_net_R"))
        for label, mask, col in steps:
            s = summarize(ev[mask], r_col=col)
            if s.get("n", 0):
                rows.append({"period": name, "stage": label, "n": s["n"], "win_rate": s["win_rate"],
                             "mean_R": s["mean_R"], "t_clust": s["t_week_clustered"], "PF": s["profit_factor"]})
        ok = ev["exit_reason"].isin(TRAINABLE_EXITS).to_numpy()
        c, r = ev.loc[m & trade & conf & ok, "net_R"], ev.loc[m & trade & ~conf & ok, "net_R"]
        if len(c) and len(r):
            rows.append({"period": name, "stage": "confirmed - rejected spread (Welch t)", "n": int(len(r)),
                         "win_rate": float("nan"), "mean_R": float(c.mean() - r.mean()), "t_clust": _welch_t(c, r),
                         "PF": float("nan")})
    return rows


def build_ml_report(ev: pd.DataFrame, pipe: MLPipeline) -> dict:
    import sklearn
    spec = pipe.spec
    period = _period_labels(ev, pipe.design_end)
    tradeable = _tradeable(ev)
    scored = ev["ml_fold"].astype(str).to_numpy() != "unscored"
    report = {
        "config": {"architecture": spec.model, "n_features": len(spec.features), "features": list(spec.features),
                   "weighting": spec.weighting, "stability": spec.stability,
                   "train_population": spec.train_population, "decay_halflife_days": spec.decay_halflife_days,
                   "confirm_quantile": spec.confirm_quantile, "sizer": spec.sizer, "size_range": list(spec.size_range),
                   "embargo_days": pipe.embargo_days, "cv_folds": pipe.n_splits,
                   "wf_refit_dates": list(pipe.wf_refit_dates)},
        "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "audit": {"folds_passed": len(pipe.folds_), "leakage_violations": 0,
                  "events_scored_oos": int(scored.sum()), "events_total": int(len(ev))},
        "folds": pipe.fold_log_, "ladder": performance_ladder(ev, period),
        "selected": {}, "design_quantiles": [], "design_oof": {},
    }
    for name in ("design", "holdout"):
        m = period == name
        for scope, mm in (("tradeable", m & tradeable), ("all_candidates", m)):
            g = ev[mm]
            if len(g):
                report["selected"][f"{name}_{scope}"] = evaluate_gate(g, g["p_confirm"], g["ml_confirmed"], g["size_mult"])
    # Quantile check (design OOF): outcome by position against the training-fold gate, with standard errors.
    is_design = period == "design"
    g = ev[is_design & tradeable & ev["exit_reason"].isin(TRAINABLE_EXITS).to_numpy() & ev["p_confirm"].notna().to_numpy()]
    bucket = np.where(~g["ml_confirmed"].to_numpy(bool), "rejected (below gate)",
                      np.where(g["ml_rank_q"] < 1 / 3, "confirmed q 0.00-0.33",
                               np.where(g["ml_rank_q"] < 2 / 3, "confirmed q 0.33-0.67", "confirmed q 0.67-1.00")))
    for b in sorted(set(bucket), key=lambda s: (s.startswith("confirmed"), s)):
        s = g[bucket == b]
        report["design_quantiles"].append({
            "bucket": b, "n": int(len(s)), "win_rate": float((s["net_R"] > 0).mean()), "mean_R": float(s["net_R"].mean()),
            "se_R": float(s["net_R"].std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else float("nan"),
            "avg_size": float(s["size_mult"].mean())})
    if pipe.design_oof_ is not None:
        design, d_trade, oof = ev[is_design], tradeable[is_design], pipe.design_oof_[is_design]
        for a in dict.fromkeys(c.split("__")[0] for c in oof.columns):
            s_, c_, z_ = (oof[f"{a}__{k}"].to_numpy(float) for k in ("score", "confirmed", "size"))
            report["design_oof"][a] = {"tradeable": evaluate_gate(design[d_trade], s_[d_trade], c_[d_trade], z_[d_trade]),
                                       "all_candidates": evaluate_gate(design, s_, c_, z_)}
    return report


def print_ml_report(report: dict) -> None:
    line = "=" * 108
    cfg = report["config"]
    print("\n" + line)
    print(f" PROJECT TRIDENT | Phase 3 ML layer | model '{cfg['architecture']}' | {cfg['n_features']} features | "
          f"weights {cfg['weighting']} | stability {cfg['stability']} | train on {cfg['train_population']} | "
          f"decay {cfg['decay_halflife_days']}")
    print(f" gate = training-fold q{cfg['confirm_quantile']:.2f} | sizer {cfg['sizer']} "
          f"{cfg['size_range'][0]:g}x-{cfg['size_range'][1]:g}x | sklearn {report['versions']['sklearn']}")
    print(line)

    def show(rows: List[dict], index, pct=(), r3=(), r2=()) -> None:
        if not rows:
            print("  (none)")
            return
        df = pd.DataFrame(rows).set_index(index)
        for cols_, mult, nd in ((pct, 100.0, 1), (r3, 1.0, 3), (r2, 1.0, 2)):
            for c in cols_:
                if c in df:
                    df[c] = (pd.to_numeric(df[c], errors="coerce") * mult).round(nd)
        print("\n".join("  " + s for s in df.to_string().splitlines()))

    aud = report["audit"]
    print(f"\n OUT-OF-SAMPLE PROTOCOL (design: {cfg['cv_folds']}-fold purged CV + {cfg['embargo_days']} BDay embargo"
          " | holdout: expanding walk-forward)")
    cols = ["fold", "val_start", "val_end", "n_val", "n_train", "n_purged", "n_embargoed", "threshold",
            "val_confirm_rate", "val_avg_size"]
    show([{c: (str(f.get(c))[:10] if c in ("val_start", "val_end") else f.get(c)) for c in cols}
          for f in report["folds"]], "fold", pct=("val_confirm_rate",), r3=("threshold",), r2=("val_avg_size",))
    print(f"  ALL {aud['folds_passed']} FOLDS PASSED ZERO-LEAKAGE AUDIT ({aud['leakage_violations']} violations) | "
          f"{aud['events_scored_oos']}/{aud['events_total']} events scored out-of-sample exactly once")

    print("\n PERFORMANCE LADDER (non-overlapping events; R = net R per unit of stop; t = week-clustered)")
    show(report["ladder"], ["period", "stage"], pct=("win_rate",), r3=("mean_R",), r2=("t_clust", "PF"))

    keep = ["n", "auc", "ic", "conf_rate", "base_R", "conf_R", "rej_R", "spread_R", "spread_t", "conf_t",
            "sized_R", "sized_t", "avg_size", "sizing_alpha_R", "sizing_alpha_t"]
    fmt = dict(pct=("conf_rate",), r3=("auc", "ic", "base_R", "conf_R", "rej_R", "spread_R", "sized_R", "sizing_alpha_R"),
               r2=("spread_t", "conf_t", "sized_t", "avg_size", "sizing_alpha_t"))
    print("\n GATE & SIZER - DESIGN OOF vs HOLDOUT WALK-FORWARD")
    show([{"sample": k, **{c: v.get(c) for c in keep}} for k, v in report["selected"].items() if v.get("n")],
         "sample", **fmt)
    print("  base_R = no ML gate | conf_R / rej_R = gate kept / dropped (1.0x) | sized_R = mean(size_mult * net_R)"
          " | sizing_alpha = sized - flat")
    print("  auc = P(net_R > 0) ranking | ic = Spearman(score, gross R), fold mean (net_R ranks carry a natr_14 cost artifact)")

    print("\n DESIGN OOF - CONVICTION BUCKETS (tradeable events; se_R = standard error of mean_R)")
    show(report["design_quantiles"], "bucket", pct=("win_rate",), r3=("mean_R", "se_R"), r2=("avg_size",))

    if report["design_oof"]:
        print("\n DESIGN OOF - MODEL COMPARISON (tradeable events; design only, never the holdout)")
        show([{"model": a, **{k: v["tradeable"].get(k) for k in keep}} for a, v in report["design_oof"].items()
              if v["tradeable"].get("n")], "model", **fmt)
    print(line)


# --------------------------------------------------------------------------------------
# Standalone entry point
# --------------------------------------------------------------------------------------
def _main(argv=None) -> int:
    import argparse
    import json
    import sys
    import time
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import config

    p = argparse.ArgumentParser(description="Project Trident - Phase 3 ML layer on a labelled events file")
    p.add_argument("--events", default=str(config.SIGNALS_DIR / "phase2_nlp_events.csv"))
    p.add_argument("--ml-arch", choices=list(ML_ARCHITECTURES), default=None, help="override config.ML_ARCHITECTURE")
    p.add_argument("--confirm-quantile", type=float, default=None, help="override config.ML_CONFIRM_QUANTILE")
    p.add_argument("--compare", action="store_true", help="also score every model family on the DESIGN folds")
    p.add_argument("--tag", default="phase3_ml")
    p.add_argument("--no-write", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)

    t0 = time.time()
    events = pd.read_csv(args.events)
    pipe = pipeline_from_config(config, use_ml=True, compare=ML_ARCHITECTURES if args.compare else (),
                                model=args.ml_arch, confirm_quantile=args.confirm_quantile)
    out = pipe.run_oos(events)
    out["taken"] = _tradeable(out) & out["ml_confirmed"].to_numpy(bool)
    print_ml_report(pipe.report_)
    if not args.no_write:
        config.SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
        ev_path = config.SIGNALS_DIR / f"{args.tag}_events.csv"
        out.to_csv(ev_path, index=False)
        s_path = config.SIGNALS_DIR / f"{args.tag}_summary.json"
        s_path.write_text(json.dumps({"ml": pipe.report_, "source_events": str(args.events)}, indent=2, default=str))
        print(f" wrote: {ev_path}\n        {s_path}")
    print(f" Phase 3 runtime {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
