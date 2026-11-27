"""
Project Trident v3b - causal market-regime signals built ONLY from SPY OHLC + CBOE VIX / VIX3M (no stock breadth),
so every signal is computable on 2007-2018 (pre-sample calibration) exactly as it is on 2019+.

Conventions (identical to features.statistical_regimes / features.market_regime):
  * a `*_close` series holds the value decided at the CLOSE of session t from bars <= t;
  * the ratio handed to OverlaySpec is `close_series.shift(1)` (applied at the OPEN of t+1): `to_session_ratio`.

Signal families (`signal_close(feat, macro, spec)` dispatches on spec["family"])
------------------------------------------------------------------------------
  ts_gate     trend-down (SPY < SMA_n, SMA_n falling over `slope_lookback`) AND VIX/VIX3M backwardation AND VIX above
              its 10-session SMA (or EMA); `soft_width` > 0 sizes linearly by backwardation depth instead of a step.
              Fallback when VIX3M is unavailable: the offline proxy log(VIX / SMA63(VIX)).
  asym_jm     2-state statistical Jump Model with an ASYMMETRIC jump penalty (lam_enter into BEAR, lam_exit out of it),
              states re-sorted by stress at every iteration so "enter" / "exit" are well defined, fit on velocity
              features only; expanding-window walk-forward refits, strictly causal online DP.
  logit       L2 logistic classifier of P(SPY falls >= dd_thr within `horizon` sessions after the next open | x_t);
              expanding refits with an embargo (no training label overlaps the decision date); ON when
              p > thr_mult x (crash base rate of the training rows used for that refit).
  cjm_gate    v3's walk-forward continuous jump model p_bear x I(VIX > EMA10 (or SMA10) of VIX).
  r2macro     reference only: v2 R2's BEAR_ACTIVE rule without stock breadth (SPY < SMA50, SMA50 falling, VIX >= 18,
              VIX > SMA10(VIX)) - lets the R2 idea be measured on 2007-2018 where no breadth exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from features.regime_features import CORE_FEATURE_COLS
from features.statistical_regimes import (CausalJumpModel, JumpModelParams, WalkForwardConfig, _dp_backtrace,
                                          _kmeanspp_centroids, _quantile_init_labels, _viterbi_online_causal,
                                          walk_forward_regime)

VELOCITY_COLS: Tuple[str, ...] = ("vix_impulse_10d", "d5_vix_curve", "ret_5d", "har_spread_w_m")
CLASSIFIER_COLS: Tuple[str, ...] = ("ret_5d", "ret_21d", "dd_vol_21d", "har_spread_w_m", "vrp_22d", "v3b_curve",
                                    "vix_impulse_10d", "d5_vix_curve")
FAMILIES = ("ts_gate", "asym_jm", "logit", "cjm_gate", "r2macro")


# --------------------------------------------------------------------------------------
# Extra causal features
# --------------------------------------------------------------------------------------
def add_v3b_features(feat: pd.DataFrame, macro: pd.DataFrame, use_vix3m: bool = True) -> pd.DataFrame:
    """Append v3b columns to compute_regime_features output (all causal, bars <= t).

    use_vix3m=False forces the offline proxy curve log(VIX / SMA63(VIX)) everywhere (fallback-sensitivity runs)."""
    f = feat.copy()
    vix = f["vix"].astype(float)
    if use_vix3m and "vix3m" in macro.columns and int(macro["vix3m"].notna().sum()) >= 63:
        v3 = macro["vix3m"].astype(float).reindex(f.index).ffill(limit=3)
        curve = np.log(vix / v3)
        curve = curve.where(curve.notna(), f["vix_curve_proxy"])
    else:
        curve = f["vix_curve_proxy"].copy()
    f["v3b_curve"] = curve
    f["d5_vix_curve"] = curve - curve.shift(5)
    f["vix_sma10"] = vix.rolling(10, min_periods=10).mean()
    f["vix_ema10"] = vix.ewm(span=10, adjust=False, min_periods=10).mean()
    return f


def _trend_down(close: pd.Series, n: int, slope_lookback: int) -> pd.Series:
    sma = close.rolling(n, min_periods=n).mean()
    return (close < sma) & ((sma / sma.shift(slope_lookback) - 1.0) < 0.0)


def _impulse(f: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "sma10":
        return f["vix"] > f["vix_sma10"]
    if kind == "ema10":
        return f["vix"] > f["vix_ema10"]
    if kind == "none":
        return pd.Series(True, index=f.index)
    raise ValueError(f"impulse must be sma10 | ema10 | none, got {kind!r}")


# --------------------------------------------------------------------------------------
# 1. Term-structure gate (and the R2 macro reference)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TSGateParams:
    curve_min: float = 0.0          # log(VIX / VIX3M) >= curve_min (0 = backwardation)
    soft_width: float = 0.0         # > 0: size ramps linearly from curve_min - soft_width to curve_min + soft_width
    trend_sma: int = 50
    slope_lookback: int = 10
    require_trend: bool = True
    impulse: str = "sma10"          # sma10 | ema10 | none


def ts_gate_close(f: pd.DataFrame, p: TSGateParams) -> pd.Series:
    curve = f["v3b_curve"]
    if p.soft_width > 0:
        s = ((curve - (p.curve_min - p.soft_width)) / (2.0 * p.soft_width)).clip(0.0, 1.0)
    else:
        s = (curve >= p.curve_min).astype(float)
    if p.require_trend:
        s = s * _trend_down(f["close"], p.trend_sma, p.slope_lookback).astype(float)
    s = s * _impulse(f, p.impulse).astype(float)
    return s.fillna(0.0).clip(0.0, 1.0)


def r2macro_close(f: pd.DataFrame, vix_min: float = 18.0) -> pd.Series:
    on = _trend_down(f["close"], 50, 10) & (f["vix"] >= vix_min) & (f["vix"] > f["vix_sma10"])
    return on.astype(float).fillna(0.0)


# --------------------------------------------------------------------------------------
# 2. Asymmetric Jump Model
# --------------------------------------------------------------------------------------
def asym_jump_matrix(lam_enter: float, lam_exit: float) -> np.ndarray:
    """Cost of moving prev -> cur between 2 states: [0 -> 1] = lam_enter (into BEAR), [1 -> 0] = lam_exit."""
    return np.array([[0.0, float(lam_enter)], [float(lam_exit), 0.0]], dtype=float)


class AsymJumpModel(CausalJumpModel):
    """Discrete 2-state Jump Model with an asymmetric penalty; state 1 is the higher-stress cluster at every iteration."""

    def __init__(self, lam_enter: float, lam_exit: float, n_init: int = 3, seed: int = 42, max_iter: int = 50):
        if lam_enter < 0 or lam_exit < 0:
            raise ValueError("jump penalties must be >= 0")
        super().__init__(JumpModelParams(n_states=2, mode="discrete", lam=float(max(lam_enter, lam_exit)),
                                         n_init=n_init, seed=seed, max_iter=max_iter))
        self.lam_enter = float(lam_enter)
        self.lam_exit = float(lam_exit)
        self.jump_mat_ = asym_jump_matrix(lam_enter, lam_exit)
        self._stress: Optional[np.ndarray] = None

    def _objective(self, loss: np.ndarray, path: np.ndarray) -> float:
        return float(loss[np.arange(len(path)), path].sum()) + float(self.jump_mat_[path[:-1], path[1:]].sum())

    def _solve_discrete_from(self, Z: np.ndarray, centroids0: np.ndarray):
        stress = self._stress
        centroids = centroids0.copy()
        prev_obj = np.inf
        for _ in range(self.params.max_iter):
            loss = self._point_losses(Z, centroids)
            path, _ = _dp_backtrace(loss, self.jump_mat_)
            obj = self._objective(loss, path)
            new_c = centroids.copy()
            mstress = np.empty(2)
            for k in range(2):
                msk = path == k
                if msk.any():
                    new_c[k] = Z[msk].mean(axis=0)
                    mstress[k] = float(stress[msk].mean())
                else:
                    new_c[k] = Z[int(np.argmax(loss.min(axis=1)))]
                    mstress[k] = np.inf if k == 1 else -np.inf
            centroids = new_c[np.argsort(mstress, kind="mergesort")]
            if abs(prev_obj - obj) <= self.params.tol * max(1.0, abs(prev_obj)):
                break
            prev_obj = obj
        loss = self._point_losses(Z, centroids)
        path, _ = _dp_backtrace(loss, self.jump_mat_)
        return centroids, np.eye(2)[path], self._objective(loss, path)

    def fit(self, Z: np.ndarray, stress_scores: np.ndarray, warm_model=None) -> "AsymJumpModel":
        Z = np.asarray(Z, dtype=float)
        self._stress = np.asarray(stress_scores, dtype=float)
        rng = np.random.default_rng(self.params.seed)
        inits = []
        if warm_model is not None and getattr(warm_model, "centroids_", None) is not None:
            inits.append(warm_model.centroids_.copy())
        lbl = _quantile_init_labels(self._stress, 2)
        inits.append(np.vstack([Z[lbl == k].mean(axis=0) if np.any(lbl == k) else Z[0] for k in range(2)]))
        while len(inits) < max(2, self.params.n_init):
            inits.append(_kmeanspp_centroids(Z, 2, rng, greedy=(len(inits) % 2 == 0)))
        best, best_obj = None, np.inf
        for c0 in inits:
            c, _, obj = self._solve_discrete_from(Z, c0)
            if np.isfinite(obj) and obj < best_obj:
                best, best_obj = c, obj
        if best is None:
            raise RuntimeError("AsymJumpModel failed to converge")
        self.centroids_ = best
        self.obj_ = float(best_obj)
        return self

    def predict_online(self, Z_seq: np.ndarray, init_V: Optional[np.ndarray] = None):
        Z_seq = np.asarray(Z_seq, dtype=float)
        if len(Z_seq) == 0:
            return np.zeros((0, 2)), np.zeros(0, dtype=int), (np.zeros(2) if init_V is None else init_V.copy())
        loss = self._point_losses(Z_seq, self.centroids_)
        s_hat, v_last = _viterbi_online_causal(loss, self.jump_mat_, init_V=init_V)
        return np.eye(2)[s_hat], s_hat.astype(int), v_last


@dataclass(frozen=True)
class AsymWFConfig:
    lam_enter: float = 8.0
    lam_exit: float = 0.0
    feature_cols: Tuple[str, ...] = VELOCITY_COLS
    refit_every: int = 21
    min_train_days: int = 756
    eval_start: str = "2010-01-04"
    z_clip: float = 5.0
    n_init: int = 3
    seed: int = 42


def walk_forward_asym(feat: pd.DataFrame, cfg: AsymWFConfig) -> pd.Series:
    """BEAR indicator (0/1) at each close from expanding-window refits; 0 before the first out-of-sample anchor."""
    cols = list(cfg.feature_cols)
    valid = feat[cols + ["stress_proxy"]].notna().all(axis=1)
    vidx = feat.index[valid]
    out = pd.Series(0.0, index=feat.index)
    n = len(vidx)
    if n <= cfg.min_train_days + 5:
        return out
    raw = feat.loc[vidx, cols].to_numpy(float)
    stress = feat.loc[vidx, "stress_proxy"].to_numpy(float)
    start = max(cfg.min_train_days, int(vidx.searchsorted(pd.Timestamp(cfg.eval_start))))
    if start >= n:
        return out
    hard = np.zeros(n, dtype=int)
    anchors = list(range(start, n, max(1, int(cfg.refit_every))))
    prev = None
    for i, a in enumerate(anchors):
        nxt = anchors[i + 1] if i + 1 < len(anchors) else n
        x = raw[: a + 1]
        mu, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
        z = np.clip((x - mu) / sd, -cfg.z_clip, cfg.z_clip)
        m = AsymJumpModel(cfg.lam_enter, cfg.lam_exit, n_init=cfg.n_init, seed=cfg.seed).fit(z, stress[: a + 1], prev)
        _, h_tr, v_last = m.predict_online(z)
        hard[a] = int(h_tr[-1])
        if a + 1 < nxt:
            zo = np.clip((raw[a + 1: nxt] - mu) / sd, -cfg.z_clip, cfg.z_clip)
            _, h_o, _ = m.predict_online(zo, init_V=v_last)
            hard[a + 1: nxt] = h_o
        prev = m
    hard[:start] = 0
    out.loc[vidx] = hard.astype(float)
    return out


# --------------------------------------------------------------------------------------
# 3. Supervised crash classifier (walk-forward, embargoed)
# --------------------------------------------------------------------------------------
def crash_labels(macro: pd.DataFrame, horizon: int = 10, dd_thr: float = 0.05) -> pd.Series:
    """y_t = 1 if min(open_{t+2 .. t+horizon+1}) / open_{t+1} - 1 <= -dd_thr: a fall of at least dd_thr within `horizon`
    sessions after the next open (the earliest fill of a decision taken at t's close). NaN while incomplete."""
    o = macro["open"].astype(float)
    base = o.shift(-1)
    fut = pd.concat([o.shift(-k) for k in range(2, horizon + 2)], axis=1).min(axis=1, skipna=False)
    y = ((fut / base - 1.0) <= -dd_thr).astype(float)
    y[base.isna() | fut.isna()] = np.nan
    return y


@dataclass(frozen=True)
class LogitWFConfig:
    horizon: int = 10
    dd_thr: float = 0.05
    C: float = 0.1
    thr_mult: float = 1.5
    refit_every: int = 63
    min_train_days: int = 756
    eval_start: str = "2010-01-04"
    feature_cols: Tuple[str, ...] = CLASSIFIER_COLS
    seed: int = 0


def walk_forward_logit(feat: pd.DataFrame, macro: pd.DataFrame, cfg: LogitWFConfig) -> pd.DataFrame:
    """Columns p_close (P(crash | x_t)), base_close (training base rate), on_close = p > thr_mult x base.

    The model used at session t was trained on rows r <= anchor - (horizon + 1), whose label windows (opens up to
    r + horizon + 1) all closed by the anchor session <= t: no training label overlaps the decision date."""
    from sklearn.linear_model import LogisticRegression

    cols = list(cfg.feature_cols)
    y = crash_labels(macro, cfg.horizon, cfg.dd_thr).reindex(feat.index)
    X = feat[cols]
    valid = X.notna().all(axis=1)
    vidx = feat.index[valid]
    out = pd.DataFrame({"p_close": 0.0, "base_close": np.nan, "on_close": 0.0}, index=feat.index)
    n = len(vidx)
    start = max(cfg.min_train_days, int(vidx.searchsorted(pd.Timestamp(cfg.eval_start))))
    if start >= n:
        return out
    Xv = X.loc[vidx].to_numpy(float)
    yv = y.loc[vidx].to_numpy(float)
    emb = cfg.horizon + 1
    p = np.zeros(n)
    base = np.full(n, np.nan)
    for a in range(start, n, max(1, int(cfg.refit_every))):
        nxt = min(a + int(cfg.refit_every), n)
        tr_end = a - emb
        if tr_end < 100:
            continue
        xt, yt = Xv[: tr_end + 1], yv[: tr_end + 1]
        ok = np.isfinite(yt)
        xt, yt = xt[ok], yt[ok]
        if len(np.unique(yt)) < 2:
            continue
        mu, sd = xt.mean(0), np.maximum(xt.std(0), 1e-9)
        clf = LogisticRegression(C=cfg.C, max_iter=5000, random_state=cfg.seed)
        clf.fit((xt - mu) / sd, yt.astype(int))
        p[a:nxt] = clf.predict_proba((Xv[a:nxt] - mu) / sd)[:, 1]
        base[a:nxt] = float(yt.mean())
    out.loc[vidx, "p_close"] = p
    out.loc[vidx, "base_close"] = base
    on = (out["p_close"] > cfg.thr_mult * out["base_close"]) & out["base_close"].notna()
    out["on_close"] = on.astype(float)
    return out


# --------------------------------------------------------------------------------------
# 4. CJM x impulse gate
# --------------------------------------------------------------------------------------
def cjm_gate_close(feat: pd.DataFrame, wf_cfg: WalkForwardConfig, gate: str = "ema10") -> pd.Series:
    wf = walk_forward_regime(feat, wf_cfg)
    p = wf["p_bear_close"].astype(float)
    p[feat.index < pd.Timestamp(wf_cfg.eval_start)] = 0.0
    return (p * _impulse(feat, gate).astype(float)).fillna(0.0)


# --------------------------------------------------------------------------------------
# Dispatcher + session ratio
# --------------------------------------------------------------------------------------
def signal_close(f: pd.DataFrame, macro: pd.DataFrame, spec: dict) -> pd.Series:
    """Close-of-session signal in [0, 1] for a v3b signal spec (see module docstring). `f` = add_v3b_features output."""
    fam = spec["family"]
    if fam == "ts_gate":
        return ts_gate_close(f, TSGateParams(
            curve_min=float(spec.get("curve_min", 0.0)), soft_width=float(spec.get("soft_width", 0.0)),
            trend_sma=int(spec.get("trend_sma", 50)), slope_lookback=int(spec.get("slope_lookback", 10)),
            require_trend=bool(spec.get("require_trend", True)), impulse=str(spec.get("impulse", "sma10"))))
    if fam == "r2macro":
        return r2macro_close(f, float(spec.get("vix_min", 18.0)))
    if fam == "asym_jm":
        return walk_forward_asym(f, AsymWFConfig(
            lam_enter=float(spec["lam_enter"]), lam_exit=float(spec["lam_exit"]),
            feature_cols=tuple(spec.get("feature_cols", VELOCITY_COLS)), refit_every=int(spec.get("refit_every", 21)),
            min_train_days=int(spec.get("min_train_days", 756)), eval_start=str(spec.get("eval_start", "2010-01-04"))))
    if fam == "logit":
        return walk_forward_logit(f, macro, LogitWFConfig(
            horizon=int(spec.get("horizon", 10)), dd_thr=float(spec.get("dd_thr", 0.05)), C=float(spec.get("C", 0.1)),
            thr_mult=float(spec["thr_mult"]), refit_every=int(spec.get("refit_every", 63)),
            min_train_days=int(spec.get("min_train_days", 756)), eval_start=str(spec.get("eval_start", "2010-01-04")),
            feature_cols=tuple(spec.get("feature_cols", CLASSIFIER_COLS))))["on_close"]
    if fam == "cjm_gate":
        wf = WalkForwardConfig(model_kind="cjm", n_states=int(spec.get("n_states", 3)), lam=float(spec.get("lam", 15.0)),
                               grid_step=spec.get("grid_step", 0.20), refit_every=int(spec.get("refit_every", 21)),
                               min_train_days=int(spec.get("min_train_days", 756)),
                               eval_start=str(spec.get("eval_start", "2010-01-04")),
                               feature_cols=tuple(spec.get("feature_cols", CORE_FEATURE_COLS)))
        return cjm_gate_close(f, wf, gate=str(spec.get("gate", "ema10")))
    raise ValueError(f"unknown v3b signal family {fam!r}")


def to_session_ratio(close_signal: pd.Series, weight: float) -> pd.Series:
    """Overlay ratio indexed by session (applied at that session's OPEN) = weight x the signal at the prior close."""
    return (float(weight) * close_signal.astype(float)).shift(1).fillna(0.0).clip(lower=0.0)
