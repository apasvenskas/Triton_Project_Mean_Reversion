"""Project Trident v4 - statistics for the L1 + R2 overfitting / live-readiness audit (pure functions, no I/O).

    metrics_from_returns     Sharpe / Sortino / CAGR / MaxDD / Calmar of a daily return series (rf = 0, sqrt(252),
                             years = n_sessions / 252) - used whenever a return series is edited (window removal)
    drop_sessions            remove a date range from a daily return series and chain the rest
    stationary_bootstrap     Politis-Romano stationary block bootstrap indices (circular), paired across columns
    deflated_sharpe          Bailey & Lopez de Prado (2014) DSR with the expected maximum Sharpe of N trials
    pbo_cscv                 Bailey, Borwein, Lopez de Prado & Zhu (2015) probability of backtest overfitting (CSCV)
    run_episodes             contiguous True runs of a boolean array

Everything here is deterministic given its seed and is unit-tested on synthetic data in tests/test_v4_final.py.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

EULER_GAMMA = 0.5772156649015329
ANN = 252.0


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation + one Newton step; |err| < 1e-12)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    e = _norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1 + x * u / 2.0)


# --------------------------------------------------------------------------------------
# Return-series metrics
# --------------------------------------------------------------------------------------
def returns_from_equity(daily_equity: pd.Series, start_capital: float) -> pd.Series:
    """Daily simple returns; the first session's return is measured against the starting capital."""
    d = daily_equity.astype(float).dropna()
    r = d.pct_change()
    if len(d):
        r.iloc[0] = d.iloc[0] / float(start_capital) - 1.0
    return r.dropna()


def metrics_from_returns(r: pd.Series) -> Dict[str, float]:
    x = pd.Series(r, dtype=float).dropna()
    n = len(x)
    if n < 2:
        return {"n": n, "sharpe": float("nan"), "sortino": float("nan"), "cagr": float("nan"), "maxdd": float("nan"),
                "calmar": float("nan"), "total": float("nan"), "vol": float("nan")}
    eq = (1.0 + x).cumprod()
    path = np.concatenate([[1.0], eq.to_numpy()])
    dd = float((path / np.maximum.accumulate(path) - 1.0).min())
    total = float(eq.iloc[-1] - 1.0)
    years = n / ANN
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if eq.iloc[-1] > 0 else -1.0
    sd = float(x.std(ddof=1))
    down = x[x < 0]
    dsd = float(np.sqrt((down ** 2).sum() / n))
    return {"n": n, "sharpe": float(x.mean() / sd * math.sqrt(ANN)) if sd > 0 else float("nan"),
            "sortino": float(x.mean() / dsd * math.sqrt(ANN)) if dsd > 0 else float("nan"),
            "cagr": 100.0 * cagr, "maxdd": 100.0 * dd, "calmar": (cagr / abs(dd)) if dd < 0 else float("inf"),
            "total": 100.0 * total, "vol": 100.0 * sd * math.sqrt(ANN)}


def drop_sessions(r: pd.Series, start: str, end: str) -> pd.Series:
    idx = pd.DatetimeIndex(r.index)
    keep = ~((idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end)))
    return r[keep]


# --------------------------------------------------------------------------------------
# Stationary block bootstrap
# --------------------------------------------------------------------------------------
def stationary_bootstrap_indices(n: int, mean_block: float, n_draws: int, seed: int) -> np.ndarray:
    """(n_draws, n) index matrix: each row is a Politis-Romano stationary bootstrap resample (circular wrap)."""
    if n < 2 or mean_block < 1:
        raise ValueError("n >= 2 and mean_block >= 1 required")
    rng = np.random.default_rng(seed)
    p = 1.0 / float(mean_block)
    idx = np.empty((n_draws, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_draws)
    for t in range(1, n):
        jump = rng.random(n_draws) < p
        nxt = (idx[:, t - 1] + 1) % n
        idx[:, t] = np.where(jump, rng.integers(0, n, size=n_draws), nxt)
    return idx


def bootstrap_sharpes(R: np.ndarray, mean_block: float, n_draws: int, seed: int) -> np.ndarray:
    """Annualised Sharpe of each column for each paired resample: R is (T, k); returns (n_draws, k)."""
    R = np.asarray(R, float)
    if R.ndim == 1:
        R = R[:, None]
    idx = stationary_bootstrap_indices(R.shape[0], mean_block, n_draws, seed)
    out = np.empty((n_draws, R.shape[1]))
    for j in range(R.shape[1]):
        s = R[:, j][idx]
        mu, sd = s.mean(axis=1), s.std(axis=1, ddof=1)
        out[:, j] = np.where(sd > 0, mu / np.where(sd > 0, sd, 1.0) * math.sqrt(ANN), np.nan)
    return out


# --------------------------------------------------------------------------------------
# Deflated Sharpe ratio
# --------------------------------------------------------------------------------------
def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """E[max SR] of n_trials independent zero-skill trials whose Sharpe estimates have variance var_sr (same units)."""
    if n_trials < 2:
        return 0.0
    n = float(n_trials)
    return math.sqrt(max(var_sr, 0.0)) * ((1.0 - EULER_GAMMA) * _norm_ppf(1.0 - 1.0 / n)
                                          + EULER_GAMMA * _norm_ppf(1.0 - 1.0 / (n * math.e)))


def probabilistic_sharpe(sr: float, sr_star: float, t: int, skew: float, kurt: float) -> float:
    """PSR: P(true SR > sr_star) for a per-period Sharpe `sr` estimated on t observations (kurt non-excess)."""
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if t < 2 or den <= 0:
        return float("nan")
    return _norm_cdf((sr - sr_star) * math.sqrt(t - 1.0) / math.sqrt(den))


def deflated_sharpe(returns: Sequence[float], n_trials: int, var_sr_daily: float) -> Dict[str, float]:
    x = np.asarray(returns, float)
    x = x[np.isfinite(x)]
    t = len(x)
    sd = x.std(ddof=1)
    sr = float(x.mean() / sd) if sd > 0 else float("nan")
    z = (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean())
    sr0 = expected_max_sharpe(int(n_trials), float(var_sr_daily))
    return {"sr_daily": sr, "sr_ann": sr * math.sqrt(ANN), "t": t, "skew": skew, "kurt": kurt,
            "n_trials": int(n_trials), "var_sr_daily": float(var_sr_daily), "sr0_daily": sr0,
            "sr0_ann": sr0 * math.sqrt(ANN), "psr_vs_0": probabilistic_sharpe(sr, 0.0, t, skew, kurt),
            "dsr": probabilistic_sharpe(sr, sr0, t, skew, kurt)}


# --------------------------------------------------------------------------------------
# PBO via combinatorially symmetric cross-validation
# --------------------------------------------------------------------------------------
def pbo_cscv(M: np.ndarray, n_blocks: int = 16) -> Dict[str, object]:
    """M: (T, N) per-period returns of N configurations. Splits T into n_blocks contiguous blocks; every half of the
    blocks is in-sample once. PBO = share of splits where the in-sample-best configuration ranks at or below the
    out-of-sample median (logit <= 0). Ranks are relative ranks w = rank / (N + 1), rank 1 = worst OOS Sharpe."""
    M = np.asarray(M, float)
    T, N = M.shape
    if N < 2 or n_blocks < 2 or n_blocks % 2:
        raise ValueError("need N >= 2 configurations and an even n_blocks >= 2")
    edges = np.linspace(0, T, n_blocks + 1).astype(int)
    s1 = np.stack([M[a:b].sum(axis=0) for a, b in zip(edges[:-1], edges[1:])])        # (S, N)
    s2 = np.stack([(M[a:b] ** 2).sum(axis=0) for a, b in zip(edges[:-1], edges[1:])])
    cnt = np.diff(edges).astype(float)                                                   # (S,)
    logits, oos_of_best, degr = [], [], []
    for combo in itertools.combinations(range(n_blocks), n_blocks // 2):
        ins = np.zeros(n_blocks, bool)
        ins[list(combo)] = True
        sh = []
        for mask in (ins, ~ins):
            n = cnt[mask].sum()
            mu = s1[mask].sum(axis=0) / n
            var = (s2[mask].sum(axis=0) - n * mu * mu) / (n - 1.0)
            sh.append(mu / np.sqrt(np.maximum(var, 1e-300)))
        is_sh, oos_sh = sh
        best = int(np.argmax(is_sh))
        rank = 1 + int(np.sum(oos_sh < oos_sh[best]))          # 1 = worst
        w = rank / (N + 1.0)
        logits.append(math.log(w / (1.0 - w)))
        oos_of_best.append(float(oos_sh[best]) * math.sqrt(ANN))
        degr.append((float(is_sh[best]) - float(oos_sh[best])) * math.sqrt(ANN))
    lg = np.asarray(logits)
    return {"pbo": float(np.mean(lg <= 0.0)), "n_splits": int(len(lg)), "n_configs": int(N), "n_blocks": int(n_blocks),
            "logit_median": float(np.median(lg)), "oos_sharpe_of_is_best_median": float(np.median(oos_of_best)),
            "oos_sharpe_of_is_best_p10": float(np.quantile(oos_of_best, 0.10)),
            "is_minus_oos_sharpe_median": float(np.median(degr))}


# --------------------------------------------------------------------------------------
# Episodes
# --------------------------------------------------------------------------------------
def run_episodes(active: Sequence[bool]) -> List[Tuple[int, int]]:
    """[(first, last)] inclusive index pairs of each contiguous True run."""
    a = np.asarray(active, bool)
    out, start = [], None
    for i, v in enumerate(a):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(a) - 1))
    return out
