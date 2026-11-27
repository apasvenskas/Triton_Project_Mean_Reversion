"""
Project Trident v3 - Causal Statistical Market Regime Models (NumPy / SciPy).

Implements strictly causal walk-forward inference for:
  1. CausalGaussianHMM  : Multivariate Gaussian HMM trained by log-space Baum-Welch EM with sticky diagonal
                          transition prior, deterministic state sorting, and FORWARD-ONLY online filtering P(s_t | x_{1:t}).
  2. CausalJumpModel    : Statistical Jump Model (Shu, Yu & Mulvey, 2024) supporting both Discrete JM (Viterbi DP)
                          and Continuous JM (simplex-grid DP producing probabilistic weights p_t in Delta^{K-1}).
                          Online inference uses forward Bellman DP taking the causal terminal state s_t^* at each t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from features.regime_features import CORE_FEATURE_COLS


# --------------------------------------------------------------------------------------
# Helper utilities
# --------------------------------------------------------------------------------------
def _simplex_grid(k: int, step: Optional[float] = None) -> np.ndarray:
    """Uniform lattice on the K-dimensional probability simplex."""
    if step is None:
        step = 0.05 if k == 2 else 0.20
    m = max(2, int(round(1.0 / step)))
    pts: List[Tuple[float, ...]] = []

    def _rec(rem: int, depth: int, cur: List[int]) -> None:
        if depth == k - 1:
            pts.append(tuple(x / m for x in cur + [rem]))
            return
        for x in range(rem + 1):
            _rec(rem - x, depth + 1, cur + [x])

    _rec(m, 0, [])
    return np.asarray(pts, dtype=float)


def _dp_backtrace(dp_loss: np.ndarray, jump_mat: np.ndarray, init_V: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Viterbi/grid DP for L(t, m) + jump_mat[prev, cur]. Returns (path, last_V)."""
    T, M = dp_loss.shape
    V_prev = np.zeros(M, dtype=float) if init_V is None else init_V.astype(float).copy()
    ptr = np.empty((T, M), dtype=np.int32)
    cols = np.arange(M)
    if init_V is None:
        v0 = dp_loss[0].copy()
        v0 -= v0.min()
        V_prev = v0
        ptr[0] = cols
    else:
        cand0 = V_prev[:, None] + jump_mat
        bp0 = np.argmin(cand0, axis=0)
        ptr[0] = bp0
        v0 = dp_loss[0] + cand0[bp0, cols]
        v0 -= v0.min()
        V_prev = v0

    for t in range(1, T):
        cand = V_prev[:, None] + jump_mat
        bp = np.argmin(cand, axis=0)
        ptr[t] = bp
        vc = dp_loss[t] + cand[bp, cols]
        vc -= vc.min()
        V_prev = vc

    path = np.empty(T, dtype=np.int32)
    path[T - 1] = int(np.argmin(V_prev))
    for t in range(T - 2, -1, -1):
        path[t] = ptr[t + 1, path[t + 1]]
    return path, V_prev.copy()


def _viterbi_discrete(loss: np.ndarray, lam: float, init_V: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Viterbi DP for L(t, k) + lam * I(s_t != s_{t-1}). Returns (path, last_V)."""
    K = loss.shape[1]
    jump = lam * (1.0 - np.eye(K, dtype=float))
    return _dp_backtrace(loss, jump, init_V=init_V)


def _viterbi_online_causal(loss: np.ndarray, jump_mat: np.ndarray, init_V: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal forward DP pass: at every bar t, outputs argmin_j V[t, j] (never uses future > t)."""
    T, M = loss.shape
    s_hat = np.empty(T, dtype=int)
    v_prev = np.zeros(M, dtype=float) if init_V is None else init_V.astype(float).copy()
    has_prev = init_V is not None
    for t in range(T):
        if not has_prev and t == 0:
            v_cur = loss[0].copy()
        else:
            v_cur = loss[t] + (v_prev[:, None] + jump_mat).min(axis=0)
        v_cur -= v_cur.min()
        s_hat[t] = int(np.argmin(v_cur))
        v_prev = v_cur
        has_prev = True
    return s_hat, v_prev.copy()


def _quantile_init_labels(stress: np.ndarray, K: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, K + 1)[1:-1]
    edges = np.quantile(stress, qs)
    return np.digitize(stress, edges, right=False).astype(int)


def _kmeanspp_centroids(Z: np.ndarray, K: int, rng: np.random.Generator, greedy: bool = False) -> np.ndarray:
    """K-means++ (or greedy farthest-point) centroid initialization so rare tail regimes get seeded."""
    T, _ = Z.shape
    first = int(np.argmin(np.sum(Z * Z, axis=1))) if greedy else int(rng.integers(0, T))
    chosen = [first]
    min_d2 = np.sum((Z - Z[first]) ** 2, axis=1)
    for _ in range(1, K):
        if greedy:
            nxt = int(np.argmax(min_d2))
        else:
            tot = float(min_d2.sum())
            nxt = int(rng.choice(T, p=min_d2 / tot)) if tot > 0.0 else int(rng.integers(0, T))
        chosen.append(nxt)
        d2 = np.sum((Z - Z[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return Z[chosen].copy()


# --------------------------------------------------------------------------------------
# 1. Causal Gaussian HMM (Log-Space EM + Forward-Only Filter)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HMMParams:
    n_states: int = 2
    cov_type: str = "diag"       # "diag" | "full"
    sticky_kappa: float = 10.0   # diagonal Dirichlet pseudo-count prior on transitions
    min_covar: float = 1e-3
    max_iter: int = 100
    tol: float = 1e-5
    n_init: int = 4
    seed: int = 42


class CausalGaussianHMM:
    """Multivariate Gaussian HMM with sticky transition prior and strictly causal forward filtering."""

    def __init__(self, params: HMMParams = HMMParams()):
        if params.n_states < 2:
            raise ValueError("n_states >= 2")
        if params.cov_type not in ("diag", "full"):
            raise ValueError("cov_type must be 'diag' or 'full'")
        self.params = params
        self.pi_: Optional[np.ndarray] = None
        self.A_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.covars_: Optional[np.ndarray] = None
        self.loglik_: float = -np.inf

    def _log_emissions(self, Z: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
        T, D = Z.shape
        K = self.params.n_states
        log_B = np.empty((T, K), dtype=float)
        const = -0.5 * D * np.log(2.0 * np.pi)
        if self.params.cov_type == "diag":
            for k in range(K):
                var = np.maximum(covars[k], self.params.min_covar)
                diff = Z - means[k]
                log_det = float(np.sum(np.log(var)))
                quad = np.sum((diff * diff) / var, axis=1)
                log_B[:, k] = const - 0.5 * (log_det + quad)
        else:
            eye = np.eye(D, dtype=float) * self.params.min_covar
            for k in range(K):
                cov = 0.5 * (covars[k] + covars[k].T) + eye
                L = np.linalg.cholesky(cov)
                log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
                diff = Z - means[k]
                sol = np.linalg.solve(L, diff.T)
                quad = np.sum(sol * sol, axis=0)
                log_B[:, k] = const - 0.5 * (log_det + quad)
        return log_B

    def _forward_backward_scaled(
        self, log_B: np.ndarray, pi: np.ndarray, A: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Exact Rabiner-scaled forward-backward (zero scipy logsumexp overhead in inner loop)."""
        T, K = log_B.shape
        m_b = log_B.max(axis=1)
        B = np.exp(log_B - m_b[:, None])
        alpha = np.empty((T, K), dtype=float)

        a = pi * B[0]
        s0 = float(a.sum())
        if s0 <= 0.0:
            a = np.full(K, 1.0 / K)
            s0 = 1.0
        else:
            a /= s0
        alpha[0] = a
        ll = math.log(s0) + float(m_b[0])

        for t in range(1, T):
            a = (a @ A) * B[t]
            st = float(a.sum())
            if st <= 0.0:
                a = np.full(K, 1.0 / K)
                st = 1.0
            else:
                a /= st
            alpha[t] = a
            ll += math.log(st) + float(m_b[t])

        beta = np.empty((T, K), dtype=float)
        b = np.ones(K, dtype=float)
        beta[T - 1] = b
        B_beta = B[1:]  # scratch view
        for t in range(T - 2, -1, -1):
            b = A @ (b * B[t + 1])
            sb = float(b.sum())
            if sb <= 0.0:
                b = np.full(K, 1.0 / K)
            else:
                b /= sb
            beta[t] = b

        gamma = alpha * beta
        gs = gamma.sum(axis=1, keepdims=True)
        gamma = np.where(gs > 0.0, gamma / np.maximum(gs, 1e-300), 1.0 / K)

        B_beta = B[1:] * beta[1:]
        xi = alpha[:-1, :, None] * A[None, :, :] * B_beta[:, None, :]
        xs = xi.sum(axis=(1, 2), keepdims=True)
        xi = np.where(xs > 0.0, xi / np.maximum(xs, 1e-300), 0.0)
        xi_sum = xi.sum(axis=0)
        return gamma, xi_sum, ll

    def _init_candidate(
        self, Z: np.ndarray, stress: np.ndarray, mode: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        T, D = Z.shape
        K = self.params.n_states
        if mode == 0:
            lbl = _quantile_init_labels(stress, K)
        else:
            centers = _kmeanspp_centroids(Z, K, rng, greedy=(mode == 1))
            dists = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            lbl = np.argmin(dists, axis=1)

        pi = np.full(K, 1.0 / K, dtype=float)
        off = 0.03 if mode == 0 else float(rng.uniform(0.02, 0.08))
        A = np.full((K, K), off, dtype=float)
        np.fill_diagonal(A, 1.0 - (K - 1) * off)

        means = np.zeros((K, D), dtype=float)
        if self.params.cov_type == "diag":
            covars = np.ones((K, D), dtype=float)
        else:
            covars = np.broadcast_to(np.eye(D, dtype=float), (K, D, D)).copy()

        global_var = np.maximum(np.var(Z, axis=0), self.params.min_covar)
        global_cov = np.cov(Z, rowvar=False) + np.eye(D) * self.params.min_covar if T > D else np.diag(global_var)
        for k in range(K):
            m = lbl == k
            if int(m.sum()) >= 5:
                means[k] = Z[m].mean(axis=0)
                if self.params.cov_type == "diag":
                    covars[k] = np.maximum(Z[m].var(axis=0), self.params.min_covar)
                else:
                    covars[k] = np.cov(Z[m], rowvar=False) + np.eye(D) * self.params.min_covar
            else:
                means[k] = Z[rng.integers(0, T)]
                covars[k] = global_var.copy() if self.params.cov_type == "diag" else global_cov.copy()
        return pi, A, means, covars

    def _run_em(
        self, Z: np.ndarray, pi: np.ndarray, A: np.ndarray, means: np.ndarray, covars: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        T, D = Z.shape
        K = self.params.n_states
        prev_ll = -np.inf
        gamma = np.full((T, K), 1.0 / K, dtype=float)
        ll = -np.inf

        for _ in range(self.params.max_iter):
            log_B = self._log_emissions(Z, means, covars)
            gamma, xi_sum, ll = self._forward_backward_scaled(log_B, pi, A)

            # M-step
            pi = np.maximum(gamma[0], 1e-6)
            pi /= pi.sum()

            A_num = xi_sum + 1e-6 + np.eye(K, dtype=float) * float(self.params.sticky_kappa)
            A = A_num / A_num.sum(axis=1, keepdims=True)

            nk = gamma.sum(axis=0) + 1e-8
            means = (gamma.T @ Z) / nk[:, None]

            if self.params.cov_type == "diag":
                new_cov = np.empty((K, D), dtype=float)
                for k in range(K):
                    diff = Z - means[k]
                    w = gamma[:, k : k + 1]
                    v = (w * (diff * diff)).sum(axis=0) / nk[k]
                    new_cov[k] = np.maximum(v, self.params.min_covar)
                covars = new_cov
            else:
                new_cov = np.empty((K, D, D), dtype=float)
                eye = np.eye(D, dtype=float) * self.params.min_covar
                for k in range(K):
                    diff = Z - means[k]
                    wd = diff * gamma[:, k : k + 1]
                    c = (wd.T @ diff) / nk[k]
                    new_cov[k] = 0.5 * (c + c.T) + eye
                covars = new_cov

            if abs(ll - prev_ll) <= self.params.tol * max(1.0, abs(prev_ll)):
                break
            prev_ll = ll

        return pi, A, means, covars, gamma, float(ll)

    def fit(
        self, Z: np.ndarray, stress_scores: np.ndarray, warm_model: Optional["CausalGaussianHMM"] = None
    ) -> "CausalGaussianHMM":
        Z = np.asarray(Z, dtype=float)
        stress = np.asarray(stress_scores, dtype=float)
        rng = np.random.default_rng(self.params.seed)

        starts = []
        if warm_model is not None and warm_model.pi_ is not None:
            starts.append((warm_model.pi_.copy(), warm_model.A_.copy(), warm_model.means_.copy(), warm_model.covars_.copy()))
            starts.append(self._init_candidate(Z, stress, 0, rng))
            starts.append(self._init_candidate(Z, stress, 1, rng))
        else:
            for r in range(self.params.n_init):
                starts.append(self._init_candidate(Z, stress, r, rng))

        best = None
        best_ll = -np.inf
        for pi0, A0, m0, c0 in starts:
            pi, A, means, covars, gamma, ll = self._run_em(Z, pi0, A0, m0, c0)
            if np.isfinite(ll) and ll > best_ll:
                best_ll = ll
                best = (pi, A, means, covars, gamma, ll)

        if best is None:
            raise RuntimeError("CausalGaussianHMM EM failed to produce a finite solution")
        pi, A, means, covars, gamma, ll = best

        # Deterministic post-fit relabeling: ascending empirical stress_proxy (0 = BULL, K-1 = BEAR)
        nk = gamma.sum(axis=0) + 1e-12
        state_stress = (gamma.T @ stress) / nk
        order = np.argsort(state_stress, kind="mergesort")

        self.pi_ = pi[order]
        self.A_ = A[np.ix_(order, order)]
        self.means_ = means[order]
        self.covars_ = covars[order]
        self.loglik_ = ll
        return self

    def filter_online(
        self, Z_seq: np.ndarray, prev_belief: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly causal forward filter returning (alpha_probs, hard_states) using data <= t only."""
        assert self.pi_ is not None and self.A_ is not None and self.means_ is not None and self.covars_ is not None
        Z_seq = np.asarray(Z_seq, dtype=float)
        T = len(Z_seq)
        K = self.params.n_states
        if T == 0:
            return np.zeros((0, K), dtype=float), np.zeros(0, dtype=int)
        log_B = self._log_emissions(Z_seq, self.means_, self.covars_)
        B = np.exp(log_B - log_B.max(axis=1, keepdims=True))
        A = self.A_
        alpha = np.empty((T, K), dtype=float)

        a = (self.pi_ if prev_belief is None else (np.asarray(prev_belief, dtype=float) @ A)) * B[0]
        s0 = float(a.sum())
        a = np.full(K, 1.0 / K) if s0 <= 0.0 else (a / s0)
        alpha[0] = a

        for t in range(1, T):
            a = (a @ A) * B[t]
            st = float(a.sum())
            a = np.full(K, 1.0 / K) if st <= 0.0 else (a / st)
            alpha[t] = a

        hard = np.argmax(alpha, axis=1).astype(int)
        return alpha, hard


# --------------------------------------------------------------------------------------
# 2. Causal Statistical Jump Model (Shu, Yu & Mulvey, 2024)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class JumpModelParams:
    n_states: int = 2
    mode: str = "discrete"       # "discrete" | "continuous"
    lam: float = 15.0            # jump penalty lambda >= 0
    grid_step: Optional[float] = None
    max_iter: int = 50
    tol: float = 1e-6
    n_init: int = 4
    seed: int = 42


class CausalJumpModel:
    """Statistical Jump Model (Discrete Viterbi JM and Continuous simplex-grid CJM)."""

    def __init__(self, params: JumpModelParams = JumpModelParams()):
        if params.n_states < 2:
            raise ValueError("n_states >= 2")
        if params.mode not in ("discrete", "continuous"):
            raise ValueError("mode must be 'discrete' or 'continuous'")
        if params.lam < 0.0:
            raise ValueError("lam >= 0")
        self.params = params
        self.centroids_: Optional[np.ndarray] = None
        self.obj_: float = np.inf
        if params.mode == "continuous":
            self.grid_: np.ndarray = _simplex_grid(params.n_states, params.grid_step)
            # Squared L2 probability jump cost normalized by 0.5 so vertex-to-vertex cost equals lam
            diff = self.grid_[:, None, :] - self.grid_[None, :, :]
            self.jump_mat_: np.ndarray = 0.5 * float(params.lam) * np.sum(diff * diff, axis=2)
        else:
            K = params.n_states
            self.grid_ = np.eye(K, dtype=float)
            self.jump_mat_ = float(params.lam) * (1.0 - np.eye(K, dtype=float))

    def _point_losses(self, Z: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """Dimension-normalized 0.5 * mean_d((z_t - theta_k)^2), shape (T, K)."""
        diff = Z[:, None, :] - centroids[None, :, :]
        return 0.5 * np.mean(diff * diff, axis=2)

    def _init_centroids(self, Z: np.ndarray, stress: np.ndarray, mode: int, rng: np.random.Generator) -> np.ndarray:
        T, D = Z.shape
        K = self.params.n_states
        if mode == 0:
            lbl = _quantile_init_labels(stress, K)
            centroids = np.empty((K, D), dtype=float)
            for k in range(K):
                m = lbl == k
                centroids[k] = Z[m].mean(axis=0) if m.any() else Z[rng.integers(0, T)]
            return centroids
        return _kmeanspp_centroids(Z, K, rng, greedy=(mode == 1))

    def _solve_discrete_from(self, Z: np.ndarray, centroids0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        K = self.params.n_states
        T = len(Z)
        centroids = centroids0.copy()
        prev_obj = np.inf
        probs = np.zeros((T, K), dtype=float)

        for _ in range(self.params.max_iter):
            loss = self._point_losses(Z, centroids)
            path, _ = _viterbi_discrete(loss, float(self.params.lam))
            fit_loss = float(loss[np.arange(T), path].sum())
            jumps = int(np.sum(path[1:] != path[:-1]))
            obj = fit_loss + float(self.params.lam) * jumps

            new_c = centroids.copy()
            min_pt_loss = loss.min(axis=1)
            for k in range(K):
                m = path == k
                if int(m.sum()) > 0:
                    new_c[k] = Z[m].mean(axis=0)
                else:
                    worst = int(np.argmax(min_pt_loss))
                    new_c[k] = Z[worst]
                    min_pt_loss[worst] = -1.0

            centroids = new_c
            if abs(prev_obj - obj) <= self.params.tol * max(1.0, abs(prev_obj)):
                probs = np.eye(K, dtype=float)[path]
                return centroids, probs, obj
            prev_obj = obj

        loss = self._point_losses(Z, centroids)
        path, _ = _viterbi_discrete(loss, float(self.params.lam))
        obj = float(loss[np.arange(T), path].sum()) + float(self.params.lam) * int(np.sum(path[1:] != path[:-1]))
        probs = np.eye(K, dtype=float)[path]
        return centroids, probs, obj

    def _solve_continuous_from(self, Z: np.ndarray, centroids0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        K = self.params.n_states
        T = len(Z)
        P_grid = self.grid_
        G = len(P_grid)
        centroids = centroids0.copy()
        prev_obj = np.inf
        P = np.full((T, K), 1.0 / K, dtype=float)

        for _ in range(self.params.max_iter):
            loss = self._point_losses(Z, centroids)        # (T, K)
            grid_loss = loss @ P_grid.T                    # (T, G)
            g_path, _ = _dp_backtrace(grid_loss, self.jump_mat_)

            P = P_grid[g_path]
            fit_loss = float(grid_loss[np.arange(T), g_path].sum())
            jump_cost = float(self.jump_mat_[g_path[:-1], g_path[1:]].sum())
            obj = fit_loss + jump_cost

            w = P.sum(axis=0)
            new_c = centroids.copy()
            min_pt = loss.min(axis=1)
            for k in range(K):
                if w[k] > 1e-6:
                    new_c[k] = (P[:, k] @ Z) / w[k]
                else:
                    worst = int(np.argmax(min_pt))
                    new_c[k] = Z[worst]
                    min_pt[worst] = -1.0
            centroids = new_c
            if abs(prev_obj - obj) <= self.params.tol * max(1.0, abs(prev_obj)):
                return centroids, P, obj
            prev_obj = obj

        return centroids, P, prev_obj

    def fit(
        self, Z: np.ndarray, stress_scores: np.ndarray, warm_model: Optional["CausalJumpModel"] = None
    ) -> "CausalJumpModel":
        Z = np.asarray(Z, dtype=float)
        stress = np.asarray(stress_scores, dtype=float)
        rng = np.random.default_rng(self.params.seed)

        inits: List[np.ndarray] = []
        if warm_model is not None and warm_model.centroids_ is not None:
            inits.append(warm_model.centroids_.copy())
            inits.append(self._init_centroids(Z, stress, 0, rng))
            inits.append(self._init_centroids(Z, stress, 1, rng))
        else:
            for r in range(self.params.n_init):
                inits.append(self._init_centroids(Z, stress, r, rng))

        best = None
        best_obj = np.inf
        solver = self._solve_discrete_from if self.params.mode == "discrete" else self._solve_continuous_from
        for c0 in inits:
            c, probs, obj = solver(Z, c0)
            if np.isfinite(obj) and obj < best_obj:
                best_obj = obj
                best = (c, probs, obj)

        if best is None:
            raise RuntimeError("CausalJumpModel failed to converge")
        centroids, probs, obj = best

        # Deterministic post-fit relabeling: ascending empirical stress_proxy (0 = BULL, K-1 = BEAR)
        w = probs.sum(axis=0)
        state_stress = np.empty(self.params.n_states, dtype=float)
        fallback_order = float(np.median(stress))
        for k in range(self.params.n_states):
            if w[k] > 1e-6:
                state_stress[k] = float((probs[:, k] @ stress) / w[k])
            else:
                state_stress[k] = fallback_order + 1e3 + k
        order = np.argsort(state_stress, kind="mergesort")

        self.centroids_ = centroids[order]
        self.obj_ = float(obj)
        return self

    def predict_online(
        self, Z_seq: np.ndarray, init_V: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal online inference returning (probs[T, K], hard_states[T], last_V)."""
        assert self.centroids_ is not None
        Z_seq = np.asarray(Z_seq, dtype=float)
        T = len(Z_seq)
        K = self.params.n_states
        M = len(self.grid_)
        if T == 0:
            v_out = np.zeros(M, dtype=float) if init_V is None else init_V.copy()
            return np.zeros((0, K), dtype=float), np.zeros(0, dtype=int), v_out

        loss = self._point_losses(Z_seq, self.centroids_)
        dp_loss = loss if self.params.mode == "discrete" else (loss @ self.grid_.T)
        g_hat, v_last = _viterbi_online_causal(dp_loss, self.jump_mat_, init_V=init_V)
        probs = self.grid_[g_hat]
        hard = np.argmax(probs, axis=1).astype(int)
        return probs, hard, v_last


# --------------------------------------------------------------------------------------
# 3. Causal Walk-Forward Scheduler & Portfolio Overlay Adapter
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class WalkForwardConfig:
    model_kind: str = "jm"         # "hmm" | "jm" | "cjm"
    n_states: int = 2
    lam: float = 15.0              # JM / CJM jump penalty
    sticky_kappa: float = 10.0     # HMM transition diagonal prior
    cov_type: str = "diag"         # HMM covariance type
    grid_step: Optional[float] = None
    refit_every: int = 21          # trading days between expanding-window refits
    min_train_days: int = 252
    eval_start: str = "2018-10-29"
    z_clip: float = 5.0
    n_init: int = 3
    seed: int = 42
    feature_cols: Tuple[str, ...] = CORE_FEATURE_COLS


def _regime_label_names(K: int) -> Dict[int, str]:
    if K == 2:
        return {0: "BULL", 1: "BEAR"}
    if K == 3:
        return {0: "BULL", 1: "CHOP_RECOVERY", 2: "BEAR"}
    return {k: f"STATE_{k}" for k in range(K)}


def walk_forward_regime(feat_df: pd.DataFrame, cfg: WalkForwardConfig = WalkForwardConfig()) -> pd.DataFrame:
    """Strictly causal expanding-window walk-forward regime estimation.

    For every refit date idx_fit >= max(eval_start, min_train_days):
      - Standardizes features using ONLY [valid_start .. idx_fit]
      - Fits HMM / JM / CJM on [valid_start .. idx_fit] and deterministically aligns state ordering
      - Runs causal forward filter / causal DP on [valid_start .. idx_fit] to score idx_fit and seed state
      - Scores [idx_fit + 1 .. min(idx_next - 1, N - 1)] sequentially forward with frozen parameters
      - Shifts close-of-day states by 1 bar (`regime`, `state`, `p_bear`) for next-open execution
    """
    df = feat_df.sort_index()
    cols = list(cfg.feature_cols)
    valid_mask = df[cols + ["stress_proxy"]].notna().all(axis=1)
    valid_idx = df.index[valid_mask]
    K = cfg.n_states
    names = _regime_label_names(K)

    out = pd.DataFrame(index=df.index)
    out["state_close"] = 0
    out["regime_close"] = names[0]
    out["p_bear_close"] = 0.0
    for k in range(K):
        out[f"p_state_{k}_close"] = 1.0 if k == 0 else 0.0

    if len(valid_idx) <= cfg.min_train_days + 5:
        out["state"] = out["state_close"].shift(1).fillna(0).astype(int)
        out["regime"] = out["regime_close"].shift(1).fillna(names[0])
        out["p_bear"] = out["p_bear_close"].shift(1).fillna(0.0)
        return out

    raw = df.loc[valid_idx, cols].to_numpy(dtype=float)
    stress = df.loc[valid_idx, "stress_proxy"].to_numpy(dtype=float)
    n_valid = len(valid_idx)

    es_ts = pd.Timestamp(cfg.eval_start)
    pos_es = int(valid_idx.searchsorted(es_ts, side="left"))
    start_pos = max(cfg.min_train_days, pos_es)
    if start_pos >= n_valid:
        start_pos = cfg.min_train_days

    probs_valid = np.zeros((n_valid, K), dtype=float)
    probs_valid[:, 0] = 1.0
    hard_valid = np.zeros(n_valid, dtype=int)

    anchors = list(range(start_pos, n_valid, max(1, int(cfg.refit_every))))
    prev_model = None

    for a_i, idx_fit in enumerate(anchors):
        idx_next = anchors[a_i + 1] if a_i + 1 < len(anchors) else n_valid
        # Train strictly on <= idx_fit
        x_tr_raw = raw[: idx_fit + 1]
        mu = np.mean(x_tr_raw, axis=0)
        sd = np.maximum(np.std(x_tr_raw, axis=0), 1e-6)
        z_tr = np.clip((x_tr_raw - mu) / sd, -cfg.z_clip, cfg.z_clip)
        st_tr = stress[: idx_fit + 1]

        if cfg.model_kind == "hmm":
            m = CausalGaussianHMM(
                HMMParams(
                    n_states=K,
                    cov_type=cfg.cov_type,
                    sticky_kappa=float(cfg.sticky_kappa),
                    n_init=cfg.n_init,
                    seed=cfg.seed,
                )
            )
            m.fit(z_tr, st_tr, warm_model=prev_model)
            p_tr, h_tr = m.filter_online(z_tr)
            if a_i == 0:
                probs_valid[: idx_fit + 1] = p_tr
                hard_valid[: idx_fit + 1] = h_tr
            else:
                probs_valid[idx_fit] = p_tr[-1]
                hard_valid[idx_fit] = int(h_tr[-1])
            state_carry = p_tr[-1]
        else:
            jm_mode = "continuous" if cfg.model_kind == "cjm" else "discrete"
            m = CausalJumpModel(
                JumpModelParams(
                    n_states=K,
                    mode=jm_mode,
                    lam=float(cfg.lam),
                    grid_step=cfg.grid_step,
                    n_init=cfg.n_init,
                    seed=cfg.seed,
                )
            )
            m.fit(z_tr, st_tr, warm_model=prev_model)
            p_tr, h_tr, v_last = m.predict_online(z_tr)
            if a_i == 0:
                probs_valid[: idx_fit + 1] = p_tr
                hard_valid[: idx_fit + 1] = h_tr
            else:
                probs_valid[idx_fit] = p_tr[-1]
                hard_valid[idx_fit] = int(h_tr[-1])
            state_carry = v_last

        prev_model = m

        # Score strictly out-of-sample closes (idx_fit + 1 .. idx_next - 1) sequentially forward
        if idx_fit + 1 < idx_next:
            z_oos = np.clip((raw[idx_fit + 1 : idx_next] - mu) / sd, -cfg.z_clip, cfg.z_clip)
            if cfg.model_kind == "hmm":
                p_oos, h_oos = m.filter_online(z_oos, prev_belief=state_carry)
            else:
                p_oos, h_oos, _ = m.predict_online(z_oos, init_V=state_carry)
            probs_valid[idx_fit + 1 : idx_next] = p_oos
            hard_valid[idx_fit + 1 : idx_next] = h_oos

    out.loc[valid_idx, "state_close"] = hard_valid
    out.loc[valid_idx, "regime_close"] = [names[int(s)] for s in hard_valid]
    out.loc[valid_idx, "p_bear_close"] = probs_valid[:, K - 1]
    for k in range(K):
        out.loc[valid_idx, f"p_state_{k}_close"] = probs_valid[:, k]

    # Shift 1 bar forward so session s open reads strictly close of s-1
    out["state"] = out["state_close"].shift(1).fillna(0).astype(int)
    out["regime"] = out["regime_close"].shift(1).fillna(names[0])
    out["p_bear"] = out["p_bear_close"].shift(1).fillna(0.0)
    return out


def statistical_overlay_ratio(
    reg_df: pd.DataFrame,
    weight: float,
    active_states: Optional[Tuple[int, ...]] = None,
    use_prob: bool = False,
    prob_threshold: float = 0.0,
) -> pd.Series:
    """Target hedge/short fraction indexed by session date (uses prior-close shifted columns)."""
    if use_prob:
        p = reg_df["p_bear"].astype(float).fillna(0.0)
        if prob_threshold > 0.0:
            p = p.where(p >= float(prob_threshold), 0.0)
        return (float(weight) * p).clip(lower=0.0)

    if active_states is None:
        max_state = int(reg_df["state"].max()) if len(reg_df) else 1
        active_set = {max(1, max_state)}
    else:
        active_set = {int(s) for s in active_states}
    active = reg_df["state"].isin(active_set).astype(float)
    return float(weight) * active
