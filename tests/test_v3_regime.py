"""v3 statistical regime engine tests: synthetic recovery, jump monotonicity, causality, fallback, overlay & protocol."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from backtest import ls_book as LB
from backtest.portfolio_sim import BookSimParams, simulate_book
from backtest.triple_barrier_engine import CostParams, prepare_path
from data.macro_loader import load_or_fetch_macro_regime
from features.regime_features import CORE_FEATURE_COLS, compute_regime_features
from features.statistical_regimes import (
    CausalGaussianHMM,
    CausalJumpModel,
    HMMParams,
    JumpModelParams,
    WalkForwardConfig,
    walk_forward_regime,
)
from tests.conftest import make_daily, make_vix
from tests.test_v2_book_sim import flat_path
from tests.test_v2_causality import mutate_after
from tests.test_v2_regime import _mutate_vix_after

ROOT = Path(__file__).resolve().parent.parent
V3_RES = ROOT / "outputs" / "research" / "v3_regime"


def _synth_macro(n: int = 850, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-04", periods=n)
    true_bear = np.zeros(n, dtype=bool)
    true_bear[320:390] = True
    true_bear[620:690] = True

    rets = np.where(true_bear, rng.normal(-0.004, 0.024, n), rng.normal(0.0007, 0.007, n))
    close = 200.0 * np.exp(np.cumsum(rets))
    hl_spread = np.where(true_bear, rng.uniform(0.015, 0.035, n), rng.uniform(0.004, 0.010, n))
    open_ = close * np.exp(rng.normal(0.0, 0.002, n))
    high = np.maximum(open_, close) * np.exp(0.5 * hl_spread)
    low = np.minimum(open_, close) * np.exp(-0.5 * hl_spread)

    vix = np.where(true_bear, 30.0 + rng.normal(0.0, 3.0, n), 14.0 + rng.normal(0.0, 1.5, n))
    vix = np.clip(vix, 10.0, 75.0)
    vix3m = np.where(true_bear, vix * 0.90, vix * 1.12)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": 5e7,
            "vix": vix,
            "vix3m": vix3m,
            "true_bear": true_bear,
        },
        index=idx,
    )


def test_regime_features_strict_causality():
    mdf = _synth_macro(n=450)
    cut = 280
    t = mdf.index[cut]
    mdf2 = mdf.copy()
    m = mdf2.index > t
    rng = np.random.default_rng(123)
    k = int(m.sum())
    for col in ("open", "high", "low", "close"):
        mdf2.loc[m, col] = mdf2.loc[m, col].to_numpy(float) * np.exp(rng.normal(0.0, 0.25, k))
    mdf2.loc[m, "high"] = np.maximum(mdf2.loc[m, "high"], np.maximum(mdf2.loc[m, "open"], mdf2.loc[m, "close"]))
    mdf2.loc[m, "low"] = np.minimum(mdf2.loc[m, "low"], np.minimum(mdf2.loc[m, "open"], mdf2.loc[m, "close"]))
    mdf2.loc[m, "vix"] = np.clip(mdf2.loc[m, "vix"].to_numpy(float) * 2.1, 10.0, 80.0)
    mdf2.loc[m, "vix3m"] = np.clip(mdf2.loc[m, "vix3m"].to_numpy(float) * 0.6, 10.0, 80.0)

    f1 = compute_regime_features(mdf)
    f2 = compute_regime_features(mdf2)
    upto = f1.index <= t
    for col in CORE_FEATURE_COLS + ("rv_1d", "rv_5d", "rv_22d", "stress_proxy"):
        assert np.allclose(f1.loc[upto, col], f2.loc[upto, col], equal_nan=True), col


def test_synthetic_regime_recovery_hmm_jm_cjm():
    rng = np.random.default_rng(99)
    n, d = 600, 4
    s_true = np.zeros(n, dtype=int)
    s_true[150:260] = 1
    s_true[420:510] = 1
    Z = np.where(s_true[:, None] == 1, rng.normal(2.0, 0.6, (n, d)), rng.normal(-0.8, 0.5, (n, d)))
    stress = Z[:, 0]

    hmm = CausalGaussianHMM(HMMParams(n_states=2, sticky_kappa=10.0, n_init=3, seed=7)).fit(Z, stress)
    _, h_hmm = hmm.filter_online(Z)
    assert float((h_hmm == s_true).mean()) > 0.92

    jm = CausalJumpModel(JumpModelParams(n_states=2, mode="discrete", lam=3.0, n_init=3, seed=7)).fit(Z, stress)
    _, h_jm, _ = jm.predict_online(Z)
    assert float((h_jm == s_true).mean()) > 0.92

    cjm = CausalJumpModel(JumpModelParams(n_states=2, mode="continuous", lam=4.0, n_init=3, seed=7)).fit(Z, stress)
    p_cjm, h_cjm, _ = cjm.predict_online(Z)
    assert np.allclose(p_cjm.sum(axis=1), 1.0, atol=1e-9)
    assert float((h_cjm == s_true).mean()) > 0.90

    # Also test 3-state recovery
    s3 = np.zeros(n, dtype=int)
    s3[120:220] = 1
    s3[360:450] = 2
    Z3 = np.empty((n, d), dtype=float)
    for k, mu in ((0, -1.5), (1, 0.2), (2, 2.2)):
        m = s3 == k
        Z3[m] = rng.normal(mu, 0.4, (int(m.sum()), d))
    jm3 = CausalJumpModel(JumpModelParams(n_states=3, mode="discrete", lam=2.0, seed=7)).fit(Z3, Z3[:, 0])
    _, h_jm3, _ = jm3.predict_online(Z3)
    assert float((h_jm3 == s3).mean()) > 0.85


def test_jump_penalty_monotonicity():
    rng = np.random.default_rng(11)
    n, d = 400, 3
    s_true = np.zeros(n, dtype=int)
    s_true[100:220] = 1
    Z = np.where(s_true[:, None] == 1, rng.normal(1.1, 1.0, (n, d)), rng.normal(-0.8, 1.0, (n, d)))
    stress = Z[:, 0]

    sw_disc = []
    for lam in (0.2, 3.0, 20.0):
        m = CausalJumpModel(JumpModelParams(n_states=2, mode="discrete", lam=lam, n_init=3, seed=42)).fit(Z, stress)
        _, h, _ = m.predict_online(Z)
        sw_disc.append(int((h[1:] != h[:-1]).sum()))
    assert sw_disc[0] >= sw_disc[1] >= sw_disc[2]

    tv_cont = []
    for lam in (0.5, 5.0, 25.0):
        m = CausalJumpModel(JumpModelParams(n_states=2, mode="continuous", lam=lam, n_init=3, seed=42)).fit(Z, stress)
        p, _, _ = m.predict_online(Z)
        tv_cont.append(float(np.abs(np.diff(p[:, 1])).sum()))
    assert tv_cont[0] >= tv_cont[1] >= tv_cont[2]


@pytest.mark.parametrize("model_kind,n_states", [("hmm", 2), ("jm", 3), ("cjm", 3)])
def test_walk_forward_strict_causality_and_label_stability(model_kind, n_states):
    mdf = _synth_macro(n=750, seed=19)
    cut = 540
    t_cut = mdf.index[cut]
    t_next = mdf.index[cut + 1]

    mdf2 = mdf.copy()
    after = mdf2.index > t_cut
    rng = np.random.default_rng(77)
    k = int(after.sum())
    for col in ("open", "high", "low", "close"):
        mdf2.loc[after, col] = mdf2.loc[after, col].to_numpy(float) * np.exp(rng.normal(0.0, 0.25, k))
    mdf2.loc[after, "high"] = np.maximum(mdf2.loc[after, "high"], np.maximum(mdf2.loc[after, "open"], mdf2.loc[after, "close"]))
    mdf2.loc[after, "low"] = np.minimum(mdf2.loc[after, "low"], np.minimum(mdf2.loc[after, "open"], mdf2.loc[after, "close"]))
    mdf2.loc[after, "vix"] = 60.0
    mdf2.loc[after, "vix3m"] = 45.0

    f1 = compute_regime_features(mdf)
    f2 = compute_regime_features(mdf2)
    cfg = WalkForwardConfig(
        model_kind=model_kind,
        n_states=n_states,
        lam=4.0 if model_kind == "jm" else 10.0,
        sticky_kappa=20.0,
        refit_every=21,
        min_train_days=220,
        eval_start=str(mdf.index[260].date()),
    )
    r1 = walk_forward_regime(f1, cfg)
    r2 = walk_forward_regime(f2, cfg)

    upto_close = r1.index <= t_cut
    assert (r1.loc[upto_close, "state_close"] == r2.loc[upto_close, "state_close"]).all()
    assert (r1.loc[upto_close, "regime_close"] == r2.loc[upto_close, "regime_close"]).all()
    assert np.allclose(r1.loc[upto_close, "p_bear_close"], r2.loc[upto_close, "p_bear_close"])

    upto_open = r1.index <= t_next
    assert (r1.loc[upto_open, "state"] == r2.loc[upto_open, "state"]).all()
    assert np.allclose(r1.loc[upto_open, "p_bear"], r2.loc[upto_open, "p_bear"])

    # Verify deterministic state alignment: highest state has higher mean stress than lowest state
    eval_mask = (r1.index >= mdf.index[260]) & (r1["state_close"].isin([0, n_states - 1]))
    if (r1.loc[eval_mask, "state_close"] == n_states - 1).any():
        assert f1.loc[eval_mask & (r1["state_close"] == n_states - 1), "stress_proxy"].mean() > \
               f1.loc[eval_mask & (r1["state_close"] == 0), "stress_proxy"].mean()


def test_macro_loader_offline_fallback_and_mutation_isolation(tmp_path):
    d1_spy = make_daily(n=180, seed=5, crash_at=100, crash_len=20, crash_depth=0.75)
    vix = make_vix(d1_spy.index, seed=6, spikes=((110, 42.0),))
    cache_miss = tmp_path / "missing_macro.parquet"
    mdf, meta = load_or_fetch_macro_regime(cache_miss, d1_spy, vix, end=str(d1_spy.index[-1].date()), offline=True)
    assert meta["source"] == "offline_fallback"
    assert not meta["has_vix3m"]
    assert not cache_miss.exists()
    feat = compute_regime_features(mdf)
    assert np.allclose(feat["vix_curve_1m3m"], feat["vix_curve_proxy"], equal_nan=True)

    # Also verify cached macro overlay isolates future bar mutation after cut
    cut = 120
    t_cut = d1_spy.index[cut]
    d1_mut = mutate_after(d1_spy, t_cut, seed=31)
    vix_mut = _mutate_vix_after(vix, t_cut, seed=32)
    cache_miss.parent.mkdir(parents=True, exist_ok=True)
    mdf.to_parquet(cache_miss)
    m_a, _ = load_or_fetch_macro_regime(cache_miss, d1_spy, vix, end=str(d1_spy.index[-1].date()), offline=True)
    m_b, _ = load_or_fetch_macro_regime(cache_miss, d1_mut, vix_mut, end=str(d1_spy.index[-1].date()), offline=True)
    upto = m_a.index <= t_cut
    for c in ("open", "high", "low", "close", "vix"):
        assert np.allclose(m_a.loc[upto, c], m_b.loc[upto, c])


def test_stat_regime_overlay_engine_integration():
    mdf = _synth_macro(n=420, seed=21)
    idx = mdf.index
    d1 = {
        "SPY": mdf[["open", "high", "low", "close", "volume"]].copy(),
        "S0": make_daily(n=420, seed=22, crash_at=200, crash_len=35, crash_depth=0.65),
        "XL0": make_daily(n=420, seed=23, crash_at=200, crash_len=35, crash_depth=0.65),
    }
    for sym in ("S0", "XL0"):
        d1[sym].index = idx
    vix = make_vix(idx, seed=24, spikes=((210, 45.0),))
    paths = {k: prepare_path(v, "1D") for k, v in d1.items()}

    ctx = LB.BookContext(
        cfg=config,
        d1=d1,
        vix=vix,
        paths=paths,
        start=str(idx[220].date()),
        end=str(idx[-1].date()),
        period_fn=lambda d: "design",
        fetch_start=str(idx[180].date()),
        stocks=["S0"],
        etfs=["SPY", "XL0"],
        macro_df=mdf,
    )
    ctx._cache["long_book_L0"] = pd.DataFrame(
        columns=["symbol", "direction", "entry_ts", "entry_price", "sl_price", "exit_ts", "exit_price", "exit_reason",
                 "signal_session", "sleeve", "sector_etf", "size_mode"]
    )
    spec = {
        "long": {"portfolio": "L0"},
        "sleeves": [{
            "kind": "stat_regime_overlay",
            "model_kind": "cjm",
            "n_states": 2,
            "lam": 2.0,
            "mode": "equity_short",
            "use_prob": True,
            "weight": 0.50,
            "max_frac_equity": 0.40,
            "band": 0.0,
            "eval_start": str(idx[220].date()),
            "min_train_days": 150,
            "refit_every": 21,
        }],
        "sim": {"idle": "none", "borrow_bps": 100.0, "max_short_gross": 0.30},
    }
    allt, ov, sim = LB.build_book(ctx, spec)
    assert ov is not None and ov.mode == "equity_short"
    assert ov.hedge_ratio.max() <= 0.50 + 1e-12
    res = simulate_book(
        allt, paths, paths["SPY"], sim, CostParams(0.0),
        start=pd.Timestamp(paths["SPY"].ts[220]), overlay=ov,
    )
    # Check open-cap rebalance notional against prior EOD equity (EOD MTM can move slightly with intraday price change)
    prev_eq = res.daily_equity.shift(1).fillna(100_000.0).to_numpy(float)
    open_notional = np.abs(res.overlay["shares"].to_numpy(float)) * paths["SPY"].open[220:420]
    assert np.max(open_notional / prev_eq) <= 0.30 + 1e-6
    assert res.borrow > 0.0


def test_v3_protocol_and_config_consistency():
    pre = json.loads((V3_RES / "preregistration.json").read_text())
    fz = json.loads((V3_RES / "freeze.json").read_text())
    hd = json.loads((V3_RES / "holdout_done.json").read_text())
    ts = lambda s: pd.Timestamp(s[:19])  # noqa: E731
    assert ts(pre["written"]) < ts(fz["frozen"]) < ts(hd["started"]) <= ts(hd["finished"])
    assert fz["prereg_written"] == pre["written"]
    assert fz["script_sha16"] == pre["script_sha16"] == hd["script_sha16"]
    assert config.V3_BOOK_PROFILES["trident_v3_regime_ls"] == fz["spec"]
    passed = fz["status"] == "selected" and bool(hd["G3"]["pass"])
    assert config.V3_PROMOTED == passed
    assert config.V3_DEFAULT_BOOK == ("trident_v3_regime_ls" if passed else "trident_v2_lo")
