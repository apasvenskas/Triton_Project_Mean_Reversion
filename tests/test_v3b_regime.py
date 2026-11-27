"""v3b tests: asymmetric jump model, term-structure gate, embargoed crash classifier, causality (truncation invariance),
offline-fallback curve, throttle, overlay timing, neighbour plateau / fallback flags and protocol integrity."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from features import regime_v3b as V
from features.regime_features import compute_regime_features

RES = config.RESEARCH_DIR / "v3b_regime"
ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------------------
# synthetic helpers
# --------------------------------------------------------------------------------------
def _synthetic_macro(n: int = 1500, seed: int = 0, with_vix3m: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    vol = 0.01 * (1.0 + 0.8 * (np.sin(np.arange(n) / 90.0) > 0.7))
    r = rng.normal(0.0003, vol)
    c = 100.0 * np.exp(np.cumsum(r))
    o = c / np.exp(rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    vix = 12.0 + 900.0 * pd.Series(r).rolling(10, min_periods=1).std().to_numpy() + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1e6, "vix": np.maximum(vix, 9.0)}, index=idx)
    df["vix3m"] = (df["vix"].rolling(40, min_periods=1).mean() + 1.0) if with_vix3m else np.nan
    return df


def _feat(m: pd.DataFrame, use_vix3m: bool = True) -> pd.DataFrame:
    return V.add_v3b_features(compute_regime_features(m), m, use_vix3m=use_vix3m)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------
# asymmetric jump model
# --------------------------------------------------------------------------------------
def test_asym_jump_matrix_is_directional():
    J = V.asym_jump_matrix(8.0, 1.0)
    assert J[0, 1] == 8.0 and J[1, 0] == 1.0 and J[0, 0] == 0.0 and J[1, 1] == 0.0
    with pytest.raises(ValueError):
        V.AsymJumpModel(-1.0, 0.0)


def test_asym_jm_enters_late_and_exits_fast():
    """Two well-separated clusters; a 30-day BEAR block. Higher lam_enter delays entry; lam_exit=0 releases at once."""
    rng = np.random.default_rng(1)
    T = 300
    truth = np.zeros(T, dtype=int)
    truth[150:180] = 1
    Z = rng.normal(0, 0.3, (T, 2)) + truth[:, None] * 2.0
    stress = Z.sum(axis=1)
    lag_enter, lag_exit = {}, {}
    for le in (0.5, 6.0):
        m = V.AsymJumpModel(le, 0.0, n_init=2).fit(Z, stress)
        _, s, _ = m.predict_online(Z)
        on = np.flatnonzero(s[140:200] == 1) + 140
        lag_enter[le] = int(on[0] - 150)
        lag_exit[le] = int(on[-1] + 1 - 180)
    assert lag_enter[6.0] >= lag_enter[0.5]
    assert lag_exit[6.0] <= 1 and lag_exit[0.5] <= 1     # release is immediate (no exit penalty)
    sym = V.AsymJumpModel(6.0, 6.0, n_init=2).fit(Z, stress)
    _, s_sym, _ = sym.predict_online(Z)
    on_sym = np.flatnonzero(s_sym[140:220] == 1) + 140
    assert on_sym[-1] + 1 - 180 >= lag_exit[6.0]         # a symmetric penalty never exits earlier


def test_asym_jm_state1_is_high_stress():
    rng = np.random.default_rng(2)
    Z = np.vstack([rng.normal(0, 0.2, (200, 2)), rng.normal(3, 0.2, (60, 2))])
    m = V.AsymJumpModel(2.0, 0.5, n_init=2).fit(Z, Z.sum(axis=1))
    assert m.centroids_[1].sum() > m.centroids_[0].sum()


# --------------------------------------------------------------------------------------
# gate / reference rules
# --------------------------------------------------------------------------------------
def test_ts_gate_requires_all_three_conditions_and_soft_ramp():
    idx = pd.bdate_range("2020-01-01", periods=80)
    close = pd.Series(np.r_[np.linspace(100, 120, 60), np.linspace(119, 100, 20)], index=idx)
    f = pd.DataFrame({"close": close, "vix": 20.0, "vix_sma10": 18.0, "vix_ema10": 18.0, "v3b_curve": 0.02}, index=idx)
    s = V.ts_gate_close(f, V.TSGateParams())
    assert s.iloc[:60].sum() == 0                       # uptrend: never ON
    assert s.iloc[-1] == 1.0                            # downtrend + backwardation + impulse
    f2 = f.assign(v3b_curve=-0.02)
    assert V.ts_gate_close(f2, V.TSGateParams()).sum() == 0          # contango: OFF
    f3 = f.assign(vix_sma10=25.0)
    assert V.ts_gate_close(f3, V.TSGateParams()).sum() == 0          # fear receding: OFF
    soft = V.ts_gate_close(f.assign(v3b_curve=0.0), V.TSGateParams(soft_width=0.05))
    assert soft.iloc[-1] == pytest.approx(0.5)
    assert V.ts_gate_close(f.assign(v3b_curve=0.06), V.TSGateParams(soft_width=0.05)).iloc[-1] == 1.0


def test_to_session_ratio_shifts_one_session():
    idx = pd.bdate_range("2021-01-04", periods=5)
    s = pd.Series([0, 1, 1, 0, 1], index=idx, dtype=float)
    h = V.to_session_ratio(s, 0.5)
    assert list(h) == [0.0, 0.0, 0.5, 0.5, 0.0]


# --------------------------------------------------------------------------------------
# crash classifier
# --------------------------------------------------------------------------------------
def test_crash_labels_definition_and_tail():
    idx = pd.bdate_range("2021-01-04", periods=30)
    o = pd.Series(100.0, index=idx)
    o.iloc[8] = 94.0                                    # 6% below the next-open base of t=1..6
    m = pd.DataFrame({"open": o})
    y = V.crash_labels(m, horizon=5, dd_thr=0.05)
    assert y.iloc[2] == 1.0 and y.iloc[6] == 1.0        # windows [t+2, t+6] contain idx 8
    assert y.iloc[7] == 0.0                             # base open is idx 8 itself (94), no further fall
    assert y.iloc[-6:].isna().all() and y.iloc[:-6].notna().all()


def test_logit_walk_forward_is_truncation_invariant_and_embargoed():
    m = _synthetic_macro(1400, seed=3)
    f = _feat(m)
    cfg = V.LogitWFConfig(refit_every=63, min_train_days=500, eval_start="2006-06-01")
    full = V.walk_forward_logit(f, m, cfg)
    cut = m.index[1100]
    mt = m.loc[:cut]
    trunc = V.walk_forward_logit(_feat(mt), mt, cfg)
    common = trunc.index
    assert np.allclose(full.loc[common, "p_close"], trunc["p_close"])
    assert (full.loc[common, "on_close"] == trunc["on_close"]).all()
    # mutating bars after `cut` must not change anything up to `cut`
    m2 = m.copy()
    m2.loc[m2.index > cut, ["open", "high", "low", "close"]] *= 0.7
    mut = V.walk_forward_logit(_feat(m2), m2, cfg)
    assert np.allclose(mut.loc[common, "p_close"], trunc["p_close"])


def test_asym_walk_forward_is_truncation_invariant():
    m = _synthetic_macro(1300, seed=4)
    f = _feat(m)
    cfg = V.AsymWFConfig(lam_enter=3.0, lam_exit=0.5, refit_every=63, min_train_days=500, eval_start="2006-06-01")
    full = V.walk_forward_asym(f, cfg)
    cut = m.index[1000]
    trunc = V.walk_forward_asym(_feat(m.loc[:cut]), cfg)
    assert (full.loc[trunc.index] == trunc).all()


# --------------------------------------------------------------------------------------
# offline fallback curve
# --------------------------------------------------------------------------------------
def test_fallback_proxy_curve_used_without_vix3m():
    m = _synthetic_macro(600, seed=5)
    f_on = _feat(m, use_vix3m=True)
    f_off = _feat(m, use_vix3m=False)

    def same(a, b):
        k = a.notna() & b.notna()
        return bool(k.sum() > 100) and np.allclose(a[k], b[k]) and bool((a.isna() == b.isna()).all())

    assert same(f_off["v3b_curve"], f_off["vix_curve_proxy"])
    k = f_on["v3b_curve"].notna() & f_on["vix_curve_proxy"].notna()
    assert not np.allclose(f_on.loc[k, "v3b_curve"], f_on.loc[k, "vix_curve_proxy"])
    expect = np.log(f_on["vix"] / m["vix3m"])
    assert np.allclose(f_on.loc[k, "v3b_curve"], expect[k])
    m_missing = _synthetic_macro(600, seed=5, with_vix3m=False)
    f_auto = _feat(m_missing, use_vix3m=True)                 # no VIX3M series -> automatic proxy
    assert same(f_auto["v3b_curve"], f_auto["vix_curve_proxy"])


# --------------------------------------------------------------------------------------
# throttle
# --------------------------------------------------------------------------------------
def test_throttle_only_touches_listed_sleeves_on_gate_days():
    from backtest.v3b_book import apply_throttle

    days = pd.bdate_range("2022-03-01", periods=4)
    t = pd.DataFrame({"sleeve": ["gap_pead", "panic_hammer", "gap_pead", "gap_pead"],
                      "signal_session": pd.DatetimeIndex(days).tz_localize("America/New_York"),
                      "size_mult": 1.0, "net_R": [1.0, 2.0, -1.0, 0.5]})
    gate = pd.Series([1.0, 1.0, 0.0, 1.0], index=days)
    dropped = apply_throttle(t, gate, ["gap_pead"], 0.0)
    assert list(dropped["sleeve"]) == ["panic_hammer", "gap_pead"]
    half = apply_throttle(t, gate, ["gap_pead"], 0.5)
    assert list(half["size_mult"]) == [0.5, 1.0, 1.0, 0.5]


# --------------------------------------------------------------------------------------
# real macro cache: causality on pre-2019 data
# --------------------------------------------------------------------------------------
@pytest.mark.slow
def test_real_macro_signals_truncation_invariant_pre2019():
    if not config.MACRO_REGIME_CACHE_FILE.is_file():
        pytest.skip("macro cache missing")
    m = pd.read_parquet(config.MACRO_REGIME_CACHE_FILE)
    m.index = pd.DatetimeIndex(m.index).normalize()
    m1, m2 = m.loc[:"2014-06-30"], m.loc[:"2016-06-30"]
    f1, f2 = _feat(m1), _feat(m2)
    specs = [{"family": "ts_gate"}, {"family": "ts_gate", "soft_width": 0.05}, {"family": "r2macro"},
             {"family": "logit", "thr_mult": 2.0},
             {"family": "asym_jm", "lam_enter": 4.0, "lam_exit": 1.0, "refit_every": 63}]
    for sp in specs:
        s1, s2 = V.signal_close(f1, m1, sp), V.signal_close(f2, m2, sp)
        assert float((s1 - s2.loc[s1.index]).abs().max()) == 0.0, sp


# --------------------------------------------------------------------------------------
# protocol / artifact integrity
# --------------------------------------------------------------------------------------
def _need(*names):
    for n in names:
        if not (RES / n).is_file():
            pytest.skip(f"{n} not produced yet")


def test_v3b_protocol_order_and_temporal_locks():
    _need("preregistration.json", "macro_cal.json", "freeze.json", "holdout_done.json")
    pr = json.loads((RES / "preregistration.json").read_text())
    mc = json.loads((RES / "macro_cal.json").read_text())
    fz = json.loads((RES / "freeze.json").read_text())
    hd = json.loads((RES / "holdout_done.json").read_text())
    ts = lambda s: pd.Timestamp(s.rsplit(" ", 1)[0])  # noqa: E731
    assert ts(pr["written"]) <= ts(mc["ran"]) <= ts(fz["frozen"]) <= ts(hd["started"]) <= ts(hd["finished"])
    assert mc["macro_last"] <= "2018-12-31" and mc["cal_end"] == "2018-12-31"
    assert fz["prereg_written"] == pr["written"] and fz["macro_cal_ran"] == mc["ran"] and hd["frozen"] == fz["frozen"]
    # the signal / book code that produced every number is the code that was pre-registered
    for k in ("regime_v3b", "v3b_book", "macro_cache"):
        assert pr["code_sha16"][k] == mc["code_sha16"][k] == fz["code_sha16"][k]
    from research import v2_common as C
    assert C.file_sha16(ROOT / "features" / "regime_v3b.py") == pr["code_sha16"]["regime_v3b"]
    assert C.file_sha16(ROOT / "backtest" / "v3b_book.py") == pr["code_sha16"]["v3b_book"]


def test_v3b_lab_refuses_reruns():
    _need("preregistration.json", "macro_cal.json", "freeze.json", "holdout_done.json")
    from research import v3b_regime_lab as LAB
    for fn in (LAB.section_macro_cal, LAB.section_discovery, LAB.section_holdout):
        with pytest.raises(SystemExit):
            fn()


def test_v3b_calibration_followed_the_preregistered_rule():
    _need("macro_cal.json", "macro_cal_grid.csv")
    from research import v3b_regime_lab as LAB
    mc = json.loads((RES / "macro_cal.json").read_text())
    grid = pd.read_csv(RES / "macro_cal_grid.csv")
    for name, keys in (("A1_ajm_vel_eq50", ["lam_enter", "lam_exit"]), ("S1_logit_eq50", ["thr_mult"])):
        g = grid[grid["candidate"] == name].to_dict("records")
        pick = LAB.calib_pick(g)
        assert {k: pick[k] for k in keys} == mc["calibrated"][name]
        assert sum(r["picked"] for r in g) == 1


def test_v3b_plateau_and_fallback_flags_are_consistent():
    _need("freeze.json")
    fz = json.loads((RES / "freeze.json").read_text())
    l0 = fz["baselines"]["L0"]["2019-2023"]
    for name, g in fz["gates"].items():
        nb = g["neighbours"]
        assert len(nb) == 6
        n_beat = sum(bool(v["sharpe"] > l0["sharpe"] and v["calmar"] > l0["calmar"]) for v in nb.values())
        assert n_beat == g["g1"]["plateau"]["n_beat"] and g["g1"]["plateau"]["need"] == 5
        assert g["g1"]["plateau"]["pass"] == (n_beat >= 5)
        fb = g["fallback_proxy_curve"]
        assert fb["edge_depends_on_vix3m"] == (fb["primary_beats_L0"] and not fb["fallback_beats_L0"])
        assert g["eligible"] == (g["G0"] and g["G1"])
        assert 0.0 < g["g1"]["perm_null"]["p_value"] <= 1.0


def test_v3b_config_profile_and_promotion_flag_follow_the_gates():
    _need("freeze.json", "holdout_done.json")
    fz = json.loads((RES / "freeze.json").read_text())
    hd = json.loads((RES / "holdout_done.json").read_text())
    assert config.V3B_BOOK_PROFILES["trident_v3b_regime"] == fz["spec"]
    assert config.V3B_PROMOTED == bool(hd["promoted"]) == bool(fz["status"] == "selected" and hd["G2_pass"])
    assert config.V3B_DEFAULT_BOOK == ("trident_v3b_regime" if config.V3B_PROMOTED else "trident_v2_lo")
    assert config.V3_PROMOTED is False


def test_v3_negative_record_untouched():
    _need("v3_regime_hashes_start.json")
    ref = json.loads((RES / "v3_regime_hashes_start.json").read_text())["sha256"]
    for rel, h in ref.items():
        assert _sha256(config.RESEARCH_DIR / rel) == h, rel
