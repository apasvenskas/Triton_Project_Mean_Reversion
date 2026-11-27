"""v3b_audit: quantitative checks behind the v3 audit findings, run on PRE-2019 macro data only.

Every statistic here uses the macro cache truncated at 2018-12-31 (asserted); nothing reads 2019+ bars.

    python research/v3b_audit.py      # -> outputs/research/v3b_regime/audit_v3.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from features.regime_features import CORE_FEATURE_COLS, compute_regime_features  # noqa: E402
from features.statistical_regimes import (CausalGaussianHMM, HMMParams, WalkForwardConfig,  # noqa: E402
                                          walk_forward_regime)

CAL_END = pd.Timestamp("2018-12-31")
OUT = config.RESEARCH_DIR / "v3b_regime" / "audit_v3.json"
PRE_TROUGHS = ("2011-10-03", "2015-08-25", "2016-02-11")   # pre-2019 SPY closing lows inside the 2011-2018 OOS span


def macro_pre2019() -> pd.DataFrame:
    m = pd.read_parquet(config.MACRO_REGIME_CACHE_FILE)
    m.index = pd.DatetimeIndex(m.index).normalize()
    m = m.loc[m.index <= CAL_END].copy()
    assert m.index.max() <= CAL_END
    return m


def splice_check(m: pd.DataFrame) -> dict:
    meta = json.loads(config.MACRO_REGIME_CACHE_FILE.with_name("macro_regime_meta.json").read_text())
    anc = pd.Timestamp(meta["spy_d1_start"])
    w = m.loc[anc - pd.Timedelta(days=7): anc + pd.Timedelta(days=4), ["close"]].copy()
    w["ret_pct"] = 100.0 * w["close"].pct_change()
    r = np.log(m["close"]).diff().dropna()
    return {"anchor": str(anc.date()), "closes_around_anchor": {str(k.date()): round(float(v), 4) for k, v in w["close"].items()},
            "ret_pct_around_anchor": {str(k.date()): (None if not np.isfinite(v) else round(float(v), 3)) for k, v in w["ret_pct"].items()},
            "max_abs_daily_logret_pre2019": float(r.abs().max()),
            "note": "SPY total return on 2018-10-29 was about -0.55%; a large jump on the anchor day would flag a scale mismatch"}


def hmm_sticky_check(feat: pd.DataFrame) -> dict:
    cols = list(CORE_FEATURE_COLS)
    v = feat[cols + ["stress_proxy"]].dropna()
    x = v[cols].to_numpy(float)
    z = np.clip((x - x.mean(0)) / np.maximum(x.std(0), 1e-6), -5, 5)
    st = v["stress_proxy"].to_numpy(float)
    out = {"n_obs": int(len(z))}
    for k in (0.0, 50.0, 500.0):
        m = CausalGaussianHMM(HMMParams(n_states=2, sticky_kappa=k, n_init=3, seed=42)).fit(z, st)
        _, hard = m.filter_online(z)
        sw = int(np.sum(hard[1:] != hard[:-1]))
        out[f"kappa_{k:g}"] = {"A_diag": [round(float(a), 4) for a in np.diag(m.A_)],
                               "expected_duration_days": [round(float(1.0 / max(1e-9, 1.0 - a)), 1) for a in np.diag(m.A_)],
                               "filtered_switches_per_yr": round(sw / (len(z) / 252.0), 2)}
    out["note"] = ("sticky_kappa is added once to xi_sum, whose diagonal holds ~T pseudo-transitions; at T~3000 a kappa of 50 "
                   "moves A_ii by well under 0.01, so the prior does not control persistence")
    return out


def wf_refit_check(feat: pd.DataFrame) -> dict:
    res = {}
    cfgs = {
        "M1a_hmm2_k50": WalkForwardConfig(model_kind="hmm", n_states=2, sticky_kappa=50.0, eval_start="2011-01-03"),
        "M3a_jm2_lam5": WalkForwardConfig(model_kind="jm", n_states=2, lam=5.0, eval_start="2011-01-03"),
        "M4a_cjm3_lam15": WalkForwardConfig(model_kind="cjm", n_states=3, lam=15.0, grid_step=0.20, eval_start="2011-01-03"),
    }
    for name, cfg in cfgs.items():
        wf = walk_forward_regime(feat, cfg)
        valid = feat[list(cfg.feature_cols) + ["stress_proxy"]].notna().all(axis=1)
        vidx = feat.index[valid]
        pos_es = int(vidx.searchsorted(pd.Timestamp(cfg.eval_start)))
        anchors = set(vidx[list(range(max(cfg.min_train_days, pos_es), len(vidx), cfg.refit_every))])
        sc = wf["state_close"].loc[wf.index >= pd.Timestamp(cfg.eval_start)]
        bear = sc == (cfg.n_states - 1)
        flips = bear.ne(bear.shift(1)) & bear.shift(1).notna()
        flip_days = set(sc.index[flips.to_numpy()])
        on_anchor = len(flip_days & anchors)
        yrs = len(sc) / 252.0
        post = {}
        for t in PRE_TROUGHS:
            ts = pd.Timestamp(t)
            p = int(sc.index.searchsorted(ts))
            post[t] = f"{int(bear.iloc[p + 1:p + 16].sum())}/15"
        # bear-state SPY forward 10d (open-to-open from the session the state is acted on)
        o = pd.read_parquet(config.MACRO_REGIME_CACHE_FILE)["open"]
        o.index = pd.DatetimeIndex(o.index).normalize()
        o = o.loc[o.index <= CAL_END]
        fwd10 = (o.shift(-10) / o - 1.0)
        act = wf["state"].loc[sc.index] == (cfg.n_states - 1)
        f = fwd10.reindex(sc.index)
        ok = f.notna()
        res[name] = {
            "bear_share_pct": round(100.0 * float(bear.mean()), 1),
            "bear_switches_per_yr": round(len(flip_days) / yrs, 2),
            "switches_on_refit_days": on_anchor,
            "switches_total": len(flip_days),
            "pct_switches_on_refit_days": round(100.0 * on_anchor / max(1, len(flip_days)), 1),
            "refit_day_share_pct": round(100.0 * len(anchors & set(sc.index)) / len(sc), 1),
            "post_trough_15d_bear": post,
            "spy_fwd10_bear_pct": round(100.0 * float(f[act & ok].mean()), 2),
            "spy_fwd10_other_pct": round(100.0 * float(f[~act & ok].mean()), 2),
        }
    return res


def vol_memory_check(feat: pd.DataFrame) -> dict:
    """Sessions after each trough until a level vs a velocity feature normalizes (back below its 2007-2018 median)."""
    out = {}
    med = {c: float(feat[c].median()) for c in ("dd_vol_21d", "rv_22d", "vix_curve_1m3m", "vix_impulse_10d", "ret_5d")}
    for t in ("2009-03-09",) + PRE_TROUGHS:
        p = int(feat.index.searchsorted(pd.Timestamp(t)))
        row = {}
        for c in ("dd_vol_21d", "rv_22d", "vix_curve_1m3m"):
            s = feat[c].iloc[p:]
            hit = np.flatnonzero((s <= med[c]).to_numpy())
            row[c] = int(hit[0]) if len(hit) else None
        for c in ("vix_impulse_10d",):
            s = feat[c].iloc[p:]
            hit = np.flatnonzero((s <= 0.0).to_numpy())
            row[c + "<=0"] = int(hit[0]) if len(hit) else None
        out[t] = row
    out["medians_2007_2018"] = {k: round(v, 4) for k, v in med.items()}
    return out


def main() -> int:
    m = macro_pre2019()
    feat = compute_regime_features(m)
    res = {"cal_end": str(CAL_END.date()), "rows": int(len(m)),
           "splice": splice_check(m), "hmm_sticky": hmm_sticky_check(feat),
           "walk_forward_refit": wf_refit_check(feat), "vol_memory_after_troughs": vol_memory_check(feat)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
