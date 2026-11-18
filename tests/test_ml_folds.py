"""Phase 3 on multi-month labels: purging / embargo stay leak-free when [entry_ts, exit_ts] spans months,
tiny samples degrade to passthrough, and the default feature contract is unchanged."""
import numpy as np
import pandas as pd
import pytest

import config
import models.ml_pipeline_stub as ml

DEFAULT_27 = [
    "zscore", "ou_score", "half_life_days", "beta", "rvol_z", "natr_14", "rsi_14", "gap_atr", "resid_ret_1d",
    "resid_ret_5d", "sector_ret_5d", "drop_from_high_atr", "rally_from_low_atr", "range_retracement_pct",
    "bar_close_pos", "bar_is_green", "vix_level", "vix_zscore_20d", "has_news", "news_count_24h", "sentiment_score",
    "materiality_score", "novelty_score", "is_oversold_overreaction", "bad_news_absorption", "absorption_score",
    "overreaction_x_gap",
]


def synthetic_events(n, seed=0, start="2008-01-02", end="2026-06-30", hold=(60, 252), with_longterm=True):
    """Labelled candidates whose holding periods last 60-252 business days (Sleeve 2 style)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    sig = pd.DatetimeIndex(np.sort(rng.choice(days, n, replace=True))) + pd.Timedelta(hours=21)
    entry = pd.DatetimeIndex([d + pd.offsets.BDay(1) for d in sig.normalize()]) + pd.Timedelta(hours=14, minutes=30)
    held = rng.integers(hold[0], hold[1] + 1, n)
    exit_ = pd.DatetimeIndex([e + pd.offsets.BDay(int(h)) for e, h in zip(entry, held)])
    ev = pd.DataFrame({c: rng.normal(size=n) for c in ml.CORE_FEATURES})
    ev["natr_14"] = np.abs(ev["natr_14"]) + 1.0
    if with_longterm:
        for c in ml.LONGTERM_FEATURES:
            ev[c] = rng.normal(size=n)
    r = rng.normal(0.1, 1.0, n)
    ev["signal_ts"], ev["entry_ts"], ev["exit_ts"] = sig.tz_localize("UTC"), entry.tz_localize("UTC"), exit_.tz_localize("UTC")
    ev["net_R"], ev["R"], ev["net_ret"] = r, r + 0.03, r * 0.05
    ev["sessions_held"], ev["tp_dist_atr"] = held, 5.0
    ev["exit_reason"] = rng.choice(["tp", "sl", "vertical", "trail"], n)
    ev["period"] = np.where(sig.normalize() <= pd.Timestamp(config.DESIGN_END), "design", "holdout")
    ev["nlp_pass"], ev["base_taken"] = True, True
    ev["symbol"] = rng.choice(["SPY", "XLK", "XLF", "XLE"], n)
    return ev


def brute_force_overlaps(folds, entry, exit_, embargo_days):
    """Pairwise check, independent of the splitter's own span logic."""
    e, x = ml._to_utc(entry).asi8, ml._to_utc(exit_).asi8
    overlaps = breaches = 0
    for f in folds:
        if f.train_idx.size == 0:
            continue
        tr, va = f.train_idx, f.val_idx
        overlaps += int(((e[tr][:, None] <= x[va][None, :]) & (x[tr][:, None] >= e[va][None, :])).sum())
        if f.kind == "cv":
            end = ml._to_utc(exit_)[va].max()
            emb = (end + pd.offsets.BDay(embargo_days)).value
            breaches += int(((e[tr] > end.value) & (e[tr] <= emb)).sum())
        else:
            breaches += int((x[tr] >= f.val_start_ts.value).sum())
    return overlaps, breaches


@pytest.mark.parametrize("embargo", [5, 21, 63])
def test_purged_cv_on_multi_month_spans(embargo):
    ev = synthetic_events(600, seed=1, end=config.DESIGN_END)
    folds = ml.PurgedEmbargoSplitter(5, embargo).split(ev["entry_ts"], ev["exit_ts"])
    n = ml.audit_folds(folds, ev["signal_ts"], ev["entry_ts"], ev["exit_ts"], np.ones(len(ev), bool), embargo)
    assert n == 5
    assert brute_force_overlaps(folds, ev["entry_ts"], ev["exit_ts"], embargo) == (0, 0)
    # multi-month labels overlap heavily, so purging must actually bite - far more than on 5-session labels
    assert sum(f.n_purged for f in folds) > 60
    short = synthetic_events(600, seed=1, end=config.DESIGN_END, hold=(1, 5))
    short_folds = ml.PurgedEmbargoSplitter(5, embargo).split(short["entry_ts"], short["exit_ts"])
    assert sum(f.n_purged for f in folds) > 5 * sum(f.n_purged for f in short_folds)
    assert sorted(np.concatenate([f.val_idx for f in folds]).tolist()) == list(range(len(ev)))


def test_audit_catches_a_planted_leak():
    ev = synthetic_events(300, seed=2, end=config.DESIGN_END)
    folds = ml.PurgedEmbargoSplitter(5, 5).split(ev["entry_ts"], ev["exit_ts"])
    f = folds[2]
    entry, exit_ = ml._to_utc(ev["entry_ts"]), ml._to_utc(ev["exit_ts"])
    span_lo, span_hi = entry[f.val_idx].min(), exit_[f.val_idx].max()
    purged = np.flatnonzero(np.asarray((entry <= span_hi) & (exit_ >= span_lo)))
    leak = np.setdiff1d(purged, f.val_idx)[:1]
    assert leak.size == 1
    f.train_idx = np.sort(np.concatenate([f.train_idx, leak]))
    with pytest.raises(AssertionError, match="overlaps the validation span"):
        ml.audit_folds(folds, ev["signal_ts"], ev["entry_ts"], ev["exit_ts"], np.ones(len(ev), bool), 5)


def test_full_pipeline_on_multi_month_events():
    """Design purged CV + holdout walk-forward with 60-252 day labels: audited, scored once, no label leakage."""
    ev = synthetic_events(900, seed=3)
    pipe = ml.MLPipeline(use_ml=True, spec=ml.MLSpec(), design_end=config.DESIGN_END,
                         wf_refit_dates=config.ML_WF_REFIT_DATES)
    out = pipe.run_oos(ev)
    scored = out["ml_fold"].astype(str) != "unscored"
    assert scored.all()
    n = ml.audit_folds(pipe.folds_, out["signal_ts"], out["entry_ts"], out["exit_ts"], scored.to_numpy(), pipe.embargo_days)
    assert n == len(pipe.folds_) >= 6
    assert brute_force_overlaps(pipe.folds_, out["entry_ts"], out["exit_ts"], pipe.embargo_days) == (0, 0)
    wf = [f for f in pipe.folds_ if f.kind == "wf"]
    exit_ = ml._to_utc(out["exit_ts"])
    for f in wf:        # a walk-forward fit only sees labels that were already closed at the refit date
        assert exit_[f.train_idx].max() < f.val_start_ts and f.n_purged > 0
    # corrupting every label outside a fold's training set leaves that fold's scores bit-identical
    f = pipe.folds_[1]
    hacked = ev.copy()
    outside = np.setdiff1d(np.arange(len(ev)), f.train_idx)
    hacked.loc[outside, "net_R"] = -hacked.loc[outside, "net_R"] * 7.0 + 3.0
    out2 = ml.MLPipeline(use_ml=True, spec=ml.MLSpec(), design_end=config.DESIGN_END,
                         wf_refit_dates=config.ML_WF_REFIT_DATES).run_oos(hacked)
    assert np.array_equal(out["p_confirm"].to_numpy()[f.val_idx], out2["p_confirm"].to_numpy()[f.val_idx])


@pytest.mark.parametrize("n_design,n_holdout", [(3, 2), (1, 0), (0, 4), (12, 9), (40, 30)])
def test_small_samples_degrade_to_passthrough(n_design, n_holdout):
    """Sleeve 2's rare triggers: too few events to fit -> confirm all at 1.0x, still audited, never a crash."""
    d = synthetic_events(n_design, seed=4, start="2020-01-02", end=config.DESIGN_END) if n_design else None
    h = synthetic_events(n_holdout, seed=5, start="2024-01-02", end="2025-12-31") if n_holdout else None
    ev = pd.concat([x for x in (d, h) if x is not None], ignore_index=True)
    pipe = ml.MLPipeline(use_ml=True, spec=ml.MLSpec(), design_end=config.DESIGN_END,
                         wf_refit_dates=config.ML_WF_REFIT_DATES)
    out = pipe.run_oos(ev)
    assert len(out) == n_design + n_holdout
    assert out["ml_confirmed"].all() and (out["size_mult"] == 1.0).all()
    assert out["ml_fold"].astype(str).str.endswith("_passthrough").all()
    assert np.allclose(out["sized_net_R"], out["net_R"])
    assert all(not log["fitted"] for log in pipe.fold_log_)
    ml.print_ml_report(pipe.report_)        # the report must render on a passthrough run as well


def test_feature_contract():
    assert ml.ML_FEATURE_COLUMNS == DEFAULT_27 and list(ml.MLSpec().features) == DEFAULT_27
    assert list(ml.spec_from_config(config).features) == DEFAULT_27
    assert "trail" in ml.TRAINABLE_EXITS and not (set(ml.LONGTERM_FEATURES) & set(DEFAULT_27))
    ev = synthetic_events(50, seed=6)
    ev.loc[3, "drawdown_from_peak_504d"], ev.loc[4, "vix_pct_252d"], ev.loc[5, "rsi_14"] = np.nan, np.inf, np.nan
    X = ml.build_feature_matrix(ev)
    assert list(X.columns) == DEFAULT_27 + ml.LONGTERM_FEATURES and np.isfinite(X.to_numpy()).all()
    assert X.loc[3, "drawdown_from_peak_504d"] == 0.0 and X.loc[4, "vix_pct_252d"] == 0.5 and X.loc[5, "rsi_14"] == 50.0
    # row-wise only: one row built alone equals the same row built inside the batch
    for i in (0, 3, 17, 49):
        assert np.array_equal(ml.build_feature_matrix(ev.iloc[[i]]).to_numpy()[0], X.to_numpy()[i])
    # event files from before the dual-sleeve change have no long-term columns: same 27 values, nothing invented
    old = ml.build_feature_matrix(ev.drop(columns=ml.LONGTERM_FEATURES))
    assert list(old.columns) == DEFAULT_27 and np.array_equal(old.to_numpy(), X[DEFAULT_27].to_numpy())
    # a formulation that asks for them on such a file fails loudly instead of training on constants
    data = ml.prepare_data(ev.drop(columns=ml.LONGTERM_FEATURES), config.DESIGN_END)
    spec = ml.MLSpec(features=tuple(DEFAULT_27 + ml.LONGTERM_FEATURES))
    with pytest.raises(KeyError, match="re-run main.py"):
        ml._feature_positions(spec, data)

    class Cfg:
        ML_EXTRA_FEATURES = ("drawdown_from_peak_504d", "vix_pct_252d")
    assert list(ml.spec_from_config(Cfg).features) == DEFAULT_27 + ["drawdown_from_peak_504d", "vix_pct_252d"]
    Cfg.ML_EXTRA_FEATURES = ("vix_peak_reversal",)       # a threshold flag is not an allowed model input
    with pytest.raises(ValueError):
        ml.spec_from_config(Cfg)
