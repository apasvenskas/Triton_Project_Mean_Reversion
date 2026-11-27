"""v3b_explore_pre2019: hypothesis exploration on PRE-2019 macro data only (SPY + VIX + VIX3M, 2007-01-03 -> 2018-12-31).

This is the researcher's exploration record for v3b (kept for disclosure of every variant looked at). It never reads a
2019+ bar: the macro cache is truncated at 2018-12-31 and asserted. Nothing here touches the stock book.

Overlay accounting (same convention as backtest.portfolio_sim.simulate_book, equity_short mode): a state decided at the
close of session t-1 sets h_t, traded at the OPEN of t; overlay return over [open_t, open_t+1] = -h_t * (O_t+1 / O_t - 1);
costs 5 bps per side on |h_t - h_t-1|, borrow 100 bps / yr on h_t.  Proxy book = 0.5 x SPY (open-to-open) + overlay.

    python research/v3b_explore_pre2019.py rules      # rule-based gates
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from features.regime_features import compute_regime_features  # noqa: E402

CAL_END = pd.Timestamp("2018-12-31")
OUTD = config.RESEARCH_DIR / "v3b_regime" / "explore_pre2019"
TROUGHS = ("2008-11-20", "2009-03-09", "2010-07-02", "2011-10-03", "2015-08-25", "2016-02-11", "2018-02-08")
SUBS = {"2007-09": ("2007-01-03", "2009-12-31"), "2010-12": ("2010-01-01", "2012-12-31"),
        "2013-16": ("2013-01-01", "2016-12-31"), "2017-18": ("2017-01-01", "2018-12-31")}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_parquet(config.MACRO_REGIME_CACHE_FILE)
    m.index = pd.DatetimeIndex(m.index).normalize()
    m = m.loc[m.index <= CAL_END].copy()
    assert m.index.max() <= CAL_END, "temporal lock violated"
    f = compute_regime_features(m)
    return m, f


def overlay_eval(m: pd.DataFrame, on_close: pd.Series, weight: float = 0.5, w0=None, w1=None) -> dict:
    """on_close: signal at the close of t (bool or [0,1]); traded at open t+1."""
    o = m["open"].astype(float)
    h = (weight * on_close.astype(float)).shift(1).fillna(0.0)          # h_t decided at close t-1
    r_oo = (o.shift(-1) / o - 1.0).fillna(0.0)                          # open_t -> open_t+1
    cost = 0.0005 * h.diff().abs().fillna(h.abs())
    borrow = h * 0.01 / 252.0
    ov = -h * r_oo - cost - borrow
    base = 0.5 * r_oo
    sel = pd.Series(True, index=m.index)
    if w0 is not None:
        sel &= m.index >= pd.Timestamp(w0)
    if w1 is not None:
        sel &= m.index <= pd.Timestamp(w1)
    ov, base, h = ov[sel], base[sel], h[sel]
    yrs = len(ov) / 252.0

    def stats(r):
        eq = (1 + r).cumprod()
        dd = float((eq / eq.cummax() - 1).min())
        cagr = float(eq.iloc[-1] ** (1 / yrs) - 1)
        sh = float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0
        return cagr, dd, sh

    c0, d0, s0 = stats(base)
    c1, d1, s1 = stats(base + ov)
    act = h > 1e-9
    sw = int((act != act.shift(1)).iloc[1:].sum())
    ep = int((act & ~act.shift(1, fill_value=False)).sum())
    return {"ov_ret_pct": 100.0 * float(ov.sum()), "ov_ret_pa": 100.0 * float(ov.sum()) / yrs,
            "on_pct": 100.0 * float(act.mean()), "switch_yr": sw / yrs, "episodes": ep,
            "avg_ep": float(act.sum() / ep) if ep else 0.0,
            "base_sh": s0, "sh": s1, "base_dd": 100 * d0, "dd": 100 * d1,
            "base_cal": c0 / abs(d0) if d0 else np.nan, "cal": c1 / abs(d1) if d1 else np.nan}


def fwd_table(m: pd.DataFrame, on_close: pd.Series) -> dict:
    o = m["open"].astype(float)
    act = on_close.astype(float).shift(1).fillna(0.0) > 0.5          # acted on at open t
    out = {}
    for hz in (5, 10, 20):
        f = (o.shift(-hz) / o - 1.0)
        ok = f.notna()
        out[f"fwd{hz}_on"] = 100 * float(f[act & ok].mean()) if (act & ok).any() else np.nan
        out[f"fwd{hz}_off"] = 100 * float(f[~act & ok].mean())
    return out


def post_trough(m: pd.DataFrame, on_close: pd.Series) -> str:
    act = on_close.astype(float).shift(1).fillna(0.0) > 0.5
    parts = []
    for t in TROUGHS:
        p = int(m.index.searchsorted(pd.Timestamp(t)))
        parts.append(f"{t[:7]}:{int(act.iloc[p + 1:p + 16].sum())}")
    return " ".join(parts)


def rule_signals(m: pd.DataFrame, f: pd.DataFrame) -> dict:
    c = m["close"].astype(float)
    vix = m["vix"].astype(float)
    vix3m = m["vix3m"].astype(float)
    sma50 = c.rolling(50, min_periods=50).mean()
    sma200 = c.rolling(200, min_periods=200).mean()
    slope = sma50 / sma50.shift(10) - 1.0
    vsma10 = vix.rolling(10, min_periods=10).mean()
    vema10 = vix.ewm(span=10, adjust=False, min_periods=10).mean()
    ts = np.log(vix / vix3m)                                              # >0 backwardation
    trend_dn = (c < sma50) & (slope < 0)
    imp = vix > vsma10
    S = {
        "R2macro (trend_dn & VIX>=18 & VIX>SMA10)": trend_dn & (vix >= 18) & imp,
        "BW (VIX/VIX3M>=1)": ts >= 0,
        "BW & VIX>SMA10": (ts >= 0) & imp,
        "BW & VIX>EMA10": (ts >= 0) & (vix > vema10),
        "BW & c<SMA50 & VIX>SMA10": (ts >= 0) & (c < sma50) & imp,
        "R2macro & BW": trend_dn & (vix >= 18) & imp & (ts >= 0),
        "c<SMA50 & VIX>SMA10 & VIX>=18": (c < sma50) & imp & (vix >= 18),
        "c<SMA200 & VIX>SMA10 & VIX>=18": (c < sma200) & imp & (vix >= 18),
        "R2macro & ret5<0": trend_dn & (vix >= 18) & imp & (f["ret_5d"] < 0),
    }
    return {k: v.fillna(False) for k, v in S.items()}


def run_rules() -> pd.DataFrame:
    m, f = load()
    rows = []
    for name, s in rule_signals(m, f).items():
        r = {"signal": name, **overlay_eval(m, s), **fwd_table(m, s), "post_trough_15d": post_trough(m, s)}
        for sub, (a, b) in SUBS.items():
            e = overlay_eval(m, s, w0=a, w1=b)
            r[f"ov_{sub}"] = e["ov_ret_pct"]
            r[f"dSh_{sub}"] = e["sh"] - e["base_sh"]
        rows.append(r)
    df = pd.DataFrame(rows)
    OUTD.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTD / "rules.csv", index=False)
    return df


def run_stat() -> pd.DataFrame:
    """Statistical / sized families, walk-forward OOS on 2010-01-04 -> 2018-12-31 (training from 2007)."""
    from features import regime_v3b as V
    from features.statistical_regimes import WalkForwardConfig, walk_forward_regime

    m, f0 = load()
    f = V.add_v3b_features(f0, m)
    oos0 = "2010-01-04"
    sigs = {}
    for nm, s in rule_signals(m, f0).items():
        if nm.startswith(("R2macro (", "BW & VIX>SMA10", "BW & c<SMA50")):
            sigs["rule: " + nm] = s.astype(float)
    sigs["ts_gate hard (trend & BW & SMA10)"] = V.ts_gate_close(f, V.TSGateParams())
    sigs["ts_gate soft w=0.05"] = V.ts_gate_close(f, V.TSGateParams(soft_width=0.05))
    sigs["ts_gate soft w=0.10"] = V.ts_gate_close(f, V.TSGateParams(soft_width=0.10))
    sigs["ts_gate notrend soft 0.05"] = V.ts_gate_close(f, V.TSGateParams(soft_width=0.05, require_trend=False))
    for k in (0.5, 1.0, 2.0):
        sigs[f"vol_managed k={k}"] = V.vol_managed_close(f, k)
    for le, lx in ((4.0, 0.0), (8.0, 0.0), (16.0, 0.0), (8.0, 2.0), (16.0, 4.0), (8.0, 8.0)):
        wf = V.walk_forward_asym(f, V.AsymWFConfig(lam_enter=le, lam_exit=lx, eval_start=oos0))
        sigs[f"asym_jm vel le={le:g} lx={lx:g}"] = wf["bear_close"]
    for C_, thr in ((0.1, 0.05), (0.1, 0.03)):
        lg = V.walk_forward_logit(f, m, V.LogitWFConfig(C=C_, dd_thr=thr, eval_start=oos0))
        base_rate = float(V.crash_labels(m, 10, thr).loc[:oos0].mean())
        for mult in (1.5, 2.0, 3.0):
            sigs[f"logit C={C_} dd={thr} p>{mult}x base({base_rate:.3f})"] = (lg["p_close"] > mult * base_rate).astype(float)
    cj = V.cjm_gate_close(f, WalkForwardConfig(model_kind="cjm", n_states=3, lam=15.0, grid_step=0.20,
                                               eval_start=oos0, min_train_days=756))
    sigs["cjm3 lam15 x impulse(EMA10)"] = cj
    wf = walk_forward_regime(f, WalkForwardConfig(model_kind="cjm", n_states=3, lam=15.0, grid_step=0.20,
                                                  eval_start=oos0, min_train_days=756))
    sigs["cjm3 lam15 (v3 M4a analogue)"] = wf["p_bear_close"]
    rows = []
    for nm, s in sigs.items():
        s = s.copy()
        s[s.index < pd.Timestamp(oos0)] = 0.0
        r = {"signal": nm, **overlay_eval(m, s, w0=oos0), **fwd_table(m.loc[oos0:], (s.loc[oos0:] > 0.5)),
             "post_trough_15d": post_trough(m, s > 0.5)}
        for sub, (a, b) in (("2010-12", ("2010-01-04", "2012-12-31")), ("2013-16", ("2013-01-01", "2016-12-31")),
                            ("2017-18", ("2017-01-01", "2018-12-31"))):
            e = overlay_eval(m, s, w0=a, w1=b)
            r[f"ov_{sub}"] = e["ov_ret_pct"]
        rows.append(r)
    df = pd.DataFrame(rows)
    OUTD.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTD / "stat.csv", index=False)
    return df


def signed_eval(m: pd.DataFrame, net_close: pd.Series, w0=None, w1=None, fin_apy: float = 0.01) -> dict:
    """net_close in [-1, 1] (+ = long SPY added to the book, - = short) decided at close t, traded at open t+1.
    Long legs pay `fin_apy` financing (forgone T-bill), short legs pay 100 bps borrow; 5 bps per side."""
    o = m["open"].astype(float)
    x = net_close.astype(float).shift(1).fillna(0.0)
    r_oo = (o.shift(-1) / o - 1.0).fillna(0.0)
    cost = 0.0005 * x.diff().abs().fillna(x.abs())
    carry = x.clip(lower=0) * fin_apy / 252.0 + (-x).clip(lower=0) * 0.01 / 252.0
    ov = x * r_oo - cost - carry
    base = 0.5 * r_oo
    sel = pd.Series(True, index=m.index)
    if w0 is not None:
        sel &= m.index >= pd.Timestamp(w0)
    if w1 is not None:
        sel &= m.index <= pd.Timestamp(w1)
    ov, base, x = ov[sel], base[sel], x[sel]
    yrs = len(ov) / 252.0

    def stats(r):
        eq = (1 + r).cumprod()
        dd = float((eq / eq.cummax() - 1).min())
        cagr = float(eq.iloc[-1] ** (1 / yrs) - 1)
        return cagr, dd, float(r.mean() / r.std() * np.sqrt(252))

    c0, d0, s0 = stats(base)
    c1, d1, s1 = stats(base + ov)
    on = x.abs() > 1e-9
    return {"ov_ret_pa": 100 * float(ov.sum()) / yrs, "long_pct": 100 * float((x > 1e-9).mean()),
            "short_pct": 100 * float((x < -1e-9).mean()), "switch_yr": int((on != on.shift(1)).iloc[1:].sum()) / yrs,
            "base_sh": s0, "sh": s1, "base_dd": 100 * d0, "dd": 100 * d1, "base_cal": c0 / abs(d0), "cal": c1 / abs(d1)}


def run_two_sided() -> pd.DataFrame:
    from features import regime_v3b as V

    m, f0 = load()
    f = V.add_v3b_features(f0, m)
    vix = f["vix"]
    trend_dn = (f["close"] < f["sma50"]) & (f["sma50_slope10"] < 0)
    bw = f["v3b_curve"] >= 0
    bw_recent = bw.astype(float).rolling(10, min_periods=1).max() > 0
    active = trend_dn & bw & (vix > f["vix_sma10"])
    sigs = {
        "RL1 long: trend_dn & VIX>=18 & VIX<=SMA10": (trend_dn & (vix >= 18) & (vix <= f["vix_sma10"])).astype(float),
        "RL2 long: BW within 10d & VIX<SMA10": (bw_recent & (vix < f["vix_sma10"])).astype(float),
        "RL3 long: VIX>=1.25x med & VIX<EMA10": ((vix >= 1.25 * f["vix_med_exp"]) & (vix < f["vix_ema10"])).astype(float),
        "RL2b long: BW within 10d & VIX<SMA10 & ~BW today": (bw_recent & ~bw & (vix < f["vix_sma10"])).astype(float),
        "short only: active (trend&BW&SMA10)": -active.astype(float),
        "two-sided: -active + RL2": (bw_recent & (vix < f["vix_sma10"])).astype(float) - active.astype(float),
    }
    rows = []
    for nm, s in sigs.items():
        for w in (0.25, 0.5):
            sig = (w * s.fillna(0.0)).clip(-1, 1)
            r = {"signal": nm, "w": w, **signed_eval(m, sig)}
            for sub, (a, b) in SUBS.items():
                e = signed_eval(m, sig, w0=a, w1=b)
                r[f"ov_{sub}"] = e["ov_ret_pa"]
                r[f"dCal_{sub}"] = e["cal"] - e["base_cal"]
                r[f"dDD_{sub}"] = e["dd"] - e["base_dd"]
            o = m["open"].astype(float)
            act = s.shift(1).fillna(0.0) > 0.5
            for hz in (5, 10, 20):
                fr = (o.shift(-hz) / o - 1.0)
                r[f"fwd{hz}_on"] = 100 * float(fr[act & fr.notna()].mean()) if act.any() else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUTD / "two_sided.csv", index=False)
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    which = sys.argv[1] if len(sys.argv) > 1 else "rules"
    if which == "rules":
        d = run_rules()
        print(d[["signal", "ov_ret_pa", "on_pct", "switch_yr", "avg_ep", "base_sh", "sh", "base_dd", "dd", "base_cal",
                 "cal"]].round(2).to_string())
        print(d[["signal", "fwd5_on", "fwd5_off", "fwd10_on", "fwd10_off", "fwd20_on", "fwd20_off"]].round(2).to_string())
        print(d[["signal", "ov_2007-09", "ov_2010-12", "ov_2013-16", "ov_2017-18", "post_trough_15d"]].round(2).to_string())
    elif which == "two":
        d = run_two_sided()
        print(d[["signal", "w", "ov_ret_pa", "long_pct", "short_pct", "switch_yr", "base_sh", "sh", "base_dd", "dd",
                 "base_cal", "cal", "fwd5_on", "fwd10_on", "fwd20_on"]].round(2).to_string())
        print(d[["signal", "w"] + [c for c in d.columns if c.startswith(("ov_", "dDD_"))]].round(2).to_string())
    elif which == "stat":
        d = run_stat()
        print(d[["signal", "ov_ret_pa", "on_pct", "switch_yr", "avg_ep", "base_sh", "sh", "base_dd", "dd", "base_cal",
                 "cal"]].round(2).to_string())
        print(d[["signal", "fwd5_on", "fwd5_off", "fwd10_on", "fwd10_off", "fwd20_on", "fwd20_off"]].round(2).to_string())
        print(d[["signal", "ov_2010-12", "ov_2013-16", "ov_2017-18", "post_trough_15d"]].round(2).to_string())


def run_trend() -> pd.DataFrame:
    """Slow time-series-momentum regimes (no vol-impulse exit), 2007-2018."""
    m, f = load()
    c = m["close"].astype(float)
    vix = m["vix"].astype(float)
    sma50, sma200 = c.rolling(50, min_periods=50).mean(), c.rolling(200, min_periods=200).mean()
    mom252 = c / c.shift(252) - 1.0
    sigs = {
        "c<SMA200": c < sma200,
        "SMA50<SMA200": sma50 < sma200,
        "mom252<0": mom252 < 0,
        "c<SMA200 & SMA50<SMA200": (c < sma200) & (sma50 < sma200),
        "c<SMA200 & VIX>=20": (c < sma200) & (vix >= 20),
        "c<SMA200 & VIX>SMA10 & VIX>=18": (c < sma200) & (vix > vix.rolling(10).mean()) & (vix >= 18),
    }
    rows = []
    for nm, s in sigs.items():
        s = s.fillna(False)
        r = {"signal": nm, **overlay_eval(m, s), **fwd_table(m, s), "post_trough_15d": post_trough(m, s)}
        for sub, (a, b) in SUBS.items():
            r[f"ov_{sub}"] = overlay_eval(m, s, w0=a, w1=b)["ov_ret_pct"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUTD / "trend.csv", index=False)
    return df


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "trend":
    d = run_trend()
    print(d[["signal", "ov_ret_pa", "on_pct", "switch_yr", "avg_ep", "base_sh", "sh", "base_dd", "dd", "base_cal",
             "cal"]].round(2).to_string())
    print(d[["signal", "fwd5_on", "fwd5_off", "fwd10_on", "fwd10_off", "fwd20_on", "fwd20_off"]].round(2).to_string())
    print(d[["signal", "ov_2007-09", "ov_2010-12", "ov_2013-16", "ov_2017-18", "post_trough_15d"]].round(2).to_string())
