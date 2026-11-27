"""v3b_regime_lab: pre-registered, PRE-SAMPLE-calibrated market-regime mechanisms on top of confluence_v1 (post-v3 follow-up).

    python research/v3b_regime_lab.py --sections prereg     # writes outputs/research/v3b_regime/preregistration.json
    python research/v3b_regime_lab.py --sections macro_cal  # <= 2018-12-31 ONLY: calibration + G0 screens -> macro_cal.json
    python research/v3b_regime_lab.py --sections discovery  # <= 2023-12-29 ONLY: G1 gates, plateau, nulls -> freeze.json
    python research/v3b_regime_lab.py --sections holdout    # ONE-SHOT 2024-01-02 -> 2026-10-30 (refuses a second run)
    python research/v3b_regime_lab.py --sections report     # writes outputs/research/v3b_regime_report.md

Bias disclosure (also written into the pre-registration): 2019-2023 and 2024-2026 were already observed by v1, v2 and v3.
Every v3b threshold / grid choice is either inherited unchanged from earlier versions, a first-principles boundary, or picked
by the deterministic rule below on 2007-2018 macro data; nothing is tuned on 2019-2026. This is a post-v3 follow-up on
previously viewed equity windows: treat 2019-2023 as a re-test and 2024-2026 as a confirmation, not a clean holdout.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from research import v2_common as C  # noqa: E402
from backtest import ls_book as LB  # noqa: E402
from backtest import v3b_book as VB  # noqa: E402
from backtest.portfolio_sim import book_metrics, book_sleeve_attribution, book_year_table  # noqa: E402
from data.macro_loader import load_or_fetch_macro_regime  # noqa: E402
from features import regime_v3b as V  # noqa: E402
from features.regime_features import compute_regime_features  # noqa: E402

OUT = config.RESEARCH_DIR
RES = OUT / "v3b_regime"
PREREG = RES / "preregistration.json"
MACRO_CAL = RES / "macro_cal.json"
FREEZE = RES / "freeze.json"
HOLD_DONE = RES / "holdout_done.json"
REPORT = OUT / "v3b_regime_report.md"

CAL_END = "2018-12-31"
SPAN_RULE = ("2007-01-03", CAL_END)          # rule signals: nothing is fitted, the whole span is out of sample
SPAN_WF = ("2010-01-04", CAL_END)            # walk-forward models: first refit 2010-01-04 on 2007-2009 history
PRE_EPISODES = {"GFC 2008-09": ("2008-09-01", "2009-03-31"), "2010 flash": ("2010-04-23", "2010-07-30"),
                "2011 downgrade": ("2011-07-22", "2011-10-31"), "2015 Aug": ("2015-08-17", "2015-09-30"),
                "2016 Jan-Feb": ("2015-12-29", "2016-02-29"), "2018 Feb": ("2018-01-26", "2018-04-30"),
                "2018 Q4": ("2018-10-01", "2018-12-31")}
PRE_TROUGHS = ("2008-11-20", "2009-03-09", "2010-07-02", "2011-10-03", "2015-08-25", "2016-02-11", "2018-02-08")
POST_TROUGHS = ("2020-03-23", "2022-10-14", "2025-04-08")       # same dates as the v3 report (diagnostic only)
W_DESIGN = {"2019-2023": (C.START, C.LOCK_END), "2019-20": (C.START, "2020-12-31"), "2021-23": ("2021-01-04", C.LOCK_END)}
W_HOLD = {"2024-2026": (C.HOLD_START, C.FULL_END), "2021-2026": ("2021-01-04", C.FULL_END),
          "2019-2026": (C.START, C.FULL_END)}
BULL_DESIGN = (2019, 2021, 2023)
BULL_HOLD = (2024, 2025, 2026)
TOL_PP = 1.0
R2_DD_TOL_PP = 1.0
STRESS_RT = (10.0, 20.0, 30.0)
STRESS_BORROW = (100.0, 300.0)
N_PERM = 500
PERM_P_MAX = 0.10
PERM_SEED = 20261121
MIN_EPISODES = 3
MIN_ACTIVE_SESSIONS = 10

# ======================================================================================
# Baselines (v2 R2 / R3 specs copied verbatim from research/v3_regime_lab.py; v3 M4a = config.V3_BOOK_PROFILES)
# ======================================================================================
V2_REG = {"trend_sma": 50, "slope_lookback": 10, "chop_period": 14, "chop_threshold": 55.0, "breadth_sma": 50,
          "bull_breadth_min": 0.50, "bear_breadth_max": 0.45, "vix_sma": 10, "vix_bear_min": 18.0, "min_persist": 1}
_R2_SLEEVE = {"kind": "regime_overlay", "mode": "equity_short", "active_regimes": ["BEAR_ACTIVE"], "use_sub_regime": True,
              "weight": 0.50, "max_frac_equity": 0.50, "band": 0.01, "regime": dict(V2_REG)}
_R3_SLEEVE = {"kind": "regime_overlay", "mode": "beta_hedge", "active_regimes": ["BEAR_ACTIVE"], "use_sub_regime": True,
              "weight": 1.0, "max_frac_equity": 1.0, "band": 0.01, "regime": dict(V2_REG)}
BASELINES = {
    "L0": {"long": {"portfolio": "L0"}, "sleeves": [], "sim": {}},
    "R2_active_bear_overlay": {"long": {"portfolio": "L0"}, "sleeves": [dict(_R2_SLEEVE)], "sim": {}},
    "R3_active_bear_beta_hedge": {"long": {"portfolio": "L0"}, "sleeves": [dict(_R3_SLEEVE)], "sim": {}},
    "L1+R2": {"long": {"portfolio": "L1"}, "sleeves": [dict(_R2_SLEEVE)], "sim": {}},
    "v3_M4a_cjm3_eq50": copy.deepcopy(config.V3_BOOK_PROFILES["trident_v3_regime_ls"]),
}

# ======================================================================================
# Candidates (pre-registered). "CAL" = filled by the macro_cal rule on 2007-2018 data.
# ======================================================================================
SIG_V1 = {"family": "ts_gate", "curve_min": 0.0, "soft_width": 0.0, "trend_sma": 50, "slope_lookback": 10,
          "require_trend": True, "impulse": "sma10"}
SIG_V2 = dict(SIG_V1, soft_width=0.05)
SIG_A1 = {"family": "asym_jm", "lam_enter": "CAL", "lam_exit": "CAL", "feature_cols": list(V.VELOCITY_COLS),
          "refit_every": 21, "min_train_days": 756, "eval_start": SPAN_WF[0]}
SIG_S1 = {"family": "logit", "horizon": 10, "dd_thr": 0.05, "C": 0.1, "thr_mult": "CAL", "refit_every": 63,
          "min_train_days": 756, "eval_start": SPAN_WF[0], "feature_cols": list(V.CLASSIFIER_COLS)}
SIG_G1 = {"family": "cjm_gate", "n_states": 3, "lam": 15.0, "grid_step": 0.20, "refit_every": 21, "min_train_days": 756,
          "eval_start": SPAN_WF[0], "gate": "ema10"}
SIG_R2MACRO = {"family": "r2macro", "vix_min": 18.0}
OV_EQ50 = {"mode": "equity_short", "weight": 0.50, "max_frac_equity": 0.50, "band": 0.01}


def v3b_spec(sig: dict, overlay: Optional[dict] = OV_EQ50, throttle: Optional[dict] = None, long: str = "L0",
             use_vix3m: bool = True) -> dict:
    return {"long": {"portfolio": long},
            "v3b": {"signal": copy.deepcopy(sig), "use_vix3m": bool(use_vix3m),
                    "overlay": copy.deepcopy(overlay) if overlay else None,
                    "throttle": copy.deepcopy(throttle) if throttle else None},
            "sim": {}}


CANDIDATES = {
    "V1_tsgate_eq50": {"hypothesis": "H-VIXCurve (hard)", "spec": v3b_spec(SIG_V1),
                       "rationale": "R2's BEAR_ACTIVE idea with survivor-universe breadth replaced by CBOE term-structure "
                                    "backwardation (VIX >= VIX3M: near-term fear above 3-month), so the whole rule is "
                                    "testable on 2007-2018. Trend (SMA50 + 10d slope) and the fast VIX > SMA10 exit are "
                                    "inherited unchanged from R2; 0 is the natural backwardation boundary. No fitted "
                                    "parameter."},
    "V2_tssoft_eq50": {"hypothesis": "H-VIXCurve (soft sizing)", "spec": v3b_spec(SIG_V2),
                       "rationale": "Same gate, but size ramps linearly with backwardation depth over log(VIX/VIX3M) in "
                                    "[-0.05, +0.05] (about +-5% around flat) instead of a step, to shrink marginal "
                                    "triggers."},
    "A1_ajm_vel_eq50": {"hypothesis": "H-Asym", "spec": v3b_spec(SIG_A1),
                        "rationale": "2-state jump model on velocity-only features (VIX impulse, 5d change of the VIX "
                                     "curve, 5d return, HAR weekly/monthly RV spread; no slow level memory) with "
                                     "lam_enter >= lam_exit: evidence must accumulate to enter BEAR, release is cheap. "
                                     "lam pair picked on 2010-2018 walk-forward by the calibration rule."},
    "S1_logit_eq50": {"hypothesis": "H-Return-Aligned", "spec": v3b_spec(SIG_S1),
                      "rationale": "Supervised, return-aligned: L2 logistic P(SPY falls >= 5% within 10 sessions after "
                                   "the next open), expanding refits every 63 sessions with an 11-session embargo; hedge "
                                   "ON when p exceeds thr_mult x the training crash base rate. thr_mult picked on "
                                   "2010-2018 walk-forward by the calibration rule."},
    "G1_cjmgate_eq50": {"hypothesis": "H-VIXCurve (CJM x impulse)", "spec": v3b_spec(SIG_G1),
                        "rationale": "v3's continuous jump model (K=3, lam=15, unchanged) multiplied by I(VIX > EMA10): "
                                     "the statistical state can only hedge while short-horizon fear is still rising, "
                                     "which removes the post-trough holding that sank v3 M4a."},
    "T1_tsgate_throttle": {"hypothesis": "H-Two-Sided (long-side sizing, no short)",
                           "spec": v3b_spec(SIG_V1, overlay=None, throttle={"sleeves": ["gap_pead"], "mult": 0.0}),
                           "rationale": "Use the V1 gate for sizing instead of shorting: new gap_pead (earnings-gap "
                                        "continuation) entries signalled on gate days are skipped; panic_hammer is never "
                                        "throttled (v2 found it earns in BEAR states - disclosed as prior knowledge). "
                                        "Untestable on 2007-2018 (no stock events): economically pre-registered only."},
}
CAL_GRIDS = {
    "A1_ajm_vel_eq50": [{"lam_enter": le, "lam_exit": le * r} for le in (2.0, 4.0, 8.0, 16.0) for r in (0.0, 0.25)],
    "S1_logit_eq50": [{"thr_mult": t} for t in (1.25, 1.5, 2.0, 2.5)],
}
CAL_RULE = ("On the walk-forward out-of-sample span 2010-01-04 -> 2018-12-31, proxy book = 0.5 x SPY (open-to-open) "
            "+ overlay (5 bps / side, 100 bps borrow). Keep grid points with ON share in [2%, 25%] and >= 5 episodes; pick "
            "the largest proxy Sharpe gain (with - without overlay); ties -> fewer switches / yr. If no point qualifies, "
            "pick the largest proxy Sharpe gain overall.")


def neighbour_specs(name: str, spec: dict) -> Dict[str, dict]:
    """Pre-registered neighbours (relative to the calibrated centre); every candidate has 6."""
    v = spec["v3b"]
    sig = v["signal"]

    def mk(sig_patch=None, ov_patch=None, th_patch=None, drop_feat=None):
        sp = copy.deepcopy(spec)
        s = sp["v3b"]["signal"]
        if sig_patch:
            s.update(sig_patch)
        if drop_feat:
            s["feature_cols"] = [c for c in s["feature_cols"] if c != drop_feat]
        if ov_patch:
            sp["v3b"]["overlay"].update(ov_patch)
            if "weight" in ov_patch:
                sp["v3b"]["overlay"]["max_frac_equity"] = ov_patch["weight"]
        if th_patch:
            sp["v3b"]["throttle"].update(th_patch)
        return sp

    if name in ("V1_tsgate_eq50", "V2_tssoft_eq50"):
        cm = float(sig["curve_min"])
        nb = {"N_curve-0.05": mk({"curve_min": cm - 0.05}), "N_curve+0.05": mk({"curve_min": cm + 0.05}),
              "N_ema10": mk({"impulse": "ema10"}), "N_w0.375": mk(ov_patch={"weight": 0.375})}
        if name == "V1_tsgate_eq50":
            nb.update({"N_sma38": mk({"trend_sma": 38}), "N_sma63": mk({"trend_sma": 63})})
        else:
            nb.update({"N_width0.025": mk({"soft_width": 0.025}), "N_width0.10": mk({"soft_width": 0.10})})
        return nb
    if name == "A1_ajm_vel_eq50":
        le, lx = float(sig["lam_enter"]), float(sig["lam_exit"])
        r = lx / le if le > 0 else 0.0
        r_alt = 0.25 if r == 0.0 else 0.0
        return {"N_lam_x0.5": mk({"lam_enter": le * 0.5, "lam_exit": lx * 0.5}),
                "N_lam_x2": mk({"lam_enter": le * 2.0, "lam_exit": lx * 2.0}),
                f"N_exitratio{r_alt:g}": mk({"lam_exit": le * r_alt}),
                "N_refit63": mk({"refit_every": 63}),
                "N_drop_d5curve": mk(drop_feat="d5_vix_curve"),
                "N_drop_ret5": mk(drop_feat="ret_5d")}
    if name == "S1_logit_eq50":
        t = float(sig["thr_mult"])
        return {"N_thr_x0.8": mk({"thr_mult": t * 0.8}), "N_thr_x1.25": mk({"thr_mult": t * 1.25}),
                "N_C0.025": mk({"C": 0.025}), "N_C0.4": mk({"C": 0.4}),
                "N_refit21": mk({"refit_every": 21}), "N_dd0.04": mk({"dd_thr": 0.04})}
    if name == "G1_cjmgate_eq50":
        return {"N_lam8": mk({"lam": 8.0}), "N_lam25": mk({"lam": 25.0}), "N_refit63": mk({"refit_every": 63}),
                "N_gate_sma10": mk({"gate": "sma10"}), "N_w0.375": mk(ov_patch={"weight": 0.375}),
                "N_w0.625": mk(ov_patch={"weight": 0.625})}
    if name == "T1_tsgate_throttle":
        return {"N_curve-0.05": mk({"curve_min": -0.05}), "N_curve+0.05": mk({"curve_min": 0.05}),
                "N_ema10": mk({"impulse": "ema10"}), "N_sma38": mk({"trend_sma": 38}), "N_sma63": mk({"trend_sma": 63}),
                "N_mult0.5": mk(th_patch={"mult": 0.5})}
    raise KeyError(name)


PREREG_DOC = {
    "title": "Project Trident v3b - pre-sample-calibrated market-regime mechanisms (post-v3 follow-up), pre-registration",
    "bias_disclosure": (
        "2019-2023 and 2024-2026 were already observed across v1, v2 and v3 (including v2 R2 / R3, v3 M4a and the L1 + R2 "
        "ablation). v3b is therefore a post-v3 follow-up on previously viewed equity windows: 2019-2023 is a re-test and "
        "2024-2026 a confirmation, not a clean holdout. To limit hindsight: (1) every candidate is macro-only (SPY OHLC + "
        "VIX + VIX3M) so it is measurable on 2007-2018; (2) all thresholds are inherited unchanged from v2 / v3, are "
        "first-principles boundaries, or are picked by CAL_RULE on <= 2018-12-31 data in the macro_cal section; (3) the "
        "researcher explored only pre-2019 macro data before writing this file (record: research/v3b_explore_pre2019.py, "
        "outputs/research/v3b_regime/explore_pre2019/). Pre-2019 exploration found that every short overlay tried lost "
        "money on its own over 2007-2018 and that SPY forward returns were HIGHER, not lower, in stress states; that "
        "finding is recorded here before any 2019+ v3b statistic is computed."),
    "data": "Long book: offline cache (85 surviving large caps + SPY + 12 ETFs, 1D 2018-10 -> 2026-10). Macro: "
            "version_3/data/cache/macro_regime.parquet (SPY spliced from yfinance before 2018-10-29, VIX, VIX3M).",
    "conventions": "Signal decided at the close of t, overlay traded at the open of t+1 (equity_short: target short = "
                   "weight x signal x equity, band 1%); throttle reads the signal at the close of the entry's signal "
                   "session. Walk-forward models refit on expanding windows (causal) through 2019+; their "
                   "hyper-parameters are frozen by this file + macro_cal.",
    "baselines": BASELINES,
    "candidates": CANDIDATES,
    "calibration_grids": CAL_GRIDS,
    "calibration_rule": CAL_RULE,
    "neighbours": "neighbour_specs(): 6 per candidate, relative to the calibrated centre (thresholds +-0.05 log-pts, "
                  "trend window +-25%, weight -25% / +25%, lambda x0.5 / x2, thr_mult x0.8 / x1.25, C x0.25 / x4, "
                  "refit 21 <-> 63, feature ablations, throttle 0.5)",
    "G0_macro_screen (2007-2018 only; T1: S2 only)": [
        "S1: h-weighted mean SPY forward return over 5 AND 10 sessions (open of the acted session -> open +h) < 0",
        "S2: switches / yr < the R2-macro reference (R2 without breadth) on the same span",
        "S3: proxy book 0.5 x SPY + overlay: Sharpe AND Calmar >= the proxy without the overlay",
        "spans: rule signals 2007-01-03 -> 2018-12-31; walk-forward signals 2010-01-04 -> 2018-12-31",
    ],
    "G1_discovery (2019-2023, bars truncated at 2023-12-29)": [
        "vs L0 at base (10 bps RT / 100 bps borrow) AND stress (20 / 100): strictly higher Sharpe, Sortino, Calmar, P&L; "
        "smaller MaxDD % and $",
        "replication: in 2019-20 AND in 2021-23 separately, higher Sharpe, Calmar, P&L and smaller MaxDD % than L0",
        "plateau: >= ceil(0.75 x 6) = 5 neighbours beat L0 on 2019-2023 Sharpe AND Calmar",
        "constant-ratio timing null (same mode, constant h = mean h on 2019-2023; T1: uniform gap_pead scale with the "
        "same throttled share): beaten on Sharpe AND Calmar",
        f"shuffled-regime null: {N_PERM} circular shifts (21 .. n-21 sessions) of the close signal inside 2019-2023; "
        f"one-sided p = (1 + #null Sharpe >= actual) / (1 + {N_PERM}) <= {PERM_P_MAX}",
        "beat v2 R2 on 2019-2023: Sharpe AND Calmar strictly higher, MaxDD % no more than 1.0 pp deeper than R2's",
        "bull years 2019 / 2021 / 2023: return >= L0's - 1.0 pp",
        f"activity: >= {MIN_EPISODES} episodes and >= {MIN_ACTIVE_SESSIONS} active sessions on 2019-2023 "
        "(T1: >= 3 throttled trades)",
    ],
    "G2_holdout (one shot, 2024-01-02 -> 2026-10-30)": [
        "frozen book vs L0 on 2024-2026 AND 2019-2026 at base AND stress (20 / 100): higher Sharpe, Sortino, Calmar, P&L, "
        "smaller MaxDD % and $",
        "vs v2 R2 on 2024-2026 AND 2019-2026: Sharpe AND Calmar higher, MaxDD % no more than 1.0 pp deeper",
        "bull years 2024 / 2025 / 2026: return >= L0's - 1.0 pp",
        "net P&L > 0 at 30 bps RT + 300 bps borrow in every window",
    ],
    "informational (not gates)": [
        "offline fallback: candidate rerun with use_vix3m=False (curve = log(VIX / SMA63 VIX)); flag edge_depends_on_vix3m "
        "if the primary beats L0 on 2019-2023 Sharpe AND Calmar and the fallback does not",
        "L1 ablation: candidate on the L1 (SEC_bar1) long book; reported only - the frozen book stays on L0, because L1 "
        "was rejected by v2's own year rule and adopting it after seeing v3's L1 + R2 numbers would be hindsight",
        "all candidates are re-run on 2024-2026 after the freeze as diagnostics; only the frozen book decides promotion",
    ],
    "disclosures": [
        "Before this file was written, a plumbing smoke test ran every spec on 2019-01-02 -> 2019-02-28 and printed no "
        "performance number; it did reveal one structural count: T1's V1 gate removes 1 of the 258 L0 trades on "
        "2019-2023 (T1 is therefore likely to fail its activity gate). T1 is kept exactly as designed - redesigning it "
        "on that 2019+ count would be hindsight.",
        "Causality smoke test (pre-2019 only): every family's signal is identical on data truncated at 2015-06-30 and "
        "2017-06-30 (max abs diff 0.0); crash labels stop 11 sessions before the truncation date.",
    ],
    "selection": "Eligible = G0 AND G1 pass. Freeze the eligible candidate with the highest 2019-2023 Calmar. If none is "
                 "eligible, freeze the highest 2019-2023 Sharpe candidate as best_attempt_not_promoted (holdout still runs "
                 "once). V3B_PROMOTED = True only if the frozen book is eligible AND passes G2.",
}


# ======================================================================================
# Helpers
# ======================================================================================
def save(name: str, obj) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RES / f"{name}.csv", index=False)
    else:
        (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=C.jdefault))


def load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def code_hashes() -> dict:
    files = {"lab": Path(__file__), "regime_v3b": ROOT / "features" / "regime_v3b.py",
             "v3b_book": ROOT / "backtest" / "v3b_book.py", "macro_cache": config.MACRO_REGIME_CACHE_FILE}
    return {k: C.file_sha16(p) for k, p in files.items()}


def macro_upto(end: str) -> pd.DataFrame:
    m = pd.read_parquet(config.MACRO_REGIME_CACHE_FILE)
    m.index = pd.DatetimeIndex(m.index).normalize()
    m = m.loc[m.index <= pd.Timestamp(end)].copy()
    assert m.index.max() <= pd.Timestamp(end), f"temporal lock violated: {m.index.max()} > {end}"
    return m


def make_ctx(end: str) -> LB.BookContext:
    d1, vix = C.load_daily(end)
    macro_df, meta = load_or_fetch_macro_regime(config.MACRO_REGIME_CACHE_FILE, d1[config.MARKET_BENCHMARK], vix,
                                                end=end, offline=True)
    assert macro_df.index.max() <= pd.Timestamp(end), f"macro leaked past {end}: {macro_df.index.max()}"
    for k, df in d1.items():
        assert C._last_date(df) <= pd.Timestamp(end), f"{k} bars leak past {end}"
    ctx = LB.BookContext(cfg=config, d1=d1, vix=vix, paths=C.paths_of(d1), start=C.START, end=end,
                         period_fn=C.PERIOD_FN, fetch_start=C.FETCH_START, stocks=C.STOCKS, etfs=C.ETFS,
                         macro_df=macro_df)
    ctx._cache["macro_meta"] = meta
    return ctx


def resolved_candidates() -> Dict[str, dict]:
    """Candidates with CAL placeholders filled from macro_cal.json."""
    cal = load_json(MACRO_CAL)
    out = copy.deepcopy(CANDIDATES)
    for name, c in out.items():
        if name in cal.get("calibrated", {}):
            c["spec"]["v3b"]["signal"].update(cal["calibrated"][name])
        assert "CAL" not in json.dumps(c["spec"]), f"{name} still has an uncalibrated parameter"
    return out


# ---------------- macro (pre-2019) evaluation ----------------
def proxy_eval(macro: pd.DataFrame, sig_close: pd.Series, weight: float, w0: str, w1: str) -> dict:
    """Overlay on SPY alone: h_t = weight x signal(close t-1), held open_t -> open_t+1; proxy = 0.5 SPY + overlay."""
    o = macro["open"].astype(float)
    h = V.to_session_ratio(sig_close.reindex(macro.index).fillna(0.0), weight)
    r = (o.shift(-1) / o - 1.0).fillna(0.0)
    ov = -h * r - 0.0005 * h.diff().abs().fillna(h.abs()) - h * 0.01 / 252.0
    base = 0.5 * r
    sel = (macro.index >= pd.Timestamp(w0)) & (macro.index <= pd.Timestamp(w1))
    ov, base, hs, rs = ov[sel], base[sel], h[sel], r[sel]
    yrs = len(ov) / 252.0

    def st(x):
        eq = (1.0 + x).cumprod()
        dd = float((eq / eq.cummax() - 1.0).min())
        cagr = float(eq.iloc[-1] ** (1.0 / yrs) - 1.0)
        return cagr, dd, (float(x.mean() / x.std() * np.sqrt(252.0)) if x.std() > 0 else 0.0)

    c0, d0, s0 = st(base)
    c1, d1, s1 = st(base + ov)
    act = hs > 1e-9
    switches = int((act != act.shift(1)).iloc[1:].sum())
    episodes = int((act & ~act.shift(1, fill_value=False)).sum())
    fw = {}
    for hz in (5, 10, 20):
        f = (o.shift(-hz) / o - 1.0).reindex(hs.index)
        ok = f.notna() & (hs > 0)
        fw[f"fwd{hz}_w_pct"] = 100.0 * float((hs[ok] * f[ok]).sum() / hs[ok].sum()) if ok.any() else np.nan
        fw[f"fwd{hz}_off_pct"] = 100.0 * float(f[(hs <= 0) & f.notna()].mean())
    return {"span": [w0, w1], "on_pct": 100.0 * float(act.mean()), "active_sessions": int(act.sum()),
            "switches_per_yr": switches / yrs, "episodes": episodes, "avg_episode": float(act.sum() / episodes) if episodes else 0.0,
            "overlay_ret_pa_pct": 100.0 * float(ov.sum()) / yrs, "proxy_sharpe": s1, "proxy_sharpe_base": s0,
            "proxy_dsharpe": s1 - s0, "proxy_maxdd_pct": 100.0 * d1, "proxy_maxdd_base_pct": 100.0 * d0,
            "proxy_calmar": c1 / abs(d1) if d1 else np.nan, "proxy_calmar_base": c0 / abs(d0) if d0 else np.nan, **fw}


def pre_episode_table(macro: pd.DataFrame, sig_close: pd.Series, weight: float) -> Dict[str, dict]:
    o = macro["open"].astype(float)
    h = V.to_session_ratio(sig_close.reindex(macro.index).fillna(0.0), weight)
    r = (o.shift(-1) / o - 1.0).fillna(0.0)
    ov = -h * r - 0.0005 * h.diff().abs().fillna(h.abs()) - h * 0.01 / 252.0
    out = {}
    for nm, (a, b) in PRE_EPISODES.items():
        s = (macro.index >= pd.Timestamp(a)) & (macro.index <= pd.Timestamp(b))
        out[nm] = {"overlay_pct_equity": 100.0 * float(ov[s].sum()), "hedged_sessions": int((h[s] > 0).sum()),
                   "spy_ret_pct": 100.0 * float((1 + r[s]).prod() - 1.0)}
    return out


def post_trough_stats(sessions: pd.DatetimeIndex, active: np.ndarray, troughs) -> Dict[str, dict]:
    """Active sessions among the 15 after each trough and the exit lag (sessions until first inactive, from the trough)."""
    out = {}
    for t in troughs:
        ts = pd.Timestamp(t)
        if not (sessions[0] <= ts <= sessions[-1]):
            continue
        p = int(sessions.searchsorted(ts))
        if p + 15 >= len(sessions):
            continue
        post = active[p + 1: p + 16]
        lag = 0
        while p + lag < len(active) and active[p + lag]:
            lag += 1
        out[t] = {"post15_active": int(post.sum()), "exit_lag_sessions": int(lag)}
    return out


def calib_pick(rows: List[dict]) -> dict:
    ok = [r for r in rows if 2.0 <= r["on_pct"] <= 25.0 and r["episodes"] >= 5]
    pool = ok or rows
    return max(pool, key=lambda r: (r["proxy_dsharpe"], -r["switches_per_yr"]))


# ---------------- book diagnostics ----------------
def signal_of(ctx, spec: dict) -> pd.Series:
    v = spec["v3b"]
    return VB.signal_close(ctx, v["signal"], v.get("use_vix3m", True))


def session_ratio(ctx, spec: dict, res=None) -> Tuple[pd.Series, str]:
    """Session-indexed hedge ratio actually handed to the overlay (any spec) and the overlay mode."""
    _, ov, _ = VB.build_book(ctx, spec)
    if ov is None:
        return pd.Series(dtype=float), "none"
    h = ov.hedge_ratio.copy()
    h.index = pd.DatetimeIndex(h.index).normalize()
    return h, ov.mode


def window_sessions(ctx, w0: str, w1: str) -> pd.DatetimeIndex:
    s = pd.DatetimeIndex(ctx.paths[config.MARKET_BENCHMARK].sessions)
    if s.tz is not None:
        s = s.tz_localize(None)
    s = s.normalize()
    return s[(s >= pd.Timestamp(w0)) & (s <= pd.Timestamp(w1))]


def overlay_diag(ctx, spec: dict, res, w0: str, w1: str) -> dict:
    sess = window_sessions(ctx, w0, w1)
    yrs = max(len(sess) / 252.0, 1e-9)
    h, mode = session_ratio(ctx, spec)
    hv = h.reindex(sess).fillna(0.0).to_numpy(float) if len(h) else np.zeros(len(sess))
    act = hv > 1e-9
    v2 = LB.regime(ctx, V2_REG)["sub_regime"].reindex(sess).fillna("CHOP").to_numpy()
    rec = v2 == "BEAR_RECOVERY"
    spy = ctx.paths[config.MARKET_BENCHMARK]
    o = pd.Series(spy.open, index=pd.DatetimeIndex(spy.sessions).normalize())
    o = o[~o.index.duplicated(keep="last")]
    fw = {}
    for hz in (5, 10, 20):
        f = (o.shift(-hz) / o - 1.0).reindex(sess).to_numpy(float)     # open of the acted session -> open +hz
        ok = np.isfinite(f) & act
        fw[f"fwd{hz}_w_pct"] = 100.0 * float((hv[ok] * f[ok]).sum() / hv[ok].sum()) if ok.any() else np.nan
        off = np.isfinite(f) & ~act
        fw[f"fwd{hz}_off_pct"] = 100.0 * float(f[off].mean()) if off.any() else np.nan
    ovdf = res.overlay
    ex = (ovdf["shares"] != 0).to_numpy() if len(ovdf) else np.zeros(0, dtype=bool)
    episodes = int((act[1:] & ~act[:-1]).sum() + (1 if len(act) and act[0] else 0))
    return {"mode": mode, "switches_per_yr": float(np.sum(act[1:] != act[:-1]) / yrs) if len(act) > 1 else 0.0,
            "tv_per_yr": float(np.abs(np.diff(hv)).sum() / yrs) if len(hv) > 1 else 0.0,
            "episodes": episodes, "active_sessions": int(act.sum()),
            "hedged_days_exec": int(ex.sum()), "avg_episode": float(act.sum() / episodes) if episodes else 0.0,
            "overlay_pnl": float(ovdf["pnl_usd"].sum()) if len(ovdf) else 0.0,
            "overlay_cost": float(ovdf["cost_usd"].sum()) if len(ovdf) else 0.0,
            "overlay_borrow": float(ovdf["borrow_usd"].sum()) if len(ovdf) else 0.0,
            "bear_rec_days": int(rec.sum()), "bear_rec_active_pct": float(100.0 * (act & rec).sum() / rec.sum()) if rec.any() else 0.0,
            "post_trough": post_trough_stats(sess, act, POST_TROUGHS), "mean_h": float(hv.mean()) if len(hv) else 0.0, **fw}


def throttle_diag(ctx, spec: dict, w0: str, w1: str) -> dict:
    sig = signal_of(ctx, spec)
    sess = window_sessions(ctx, w0, w1)
    g = sig.reindex(sess).fillna(0.0).to_numpy(float) >= 0.5
    full = LB.long_book(ctx, spec["long"]["portfolio"])
    full = LB.in_window(full, w0, w1)
    th = VB.apply_throttle(full.assign(size_mult=1.0), sig, spec["v3b"]["throttle"]["sleeves"], 1.0)
    hit = th[th["v3b_throttled"]]
    gp = full[full["sleeve"] == "gap_pead"]
    return {"gate_on_pct": 100.0 * float(g.mean()), "gate_switches_per_yr": float(np.sum(g[1:] != g[:-1]) / (len(g) / 252.0)),
            "throttled_trades": int(len(hit)), "gap_pead_trades": int(len(gp)),
            "throttled_share": float(len(hit) / max(1, len(gp))),
            "throttled_net_R": float(pd.to_numeric(hit["net_R"], errors="coerce").sum()) if len(hit) else 0.0,
            "throttled_mean_R": float(pd.to_numeric(hit["net_R"], errors="coerce").mean()) if len(hit) else np.nan,
            "kept_gap_pead_mean_R": float(pd.to_numeric(gp.loc[~gp.index.isin(hit.index), "net_R"], errors="coerce").mean())}


def g_vs(c: dict, b: dict) -> Dict[str, bool]:
    return {"sharpe": c["sharpe"] > b["sharpe"], "sortino": c["sortino"] > b["sortino"],
            "calmar": c["calmar"] > b["calmar"], "pnl": c["pnl"] > b["pnl"], "maxdd": c["maxdd"] > b["maxdd"],
            "maxdd_usd": c["maxdd_usd"] > b["maxdd_usd"]}


def bull_ok(yc: pd.DataFrame, yb: pd.DataFrame, years) -> Dict[int, bool]:
    a, b = yc.set_index("year")["ret_pct"], yb.set_index("year")["ret_pct"]
    return {int(y): bool(a.get(y, np.nan) >= b.get(y, np.nan) - TOL_PP) for y in years}


def run(ctx, spec, w0, w1, **kw):
    return VB.run_window(ctx, spec, w0, w1, **kw)


def m_of(ctx, spec, w0, w1, **kw) -> dict:
    return book_metrics(run(ctx, spec, w0, w1, **kw))


def timing_null(ctx, spec: dict, w0: str, w1: str) -> dict:
    v = spec["v3b"]
    if v.get("overlay"):
        h, _ = session_ratio(ctx, spec)
        sess = window_sessions(ctx, w0, w1)
        hm = float(h.reindex(sess).fillna(0.0).mean())
        _, ov, _ = VB.build_book(ctx, spec)
        const = dataclasses.replace(ov, hedge_ratio=pd.Series(hm, index=ov.hedge_ratio.index))
        m = m_of(ctx, spec, w0, w1, overlay_override=const)
        return {"kind": "constant_ratio", "h_const": hm, **{k: m[k] for k in ("sharpe", "calmar", "pnl", "maxdd")}}
    td = throttle_diag(ctx, spec, w0, w1)
    mult = 1.0 - td["throttled_share"] * (1.0 - float(v["throttle"]["mult"]))
    base = copy.deepcopy(spec)
    base["v3b"]["throttle"] = None
    m = m_of(ctx, base, w0, w1, size_scale={"sleeves": v["throttle"]["sleeves"], "mult": mult})
    return {"kind": "uniform_scale", "scale": mult, **{k: m[k] for k in ("sharpe", "calmar", "pnl", "maxdd")}}


def perm_null(ctx, spec: dict, w0: str, w1: str, actual_sharpe: float, n: int = N_PERM) -> dict:
    sig = signal_of(ctx, spec).copy()
    sess = window_sessions(ctx, w0, w1)
    pos = sig.index.isin(sess)
    vals = sig[pos].to_numpy(float)
    m = len(vals)
    rng = np.random.default_rng(PERM_SEED)
    offs = rng.integers(21, max(22, m - 21), size=n)
    sh = []
    for k in offs:
        s2 = sig.copy()
        s2[pos] = np.roll(vals, int(k))
        sh.append(book_metrics(run(ctx, spec, w0, w1, signal_override=s2))["sharpe"])
    sh = np.asarray(sh)
    p = float((1 + np.sum(sh >= actual_sharpe)) / (1 + n))
    return {"n": int(n), "p_value": p, "null_sharpe_mean": float(sh.mean()), "null_sharpe_p90": float(np.quantile(sh, 0.9)),
            "actual_sharpe": float(actual_sharpe)}


# ======================================================================================
# Sections
# ======================================================================================
def section_prereg() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if PREREG.is_file():
        C.log(f"preregistration.json exists ({load_json(PREREG)['written']}) - not overwritten")
        return
    doc = dict(PREREG_DOC, written=stamp(), code_sha16=code_hashes(),
               note="Written before macro_cal, discovery and holdout; never edited afterwards.")
    PREREG.write_text(json.dumps(doc, indent=2, default=C.jdefault))
    C.log(f"wrote {PREREG}")


def section_macro_cal() -> None:
    if not PREREG.is_file():
        raise SystemExit("refusing: preregistration.json missing (run --sections prereg first)")
    if MACRO_CAL.is_file():
        raise SystemExit("refusing: macro_cal.json exists - the pre-sample calibration already ran")
    t0 = time.time()
    m = macro_upto(CAL_END)
    feats = {True: V.add_v3b_features(compute_regime_features(m), m, use_vix3m=True),
             False: V.add_v3b_features(compute_regime_features(m), m, use_vix3m=False)}
    f = feats[True]
    ref = {span: proxy_eval(m, V.signal_close(f, m, SIG_R2MACRO), 0.5, *span) for span in (SPAN_RULE, SPAN_WF)}
    grid_rows, calibrated = [], {}
    for name, grid in CAL_GRIDS.items():
        base_sig = CANDIDATES[name]["spec"]["v3b"]["signal"]
        rows = []
        for g in grid:
            sig = dict(base_sig, **g)
            s = V.signal_close(f, m, sig)
            e = proxy_eval(m, s, 0.5, *SPAN_WF)
            rows.append({"candidate": name, **g, **{k: e[k] for k in ("on_pct", "episodes", "switches_per_yr",
                                                                       "proxy_dsharpe", "overlay_ret_pa_pct",
                                                                       "fwd5_w_pct", "fwd10_w_pct")}})
        pick = calib_pick(rows)
        calibrated[name] = {k: pick[k] for k in grid[0]}
        grid_rows += [dict(r, picked=bool(all(r[k] == pick[k] for k in grid[0]))) for r in rows]
        C.log(f"  calibrated {name}: {calibrated[name]} (proxy dSharpe {pick['proxy_dsharpe']:+.3f})")

    screens, rows_out = {}, []
    for name, c in CANDIDATES.items():
        sig = dict(c["spec"]["v3b"]["signal"], **calibrated.get(name, {}))
        span = SPAN_WF if sig["family"] in ("asym_jm", "logit", "cjm_gate") else SPAN_RULE
        w = float((c["spec"]["v3b"]["overlay"] or {"weight": 0.5})["weight"])
        res = {}
        for use3m in (True, False):
            s = V.signal_close(feats[use3m], m, sig)
            e = proxy_eval(m, s, w, *span)
            e["post_trough"] = post_trough_stats(m.index, (V.to_session_ratio(s, 1.0) > 1e-9).to_numpy(), PRE_TROUGHS)
            if use3m:
                e["episodes_pre2019"] = pre_episode_table(m, s, w)
            res["primary" if use3m else "fallback_proxy_curve"] = e
        e = res["primary"]
        r2 = ref[tuple(span)]
        s1 = bool(e["fwd5_w_pct"] < 0 and e["fwd10_w_pct"] < 0) if np.isfinite(e["fwd5_w_pct"]) else False
        s2 = bool(e["switches_per_yr"] < r2["switches_per_yr"])
        s3 = bool(e["proxy_sharpe"] >= e["proxy_sharpe_base"] and e["proxy_calmar"] >= e["proxy_calmar_base"])
        throttle_only = c["spec"]["v3b"]["overlay"] is None
        g0 = s2 if throttle_only else (s1 and s2 and s3)
        screens[name] = {"span": list(span), "S1_neg_fwd": s1, "S2_less_whipsaw": s2, "S3_proxy_risk_adj": s3,
                         "G0": bool(g0), "throttle_only": throttle_only, "r2macro_switches_per_yr": r2["switches_per_yr"],
                         "metrics": res}
        rows_out.append({"candidate": name, "span": f"{span[0]}..{span[1]}", "G0": g0, "S1": s1, "S2": s2, "S3": s3,
                         **{k: e[k] for k in ("on_pct", "switches_per_yr", "episodes", "avg_episode", "overlay_ret_pa_pct",
                                              "fwd5_w_pct", "fwd10_w_pct", "fwd20_w_pct", "proxy_sharpe_base",
                                              "proxy_sharpe", "proxy_calmar_base", "proxy_calmar",
                                              "proxy_maxdd_base_pct", "proxy_maxdd_pct")},
                         "fallback_overlay_ret_pa_pct": res["fallback_proxy_curve"]["overlay_ret_pa_pct"],
                         "fallback_proxy_sharpe": res["fallback_proxy_curve"]["proxy_sharpe"]})
        C.log(f"  {name:20s} G0={g0} S1={s1} S2={s2} S3={s3} | on {e['on_pct']:.1f}% sw/yr {e['switches_per_yr']:.1f} "
              f"ov {e['overlay_ret_pa_pct']:+.2f}%/yr fwd5 {e['fwd5_w_pct']:+.2f}% fwd10 {e['fwd10_w_pct']:+.2f}%")
    doc = {"ran": stamp(), "cal_end": CAL_END, "macro_rows": int(len(m)), "macro_last": str(m.index.max().date()),
           "prereg_written": load_json(PREREG)["written"], "code_sha16": code_hashes(), "calibrated": calibrated,
           "r2macro_reference": {f"{k[0]}..{k[1]}": v for k, v in ref.items()}, "screens": screens,
           "runtime_sec": round(time.time() - t0, 1)}
    MACRO_CAL.write_text(json.dumps(doc, indent=2, default=C.jdefault))
    save("macro_cal_grid", pd.DataFrame(grid_rows))
    save("macro_cal_screens", pd.DataFrame(rows_out))
    C.log(f"macro_cal done in {time.time() - t0:.0f}s -> {MACRO_CAL}")


def eval_book_set(ctx, specs: Dict[str, dict], windows: Dict[str, Tuple[str, str]]) -> Dict[str, Dict[str, dict]]:
    return {n: {w: m_of(ctx, sp, a, b) for w, (a, b) in windows.items()} for n, sp in specs.items()}


def section_discovery() -> None:
    if not MACRO_CAL.is_file():
        raise SystemExit("refusing: macro_cal.json missing (run --sections macro_cal first)")
    if FREEZE.is_file():
        raise SystemExit("refusing: freeze.json exists - discovery already ran and froze the architecture")
    t0 = time.time()
    ctx = make_ctx(C.LOCK_END)
    cal = load_json(MACRO_CAL)
    cands = resolved_candidates()
    w_all = (C.START, C.LOCK_END)

    base = eval_book_set(ctx, BASELINES, W_DESIGN)
    base_st = {n: m_of(ctx, sp, *w_all, rt_bps=20.0, borrow_bps=100.0) for n, sp in BASELINES.items()}
    base_years = {n: book_year_table(run(ctx, sp, *w_all)) for n, sp in BASELINES.items()}
    base_diag = {}
    for n in ("R2_active_bear_overlay", "R3_active_bear_beta_hedge", "v3_M4a_cjm3_eq50"):
        base_diag[n] = overlay_diag(ctx, BASELINES[n], run(ctx, BASELINES[n], *w_all), *w_all)
    L0, R2 = base["L0"], base["R2_active_bear_overlay"]
    rows = [{"book": n, "window": w, **mm} for n, d in base.items() for w, mm in d.items()]
    rows += [{"book": n, "window": "2019-2023 stress20/100", **mm} for n, mm in base_st.items()]

    g, diag_rows, nb_rows = {}, [], []
    for name, c in cands.items():
        spec = c["spec"]
        r = {w: m_of(ctx, spec, a, b) for w, (a, b) in W_DESIGN.items()}
        res = run(ctx, spec, *w_all)
        yrs = book_year_table(res)
        st = m_of(ctx, spec, *w_all, rt_bps=20.0, borrow_bps=100.0)
        st30 = m_of(ctx, spec, *w_all, rt_bps=30.0, borrow_bps=300.0)
        rows += [{"book": name, "window": w, **mm} for w, mm in r.items()]
        rows += [{"book": name, "window": "2019-2023 stress20/100", **st}, {"book": name, "window": "2019-2023 stress30/300", **st30}]
        nbs = {}
        for nb, nsp in neighbour_specs(name, spec).items():
            nm = m_of(ctx, nsp, *w_all)
            nbs[nb] = {k: nm[k] for k in ("sharpe", "calmar", "cagr", "maxdd", "pnl")}
            nbs[nb]["beats_L0"] = bool(nm["sharpe"] > L0["2019-2023"]["sharpe"] and nm["calmar"] > L0["2019-2023"]["calmar"])
            nb_rows.append({"candidate": name, "neighbour": nb, **nbs[nb]})
        need = math.ceil(0.75 * len(nbs))
        tn = timing_null(ctx, spec, *w_all)
        pn = perm_null(ctx, spec, *w_all, r["2019-2023"]["sharpe"])
        is_ov = spec["v3b"]["overlay"] is not None
        dg = overlay_diag(ctx, spec, res, *w_all) if is_ov else throttle_diag(ctx, spec, *w_all)
        fb_spec = copy.deepcopy(spec)
        fb_spec["v3b"]["use_vix3m"] = False
        fb = m_of(ctx, fb_spec, *w_all)
        l1_spec = copy.deepcopy(spec)
        l1_spec["long"]["portfolio"] = "L1"
        l1 = m_of(ctx, l1_spec, *w_all)
        prim_beats = bool(r["2019-2023"]["sharpe"] > L0["2019-2023"]["sharpe"] and r["2019-2023"]["calmar"] > L0["2019-2023"]["calmar"])
        fb_beats = bool(fb["sharpe"] > L0["2019-2023"]["sharpe"] and fb["calmar"] > L0["2019-2023"]["calmar"])
        sub = {w: {"sharpe": r[w]["sharpe"] > L0[w]["sharpe"], "calmar": r[w]["calmar"] > L0[w]["calmar"],
                   "pnl": r[w]["pnl"] > L0[w]["pnl"], "maxdd": r[w]["maxdd"] > L0[w]["maxdd"]} for w in ("2019-20", "2021-23")}
        act_ok = (dg["episodes"] >= MIN_EPISODES and dg["active_sessions"] >= MIN_ACTIVE_SESSIONS) if is_ov \
            else dg["throttled_trades"] >= 3
        g1 = {
            "vs_L0_base": g_vs(r["2019-2023"], L0["2019-2023"]),
            "vs_L0_stress": g_vs(st, base_st["L0"]),
            "replication": sub,
            "plateau": {"n_beat": int(sum(v["beats_L0"] for v in nbs.values())), "need": need,
                        "pass": bool(sum(v["beats_L0"] for v in nbs.values()) >= need)},
            "timing_null": {**tn, "pass": bool(r["2019-2023"]["sharpe"] > tn["sharpe"] and r["2019-2023"]["calmar"] > tn["calmar"])},
            "perm_null": {**pn, "pass": bool(pn["p_value"] <= PERM_P_MAX)},
            "beat_R2": {"sharpe": r["2019-2023"]["sharpe"] > R2["2019-2023"]["sharpe"],
                        "calmar": r["2019-2023"]["calmar"] > R2["2019-2023"]["calmar"],
                        "maxdd_within_1pp": r["2019-2023"]["maxdd"] >= R2["2019-2023"]["maxdd"] - R2_DD_TOL_PP},
            "bull_years": bull_ok(yrs, base_years["L0"], BULL_DESIGN),
            "activity": bool(act_ok),
        }
        g1_pass = bool(all(g1["vs_L0_base"].values()) and all(g1["vs_L0_stress"].values())
                       and all(all(v.values()) for v in g1["replication"].values()) and g1["plateau"]["pass"]
                       and g1["timing_null"]["pass"] and g1["perm_null"]["pass"] and all(g1["beat_R2"].values())
                       and all(g1["bull_years"].values()) and g1["activity"])
        g0 = bool(cal["screens"][name]["G0"])
        failed = [k for k, ok in (("G0_macro_screen", g0),
                                  ("vs_L0_base", all(g1["vs_L0_base"].values())),
                                  ("vs_L0_stress", all(g1["vs_L0_stress"].values())),
                                  ("replication", all(all(v.values()) for v in g1["replication"].values())),
                                  ("plateau", g1["plateau"]["pass"]), ("timing_null", g1["timing_null"]["pass"]),
                                  ("perm_null", g1["perm_null"]["pass"]), ("beat_R2", all(g1["beat_R2"].values())),
                                  ("bull_years", all(g1["bull_years"].values())), ("activity", g1["activity"])) if not ok]
        g[name] = {"hypothesis": c["hypothesis"], "spec": spec, "G0": g0, "G1": g1_pass, "eligible": bool(g0 and g1_pass),
                   "failed": failed, "g1": g1, "metrics": r, "stress_20_100": st, "stress_30_300": st30,
                   "years": yrs.to_dict("records"), "neighbours": nbs, "diag": dg,
                   "fallback_proxy_curve": {"metrics": fb, "primary_beats_L0": prim_beats, "fallback_beats_L0": fb_beats,
                                            "edge_depends_on_vix3m": bool(prim_beats and not fb_beats)},
                   "L1_ablation": l1}
        rows += [{"book": f"{name} [fallback proxy curve]", "window": "2019-2023", **fb},
                 {"book": f"L1+{name}", "window": "2019-2023", **l1}]
        diag_rows.append({"candidate": name, **{k: v for k, v in dg.items() if not isinstance(v, dict)}})
        C.log(f"  {name:20s} Sh {r['2019-2023']['sharpe']:.2f} Cal {r['2019-2023']['calmar']:.2f} DD {r['2019-2023']['maxdd']:.1f}% "
              f"P&L ${r['2019-2023']['pnl']:+,.0f} | perm p {pn['p_value']:.3f} | G0 {g0} G1 {g1_pass} | failed {failed}")

    eligible = [n for n in cands if g[n]["eligible"]]
    if eligible:
        status, chosen = "selected", max(eligible, key=lambda n: g[n]["metrics"]["2019-2023"]["calmar"])
    else:
        status, chosen = "best_attempt_not_promoted", max(cands, key=lambda n: g[n]["metrics"]["2019-2023"]["sharpe"])
    freeze = {"frozen": stamp(), "prereg_written": load_json(PREREG)["written"], "macro_cal_ran": cal["ran"],
              "code_sha16": code_hashes(), "macro_meta": ctx._cache.get("macro_meta"), "status": status,
              "chosen": chosen, "eligible": eligible, "spec": g[chosen]["spec"], "gates": g,
              "baselines": base, "baselines_stress_20_100": base_st,
              "baseline_years": {n: y.to_dict("records") for n, y in base_years.items()}, "baseline_diag": base_diag,
              "runtime_sec": round(time.time() - t0, 1)}
    FREEZE.write_text(json.dumps(freeze, indent=2, default=C.jdefault))
    save("design_rows", pd.DataFrame(rows))
    save("design_neighbours", pd.DataFrame(nb_rows))
    save("design_diag", pd.DataFrame(diag_rows))
    C.log(f"FROZEN: status={status} chosen={chosen} eligible={eligible} ({time.time() - t0:.0f}s) -> {FREEZE}")


def section_holdout() -> None:
    if not FREEZE.is_file():
        raise SystemExit("refusing: freeze.json missing (run --sections discovery first)")
    if HOLD_DONE.is_file():
        raise SystemExit("refusing: holdout_done.json exists - the one-shot 2024-2026 evaluation already ran")
    t0 = time.time()
    fz = load_json(FREEZE)
    HOLD_DONE.write_text(json.dumps({"started": stamp(), "frozen": fz["frozen"]}, indent=2))   # guard before any number
    ctx = make_ctx(C.FULL_END)
    frozen = fz["spec"]
    cands = resolved_candidates()
    books = {"L0": BASELINES["L0"], "R2_active_bear_overlay": BASELINES["R2_active_bear_overlay"],
             "R3_active_bear_beta_hedge": BASELINES["R3_active_bear_beta_hedge"], "L1+R2": BASELINES["L1+R2"],
             "v3_M4a_cjm3_eq50": BASELINES["v3_M4a_cjm3_eq50"], "FROZEN": frozen}
    books.update({n: c["spec"] for n, c in cands.items() if n != fz["chosen"]})
    W_ALL = dict(W_HOLD, **{"2019-2023": W_DESIGN["2019-2023"]})
    met = {n: {w: m_of(ctx, sp, a, b) for w, (a, b) in W_ALL.items()} for n, sp in books.items()}
    stress = {}
    for rt in STRESS_RT:
        for bb in STRESS_BORROW:
            key = f"{rt:g}/{bb:g}"
            stress[key] = {n: {w: m_of(ctx, books[n], a, b, rt_bps=rt, borrow_bps=bb) for w, (a, b) in W_ALL.items()}
                           for n in ("L0", "R2_active_bear_overlay", "FROZEN")}
    idle_none = {n: {w: m_of(ctx, books[n], a, b, idle="none") for w, (a, b) in W_ALL.items()}
                 for n in ("L0", "R2_active_bear_overlay", "FROZEN")}
    years = {n: book_year_table(run(ctx, books[n], C.START, C.FULL_END)) for n in books}
    attrib = {n: book_sleeve_attribution(run(ctx, books[n], C.START, C.FULL_END)).to_dict("records")
              for n in ("L0", "R2_active_bear_overlay", "FROZEN")}
    diags = {}
    for n, sp in books.items():
        if n == "L0":
            continue
        for w, (a, b) in (("2024-2026", W_HOLD["2024-2026"]), ("2019-2026", W_HOLD["2019-2026"])):
            if VB.is_v3b(sp) and sp["v3b"].get("overlay") is None:
                diags.setdefault(n, {})[w] = throttle_diag(ctx, sp, a, b)
            else:
                diags.setdefault(n, {})[w] = overlay_diag(ctx, sp, run(ctx, sp, a, b), a, b)
    fb = {}
    for n, sp in books.items():
        if VB.is_v3b(sp):
            s2 = copy.deepcopy(sp)
            s2["v3b"]["use_vix3m"] = False
            fb[n] = {w: m_of(ctx, s2, a, b) for w, (a, b) in W_ALL.items()}
    l1 = {}
    for n, sp in books.items():
        if VB.is_v3b(sp):
            s2 = copy.deepcopy(sp)
            s2["long"]["portfolio"] = "L1"
            l1[n] = {w: m_of(ctx, s2, a, b) for w, (a, b) in W_ALL.items()}

    def g2_of(n: str) -> Tuple[dict, bool]:
        gg = {}
        for w in ("2024-2026", "2019-2026"):
            gg[f"vs_L0_base_{w}"] = g_vs(met[n][w], met["L0"][w])
            st_n = m_of(ctx, books[n], *W_ALL[w], rt_bps=20.0, borrow_bps=100.0) if n not in stress["20/100"] \
                else stress["20/100"][n][w]
            gg[f"vs_L0_stress_{w}"] = g_vs(st_n, stress["20/100"]["L0"][w])
            gg[f"vs_R2_{w}"] = {"sharpe": met[n][w]["sharpe"] > met["R2_active_bear_overlay"][w]["sharpe"],
                                "calmar": met[n][w]["calmar"] > met["R2_active_bear_overlay"][w]["calmar"],
                                "maxdd_within_1pp": met[n][w]["maxdd"] >= met["R2_active_bear_overlay"][w]["maxdd"] - R2_DD_TOL_PP}
        gg["bull_years"] = bull_ok(years[n], years["L0"], BULL_HOLD)
        p30 = {w: m_of(ctx, books[n], a, b, rt_bps=30.0, borrow_bps=300.0)["pnl"] > 0 for w, (a, b) in W_ALL.items()}
        gg["pnl_positive_30_300"] = p30
        ok = all(all(v.values()) for v in gg.values())
        return gg, bool(ok)

    g2, g2_pass = g2_of("FROZEN")
    g2_diag = {n: g2_of(n)[1] for n in books if n not in ("L0", "FROZEN")}
    promoted = bool(fz["status"] == "selected" and g2_pass)
    done = {"started": load_json(HOLD_DONE)["started"], "finished": stamp(), "frozen": fz["frozen"], "chosen": fz["chosen"],
            "freeze_status": fz["status"], "G2": g2, "G2_pass": g2_pass, "promoted": promoted,
            "G2_pass_diagnostic_other_books": g2_diag, "metrics": met, "stress": stress, "idle_none": idle_none,
            "years": {n: y.to_dict("records") for n, y in years.items()}, "attribution": attrib, "diag": diags,
            "fallback_proxy_curve": fb, "L1_ablation": l1, "runtime_sec": round(time.time() - t0, 1)}
    HOLD_DONE.write_text(json.dumps(done, indent=2, default=C.jdefault))
    rows = [{"book": n, "window": w, **mm} for n, d in met.items() for w, mm in d.items()]
    save("final_table", pd.DataFrame(rows))
    save("final_stress", pd.DataFrame([{"rt_borrow": k, "book": n, "window": w, **mm} for k, d in stress.items()
                                       for n, dd in d.items() for w, mm in dd.items()]))
    save("final_years", pd.concat([y.assign(book=n) for n, y in years.items()], ignore_index=True))
    C.log(f"HOLDOUT: chosen={fz['chosen']} G2={g2_pass} promoted={promoted} ({time.time() - t0:.0f}s) -> {HOLD_DONE}")


def section_report() -> None:
    from research import v3b_report
    v3b_report.write_report()


SECTIONS = {"prereg": section_prereg, "macro_cal": section_macro_cal, "discovery": section_discovery,
            "holdout": section_holdout, "report": section_report}


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="+", choices=list(SECTIONS), required=True)
    a = ap.parse_args(argv)
    for s in a.sections:
        C.log(f"=== section {s} ===")
        SECTIONS[s]()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
