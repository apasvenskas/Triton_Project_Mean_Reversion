"""Design-only sweeps for refined_swing_v2 (rules R1-R5 in research/swing_v2_lab.py). Holdout rows are never
simulated here: every metric comes from design_only(...) on the DESIGN window."""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from research.swing_v2_lab import (DESIGN_WINDOW, Config, _cluster_t, build_state, design_only,  # noqa: E402
                                   filter_mask, label_events, quick_metrics, week_boot_mean_diff,
                                   week_boot_sharpe_se)
from backtest.triple_barrier_engine import LABELLED_EXITS, BarrierParams, PortfolioParams  # noqa: E402
import models.ml_pipeline_stub as mlm  # noqa: E402

OUT = ROOT / "outputs" / "research"
SL_GRID = [1.25, 1.5, 2.0, 2.5]
TP_GRID = [2.0, 2.5, 3.0]
V_GRID = [5, 10, 15, 20]
COLS = ["n", "total_R", "mean_R", "t_week", "pf", "win%", "ret%", "maxdd%", "calmar", "sharpe", "flat%",
        "avg_lev", "max_open", "hold_sess"]


def run(st, cfg):
    ev = design_only(label_events(st, cfg))
    q = quick_metrics(st, ev, DESIGN_WINDOW)
    return q, ev


def stage_r1(st):
    rows = []
    for sl, tp, v in itertools.product(SL_GRID, TP_GRID, V_GRID):
        cfg = Config(f"sl{sl}_tp{tp}_v{v}", BarrierParams(sl_atr_mult=sl, tp_atr_mult=tp, vertical_days=v))
        q, _ = run(st, cfg)
        q.pop("daily")
        rows.append({"sl": sl, "tp": tp, "v": v, **q})
    df = pd.DataFrame(rows)
    # neighbour-averaged Sharpe on the (sl, tp, v) grid: the cell and its +/-1 steps in each dimension
    pos = {k: {x: i for i, x in enumerate(g)} for k, g in (("sl", SL_GRID), ("tp", TP_GRID), ("v", V_GRID))}
    key = {(r.sl, r.tp, r.v): r.sharpe for r in df.itertuples()}
    nb = []
    for r in df.itertuples():
        vals = [r.sharpe]
        for dim, grid in (("sl", SL_GRID), ("tp", TP_GRID), ("v", V_GRID)):
            i = pos[dim][getattr(r, dim)]
            for j in (i - 1, i + 1):
                if 0 <= j < len(grid):
                    c = {"sl": r.sl, "tp": r.tp, "v": r.v}
                    c[dim] = grid[j]
                    vals.append(key[(c["sl"], c["tp"], c["v"])])
        nb.append(float(np.mean(vals)))
    df["sharpe_nb"] = nb
    return df


R1_PICK = dict(sl_atr_mult=1.25, tp_atr_mult=2.0, vertical_days=15)


def r2_variants():
    b = BarrierParams(**R1_PICK)
    rep = dataclasses.replace
    return {
        "R1 pick (fixed 2.0 ATR)": b,
        "hybrid TP min(2 ATR, 50% swing)": rep(b, tp_mode="hybrid"),
        "milestones 25/50/25 @1/2/3 ATR, breakeven": rep(b, tp_milestones=((1.0, .25), (2.0, .5), (3.0, .25))),
        "milestones 25/50/25 @1/2/3 ATR, ladder": rep(b, tp_milestones=((1.0, .25), (2.0, .5), (3.0, .25)), milestone_stop="ladder"),
        "milestones 50/50 @2/3 ATR, breakeven": rep(b, tp_milestones=((2.0, .5), (3.0, .5))),
        "milestones 50/50 @1/2 ATR, breakeven": rep(b, tp_milestones=((1.0, .5), (2.0, .5))),
        "50% @2 ATR + runner (trail 1.5 armed @2)": rep(b, tp_milestones=((2.0, .5),), trail_atr_mult=1.5, trail_arm_atr=2.0),
        "50% @2 ATR + runner (trail 1.0 armed @2)": rep(b, tp_milestones=((2.0, .5),), trail_atr_mult=1.0, trail_arm_atr=2.0),
        "TP 3 ATR + trail 1.5 armed @1.5": rep(b, tp_atr_mult=3.0, trail_atr_mult=1.5, trail_arm_atr=1.5),
        "TP 3 ATR + trail 1.0 armed @1.5": rep(b, tp_atr_mult=3.0, trail_atr_mult=1.0, trail_arm_atr=1.5),
        "TP 2 ATR + trail 1.0 armed @1.0": rep(b, trail_atr_mult=1.0, trail_arm_atr=1.0),
        "TP 4 ATR + trail 1.5 armed @2.0": rep(b, tp_atr_mult=4.0, trail_atr_mult=1.5, trail_arm_atr=2.0),
        "TP 3 ATR + trail 1.5 from bar 0 (legacy)": rep(b, tp_atr_mult=3.0, trail_atr_mult=1.5),
        "25/50/25 @1/2/3 + 20d hold": rep(b, vertical_days=20, tp_milestones=((1.0, .25), (2.0, .5), (3.0, .25))),
        "50% @2 + runner trail 1.5 armed @2, 20d": rep(b, vertical_days=20, tp_milestones=((2.0, .5),), trail_atr_mult=1.5, trail_arm_atr=2.0),
    }


def stage_r2(st):
    rows, ref = [], None
    for name, bp in r2_variants().items():
        q, ev = run(st, Config(name, bp, exit_cost_on_fill=True))
        daily = q.pop("daily")
        if ref is None:
            ref = (q, daily)
        se = week_boot_sharpe_se(daily, ref[1]) if name != "R1 pick (fixed 2.0 ATR)" else np.nan
        dz = (q["sharpe"] - ref[0]["sharpe"]) / se if se and se > 0 else np.nan
        adopt = bool(dz >= 1.0 and q["mean_R"] >= ref[0]["mean_R"]) if np.isfinite(dz) else False
        rows.append({"variant": name, **{k: q[k] for k in COLS}, "d_sharpe": q["sharpe"] - ref[0]["sharpe"],
                     "se": se, "z": dz, "R2_adopt": adopt})
    return pd.DataFrame(rows)



R3_PICK = PortfolioParams(max_concurrent_positions=8, max_per_sector=1, priority_col="ou_score", priority_ascending=True)


def _week(ev):
    return pd.to_datetime(ev["entry_ts"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.to_period("W").astype(str).to_numpy()


def stage_r3(st):
    b = BarrierParams(**R1_PICK)
    rows = []
    for mc, ms, pr in itertools.product([None, 10, 8, 6, 5, 4], [None, 3, 2, 1], ["zscore", "ou_score"]):
        if mc is None and ms is None and pr == "ou_score":
            continue
        pp = PortfolioParams(max_concurrent_positions=mc, max_per_sector=ms, priority_col=pr, priority_ascending=True)
        q, ev = run(st, Config("caps", b, portfolio=pp, exit_cost_on_fill=True))
        q.pop("daily")
        rows.append({"max_conc": mc, "max_sector": ms, "priority": pr, **{k: q[k] for k in COLS},
                     "cap_blocked": int(ev["cap_blocked"].sum()) if "cap_blocked" in ev else 0})
    df = pd.DataFrame(rows)
    best = df["sharpe"].max()
    df["R3_eligible"] = (df["maxdd%"] >= -12.0) & (df["sharpe"] >= best - 0.05)
    return df


def stage_r4(st):
    b = BarrierParams(**R1_PICK)
    q0, ev0 = run(st, Config("v2_noml", b, portfolio=R3_PICK, exit_cost_on_fill=True))
    d0 = q0.pop("daily")
    lab = design_only(label_events(st, Config("lab", b, exit_cost_on_fill=True)))
    lab = lab[lab.exit_reason.isin(LABELLED_EXITS)]
    X = mlm.build_feature_matrix(lab)
    yr = pd.to_datetime(lab.entry_ts, utc=True).dt.year.to_numpy()
    g = lab["R"].astype(float).to_numpy()            # gross R (net_R ranks carry the natr cost artifact)
    rows = []
    for c in mlm.ML_FEATURE_COLUMNS:
        x = X[c].to_numpy()
        r = {"feature": c, "IC_design": pd.Series(x).corr(pd.Series(g), method="spearman")}
        for y in (2021, 2022, 2023):
            m = yr == y
            r[f"IC_{y}"] = pd.Series(x[m]).corr(pd.Series(g[m]), method="spearman") if np.unique(x[m]).size > 1 else np.nan
        vals = [r[f"IC_{y}"] for y in (2021, 2022, 2023)]
        r["sign_stable"] = bool(np.isfinite(vals).all() and np.all(np.sign(vals) == np.sign(r["IC_design"])))
        rows.append(r)
    ic = pd.DataFrame(rows).sort_values("IC_design", key=np.abs, ascending=False)
    stable = ic[ic.sign_stable].head(5)["feature"].tolist()

    def ml_eval(features, label):
        cfg = Config(label, b, portfolio=R3_PICK, use_ml=True, ml_features=tuple(features) if features else None,
                     exit_cost_on_fill=True)
        ev = label_events(st, cfg, design_only_ml=True)        # design rows only: purged CV folds
        q = quick_metrics(st, ev, DESIGN_WINDOW)
        d = q.pop("daily")
        tr = ev[ev.base_taken & ev.nlp_pass & ev.exit_reason.isin(LABELLED_EXITS)]
        r, s = tr.net_R.astype(float).to_numpy(), tr.size_mult.astype(float).to_numpy()
        codes, uniq = pd.factorize(_week(tr))
        rng = np.random.default_rng(4)
        grp = [np.flatnonzero(codes == k) for k in range(len(uniq))]

        def adv(idx):
            rr, ss = r[idx], s[idx]
            conf = ss > 0
            return (ss[conf] * rr[conf]).mean() - rr.mean() if conf.sum() > 3 else np.nan
        pt = adv(np.arange(len(r)))
        se = np.nanstd([adv(np.concatenate([grp[k] for k in rng.integers(0, len(uniq), len(uniq))])) for _ in range(1000)], ddof=1)
        sse = week_boot_sharpe_se(d, d0)
        return {"model": label, "features": ",".join(features) if features else "production default",
                "n": q["n"], "total_R": q["total_R"], "mean_R": q["mean_R"], "sharpe": q["sharpe"], "maxdd%": q["maxdd%"],
                "perTrade_adv_R": pt, "adv_se": se, "adv_z": pt / se, "d_sharpe": q["sharpe"] - q0["sharpe"],
                "sharpe_se": sse, "sharpe_z": (q["sharpe"] - q0["sharpe"]) / sse}
    gate = pd.DataFrame([ml_eval(None, "production 25-feature ridge_logistic"),
                         ml_eval(stable, f"minimal {len(stable)} sign-stable")])
    gate["R4_adopt"] = (gate["adv_z"] >= 2) & (gate["sharpe_z"] >= 2)
    return ic, gate


FILTERS = {"vix_min>15": {"vix_min": 15}, "vix_min>16": {"vix_min": 16}, "vix_min>18": {"vix_min": 18},
           "SPY>200SMA": {"spy_trend_min": 0.0}, "has_news only": {"require_news": True},
           "quiet only (no news)": {"require_news": False}}


def stage_r5(st):
    b = BarrierParams(**R1_PICK)
    _, ev0 = run(st, Config("v2_noml", b, portfolio=R3_PICK, exit_cost_on_fill=True))
    tk = ev0[ev0.taken & ev0.exit_reason.isin(LABELLED_EXITS)].copy()
    r, wk = tk.net_R.astype(float).to_numpy(), _week(tk)
    rows = []
    for nm, f in FILTERS.items():
        keep = filter_mask(tk, f).to_numpy()
        pt, se = week_boot_mean_diff(r, keep, wk)
        q, _ = run(st, Config(nm, b, portfolio=R3_PICK, filters=f, exit_cost_on_fill=True))
        q.pop("daily")
        rows.append({"filter": nm, "kept%": 100 * keep.mean(), "mean_R_kept": r[keep].mean(), "mean_R_all": r.mean(),
                     "diff": pt, "se": se, "z": pt / se, "sim_n": q["n"], "sim_total_R": q["total_R"],
                     "sim_sharpe": q["sharpe"], "sim_maxdd%": q["maxdd%"], "R5_adopt": bool(pt / se >= 2 and keep.mean() >= 0.6)})
    return pd.DataFrame(rows)


def stage_liquidity():
    cfg = Config("v2", config.SWING_V2_BARRIERS, portfolio=config.SWING_V2_PORTFOLIO, exit_cost_on_fill=True)
    rows = []
    for mdv in (25e6, 50e6, 100e6, 200e6):
        st = build_state(min_dollar_volume=mdv, rebuild=True, state_file=OUT / f"state_mdv{int(mdv / 1e6)}.pkl")
        q, _ = run(st, cfg)
        q.pop("daily")
        rows.append({"min_dollar_volume_$M": mdv / 1e6, "candidates": len(st["cands"]),
                     **{k: q[k] for k in ("n", "total_R", "mean_R", "pf", "sharpe", "maxdd%")}})
    return pd.DataFrame(rows)


def stage_shorts():
    st = build_state(rebuild=True, state_file=OUT / "state_both.pkl", scanner_overrides={"directions": ("long", "short")})
    rows = []
    for nm, bp in (("refined 5d", config.BARRIERS), ("v2 15d", config.SWING_V2_BARRIERS)):
        ev = design_only(label_events(st, Config(nm, bp, portfolio=config.SWING_V2_PORTFOLIO, exit_cost_on_fill=True)))
        tk = ev[ev.taken & ev.exit_reason.isin(LABELLED_EXITS)]
        for d, g in tk.groupby("direction"):
            rows.append({"geometry": nm, "side": "long" if d > 0 else "short", "n": len(g), "mean_R": g.net_R.mean(),
                         "total_R": g.net_R.sum(), "t_week": _cluster_t(g.net_R.to_numpy(), _week(g))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="design-only swing v2 sweeps")
    ap.add_argument("--stage", choices=["r1", "r2", "r3", "r4", "r5", "liquidity", "shorts", "all"], default="all")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    t = time.time()
    st = build_state() if a.stage in ("r1", "r2", "r3", "r4", "r5", "all") else None
    todo = ["r1", "r2", "r3", "r4", "r5", "liquidity", "shorts"] if a.stage == "all" else [a.stage]
    for stage in todo:
        if stage == "r1":
            out = {"r1_barrier_grid_design": stage_r1(st)}
        elif stage == "r2":
            out = {"r2_exit_variants_design": stage_r2(st)}
        elif stage == "r3":
            out = {"r3_caps_design": stage_r3(st)}
        elif stage == "r4":
            ic, gate = stage_r4(st)
            out = {"r4_feature_ic_design": ic, "r4_ml_guardrail_design": gate}
        elif stage == "r5":
            out = {"r5_filters_design": stage_r5(st)}
        elif stage == "liquidity":
            out = {"liquidity_floor_design": stage_liquidity()}
        else:
            out = {"shorts_design": stage_shorts()}
        for name, df in out.items():
            df.to_csv(OUT / f"{name}.csv", index=False)
            print(f"\n== {name}\n" + df.round(3).to_string(index=False))
    print(f"\nstages {todo}: {time.time() - t:.0f}s")
