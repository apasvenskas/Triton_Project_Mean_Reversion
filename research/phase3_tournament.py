"""
Project Trident - Phase 3 research tournament (DESIGN SAMPLE ONLY).

HARD GUARD: every row with period != "design" is dropped the moment the events file is loaded.
Nothing in this file can compute, print or select on a holdout number.

Protocol (fixed before any result of this tournament was seen)
--------------------------------------------------------------
Folds           the production 5-fold PurgedEmbargoSplitter; every formulation is scored through
                models.ml_pipeline_stub.score_folds, i.e. the code main.py runs.
Primary metric  IC = pooled Spearman correlation between the out-of-fold score rank (percentile of the
                score in its training fold's score distribution) and GROSS R, over tradeable design events
                (base_taken & nlp_pass).
                Amended before any tournament result existed: the metric was first written against net_R.
                The single-feature diagnostics showed that is invalid - stop-loss and take-profit exits are
                exact ties in gross R, and the cost (0.08 / natr_14 in R) makes net_R strictly increasing in
                natr_14 inside those ties, so any score that loads on natr_14 earns rank IC for nothing
                (natr_14: +0.17 against net_R, +0.02 against gross R).
Noise           week-cluster bootstrap (B = 1000) of the stored out-of-fold scores.
Stage 0         a priori, not scored: the seven binary flags whose cut-offs were read off design outcome
                buckets are removed. Design OOF cannot judge them - it is the sample they were mined on.
Stage 1         full factorial: features x stability x training population x recency half-life x
                weighting x model. Each factor is judged by its MAIN EFFECT (the level's mean IC over every
                combination of the other factors), not by the best single cell. A level replaces the default
                only if its paired advantage is >= 2 bootstrap SE.
                Defaults (simplest): all clean features, stability none, train on all, no decay,
                |net_R| weights, ridge_logistic.
Stage 2         gate quantile {0.35, 0.45, 0.50} on the Stage 1 formulation: 0.35 is replaced only if the
                confirmed mean R improves by >= 2 SE.
Stage 3         sizer variants on the Stage 1+2 formulation: the variant with the largest sizing alpha
                (sized minus flat) is adopted if that alpha is >= 2 SE above zero; otherwise the narrowest
                conviction range (linear 0.75x-1.25x) is used.

Usage
    python research/phase3_tournament.py                 # stages 1-3 (a few minutes)
    python research/phase3_tournament.py --diagnostics   # single-feature stability tables only
    python research/phase3_tournament.py --permutations 20   # selection-aware null for the linear factorial
    python research/phase3_tournament.py --ablate-longterm   # long-horizon feature candidates vs the default

Long-term ablation (dual-sleeve Milestone 1; rule fixed before it was run)
    Primary test    ONE comparison: the default formulation + the whole LONGTERM_FEATURES block vs the default,
                    paired design OOF IC against gross R, week-cluster bootstrap. The block is adopted only if
                    its advantage is >= 2 SE. Single-feature rows are printed for information and cannot
                    promote a feature (seven looks at the same folds would inflate the best z).
    No VIX >= 50 term is a candidate: the design window has zero such sessions.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import models.ml_pipeline_stub as ml  # noqa: E402

CLEAN = tuple(ml.ML_FEATURE_COLUMNS)
FEATURE_SETS = {"clean": CLEAN, "clean_no_natr": tuple(c for c in CLEAN if c != "natr_14")}
FACTORS = {
    "features": ["clean", "clean_no_natr"],
    "stability": ["none", "soft", "hard"],
    "population": ["all", "nlp_pass", "veto_downweight"],
    "decay": [None, 540.0, 365.0],
    "weighting": ["abs_r", "none", "dead_zone"],
    "model": ["ridge_logistic", "elastic_net", "ridge_reg", "huber_reg", "stab_rank", "ens_linear",
              "hist_gbdt", "rf_shallow", "ensemble"],
}
DEFAULTS = {"features": "clean", "stability": "none", "population": "all", "decay": None, "weighting": "abs_r",
            "model": "ridge_logistic"}
TREE_BASED = ("hist_gbdt", "rf_shallow", "ensemble")
SE_RULE = 2.0
N_BOOT = 1000


# --------------------------------------------------------------------------------------
# Data (design only)
# --------------------------------------------------------------------------------------
def load_design(path: Path):
    ev = pd.read_csv(path)
    ev = ev[ev["period"] == "design"].reset_index(drop=True)          # <- the only place events are read
    assert (pd.to_datetime(ev["signal_session"]) <= pd.Timestamp(config.DESIGN_END)).all()
    data = ml.prepare_data(ev, config.DESIGN_END, legacy_flags=True)
    folds = ml.make_folds(data, config.ML_CV_FOLDS, config.ML_EMBARGO_DAYS, config.ML_WF_REFIT_DATES)
    assert all(f.kind == "cv" for f in folds)
    trade = ev["base_taken"].astype(bool).to_numpy() & ev["nlp_pass"].astype(bool).to_numpy() & data.trainable
    week = ml._to_utc(ev["entry_ts"]).tz_convert(ml.MARKET_TZ).tz_localize(None).to_period("W").astype(str)
    data.gross_R = pd.to_numeric(ev["R"], errors="coerce").to_numpy(float)        # metric target only
    return ev, data, folds, trade, np.asarray(week)


def make_spec(cfg: dict, **extra) -> ml.MLSpec:
    return ml.MLSpec(model=cfg["model"], features=FEATURE_SETS.get(cfg["features"], cfg["features"]),
                     weighting=cfg["weighting"], stability=cfg["stability"], train_population=cfg["population"],
                     decay_halflife_days=cfg["decay"], random_state=config.RANDOM_SEED, **extra)


def grid(models) -> list:
    out = []
    for combo in itertools.product(*[FACTORS[k] if k != "model" else list(models) for k in FACTORS]):
        cfg = dict(zip(FACTORS, combo))
        if cfg["model"] in TREE_BASED and cfg["stability"] != "none":
            continue            # trees are scale-free: soft weights do nothing, so trees are run unweighted only
        out.append(cfg)
    return out


def _score_rank(cfg, data, folds):
    return ml.score_folds(make_spec(cfg), data, folds)[0]["score_rank"]


def run_grid(cfgs, data, folds, jobs: int) -> np.ndarray:
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=jobs)(delayed(_score_rank)(c, data, folds) for c in cfgs)
    return np.vstack(res)


# --------------------------------------------------------------------------------------
# Metric + bootstrap
# --------------------------------------------------------------------------------------
def _ranks(a: np.ndarray) -> np.ndarray:
    return pd.DataFrame(a.T).rank().to_numpy().T if a.ndim == 2 else pd.Series(a).rank().to_numpy()


def boot_weights(week: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """(n_events, n_boot) multiplicities from resampling entry weeks with replacement."""
    codes, uniq = pd.factorize(week)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    counts = np.zeros((n_boot, len(uniq)))
    for b in range(n_boot):
        np.add.at(counts[b], draws[b], 1.0)
    return counts[:, codes].T


def ic_matrix(S: np.ndarray, r: np.ndarray, W: np.ndarray):
    """Point IC per config and its bootstrap replicates. S: (configs, n) scores; r: (n,); W: (n, B)."""
    X, y = _ranks(S), _ranks(r)

    def corr(w):
        tot = w.sum(axis=0)
        mx, my = X @ w / tot, y @ w / tot
        cov = (X * y) @ w / tot - mx * my
        vx, vy = (X ** 2) @ w / tot - mx ** 2, (y ** 2) @ w / tot - my ** 2
        return cov / np.sqrt(np.maximum(vx * vy, 1e-300))
    return corr(np.ones((len(r), 1)))[:, 0], corr(W)


def main_effects(cfgs, ic, ic_boot) -> pd.DataFrame:
    """Paired main effect of every non-default level against the default level of its factor."""
    index = {tuple(c[k] for k in FACTORS): i for i, c in enumerate(cfgs)}
    rows = []
    for factor, levels in FACTORS.items():
        for level in levels:
            a, b = [], []
            for c in cfgs:
                if c[factor] != DEFAULTS[factor]:
                    continue
                twin = index.get(tuple(level if k == factor else c[k] for k in FACTORS))
                if twin is not None:
                    a.append(twin)
                    b.append(index[tuple(c[k] for k in FACTORS)])
            if not a:
                continue
            diff = float(ic[a].mean() - ic[b].mean())
            se = float((ic_boot[a].mean(axis=0) - ic_boot[b].mean(axis=0)).std(ddof=1)) if level != DEFAULTS[factor] else 0.0
            rows.append({"factor": factor, "level": str(level), "default": level == DEFAULTS[factor], "pairs": len(a),
                         "mean_IC": float(ic[a].mean()), "advantage": diff, "se": se,
                         "z": diff / se if se > 0 else 0.0})
    return pd.DataFrame(rows)


def select_levels(effects: pd.DataFrame) -> dict:
    chosen = dict(DEFAULTS)
    for factor, g in effects[~effects["default"]].groupby("factor"):
        best = g.loc[g["z"].idxmax()]
        if best["z"] >= SE_RULE:
            level = [lv for lv in FACTORS[factor] if str(lv) == best["level"]][0]
            chosen[factor] = level
    return chosen


# --------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------
def stage1(data, folds, trade, week, jobs, models=None, verbose=True):
    cfgs = grid(models or FACTORS["model"])
    t0 = time.time()
    S = run_grid(cfgs, data, folds, jobs)
    ic, ic_boot = ic_matrix(S[:, trade], data.gross_R[trade], boot_weights(week[trade]))
    effects = main_effects(cfgs, ic, ic_boot)
    chosen = select_levels(effects)
    selected = np.array([all(c[k] == chosen[k] for k in DEFAULTS) for c in cfgs])
    if verbose:
        print(f"\n STAGE 1 - {len(cfgs)} formulations scored on design OOF in {time.time() - t0:.0f}s "
              f"(IC on {int(trade.sum())} tradeable design events)")
        e = effects.copy()
        for c in ("mean_IC", "advantage", "se"):
            e[c] = e[c].round(4)
        e["z"] = e["z"].round(2)
        print("\n".join("  " + s for s in e.to_string(index=False).splitlines()))
        res = pd.DataFrame(cfgs).assign(IC=ic, IC_se=ic_boot.std(axis=1, ddof=1), selected=selected)
        print(f"\n  IC across all formulations: median {np.median(ic):+.3f}, min {ic.min():+.3f}, max {ic.max():+.3f}; "
              f"typical bootstrap SE of one formulation's IC = {np.median(res['IC_se']):.3f}")
        print("  best single cells (shown for scale only - selection is by main effect):")
        print("\n".join("    " + s for s in res.sort_values("IC", ascending=False).head(5).round(3).to_string(index=False).splitlines()))
        print(f"\n  selected by the >= {SE_RULE:g} SE main-effect rule: {chosen}")
        print(f"  design OOF IC of the selected formulation: {float(ic[selected][0]):+.3f} "
              f"(bootstrap se {float(ic_boot[selected][0].std(ddof=1)):.3f})")
        return chosen, effects, res
    return chosen, effects, pd.DataFrame(cfgs).assign(IC=ic, selected=selected)


def _gate_stats(spec, data, folds, trade, W):
    out = ml.score_folds(spec, data, folds)[0]
    r, conf, size = data.net_R[trade], out["confirmed"][trade], out["size"][trade]
    return r, conf, size


def stage2(chosen, data, folds, trade, week):
    W = boot_weights(week[trade], seed=1)
    print("\n STAGE 2 - gate quantile (confirmed mean R on tradeable design events, 1.0x)")
    base, rows = None, []
    for q in (0.35, 0.45, 0.50):
        r, conf, _ = _gate_stats(make_spec(chosen, confirm_quantile=q), data, folds, trade, W)
        mean_b = ((r * conf) @ W) / np.maximum(conf @ W, 1.0)
        point = float(r[conf].mean())
        if base is None:
            base = (point, mean_b)
        se = float((mean_b - base[1]).std(ddof=1))
        rows.append({"quantile": q, "n_conf": int(conf.sum()), "conf_R": point, "rej_R": float(r[~conf].mean()),
                     "vs_0.35": point - base[0], "se": se, "z": (point - base[0]) / se if se > 0 else 0.0})
    df = pd.DataFrame(rows)
    print("\n".join("  " + s for s in df.round(3).to_string(index=False).splitlines()))
    best = df.iloc[1:].loc[df.iloc[1:]["z"].idxmax()]
    q = float(best["quantile"]) if best["z"] >= SE_RULE else 0.35
    print(f"  selected gate quantile: {q:.2f}")
    return q


def stage3(chosen, q, data, folds, trade, week):
    W = boot_weights(week[trade], seed=2)
    variants = [("linear", (0.50, 1.50)), ("linear", (0.65, 1.30)), ("linear", (0.75, 1.25)), ("plateau", (0.50, 1.50)),
                ("plateau", (0.75, 1.25)), ("natr_damped", (0.50, 1.50)), ("natr_damped", (0.75, 1.25)), ("flat", (1.0, 1.0))]
    print("\n STAGE 3 - sizer (confirmed tradeable design events; sizing alpha = sized R - flat R)")
    rows = []
    for mode, rng_ in variants:
        r, conf, size = _gate_stats(make_spec(chosen, confirm_quantile=q, sizer=mode, size_range=rng_), data, folds, trade, W)
        rc, sc = r[conf], size[conf]
        Wc = W[conf]
        tilt = (sc - sc.mean()) * rc
        tilt_b = (tilt @ Wc) / Wc.sum(axis=0)
        sized_b = ((sc * rc) @ Wc) / Wc.sum(axis=0)
        qrank = ml.score_folds(make_spec(chosen, confirm_quantile=q, sizer=mode, size_range=rng_), data, folds)[0]["q"][trade][conf]
        ter = [float(rc[(qrank >= lo) & (qrank < hi)].mean()) for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))]
        rows.append({"sizer": mode, "range": f"{rng_[0]:.2f}-{rng_[1]:.2f}", "avg_size": float(sc.mean()),
                     "flat_R": float(rc.mean()), "sized_R": float((sc * rc).mean()), "sized_t": float((sc * rc).mean() / sized_b.std(ddof=1)),
                     "alpha": float(tilt.mean()), "alpha_se": float(tilt_b.std(ddof=1)),
                     "alpha_z": float(tilt.mean() / tilt_b.std(ddof=1)) if tilt_b.std(ddof=1) > 0 else 0.0,
                     "R_low": ter[0], "R_mid": ter[1], "R_top": ter[2]})
    df = pd.DataFrame(rows)
    print("\n".join("  " + s for s in df.round(3).to_string(index=False).splitlines()))
    n_ter = int(conf.sum() / 3)
    print(f"  tercile means carry a standard error of about {np.std(r[conf], ddof=1) / np.sqrt(n_ter):.2f} R each (n ~ {n_ter})")
    best = df.loc[df["alpha_z"].idxmax()]
    if best["alpha_z"] >= SE_RULE:
        pick = (best["sizer"], tuple(float(x) for x in best["range"].split("-")))
    else:
        pick = ("linear", (0.75, 1.25))
    print(f"  selected sizer: {pick[0]} {pick[1][0]:.2f}x-{pick[1][1]:.2f}x")
    return pick


def reference_rows(data, folds, trade, week):
    """v1 baseline (34 features incl. the mined flags, tree ensemble) in the same metric, for scale."""
    W = boot_weights(week[trade])
    refs = {
        "v1: 34 features (7 mined flags) + ensemble": ml.MLSpec(model="ensemble", features=tuple(ml.LEGACY_V1_FEATURES)),
        "7 mined flags only + ensemble": ml.MLSpec(model="ensemble", features=tuple(ml.LEGACY_FLAG_FEATURES)),
        "clean features + ensemble": ml.MLSpec(model="ensemble", features=CLEAN),
        "clean features + ridge_logistic (default)": ml.MLSpec(model="ridge_logistic", features=CLEAN),
    }
    S = np.vstack([ml.score_folds(s, data, folds)[0]["score_rank"] for s in refs.values()])
    ic, ic_boot = ic_matrix(S[:, trade], data.gross_R[trade], W)
    ic_net, _ = ic_matrix(S[:, trade], data.net_R[trade], W)
    print("\n REFERENCE (design OOF IC, tradeable events)")
    for name, v, b, vn in zip(refs, ic, ic_boot, ic_net):
        print(f"  {name:<46s} IC {v:+.3f}  (se {b.std(ddof=1):.3f})   [against net_R ranks: {vn:+.3f}]")


def diagnostics(ev, data, trade):
    """Design-only single-feature checks behind the Stage 0 decision."""
    X = data.X
    r, year = pd.Series(data.gross_R), pd.to_datetime(ev["entry_ts"], utc=True).dt.year
    rows = []
    for c in X.columns:
        row = {"feature": c, "IC_design": X[c].corr(r, method="spearman")}
        for y in sorted(year.unique()):
            m = (year == y).to_numpy()
            row[f"IC_{y}"] = X.loc[m, c].corr(r[m], method="spearman") if X.loc[m, c].nunique() > 1 else np.nan
        vals = [row[k] for k in row if k.startswith("IC_2")]
        row["sign_stable"] = bool(np.all(np.sign(vals) == np.sign(row["IC_design"])))
        row["mined_flag"] = c in ml.LEGACY_FLAG_FEATURES
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("IC_design", key=np.abs, ascending=False)
    print("\n SINGLE-FEATURE RANK IC WITH GROSS R (all labelled design candidates; SE of a yearly IC ~ 0.08)")
    print("\n".join("  " + s for s in df.round(3).to_string(index=False).splitlines()))
    g = df.groupby("mined_flag")
    print(f"\n  sign-stable across design years: mined flags {int(g['sign_stable'].sum()[True])}/{int(g.size()[True])}, "
          f"other features {int(g['sign_stable'].sum()[False])}/{int(g.size()[False])}")
    natr, net = X["natr_14"], pd.Series(data.net_R)
    print(f"\n  natr_14 rank IC with net_R {natr.corr(net, method='spearman'):+.3f} vs with gross R "
          f"{natr.corr(r, method='spearman'):+.3f}; cost in R = {(r - net).mean():.3f} mean, "
          f"{(r - net).min():.3f}-{(r - net).max():.3f} range")
    for reason in ("sl", "tp"):
        m = (ev["exit_reason"] == reason).to_numpy()
        print(f"    inside {reason} exits ({int(m.sum())}): natr_14 rank IC with net_R "
              f"{natr[m].corr(net[m], method='spearman'):+.3f}, with gross R {natr[m].corr(r[m], method='spearman'):+.3f}")
    t = pd.DataFrame({"natr_tercile": pd.qcut(natr, 3, labels=["low", "mid", "high"]), "net_R": net})
    print("  net_R by natr_14 tercile (mean / std): " + ", ".join(
        f"{k} {v['mean']:+.3f} / {v['std']:.2f}" for k, v in t.groupby("natr_tercile", observed=True)["net_R"].agg(["mean", "std"]).iterrows()))
    by_year = ev.assign(year=year).groupby("year").size()
    print(f"  design candidates by entry year: {by_year.to_dict()}")


def ablate_longterm(data, folds, trade, week):
    """Design OOF IC of the default formulation with / without the long-horizon candidates (see module docstring)."""
    avail = [c for c in ml.LONGTERM_FEATURES if c in data.X.columns]
    if not avail:
        print("\n LONG-TERM ABLATION: the events file has none of " + ", ".join(ml.LONGTERM_FEATURES)
              + " - re-run main.py to export them first")
        return None
    variants = {"default (27 clean)": CLEAN, f"+ long-term block ({len(avail)})": CLEAN + tuple(avail)}
    variants.update({f"+ {c}": CLEAN + (c,) for c in avail})
    W = boot_weights(week[trade], seed=3)
    S = np.vstack([ml.score_folds(make_spec(dict(DEFAULTS, features=f)), data, folds)[0]["score_rank"]
                   for f in variants.values()])
    ic, ic_boot = ic_matrix(S[:, trade], data.gross_R[trade], W)
    rows = []
    for k, name in enumerate(variants):
        adv = float(ic[k] - ic[0])
        se = float((ic_boot[k] - ic_boot[0]).std(ddof=1)) if k else 0.0
        rows.append({"formulation": name, "IC": float(ic[k]), "IC_se": float(ic_boot[k].std(ddof=1)),
                     "vs_default": adv, "se": se, "z": adv / se if se > 0 else 0.0,
                     "role": "baseline" if k == 0 else ("PRIMARY" if k == 1 else "info only")})
    df = pd.DataFrame(rows)
    print(f"\n LONG-TERM ABLATION (design OOF, {int(trade.sum())} tradeable design events, IC = Spearman with gross R)")
    print("\n".join("  " + s for s in df.round(4).to_string(index=False).splitlines()))
    z = float(df.loc[1, "z"])
    verdict = ("ADOPT: set config.ML_EXTRA_FEATURES to the block" if z >= SE_RULE else
               "KEEP OFF: config.ML_EXTRA_FEATURES stays empty")
    print(f"  primary test: block advantage {df.loc[1, 'vs_default']:+.4f} IC, z {z:+.2f} vs the >= {SE_RULE:g} SE rule -> {verdict}")
    return df


def permutation_null(data, folds, trade, week, jobs, n_perm, models):
    """Re-run the whole Stage 1 selection on label-shuffled design data: IC of whatever the rule selects."""
    import copy
    rng = np.random.default_rng(12345)
    rows = []
    for k in range(n_perm):
        d, perm = copy.copy(data), rng.permutation(len(data.net_R))
        d.net_R, d.gross_R = data.net_R[perm], data.gross_R[perm]        # outcomes shuffled together
        chosen, _, res = stage1(d, folds, trade, week, jobs, models=models, verbose=False)
        rows.append({"perm": k, "selected_IC": float(res.loc[res["selected"], "IC"].iloc[0]),
                     "max_cell_IC": float(res["IC"].max()),
                     "n_switched": sum(chosen[f] != DEFAULTS[f] for f in DEFAULTS)})
        print(f"  perm {k:02d}: selected IC {rows[-1]['selected_IC']:+.3f} | best cell {rows[-1]['max_cell_IC']:+.3f} | "
              f"factors switched {rows[-1]['n_switched']}", flush=True)
    df = pd.DataFrame(rows)
    print(f"\n  null of the SELECTED formulation's IC: mean {df.selected_IC.mean():+.3f}, sd {df.selected_IC.std():.3f}, "
          f"95th pct {df.selected_IC.quantile(0.95):+.3f} | null of the best single cell: mean {df.max_cell_IC.mean():+.3f}")
    return df


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Phase 3 design-only tournament")
    p.add_argument("--events", default=str(config.SIGNALS_DIR / "phase2_nlp_events.csv"))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--diagnostics", action="store_true")
    p.add_argument("--linear-only", action="store_true", help="skip the tree-based models (fast)")
    p.add_argument("--permutations", type=int, default=0)
    p.add_argument("--ablate-longterm", action="store_true", help="long-horizon feature candidates vs the default (design)")
    args = p.parse_args(argv)
    import sklearn
    ev, data, folds, trade, week = load_design(Path(args.events))
    print(f" design sample only: {len(ev)} candidates, {int(trade.sum())} tradeable, {len(folds)} purged CV folds "
          f"| sklearn {sklearn.__version__}")
    models = [m for m in FACTORS["model"] if not (args.linear_only and m in TREE_BASED)]
    if args.diagnostics:
        diagnostics(ev, data, trade)
        return 0
    if args.ablate_longterm:
        ablate_longterm(data, folds, trade, week)
        return 0
    if args.permutations:
        permutation_null(data, folds, trade, week, args.jobs, args.permutations, models)
        return 0
    reference_rows(data, folds, trade, week)
    chosen, effects, res = stage1(data, folds, trade, week, args.jobs, models=models)
    q = stage2(chosen, data, folds, trade, week)
    sizer = stage3(chosen, q, data, folds, trade, week)
    out = config.SIGNALS_DIR / "phase3_tournament_design.csv"
    res.to_csv(out, index=False)
    print(f"\n FINAL (design-selected): {chosen} | gate q{q:.2f} | sizer {sizer[0]} {sizer[1]}")
    print(f" wrote: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
