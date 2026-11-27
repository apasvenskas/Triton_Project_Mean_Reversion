"""v3b_fallback_check: corrected offline-fallback sensitivity for every v3b candidate (informational, not a gate).

Why this exists: the lab's fallback run (use_vix3m=False) only replaced the v3b curve feature; v3's core feature
`vix_curve_1m3m` (used by the CJM in G1 and by `stress_proxy` state ordering) still read VIX3M, so G1's fallback came out
identical to its primary run. Here the macro frame itself loses VIX3M / VIX6M / VIX9D (set to NaN) before ANY feature is
computed - exactly what data.macro_loader produces with no CBOE term-structure series - so every curve feature falls back
to log(VIX / SMA63(VIX)). Found and fixed after the holdout; it changes no gate and no pre-registered code
(features/regime_v3b.py and backtest/v3b_book.py are untouched).

    python research/v3b_fallback_check.py     # -> outputs/research/v3b_regime/fallback_check.json
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import v3b_regime_lab as LAB  # noqa: E402
from backtest import v3b_book as VB  # noqa: E402
from backtest.portfolio_sim import book_metrics  # noqa: E402
from features import regime_v3b as V  # noqa: E402
from features.regime_features import compute_regime_features  # noqa: E402

OUT = LAB.RES / "fallback_check.json"
CBOE = ("vix3m", "vix6m", "vix9d")


def strip_cboe(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in CBOE:
        if c in d.columns:
            d[c] = np.nan
    return d


def ctx_without_cboe(end: str):
    ctx = LAB.make_ctx(end)
    ctx.macro_df = strip_cboe(ctx.macro_df)
    return ctx


def fb_spec(spec: dict) -> dict:
    s = copy.deepcopy(spec)
    s["v3b"]["use_vix3m"] = False
    return s


def main() -> int:
    fz = LAB.load_json(LAB.FREEZE)
    cands = LAB.resolved_candidates()
    out = {"note": __doc__.split("\n\n")[1].replace("\n", " "), "pre2019": {}, "design_2019_2023": {}, "full": {}}
    # pre-2019 proxy screen with no CBOE series at all
    m = strip_cboe(LAB.macro_upto(LAB.CAL_END))
    f = V.add_v3b_features(compute_regime_features(m), m, use_vix3m=False)
    for n, c in cands.items():
        sig = c["spec"]["v3b"]["signal"]
        span = LAB.SPAN_WF if sig["family"] in ("asym_jm", "logit", "cjm_gate") else LAB.SPAN_RULE
        e = LAB.proxy_eval(m, V.signal_close(f, m, sig), 0.5, *span)
        out["pre2019"][n] = {k: e[k] for k in ("on_pct", "switches_per_yr", "overlay_ret_pa_pct", "fwd5_w_pct",
                                               "fwd10_w_pct", "proxy_sharpe_base", "proxy_sharpe",
                                               "proxy_calmar_base", "proxy_calmar")}
    # design window (bars truncated at 2023-12-29)
    ctx = ctx_without_cboe(LAB.C.LOCK_END)
    l0 = fz["baselines"]["L0"]["2019-2023"]
    for n, c in cands.items():
        mm = book_metrics(VB.run_window(ctx, fb_spec(c["spec"]), *LAB.W_DESIGN["2019-2023"]))
        prim = fz["gates"][n]["metrics"]["2019-2023"]
        pb = bool(prim["sharpe"] > l0["sharpe"] and prim["calmar"] > l0["calmar"])
        fbb = bool(mm["sharpe"] > l0["sharpe"] and mm["calmar"] > l0["calmar"])
        out["design_2019_2023"][n] = {"metrics": mm, "primary_beats_L0": pb, "fallback_beats_L0": fbb,
                                      "edge_depends_on_vix3m": bool(pb and not fbb)}
        LAB.C.log(f"  {n:20s} fallback 2019-2023 Sh {mm['sharpe']:.2f} Cal {mm['calmar']:.2f} P&L ${mm['pnl']:+,.0f}")
    ctx = ctx_without_cboe(LAB.C.FULL_END)
    for n, c in cands.items():
        out["full"][n] = {w: book_metrics(VB.run_window(ctx, fb_spec(c["spec"]), a, b))
                          for w, (a, b) in (("2024-2026", LAB.W_HOLD["2024-2026"]), ("2019-2026", LAB.W_HOLD["2019-2026"]))}
    OUT.write_text(json.dumps(out, indent=2, default=LAB.C.jdefault))
    LAB.C.log(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
