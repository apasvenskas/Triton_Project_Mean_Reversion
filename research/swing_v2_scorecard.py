"""Before (refined) vs After (refined_swing_v2) table from main.py summary JSONs (outputs/signals/<tag>_summary.json).

    python main.py --offline --cost-stress --tag before_none
    python main.py --offline --profile refined_swing_v2 --idle none --max-leverage 0 --tag v2_none_nocap
    python main.py --offline --cost-stress --idle tbill --max-leverage 2 --tag before_tbill
    python main.py --offline --profile refined_swing_v2 --tag refined_swing_v2
    python research/swing_v2_scorecard.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SIG = ROOT / "outputs" / "signals"
OUT = ROOT / "outputs" / "research"
PAIRS = {"strategy only (idle cash 0%, no leverage cap)": ("before_none", "v2_none_nocap"),
         "deployable (T-bill sweep on idle cash, 2x gross cap)": ("before_tbill", "refined_swing_v2")}


def row(card, stress, per):
    e, t, b, x = card["equity"], card["trades"], card["benchmark_spy"], card["exposure"]
    s20 = stress.get("20bps_rt", {}).get(per, {})
    re = card.get("random_entry", {})
    return {
        "Total R": t["total_R"], "PnL $": e["pnl_usd"], "Return %": e["total_return_pct"], "CAGR %": e["cagr_pct"],
        "MaxDD %": e["max_dd_pct"], "MaxDD R (~$/1000)": e["max_dd_usd"] / 1000.0, "Return/MaxDD": e["return_over_maxdd"],
        "Calmar": e["calmar"], "Sharpe": e["sharpe"], "Sortino": e["sortino"], "Trades": t["n"],
        "Win %": t["win_rate_pct"], "Payoff": t["payoff_ratio"], "PF ($)": t["profit_factor"],
        "Avg hold (sessions)": t["avg_hold_sessions"], "Avg lev": x["avg_gross_leverage"], "% hours flat": x["pct_hours_flat"],
        "Long R / Short R": f"{t['by_side']['long'].get('total_R', 0):+.2f} / n.a. (long-only)",
        "lift_R vs random": re.get("lift_R", float("nan")), "SPY B&H %": b["total_return_pct"],
        "Excess vs SPY %": card["vs_spy"]["excess_return_pct"],
        "20 bps RT: R": s20.get("trades", {}).get("total_R", float("nan")),
        "20 bps RT: PnL $": s20.get("equity", {}).get("pnl_usd", float("nan")),
        "20 bps RT: Sharpe": s20.get("equity", {}).get("sharpe", float("nan")),
    }


FORMATS = {"PnL $": "{:+,.0f}", "20 bps RT: PnL $": "{:+,.0f}", "Trades": "{:.0f}", "Win %": "{:.1f}",
           "% hours flat": "{:.1f}", "PF ($)": "{:.2f}", "Payoff": "{:.2f}", "Avg lev": "{:.2f}x",
           "Avg hold (sessions)": "{:.2f}", "MaxDD R (~$/1000)": "{:+.1f}", "lift_R vs random": "{:+.3f}"}


def fmt(v, k):
    if isinstance(v, str):
        return v
    return FORMATS.get(k, "{:+.2f}").format(v)


def main():
    js = {t: json.loads((SIG / f"{t}_summary.json").read_text()) for p in PAIRS.values() for t in p}
    md = ["# refined (Before) vs refined_swing_v2 (After)", ""]
    for title, (b, a) in PAIRS.items():
        md += [f"## {title}", ""]
        for per in ("design", "holdout", "full"):
            rb = row(js[b]["portfolio_sim"][per], js[b].get("cost_stress", {}), per)
            ra = row(js[a]["portfolio_sim"][per], js[a].get("cost_stress", {}), per)
            md += [f"### {per.capitalize()}", "", "| Metric | Before (refined) | After (swing v2) |", "|---|---:|---:|"]
            md += [f"| {k} | {fmt(rb[k], k)} | {fmt(ra[k], k)} |" for k in rb]
            md += [""]
    gate = {}
    b, a = js["before_none"]["portfolio_sim"]["holdout"], js["v2_none_nocap"]["portfolio_sim"]["holdout"]
    sb, sa = js["before_none"]["cost_stress"]["20bps_rt"]["holdout"], js["v2_none_nocap"]["cost_stress"]["20bps_rt"]["holdout"]
    gate = {"Holdout PnL": (b["equity"]["pnl_usd"], a["equity"]["pnl_usd"]),
            "Holdout PF": (b["trades"]["profit_factor"], a["trades"]["profit_factor"]),
            "Holdout Sharpe": (b["equity"]["sharpe"], a["equity"]["sharpe"]),
            "Holdout Calmar": (b["equity"]["calmar"], a["equity"]["calmar"]),
            "Holdout PnL at 20 bps RT": (sb["equity"]["pnl_usd"], sa["equity"]["pnl_usd"])}
    md += ["## Promotion gate (strategy only, holdout)", "", "| Criterion | Before | After | Strictly better? |", "|---|---:|---:|:---:|"]
    md += [f"| {k} | {v[0]:,.2f} | {v[1]:,.2f} | {'yes' if v[1] > v[0] else 'NO'} |" for k, v in gate.items()]
    passed = all(v[1] > v[0] for v in gate.values())
    md += ["", f"**Verdict: {'PROMOTE' if passed else 'DO NOT PROMOTE - ACTIVE_PROFILE stays refined'}**", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "swing_v2_before_after.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0 if passed else 1


if __name__ == "__main__":
    main()
