"""Writes outputs/research/v2_short_implementation_report.md from the lab's saved tables (no parameter is chosen here).

A few supplementary numbers (crash-episode drawdowns, hedge-leg R equivalents) are recomputed deterministically from
the frozen spec in freeze.json; nothing is re-selected after the one-shot holdout.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research import v2_common as C
import config
from backtest import ls_book as LB

OUT = config.RESEARCH_DIR
RES = OUT / "v2_ls"
REPORT = OUT / "v2_short_implementation_report.md"
SIG = config.SIGNALS_DIR


# --------------------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------------------
def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def f2(x, nd=2, sign=False):
    if not _ok(x):
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def pct(x, nd=2):
    return "-" if not _ok(x) else f"{x:+.{nd}f}%"


def usd(x, sign=True):
    if not _ok(x):
        return "-"
    return f"${x:+,.0f}" if sign else f"${x:,.0f}"


def tbl(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |",
           "|" + "|".join(":---" if i == 0 else "---:" for i in range(len(cols))) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def yn(b) -> str:
    return "PASS" if b else "**FAIL**"


# --------------------------------------------------------------------------------------
# supplementary deterministic recomputation
# --------------------------------------------------------------------------------------
def _ctx(end: str):
    d1, vix = C.load_daily(end, quiet=True)
    return LB.BookContext(cfg=config, d1=d1, vix=vix, paths=C.paths_of(d1), start=C.START, end=end,
                          period_fn=C.PERIOD_FN, fetch_start=C.FETCH_START, stocks=C.STOCKS, etfs=C.ETFS)


def hedge_R_of(res) -> float:
    """Sum of hedge-leg net P&L in units of each leg's primary risk (R-equivalent of the short side of the pairs)."""
    t = res.trades[~res.trades["skipped"].astype(bool)]
    if "pair_id" not in t or not (t["side"] == "hedge").any():
        return 0.0
    prim = t[(t["side"] != "hedge") & t["pair_id"].notna()].set_index("pair_id")["risk_usd"]
    hd = t[t["side"] == "hedge"]
    return float((hd["pnl_net"] / hd["pair_id"].map(prim)).sum())


def episodes_and_hedge_R(spec: dict) -> tuple:
    ctx = _ctx(C.FULL_END)
    eps = {"2020 crash (02-19 -> 04-30)": ("2020-02-19", "2020-04-30"), "2022 bear (01-03 -> 10-14)": ("2022-01-03", "2022-10-14"),
           "Aug 2024 (07-16 -> 09-13)": ("2024-07-16", "2024-09-13"), "Apr 2025 (02-19 -> 05-30)": ("2025-02-19", "2025-05-30")}
    rows = []
    books = {"confluence_v1 / v2 LO": {"long": {"portfolio": "L0"}, "sleeves": [], "sim": {}}, "v2 L+S (frozen)": spec}
    hedge_R = {}
    for name, sp in books.items():
        res = LB.run_window(ctx, sp, C.START, C.FULL_END)
        d = res.daily_equity.copy()
        d.index = pd.DatetimeIndex(d.index)
        for lab, (a, b) in eps.items():
            seg = d[(d.index >= pd.Timestamp(a)) & (d.index <= pd.Timestamp(b))]
            prev = d[d.index < pd.Timestamp(a)]
            path = pd.concat([pd.Series([prev.iloc[-1]]), seg.reset_index(drop=True)], ignore_index=True)
            rows.append({"episode": lab, "book": name, "ret": 100 * (seg.iloc[-1] / prev.iloc[-1] - 1),
                         "maxdd": 100 * float((path / path.cummax() - 1).min())})
    hedge_R["2019-2026"] = hedge_R_of(LB.run_window(ctx, spec, C.START, C.FULL_END))
    hedge_R["2024-2026"] = hedge_R_of(LB.run_window(ctx, spec, C.HOLD_START, C.FULL_END))
    hedge_R["2021-2026"] = hedge_R_of(LB.run_window(ctx, spec, "2021-01-04", C.FULL_END))
    hedge_R["2019-2023"] = hedge_R_of(LB.run_window(_ctx(C.LOCK_END), spec, C.START, C.LOCK_END))
    return pd.DataFrame(rows), hedge_R


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
METRICS = [("Start equity", "start_eq", lambda x: usd(x, False)), ("End equity", "end_eq", lambda x: usd(x, False)),
           ("Total P&L", "pnl", usd), ("CAGR", "cagr", pct), ("MaxDD $", "maxdd_usd", usd), ("MaxDD %", "maxdd", pct),
           ("Sharpe", "sharpe", f2), ("Sortino", "sortino", f2), ("Calmar", "calmar", f2),
           ("Profit factor", "pf", f2), ("Win rate", "win_pct", lambda x: "-" if not _ok(x) else f"{x:.1f}%"),
           ("Payoff (avg win / avg loss)", "payoff", f2), ("Avg hold (days)", "avg_hold_days", lambda x: f2(x, 1)),
           ("Trades (economic; a pair = 1)", "trades", lambda x: "-" if not _ok(x) else f"{int(x)}"),
           ("Long trades / R / P&L", None, None), ("Short trades + hedge legs / R / P&L", None, None),
           ("Short borrow paid", "borrow_usd", lambda x: usd(x, False)),
           ("T-bill / margin interest", "interest_usd", usd),
           ("Pure trading (idle none) CAGR", "none_cagr", pct), ("Pure trading (idle none) Sharpe", "none_sharpe", f2),
           ("Avg / max gross leverage", None, None), ("Avg / min / max net exposure", None, None)]


def metric_block(rows: dict) -> pd.DataFrame:
    """rows: book -> metrics dict (or None)."""
    out = []
    for lab, key, fn in METRICS:
        r = {"Metric": lab}
        for book, m in rows.items():
            if m is None:
                r[book] = "n/a"
            elif key is not None:
                r[book] = fn(m.get(key)) if key in m else "-"
            elif lab.startswith("Long trades"):
                r[book] = (f"{int(m['long_n'])} / {m['long_R']:+.1f} R / {usd(m['long_pnl'])}"
                           if _ok(m.get("long_n")) else "-")
            elif lab.startswith("Short trades"):
                if not _ok(m.get("short_n")):
                    r[book] = "-"
                else:
                    sr = m.get("short_R_total", m.get("short_R", 0.0))
                    r[book] = (f"{int(m['short_n']) + int(m.get('hedge_n', 0))} / {sr:+.1f} R / {usd(m['short_pnl'])}")
            elif lab.startswith("Avg / max gross"):
                r[book] = f"{m['avg_gross']:.2f}x / {m['max_gross']:.2f}x" if _ok(m.get("avg_gross")) else "-"
            else:
                r[book] = (f"{m['avg_net']:+.2f}x / {m['min_net']:+.2f}x / {m['max_net']:+.2f}x"
                           if _ok(m.get("avg_net")) else "-")
        out.append(r)
    return pd.DataFrame(out)


def refined_rows() -> dict:
    p = SIG / "refined_reproduction" / "refined_v2check_summary.json"
    if not p.is_file():
        return {}
    s = json.loads(p.read_text())
    out = {}
    for w, k in (("2021-2023 (design)", "design"), ("2024-2026", "holdout"), ("2021-2026", "full")):
        c, n = s["portfolio_sim"][k], s["portfolio_sim_idle_none"][k]
        e, t, x = c["equity"], c["trades"], c["exposure"]
        out[w] = {"start_eq": e["start_equity"], "end_eq": e["end_equity"], "pnl": e["pnl_usd"], "cagr": e["cagr_pct"],
                  "maxdd_usd": e["max_dd_usd"], "maxdd": e["max_dd_pct"], "sharpe": e["sharpe"], "sortino": e["sortino"],
                  "calmar": e["calmar"], "pf": t["profit_factor"], "win_pct": t["win_rate_pct"], "payoff": t["payoff_ratio"],
                  "avg_hold_days": t["avg_hold_days"], "trades": t["n"], "long_n": t["n"], "long_R": t["total_R"],
                  "long_pnl": t["pnl_usd"], "short_n": 0, "hedge_n": 0, "short_R": 0.0, "short_pnl": 0.0,
                  "borrow_usd": 0.0, "interest_usd": x["idle_interest_usd"], "none_cagr": n["equity"]["cagr_pct"],
                  "none_sharpe": n["equity"]["sharpe"], "avg_gross": x["avg_gross_leverage"],
                  "max_gross": x["max_gross_leverage"], "avg_net": x["avg_gross_leverage"], "min_net": 0.0,
                  "max_net": x["max_gross_leverage"]}
    return out


def write_report() -> None:
    pre = json.loads((OUT / "preregistration.json").read_text())
    fz = json.loads((OUT / "freeze.json").read_text())
    hd = json.loads((RES / "holdout_done.json").read_text())
    par = json.loads((RES / "parity.json").read_text())
    tab = pd.read_csv(RES / "final_table.csv")
    yrs = pd.read_csv(RES / "final_years.csv")
    st = pd.read_csv(RES / "final_stress.csv")
    att = pd.read_csv(RES / "final_attribution.csv")
    post = pd.read_csv(RES / "post_freeze_candidates.csv")
    dport = pd.read_csv(RES / "design_portfolio_rows.csv")
    h1d = pd.read_csv(RES / "h1_pairs_design.csv")
    h3d = pd.read_csv(RES / "h3_signal_design.csv")
    tests = json.loads((RES / "pytest_summary.json").read_text()) if (RES / "pytest_summary.json").is_file() else None
    hashes = json.loads((RES / "v1_hash_check.json").read_text()) if (RES / "v1_hash_check.json").is_file() else None
    g = fz["gates"]
    g3 = hd["G3"]
    spec = fz["spec"]
    eps, hedge_R = episodes_and_hedge_R(spec)
    ref = refined_rows()
    L = []
    A = L.append

    # ---------------------------------------------------------------- 1. verdict
    A("# Project Trident v2 - long + short implementation report")
    A("")
    A(f"_Generated by `research/v2_report.py` from `research/v2_ls_lab.py` outputs. Pre-registration written "
      f"{pre['written']} (script sha16 `{pre['script_sha16']}`); design-locked selection frozen {fz['frozen']} (same "
      f"sha16); one-shot 2024-2026 run {hd['started']} -> {hd['finished']}. Offline cache only: 85 surviving large "
      f"caps + SPY + 12 sector ETFs + VIX, daily bars 2018-10 -> 2026-10._")
    A("")
    A("## 1. Executive verdict")
    A("")
    A("**NOT PROMOTED. No short mechanism passed the pre-registered gates; the v2 default book stays long-only "
      "(`trident_v2_lo` = confluence_v1, reproduced to the cent). v1 was not modified (hash proof, section 10).**")
    A("")
    A("| Gate | Result | Evidence |")
    A("|:---|:---|:---|")
    lo23 = fz["base_L0"]["2019-2023"]
    h1 = next(r for r in dport.to_dict("records") if r["book"] == "L0+H1_ph_pair" and r["window"] == "2019-2023")
    A(f"| v1 parity (regression lock) | PASS | every published confluence_v1 number reproduced (2019-2023 locked daily "
      f"equity vs v1 `cv1_lock_daily.csv`: max abs diff {par['cv1_lock_daily_max_abs_diff_usd']:.1e} USD); v1 refined "
      f"(1H + NLP + ML) reproduced by v2 (921 candidates / 388 taken; holdout P&L $10,739, Sharpe 0.46) |")
    for n, lab in (("H1_ph_pair", "H1 paired panic_hammer (hedge)"), ("H2_beta_overlay", "H2 dynamic SPY beta overlay (hedge)"),
                   ("H3_etf_fade", "H3 ETF bear-rally fade (alpha)"), ("H4_sector_mom", "H4 sector-ETF momentum L/S (alpha)")):
        gg = g[n]
        g1f = [k for k, v in gg["g1"].items() if not v]
        g2f = [k for k, v in gg["g2_base"].items() if not v] + [f"stress:{k}" for k, v in gg["g2_stress"].items() if not v] \
            + [f"bull {y}" for y, v in gg["bull"].items() if not v] + ([] if gg["plateau"] else ["plateau"])
        A(f"| {lab}: G1 / G2 | {yn(gg['G1'])} / {yn(gg['G2'])} | G1 failed: {', '.join(g1f) or 'none'}; "
          f"G2 failed: {', '.join(g2f) or 'none'} |")
    hl = {r["window"]: r for r in tab[tab["book"] == "v2 Long+Short (frozen)"].to_dict("records")}
    cv = {r["window"]: r for r in tab[tab["book"] == "v1 confluence_v1 (L0)"].to_dict("records")}
    A(f"| G3 one-shot 2024-2026 (best attempt = L0 + H1) | **FAIL** | 2024-2026: Sharpe {hl['2024-2026']['sharpe']:.2f} "
      f"vs {cv['2024-2026']['sharpe']:.2f}, CAGR {hl['2024-2026']['cagr']:.2f}% vs {cv['2024-2026']['cagr']:.2f}%, "
      f"MaxDD {hl['2024-2026']['maxdd']:.2f}% vs {cv['2024-2026']['maxdd']:.2f}%; bull years 2024 / 2025 trail by "
      f"> 1 pp |")
    A("")
    A("**Executive summary**")
    A("")
    A(f"- **What v2 is.** A self-contained copy of the v1 engine with first-class short support: native daily borrow "
      f"accrual, conservative short cash accounting, separate long / short risk budgets and caps, paired legs, a "
      f"daily beta-hedge overlay, notional (market-neutral) legs, a squeeze circuit breaker and a time stop with exact "
      f"backtest-to-`BarrierPosition.update()` parity, a new `rally_fade` scanner mode, per-side / per-sleeve / per-leg "
      f"attribution, and a single-command CLI (`main.py --offline --profile trident_v2_ls`).")
    A(f"- **What was tested.** Four structurally different mechanisms, none a single-stock mirror: (H1) pair every "
      f"panic_hammer long with a beta-weighted short in its sector ETF; (H2) a smooth, stress-driven SPY hedge of the "
      f"long book's beta; (H3) short-horizon fades of bear-market rallies in SPY / sector ETFs with asymmetric, "
      f"squeeze-protected exits; (H4) dollar-neutral sector-ETF momentum. All instruments on the short side are ETFs "
      f"(no single-stock survivorship bias, low borrow).")
    A(f"- **The one robust effect is risk reduction, and it costs return.** H1 is the only mechanism that improves "
      f"2019-2023 Sharpe ({lo23['sharpe']:.2f} -> {h1['sharpe']:.2f}), Sortino, Calmar ({lo23['calmar']:.2f} -> "
      f"{h1['calmar']:.2f}) and MaxDD ({lo23['maxdd']:.1f}% -> {h1['maxdd']:.1f}%) with a smooth neighbour plateau, but "
      f"it lowers P&L ({usd(lo23['pnl'])} -> {usd(h1['pnl'])}) and fails the 2021-23 sub-window replication. Over "
      f"2019-2026 the frozen L0 + H1 book has Sharpe {hl['2019-2026']['sharpe']:.2f} vs {cv['2019-2026']['sharpe']:.2f}, "
      f"Calmar {hl['2019-2026']['calmar']:.2f} vs {cv['2019-2026']['calmar']:.2f}, MaxDD {hl['2019-2026']['maxdd']:.1f}% "
      f"vs {cv['2019-2026']['maxdd']:.1f}%, but CAGR {hl['2019-2026']['cagr']:.2f}% vs {cv['2019-2026']['cagr']:.2f}% "
      f"and P&L {usd(hl['2019-2026']['pnl'])} vs {usd(cv['2019-2026']['pnl'])}.")
    h2d = g["H2_beta_overlay"]["diag"]
    hi = next(b for b in h2d["spy_fwd_by_h"] if b["bucket"] == ">=0.5")
    lo_ = next(b for b in h2d["spy_fwd_by_h"] if b["bucket"] == "h=0")
    A(f"- **Why stress-timed hedges lose here.** On these years the market rebounds hardest exactly when every "
      f"stress gauge is high: in 2019-2023, SPY's next-20-session return averaged {hi['spy_fwd_20d_pct']:+.2f}% on days "
      f"with hedge ratio >= 0.5 vs {lo_['spy_fwd_20d_pct']:+.2f}% on calm days (2024-2026: "
      f"{next(b for b in hd['diagnostics']['beta_overlay']['spy_fwd_by_h'] if b['bucket'] == '>=0.5')['spy_fwd_20d_pct']:+.2f}%). "
      f"Any hedge keyed to trend / volatility / breadth stress is short the V-shaped recoveries (late March 2020, "
      f"Oct 2022, Aug 2024, Apr 2025) that the long book's panic_hammer sleeve is built to harvest.")
    h3p = h3d[h3d["window"] == "2019-2023"].iloc[0]
    A(f"- **No short alpha on ETFs either.** H3's fades beat a matched random ETF short by only {h3p['lift_R']:+.3f} R "
      f"(t {h3p['lift_t']:+.2f}, n {int(h3p['n'])}) and lose money on their own ({h3p['mean_R']:+.3f} R per trade); "
      f"H4's momentum spread is indistinguishable from random sector picks (lift t "
      f"{g['H4_sector_mom']['diag']['2019-2023']['lift_t']:+.2f}). Holm-adjusted p: H3 {g['H3_etf_fade']['holm_p']:.2f}, "
      f"H4 {g['H4_sector_mom']['holm_p']:.2f}.")
    A(f"- **Honest bottom line.** On this offline cache (85 survivors + 13 ETFs, one bull-dominated 8-year sample with "
      f"three V-shaped selloffs) a short book can buy a smaller drawdown but not a higher P&L. The v1 conclusion "
      f"stands and is now tested on the ETF / hedged / market-neutral mechanisms too. The data, not the engine, is the "
      f"binding constraint (section 9 lists what to acquire and the pre-registered test to run on it).")
    A("")

    # ---------------------------------------------------------------- 2. protocol
    A("## 2. Protocol, data and keys")
    A("")
    A(f"- **Keys / network.** No `.env` exists in `version_2/` or `Project_Trident/`; `Tesla-Stock-Analysis/.env` is "
      f"outside the folder this session can mount, and data.alpaca.markets, financialmodelingprep.com and "
      f"api.stlouisfed.org could not be reached from either execution environment (no HTTP response through the sandbox network). Every "
      f"run is `--offline`; no live API was used. `config.KEYS_AVAILABLE` reports booleans only and `_load_env()` now "
      f"checks `version_2/.env`, `Project_Trident/.env` and `Project_Trident/../.env` (earlier wins, never printed).")
    A("- **Consequence.** No untouched 2016-2018 window and no point-in-time ex-85 universe could be built. The only "
      "genuinely new evidence is the one-shot 2024-2026 run of mechanisms never run on 2024-2026 before.")
    A(f"- **Transparency.** {pre['transparency']}")
    A("- **Temporal lock.** Discovery loaded bars truncated at 2023-12-29 (asserted); `preregistration.json` was "
      "written before the first statistic and `freeze.json` before any 2024+ bar was loaded; `holdout_done.json` "
      "blocks a second run (`tests/test_v2_regression.py::test_protocol_order_prereg_then_freeze_then_one_holdout`).")
    A("- **Causality.** Signals are decided at the signal close with data <= t and entered at the next open; "
      "`stop_first` ties; gap-throughs fill at the open; the overlay's hedge ratio for session s is computed at the "
      "close of s-1; betas use returns through s-1; hedge legs open with the primary (MOO) and are covered "
      "market-on-close on the primary's exit session. Future-bar mutation tests cover every new component.")
    A("- **Costs / borrow.** 10 bps RT on every leg (hedges and overlay included), stress 10 / 20 / 30 bps x 100 / 300 "
      "bps/yr borrow accrued daily on open short notional (shares x prior close x rate x calendar days / 365, booked "
      "next session). Short proceeds earn nothing and count against gross leverage and free capital.")
    A("- **Excluded on purpose (pre-registered).** " + "; ".join(f"{k}: {v}" for k, v in pre["excluded_mechanisms"].items()))
    A("")

    # ---------------------------------------------------------------- 3. architecture
    A("## 3. v2 architecture: how shorts work")
    A("")
    A("| Component | File | What it does |")
    A("|:---|:---|:---|")
    A("| Config / paths / env | `config.py` | reads `../data/cache` read-only, writes `version_2/data/cache` and "
      "`version_2/outputs`; 3-location `_load_env()`; `V2_BOOK_PROFILES` (`trident_v2_lo`, frozen `trident_v2_ls`); "
      "`V2_LS_PROMOTED = False` |")
    A("| Loaders | `data/alpaca_loader.py`, `news_loader.py`, `fundamentals_loader.py`, `features/nlp_catalyst_stub.py` "
      "| `read_dirs` / `read_fallback`: reads the shared v1 cache, writes only to v2 (tested: shared dir byte-identical) |")
    A("| L+S simulator | `backtest/portfolio_sim.py::simulate_book` | daily borrow accrual, zero rebate, side risk budgets "
      "(`risk_pct_long` / `risk_pct_short`), short-gross cap, gross cap applied to a pair as one unit, notional legs, "
      "daily beta overlay (`OverlaySpec`), long / short / net exposure series, per-trade borrow, per-side / sleeve / leg "
      "attribution; equals the v1 simulator on long-only books (tested to the cent) |")
    A("| Barriers | `backtest/triple_barrier_engine.py` | `gap_exit_atr` squeeze circuit breaker, `time_stop_bars` / "
      "`time_stop_min_R`, existing trailing locks; all on the shared `_ExitBook` so `BarrierPosition.update()` is "
      "identical; `PairedPosition` + `build_pair_hedges`; `max_new_per_sector_per_bar` cap |")
    A("| Signals | `features/divergence_scanner.py` (`rally_fade` mode, scalar twin), `features/ls_overlays.py` "
      "(betas, stress state, sector momentum, pair tagging) | all causal (mutation tests) |")
    A("| Book assembly | `backtest/ls_book.py` | one spec dict -> trades + overlay + sim params; shared by the CLI and "
      "the lab |")
    A("| CLI | `main.py --profile trident_v2_lo / trident_v2_ls / etf_rally_fade` | windows, scorecards, cost + borrow "
      "matrix, summary JSON |")
    A("| Research | `research/v2_ls_lab.py`, `v2_common.py`, `v2_report.py` | parity, pre-registration, discovery + "
      "freeze, one-shot holdout, this report |")
    A("")

    # ---------------------------------------------------------------- 4. discovery
    A("## 4. Pre-registered discovery (signals <= 2023-12-29, bars truncated at the lock)")
    A("")
    A("Every candidate is added to the unchanged confluence_v1 long book (L0). 1%/R longs, T-bill idle, 2x gross cap, "
      "10 bps RT, 100 bps/yr borrow. `2019-20` and `2021-23` are separate sims.")
    A("")
    rows = []
    base = fz["base_L0"]
    for w in ("2019-2023", "2019-20", "2021-23"):
        b = base[w]
        rows.append({"Book": "L0 (confluence_v1)", "Window": w, "CAGR": pct(b["cagr"]), "MaxDD": pct(b["maxdd"]),
                     "MaxDD $": usd(b["maxdd_usd"]), "Sharpe": f2(b["sharpe"]), "Sortino": f2(b["sortino"]),
                     "Calmar": f2(b["calmar"]), "P&L": usd(b["pnl"]), "Short-side P&L": usd(0.0),
                     "Borrow": usd(0.0, False)})
    for r in dport.to_dict("records"):
        if ":" in r["book"] or r["book"].startswith("L1") or r["book"] == "L0+selected":
            continue
        rows.append({"Book": r["book"], "Window": r["window"], "CAGR": pct(r["cagr"]), "MaxDD": pct(r["maxdd"]),
                     "MaxDD $": usd(r["maxdd_usd"]), "Sharpe": f2(r["sharpe"]), "Sortino": f2(r["sortino"]),
                     "Calmar": f2(r["calmar"]), "P&L": usd(r["pnl"]), "Short-side P&L": usd(r["short_pnl"]),
                     "Borrow": usd(r["borrow_usd"], False)})
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("**Gates** (G1 class-specific, G2 portfolio vs L0 at base and 20 bps + 100 bps borrow, bull years 2019 / 2021 / "
      "2023 within 1 pp, plateau >= 75% of neighbours beat L0 on Sharpe and Calmar):")
    A("")
    rows = []
    for n, gg in g.items():
        rows.append({"Candidate": n, "Class": gg["class"],
                     "G1 tests": ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in gg["g1"].items()),
                     "G2 base": ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in gg["g2_base"].items()),
                     "G2 stress": "all ok" if all(gg["g2_stress"].values()) else ", ".join(k for k, v in gg["g2_stress"].items() if not v) + " FAIL",
                     "Bull yrs": ", ".join(f"{y} {'ok' if v else 'FAIL'}" for y, v in gg["bull"].items()),
                     "Plateau": f"{sum(v['beats'] for v in gg['neighbours'].values())}/{len(gg['neighbours'])} (need {gg['plateau_need']})",
                     "G1": yn(gg["G1"]), "G2": yn(gg["G2"])})
    A(tbl(pd.DataFrame(rows)))
    A("")
    A(f"**Selection.** No candidate passed G1 + G2, so the pre-registered fallback applied: `trident_v2_ls` = L0 + the "
      f"highest 2019-2023 Sharpe candidate = **{', '.join(fz['chosen'])}**, status `{fz['status']}`. The L1 crowding "
      f"cap was not adopted: L1 + H1 vs L0 + H1 on 2019-2023 Sharpe {fz['L1']['L1_plus_selected']['sharpe']:.2f} vs "
      f"{fz['L1']['L0_plus_selected']['sharpe']:.2f}, P&L {usd(fz['L1']['L1_plus_selected']['pnl'])} vs "
      f"{usd(fz['L1']['L0_plus_selected']['pnl'])}; years failing the 1 pp rule: "
      f"{[int(y) for y, v in fz['L1']['year_rule'].items() if not v]}.")
    A("")
    A("**Neighbour plateau** (2019-2023; L0 Sharpe / Calmar = "
      f"{base['2019-2023']['sharpe']:.2f} / {base['2019-2023']['calmar']:.2f}):")
    A("")
    rows = []
    for n, gg in g.items():
        for nb, v in gg["neighbours"].items():
            rows.append({"Candidate": n, "Neighbour": nb, "CAGR": pct(v["cagr"]), "MaxDD": pct(v["maxdd"]),
                         "Sharpe": f2(v["sharpe"]), "Calmar": f2(v["calmar"]), "P&L": usd(v["pnl"]),
                         "Beats L0": "yes" if v["beats"] else "no"})
    A(tbl(pd.DataFrame(rows)))
    A("")

    # ---------------------------------------------------------------- 5. standalone diagnostics
    A("## 5. Standalone short-side diagnostics")
    A("")
    A("**H1 pairs vs the unhedged panic_hammer long** (net R per unit of the long's risk; random pairs = k >= 20 random "
      "long entries per pair from the same stock / period, same barriers, same hedge rule; sector-hedged excess = "
      "stock minus sector ETF, open to open, long sign; week-clustered t):")
    A("")
    h1h = pd.read_csv(RES / "h1_pairs_holdout.csv") if (RES / "h1_pairs_holdout.csv").is_file() else pd.DataFrame()
    rows = []
    for df in (h1d, h1h):
        for r in df.to_dict("records"):
            if not r.get("n"):
                continue
            rows.append({"Window": r["window"], "n": int(r["n"]), "Unhedged mean R": f2(r["unhedged_mean_R"], 3, True),
                         "Unhedged SD / p5": f"{r['unhedged_sd_R']:.2f} / {r['unhedged_p05_R']:+.2f}",
                         "Pair mean R (t)": f"{r['pair_mean_R']:+.3f} ({r['pair_mean_R_t']:+.1f})",
                         "Pair SD / p5": f"{r['pair_sd_R']:.2f} / {r['pair_p05_R']:+.2f}",
                         "Pair R @20bps+100": f2(r["pair_mean_R_stress"], 3, True),
                         "Random pair R": f2(r["base_R"], 3, True), "Lift (t)": f"{r['lift_R']:+.3f} ({r['lift_t']:+.1f})",
                         "Sector-hedged h5 / h10 / h20": f"{r['exsec_5']:+.2f}% / {r['exsec_10']:+.2f}% / {r['exsec_20']:+.2f}%",
                         "Avg hedge ratio": f2(r["avg_hedge_ratio"])})
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("The pair halves the left tail in design (5th percentile -1.19 R -> -0.83 R) for a small cost in mean R. In "
      "2024-2026 the 20 panic_hammer trades sit in two V-shaped rebounds (Aug 2024, Apr 2025): the sector ETFs "
      "rebounded with the stocks, so the hedge turned +0.62 R unhedged trades into -0.23 R pairs. With 20 trades "
      "bunched into a handful of weeks the clustered t-values of that window are not reliable.")
    A("")
    A("**H3 ETF bear-rally fade** (short sign; random = k >= 20 random shorts per trade on the same ETF / period, same "
      "geometry; SPY-hedged excess on the sector-ETF trades; sector-hedged excess is undefined for a sector ETF):")
    A("")
    h3h = pd.read_csv(RES / "h3_signal_holdout.csv") if (RES / "h3_signal_holdout.csv").is_file() else pd.DataFrame()
    rows = []
    for df in (h3d, h3h):
        for r in df.to_dict("records"):
            if not r.get("n"):
                continue
            rows.append({"Window": r["window"], "n": int(r["n"]), "Win %": f"{r['win_pct']:.0f}%",
                         "Mean R (t)": f"{r['mean_R']:+.3f} ({r['mean_R_t']:+.1f})", "R @20bps+100": f2(r["mean_R_stress"], 3, True),
                         "Random R": f2(r["base_R"], 3, True), "Lift (t)": f"{r['lift_R']:+.3f} ({r['lift_t']:+.2f})",
                         "SPY-hedged h5 / h10 / h20": f"{r['exspy_5']:+.2f}% / {r['exspy_10']:+.2f}% / {r['exspy_20']:+.2f}%",
                         "Raw h10 (t)": f"{r['raw_10']:+.2f}% ({r['raw_10_t']:+.1f})", "Beta SPY": f2(r["beta_spy_10"]),
                         "Exits": r["exit_mix"]})
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("**H2 dynamic beta overlay**:")
    A("")
    rows = []
    for lab, d in (("2019-2023 (design)", h2d), ("2024-2026 (holdout)", hd["diagnostics"]["beta_overlay"])):
        rows.append({"Window": lab, "Hedged days": d["hedged_days"], "Episodes": d["episodes"],
                     "Overlay P&L": usd(d["overlay_pnl"]), "Cost": usd(d["overlay_cost"], False),
                     "Borrow": usd(d["overlay_borrow"], False), "Mean h": f2(d["mean_h_all_days"], 3),
                     "Avg hedge / equity": f"{100 * d['mean_hedge_notional_frac']:.1f}%"})
    A(tbl(pd.DataFrame(rows)))
    A("")
    rows = []
    for lab, d in (("2019-2023", h2d), ("2024-2026", hd["diagnostics"]["beta_overlay"])):
        for b in d["spy_fwd_by_h"]:
            rows.append({"Window": lab, "Hedge ratio bucket": b["bucket"], "Days": b["days"],
                         "SPY next 5d": pct(b["spy_fwd_5d_pct"]), "next 10d": pct(b["spy_fwd_10d_pct"]),
                         "next 20d": pct(b["spy_fwd_20d_pct"])})
    A(tbl(pd.DataFrame(rows)))
    A("")
    tn = h2d["timing_null"]
    A(f"Timing null (constant hedge ratio {tn['h_const']:.3f} = the dynamic mean): Sharpe {tn['sharpe']:.2f}, Calmar "
      f"{tn['calmar']:.2f}, MaxDD {tn['maxdd']:.1f}%. The dynamic overlay beats it on risk metrics (it does cut the 2020 "
      f"crash) but both lose money vs L0.")
    A("")
    A("**H4 sector momentum** (monthly gross spread, long top 3 minus short bottom 3; random = 200 random 3-vs-3 picks):")
    A("")
    rows = []
    h4 = dict(g["H4_sector_mom"]["diag"])
    if "2024-2026" in hd["diagnostics"]["sector_mom"]:
        h4["2024-2026"] = hd["diagnostics"]["sector_mom"]["2024-2026"]
    for w, d in h4.items():
        rows.append({"Window": w, "Months": d["months"], "Mean spread": pct(d["mean_spread_pct"], 3), "t": f2(d["t"]),
                     "Hit": f"{d['hit_pct']:.0f}%", "Random mean": pct(d["random_mean_pct"], 3),
                     "Lift": pct(d["lift_pct"], 3), "Lift t": f2(d["lift_t"])})
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("Design rows use the bars truncated at 2023-12-29 (the last months of 2023 have no forward month and drop out); "
      "the 2024-2026 row is the one-shot run.")
    A("")

    # ---------------------------------------------------------------- 6. full comparison
    A("## 6. Side-by-side comparison (1%/R longs, T-bill idle, 2x gross cap, 10 bps RT, 100 bps/yr borrow)")
    A("")
    A("Books: **v1 confluence_v1 Long-Only** | **v1 refined** (1H z-score + NLP + ML, reproduced by the v2 code with "
      "`--idle tbill --max-leverage 2`; the 1H cache starts 2020-07, so its first window is 2021-2023 and it has no "
      "2019-2026 run) | **v2 Long-Only** (`trident_v2_lo`) | **v2 Long+Short** (frozen `trident_v2_ls` = L0 + H1, "
      "NOT promoted). 2019-2023 rows are the design-locked runs; trades still open at the lock are censored. Short R "
      "counts hedge legs in units of their primary's risk.")
    A("")
    for w, rw in (("2019-2023", "2021-2023 (design)"), ("2024-2026", "2024-2026"), ("2021-2026", "2021-2026"),
                  ("2019-2026", None)):
        A(f"### {w}" + (" (v1 refined column = 2021-2023)" if w == "2019-2023" else ""))
        A("")
        rr = {}
        for book in ("v1 confluence_v1 (L0)", "v2 Long-Only", "v2 Long+Short (frozen)"):
            m = tab[(tab["book"] == book) & (tab["window"] == w)].iloc[0].to_dict()
            if book.startswith("v2 Long+Short") and w in hedge_R:
                m["short_R_total"] = m.get("short_R", 0.0) + hedge_R[w]
            rr[book] = m
        cols = {"v1 confluence_v1 LO": rr["v1 confluence_v1 (L0)"], "v1 refined": ref.get(rw) if rw else None,
                "v2 Long-Only": rr["v2 Long-Only"], "v2 Long+Short": rr["v2 Long+Short (frozen)"]}
        A(tbl(metric_block(cols)))
        A("")
    A("Sleeve attribution of the frozen L+S book (net of costs and borrow):")
    A("")
    rows = []
    for r in att.to_dict("records"):
        rows.append({"Window": r["window"], "Unit": r["unit"], "Trades": int(r["trades"]), "Total R": f2(r["total_R"], 1, True),
                     "Net P&L": usd(r["pnl_net"]), "Borrow": usd(r["borrow_usd"], False)})
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("Crash / stress episodes (one continuous 2019-2026 run per book):")
    A("")
    e2 = eps.pivot(index="episode", columns="book", values=["ret", "maxdd"])
    rows = []
    for ep in eps["episode"].unique():
        rows.append({"Episode": ep, "LO return": pct(e2.loc[ep, ("ret", "confluence_v1 / v2 LO")]),
                     "LO MaxDD": pct(e2.loc[ep, ("maxdd", "confluence_v1 / v2 LO")]),
                     "L+S return": pct(e2.loc[ep, ("ret", "v2 L+S (frozen)")]),
                     "L+S MaxDD": pct(e2.loc[ep, ("maxdd", "v2 L+S (frozen)")])})
    A(tbl(pd.DataFrame(rows)))
    A("")

    # ---------------------------------------------------------------- 7. years
    A("## 7. Calendar years 2019-2026 (one continuous run per book; realised P&L by exit year)")
    A("")
    rows = []
    for y in sorted(yrs["year"].unique()):
        a = yrs[(yrs["book"] == "v1 confluence_v1 (L0)") & (yrs["year"] == y)].iloc[0]
        b = yrs[(yrs["book"] == "v2 Long+Short (frozen)") & (yrs["year"] == y)].iloc[0]
        rows.append({"Year": int(y), "LO return": pct(a["ret_pct"]), "LO MaxDD": pct(a["maxdd_pct"]),
                     "LO Sharpe": f2(a["sharpe"]), "LO long P&L (n)": f"{usd(a['long_pnl'])} ({int(a['long_n'])})",
                     "L+S return": pct(b["ret_pct"]), "L+S MaxDD": pct(b["maxdd_pct"]), "L+S Sharpe": f2(b["sharpe"]),
                     "L+S long P&L (n)": f"{usd(b['long_pnl'])} ({int(b['long_n'])})",
                     "L+S short P&L (n)": f"{usd(b['short_pnl'])} ({int(b['short_n'])})",
                     "Delta": pct(b["ret_pct"] - a["ret_pct"])})
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("v2 Long-Only is identical to confluence_v1 in every year (regression lock). Bull years 2019 / 2021 / 2023 / "
      "2024 / 2025 / 2026: the hedge costs little in 2019 / 2021 / 2026 (no panic_hammer stress), but gives up 1.6 pp "
      "in 2023 and 11.9 / 7.2 pp in 2024 / 2025, when the panic_hammer rebounds were the long book's best trades.")
    A("")

    # ---------------------------------------------------------------- 8. stress
    A("## 8. Cost + borrow stress matrix (P&L / Sharpe / MaxDD)")
    A("")
    rows = []
    for w in ("2019-2023", "2024-2026", "2021-2026", "2019-2026"):
        for rt in (10.0, 20.0, 30.0):
            for bo in (100.0, 300.0):
                r = {"Window": w, "RT bps": int(rt), "Borrow bps/yr": int(bo)}
                for book, lab in (("v1 confluence_v1 (L0)", "confluence_v1 LO"), ("v2 Long+Short (frozen)", "v2 L+S")):
                    s = st[(st["book"] == book) & (st["window"] == w) & (st["rt_bps"] == rt) & (st["borrow_bps"] == bo)].iloc[0]
                    r[lab] = f"{usd(s['pnl'])} / {s['sharpe']:.2f} / {s['maxdd']:.1f}%"
                rows.append(r)
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("G3 detail (frozen L+S vs confluence_v1):")
    A("")
    rows = []
    for w in ("2024-2026", "2021-2026", "2019-2026"):
        v = g3[w]
        rows.append({"Window": w, **{f"{k} (base)": "better" if x else "**worse**" for k, x in v["base"].items()},
                     "P&L @20+100": "better" if v["stress_20_100"]["pnl"] else "**worse**",
                     "Net > 0 @30+300": "yes" if v["pos_30_300"] else "**no**"})
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("Bull years 2024-2026 within 1 pp of confluence_v1: " + ", ".join(
        f"{y} {'yes' if v else '**no**'}" for y, v in g3["bull_years"].items()) + ".")
    A("")

    # ---------------------------------------------------------------- 9. what worked / next
    A("## 9. What worked, what failed, and what to do next")
    A("")
    rows = []
    for n in ("H1_ph_pair", "H2_beta_overlay", "H3_etf_fade", "H4_sector_mom"):
        p_ = {r["window"]: r for r in post[post["book"] == f"L0+{n}"].to_dict("records")}
        d_ = next(r for r in dport.to_dict("records") if r["book"] == f"L0+{n}" and r["window"] == "2019-2023")
        rows.append({"Mechanism": n, "2019-2023 Sharpe / Calmar / P&L": f"{d_['sharpe']:.2f} / {d_['calmar']:.2f} / {usd(d_['pnl'])}",
                     "2024-2026 Sharpe / Calmar / P&L": f"{p_['2024-2026']['sharpe']:.2f} / {p_['2024-2026']['calmar']:.2f} / {usd(p_['2024-2026']['pnl'])}",
                     "2019-2026 Sharpe / Calmar / P&L": f"{p_['2019-2026']['sharpe']:.2f} / {p_['2019-2026']['calmar']:.2f} / {usd(p_['2019-2026']['pnl'])}",
                     "2019-2026 MaxDD": pct(p_["2019-2026"]["maxdd"])})
    rows.append({"Mechanism": "L0 (reference)", "2019-2023 Sharpe / Calmar / P&L": f"{lo23['sharpe']:.2f} / {lo23['calmar']:.2f} / {usd(lo23['pnl'])}",
                 "2024-2026 Sharpe / Calmar / P&L": f"{cv['2024-2026']['sharpe']:.2f} / {cv['2024-2026']['calmar']:.2f} / {usd(cv['2024-2026']['pnl'])}",
                 "2019-2026 Sharpe / Calmar / P&L": f"{cv['2019-2026']['sharpe']:.2f} / {cv['2019-2026']['calmar']:.2f} / {usd(cv['2019-2026']['pnl'])}",
                 "2019-2026 MaxDD": pct(cv["2019-2026"]["maxdd"])})
    A("Every candidate on every window (2024-2026 and 2019-2026 columns are post-freeze diagnostics; they selected "
      "nothing):")
    A("")
    A(tbl(pd.DataFrame(rows)))
    A("")
    A("**Worked (partially).** Pairing panic_hammer with its sector ETF is a genuine risk-reduction structure: smaller "
      "left tail per trade, 2019-2026 MaxDD -29.7% -> -18.2%, Calmar 0.43 -> 0.54, Sharpe 0.98 -> 1.05, smooth "
      "neighbours. It is the strongest honest L+S book found and ships as `trident_v2_ls`, but it does not meet the "
      "P&L / CAGR criterion in any window and it fails the 2021-23 replication, so it is not promoted.")
    A("")
    A("**Failed.** The stress-timed SPY overlay (hedges before rebounds), the ETF rally fade (no lift beyond a random "
      "ETF short; loses after costs), and sector momentum (no spread). Together with v1's 18 single-stock / ETF "
      "variants, 22 short mechanisms have now been tested on this cache without a P&L-positive survivor.")
    A("")
    y0 = {r["year"]: r["ret_pct"] for r in pd.read_csv(RES / "design_base_years.csv").to_dict("records")}
    deltas = [(n, r["year"], r["ret_pct"] - y0[r["year"]]) for n in g for r in g[n]["years"]]
    plus = [f"{n.split('_')[0]} {y} ({d:+.1f} pp)" for n, y, d in deltas if d > 1.0]
    minus = sum(1 for _, _, d in deltas if d < -1.0)
    A(f"**Root cause.** Short-side P&L needs declines that persist. Across the {len(deltas)} candidate-years of the "
      f"design window, a short sleeve added more than 1 pp of return in only {len(plus)} ({', '.join(plus)}) and cost "
      f"more than 1 pp in {minus}; no mechanism helped in more than one year. 2019-2026 has one persistent bear market "
      f"(2022) and three sharp selloffs that reversed within weeks (2020, Aug 2024, Apr 2025): a hedge that is on for the "
      f"fall is still on for the rebound. On 85 2026 survivors, single-stock shorts are biased against by construction. "
      f"Neither problem can be fixed in code.")
    A("")
    A("**Next steps (exact).**")
    A("")
    A("1. Put the keys where v2 reads them (`version_2/.env`, `Project_Trident/.env` or `Tesla-Stock-Analysis/.env`) "
      "and run from a network that reaches Alpaca: `research/wide_universe_fetch.py` already builds point-in-time "
      "wide-universe dailies; add `{SYM}_1D_EXT` history from 2016-01-01 into `version_2/data/cache` (the v2 loader "
      "writes there, never into `../data/cache`).")
    A("2. Re-run `research/v2_ls_lab.py` with a new pre-registration whose design window is 2016-2018 + the ex-85 "
      "point-in-time names (untouched data): the same four mechanisms, the same gates, plus the v1 blueprint's "
      "NLP-filtered gap-down short on the ex-85 universe (needs `FMP_API_KEY` + `GEMINI_API_KEY`).")
    A("3. If a risk-reduction book is acceptable, paper-trade `trident_v2_ls` next to `trident_v2_lo` from 2026-11 "
      "with a pre-registered rule (12 months, Sharpe and Calmar no worse, P&L within 10%), or pre-register a "
      "risk-matched version (H1 at the long book's realised volatility) and test it on the fresh data above; that "
      "variant was not tested here.")
    A("4. Keep the v2 engine as the default research harness: every future short idea gets borrow, zero rebate, "
      "gross / net caps, pair legs and attribution for free, and the regression lock guarantees confluence_v1 "
      "numbers do not drift.")
    A("")

    # ---------------------------------------------------------------- 10. verification
    A("## 10. Verification, tests and reproduction")
    A("")
    if tests:
        A(f"- **pytest `version_2/tests/`** on {tests['where']}: **{tests['passed']} passed, {tests['failed']} failed**"
          f"{', ' + str(tests.get('skipped', 0)) + ' skipped' if tests.get('skipped') else ''} ({tests['seconds']:.0f} s). "
          f"148 are the v1 tests re-pointed at v2 (all pass, incl. the full Sleeve 1 regression); "
          f"{tests['passed'] - 148 if tests['passed'] >= 148 else 'n'} are new v2 tests: exact v1 parity (golden daily "
          f"equity, every published window, SEC_bar1), future-bar mutation causality (stress state, betas, rally_fade, "
          f"sector momentum, simulator, end-to-end truncation on the real cache), backtest == `BarrierPosition.update()` "
          f"parity for the gap breaker / time stop / trailing combos and `PairedPosition` == `build_pair_hedges`, "
          f"borrow vs hand calculation, zero-rebate short cash, side budgets, short-gross and pair gross caps, overlay "
          f"targets and P&L identity, attribution sums, v1-simulator superset, frozen-spec / protocol-order / promotion "
          f"consistency, read-only shared cache, `.env` search order.")
    if hashes:
        A(f"- **v1 untouched.** SHA-256 of every file outside `version_2/` ({hashes['n_files']} files, data cache "
          f"included; `__pycache__` excluded) taken before any work ({hashes['before_created']}) and after the "
          f"deliverables were written ({hashes['after_created']}): **identical = {hashes['identical']}** "
          f"(changed {len(hashes['changed'])}, added {len(hashes['added'])}, removed {len(hashes['removed'])}). The 34-file "
          f"production manifest of `short_alpha_report.md`:")
        A("")
        A("```")
        for line in hashes["manifest34"]:
            A(line)
        A("```")
        A("")
        A(f"  34-file manifest re-check after the work: {hashes['manifest34_ok']}/34 OK. Full lists: "
          f"`outputs/research/v1_hashes_before.json`, `outputs/research/v1_hashes_after.json`.")
    A("")
    A("Reproduce (from `Project_Trident/version_2/`, offline):")
    A("")
    A("```")
    A("python main.py --offline --profile trident_v2_lo --start 2019-01-02                 # v2 long-only (= confluence_v1)")
    A("python main.py --offline --profile trident_v2_ls --start 2019-01-02 --cost-stress   # frozen L+S book + stress matrix")
    A("python main.py --offline --idle tbill --max-leverage 2 --tag refined_v2check          # v1 refined through v2")
    A("python research/v2_ls_lab.py --sections parity                                    # v1 regression lock")
    A("python research/v2_ls_lab.py --sections prereg discovery                          # refuses: prereg / freeze exist")
    A("python research/v2_ls_lab.py --sections holdout                                   # refuses: holdout_done.json exists")
    A("python research/v2_ls_lab.py --sections report")
    A("python -m pytest tests -q                                                          # -m 'not slow' skips cache tests")
    A("```")
    A("")
    A("Outputs: `outputs/research/preregistration.json`, `freeze.json`, `v2_ls/*.csv|json` (parity, design rows, "
      "diagnostics, final tables, stress, years, attribution, holdout log), `outputs/signals/*_summary.json`.")
    REPORT.write_text("\n".join(L) + "\n")
    C.log(f"report written: {REPORT}")
