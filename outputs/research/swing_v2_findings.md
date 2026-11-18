# Project Trident: swing v2 findings (2026-11-14)

## Verdict
**`refined_swing_v2` is not promoted. It fails all 5 Holdout gate criteria, so `ACTIVE_PROFILE` stays `refined`.**

The root cause is the entry signal, not the exits:
- On Holdout (2024–2026), the scanner's entries do worse than matched random long entries with the same barriers, under every geometry tested.
- The lift is −0.12 R/trade for `refined` (ML-sized; −0.10 at flat size), −0.20 R for `swing_v2`, and −0.08 R for the earlier SL 2.5 / TP 3.0 / 20d idea.
- Exit, cap, ML and sizing changes only change how much market beta the book collects. They cannot create selection edge.

## What was built

| Area | File | Notes |
|---|---|---|
| Portfolio simulator | `backtest/portfolio_sim.py` | Causal, bar-by-bar mark-to-market on the 1H SPY clock. Sizing: risk-based (`risk_pct` per 1R) or fixed-slot. Optional gross leverage cap, with margin charged at T-bill + 1.5% above 1x. Idle cash: none, T-bill (FRED TB3MS monthly, embedded) or SPY core. Reports every metric in the brief plus SPY buy-and-hold, beta, correlation and random-entry lift. |
| Milestone partials | `triple_barrier_engine.py` | `tp_milestones=((atr, frac), ...)`. Stop step options: `none`, `breakeven`, `ladder`, applied from the next bar. Ties resolve `stop_first`. Gaps fill at the open. Costs are charged on each leg (`CostParams.exit_cost_on_fill`). Leg timeline is stored in `exit_legs`. |
| Armed trailing stop | same | `trail_arm_atr`: the ratchet starts only once the best completed-bar price reaches +X ATR. |
| Shared exit logic | same | `_ExitBook` is one state machine used by both `_evaluate_one` and `BarrierPosition.update()`. The legacy loop is untouched when neither option is set. |
| Profile and CLI | `config.py`, `main.py` | Profile `refined_swing_v2`. New flags: `--sl-atr --tp-atr --cost-bps --risk-pct --sizing --n-slots --idle --tbill-apy --max-leverage --cost-stress --no-portfolio-sim`. Scorecards and cost stress go into the summary JSON. |
| Training-file guard | `main.py` | Override runs no longer overwrite `phase2_nlp_events.csv` / `phase3_ml_events.csv`. |
| Research scripts | `research/swing_v2_lab.py`, `swing_v2_sweep.py`, `swing_v2_scorecard.py` | Design-only rules R1–R5 (below). `--stage all` rebuilds every table in `outputs/research/`. |
| Tests | `tests/test_swing_v2.py` (25 new) | Backtest == live parity at leg level (7 parameter sets × 1D/1H). Hand-checked fills. Simulator: R ↔ $ identity, rewriting the future does not change past equity or sizing, exact T-bill compounding, SPY-core tracking, leverage cap. Profile isolation. **All 126 tests pass.** `main.py --offline --verify-ready` passes for both profiles. |

## Baseline reproduced by the new simulator ($100k, 1%/R, no idle yield)
- Holdout:
  - Trade P&L +$1,395 (your figure: +$1,390). Equity P&L +$1,187; the gap is margin interest on the time the book was above 1x.
  - Flat 45.6% of hours and 0.26x average leverage, both exactly as quoted.
- Design: +27.4%, Sharpe 0.77, MaxDD −9.5%. Full: +$29,390 in trades.

## Design-only selection (rules fixed before any sweep)

| Rule | Test | Result |
|---|---|---|
| R1 barriers | SL {1.25, 1.5, 2.0, 2.5} × TP {2.0, 2.5, 3.0} × hold {5, 10, 15, 20}. Pick the cell with the best average Sharpe over itself and its grid neighbours. | **SL 1.25 / TP 2.0 / 15 sessions** (neighbour average 0.90; the 5-day cell scores 0.67). Wider stops lose on Design: SL 2.5 / TP 3.0 / 20d ranks 47th of 48 (Sharpe 0.36). |
| R2 exit variants | 14 variants: milestones 25/50/25, 50/50, ladder, armed runners, hybrid TP. Must gain ≥ 1 SE of Sharpe without lowering mean R. | **None pass.** 25/50/25 costs 0.08–0.23 Sharpe, consistent with your preliminary finding. Kept in the engine, switched off. |
| R3 caps | max_concurrent {∞, 10, 8, 6, 5, 4} × max_per_sector {∞, 3, 2, 1} × priority {zscore, ou_score}. | **1 per sector, 8 concurrent, ou_score priority.** Design MaxDD −14.1% → −10.9%, Sharpe 1.01 → 1.18. The 8 cap never binds on Design. |
| R4 ML | Production 25-feature model vs a minimal 5-feature sign-stable model, both against no-ML. | **USE_ML = False.** Advantage z = −0.08 and +1.59 per trade (needs ≥ 2). The minimal model's features were picked on Design, which flatters it, and it still fails. |
| R5 filters | VIX floor 15 / 16 / 18, SPY above its 200-day SMA, news only. Must improve mean R by ≥ 2 SE and keep ≥ 60% of trades. | **None pass.** Low-VIX trades did well on Design (VIX ≤ 15: +0.44 R). News vs quiet: +0.08 ± 0.08 R. |
| Shorts | Both geometries on Design. | 5-day −0.063 R, 15-day −0.006 R. **Stay long-only.** |

## Before vs After (Holdout, $100k, 1%/R)
Full Design / Holdout / Full tables: `outputs/research/swing_v2_before_after.md`.

| Holdout, strategy only | Before (`refined`) | After (`swing_v2`) |
|---|---:|---:|
| Total R | +2.51 | −3.23 |
| P&L | +$1,187 (+1.2%) | −$6,627 (−6.6%) |
| MaxDD | −9.1% | −16.7% |
| Sharpe | 0.09 | −0.13 |
| Calmar | 0.05 | −0.14 |
| PF | 1.02 | 0.96 |
| Win rate | 50.3% | 41.5% |
| Lift vs random | −0.12 | −0.20 |
| 20 bps round trip | −2.94 R | −10.25 R |
| SPY buy-and-hold | +65.3% | +65.3% |

## Cost stress (Holdout, round-trip bps)

| Profile | 10 | 20 | 30 |
|---|---:|---:|---:|
| `refined` | +2.51 R | **−2.94 R** | −8.40 R |
| `swing_v2` | −3.23 R | −10.25 R | −17.27 R |

The current baseline already fails "net profitable at 20 bps round trip".

## Idle capital: an account-level choice, not signal
Holdout results for `refined`:

| Idle cash | Return | MaxDD | Sharpe | Notes |
|---|---:|---:|---:|---|
| None | +1.2% | −9.1% | 0.09 | |
| T-bill sweep (TB3MS), 2x cap | +10.7% | −8.7% | 0.46 | $9,551 of interest; no tuning involved |
| SPY core | +51.2% | −18.6% | 0.97 | Design MaxDD −33.5%, beta ≈ 0.95 |

SPY buy-and-hold over the same period: +65.3%, MaxDD −18.7%, Sharpe 1.26.

- The T-bill sweep fixes most of the "idle cash" problem from your diagnosis. It is worth using in deployment for whichever profile you run: `--idle tbill`.
- The SPY core turns the account into SPY plus a small overlay. In this sample the overlay costs return against plain SPY.

## Your preliminary SL 2.5 / TP 3.0 / 20d config
- It reproduces +14.78 R on Holdout (your figure: +14.80).
- Random entries with the same barriers earned more: +0.139 R/trade against +0.062.
- On Design it ranks 47th of 48, with a lift of about zero.
- Promoting it would mean selecting on the Holdout, and what it captures is bull-market beta.

## Universe expansion: not run
- The Alpaca cache holds only the 85 names, and there are no API keys in this workspace.
- Point-in-time constituent lists are not available from Alpaca.
- Safeguards already in place:
  - `refined_swing_v2` uses a $100M median dollar-volume floor. It doesn't bind today: the smallest candidate trades $167M/day.
  - Caps of 1 per sector and 8 concurrent, with same-bar ties ranked by ou_score.
- Requirement before running it: a survivorship-free membership source (e.g. Norgate, Sharadar or CRSP). Scanning today's S&P 500 back to 2021 would overstate long-side reversion.

## Caveats
- The Holdout was not untouched. The brief itself quoted Holdout diagnostics (low-VIX traps, has_news 3x, the 2.5/3.0/20d result). I used none of them to choose anything, but you should know they were in view.
- R1 selected from 48 cells. The neighbour-averaging rule limits overfitting but doesn't remove it. Design Sharpe 1.18 against Holdout −0.13 is what that overfitting looks like.

## Next steps (in order)
1. **Fix the entry, not the exits.** The scanner has had no out-of-sample selection edge since 2024. Candidate work:
   - Extend the 1H history back to 2016, where Alpaca SIP coverage starts. That roughly doubles the Design sample and adds 2018 and 2020.
   - Re-run the Phase 1 scanner study with lift vs random as the primary target.
2. **Deploy whatever runs with `--idle tbill`.** It is structural, untuned and adds about +3.3% CAGR on Holdout at the same drawdown.
3. **Dual-sleeve capital sharing (Sleeve 2 `capitulation_etf`).** Worth building into the simulator next. There is only one VIX ≥ 50 event in 2021–2026, so it adds tail-event optionality rather than steady return.
