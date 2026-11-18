# Project Trident: forensic diagnostics and 30% CAGR feasibility
_Generated 2026-11-15 06:24 UTC by `research/cagr30_diagnostic.py`. Research only: `ACTIVE_PROFILE` stays `refined`; nothing was tuned on the holdout (>= 2024-01-01). Simulator basis unless stated: $100k, 1% equity per R, idle cash 0%, margin TB3MS + 1.5% above 1x._

## Executive summary

**1. Why `refined_swing_v2` lost on the holdout** (exact Shapley attribution over the 2x2x2 factorial; the three effects sum to the total):

| Holdout 2024-2026 | refined | swing_v2 | Δ total | 5 → 15-day hold | ML off | 1/sector caps |
|---|---:|---:|---:|---:|---:|---:|
| P&L $ | +1,187 | -6,628 | -7,815 | +5,517 | -10,288 | -3,045 |
| Sharpe | +0.09 | -0.13 | -0.22 | +0.21 | -0.32 | -0.12 |
| Win % | +50.3 | +41.5 | -8.8 | -5.0 | -3.4 | -0.4 |
| MaxDD % | -9.1 | -16.7 | -7.6 | -2.2 | -5.6 | +0.3 |
| lift_R vs random (large-sample) | -0.048 | -0.124 | -0.076 | +0.006 | -0.065 | -0.017 |

- **Turning ML off did the damage** (-10,288 $, -0.32 Sharpe). The Phase 3 gate's holdout contribution was positive but weak (production run, holdout confirmed-minus-rejected spread t ≈ 0.7). The design OOF test (R4) could not see it, so the rule switched it off. That was correct by the rule and unlucky in outcome.
- **The 15-day hold alone helped** (+5,517 $; refined + 15d with ML on made +15.2 R / $+13,777, Sharpe 0.49). That was a single holdout reading, so it can't be selected. It also cost 5.0 points of win rate: on identical entries, 209 trades that were time-exited at day 5 (67% of them in profit) faded. 86 of them went on to hit the stop by day 15 (design: 63).
- **Sector caps cost -3,045 $.** Leverage and margin were a symptom, not a cause: average gross went 0.26x → 0.54x because of more concurrent positions, margin paid rose $207 → $681 (≈6% of the drop), and the 2x cap changed nothing.
- **Why the 15-day pick overfit Design:** across the 48 R1 barrier cells, Design vs Holdout Sharpe rank correlation is **-0.64** (inverted). The Design #1 cell ranks #34 of 48 on Holdout. Its Deflated Sharpe probability is 0.84, below the 0.95 bar. The selection was made without ML, and that pairing (15-day hold, no ML) is exactly the cell that failed.

**2. Is ~30% CAGR possible with the current contrarian algorithm? NO.**

- **The signal has no out-of-sample edge.** The raw z ≤ −2 dip signal lost to matched random entries in *both* periods (lift -0.050 R on Design, -0.072 R on Holdout). Refined's Design edge was the in-sample cutoff premium (+0.063 R), which went to -0.003 R on Holdout. That decay explains 75% of the drop; the remaining 25% is regime. No horizon from +1 to +20 sessions shows statistically positive excess return over SPY or the sector post-2023 (0 cells with t ≥ 2).
- **The math rules it out.** 30% CAGR within a 25% MaxDD budget needs a realised Sharpe of about **1.45** (1.95 for ≤ 15%, 1.15 for ≤ 35%; 80% confidence, 5 years). The book measures 0.11 on Holdout (60 trades/yr, net mean +0.015 R) and 0.86 in-sample. Kelly on Holdout returns is -4.6x, i.e. the optimal leverage is zero.
- **Leverage can't fix it.** The best full-period CAGR of the refined book in the sweep is 10.6% at 3%/R with a -28% MaxDD. Above that, volatility drag wins: at 5%/R full-period CAGR is 8.7% with a -43% MaxDD.
- **Realistic sustainable ceiling of this architecture: about T-bill + 0–4%, i.e. ~4–8% CAGR at ≤ 10% MaxDD.** Refined + T-bill made 3.7% CAGR on Holdout against an average T-bill of 4.3%. Adding the a-priori Sleeve 2 crisis rule gives 8.2% full-period with a -8.7% MaxDD (alpha t 1.26), but only two VIX ≥ 50 episodes stand behind it. Anything near 15–18% (e.g. 100% SPY + overlay: 18.2%, -30% MaxDD, beta 1.23, alpha t 0.27) is SPY's equity premium, not this algorithm.
- **What a genuine 20–30% target would need:**
  - A signal with a demonstrated, sector-hedged positive IC, giving portfolio Sharpe ≥ 1.05 for 20% or ≥ 1.45 for 30% at a 25% drawdown budget.
  - About 300–1,200 independent trades a year at net ≈ 0.05–0.10 R. Even with the in-sample gross edge, the round-trip cost ceiling would be only 18–34 bps.
  - A survivorship-free universe of 300–500 names. That scales a real per-trade edge by about ×1.6 in Sharpe long-only (concurrent positions share the market factor), or ×2.4 if market-hedged. It scales zero by zero.
  - Or an explicit beta budget: accept SPY-like 25–35% drawdowns.

**3. Top 3 highest-ROI next steps**

1. **Fix the data before more signal work.**
   - Fetch Alpaca SIP daily (and 1H) history back to 2016 for a point-in-time, survivorship-free S&P 500 membership list (Norgate / Sharadar / CRSP).
   - Every number here rests on a 3-year design window (2021–2023) and 85 of today's survivors. Longer history roughly triples the design sample and adds the 2018 and 2020 selloffs.
2. **Re-aim research at the only leads with consistent sign across both periods, under the same design-gate protocol, sector-hedged:**
   - The gap-drift / PEAD proxy: +20-day excess over SPY t = 1.89 on Design and 1.98 on Holdout, about 100 events per period.
   - 12-1 momentum: excess vs equal-weight t = 0.29 on Design and 1.02 on Holdout.
   - Stop treating the z ≤ −2 dip sleeve as alpha: its base signal loses to random entries in both periods. If you keep it, keep the ML gate on.
3. **Run capital honestly now and fix the lift measurement.**
   - Deploy any sleeve with `--idle tbill` plus the a-priori Sleeve 2 crisis rule: 8.2% CAGR, -8.7% MaxDD, Sharpe 0.82 full-period, treated as crisis optionality.
   - If higher absolute return is the goal, size an explicit SPY beta budget rather than levering a Sharpe-≈0 sleeve.
   - Replace `main.py`'s k=3 matched baseline with a large-sample one. Its ~0.045 R standard error moved refined's Holdout lift between -0.019 and −0.118 across runs; the large-sample value is -0.048.

---
## 1. Forensic root-cause diagnostics

### 1.1 Ablation: 2x2x2 factorial (hold 5/15 × ML on/off × caps off/on)
SL 1.25 / TP 2.0 ATR, NLP veto on, production costs. ML is refitted on each cell's own labels (design purged CV + holdout walk-forward, as `main.py`). `lift_R` uses a large-sample matched random baseline (60 random entries per symbol × period cell, same geometry); `lift_R_k3` is `main.py`'s k=3 sampler, shown for its noise.

| cell | period | n | total_R | win% | pnl_usd | maxdd% | sharpe | avg_lev | margin_usd | lift_R | lift_R_k3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined | design | 217 | +26.53 | 49.3 | +27,383 | -9.51 | 0.77 | 0.30 | 231 | +0.093 | +0.103 |
| refined | holdout | 171 | +2.51 | 50.3 | +1,187 | -9.13 | 0.09 | 0.26 | 207 | -0.048 | -0.019 |
| hold_15d | design | 199 | +35.46 | 47.2 | +38,107 | -13.52 | 0.90 | 0.41 | 606 | +0.101 | +0.151 |
| hold_15d | holdout | 149 | +15.16 | 46.3 | +13,777 | -9.74 | 0.49 | 0.38 | 364 | +0.003 | -0.007 |
| ml_off | design | 298 | +27.18 | 49.0 | +27,024 | -13.76 | 0.64 | 0.42 | 429 | +0.068 | +0.053 |
| ml_off | holdout | 268 | -1.30 | 47.8 | -3,410 | -12.92 | -0.06 | 0.41 | 497 | -0.071 | -0.068 |
| caps_on | design | 197 | +31.98 | 50.8 | +34,844 | -8.34 | 1.04 | 0.26 | 119 | +0.135 | +0.171 |
| caps_on | holdout | 151 | -1.32 | 49.0 | -2,334 | -9.35 | -0.07 | 0.24 | 121 | -0.072 | -0.106 |
| hold_15d+ml_off | design | 290 | +52.97 | 47.9 | +60,759 | -14.10 | 1.01 | 0.62 | 1,172 | +0.115 | +0.095 |
| hold_15d+ml_off | holdout | 260 | +1.16 | 41.5 | -3,742 | -17.06 | -0.02 | 0.64 | 1,386 | -0.107 | -0.067 |
| caps_on+hold_15d | design | 175 | +43.57 | 49.7 | +50,737 | -11.46 | 1.27 | 0.34 | 292 | +0.176 | +0.335 |
| caps_on+hold_15d | holdout | 132 | +10.99 | 46.2 | +9,667 | -8.95 | 0.39 | 0.36 | 313 | -0.011 | -0.092 |
| caps_on+ml_off | design | 263 | +31.88 | 50.6 | +33,866 | -10.39 | 0.86 | 0.37 | 194 | +0.101 | +0.069 |
| caps_on+ml_off | holdout | 235 | -3.20 | 48.1 | -4,754 | -12.48 | -0.12 | 0.36 | 239 | -0.080 | -0.090 |
| caps_on+hold_15d+ml_off | design | 244 | +51.40 | 48.8 | +60,872 | -10.94 | 1.18 | 0.51 | 493 | +0.147 | +0.132 |
| caps_on+hold_15d+ml_off | holdout | 217 | -3.23 | 41.5 | -6,628 | -16.69 | -0.13 | 0.54 | 681 | -0.124 | -0.109 |

**Shapley attribution (refined → swing_v2 cell), per metric:**

| period | metric | refined | swing_v2_cell | total_change | phi_hold_15d | phi_ml_off | phi_caps_on |
|---|---|---:|---:|---:|---:|---:|---:|
| design | pnl_usd | +27,383 | +60,872 | +33,489 | +20,848 | +6,871 | +5,770 |
| design | sharpe | +0.772 | +1.181 | +0.409 | +0.250 | -0.084 | +0.244 |
| design | maxdd% | -9.507 | -10.94 | -1.432 | -2.095 | -1.686 | +2.350 |
| design | win% | +49.31 | +48.77 | -0.538 | -1.642 | -0.336 | +1.440 |
| design | lift_R | +0.093 | +0.147 | +0.054 | +0.033 | -0.021 | +0.042 |
| design | mean_R | +0.122 | +0.211 | +0.088 | +0.078 | -0.029 | +0.039 |
| design | avg_lev | +0.298 | +0.511 | +0.213 | +0.129 | +0.151 | -0.068 |
| design | margin_usd | +231 | +493 | +262 | +377 | +240 | -355 |
| holdout | pnl_usd | +1,187 | -6,628 | -7,815 | +5,517 | -10,288 | -3,045 |
| holdout | sharpe | +0.091 | -0.127 | -0.218 | +0.213 | -0.316 | -0.115 |
| holdout | maxdd% | -9.133 | -16.69 | -7.557 | -2.231 | -5.581 | +0.255 |
| holdout | win% | +50.29 | +41.47 | -8.818 | -5.034 | -3.372 | -0.412 |
| holdout | lift_R | -0.048 | -0.124 | -0.076 | +0.006 | -0.065 | -0.017 |
| holdout | mean_R | +0.015 | -0.015 | -0.030 | +0.045 | -0.056 | -0.019 |
| holdout | avg_lev | +0.265 | +0.543 | +0.278 | +0.159 | +0.173 | -0.054 |
| holdout | margin_usd | +207 | +681 | +474 | +380 | +409 | -315 |

**Leverage / margin / cost convention** (exact swing_v2 profile):

| variant | period | total_R | pnl_usd | maxdd% | sharpe | avg_lev | interest_usd |
|---|---|---:|---:|---:|---:|---:|---:|
| v2 exact, no cap | design | 51.37 | +60,830 | -10.93 | 1.18 | 0.51 | -493 |
| v2 exact, 2x cap | design | 51.37 | +59,848 | -10.93 | 1.17 | 0.51 | -488 |
| v2 exact, 2x cap + tbill | design | 51.37 | +66,021 | -10.28 | 1.26 | 0.51 | +4,790 |
| v2 exact, no cap | holdout | -3.23 | -6,627 | -16.68 | -0.13 | 0.54 | -681 |
| v2 exact, 2x cap | holdout | -3.23 | -6,562 | -16.68 | -0.12 | 0.54 | -681 |
| v2 exact, 2x cap + tbill | holdout | -3.23 | -844 | -15.62 | 0.04 | 0.54 | +5,544 |
| v2 exact, no cap | full | 48.14 | +50,177 | -16.68 | 0.58 | 0.53 | -1,589 |
| v2 exact, 2x cap | full | 48.14 | +49,363 | -16.68 | 0.58 | 0.53 | -1,578 |
| v2 exact, 2x cap + tbill | full | 48.14 | +64,272 | -15.62 | 0.70 | 0.53 | +13,618 |

**Win-rate forensics on IDENTICAL entries** (every labelled refined candidate, 5-day vs 15-day barriers):

| period | n | win5 | win15 | R5 | R15 | tp15 | sl15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| design | 480 | 0.475 | 0.471 | +0.043 | +0.149 | 0.429 | 0.504 |
| holdout | 440 | 0.482 | 0.423 | +0.004 | +0.010 | 0.357 | 0.555 |

| period | n_vertical5 | R5_at_vertical | share_pos_at_5d | R15_same_trades | win15_same_trades |
|---|---:|---:|---:|---:|---:|
| design | 192 | +0.221 | 0.620 | +0.486 | 0.609 |
| holdout | 209 | +0.239 | 0.665 | +0.252 | 0.541 |

Matched random entries under the same change (market drift, not signal):

| period | win5 | win15 | R5 | R15 |
|---|---:|---:|---:|---:|
| design | +0.491 | +0.445 | +0.060 | +0.100 |
| holdout | +0.494 | +0.462 | +0.053 | +0.111 |

- The signal's 15-day R barely moves on Holdout (+0.004 → +0.010), while random entries roughly double (+0.053 → +0.111). The selected stocks lag the market from day 5 to day 15.
- Break-even TP share for 1.25 / 2.0 is 38.5% of resolved exits. Holdout at 15 days sits at 39.2%; Design at 46.0%.

**Overfitting tests:** R1 grid Design vs Holdout Sharpe Spearman = -0.64. Deflated Sharpe of the Design pick: SR 1.02 against an expected-max-of-noise SR0 of 0.44 over 48 trials → DSR probability 0.84 (PSR vs 0: 0.96).

| sl | tp | v | sharpe_design | sharpe_holdout |
|---:|---:|---:|---:|---:|
| 1.25 | 2.00 | 15 | 1.01 | -0.02 |
| 1.25 | 2.00 | 20 | 0.94 | -0.02 |
| 1.25 | 2.00 | 10 | 0.93 | -0.18 |
| 1.25 | 2.50 | 20 | 0.84 | 0.20 |
| 1.25 | 2.50 | 15 | 0.83 | 0.17 |
| 1.25 | 2.50 | 10 | 0.82 | -0.01 |
| 1.50 | 2.00 | 15 | 0.80 | -0.35 |
| 1.50 | 2.00 | 20 | 0.76 | -0.43 |

Yearly Sharpe, 5-day vs 15-day (no ML, no caps):

| year | 5d Sharpe | 15d Sharpe |
|---:|---:|---:|
| 2021 | 0.66 | 1.42 |
| 2022 | -0.06 | 0.41 |
| 2023 | 1.49 | 1.59 |
| 2024 | -0.20 | 0.13 |
| 2025 | 0.79 | 0.47 |
| 2026 | -0.85 | -1.05 |

### 1.2 Entry-filter decay: `_BASE_SCANNER` vs `_REFINED_SCANNER`
Phase 1 only (no NLP / ML), long side, every labelled candidate at the production 5-day barriers. Matched random baseline per symbol × period. The five masks on the 5390 base candidates reproduce the refined set exactly (921/921).

| variant | n_design | mean_R_design | lift_R_design | t_design | n_holdout | mean_R_holdout | lift_R_holdout | t_holdout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base (z <= -2 cross, base filters) | 2813 | -0.015 | -0.050 | -0.37 | 2577 | -0.014 | -0.072 | -0.32 |
| base + z_cap 4.0 | 2750 | -0.008 | -0.042 | -0.20 | 2514 | -0.010 | -0.067 | -0.22 |
| base + half_life 0.5-2.0d | 880 | +0.031 | +0.002 | 0.60 | 776 | +0.041 | -0.025 | 0.81 |
| base + natr_min 1.75 | 2257 | +0.002 | -0.029 | 0.04 | 2065 | -0.035 | -0.109 | -0.76 |
| base + gap_atr <= 0.15 | 2158 | -0.016 | -0.052 | -0.37 | 2026 | -0.023 | -0.077 | -0.50 |
| base + retracement >= 0.25 | 2566 | -0.001 | -0.038 | -0.03 | 2426 | -0.008 | -0.064 | -0.17 |
| base + all five (= refined scanner) | 480 | +0.043 | +0.014 | 0.59 | 441 | +0.004 | -0.074 | 0.06 |
| refined - z_cap 4.0 | 499 | +0.042 | +0.011 | 0.61 | 461 | -0.002 | -0.083 | -0.04 |
| refined - half_life 0.5-2.0d | 1552 | +0.006 | -0.027 | 0.12 | 1504 | -0.026 | -0.095 | -0.50 |
| refined - natr_min 1.75 | 608 | +0.049 | +0.017 | 0.73 | 571 | +0.017 | -0.039 | 0.30 |
| refined - gap_atr <= 0.15 | 615 | +0.052 | +0.026 | 0.79 | 549 | +0.014 | -0.068 | 0.23 |
| refined - retracement >= 0.25 | 520 | +0.032 | +0.002 | 0.47 | 462 | +0.016 | -0.066 | 0.27 |
| rejected by refined (base minus refined) | 2333 | -0.027 | -0.063 | -0.64 | 2136 | -0.018 | -0.071 | -0.38 |

**Decomposition of refined's Design → Holdout lift drop (-0.088 R):**
- Structural regime change of the raw dip signal: -0.022 R (25%).
- Decay of the filter premium: +0.063 → -0.003 R (75%).
- In mean-R terms the drop is 102% filter decay; the base signal's mean R was flat across periods.
- Only the half-life band improved base in both periods, and Holdout lift stayed negative even with it. `natr_min 1.75` made Holdout worse than base.

### 1.3 Pure alpha vs beta horizon curve
Open-to-open forward return from the entry bar to the same slot h sessions later; excess vs SPY, vs the stock's sector ETF, and the beta-adjusted sector residual. Gross of costs (a round trip costs about 10 bps). t is clustered by entry week (h ≤ 5) or month (h > 5).

**refined**

| period | h | n | raw_bps | ex_spy_bps | ex_spy_t | ex_sector_bps | ex_sector_t | resid_beta_sector_bps | resid_beta_sector_t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| design | 1 | 480 | +8.3 | -7.6 | -0.76 | -7.2 | -0.88 | -3.2 | -0.40 |
| design | 3 | 480 | +22.7 | -18.6 | -0.98 | -20.6 | -1.32 | -17.5 | -1.13 |
| design | 5 | 480 | +16.4 | -37.8 | -1.50 | -34.0 | -1.64 | -29.7 | -1.43 |
| design | 10 | 480 | +27.8 | -24.4 | -0.64 | -43.8 | -1.76 | -38.9 | -1.48 |
| design | 15 | 480 | +79.7 | -4.5 | -0.09 | -23.2 | -0.75 | -18.0 | -0.58 |
| design | 20 | 480 | +115.9 | -3.0 | -0.05 | -14.6 | -0.40 | -11.5 | -0.33 |
| holdout | 1 | 441 | -18.9 | -32.9 | -3.18 | -27.5 | -3.43 | -21.7 | -2.66 |
| holdout | 3 | 441 | +7.1 | -29.4 | -1.43 | -22.5 | -1.36 | -4.0 | -0.25 |
| holdout | 5 | 441 | +26.9 | -26.3 | -1.07 | -21.7 | -0.99 | -2.8 | -0.13 |
| holdout | 10 | 438 | +86.5 | -5.9 | -0.15 | +3.3 | 0.12 | +17.7 | 0.67 |
| holdout | 15 | 436 | +119.4 | -21.6 | -0.42 | -8.5 | -0.21 | +1.4 | 0.03 |
| holdout | 20 | 428 | +175.9 | -14.3 | -0.25 | +10.1 | 0.25 | +29.8 | 0.76 |

**refined taken (NLP + ML)**

| period | h | n | raw_bps | ex_spy_bps | ex_spy_t | ex_sector_bps | ex_sector_t | resid_beta_sector_bps | resid_beta_sector_t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| design | 1 | 217 | +29.8 | +14.0 | 1.10 | +9.5 | 0.92 | +11.6 | 1.13 |
| design | 3 | 217 | +39.2 | -4.7 | -0.23 | +2.6 | 0.16 | +4.3 | 0.27 |
| design | 5 | 217 | +53.1 | -6.8 | -0.24 | +1.6 | 0.07 | -0.2 | -0.01 |
| design | 10 | 217 | +31.2 | -4.0 | -0.10 | -16.7 | -0.62 | -16.3 | -0.57 |
| design | 15 | 217 | +41.6 | -24.8 | -0.51 | -28.6 | -0.93 | -26.2 | -0.82 |
| design | 20 | 217 | +60.6 | -27.5 | -0.46 | -37.0 | -0.94 | -35.2 | -0.89 |
| holdout | 1 | 171 | -38.0 | -33.8 | -2.42 | -24.8 | -2.16 | -26.6 | -2.22 |
| holdout | 3 | 171 | +3.7 | -7.6 | -0.28 | -13.1 | -0.54 | -7.4 | -0.30 |
| holdout | 5 | 171 | +52.2 | +15.5 | 0.42 | +16.0 | 0.51 | +18.6 | 0.59 |
| holdout | 10 | 170 | +117.7 | +29.1 | 0.59 | +46.2 | 1.25 | +49.3 | 1.35 |
| holdout | 15 | 169 | +118.1 | -15.0 | -0.23 | +16.2 | 0.37 | +8.4 | 0.19 |
| holdout | 20 | 168 | +147.5 | +2.2 | 0.03 | +21.5 | 0.39 | +30.7 | 0.56 |

**base**

| period | h | n | raw_bps | ex_spy_bps | ex_spy_t | ex_sector_bps | ex_sector_t | resid_beta_sector_bps | resid_beta_sector_t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| design | 1 | 2813 | +6.0 | -0.7 | -0.20 | +0.2 | 0.07 | +0.6 | 0.22 |
| design | 3 | 2813 | +12.6 | -3.8 | -0.53 | -7.9 | -1.37 | -5.7 | -1.01 |
| design | 5 | 2813 | +18.8 | -4.4 | -0.45 | -13.0 | -1.72 | -10.9 | -1.46 |
| design | 10 | 2813 | +34.6 | -6.2 | -0.33 | -21.4 | -1.57 | -16.5 | -1.29 |
| design | 15 | 2813 | +71.7 | +10.3 | 0.39 | -11.5 | -0.62 | -4.8 | -0.28 |
| design | 20 | 2813 | +124.7 | +28.8 | 0.88 | +3.7 | 0.16 | +10.1 | 0.48 |
| holdout | 1 | 2580 | -4.8 | -15.5 | -3.22 | -14.2 | -3.53 | -10.1 | -2.48 |
| holdout | 3 | 2573 | +2.9 | -25.1 | -2.42 | -21.9 | -2.74 | -16.0 | -1.96 |
| holdout | 5 | 2570 | +18.7 | -25.8 | -1.84 | -24.8 | -2.30 | -19.1 | -1.76 |
| holdout | 10 | 2552 | +67.6 | -26.4 | -0.95 | -21.6 | -1.18 | -15.0 | -0.84 |
| holdout | 15 | 2538 | +93.8 | -40.7 | -1.26 | -23.4 | -1.01 | -17.3 | -0.74 |
| holdout | 20 | 2517 | +123.4 | -57.6 | -1.58 | -31.2 | -1.20 | -23.2 | -0.84 |

**random (matched to refined)**

| period | h | n | raw_bps | ex_spy_bps | ex_spy_t | ex_sector_bps | ex_sector_t | resid_beta_sector_bps | resid_beta_sector_t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| design | 1 | 1440 | +6.4 | +0.5 | 0.11 | -2.6 | -0.81 | -2.1 | -0.67 |
| design | 3 | 1440 | +35.0 | +19.8 | 2.19 | +8.1 | 1.09 | +10.3 | 1.44 |
| design | 5 | 1440 | +46.3 | +20.6 | 1.66 | +4.6 | 0.50 | +5.4 | 0.61 |
| design | 10 | 1440 | +74.7 | +36.1 | 1.91 | +18.7 | 1.36 | +19.9 | 1.42 |
| design | 15 | 1440 | +110.4 | +49.9 | 1.90 | +17.2 | 1.01 | +16.6 | 0.97 |
| design | 20 | 1440 | +154.2 | +69.0 | 2.40 | +21.6 | 1.07 | +18.0 | 0.87 |
| holdout | 1 | 1320 | -1.8 | -11.9 | -2.02 | -8.2 | -1.57 | -8.8 | -1.77 |
| holdout | 3 | 1316 | +12.1 | -12.3 | -1.15 | -5.2 | -0.58 | -7.1 | -0.81 |
| holdout | 5 | 1313 | +23.1 | -24.7 | -1.81 | -11.7 | -1.13 | -11.8 | -1.18 |
| holdout | 10 | 1307 | +67.4 | -16.8 | -0.66 | +2.1 | 0.11 | +2.6 | 0.15 |
| holdout | 15 | 1301 | +110.0 | -13.6 | -0.36 | +4.1 | 0.16 | -1.0 | -0.04 |
| holdout | 20 | 1291 | +167.7 | +3.8 | 0.08 | +21.4 | 0.75 | +17.1 | 0.63 |

**Selection alpha (signal minus matched random, bps; t from independent-sample SEs):**

| set | period | h | selection_alpha_bps ex_sector | selection_alpha_bps ex_spy | selection_alpha_bps raw | t ex_sector | t ex_spy | t raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| refined | design | 1 | -4.59 | -8.08 | 1.89 | -0.52 | -0.74 | 0.13 |
| refined | design | 3 | -28.67 | -38.48 | -12.24 | -1.66 | -1.83 | -0.44 |
| refined | design | 5 | -38.63 | -58.39 | -29.90 | -1.70 | -2.08 | -0.79 |
| refined | design | 10 | -62.57 | -60.49 | -46.91 | -2.20 | -1.42 | -0.63 |
| refined | design | 15 | -40.37 | -54.39 | -30.70 | -1.14 | -0.98 | -0.32 |
| refined | design | 20 | -36.27 | -72.02 | -38.23 | -0.86 | -1.08 | -0.36 |
| refined | holdout | 1 | -19.32 | -20.93 | -17.08 | -2.02 | -1.76 | -1.24 |
| refined | holdout | 3 | -17.25 | -17.14 | -4.96 | -0.92 | -0.74 | -0.20 |
| refined | holdout | 5 | -10.01 | -1.62 | 3.86 | -0.41 | -0.06 | 0.12 |
| refined | holdout | 10 | 1.14 | 10.90 | 19.08 | 0.03 | 0.23 | 0.35 |
| refined | holdout | 15 | -12.56 | -8.06 | 9.38 | -0.26 | -0.13 | 0.12 |
| refined | holdout | 20 | -11.38 | -18.00 | 8.24 | -0.23 | -0.25 | 0.09 |
| refined taken (NLP + ML) | design | 1 | 12.12 | 13.51 | 23.39 | 1.12 | 1.00 | 1.24 |
| refined taken (NLP + ML) | design | 3 | -5.47 | -24.54 | 4.19 | -0.30 | -1.11 | 0.14 |
| refined taken (NLP + ML) | design | 5 | -3.03 | -27.42 | 6.76 | -0.13 | -0.89 | 0.17 |
| refined taken (NLP + ML) | design | 10 | -35.44 | -40.10 | -43.51 | -1.16 | -0.93 | -0.56 |
| refined taken (NLP + ML) | design | 15 | -45.78 | -74.73 | -68.83 | -1.31 | -1.36 | -0.68 |
| refined taken (NLP + ML) | design | 20 | -58.65 | -96.47 | -93.56 | -1.32 | -1.46 | -0.84 |
| refined taken (NLP + ML) | holdout | 1 | -16.54 | -21.84 | -36.25 | -1.31 | -1.44 | -1.83 |
| refined taken (NLP + ML) | holdout | 3 | -7.86 | 4.63 | -8.38 | -0.30 | 0.16 | -0.25 |
| refined taken (NLP + ML) | holdout | 5 | 27.73 | 40.13 | 29.11 | 0.84 | 1.02 | 0.66 |
| refined taken (NLP + ML) | holdout | 10 | 44.07 | 45.90 | 50.30 | 1.06 | 0.82 | 0.76 |
| refined taken (NLP + ML) | holdout | 15 | 12.17 | -1.41 | 8.09 | 0.24 | -0.02 | 0.09 |
| refined taken (NLP + ML) | holdout | 20 | 0.09 | -1.56 | -20.19 | 0.00 | -0.02 | -0.17 |

**Verdict:** 0 refined holdout cells show positive excess with t ≥ 2. The significant cells are *negative* at +1 session (the dip keeps falling the next day). There is no positive idiosyncratic alpha at any horizon post-2023.

---
## 2. Feasibility of ~30% CAGR

### 2.1 Leverage, Kelly and drawdown risk (realised returns)
Kelly multiple = (μ − T-bill) / σ² applied to the 1%/R book (μ, σ from that period's daily equity). Design-stable config (pre-registered: highest minimum yearly Design Sharpe in the R1 grid) = 1.25/2.0/15d (minimum yearly Design Sharpe 0.41). It is the same cell R1 picked.

| config | period | cagr% | maxdd% | sharpe | avg_lev | mu_ann | vol_ann | excess_vs_tbill | kelly_mult | kelly_risk_pct | kelly_growth_excess |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined (ML, 5d) | design | 8.46 | -9.51 | 0.77 | 0.30 | +0.088 | 0.113 | +0.064 | +4.97 | +4.97 | 0.158 |
| refined (ML, 5d) | holdout | 0.42 | -9.13 | 0.09 | 0.26 | +0.008 | 0.087 | -0.035 | -4.60 | +0.00 | 0.000 |
| refined (ML, 5d) | full | 4.46 | -9.51 | 0.48 | 0.28 | +0.049 | 0.101 | +0.016 | +1.54 | +1.54 | 0.012 |
| refined (ML, 5d) + tbill | design | 10.17 | -8.73 | 0.91 | 0.30 | +0.103 | 0.113 | +0.079 | +6.19 | +6.19 | 0.246 |
| refined (ML, 5d) + tbill | holdout | 3.68 | -8.71 | 0.46 | 0.26 | +0.040 | 0.087 | -0.003 | -0.37 | +0.00 | 0.000 |
| refined (ML, 5d) + tbill | full | 6.96 | -8.73 | 0.72 | 0.28 | +0.073 | 0.101 | +0.039 | +3.85 | +3.85 | 0.076 |
| refined_swing_v2 | design | 16.96 | -10.93 | 1.18 | 0.51 | +0.168 | 0.141 | +0.144 | +7.21 | +7.21 | 0.519 |
| refined_swing_v2 | holdout | -2.40 | -16.68 | -0.13 | 0.54 | -0.016 | 0.128 | -0.059 | -3.62 | +0.00 | 0.000 |
| refined_swing_v2 | full | 7.24 | -16.68 | 0.58 | 0.53 | +0.080 | 0.135 | +0.047 | +2.54 | +2.54 | 0.059 |
| design-stable 1.25/2.0/15d (no ML) | design | 16.94 | -14.10 | 1.01 | 0.62 | +0.172 | 0.169 | +0.148 | +5.19 | +5.19 | 0.384 |
| design-stable 1.25/2.0/15d (no ML) | holdout | -1.34 | -17.06 | -0.02 | 0.64 | -0.003 | 0.144 | -0.046 | -2.23 | +0.00 | 0.000 |
| design-stable 1.25/2.0/15d (no ML) | full | 7.80 | -17.06 | 0.56 | 0.63 | +0.088 | 0.158 | +0.055 | +2.21 | +2.21 | 0.061 |

Risk sweep (idle cash in T-bills, margin TB3MS + 1.5%):

| config | risk_pct | lev_cap | cagr%_design | maxdd%_design | cagr%_holdout | maxdd%_holdout | sharpe_holdout | cagr%_full | maxdd%_full | calmar_full | avg_lev_full |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined (ML, 5d) | 0.5 | none | 6.41 | -4.36 | 4.14 | -4.21 | 0.95 | 5.30 | -4.36 | 1.22 | 0.14 |
| refined (ML, 5d) | 0.5 | 4.0 | 6.41 | -4.36 | 4.14 | -4.21 | 0.95 | 5.30 | -4.36 | 1.22 | 0.14 |
| refined (ML, 5d) | 1.0 | none | 10.17 | -8.73 | 3.68 | -8.71 | 0.46 | 6.96 | -8.73 | 0.80 | 0.28 |
| refined (ML, 5d) | 1.0 | 4.0 | 10.17 | -8.73 | 3.68 | -8.71 | 0.46 | 6.96 | -8.73 | 0.80 | 0.28 |
| refined (ML, 5d) | 2.0 | none | 16.69 | -17.84 | 2.02 | -17.51 | 0.20 | 9.30 | -17.84 | 0.52 | 0.56 |
| refined (ML, 5d) | 2.0 | 4.0 | 17.15 | -17.84 | 2.02 | -17.51 | 0.20 | 9.52 | -17.84 | 0.53 | 0.56 |
| refined (ML, 5d) | 3.0 | none | 21.77 | -26.24 | -0.54 | -26.64 | 0.11 | 10.34 | -26.64 | 0.39 | 0.84 |
| refined (ML, 5d) | 3.0 | 4.0 | 19.66 | -27.82 | 1.73 | -25.01 | 0.19 | 10.57 | -27.82 | 0.38 | 0.82 |
| refined (ML, 5d) | 5.0 | none | 27.20 | -41.81 | -7.85 | -43.21 | 0.03 | 8.73 | -43.21 | 0.20 | 1.40 |
| refined (ML, 5d) | 5.0 | 4.0 | 4.91 | -48.01 | -1.41 | -43.53 | 0.16 | 1.79 | -48.01 | 0.04 | 1.21 |
| refined (ML, 5d) | 8.0 | none | 22.95 | -65.16 | -22.81 | -69.12 | -0.03 | -1.95 | -69.12 | -0.03 | 2.23 |
| refined (ML, 5d) | 8.0 | 4.0 | 5.45 | -60.49 | -25.52 | -65.33 | -0.31 | -10.93 | -65.33 | -0.17 | 1.47 |
| refined_swing_v2 | 0.5 | none | 10.49 | -4.92 | 2.30 | -7.28 | 0.39 | 6.47 | -7.28 | 0.89 | 0.27 |
| refined_swing_v2 | 0.5 | 4.0 | 10.49 | -4.92 | 2.30 | -7.28 | 0.39 | 6.47 | -7.28 | 0.89 | 0.27 |
| refined_swing_v2 | 1.0 | none | 18.43 | -10.28 | -0.32 | -15.62 | 0.04 | 9.01 | -15.62 | 0.58 | 0.53 |
| refined_swing_v2 | 1.0 | 4.0 | 18.43 | -10.28 | -0.32 | -15.62 | 0.04 | 9.01 | -15.62 | 0.58 | 0.53 |
| refined_swing_v2 | 2.0 | none | 33.35 | -20.63 | -7.20 | -32.25 | -0.17 | 12.00 | -32.25 | 0.37 | 1.06 |
| refined_swing_v2 | 2.0 | 4.0 | 33.05 | -20.63 | -7.20 | -32.24 | -0.17 | 11.88 | -32.24 | 0.37 | 1.06 |
| refined_swing_v2 | 3.0 | none | 46.76 | -30.86 | -15.61 | -50.35 | -0.25 | 12.43 | -50.35 | 0.25 | 1.58 |
| refined_swing_v2 | 3.0 | 4.0 | 36.03 | -30.00 | -9.04 | -40.01 | -0.07 | 12.08 | -40.01 | 0.30 | 1.52 |
| refined_swing_v2 | 5.0 | none | 66.83 | -51.05 | -34.92 | -78.11 | -0.35 | 5.95 | -78.11 | 0.08 | 2.62 |
| refined_swing_v2 | 5.0 | 4.0 | 25.85 | -47.39 | -28.94 | -71.79 | -0.37 | -4.36 | -71.79 | -0.06 | 2.01 |
| refined_swing_v2 | 8.0 | none | 73.46 | -75.02 | -63.89 | -96.46 | -0.45 | -18.77 | -96.46 | -0.19 | 4.20 |
| refined_swing_v2 | 8.0 | 4.0 | 25.12 | -61.85 | -43.03 | -86.72 | -0.43 | -14.78 | -86.84 | -0.17 | 2.28 |
| design-stable 1.25/2.0/15d (no ML) | 0.5 | none | 10.51 | -6.99 | 2.82 | -7.54 | 0.42 | 6.75 | -7.54 | 0.89 | 0.32 |
| design-stable 1.25/2.0/15d (no ML) | 0.5 | 4.0 | 10.51 | -6.99 | 2.82 | -7.54 | 0.42 | 6.75 | -7.54 | 0.89 | 0.32 |
| design-stable 1.25/2.0/15d (no ML) | 1.0 | none | 18.18 | -13.95 | 0.52 | -16.10 | 0.11 | 9.34 | -16.10 | 0.58 | 0.63 |
| design-stable 1.25/2.0/15d (no ML) | 1.0 | 4.0 | 18.18 | -13.95 | 0.52 | -16.10 | 0.11 | 9.34 | -16.10 | 0.58 | 0.63 |
| design-stable 1.25/2.0/15d (no ML) | 2.0 | none | 31.73 | -27.48 | -6.17 | -36.83 | -0.08 | 11.92 | -36.83 | 0.32 | 1.26 |
| design-stable 1.25/2.0/15d (no ML) | 2.0 | 4.0 | 30.30 | -27.48 | -4.61 | -33.83 | -0.02 | 12.17 | -33.83 | 0.36 | 1.25 |
| design-stable 1.25/2.0/15d (no ML) | 3.0 | none | 42.61 | -39.94 | -14.87 | -56.10 | -0.16 | 11.30 | -56.10 | 0.20 | 1.88 |
| design-stable 1.25/2.0/15d (no ML) | 3.0 | 4.0 | 33.51 | -34.76 | -2.67 | -40.61 | 0.14 | 14.76 | -40.61 | 0.36 | 1.70 |
| design-stable 1.25/2.0/15d (no ML) | 5.0 | none | 54.04 | -61.72 | -35.60 | -82.51 | -0.25 | 1.27 | -82.51 | 0.02 | 3.13 |
| design-stable 1.25/2.0/15d (no ML) | 5.0 | 4.0 | 27.64 | -47.37 | -28.10 | -76.23 | -0.28 | -3.34 | -76.23 | -0.04 | 2.17 |
| design-stable 1.25/2.0/15d (no ML) | 8.0 | none | 41.18 | -84.08 | -66.81 | -97.80 | -0.34 | -29.71 | -97.80 | -0.30 | 5.01 |
| design-stable 1.25/2.0/15d (no ML) | 8.0 | 4.0 | 11.38 | -65.87 | -51.48 | -92.38 | -0.59 | -26.31 | -92.38 | -0.28 | 2.45 |

Block-bootstrap (10-day blocks, 3-year paths, 2,000 draws; 4x cap) of the realised daily returns:

| config | resampled_period | risk_pct | p_dd_gt_20 | p_dd_gt_30 | p_dd_gt_50 | median_maxdd | median_cagr | p05_cagr | p_cagr_ge_30 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| refined (ML, 5d) | holdout | 1 | 0.10 | 0.01 | 0.00 | -0.12 | 0.04 | -0.05 | 0.00 |
| refined (ML, 5d) | full | 1 | 0.09 | 0.01 | 0.00 | -0.13 | 0.07 | -0.02 | 0.00 |
| refined (ML, 5d) | holdout | 2 | 0.78 | 0.39 | 0.03 | -0.27 | 0.03 | -0.13 | 0.02 |
| refined (ML, 5d) | full | 2 | 0.76 | 0.33 | 0.02 | -0.25 | 0.10 | -0.10 | 0.08 |
| refined (ML, 5d) | holdout | 3 | 0.97 | 0.74 | 0.20 | -0.38 | 0.02 | -0.21 | 0.07 |
| refined (ML, 5d) | full | 3 | 0.98 | 0.74 | 0.17 | -0.37 | 0.11 | -0.17 | 0.18 |
| refined (ML, 5d) | holdout | 5 | 1.00 | 0.97 | 0.59 | -0.54 | 0.01 | -0.32 | 0.15 |
| refined (ML, 5d) | full | 5 | 1.00 | 0.99 | 0.70 | -0.58 | 0.01 | -0.34 | 0.16 |
| refined (ML, 5d) | holdout | 8 | 1.00 | 1.00 | 0.95 | -0.77 | -0.24 | -0.55 | 0.05 |
| refined (ML, 5d) | full | 8 | 1.00 | 1.00 | 0.93 | -0.73 | -0.11 | -0.51 | 0.15 |
| refined_swing_v2 | holdout | 1 | 0.59 | 0.19 | 0.00 | -0.22 | 0.00 | -0.12 | 0.00 |
| refined_swing_v2 | full | 1 | 0.31 | 0.04 | 0.00 | -0.17 | 0.10 | -0.04 | 0.02 |
| refined_swing_v2 | holdout | 2 | 0.99 | 0.88 | 0.37 | -0.45 | -0.06 | -0.27 | 0.02 |
| refined_swing_v2 | full | 2 | 0.95 | 0.64 | 0.11 | -0.34 | 0.13 | -0.14 | 0.19 |
| refined_swing_v2 | holdout | 3 | 1.00 | 0.98 | 0.66 | -0.57 | -0.07 | -0.36 | 0.07 |
| refined_swing_v2 | full | 3 | 1.00 | 0.94 | 0.40 | -0.47 | 0.13 | -0.23 | 0.27 |
| refined_swing_v2 | holdout | 5 | 1.00 | 1.00 | 0.96 | -0.78 | -0.25 | -0.56 | 0.04 |
| refined_swing_v2 | full | 5 | 1.00 | 1.00 | 0.86 | -0.66 | -0.02 | -0.42 | 0.17 |
| refined_swing_v2 | holdout | 8 | 1.00 | 1.00 | 1.00 | -0.90 | -0.39 | -0.71 | 0.04 |
| refined_swing_v2 | full | 8 | 1.00 | 1.00 | 0.96 | -0.78 | -0.12 | -0.57 | 0.18 |
| design-stable 1.25/2.0/15d (no ML) | holdout | 1 | 0.68 | 0.27 | 0.01 | -0.24 | 0.01 | -0.12 | 0.00 |
| design-stable 1.25/2.0/15d (no ML) | full | 1 | 0.46 | 0.10 | 0.00 | -0.19 | 0.11 | -0.05 | 0.03 |
| design-stable 1.25/2.0/15d (no ML) | holdout | 2 | 1.00 | 0.91 | 0.41 | -0.46 | -0.03 | -0.28 | 0.04 |
| design-stable 1.25/2.0/15d (no ML) | full | 2 | 0.98 | 0.76 | 0.18 | -0.38 | 0.14 | -0.16 | 0.23 |
| design-stable 1.25/2.0/15d (no ML) | holdout | 3 | 1.00 | 0.98 | 0.65 | -0.56 | 0.01 | -0.33 | 0.14 |
| design-stable 1.25/2.0/15d (no ML) | full | 3 | 1.00 | 0.96 | 0.48 | -0.49 | 0.16 | -0.23 | 0.32 |
| design-stable 1.25/2.0/15d (no ML) | holdout | 5 | 1.00 | 1.00 | 0.96 | -0.80 | -0.23 | -0.58 | 0.06 |
| design-stable 1.25/2.0/15d (no ML) | full | 5 | 1.00 | 1.00 | 0.89 | -0.67 | -0.00 | -0.43 | 0.18 |
| design-stable 1.25/2.0/15d (no ML) | holdout | 8 | 1.00 | 1.00 | 1.00 | -0.93 | -0.48 | -0.76 | 0.02 |
| design-stable 1.25/2.0/15d (no ML) | full | 8 | 1.00 | 1.00 | 0.98 | -0.83 | -0.24 | -0.65 | 0.12 |

Leverage multiplies the mean and the variance together. With Holdout excess return ≤ 0, Kelly is ≤ 0 (optimal long size zero). Even on full-period returns, which include the in-sample design years, every configuration with at least a 15% chance of 30% CAGR over 3 years carries a 64–100% chance of a > 30% drawdown and a 11–96% chance of > 50%.

### 2.2 The feasibility equation
Geometric CAGR ≈ r_f + S·σ − σ²/2 (r_f = 4%). For a target g the least-volatility solution is σ = S − √(S² − 2(g − r_f)), which needs S ≥ √(2(g − r_f)): **0.72 for 30%**, 0.57 for 20%, at full Kelly with ruinous drawdowns. Adding a drawdown budget (GBM Monte Carlo, 5 years):

| target_cagr | maxdd_cap% | confidence | min_sharpe | vol_at_min |
|---:|---:|---:|---:|---:|
| 20% | 15 | 50% | 1.25 | 13.5% |
| 20% | 15 | 80% | 1.45 | 11.5% |
| 20% | 15 | 95% | 1.65 | 10.0% |
| 20% | 25 | 50% | 0.90 | 20.0% |
| 20% | 25 | 80% | 1.05 | 16.5% |
| 20% | 25 | 95% | 1.20 | 14.2% |
| 20% | 35 | 50% | 0.75 | 25.8% |
| 20% | 35 | 80% | 0.85 | 21.6% |
| 20% | 35 | 95% | 1.00 | 17.5% |
| 30% | 15 | 50% | 1.70 | 16.1% |
| 30% | 15 | 80% | 1.95 | 13.8% |
| 30% | 15 | 95% | 2.25 | 11.9% |
| 30% | 25 | 50% | 1.25 | 22.9% |
| 30% | 25 | 80% | 1.45 | 19.2% |
| 30% | 25 | 95% | 1.65 | 16.6% |
| 30% | 35 | 50% | 1.00 | 30.7% |
| 30% | 35 | 80% | 1.15 | 25.4% |
| 30% | 35 | 95% | 1.35 | 20.9% |

Trade-level translation, using the measured trade σ_R = 1.14. Annual Sharpe ≈ (mean_R / σ_R)·√N for independent trades, which is the most generous case. Cost in R per bp of round trip = 0.0031 (median stop 3.1% of price). A negative cost ceiling means the gross edge is too small even at zero cost:

| target_cagr | maxdd_cap% | min_sharpe@80% | trades_per_year | required_net_mean_R | risk_pct_per_trade | rt_cost_ceiling_bps_at_design_gross | rt_cost_ceiling_bps_at_holdout_gross |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20% | 15 | 1.45 | 67 | 0.203 | 1.23 | -16 | -50 |
| 20% | 15 | 1.45 | 150 | 0.135 | 0.82 | +6 | -28 |
| 20% | 15 | 1.45 | 300 | 0.096 | 0.58 | +18 | -16 |
| 20% | 15 | 1.45 | 600 | 0.068 | 0.41 | +27 | -7 |
| 20% | 15 | 1.45 | 1200 | 0.048 | 0.29 | +34 | -0 |
| 20% | 25 | 1.05 | 67 | 0.147 | 1.77 | +2 | -32 |
| 20% | 25 | 1.05 | 150 | 0.098 | 1.18 | +18 | -16 |
| 20% | 25 | 1.05 | 300 | 0.069 | 0.84 | +27 | -7 |
| 20% | 25 | 1.05 | 600 | 0.049 | 0.59 | +33 | -1 |
| 20% | 25 | 1.05 | 1200 | 0.035 | 0.42 | +38 | +4 |
| 20% | 35 | 0.85 | 67 | 0.119 | 2.30 | +11 | -23 |
| 20% | 35 | 0.85 | 150 | 0.079 | 1.54 | +24 | -10 |
| 20% | 35 | 0.85 | 300 | 0.056 | 1.09 | +31 | -3 |
| 20% | 35 | 0.85 | 600 | 0.040 | 0.77 | +36 | +2 |
| 20% | 35 | 0.85 | 1200 | 0.028 | 0.54 | +40 | +6 |
| 30% | 15 | 1.95 | 67 | 0.272 | 1.48 | -38 | -72 |
| 30% | 15 | 1.95 | 150 | 0.182 | 0.99 | -9 | -43 |
| 30% | 15 | 1.95 | 300 | 0.129 | 0.70 | +8 | -26 |
| 30% | 15 | 1.95 | 600 | 0.091 | 0.49 | +20 | -14 |
| 30% | 15 | 1.95 | 1200 | 0.064 | 0.35 | +28 | -6 |
| 30% | 25 | 1.45 | 67 | 0.203 | 2.05 | -16 | -50 |
| 30% | 25 | 1.45 | 150 | 0.135 | 1.37 | +6 | -28 |
| 30% | 25 | 1.45 | 300 | 0.096 | 0.97 | +18 | -16 |
| 30% | 25 | 1.45 | 600 | 0.068 | 0.69 | +27 | -7 |
| 30% | 25 | 1.45 | 1200 | 0.048 | 0.48 | +34 | -0 |
| 30% | 35 | 1.15 | 67 | 0.161 | 2.72 | -2 | -36 |
| 30% | 35 | 1.15 | 150 | 0.107 | 1.82 | +15 | -19 |
| 30% | 35 | 1.15 | 300 | 0.076 | 1.28 | +25 | -9 |
| 30% | 35 | 1.15 | 600 | 0.054 | 0.91 | +32 | -2 |
| 30% | 35 | 1.15 | 1200 | 0.038 | 0.64 | +37 | +3 |

**What the architecture measures:**
- Holdout: 60 trades/yr, net mean +0.015 R (gross +0.047), trade Sharpe 0.014 → annual ≈ 0.11.
- Design (in-sample): 72 trades/yr, +0.122 R → ≈ 0.86.
- **Neither satisfies a 30% row.** For the 30% target, the holdout gross edge per trade is below the required net edge at every N ≤ 600, even at zero cost. Raising leverage on a Sharpe-< 1 or zero-alpha stream raises σ, so the −σ²/2 drag term grows faster than S·σ, and drawdown probability rises without CAGR following.

### 2.3 Path A: capital efficiency and overlays
Alpha / beta: daily OLS of the account on SPY, Newey-West (5) t. The 20 bps column re-labels Sleeve 1 at 10 bps per side.

| stack | period | cagr% | maxdd% | sharpe | calmar | alpha_ann% | alpha_t | beta | r2 | s2_trades | cagr%_20bps | sharpe_20bps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SPY buy & hold | design | 9.87 | -24.51 | 0.62 | 0.40 | +0.00 |  | 1.00 | 1.00 | 0 |  |  |
| SPY buy & hold | holdout | 19.47 | -18.71 | 1.26 | 1.04 | +0.00 |  | 1.00 | 1.00 | 0 |  |  |
| SPY buy & hold | full | 14.28 | -24.51 | 0.90 | 0.58 | +0.00 |  | 1.00 | 1.00 | 0 |  |  |
| Sleeve 1 refined, idle cash 0% | design | 8.46 | -9.51 | 0.77 | 0.89 | +5.79 | 1.00 | 0.26 | 0.16 | 0 |  |  |
| Sleeve 1 refined, idle cash 0% | holdout | 0.42 | -9.13 | 0.09 | 0.05 | -2.18 | -0.43 | 0.16 | 0.07 | 0 |  |  |
| Sleeve 1 refined, idle cash 0% | full | 4.46 | -9.51 | 0.48 | 0.47 | +1.65 | 0.43 | 0.22 | 0.12 | 0 |  |  |
| Sleeve 1 + T-bill sweep | design | 10.17 | -8.73 | 0.91 | 1.17 | +7.36 | 1.27 | 0.26 | 0.16 | 0 | 7.72 | 0.71 |
| Sleeve 1 + T-bill sweep | holdout | 3.68 | -8.71 | 0.46 | 0.42 | +1.02 | 0.20 | 0.16 | 0.07 | 0 | 1.70 | 0.24 |
| Sleeve 1 + T-bill sweep | full | 6.96 | -8.73 | 0.72 | 0.80 | +4.01 | 1.04 | 0.22 | 0.12 | 0 | 4.75 | 0.51 |
| Sleeve 1 + SPY core (rotate out on signals) | design | 7.91 | -33.45 | 0.49 | 0.24 | -1.42 | -0.28 | 1.00 | 0.80 | 0 |  |  |
| Sleeve 1 + SPY core (rotate out on signals) | holdout | 15.74 | -18.61 | 0.97 | 0.85 | -2.00 | -0.42 | 0.95 | 0.76 | 0 |  |  |
| Sleeve 1 + SPY core (rotate out on signals) | full | 11.50 | -33.45 | 0.69 | 0.34 | -1.85 | -0.53 | 0.98 | 0.78 | 0 |  |  |
| 100% SPY + Sleeve 1 overlay (margin TB3MS+1.5%) | design | 16.60 | -30.31 | 0.75 | 0.55 | +4.42 | 0.77 | 1.25 | 0.82 | 0 | 14.01 | 0.66 |
| 100% SPY + Sleeve 1 overlay (margin TB3MS+1.5%) | holdout | 17.72 | -22.48 | 0.94 | 0.79 | -3.70 | -0.72 | 1.16 | 0.81 | 0 | 15.48 | 0.84 |
| 100% SPY + Sleeve 1 overlay (margin TB3MS+1.5%) | full | 16.98 | -30.31 | 0.82 | 0.56 | +0.21 | 0.05 | 1.21 | 0.82 | 0 | 14.56 | 0.73 |
| Dual sleeve (S1 + S2 vix50) + T-bill | design | 10.17 | -8.73 | 0.91 | 1.17 | +7.36 | 1.27 | 0.26 | 0.16 | 0 |  |  |
| Dual sleeve (S1 + S2 vix50) + T-bill | holdout | 6.21 | -8.71 | 0.71 | 0.71 | +2.58 | 0.50 | 0.20 | 0.12 | 12 |  |  |
| Dual sleeve (S1 + S2 vix50) + T-bill | full | 8.22 | -8.73 | 0.82 | 0.94 | +4.91 | 1.26 | 0.24 | 0.14 | 12 |  |  |
| Dual sleeve (S1 + S2 vix35) + T-bill | design | 6.94 | -18.40 | 0.57 | 0.38 | +2.61 | 0.43 | 0.43 | 0.32 | 26 |  |  |
| Dual sleeve (S1 + S2 vix35) + T-bill | holdout | 6.97 | -8.71 | 0.77 | 0.80 | +2.79 | 0.55 | 0.23 | 0.14 | 18 |  |  |
| Dual sleeve (S1 + S2 vix35) + T-bill | full | 6.95 | -18.40 | 0.64 | 0.38 | +2.15 | 0.53 | 0.35 | 0.24 | 44 |  |  |
| 100% SPY + dual-sleeve (vix50) overlay | design | 16.60 | -30.31 | 0.75 | 0.55 | +4.42 | 0.77 | 1.25 | 0.82 | 0 |  |  |
| 100% SPY + dual-sleeve (vix50) overlay | holdout | 20.34 | -22.48 | 1.03 | 0.90 | -2.24 | -0.44 | 1.20 | 0.82 | 12 |  |  |
| 100% SPY + dual-sleeve (vix50) overlay | full | 18.23 | -30.31 | 0.86 | 0.60 | +1.06 | 0.27 | 1.23 | 0.82 | 12 |  |  |

Calendar 2022 (SPY's −24.5% drawdown year):

| stack | maxdd_2022% | ret_2022% |
|---|---:|---:|
| SPY buy & hold | -24.5 | -18.2 |
| Sleeve 1 refined, idle cash 0% | -8.8 | +4.3 |
| Sleeve 1 + T-bill sweep | -8.7 | +5.8 |
| Sleeve 1 + SPY core (rotate out on signals) | -33.5 | -18.7 |
| 100% SPY + Sleeve 1 overlay (margin TB3MS+1.5%) | -30.3 | -16.6 |
| Dual sleeve (S1 + S2 vix50) + T-bill | -8.7 | +5.8 |
| Dual sleeve (S1 + S2 vix35) + T-bill | -18.4 | -6.6 |
| 100% SPY + dual-sleeve (vix50) overlay | -30.3 | -16.6 |

- **Passive beta vs true alpha:** every stack above ~11% CAGR has beta ≥ 0.95 and alpha t near zero; the return is SPY's.
- **Tactical alpha:** it shows up only in the low-beta T-bill stacks, and even there alpha t is ≤ 1.26.
- **Sleeve 2's contribution** (12 Holdout trades, all on two VIX ≥ 50 episodes, every one a target hit) lifts Holdout CAGR from 3.7% to 6.2%. The VIX ≥ 35 sensitivity tier shows the cost of loosening the rule: 2022 stop-outs and a -18% Design MaxDD.

### 2.4 Path B: other signal paradigms on the cached data
Pre-registered specifications, no parameter search. Design gate: alpha / lift t ≥ 2 on Design before the single Holdout check. Holdout values for specs that fail the gate are shown for diagnosis only.

**B1 strength continuation (long the z ≥ +2 crosses, SL 1.25 / TP 2.0 / 10d):**

| spec | n_design | mean_R_design | t_design | random_R_design | lift_R_design | n_holdout | mean_R_holdout | t_holdout | random_R_holdout | lift_R_holdout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 strength continuation (all z>=+2 crosses) | 2871 | +0.013 | 0.26 | +0.054 | -0.041 | 2442 | +0.042 | 0.82 | +0.096 | -0.054 |
| B1b + SPY above 200d SMA | 1991 | +0.022 | 0.39 | +0.060 | -0.038 | 2269 | +0.041 | 0.79 | +0.094 | -0.054 |

| period | h | n | raw_bps | ex_spy_bps | ex_spy_t | ex_sector_bps | ex_sector_t |
|---|---:|---:|---:|---:|---:|---:|---:|
| design | 1 | 2871 | 6.55 | 1.98 | 0.51 | 1.93 | 0.66 |
| design | 3 | 2871 | 16.12 | 4.74 | 0.60 | 2.10 | 0.35 |
| design | 5 | 2871 | 31.32 | 12.35 | 1.11 | 5.70 | 0.70 |
| design | 10 | 2871 | 29.01 | 5.54 | 0.26 | -0.89 | -0.07 |
| design | 15 | 2871 | 69.90 | 14.19 | 0.48 | 10.93 | 0.67 |
| design | 20 | 2871 | 118.07 | 26.36 | 0.76 | 14.20 | 0.70 |
| holdout | 1 | 2442 | -2.22 | -7.29 | -1.40 | -2.16 | -0.45 |
| holdout | 3 | 2439 | 22.14 | 1.70 | 0.17 | 5.76 | 0.67 |
| holdout | 5 | 2437 | 40.38 | 3.72 | 0.27 | 7.00 | 0.59 |
| holdout | 10 | 2412 | 77.47 | -3.72 | -0.18 | -1.48 | -0.08 |
| holdout | 15 | 2395 | 144.46 | 8.32 | 0.27 | 5.62 | 0.24 |
| holdout | 20 | 2381 | 184.60 | 7.76 | 0.21 | 0.48 | 0.02 |

**B2 12-1 cross-sectional momentum (top 10 of 85, monthly, 5 bps/side on turnover).** Survivorship-biased universe; the equal-weight universe is the fair benchmark:

| period | cagr% | maxdd% | sharpe | ew_universe_cagr% | spy_cagr% | excess_vs_EW_monthly% | t_vs_EW | excess_vs_SPY_monthly% | t_vs_SPY |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| design | 16.66 | -18.68 | 0.73 | 15.47 | 9.97 | 0.18 | 0.29 | 0.57 | 0.89 |
| holdout | 39.29 | -27.70 | 1.16 | 21.16 | 19.19 | 1.69 | 1.02 | 1.79 | 1.18 |
| full | 27.11 | -27.70 | 0.96 | 18.17 | 14.34 | 0.91 | 1.06 | 1.17 | 1.45 |

**B3 gap drift / PEAD proxy (1D: open ≥ 1.5 ATR above the prior close, close > open, volume ≥ 2× the 20d median; buy the next open, fixed horizon):**

| set | period | h | n | raw_bps | raw_t | ex_spy_bps | ex_spy_t | ex_sector_bps | ex_sector_t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gap events | design | 5 | 97 | +79 | 1.57 | +41 | 1.06 | +48 | 1.40 |
| random days | design | 5 | 380 | +44 | 1.34 | +27 | 1.24 | +36 | 1.95 |
| gap events | design | 10 | 97 | +105 | 1.55 | +52 | 1.13 | +33 | 1.00 |
| random days | design | 10 | 379 | +44 | 0.98 | -11 | -0.45 | -11 | -0.54 |
| gap events | design | 20 | 97 | +206 | 1.97 | +108 | 1.89 | +76 | 1.58 |
| random days | design | 20 | 382 | +170 | 2.83 | +53 | 1.59 | +42 | 1.77 |
| gap events | holdout | 5 | 140 | +101 | 1.70 | +34 | 0.64 | +56 | 1.18 |
| random days | holdout | 5 | 358 | +51 | 1.40 | +20 | 0.74 | +15 | 0.71 |
| gap events | holdout | 10 | 138 | +223 | 1.79 | +124 | 1.17 | +94 | 1.05 |
| random days | holdout | 10 | 353 | +71 | 1.85 | -25 | -0.72 | -11 | -0.34 |
| gap events | holdout | 20 | 137 | +395 | 3.00 | +203 | 1.98 | +171 | 2.00 |
| random days | holdout | 20 | 347 | +212 | 3.19 | +40 | 0.86 | +26 | 0.71 |

**B4 positive non-vetoed news on refined dips** (Phase 2 scores are cached only for the 921 refined candidates, so PEAD on momentum events cannot be scored offline):

| subset | n_design | mean_R_design | t_design | lift_R_design | n_holdout | mean_R_holdout | t_holdout | lift_R_holdout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| positive non-vetoed news | 42 | +0.031 | 0.16 | +0.029 | 43 | +0.025 | 0.16 | -0.120 |
| rest of non-vetoed dips | 404 | +0.065 | 0.83 | +0.038 | 343 | +0.016 | 0.24 | -0.069 |

**B5 mean-reversion + momentum blend** (50/50 after matching volatility on Design only):

| period | corr_MR_MOM | sharpe_MR | sharpe_MOM | sharpe_blend | blend_cagr% |
|---|---:|---:|---:|---:|---:|
| design | 0.30 | 0.77 | 0.73 | 0.93 | 8.45 |
| holdout | 0.14 | 0.09 | 1.16 | 0.99 | 8.99 |
| full | 0.21 | 0.48 | 0.96 | 0.96 | 8.71 |

**Turnover / cadence: refined (NLP-passed) candidates with shorter holds:**

| hold_sessions | rt_cost_bps | gross_bps_design | net_mean_R_design | n_design | gross_bps_holdout | net_mean_R_holdout | n_holdout |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | +9.7 | +0.002 | 446 | -10.7 | -0.052 | 386 |
| 1 | 20 | +9.7 | -0.030 | 446 | -10.7 | -0.084 | 386 |
| 1 | 30 | +9.7 | -0.061 | 446 | -10.7 | -0.116 | 386 |
| 2 | 10 | +11.9 | +0.008 | 446 | -9.4 | -0.031 | 386 |
| 2 | 20 | +11.9 | -0.023 | 446 | -9.4 | -0.063 | 386 |
| 2 | 30 | +11.9 | -0.054 | 446 | -9.4 | -0.095 | 386 |
| 3 | 10 | +31.9 | +0.054 | 446 | -0.7 | +0.001 | 386 |
| 3 | 20 | +31.9 | +0.023 | 446 | -0.7 | -0.031 | 386 |
| 3 | 30 | +31.9 | -0.009 | 446 | -0.7 | -0.063 | 386 |
| 5 | 10 | +35.8 | +0.062 | 446 | +6.2 | +0.017 | 386 |
| 5 | 20 | +35.8 | +0.031 | 446 | +6.2 | -0.015 | 386 |
| 5 | 30 | +35.8 | -0.001 | 446 | +6.2 | -0.047 | 386 |

**Local data inventory** (`data/cache`):

| tf | symbols | first_min | first_max | last | rows_median |
|---|---:|---|---|---|---:|
| 1D | 98 | 2018-10-29 | 2018-10-31 | 2026-10-30 | 2012 |
| 1H | 98 | 2020-07-28 | 2020-07-28 | 2026-10-30 | 10964 |

Path B verdict:
- Nothing clears the Design gate.
- Strength continuation has no lift.
- Momentum's Design excess over equal-weight is t = 0.29; its Holdout CAGR (39%) is mostly mega-cap beta in a survivor universe.
- The gap-drift proxy is the only spec with the same positive sign and t ≈ 2 in both periods, which makes it a research lead, not a deployable edge.
- Cadence: 1–2 day holds have ~±10 bps gross edge per trade, which 10–20 bps costs erase.
- Data: only 1H (from 2020-07) and 1D (from 2018-10) bars exist locally. Nothing finer, and nothing earlier for 1H.

### 2.5 Path C: universe breadth
Measured inputs:
- Average pairwise daily correlation of the 85 names: 0.24 (-0.005 after removing the equal-weight market).
- Average hold: 4.5 sessions.
- Candidates: 1.86 per stock-year.
- Ranking IC of the stretch (−z) vs 5-day sector-excess return: +0.079 on Design (t 1.74) and +0.064 on Holdout (t 1.35). Positive but not significant.

Projection: Sharpe ≈ s_trade·√N_eff, N_eff = N / (1 + (k − 1)ρ), k = concurrent positions. Long-only uses ρ = raw correlation; sector-hedged uses the ex-market ρ and the measured per-trade sector-excess Sharpe (5-day).

| period_inputs | universe | trades_per_year | avg_concurrent | trade_sharpe_long | N_eff_long | annual_sharpe_long | trade_sharpe_sector_hedged | N_eff_hedged | annual_sharpe_hedged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| design | 85 | 72 | 1.3 | +0.102 | 67 | 0.83 | -0.104 | 72 | -0.89 |
| design | 300 | 255 | 4.6 | +0.102 | 136 | 1.19 | -0.104 | 255 | -1.67 |
| design | 500 | 425 | 7.7 | +0.102 | 163 | 1.30 | -0.104 | 425 | -2.15 |
| holdout | 85 | 60 | 1.1 | +0.014 | 59 | 0.11 | -0.058 | 60 | -0.45 |
| holdout | 300 | 213 | 3.8 | +0.014 | 126 | 0.15 | -0.058 | 213 | -0.85 |
| holdout | 500 | 356 | 6.4 | +0.014 | 154 | 0.17 | -0.058 | 356 | -1.10 |

Score quintiles (5 = deepest stretch), 5-day barriers, matched-random lift:

| period | stretch_quintile(5=deepest) | n | mean_R | t | lift_R |
|---|---:|---:|---:|---:|---:|
| design | 1 | 96 | +0.092 | 0.75 | +0.065 |
| design | 2 | 96 | -0.211 | -1.89 | -0.232 |
| design | 3 | 96 | -0.037 | -0.28 | -0.055 |
| design | 4 | 96 | +0.205 | 1.60 | +0.200 |
| design | 5 | 96 | +0.167 | 1.40 | +0.120 |
| holdout | 1 | 89 | -0.095 | -0.82 | -0.152 |
| holdout | 2 | 88 | +0.072 | 0.54 | +0.001 |
| holdout | 3 | 88 | -0.055 | -0.49 | -0.133 |
| holdout | 4 | 88 | +0.023 | 0.19 | -0.052 |
| holdout | 5 | 88 | +0.076 | 0.65 | +0.020 |

Path C verdict:
- Breadth multiplies whatever per-trade edge exists.
- With Holdout inputs, a 500-name long-only version projects to Sharpe ≈ 0.17. The sector-hedged version is negative, because the selected stocks underperform their sectors.
- Top-decile selection only helps with a real IC, and the quintile table is non-monotonic.
- Expansion needs survivorship-free constituents, 1H and 1D bars for 300–500 names (online Alpaca, not in this cache), and news coverage. At the measured 1.86 candidates per stock-year, a Gemini-scored Phase 2 layer would score about 931 candidates a year for 500 names.
- **None of that is worth paying for until a signal shows a significant hedged IC on longer history.**

---
## Method notes and caveats
- Design (2021-01-04 → 2023-12-29) drove every rule here. Holdout numbers are diagnostic. The brief itself quoted Holdout findings, so the Holdout is not untouched.
- **Survivorship:** the universe is 85 of today's large caps. Random-entry drift and momentum returns are inflated by it; lift vs matched random partly cancels it.
- **Independence:** the trade-level Sharpe translations assume independent trades, which is optimistic. The simulator's daily-equity Sharpe is the realised figure.
- The Sleeve 2 events were generated by `main.py --profile capitulation_etf` (outputs kept in `outputs/research/cagr30/`) and mapped onto the 1H clock: entry at the session's first bar, exit at the exit session's last bar.
- Reproduce with `python research/cagr30_diagnostic.py` (about 4 minutes; tables in `outputs/research/cagr30/`).
