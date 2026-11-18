# refined (Before) vs refined_swing_v2 (After)

## strategy only (idle cash 0%, no leverage cap)

### Design

| Metric | Before (refined) | After (swing v2) |
|---|---:|---:|
| Total R | +26.53 | +51.37 |
| PnL $ | +27,383 | +60,830 |
| Return % | +27.38 | +60.83 |
| CAGR % | +8.46 | +16.96 |
| MaxDD % | -9.51 | -10.93 |
| MaxDD R (~$/1000) | -11.4 | -17.2 |
| Return/MaxDD | +2.88 | +5.56 |
| Calmar | +0.89 | +1.55 |
| Sharpe | +0.77 | +1.18 |
| Sortino | +1.16 | +1.79 |
| Trades | 217 | 244 |
| Win % | 49.3 | 48.8 |
| Payoff | 1.28 | 1.44 |
| PF ($) | 1.25 | 1.37 |
| Avg hold (sessions) | 4.50 | 6.27 |
| Avg lev | 0.30x | 0.51x |
| % hours flat | 38.1 | 19.8 |
| Long R / Short R | +26.53 / n.a. (long-only) | +51.37 / n.a. (long-only) |
| lift_R vs random | +0.033 | +0.106 |
| SPY B&H % | +32.41 | +31.43 |
| Excess vs SPY % | -5.03 | +29.40 |
| 20 bps RT: R | +19.81 | +43.63 |
| 20 bps RT: PnL $ | +19,124 | +48,909 |
| 20 bps RT: Sharpe | +0.57 | +1.00 |

### Holdout

| Metric | Before (refined) | After (swing v2) |
|---|---:|---:|
| Total R | +2.51 | -3.23 |
| PnL $ | +1,187 | -6,627 |
| Return % | +1.19 | -6.63 |
| CAGR % | +0.42 | -2.40 |
| MaxDD % | -9.13 | -16.68 |
| MaxDD R (~$/1000) | -10.1 | -18.7 |
| Return/MaxDD | +0.13 | -0.40 |
| Calmar | +0.05 | -0.14 |
| Sharpe | +0.09 | -0.13 |
| Sortino | +0.14 | -0.18 |
| Trades | 171 | 217 |
| Win % | 50.3 | 41.5 |
| Payoff | 1.01 | 1.35 |
| PF ($) | 1.02 | 0.96 |
| Avg hold (sessions) | 4.59 | 6.75 |
| Avg lev | 0.26x | 0.54x |
| % hours flat | 45.6 | 14.8 |
| Long R / Short R | +2.51 / n.a. (long-only) | -3.23 / n.a. (long-only) |
| lift_R vs random | -0.118 | -0.199 |
| SPY B&H % | +65.29 | +65.29 |
| Excess vs SPY % | -64.11 | -71.92 |
| 20 bps RT: R | -2.94 | -10.25 |
| 20 bps RT: PnL $ | -4,178 | -12,965 |
| 20 bps RT: Sharpe | -0.13 | -0.32 |

### Full

| Metric | Before (refined) | After (swing v2) |
|---|---:|---:|
| Total R | +29.04 | +48.14 |
| PnL $ | +28,895 | +50,177 |
| Return % | +28.90 | +50.18 |
| CAGR % | +4.46 | +7.24 |
| MaxDD % | -9.51 | -16.68 |
| MaxDD R (~$/1000) | -12.9 | -30.1 |
| Return/MaxDD | +3.04 | +3.01 |
| Calmar | +0.47 | +0.43 |
| Sharpe | +0.48 | +0.58 |
| Sortino | +0.72 | +0.85 |
| Trades | 388 | 461 |
| Win % | 49.7 | 45.3 |
| Payoff | 1.15 | 1.36 |
| PF ($) | 1.14 | 1.13 |
| Avg hold (sessions) | 4.54 | 6.49 |
| Avg lev | 0.28x | 0.53x |
| % hours flat | 41.7 | 17.4 |
| Long R / Short R | +29.04 / n.a. (long-only) | +48.14 / n.a. (long-only) |
| lift_R vs random | -0.033 | -0.038 |
| SPY B&H % | +117.40 | +117.40 |
| Excess vs SPY % | -88.50 | -67.22 |
| 20 bps RT: R | +16.87 | +33.37 |
| 20 bps RT: PnL $ | +14,146 | +29,606 |
| 20 bps RT: Sharpe | +0.27 | +0.40 |

## deployable (T-bill sweep on idle cash, 2x gross cap)

### Design

| Metric | Before (refined) | After (swing v2) |
|---|---:|---:|
| Total R | +27.15 | +50.73 |
| PnL $ | +34,338 | +66,021 |
| Return % | +34.34 | +66.02 |
| CAGR % | +10.41 | +18.19 |
| MaxDD % | -8.73 | -10.28 |
| MaxDD R (~$/1000) | -10.9 | -16.5 |
| Return/MaxDD | +3.94 | +6.42 |
| Calmar | +1.19 | +1.77 |
| Sharpe | +0.93 | +1.26 |
| Sortino | +1.41 | +1.91 |
| Trades | 217 | 244 |
| Win % | 49.3 | 48.8 |
| Payoff | 1.29 | 1.44 |
| PF ($) | 1.26 | 1.37 |
| Avg hold (sessions) | 4.50 | 6.27 |
| Avg lev | 0.30x | 0.51x |
| % hours flat | 38.1 | 19.8 |
| Long R / Short R | +27.15 / n.a. (long-only) | +50.73 / n.a. (long-only) |
| lift_R vs random | +0.033 | +0.106 |
| SPY B&H % | +32.41 | +31.43 |
| Excess vs SPY % | +1.93 | +34.59 |
| 20 bps RT: R | +20.46 | +42.99 |
| 20 bps RT: PnL $ | +25,662 | +53,731 |
| 20 bps RT: Sharpe | +0.73 | +1.08 |

### Holdout

| Metric | Before (refined) | After (swing v2) |
|---|---:|---:|
| Total R | +2.51 | -3.16 |
| PnL $ | +10,739 | -844 |
| Return % | +10.74 | -0.84 |
| CAGR % | +3.68 | -0.30 |
| MaxDD % | -8.71 | -15.62 |
| MaxDD R (~$/1000) | -10.5 | -18.3 |
| Return/MaxDD | +1.23 | -0.05 |
| Calmar | +0.42 | -0.02 |
| Sharpe | +0.46 | +0.04 |
| Sortino | +0.69 | +0.06 |
| Trades | 171 | 217 |
| Win % | 50.3 | 41.5 |
| Payoff | 1.00 | 1.35 |
| PF ($) | 1.01 | 0.96 |
| Avg hold (sessions) | 4.59 | 6.75 |
| Avg lev | 0.26x | 0.54x |
| % hours flat | 45.6 | 14.8 |
| Long R / Short R | +2.51 / n.a. (long-only) | -3.16 / n.a. (long-only) |
| lift_R vs random | -0.118 | -0.199 |
| SPY B&H % | +65.29 | +65.29 |
| Excess vs SPY % | -54.55 | -66.14 |
| 20 bps RT: R | -2.94 | -10.18 |
| 20 bps RT: PnL $ | +4,867 | -7,571 |
| 20 bps RT: Sharpe | +0.24 | -0.15 |

### Full

| Metric | Before (refined) | After (swing v2) |
|---|---:|---:|
| Total R | +29.66 | +47.56 |
| PnL $ | +48,850 | +64,272 |
| Return % | +48.85 | +64.27 |
| CAGR % | +7.08 | +8.91 |
| MaxDD % | -8.73 | -15.62 |
| MaxDD R (~$/1000) | -14.1 | -30.4 |
| Return/MaxDD | +5.60 | +4.11 |
| Calmar | +0.81 | +0.57 |
| Sharpe | +0.73 | +0.70 |
| Sortino | +1.10 | +1.02 |
| Trades | 388 | 461 |
| Win % | 49.7 | 45.3 |
| Payoff | 1.15 | 1.35 |
| PF ($) | 1.14 | 1.12 |
| Avg hold (sessions) | 4.54 | 6.49 |
| Avg lev | 0.28x | 0.53x |
| % hours flat | 41.7 | 17.4 |
| Long R / Short R | +29.66 / n.a. (long-only) | +47.56 / n.a. (long-only) |
| lift_R vs random | -0.033 | -0.038 |
| SPY B&H % | +117.40 | +117.40 |
| Excess vs SPY % | -68.55 | -53.12 |
| 20 bps RT: R | +17.51 | +32.82 |
| 20 bps RT: PnL $ | +31,853 | +41,790 |
| 20 bps RT: Sharpe | +0.52 | +0.51 |

## Promotion gate (strategy only, holdout)

| Criterion | Before | After | Strictly better? |
|---|---:|---:|:---:|
| Holdout PnL | 1,187.38 | -6,627.04 | NO |
| Holdout PF | 1.02 | 0.96 | NO |
| Holdout Sharpe | 0.09 | -0.13 | NO |
| Holdout Calmar | 0.05 | -0.14 | NO |
| Holdout PnL at 20 bps RT | -4,178.20 | -12,965.30 | NO |

**Verdict: DO NOT PROMOTE - ACTIVE_PROFILE stays refined**
