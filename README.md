# Triton Mean-Reversion (Project Trident)

**A transparent, step-by-step backtesting and research system for testing whether buying sudden stock dips actually beats random chance.**

Most trading bots only show cherry-picked backtests that look great on paper. This project tests a classic stock-trading idea—**mean reversion**—and puts it through strict real-world checks: realistic trading fees, an AI news filter that blocks fundamentally broken companies, machine learning that never peeks into the future, and a side-by-side comparison against random trades.

> **Disclaimer:** This repository is a **research and historical simulation (backtesting) framework**, not financial advice or a live trading bot. In fact, its built-in out-of-sample tests show that the core dip-buying signal struggles to beat random entries in 2024–2026—see [What the Research Found](#what-the-research-found) below.

---

## What Does the Algorithm Do? (In Plain English)

Imagine a stock and its industry group are walking together on a leash:
- Normally, when semiconductor stocks (`SMH`) move up or down, `NVDA` moves roughly in step with them.
- Sometimes, one stock suddenly drops much harder than the rest of its sector—stretching the "rubber band."
- **Mean reversion** bets that if there is no permanent bad news behind the drop, that stretched rubber band will snap back toward normal over the next few days.

The algorithm runs in **3 main phases** (plus a trade simulator):

### Phase 1: The Dip Scanner (`features/divergence_scanner.py`)
- Scans hourly price bars for **85 large US stocks across 12 sectors** (Tech, Semiconductors, Financials, Healthcare, Energy, etc.).
- Subtracts the stock's sector movement so it only flags **stock-specific drops**, not whole-market selloffs.
- Checks that the drop is unusually large (beyond 2 standard deviations, capped at 4), that the stock isn't too sleepy or too wild, and that it tends to snap back reasonably quickly.

### Phase 2: The AI News Check (`features/nlp_catalyst_stub.py`)
- Before taking a trade, the system pulls news headlines published **strictly before** the trade entry time.
- It hides dates/tickers where needed and asks **Google Gemini** (`gemini-3.8-flash` / `gemini-2.5-flash`) to classify why the stock moved:
  - **Temporary overreaction / noise?** → Allow the trade.
  - **Real trouble?** (earnings guidance cut, SEC/DOJ probe, fraud, solvency risk, major contract loss) → **Veto (skip) the trade.**

### Phase 3: Machine Learning Filter & Sizing (`models/ml_pipeline_stub.py`)
- Uses a regularized machine learning model (`ridge_logistic` by default) trained strictly on **past** trades to score each new setup.
- Drops the weakest ~35% of setups (`ml_confirmed = False`) and gently scales trade size between **0.75x and 1.25x** normal risk depending on conviction.
- **No peeking at the future:** Earlier years (2021–2023) use purged & embargoed cross-validation; later years (2024–2026) use walk-forward retraining that only sees completed past trades.

### Exit Rules: The "Triple Barrier" (`backtest/triple_barrier_engine.py`)
Once a trade opens (always at the **next** bar's open—never at the signal price), it closes on **whichever of these three things happens first**:
1. **Take Profit (TP):** Price bounces up by `+2.0 x ATR` *(ATR = the stock's typical daily price swing)*.
2. **Stop Loss (SL):** Price keeps falling by `-1.25 x ATR` to cap losses.
3. **Time Limit (Vertical Barrier):** If neither target nor stop is hit within **5 trading days**, exit automatically.

*(Other built-in strategies/profiles can also be tested, such as `refined_swing_v2` for 15-day holds, `capitulation_etf` for buying broad market VIX panic spikes, and `gap_pead` / `panic_hammer` / `confluence_v1` for daily chart patterns.)*

---

## How to Set Up and Run a Backtest

### 1. Install Python Packages
Requires **Python 3.10+** (creating a virtual environment first is recommended):

```bash
python -m venv venv
# Windows: venv\Scripts\activate   |   Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Set Up Data / API Keys (`.env`)
Historical stock price bars (`data/cache/*.parquet`) are too large for GitHub and are excluded by `.gitignore`. On a fresh clone, you need **free Alpaca API keys** for your first run so the script can download and cache the price history locally.

Create a file named `.env` in the project folder:

```env
ALPACA_API_KEY=your_alpaca_key_here
ALPACA_SECRET_KEY=your_alpaca_secret_here

# Optional: news & Gemini scores for the default 2021-2026 run are already cached in data/cache/.
# Only needed if you scan new dates/symbols with AI news scoring enabled:
GEMINI_API_KEY=your_gemini_key_here

# Optional: only needed for pre-2016 daily history or fundamental solvency checks in capitulation_stock:
FMP_API_KEY=your_fmp_key_here
FRED_KEY=your_fred_key_here
```

> **Note:** Pre-cached news headlines (`news_candidates.parquet`), Gemini catalyst scores (`gemini_catalyst_scores.parquet`), and VIX history (`vix_daily.parquet`) for the default 2021–2026 universe are already included in `data/cache/`.

### 3. Run the Backtest

**First run (downloads and caches price bars from Alpaca, then runs the full backtest):**
```bash
python main.py
```

**Fast offline re-runs (uses your local cache; no internet or API calls needed):**
```bash
python main.py --offline
```

**Useful Variations:**
```bash
# Quick test on just 2 stocks
python main.py --symbols NVDA AMD

# Pure price signals only (disable AI news filter and ML)
python main.py --offline --no-llm --no-ml

# Earn 3-month T-bill interest on idle cash instead of leaving cash at 0%
python main.py --offline --idle tbill

# Test a different strategy profile (e.g., 15-day swing or VIX >= 50 market panic ETFs)
python main.py --offline --profile refined_swing_v2
python main.py --offline --profile capitulation_etf

# Run v4 (L1 crowding-capped long book + R2 / V1 regime overlay) — research / paper only
python main.py --offline --profile trident_v4_l1_r2 --start 2019-01-02 --friction realistic
python main.py --offline --profile trident_v4_l1_v1 --start 2019-01-02 --friction base
python main.py --offline --profile trident_v4_l1_lo --start 2019-01-02 --friction adverse

# Run the full leakage & parity safety test suite
python -m pytest -m "not slow"
```

Run `python main.py --help` to see all available flags.

### Running on QuantConnect Cloud
Want to run the default `refined` strategy inside QuantConnect's Web IDE? See **[quantconnect/README.md](quantconnect/README.md)** for the ready-to-upload `QCAlgorithm` (`quantconnect/main.py`), fast incremental scanner (`quantconnect/fast_scanner.py`), and ObjectStore Gemini export (`quantconnect/trident_gemini_scores.json`).

---

## How to Read the Backtest Output

When `main.py` finishes, it prints several tables in your terminal and saves detailed files in `outputs/signals/`. Here is what each section means in plain English.

### 1. The `FUNNEL` Line
Shows how raw setups get filtered down into actual simulated trades:

```text
FUNNEL  symbols_scanned=85 | candidates=921 | base_taken=628 | nlp_vetoed=62 | ml_rejected=178 | taken_non_overlapping=388
```

- **`candidates`**: Total times a stock's price stretched far enough to trigger the scanner.
- **`base_taken`**: Trades left after enforcing "one open position per stock at a time."
- **`nlp_vetoed`**: Trades blocked because the AI saw bad fundamental news.
- **`ml_rejected`**: Trades blocked by the machine learning filter.
- **`taken_non_overlapping`**: The final trades actually taken by the portfolio.

---

### 2. Design vs. Holdout (Why Results Are Split in Two)
The backtest splits history into two periods:
- **`design` (2021–2023):** The "practice exam" period used while choosing rules and filters.
- **`holdout` (2024–2026):** The "final exam" period of unseen data used to test whether the strategy actually holds up without curve-fitting.

**Always pay closest attention to `holdout`.** A strategy that only works in `design` was likely overfit to the past.

---

### 3. The `TAKEN EVENTS` Table (Trade-by-Trade Quality)

```text
period  side     n  win%   tp%   sl%   vb%  mean_R  median_R  t_naive  t_clust    PF  ret%  tp_atr  days  base_mean_R  lift_R
design  long   217  49.3  27.2  40.1  32.7   0.104    -0.166     1.30     1.19  1.21  0.37     2.0  4.50        0.089   0.015
holdout long   171  50.3  17.5  35.1  47.4   0.029     0.005     0.36     0.34  1.07  0.06     2.0  4.59        0.132  -0.103
```

| Column | Plain-English Meaning | What to Look For |
| :--- | :--- | :--- |
| **`n`** | Number of trades taken. | Too few trades (e.g., `< 30`) means results could just be luck. |
| **`win%`** | % of trades that ended with a profit (after fees). | Because winning exits target `+2.0 ATR` and stops risk `-1.25 ATR`, break-even without time exits is **~38.5%**. |
| **`tp%` / `sl%` / `vb%`** | How trades ended: **T**ake **P**rofit, **S**top **L**oss, or **V**ertical **B**arrier (5-day timeout). | High `tp%` vs `sl%` means price regularly hits your target before your stop. |
| **`mean_R`** | Average profit/loss per trade in **risk units ("R")**, after fees. | **What is R?** If you risk `$1,000` per trade (`1%` of a `$100k` account), `+0.10 R` = `+$100` average profit per trade; `-1.0 R` = `-$1,000` loss. Above `0` makes money. |
| **`PF`** | **Profit Factor** = Total money won / Total money lost. | `1.00` = break-even, `> 1.25` = healthy, `< 1.00` = losing money. |
| **`t_clust`** | Statistical confidence score (adjusted for overlapping/clustered weeks). | Roughly, `< 2.0` means results are hard to distinguish from luck. |
| **`base_mean_R`** | Average `R` of **random entries** on the same stocks with the exact same stop/target rules. | Acts as a coin-flip benchmark. |
| **`lift_R`** | **`mean_R` minus `base_mean_R`** (Did our signal beat random entries?) | **The most important reality check.** Positive = signal adds real edge; Negative = picking dates at random beat the signal! |

---

### 4. The `PORTFOLIO SCORECARD` (Real-Dollar Account Simulation)
Simulates trading a real **$100,000 account**, risking **1% of current equity per trade** (`1R`), bar-by-bar:

- **`PnL` & `CAGR`**: Total dollar gain/loss and compound annual growth rate (% per year).
- **`MaxDD` (Max Drawdown)**: The biggest peak-to-valley drop in account value. Tells you how painful the worst losing streak was.
- **`Sharpe` / `Sortino` / `Calmar`**: Reward-to-risk ratios. Higher is smoother (`Sharpe > 1.0` is generally strong; near `0` means very choppy or flat returns).
- **`flat X% of hours`**: Percentage of market hours where the strategy has zero open trades and money is sitting in cash.
- **`SPY buy&hold` & `excess`**: Compares the strategy against simply buying and holding the S&P 500 (`SPY`).

---

### 5. Pre-Flight Readiness Verification (`[PASS]` Checks)
At the bottom of a run, the pipeline automatically audits itself and prints `[PASS]` checks confirming:
- No missing or infinite feature numbers (`Feature Completeness`).
- Every trade enters strictly **after** its signal candle closes (`Temporal Integrity`).
- Every AI-scored news article was published strictly **before** the trade opened (`Zero Look-Ahead Bias`).
- Every ML fold was scored cleanly out-of-sample (`Zero-Leakage Audit`).

---

### 6. Output Files Saved (`outputs/signals/`)
Each run writes files named after your profile/tag (e.g., `phase3_ml_refined_*`):
- **`*_events.csv`** — Full trade log (entry/exit timestamps, prices, news catalyst scores, ML confidence, `net_R`, and whether the trade was `taken`).
- **`*_baseline.csv`** — The matched random-entry benchmark trades.
- **`*_summary.json`** — All printed metrics and run settings in structured JSON.

---

## What the Research Found

This repo includes pre-registered research studies in `outputs/research/` evaluating variations of the strategy (longer holds, sector caps, crowding caps, short-side mean reversion, regime overlays, and daily gap/panic patterns). **Key takeaways:**
- **Mean-reversion dip buying (`refined`)** showed modest positive returns in 2021–2023 (`design`), but its edge vanished in 2024–2026 (`holdout`), performing slightly worse than matched random entries (`lift_R < 0`).
- **Expanding hold periods (`refined_swing_v2`)** or adding **short-side fades / statistical regimes (`v2`, `v3`, `v3b`)** failed holdout promotion gates.
- **Version 4 (`trident_v4_l1_r2` — L1 crowding-capped `gap_pead` + `panic_hammer` + R2 `BEAR_ACTIVE` SPY short overlay)** achieved the strongest full-sample 2019–2026 numbers across all versions (**+14.61% CAGR / -11.21% MaxDD / 1.24 Sharpe** at base friction; **+11.74% CAGR / -12.09% MaxDD / 1.02 Sharpe** at realistic pure-trading friction with no T-bills). However, it remains **`V4_LIVE_ELIGIBLE = False` (`NOT_ELIGIBLE`)** — see `outputs/research/v4_final_audit_report.md` (R2's gains come largely from March 2020, live cap semantics need a ledger fix, and the 85-stock universe is survivorship-biased pending a point-in-time re-run).

---

## Project Structure

```text
├── main.py                         # Main CLI runner (v1-v4 profiles, diagnostics, friction presets & exports)
├── config.py                       # Universe (85 stocks + 12 sector ETFs), v1-v4 profiles, barriers, ML & NLP settings
├── requirements.txt                # Python dependencies
├── data/
│   ├── alpaca_loader.py            # Downloads & locally caches 1H/1D price bars and VIX history
│   ├── macro_loader.py             # Loads/splices 2007-2026 macro regime cache (SPY, VIX, VIX3M)
│   ├── news_loader.py              # Fetches & caches point-in-time news strictly prior to trade entry
│   └── fundamentals_loader.py      # Optional point-in-time financial statement loader (FMP)
├── features/
│   ├── divergence_scanner.py       # Phase 1: sector-detrended Z-scores, OU half-life, and daily confluence signals
│   ├── market_regime.py            # Rule-based Bull / Bear / Chop regime classifier (R2 / R3 overlays)
│   ├── statistical_regimes.py      # Walk-forward Gaussian HMM & Statistical Jump Models (v3)
│   ├── regime_features.py          # Macro regime feature pipeline
│   ├── regime_v3b.py               # Pre-sample-calibrated macro regime signals (V1 term-structure gate, etc.)
│   ├── ls_overlays.py              # Rolling betas, pair hedging, and long/short overlay helpers
│   ├── nlp_catalyst_stub.py        # Phase 2: Gemini AI news scoring & fundamental-trouble vetoes
│   └── text_scrubber.py            # Strips entities/dates from news text before scoring
├── models/
│   └── ml_pipeline_stub.py         # Phase 3: purged/embargoed CV + walk-forward ML gate & position sizer
├── backtest/
│   ├── triple_barrier_engine.py    # Simulates TP / SL / vertical exits & matched random baselines
│   ├── portfolio_sim.py            # Bar-by-bar $100k account & L+S book simulator (T-bill/SPY idle, borrow & cost stress)
│   ├── ls_book.py                  # Unified v2/v3/v4 long + short book builder
│   └── v3b_book.py                 # Macro-regime book builder (v3b / v4)
├── research/                       # Pre-registered ablation, short-alpha, crowding, regime, and v4 audit labs
├── quantconnect/                   # QuantConnect Cloud QCAlgorithm, fast scanner, and ObjectStore Gemini export
├── outputs/
│   ├── research/                   # Written research reports (including v4_final_audit_report.md) & CSV/JSON artifacts
│   └── signals/                    # Generated trade CSVs and summary JSONs from main.py runs
└── tests/                          # Automated unit tests for look-ahead bias, causality, v4 audit, QC & backtest parity
```
