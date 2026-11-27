# Running Triton Mean-Reversion (`refined`) on QuantConnect Cloud

This folder adapts Project Trident's default **`refined` profile** (Phase 1 hourly Z-score scanner + Phase 2 Gemini catalyst veto + Phase 3 walk-forward ML sizer + triple-barrier exits) for **QuantConnect Cloud**.

---

## Files in This Folder

- **`main.py`** — The QuantConnect `QCAlgorithm` (`TritonMeanReversionAlgorithm`). Handles minute-to-RTH-1H bar consolidation (`09:30`, `10:30`, ..., `15:30` ET), CBOE VIX, ObjectStore Gemini score lookup, causal shadow barrier labeling, expanding walk-forward ML refits, and OCO Take-Profit / Stop-Loss + 5-session vertical exits.
- **`fast_scanner.py`** — Incremental NumPy/O(1) twin of `features/divergence_scanner.py` and the Phase 2 veto rules (runs ~1,000x faster inside `OnData` while matching the Pandas scanner).
- **`export_objectstore.py`** — Local script that converts `data/cache/gemini_catalyst_scores.parquet` + `news_candidates.parquet` into `trident_gemini_scores.json`.
- **`trident_gemini_scores.json`** — Pre-exported compact JSON (`~113 KB`) containing all 539 cached Phase 2 Gemini news catalyst assessments for `2021–2026`.

---

## Step-by-Step Setup in QuantConnect Cloud Web IDE

### 1. Create a QuantConnect Project & Upload the Code
1. Log in to **QuantConnect Algorithm Lab** and create a new **Python** project.
2. Delete the default template `main.py` contents and paste/upload these **5 Python files** into the project root:
   - `quantconnect/main.py` *(must be named `main.py` in your QC project)*
   - `quantconnect/fast_scanner.py`
   - `features/divergence_scanner.py`
   - `backtest/triple_barrier_engine.py`
   - `models/ml_pipeline_stub.py`

*(Note: `main.py` includes an import shim so flat uploads in the QC Cloud Web IDE work directly—you do not need to recreate `features/` or `backtest/` subfolders.)*

### 2. Upload Phase 2 Gemini Scores (`trident_gemini_scores.json`)
To enable the Phase 2 AI news veto inside QuantConnect without external API calls:

- **Option A — QuantConnect Object Store (Recommended, requires a paid QC tier):**
  1. In the left sidebar of QuantConnect Algorithm Lab, go to **Organization → Object Store**.
  2. Click **Upload** and upload `quantconnect/trident_gemini_scores.json` under the key **`trident_gemini_scores.json`**.

- **Option B — Direct Project File Upload (Works on any tier):**
  - Upload `trident_gemini_scores.json` directly into your QC project workspace alongside `main.py` (`main.py` checks Object Store first and falls back to the local project file automatically).

*(If you ever re-score new candidates locally with Gemini, refresh the JSON anytime by running `python quantconnect/export_objectstore.py`.)*

### 3. Run the Backtest
Click **Backtest** in the QuantConnect Web IDE. Default settings in `main.py` match `config.py`:
- **Dates:** `2021-01-04` to `2026-10-30` (with `160` calendar days of automatic warm-up from July 2020)
- **Starting Cash:** `$100,000`
- **Risk Sizing:** `1%` of equity per `1R` stop (`1.25 * ATR`), scaled `0.75x–1.25x` by the ML sizer
- **Costs:** `5 bps` per side (`10 bps` round-trip) via `ConstantSlippageModel(0.0005)`

---

## Expected Differences vs. Local `main.py`

1. **Data Vendor:** Local `main.py` uses Alpaca SIP bars, while QuantConnect uses QuantConnect/AlgoSeek US Equity bars (`DataNormalizationMode.Adjusted`). Minor 1-tick/volume differences can slightly shift borderline Z-scores or ATR values.
2. **Intra-Bar Exit Resolution:** Local `main.py` resolves TP vs. SL touches conservatively (`stop_first`) on 1H bars; QuantConnect runs `Resolution.Minute` and evaluates real `LimitOrder` (TP) + `StopMarketOrder` (SL) fills minute-by-minute.
3. **2021–2023 Phase 3 ML Mode:** Local `main.py` evaluates `2021–2023` via 5-fold purged cross-validation; QuantConnect cannot peek ahead in an event loop, so it passes through until `2021-07-01` (once `>= 60` shadow-labelled candidates complete) and runs causal expanding walk-forward refits semi-annually (`2021-07-01` through `2026-07-01`). From `2024-01-01` onward, the holdout refit schedule matches `config.ML_WF_REFIT_DATES`.
4. **Compute Note:** Because 98 equities run at `Resolution.Minute` over ~6 years to construct exact `09:30`-anchored 1H bars, a full 2021–2026 backtest can take a few minutes in QuantConnect Cloud. For a quick sanity test first, temporarily change `END_DATE = (2022, 1, 1)` at the top of `main.py`.
