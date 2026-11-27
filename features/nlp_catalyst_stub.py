"""
Project Trident - Phase 2 Gemini LLM Catalyst Scoring Layer.

Ingests point-in-time news, scrubs entities and dates to prevent look-ahead bias,
and invokes Gemini (gemini-2.5-flash / gemini-3.8-flash) with structured outputs
to assess catalyst type, sentiment, materiality, novelty, oversold overreaction,
and structural thesis breaks.

Prompt versions (the version is part of every Gemini cache key)
    "v1"           Sleeve 1 (1H, 5-session): 24h of news, "does this explain a 1-2 hour dislocation?".
                   Cache: gemini_catalyst_scores.parquet / news_candidates.parquet. Untouched by anything below.
    "v2_longterm"  Sleeve 2 (1D, multi-month): 21 days of point-in-time news with fundamental / earnings /
                   balance-sheet headlines ranked first, a coarse drawdown + VIX context line and, when
                   FMP_API_KEY is set, a point-in-time solvency snapshot. Gemini separates macro /
                   multiple-compression / cyclical resets (pass) from solvency distress, fraud or secular
                   obsolescence (veto). Its own cache files: gemini_catalyst_scores_v2_longterm.parquet /
                   news_candidates_longterm.parquet.

Veto modes
    "refined"   v1 Rule 1 (sell-the-news trap) + Rule 2 (un-gapped thesis break / high-materiality bleed)
    "longterm"  Rule 2 = structural thesis break, WAIVED in a macro panic (VIX at/above NLP_MACRO_PANIC_VIX at
                the signal or within the prior 20 sessions, or macro_sector_sympathy news on an ETF): a
                systemic selloff is the setup Sleeve 2 buys, not a reason to reject it.
                Rule 3 = solvency shield (driver in VETO_DRIVERS or solvency_risk_score >= NLP_SOLVENCY_VETO_MIN);
                single stocks only, never waived.
    "none"      no veto
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

import config
from data.fundamentals_loader import FundamentalsLoader
from data.news_loader import FUNDAMENTAL_NEWS_KEYWORDS, NewsLoader
from features.text_scrubber import scrub_text

logger = logging.getLogger(__name__)

CATALYST_TYPES = (
    "no_news",
    "earnings_guidance",
    "analyst_action",
    "product_contract",
    "macro_sector_sympathy",
    "legal_regulatory",
    "management_governance",
    "unconfirmed_noise",
)

CATALYST_COLUMNS = [
    "has_news", "news_count_24h", "catalyst_type", "sentiment_score",
    "materiality_score", "novelty_score", "is_oversold_overreaction",
    "is_structural_thesis_break", "bad_news_absorption", "absorption_score", "nlp_pass",
    # Legacy aliases
    "cat_type", "cat_sentiment", "cat_severity", "cat_fundamental_shift",
    "cat_confidence", "cat_veto", "cat_source",
]


class GeminiCatalystOutput(BaseModel):
    """Structured Pydantic schema for Gemini LLM catalyst assessment."""
    catalyst_type: Literal[
        "earnings_guidance",
        "analyst_action",
        "product_contract",
        "macro_sector_sympathy",
        "legal_regulatory",
        "management_governance",
        "unconfirmed_noise",
    ]
    sentiment_score: float = Field(
        ..., ge=-1.0, le=1.0,
        description="Sentiment from -1.0 (catastrophic negative news) to +1.0 (major positive upgrade/surprise)",
    )
    materiality_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Materiality from 0.0 (clickbait/recap noise) to 1.0 (major fundamental cash-flow impact)",
    )
    novelty_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Novelty from 0.0 (stale/repeated commentary) to 1.0 (breaking first-time event)",
    )
    is_oversold_overreaction: float = Field(
        ..., ge=0.0, le=1.0,
        description="Likelihood 0.0 to 1.0 that selloff is a temporary headline overreaction rather than fundamental impairment",
    )
    is_structural_thesis_break: bool = Field(
        ...,
        description="True ONLY if the drop is driven by a severe, permanent degradation: guidance cut, earnings miss with lowered outlook, SEC/DOJ probe, accounting restatement, or major contract loss",
    )


DRAWDOWN_DRIVERS = ("macro_systemic", "multiple_compression", "cyclical_reset", "company_specific_temporary",
                    "solvency_distress", "fraud_accounting", "secular_obsolescence", "unclear")
VETO_DRIVERS = ("solvency_distress", "fraud_accounting", "secular_obsolescence")
LONGTERM_COLUMNS = ["drawdown_driver", "solvency_risk_score", "nlp_macro_panic", "nlp_veto_reason"]


class GeminiLongTermOutput(GeminiCatalystOutput):
    """v2_longterm schema: the v1 fields plus the driver of the multi-month drawdown and a solvency score."""
    drawdown_driver: Literal[
        "macro_systemic", "multiple_compression", "cyclical_reset", "company_specific_temporary",
        "solvency_distress", "fraud_accounting", "secular_obsolescence", "unclear",
    ]
    solvency_risk_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Likelihood 0.0 to 1.0 that the issuer faces a liquidity / refinancing / covenant problem "
                    "that could wipe out or heavily dilute equity holders within about two years",
    )


def _drawdown_bucket(dd) -> str:
    """Coarse wording for the prompt (exact figures would help the model recognise the episode)."""
    if dd is None or not np.isfinite(dd):
        return "an unknown amount"
    for edge, label in ((-0.65, "more than 65%"), (-0.50, "roughly 50-65%"), (-0.35, "roughly 35-50%"),
                        (-0.20, "roughly 20-35%"), (-0.10, "roughly 10-20%")):
        if dd <= edge:
            return label
    return "less than 10%"


class CatalystScorer:
    """Production Phase 2 catalyst scorer with point-in-time news and Gemini evaluation."""

    def __init__(self, use_llm: bool = False, api_key: Optional[str] = None,
                 model: Optional[str] = None, fallback_model: Optional[str] = None,
                 cache_path: Optional[Path] = None, news_loader: Optional[NewsLoader] = None,
                 prompt_version: Optional[str] = None, offline: bool = False,
                 veto_mode: Optional[str] = None,
                 fundamentals_loader: Optional[FundamentalsLoader] = None,
                 etf_symbols: Optional[Sequence[str]] = None) -> None:
        self.use_llm = use_llm
        self.api_key = api_key or config.GEMINI_API_KEY or config.LLM_API_KEY
        self.model = model or getattr(config, "GEMINI_MODEL", "gemini-2.5-flash")
        self.fallback_model = fallback_model or getattr(config, "GEMINI_FALLBACK_MODEL", "gemini-3.8-flash")
        self.prompt_version = prompt_version or getattr(config, "NLP_PROMPT_VERSION", "v1")
        self.longterm = self.prompt_version == getattr(config, "NLP_PROMPT_VERSION_LONGTERM", "v2_longterm")
        # each prompt family keeps its own score + news cache files: v1's are never opened by a v2 run
        default_scores = config.CATALYST_CACHE_FILE_LONGTERM if self.longterm else config.CATALYST_CACHE_FILE
        self.cache_path = Path(cache_path) if cache_path else default_scores
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.veto_mode = veto_mode or ("longterm" if self.longterm else getattr(config, "NLP_VETO_MODE", "refined"))
        if self.veto_mode == "longterm" and not self.longterm:
            raise ValueError("veto_mode='longterm' needs prompt_version='v2_longterm' (it reads drawdown_driver / "
                             "solvency_risk_score, which the v1 prompt does not produce)")
        if news_loader is not None:
            self.news_loader = news_loader
        elif self.longterm:
            self.news_loader = NewsLoader(
                api_key=config.ALPACA_API_KEY, secret_key=config.ALPACA_SECRET_KEY,
                fmp_key=config.FMP_API_KEY, cache_path=config.NEWS_CACHE_FILE_LONGTERM, offline=offline,
                read_fallback=config.SHARED_CACHE_DIR / Path(config.NEWS_CACHE_FILE_LONGTERM).name,
                lookback_hours=24 * config.NEWS_LOOKBACK_DAYS_LONGTERM, max_articles=config.MAX_NEWS_ARTICLES_LONGTERM,
                priority_keywords=FUNDAMENTAL_NEWS_KEYWORDS, max_pages=6,
            )
        else:
            self.news_loader = NewsLoader(
                api_key=config.ALPACA_API_KEY, secret_key=config.ALPACA_SECRET_KEY,
                fmp_key=config.FMP_API_KEY, cache_path=config.NEWS_CACHE_FILE, offline=offline,
                read_fallback=config.SHARED_CACHE_DIR / Path(config.NEWS_CACHE_FILE).name,
                lookback_hours=config.NEWS_LOOKBACK_HOURS, max_articles=config.MAX_NEWS_ARTICLES,
            )
        self.news_cache_file = Path(self.news_loader.cache_path)
        self.fundamentals = fundamentals_loader
        if self.fundamentals is None and self.longterm and use_llm:
            self.fundamentals = FundamentalsLoader(config.FMP_API_KEY, config.FUNDAMENTALS_CACHE_FILE, offline=offline,
                                                   read_fallback=config.SHARED_CACHE_DIR / "fmp_fundamentals.parquet")
        self.etf_symbols = set(etf_symbols) if etf_symbols is not None else (
            set(getattr(config, "SLEEVE2_ETF_UNIVERSE", ())) | set(getattr(config, "SLEEVE2_OPTIONAL_ETFS", ())))
        self._scores_cache: pd.DataFrame = self._load_cache()
        self._gemini_client = None

    @property
    def is_active(self) -> bool:
        return self.use_llm

    def _load_cache(self) -> pd.DataFrame:
        """Load LLM scores cache from Parquet."""
        src = self.cache_path
        shared = Path(getattr(config, "SHARED_CACHE_DIR", self.cache_path.parent)) / self.cache_path.name
        if not src.is_file() and shared.is_file():
            src = shared                     # v2: read the shared v1 cache; writes still go to self.cache_path only
        if src.is_file():
            try:
                df = pd.read_parquet(src)
                logger.info("loaded %d cached Gemini catalyst scores from %s", len(df), src)
                return df
            except Exception as e:
                logger.warning("failed to read Gemini catalyst cache (%s); starting fresh", e)
        return pd.DataFrame(columns=[
            "cache_key", "symbol", "entry_ts", "catalyst_type", "sentiment_score",
            "materiality_score", "novelty_score", "is_oversold_overreaction",
            "is_structural_thesis_break", "updated_utc",
        ])

    def _save_cache(self) -> None:
        """Persist LLM scores cache to Parquet."""
        if self._scores_cache.empty:
            return
        tmp = self.cache_path.with_suffix(".tmp")
        self._scores_cache.to_parquet(tmp, index=False)
        tmp.replace(self.cache_path)

    @property
    def gemini_client(self):
        """Lazy initialization of google-genai client."""
        if self._gemini_client is None:
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY / LLM_API_KEY is required when USE_LLM=True")
            from google import genai
            self._gemini_client = genai.Client(api_key=self.api_key)
        return self._gemini_client

    def _format_scrubbed_articles(self, articles: List[dict], symbol: str) -> str:
        """Scrub and format articles into a concise prompt payload."""
        lines = []
        for idx, art in enumerate(articles, 1):
            h = scrub_text(art.get("headline", ""), symbol)
            s = scrub_text(art.get("summary", ""), symbol)
            lines.append(f"[{idx}] Headline: {h}\n    Summary: {s}")
        return "\n\n".join(lines)

    def _longterm_context(self, row) -> str:
        """Anonymised, bucketed situation line + optional point-in-time solvency snapshot for the v2 prompt."""
        sym = row["symbol"]
        is_etf = sym in self.etf_symbols
        dd = row.get("drawdown_from_lt_peak", np.nan)
        vix = row.get("vix_level", np.nan)
        vix_peak = row.get("vix_rolling_max_20d", np.nan)
        panic = max(v for v in (vix, vix_peak, 0.0) if v is not None and np.isfinite(v))
        stress = ("extreme panic (VIX at or above 50 within the past month)" if panic >= 50 else
                  "severe stress (VIX above 35 within the past month)" if panic >= 35 else
                  "elevated volatility" if panic >= 25 else "calm")
        lines = [
            "Situation:",
            f"- Instrument: {'a diversified index / sector ETF (no single-issuer solvency risk)' if is_etf else 'a single large-cap stock'}",
            f"- Price: {_drawdown_bucket(dd)} below its two-year high",
            f"- Market backdrop: {stress}",
        ]
        snap = None
        if self.fundamentals is not None and not is_etf:
            snap = self.fundamentals.snapshot(sym, pd.Timestamp(row["entry_ts"]))
        lines.append("- Balance sheet (last report filed before the entry): "
                     + (FundamentalsLoader.describe(snap) if snap else "not available"))
        return "\n".join(lines)

    def _longterm_prompt(self, scrubbed_payload: str) -> str:
        days = getattr(config, "NEWS_LOOKBACK_DAYS_LONGTERM", 21)
        return f"""You are an institutional long-horizon equity analyst. A position with a multi-month holding period is being considered in an instrument that has suffered a deep, multi-month price drawdown. Decide whether the drawdown is a recoverable reset or a permanent impairment.

The company names, tickers, executives, exact prices, and dates have been anonymized ([TARGET_COMPANY], [PRICE], [DATE], [PERIOD]) to ensure objective, bias-free analysis. Use only what is written below; do not guess the identity of the instrument.

{scrubbed_payload}

(The articles above were published in the {days} days before the entry; fundamental, earnings and balance-sheet headlines are listed first.)

Task:
1. Determine the primary catalyst type of the recent news flow:
   - "earnings_guidance", "analyst_action", "product_contract", "macro_sector_sympathy", "legal_regulatory", "management_governance", "unconfirmed_noise" (same definitions as a standard event study).
2. Quantify sentiment_score in [-1.0, 1.0], materiality_score in [0.0, 1.0] and novelty_score in [0.0, 1.0].
3. Quantify is_oversold_overreaction in [0.0, 1.0]: the likelihood that the price has fallen further than the change in long-run cash flows justifies.
4. Classify drawdown_driver, the main reason for the multi-month decline:
   RECOVERABLE
   - "macro_systemic": market-wide panic, rates, liquidity or recession fear hitting everything at once.
   - "multiple_compression": valuation de-rating while the business keeps growing or stays profitable.
   - "cyclical_reset": a temporary downturn in an industry cycle (inventory, capex, commodity, credit cycle).
   - "company_specific_temporary": a fixable company problem (one bad quarter, execution slip, one-off charge, a recall).
   PERMANENT
   - "solvency_distress": liquidity crunch, covenant breach, going-concern doubt, distressed refinancing, bankruptcy risk.
   - "fraud_accounting": fraud, restatement, auditor resignation, regulator charging the company with deception.
   - "secular_obsolescence": the core product or business model is being structurally displaced.
   - "unclear": the news does not explain the decline.
5. Quantify solvency_risk_score in [0.0, 1.0]: the likelihood that equity holders are wiped out or heavily diluted within about two years. A diversified ETF is 0.0. Weigh the balance-sheet line if it is available.
6. Set is_structural_thesis_break to True ONLY for a permanent impairment of the long-run cash-flow trajectory. A market-wide selloff, a de-rating or a cyclical trough is NOT a thesis break, however large the price move.
"""

    def _call_gemini(self, scrubbed_payload: str) -> Tuple[GeminiCatalystOutput, bool]:
        """Invoke Gemini model with structured output and automatic fallback. Returns (output, from_api)."""
        from google.genai import types

        prompt = f"""You are an institutional event-driven quantitative analyst evaluating news catalysts for an equity that just experienced an unusual sharp price dislocation (drop) relative to its industry sector peers over the past 1-2 hours.

The company names, tickers, executives, exact prices, and dates have been anonymized ([TARGET_COMPANY], [PRICE], [DATE], [PERIOD]) to ensure objective, bias-free analysis.

Scrubbed news articles published in the 24 hours leading up to this entry point:
{scrubbed_payload}

Task:
Analyze whether the news explains the sharp selloff.
1. Determine the primary catalyst type:
   - "earnings_guidance": Earnings miss/beat, guidance change, pre-announcement.
   - "analyst_action": Downgrade, price target cut, negative initiation.
   - "product_contract": Product launch, defect, delay, recall, major contract win/loss.
   - "macro_sector_sympathy": Sector-wide macro data, competitor earnings sympathy, interest rate moves.
   - "legal_regulatory": SEC/DOJ probe, patent lawsuit, antitrust, government sanction.
   - "management_governance": CEO/CFO resignation or firing, accounting scandal, board dispute.
   - "unconfirmed_noise": Social media buzz, clickbait, routine commentary, no clear catalyst.
2. Quantify sentiment_score in [-1.0, 1.0] and materiality_score in [0.0, 1.0].
3. Quantify novelty_score in [0.0, 1.0] (is this breaking news or old recap?).
4. Quantify is_oversold_overreaction in [0.0, 1.0] (is this a transient sentiment dip that tends to mean-revert, or a permanent value impairment?).
5. Set is_structural_thesis_break to True ONLY if the news represents a severe, permanent degradation of the company's fundamental cash-flow trajectory (e.g. guidance slash, fraud investigation, loss of primary customer). Otherwise False.
"""

        schema = GeminiCatalystOutput
        if self.longterm:
            prompt, schema = self._longterm_prompt(scrubbed_payload), GeminiLongTermOutput
        cfg = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=schema,
        )

        models_to_try = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            models_to_try.append(self.fallback_model)

        last_error = None
        for mod in models_to_try:
            for attempt in range(3):
                try:
                    res = self.gemini_client.models.generate_content(
                        model=mod,
                        contents=prompt,
                        config=cfg,
                    )
                    return schema.model_validate_json(res.text), True
                except Exception as e:
                    last_error = e
                    err_str = str(e).lower()
                    if "404" in err_str or "not_found" in err_str:
                        # Model not available -> break immediately to try fallback
                        break
                    time.sleep(2.0 * (attempt + 1))

        logger.error("Gemini scoring failed across models (%s): %s", models_to_try, last_error)
        # Safe fallback in case of unrecoverable API error (not cached)
        neutral = dict(
            catalyst_type="unconfirmed_noise",
            sentiment_score=0.0,
            materiality_score=0.0,
            novelty_score=0.0,
            is_oversold_overreaction=0.5,
            is_structural_thesis_break=False,
        )
        if self.longterm:
            return GeminiLongTermOutput(drawdown_driver="unclear", solvency_risk_score=0.0, **neutral), False
        return GeminiCatalystOutput(**neutral), False

    def annotate_events(self, events: pd.DataFrame) -> pd.DataFrame:
        """Annotate candidates with point-in-time news and Gemini catalyst assessments."""
        out = events.copy()
        if out.empty:
            for c in CATALYST_COLUMNS:
                out[c] = pd.Series(dtype=object)
            return out

        # Pass-through mode when USE_LLM=False
        if not self.use_llm:
            out["has_news"] = 0
            out["news_count_24h"] = 0
            out["catalyst_type"] = "no_news"
            out["sentiment_score"] = 0.0
            out["materiality_score"] = 0.0
            out["novelty_score"] = 0.0
            out["is_oversold_overreaction"] = 0.0
            out["is_structural_thesis_break"] = False
            out["bad_news_absorption"] = 0
            out["absorption_score"] = 0.0
            out["nlp_pass"] = True
            # Legacy fields
            out["cat_type"] = "none"
            out["cat_sentiment"] = 0.0
            out["cat_severity"] = 0.0
            out["cat_fundamental_shift"] = False
            out["cat_confidence"] = 0.0
            out["cat_veto"] = False
            out["cat_source"] = "passthrough"
            if self.longterm:
                out["drawdown_driver"] = "unclear"
                out["solvency_risk_score"] = 0.0
                out["nlp_macro_panic"] = False
                out["nlp_veto_reason"] = ""
            return out

        # 1. Sync news cache for candidates
        logger.info("Phase 2: syncing point-in-time news for %d candidate events...", len(out))
        self.news_loader.sync_candidates_news(out)

        # 2. Score events using Cache-First architecture
        cached_keys_map = {}
        if not self._scores_cache.empty:
            for _, r in self._scores_cache.iterrows():
                cached_keys_map[r["cache_key"]] = r.to_dict()

        veto_sent_max = getattr(config, "NLP_VETO_SENTIMENT_MAX", -0.50)
        veto_mat_min = getattr(config, "NLP_VETO_MATERIALITY_MIN", 0.65)

        records_to_call: List[Tuple[int, str, str, str, str, int]] = []  # (index, symbol, entry_ts, cache_key, scrubbed_payload, n_articles)
        scored_rows: Dict[int, dict] = {}

        for idx, row in out.iterrows():
            sym = row["symbol"]
            e_ts = pd.Timestamp(row["entry_ts"])
            e_str = str(e_ts)
            articles = self.news_loader.get_articles_for_event(sym, e_ts)

            if not articles:
                # No news in 24h window -> Fast neutral pass-through (never call Gemini)
                scored_rows[idx] = {
                    "has_news": 0,
                    "news_count_24h": 0,
                    "catalyst_type": "no_news",
                    "sentiment_score": 0.0,
                    "materiality_score": 0.0,
                    "novelty_score": 0.0,
                    "is_oversold_overreaction": 0.0,
                    "is_structural_thesis_break": False,
                }
                continue

            # Format and scrub text
            scrubbed_payload = self._format_scrubbed_articles(articles, sym)
            if self.longterm:   # the context is hashed with the articles, so a changed snapshot is re-scored
                scrubbed_payload = (self._longterm_context(row) + "\n\nScrubbed news articles:\n" + scrubbed_payload)
            text_hash = hashlib.sha256(scrubbed_payload.encode("utf-8")).hexdigest()[:16]
            cache_key = hashlib.sha256(f"{sym}_{e_str}_{text_hash}_{self.prompt_version}".encode("utf-8")).hexdigest()

            if cache_key in cached_keys_map:
                c_item = cached_keys_map[cache_key]
                scored_rows[idx] = {
                    "has_news": 1,
                    "news_count_24h": len(articles),
                    "catalyst_type": c_item["catalyst_type"],
                    "sentiment_score": float(c_item["sentiment_score"]),
                    "materiality_score": float(c_item["materiality_score"]),
                    "novelty_score": float(c_item["novelty_score"]),
                    "is_oversold_overreaction": float(c_item["is_oversold_overreaction"]),
                    "is_structural_thesis_break": bool(c_item["is_structural_thesis_break"]),
                }
                if self.longterm:
                    scored_rows[idx]["drawdown_driver"] = c_item.get("drawdown_driver") or "unclear"
                    scored_rows[idx]["solvency_risk_score"] = float(c_item.get("solvency_risk_score") or 0.0)
            else:
                records_to_call.append((idx, sym, e_str, cache_key, scrubbed_payload, len(articles)))

        n_already_cached = sum(1 for s in scored_rows.values() if s.get("has_news", 0) == 1)
        n_has_news = len(records_to_call) + n_already_cached
        logger.info("Phase 2 news coverage: %d/%d events have news (%d already cached, %d to score via Gemini)",
                    n_has_news, len(out), n_already_cached, len(records_to_call))

        # 3. Call Gemini for uncached events
        if records_to_call:
            if self.offline and not self.api_key:
                logger.warning("offline mode and no GEMINI_API_KEY: cannot call Gemini for %d uncached events; defaulting to neutral", len(records_to_call))
                for idx, sym, e_str, cache_key, payload, n_arts in records_to_call:
                    scored_rows[idx] = {
                        "has_news": 1,
                        "news_count_24h": n_arts,
                        "catalyst_type": "unconfirmed_noise",
                        "sentiment_score": 0.0,
                        "materiality_score": 0.0,
                        "novelty_score": 0.0,
                        "is_oversold_overreaction": 0.5,
                        "is_structural_thesis_break": False,
                    }
            else:
                if self.offline:
                    logger.info("Phase 2 cache miss for %d events: overriding --offline to score via Gemini (%s)...",
                                len(records_to_call), self.model)
                else:
                    logger.info("scoring %d candidate events via Gemini LLM (%s)...", len(records_to_call), self.model)
                new_cache_entries = []
                checkpoint_freq = 50
                t0 = time.time()
                # Initialize Gemini client on main thread before spawning workers
                _ = self.gemini_client

                def _score_worker(item):
                    idx, sym, e_str, ckey, payload, n_arts = item
                    res, ok = self._call_gemini(payload)
                    return idx, sym, e_str, ckey, n_arts, res, ok

                with ThreadPoolExecutor(max_workers=10) as executor:
                    futures = {executor.submit(_score_worker, item): item for item in records_to_call}
                    for done_idx, future in enumerate(as_completed(futures), 1):
                        item = futures[future]
                        try:
                            idx, sym, e_str, ckey, n_arts, res, ok = future.result()
                            scored_rows[idx] = {
                                "has_news": 1,
                                "news_count_24h": n_arts,
                                "catalyst_type": res.catalyst_type,
                                "sentiment_score": res.sentiment_score,
                                "materiality_score": res.materiality_score,
                                "novelty_score": res.novelty_score,
                                "is_oversold_overreaction": res.is_oversold_overreaction,
                                "is_structural_thesis_break": res.is_structural_thesis_break,
                            }
                            extra = ({"drawdown_driver": res.drawdown_driver, "solvency_risk_score": res.solvency_risk_score}
                                     if self.longterm else {})
                            scored_rows[idx].update(extra)
                            if ok:
                                new_cache_entries.append({
                                    **extra,
                                    "cache_key": ckey,
                                    "symbol": sym,
                                    "entry_ts": e_str,
                                    "catalyst_type": res.catalyst_type,
                                    "sentiment_score": res.sentiment_score,
                                    "materiality_score": res.materiality_score,
                                    "novelty_score": res.novelty_score,
                                    "is_oversold_overreaction": res.is_oversold_overreaction,
                                    "is_structural_thesis_break": res.is_structural_thesis_break,
                                    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                })
                        except Exception as e:
                            logger.error("error scoring candidate: %s", e)
                            idx, sym, e_str, ckey, payload, n_arts = item
                            scored_rows[idx] = {
                                "has_news": 1,
                                "news_count_24h": n_arts,
                                "catalyst_type": "unconfirmed_noise",
                                "sentiment_score": 0.0,
                                "materiality_score": 0.0,
                                "novelty_score": 0.0,
                                "is_oversold_overreaction": 0.5,
                                "is_structural_thesis_break": False,
                            }

                        if done_idx % checkpoint_freq == 0 or done_idx == len(records_to_call):
                            logger.info("[%d/%d] Gemini scored (elapsed: %.1fs)", done_idx, len(records_to_call), time.time() - t0)
                            if new_cache_entries:
                                chunk_df = pd.DataFrame(new_cache_entries)
                                self._scores_cache = (chunk_df if self._scores_cache.empty
                                                      else pd.concat([self._scores_cache, chunk_df], ignore_index=True))
                                self._scores_cache.drop_duplicates(subset=["cache_key"], keep="last", inplace=True)
                                self._save_cache()
                                new_cache_entries = []

        # 4. Attach all scored fields to the output DataFrame
        score_df = pd.DataFrame.from_dict(scored_rows, orient="index")
        for col in ["has_news", "news_count_24h", "catalyst_type", "sentiment_score",
                    "materiality_score", "novelty_score", "is_oversold_overreaction",
                    "is_structural_thesis_break"]:
            out[col] = score_df[col]
        if self.longterm:   # events without news (or scored neutrally) carry the neutral long-term fields
            out["drawdown_driver"] = (score_df["drawdown_driver"] if "drawdown_driver" in score_df
                                      else pd.Series(index=out.index, dtype=object)).fillna("unclear")
            out["solvency_risk_score"] = pd.to_numeric(
                score_df["solvency_risk_score"] if "solvency_risk_score" in score_df
                else pd.Series(index=out.index, dtype=float), errors="coerce").fillna(0.0)

        # 4b. Bad News Absorption: negative news (sentiment_score <= -0.15) absorbed by a rising / upper-60%-closing signal bar
        neg_news = out["sentiment_score"] <= -0.15
        is_green = out["bar_is_green"].astype(bool) if "bar_is_green" in out.columns else pd.Series(False, index=out.index)
        close_pos = out["bar_close_pos"].fillna(0.5) if "bar_close_pos" in out.columns else pd.Series(0.5, index=out.index)
        rejects_lows = is_green | (close_pos >= 0.40)  # upper 60% of bar range: (close - low)/(high - low) >= 0.40
        out["bad_news_absorption"] = (neg_news & rejects_lows).astype(int)
        out["absorption_score"] = np.where(
            neg_news & rejects_lows,
            (-out["sentiment_score"]).clip(0.0, 1.0) * (0.5 + 0.5 * out["materiality_score"].clip(0.0, 1.0)) * close_pos,
            0.0,
        ).round(4)

        # 5. Apply Veto Rule (refined vs none)
        if self.longterm:
            out["nlp_macro_panic"] = False
            out["nlp_veto_reason"] = ""
        if self.veto_mode == "none":
            out["nlp_pass"] = True
        elif self.veto_mode == "longterm":
            panic_level = getattr(config, "NLP_MACRO_PANIC_VIX", 50.0)
            is_etf = out["symbol"].isin(self.etf_symbols)
            vix_now = pd.to_numeric(out["vix_level"], errors="coerce") if "vix_level" in out.columns else pd.Series(np.nan, index=out.index)
            vix_peak = (pd.to_numeric(out["vix_rolling_max_20d"], errors="coerce") if "vix_rolling_max_20d" in out.columns
                        else pd.Series(np.nan, index=out.index))
            # Macro VIX panic adaptation: a systemic panic (or macro-sympathy news on an ETF) is not a thesis break
            macro_panic = ((vix_now >= panic_level) | (vix_peak >= panic_level)
                           | (is_etf & (out["catalyst_type"] == "macro_sector_sympathy")))
            rule2_veto = out["is_structural_thesis_break"].astype(bool) & ~macro_panic
            # Rule 3, solvency shield: single stocks only (an ETF cannot default), never waived
            rule3_veto = ((out["drawdown_driver"].isin(VETO_DRIVERS)
                           | (out["solvency_risk_score"] >= getattr(config, "NLP_SOLVENCY_VETO_MIN", 0.60))) & ~is_etf)
            out["nlp_macro_panic"] = macro_panic
            out["nlp_veto_reason"] = np.where(rule3_veto, "rule3_solvency", np.where(rule2_veto, "rule2_structural", ""))
            out["nlp_pass"] = ~(rule2_veto | rule3_veto)
        else:
            # Refined Veto Logic:
            # Rule 1 (Sell-the-News Distribution Trap):
            # Stock drops -2 to -4 sigma despite strong positive 24h news -> high loss rate
            rule1_veto = out["sentiment_score"] > 0.45

            # Rule 2 (Un-Gapped Structural Thesis Break / High Materiality Bleed):
            # Severe fundamental news or product shocks bleed continuously, UNLESS it's a deep capitulation gap
            is_thesis = out["is_structural_thesis_break"].astype(bool)
            is_product = out["catalyst_type"] == "product_contract"
            is_high_mat_neg = (out["materiality_score"] >= 0.50) & (out["sentiment_score"] <= -0.35)
            gap = out["gap_atr"].fillna(0.0) if "gap_atr" in out.columns else pd.Series(0.0, index=out.index)
            not_deep_gap = gap > -0.75  # preserve deep overnight capitulation gaps <= -0.75

            rule2_veto = (is_thesis | is_product | is_high_mat_neg) & not_deep_gap
            veto = rule1_veto | rule2_veto
            out["nlp_pass"] = ~veto

        # Legacy aliases for backwards compatibility
        out["cat_type"] = out["catalyst_type"]
        out["cat_sentiment"] = out["sentiment_score"]
        out["cat_severity"] = out["materiality_score"]
        out["cat_fundamental_shift"] = out["is_structural_thesis_break"]
        out["cat_confidence"] = out["materiality_score"]
        out["cat_veto"] = ~out["nlp_pass"]
        out["cat_source"] = np.where(out["has_news"] == 1, "gemini", "no_news")

        logger.info("Phase 2 veto complete: %d/%d passed (vetoed %d events)",
                    out["nlp_pass"].sum(), len(out), (~out["nlp_pass"]).sum())
        return out
