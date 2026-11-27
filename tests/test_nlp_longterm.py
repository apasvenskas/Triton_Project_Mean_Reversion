"""Phase 2: the v1 prompt / caches are untouched, the v2_longterm shield has its own caches, its veto rules
(incl. the macro VIX panic adaptation) behave as specified, and news / fundamentals stay point-in-time."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import config
from data.fundamentals_loader import FundamentalsLoader, known_at, merge_statements
from data.news_loader import FUNDAMENTAL_NEWS_KEYWORDS, NewsLoader, headline_priority
from features.nlp_catalyst_stub import (VETO_DRIVERS, CatalystScorer, GeminiCatalystOutput, GeminiLongTermOutput)
from tests.conftest import cache_available

ENTRY = pd.Timestamp("2025-04-10 13:30", tz="UTC")


class FakeNews:
    """Stands in for NewsLoader: every event has one article whose headline is the scenario key."""
    def __init__(self, path, by_symbol):
        self.cache_path, self.by_symbol, self.calls = path, by_symbol, 0

    def sync_candidates_news(self, events):
        self.calls += 1

    def get_articles_for_event(self, symbol, entry_ts):
        text = self.by_symbol.get(symbol)
        return [] if text is None else [{"headline": text, "summary": "", "published_at": str(entry_ts - pd.Timedelta(days=2))}]


class NoFundamentals:
    def snapshot(self, symbol, asof):
        return None


def events(rows):
    base = dict(entry_ts=ENTRY, signal_ts=ENTRY - pd.Timedelta(hours=17), vix_level=18.0, vix_rolling_max_20d=22.0,
                drawdown_from_lt_peak=-0.5, gap_atr=0.0, bar_is_green=1, bar_close_pos=0.6)
    return pd.DataFrame([{**base, **r} for r in rows])


def scorer_v2(tmp_path, by_symbol, verdicts, **kw):
    s = CatalystScorer(use_llm=True, api_key="test", prompt_version="v2_longterm", offline=False,
                       cache_path=tmp_path / "scores_v2.parquet", news_loader=FakeNews(tmp_path / "news_v2.parquet", by_symbol),
                       fundamentals_loader=NoFundamentals(), etf_symbols={"SPY", "XLF"}, **kw)
    s._gemini_client = object()         # never used: _call_gemini is stubbed
    seen = []

    def fake_call(payload):
        seen.append(payload)
        headline = payload.split("Headline:")[-1]
        key = next(k for k in sorted(verdicts, key=len, reverse=True) if k in headline)
        v = dict(catalyst_type="earnings_guidance", sentiment_score=-0.6, materiality_score=0.8, novelty_score=0.5,
                 is_oversold_overreaction=0.5, is_structural_thesis_break=False, drawdown_driver="cyclical_reset",
                 solvency_risk_score=0.1)
        v.update(verdicts[key])
        return GeminiLongTermOutput(**v), True
    s._call_gemini = fake_call
    return s, seen


def test_v1_configuration_is_untouched():
    assert config.NLP_PROMPT_VERSION == "v1" and config.NEWS_LOOKBACK_HOURS == 24 and config.MAX_NEWS_ARTICLES == 8
    assert config.CATALYST_CACHE_FILE.name == "gemini_catalyst_scores.parquet"
    assert config.NEWS_CACHE_FILE.name == "news_candidates.parquet"
    v1 = CatalystScorer(use_llm=False)
    assert (v1.prompt_version, v1.longterm, v1.veto_mode) == ("v1", False, config.NLP_VETO_MODE)
    assert v1.cache_path == config.CATALYST_CACHE_FILE and v1.news_cache_file == config.NEWS_CACHE_FILE
    assert v1.news_loader.lookback_hours == 24 and v1.news_loader.max_articles == 8
    assert v1.news_loader.priority_keywords is None and v1.news_loader.max_pages == 1 and v1.fundamentals is None
    v2 = CatalystScorer(use_llm=False, prompt_version="v2_longterm")
    assert (v2.longterm, v2.veto_mode) == (True, "longterm")
    assert v2.cache_path == config.CATALYST_CACHE_FILE_LONGTERM != config.CATALYST_CACHE_FILE
    assert v2.news_cache_file == config.NEWS_CACHE_FILE_LONGTERM != config.NEWS_CACHE_FILE
    assert 14 * 24 <= v2.news_loader.lookback_hours <= 30 * 24 and v2.news_loader.priority_keywords
    with pytest.raises(ValueError):
        CatalystScorer(use_llm=False, prompt_version="v1", veto_mode="longterm")
    out = v2.annotate_events(events([dict(symbol="NVDA")]))          # passthrough keeps the long-term columns
    assert out["nlp_pass"].all() and out["drawdown_driver"].iloc[0] == "unclear" and out["solvency_risk_score"].iloc[0] == 0.0


@pytest.mark.slow
@pytest.mark.skipif(not cache_available("gemini_catalyst_scores.parquet", "news_candidates.parquet"),
                    reason="Phase 2 caches not present")
def test_v1_cache_keys_still_hit_with_zero_api_calls():
    """Rebuild every v1 cache key from the cached news exactly as annotate_events does: all must be cached."""
    from features.text_scrubber import scrub_text
    news = pd.read_parquet(config.read_cache_path(config.NEWS_CACHE_FILE.name))
    cached = set(pd.read_parquet(config.read_cache_path(config.CATALYST_CACHE_FILE.name))["cache_key"])
    with_news = news[news["has_news"] == 1]
    assert len(with_news) > 100
    hits = 0
    for r in with_news.itertuples():
        arts = json.loads(r.articles_json)
        payload = "\n\n".join(f"[{i}] Headline: {scrub_text(a.get('headline', ''), r.symbol)}\n"
                              f"    Summary: {scrub_text(a.get('summary', ''), r.symbol)}" for i, a in enumerate(arts, 1))
        text_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        key = hashlib.sha256(f"{r.symbol}_{r.entry_ts}_{text_hash}_v1".encode("utf-8")).hexdigest()
        hits += key in cached
    assert hits == len(with_news)
    # and the scorer itself resolves them without touching Gemini
    sc = CatalystScorer(use_llm=True, api_key="test", offline=True)
    sc._call_gemini = lambda payload: (_ for _ in ()).throw(AssertionError("v1 cache miss -> API call"))
    ev = pd.DataFrame({"symbol": with_news["symbol"].to_numpy()[:150],
                       "entry_ts": pd.to_datetime(with_news["entry_ts"].to_numpy()[:150], utc=True),
                       "signal_ts": pd.to_datetime(with_news["signal_ts"].to_numpy()[:150], utc=True),
                       "gap_atr": 0.0, "bar_is_green": 1, "bar_close_pos": 0.5})
    out = sc.annotate_events(ev)
    assert (out["has_news"] == 1).all() and "drawdown_driver" not in out.columns


def test_longterm_veto_rules_and_macro_panic_adaptation(tmp_path):
    by_symbol = {"ZZA": "calm-break", "ZZB": "panic-break", "ZZC": "panic-peak",
                 "ZZE": "solvency", "ZZF": "scen_fraud", "ZZG": "scen_obsolete", "ZZH": "scen_score",
                 "ZZD": "panic-solvency", "ZZI": "scen_reset", "SPY": "etf-macro", "XLF": "etf-solvency",
                 "ZZJ": None}
    verdicts = {
        "calm-break": dict(is_structural_thesis_break=True),
        "panic-break": dict(is_structural_thesis_break=True),
        "panic-peak": dict(is_structural_thesis_break=True),
        "panic-solvency": dict(drawdown_driver="solvency_distress", solvency_risk_score=0.9),
        "solvency": dict(drawdown_driver="solvency_distress"),
        "scen_fraud": dict(drawdown_driver="fraud_accounting"),
        "scen_obsolete": dict(drawdown_driver="secular_obsolescence"),
        "scen_score": dict(drawdown_driver="company_specific_temporary", solvency_risk_score=0.75),
        "scen_reset": dict(drawdown_driver="multiple_compression", sentiment_score=-0.9, materiality_score=0.95),
        "etf-macro": dict(catalyst_type="macro_sector_sympathy", is_structural_thesis_break=True),
        "etf-solvency": dict(drawdown_driver="solvency_distress", solvency_risk_score=0.95),
    }
    ev = events([dict(symbol="ZZA"),
                 dict(symbol="ZZB", vix_level=55.0),
                 dict(symbol="ZZC", vix_level=38.0, vix_rolling_max_20d=61.0),
                 dict(symbol="ZZE"), dict(symbol="ZZF"), dict(symbol="ZZG"), dict(symbol="ZZH"),
                 dict(symbol="ZZD", vix_level=60.0),
                 dict(symbol="ZZI"), dict(symbol="SPY"), dict(symbol="XLF"), dict(symbol="ZZJ")])
    sc, seen = scorer_v2(tmp_path, by_symbol, verdicts)
    out = sc.annotate_events(ev).set_index("symbol")
    passed, reason = out["nlp_pass"].to_dict(), out["nlp_veto_reason"].to_dict()
    assert not passed["ZZA"] and reason["ZZA"] == "rule2_structural"   # thesis break, no panic -> veto
    assert passed["ZZB"] and passed["ZZC"]            # VIX >= 50 now / within 20 sessions -> Rule 2 waived
    assert passed["SPY"] and out.loc["SPY", "nlp_macro_panic"]       # macro-sympathy news on an ETF -> Rule 2 waived
    for s in ("ZZE", "ZZF", "ZZG", "ZZH"):                 # Rule 3 solvency shield
        assert not passed[s] and reason[s] == "rule3_solvency"
    assert not passed["ZZD"]                                  # ... which a panic never waives
    assert passed["XLF"]                                             # ... and which does not apply to an ETF
    assert passed["ZZI"]            # very negative, very material, but recoverable: v1's Rule 2 would have vetoed it
    assert passed["ZZJ"] and out.loc["ZZJ", "has_news"] == 0 and out.loc["ZZJ", "drawdown_driver"] == "unclear"
    assert set(VETO_DRIVERS) == {"solvency_distress", "fraud_accounting", "secular_obsolescence"}
    assert len(seen) == 11            # the no-news event never reaches Gemini
    assert all("Situation:" in p and "below its two-year high" in p and "Balance sheet" in p for p in seen)
    assert any("diversified index / sector ETF" in p for p in seen)
    assert not any("50%" in p.split("Scrubbed news articles")[0].replace("roughly 35-50%", "") for p in seen)
    # only the v2 cache file was written; a second scorer answers everything from it
    assert (tmp_path / "scores_v2.parquet").is_file() and not (tmp_path / "news_v2.parquet").exists()
    cache = pd.read_parquet(tmp_path / "scores_v2.parquet")
    assert len(cache) == 11 and {"drawdown_driver", "solvency_risk_score"} <= set(cache.columns)
    sc2, seen2 = scorer_v2(tmp_path, by_symbol, verdicts)
    out2 = sc2.annotate_events(ev).set_index("symbol")
    assert seen2 == [] and out2["nlp_pass"].equals(out["nlp_pass"])
    assert out2["drawdown_driver"].equals(out["drawdown_driver"])
    # veto_mode "none" passes everything but keeps the diagnostics columns
    sc3, _ = scorer_v2(tmp_path, by_symbol, verdicts, veto_mode="none")
    assert sc3.annotate_events(ev)["nlp_pass"].all()


def test_prompt_versions_never_share_a_cache_key(tmp_path):
    """Same symbol, entry and articles: the v1 and v2 keys differ, so neither can read the other's verdict."""
    arts = {"NVDA": "guidance cut"}
    v1 = CatalystScorer(use_llm=True, api_key="t", prompt_version="v1", cache_path=tmp_path / "v1.parquet",
                        news_loader=FakeNews(tmp_path / "n1.parquet", arts))
    v1._gemini_client = object()
    v1._call_gemini = lambda p: (GeminiCatalystOutput(catalyst_type="earnings_guidance", sentiment_score=-0.2,
                                                      materiality_score=0.3, novelty_score=0.5, is_oversold_overreaction=0.5,
                                                      is_structural_thesis_break=False), True)
    v1.annotate_events(events([dict(symbol="NVDA")]))
    v2, seen = scorer_v2(tmp_path, arts, {"guidance cut": {}})
    v2.cache_path = tmp_path / "v1.parquet"        # even if pointed at the SAME file ...
    v2._scores_cache = pd.read_parquet(tmp_path / "v1.parquet")
    v2.annotate_events(events([dict(symbol="NVDA")]))
    assert len(seen) == 1                           # ... the v1 row is not a hit for v2
    keys = pd.read_parquet(tmp_path / "v1.parquet")["cache_key"]
    assert keys.nunique() == 2


class FakeResponse:
    def __init__(self, body, status=200):
        self._body, self.status_code, self.text = body, status, ""

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, pages):
        self.pages, self.requests = pages, []

    def get(self, url, headers=None, params=None, timeout=None):
        self.requests.append(dict(params))
        return FakeResponse(self.pages[min(len(self.requests) - 1, len(self.pages) - 1)])


def test_news_is_point_in_time_paged_and_ranked(tmp_path):
    entry = pd.Timestamp("2022-06-15 13:30", tz="UTC")
    mk = lambda days_before, headline: {"headline": headline, "summary": "", "source": "x",
                                        "created_at": (entry - pd.Timedelta(days=days_before)).isoformat()}
    page1 = {"news": [mk(-0.01, "published AFTER the entry"), mk(0, "published AT the entry"),
                      mk(0.5, "CEO interview"), mk(1, "analyst chatter"), mk(2, "Company warns of covenant breach, going concern doubt")],
             "next_page_token": "p2"}
    page2 = {"news": [mk(9, "Quarterly earnings miss, guidance cut"), mk(12, "sports sponsorship"),
                      mk(25, "older than the window: bankruptcy rumour")], "next_page_token": None}
    lt = NewsLoader(api_key="k", secret_key="s", cache_path=tmp_path / "lt.parquet", lookback_hours=21 * 24,
                    max_articles=3, priority_keywords=FUNDAMENTAL_NEWS_KEYWORDS, max_pages=6)
    sess = FakeSession([page1, page2])
    arts = lt.fetch_event_news(sess, "XYZ", entry)
    assert len(sess.requests) == 2 and sess.requests[1]["page_token"] == "p2"
    assert all(pd.Timestamp(a["published_at"]) < entry for a in arts)                       # strictly before the entry
    assert all(pd.Timestamp(a["published_at"]) >= entry - pd.Timedelta(days=21) for a in arts)
    heads = [a["headline"] for a in arts]
    assert heads[0].startswith("Company warns of covenant") and heads[1].startswith("Quarterly earnings miss")
    assert heads[2] == "CEO interview"                 # unranked articles follow, newest first
    assert headline_priority({"headline": "Chapter 11 bankruptcy filing"}, FUNDAMENTAL_NEWS_KEYWORDS) >= 2
    # v1 behaviour: 24h window, a single request, newest first, no ranking
    v1 = NewsLoader(api_key="k", secret_key="s", cache_path=tmp_path / "v1.parquet")
    sess = FakeSession([page1, page2])
    arts = v1.fetch_event_news(sess, "XYZ", entry)
    assert len(sess.requests) == 1 and [a["headline"] for a in arts] == ["CEO interview", "analyst chatter"]


def test_fundamentals_are_point_in_time(tmp_path):
    q = lambda end, filed, debt, ebitda, **kw: {"date": end, "filingDate": filed, "totalDebt": debt, "ebitda": ebitda,
                                                "cashAndShortTermInvestments": 100.0, "operatingIncome": ebitda * 0.8,
                                                "interestExpense": 50.0, "revenue": 1000.0, "freeCashFlow": 40.0,
                                                "totalCurrentAssets": 500.0, "totalCurrentLiabilities": 400.0,
                                                "shortTermDebt": 80.0, "totalStockholdersEquity": 300.0, **kw}
    rows = [q("2021-03-31", "2021-05-05", 600.0, 100.0), q("2021-06-30", "2021-08-04", 600.0, 100.0),
            q("2021-09-30", "2021-11-03", 600.0, 100.0), q("2021-12-31", "2022-02-10", 600.0, 100.0),
            q("2022-03-31", "2022-05-06", 2100.0, -50.0, totalStockholdersEquity=-20.0)]
    hist = merge_statements("XYZ", {"balance-sheet-statement": rows, "income-statement": rows})
    assert len(hist) == 5 and (hist["known_at"] > pd.to_datetime(hist["period_end"], utc=True)).all()
    fl = FundamentalsLoader(None, tmp_path / "f.parquet", offline=True)
    fl._cache = hist
    # 2022-05-05: the Q1-2022 collapse has happened but is NOT filed yet -> the snapshot must still show Q4-2021
    before = fl.snapshot("XYZ", pd.Timestamp("2022-05-05 13:30", tz="UTC"))
    assert before["period_end"] == pd.Timestamp("2021-12-31") and before["net_debt_to_ebitda"] == pytest.approx(500.0 / 400.0)
    assert before["negative_equity"] == 0.0 and before["interest_coverage"] == pytest.approx(320.0 / 200.0)
    after = fl.snapshot("XYZ", pd.Timestamp("2022-05-09 13:30", tz="UTC"))
    assert after["period_end"] == pd.Timestamp("2022-03-31") and after["negative_equity"] == 1.0
    assert fl.snapshot("XYZ", pd.Timestamp("2021-05-01", tz="UTC")) is None        # nothing filed yet
    assert fl.snapshot("NOPE", pd.Timestamp("2022-05-09", tz="UTC")) is None
    line = FundamentalsLoader.describe(after)
    assert "shareholders' equity negative" in line and "XYZ" not in line and "2022" not in line
    assert FundamentalsLoader.describe(None) == "not available"
    # filing-date fallbacks: legacy spelling, accepted time, and a conservative lag when the vendor gives none
    assert known_at({"date": "2022-03-31", "fillingDate": "2022-05-06"}) == pd.Timestamp("2022-05-07", tz="UTC")
    assert known_at({"date": "2022-03-31", "acceptedDate": "2022-05-06 16:31:00"}) == pd.Timestamp("2022-05-06 16:31", tz="UTC")
    assert known_at({"date": "2022-03-31"}) == pd.Timestamp("2022-06-14", tz="UTC")
