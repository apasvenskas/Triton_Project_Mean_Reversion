"""Full-universe Sleeve 1 regression: the default run must reproduce the pre-dual-sleeve baseline exactly.

Pinned from the pre-change code on the same cache: 921 candidates, 628 base_taken, 62 NLP-vetoed,
178 ML-rejected, 388 taken, 11 audited folds, 539/921 events with news, all of them Gemini cache hits.
Outputs go to a temp folder, so outputs/signals is not touched.
"""
import json

import pandas as pd
import pytest

import config
from tests.conftest import cache_available

NEEDED = ["SPY_1H.parquet", "SPY_1D.parquet", "NVDA_1H.parquet", "vix_daily.parquet",
          "news_candidates.parquet", "gemini_catalyst_scores.parquet"]


@pytest.mark.slow
@pytest.mark.skipif(not cache_available(*NEEDED), reason="full market-data cache not present")
def test_default_run_reproduces_baseline(tmp_path, monkeypatch, caplog):
    import main
    from features.nlp_catalyst_stub import CatalystScorer

    monkeypatch.setattr(config, "SIGNALS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(CatalystScorer, "_call_gemini", lambda self, payload: calls.append(payload) or (_ for _ in ()).throw(
        AssertionError("Sleeve 1 made a Gemini call: the v1 cache must be a 100% hit")))
    caplog.set_level("INFO")
    assert main.main(["--offline", "--verify-ready"]) == 0
    assert calls == []
    summary = json.loads((tmp_path / "phase3_ml_refined_summary.json").read_text())
    f = summary["funnel"]
    assert (f["symbols_scanned"], f["candidates"], f["base_taken"], f["nlp_vetoed"], f["ml_rejected"],
            f["taken_non_overlapping"], f["taken_censored"]) == (85, 921, 628, 62, 178, 388, 0)
    assert "cap_blocked" not in f
    assert summary["ml"]["audit"]["folds_passed"] == 11 and summary["ml"]["audit"]["events_scored_oos"] == 921
    assert summary["run"]["path_timeframe"] == "1H" and summary["run"]["nlp_prompt_version"] == "v1"
    assert summary["run"]["barriers"]["tp_mode"] == "fixed_atr" and summary["run"]["barriers"]["vertical_days"] == 5
    assert "539/921 events have news (539 already cached, 0 to score via Gemini)" in caplog.text
    ev = pd.read_csv(tmp_path / "phase3_ml_events.csv")
    assert len(ev) == 921 and int(ev["taken"].sum()) == 388
    assert round(ev.loc[ev["taken"] & (ev["period"] == "design"), "net_R"].mean(), 3) == 0.104
    assert round(ev.loc[ev["taken"] & (ev["period"] == "holdout"), "net_R"].mean(), 3) == 0.029
    # the Phase 2 training file is still the pre-ML state, and nothing Sleeve 2 leaked into it
    p2 = pd.read_csv(tmp_path / "phase2_nlp_events.csv")
    assert len(p2) == 921 and "drawdown_driver" not in p2.columns and "cap_blocked" not in p2.columns
