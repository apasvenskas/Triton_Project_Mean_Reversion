"""v2 regression lock (exact v1 baseline parity), workspace isolation and frozen-spec consistency."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from tests.conftest import cache_available, make_daily

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "research"
DAILY_NEEDED = ["SPY_1D.parquet", "AAPL_1D.parquet", "XLK_1D.parquet", "vix_daily.parquet"]


# --------------------------------------------------------------------------------------
# Exact v1 baseline parity (confluence_v1, 1%/R, T-bill idle, 2x gross cap, 10 bps RT)
# --------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.skipif(not cache_available(*DAILY_NEEDED), reason="market-data cache not present")
def test_confluence_v1_locked_book_reproduces_v1_to_the_cent():
    from backtest import ls_book as LB
    from backtest.portfolio_sim import book_metrics
    from research import v2_common as C
    d1, vix = C.load_daily(C.LOCK_END, quiet=True)
    ctx = LB.BookContext(cfg=config, d1=d1, vix=vix, paths=C.paths_of(d1), start=C.START, end=C.LOCK_END,
                         period_fn=C.PERIOD_FN, fetch_start=C.FETCH_START, stocks=C.STOCKS, etfs=C.ETFS)
    res = LB.run_window(ctx, config.V2_BOOK_PROFILES["trident_v2_lo"], C.START, C.LOCK_END)
    golden = pd.read_csv(ROOT / "tests" / "golden" / "cv1_lock_daily.csv")      # v1 short_alpha cv1_lock_daily.csv
    assert len(golden) == len(res.daily_equity)
    assert np.abs(res.daily_equity.to_numpy() - golden["equity"].to_numpy()).max() < 1e-6
    m = book_metrics(res)
    assert m["trades"] == 258 and round(m["pnl"]) == 42634 and round(m["maxdd_usd"]) == -34940
    assert (round(m["cagr"], 2), round(m["maxdd"], 2), round(m["sharpe"], 2), round(m["calmar"], 2)) == \
        (7.38, -29.71, 0.59, 0.25)


@pytest.mark.slow
@pytest.mark.skipif(not cache_available(*DAILY_NEEDED), reason="market-data cache not present")
def test_confluence_v1_full_windows_match_v1_published():
    from backtest import ls_book as LB
    from backtest.portfolio_sim import book_metrics
    from research import v2_common as C
    d1, vix = C.load_daily(C.FULL_END, quiet=True)
    ctx = LB.BookContext(cfg=config, d1=d1, vix=vix, paths=C.paths_of(d1), start=C.START, end=C.FULL_END,
                         period_fn=C.PERIOD_FN, fetch_start=C.FETCH_START, stocks=C.STOCKS, etfs=C.ETFS)
    lo = config.V2_BOOK_PROFILES["trident_v2_lo"]
    expect = {("2024-01-02", C.FULL_END): (23.31, -8.93, 1.77, 2.61, 80760, 141),
              ("2021-01-04", C.FULL_END): (15.24, -12.01, 1.28, 1.27, 128200, 270),
              (C.START, C.FULL_END): (12.79, -29.71, 0.98, 0.43, 156365, 402)}
    for (a, b), e in expect.items():
        m = book_metrics(LB.run_window(ctx, lo, a, b))
        assert (round(m["cagr"], 2), round(m["maxdd"], 2), round(m["sharpe"], 2), round(m["calmar"], 2),
                round(m["pnl"]), m["trades"]) == e
    n = book_metrics(LB.run_window(ctx, lo, C.START, C.FULL_END, idle="none"))
    assert (round(n["cagr"], 2), round(n["sharpe"], 2)) == (11.14, 0.87)
    sec = book_metrics(LB.run_window(ctx, {"long": {"portfolio": "L1"}, "sleeves": [], "sim": {}}, C.START, C.FULL_END))
    assert (round(sec["cagr"], 2), round(sec["maxdd"], 2), sec["trades"]) == (13.23, -20.65, 381)   # crowding SEC_bar1


# --------------------------------------------------------------------------------------
# Frozen spec, protocol order, promotion flag
# --------------------------------------------------------------------------------------
def test_config_ls_profile_is_the_frozen_spec():
    fz = json.loads((RES / "freeze.json").read_text())
    assert config.V2_BOOK_PROFILES["trident_v2_ls"] == fz["spec"]
    assert config.V2_BOOK_PROFILES["trident_v2_lo"] == {"long": {"portfolio": "L0"}, "sleeves": [], "sim": {}}


def test_protocol_order_prereg_then_freeze_then_one_holdout():
    pre = json.loads((RES / "preregistration.json").read_text())
    fz = json.loads((RES / "freeze.json").read_text())
    hd = json.loads((RES / "v2_ls" / "holdout_done.json").read_text())
    ts = lambda s: pd.Timestamp(s.rsplit(" ", 1)[0])          # noqa: E731  ("YYYY-mm-dd HH:MM:SS TZ")
    assert ts(pre["written"]) < ts(fz["frozen"]) < ts(hd["started"]) <= ts(hd["finished"])
    assert fz["prereg_written"] == pre["written"]
    assert fz["script_sha16"] == pre["script_sha16"]           # discovery ran the pre-registered script unchanged
    assert set(pre["candidates"]) == {"H1_ph_pair", "H2_beta_overlay", "H3_etf_fade", "H4_sector_mom"}


def test_promotion_flag_follows_the_gates():
    fz = json.loads((RES / "freeze.json").read_text())
    hd = json.loads((RES / "v2_ls" / "holdout_done.json").read_text())
    passed = fz["status"] == "selected" and bool(hd["G3"]["pass"])
    assert config.V2_LS_PROMOTED == passed
    assert config.V2_DEFAULT_BOOK == ("trident_v2_ls" if passed else "trident_v2_lo")


# --------------------------------------------------------------------------------------
# Workspace isolation: v2 reads the shared v1 cache and never writes into it
# --------------------------------------------------------------------------------------
def test_paths_point_inside_version_2_for_every_write():
    v3 = config.PROJECT_ROOT.resolve()
    assert v3 == ROOT.resolve()   # writes stay inside the repository root
    for p in (config.V3_CACHE_DIR, config.V2_CACHE_DIR, config.DATA_CACHE_DIR, config.SIGNALS_DIR, config.RESEARCH_DIR,
              config.MACRO_REGIME_CACHE_FILE, config.MACRO_REGIME_META_FILE,
              config.VIX_CACHE_FILE, config.NEWS_CACHE_FILE, config.CATALYST_CACHE_FILE, config.NEWS_CACHE_FILE_LONGTERM,
              config.CATALYST_CACHE_FILE_LONGTERM, config.FUNDAMENTALS_CACHE_FILE):
        assert v3 in Path(p).resolve().parents or Path(p).resolve() == v3, p
    assert config.SHARED_CACHE_DIR.resolve() == (config.V1_ROOT / "data" / "cache").resolve()
    assert config.READ_ONLY_CACHE_DIRS == [config.SHARED_CACHE_DIR]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_loader_reads_fallback_dir_and_never_writes_into_it(tmp_path):
    from data.alpaca_loader import AlpacaLoader, load_vix_daily
    ro, rw = tmp_path / "shared", tmp_path / "own"
    ro.mkdir()
    d = make_daily(n=50)
    d.to_parquet(ro / "ABC_1D.parquet")
    (ro / "_manifest.json").write_text(json.dumps({"ABC_1D": {"feed": "sip", "adjustment": "all",
                                                              "covered_start": "2018-01-01T00:00:00+00:00",
                                                              "covered_end": "2018-03-31T00:00:00+00:00", "rows": 50}}))
    vix = d[["close"]].rename(columns={"close": "vix_close"}).assign(vix_level=lambda x: x["vix_close"],
                                                                     vix_zscore_20d=0.0)
    vix.to_parquet(ro / "vix_daily.parquet")
    before = {p.name: _sha(p) for p in ro.iterdir()}
    loader = AlpacaLoader(None, None, cache_dir=rw, offline=True, read_dirs=[ro])
    got = loader.get_bars("ABC", "1D", "2018-01-01", "2018-12-31")
    assert len(got) == 50
    v = load_vix_daily(rw / "vix_daily.parquet", read_fallback=ro / "vix_daily.parquet")
    assert len(v) == 50
    assert {p.name: _sha(p) for p in ro.iterdir()} == before          # shared dir byte-identical, nothing added
    assert not (rw / "ABC_1D.parquet").exists() and not (rw / "vix_daily.parquet").exists()


def test_env_loader_search_order_and_no_secret_values(tmp_path, monkeypatch):
    pytest.importorskip("dotenv")
    a, b, c = tmp_path / "v2.env", tmp_path / "v1.env", tmp_path / "parent.env"
    a.write_text("TRIDENT_TEST_KEY=from_v2\n")
    b.write_text("TRIDENT_TEST_KEY=from_v1\nTRIDENT_TEST_ONLY_V1=x\n")
    c.write_text("TRIDENT_TEST_ONLY_PARENT=y\n")
    for k in ("TRIDENT_TEST_KEY", "TRIDENT_TEST_ONLY_V1", "TRIDENT_TEST_ONLY_PARENT"):
        monkeypatch.delenv(k, raising=False)
    loaded = config._load_env([a, b, c])
    import os
    assert loaded == [str(a), str(b), str(c)]
    assert os.environ["TRIDENT_TEST_KEY"] == "from_v2"            # earlier file wins
    assert os.environ["TRIDENT_TEST_ONLY_V1"] == "x" and os.environ["TRIDENT_TEST_ONLY_PARENT"] == "y"
    assert [p.name for p in config.ENV_SEARCH_PATHS] == [".env", ".env", ".env"]
    assert config.ENV_SEARCH_PATHS[0].parent == config.PROJECT_ROOT
    assert config.ENV_SEARCH_PATHS[1].parent == config.V1_ROOT and config.ENV_SEARCH_PATHS[2].parent == config.PARENT_DIR
    assert all(isinstance(v, bool) for v in config.KEYS_AVAILABLE.values())
