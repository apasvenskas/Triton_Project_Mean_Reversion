"""Daily warm-up separation and the extended-history loader: its own cache namespace, splicing, fallbacks."""
import hashlib

import numpy as np
import pandas as pd
import pytest

import config
from data.alpaca_loader import (BAR_COLUMNS, EXT_TAG, PRE_TAG, AlpacaLoader, normalize_daily_ohlcv, splice_daily)
from tests.conftest import make_daily


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def bars(start, periods, seed=0, scale=1.0):
    d = make_daily(n=periods, seed=seed, start=start, crash_at=10 ** 6)[["open", "high", "low", "close", "volume"]] * 1.0
    d[["open", "high", "low", "close"]] *= scale
    d["trade_count"], d["vwap"] = 1000.0, d["close"]
    return d[BAR_COLUMNS]


class FakeAlpaca(AlpacaLoader):
    """AlpacaLoader with the network call replaced: serves one synthetic daily history from 2016 on."""
    def __init__(self, *a, history=None, **kw):
        super().__init__(*a, **kw)
        self.history, self.calls = history, []

    def _fetch_range(self, symbol, timeframe, start, end):
        if self.offline:
            raise RuntimeError("offline mode: refusing to call the Alpaca API")
        self.calls.append((symbol, timeframe, start.date(), end.date()))
        s, e = start.tz_convert("America/New_York").tz_localize(None), end.tz_convert("America/New_York").tz_localize(None)
        h = self.history
        return h.loc[(h.index >= max(s, pd.Timestamp("2016-01-01"))) & (h.index < e)]


def test_warmup_settings():
    assert config.WARMUP_CALENDAR_DAYS == 160                    # 1H warm-up (and Sleeve 1's ATR seed) unchanged
    assert config.WARMUP_CALENDAR_DAYS_DAILY >= 800              # >= 504 sessions before START_DATE
    sessions = len(pd.bdate_range(pd.Timestamp(config.START_DATE) - pd.Timedelta(days=config.WARMUP_CALENDAR_DAYS_DAILY),
                                  config.START_DATE))
    assert sessions >= 504 + 30
    assert config.validate() is not None


def test_extended_history_has_its_own_cache_namespace(tmp_path):
    full = bars("2015-01-02", 3000, seed=3)
    std = full.loc["2020-07-28":"2026-10-30"]
    std.to_parquet(tmp_path / "SPY_1D.parquet")
    pd.DataFrame({"open": [1.0]}, index=pd.DatetimeIndex(["2024-01-02 14:30"], tz="UTC")).to_parquet(tmp_path / "SPY_1H.parquet")
    before = {n: md5(tmp_path / n) for n in ("SPY_1D.parquet", "SPY_1H.parquet")}

    online = FakeAlpaca("k", "s", tmp_path, history=full)
    got = online.get_daily_history("SPY", "2016-06-01", "2026-10-30")
    assert got.index.min() <= pd.Timestamp("2016-06-02") and got.index.max() == std.index.max()
    assert (tmp_path / f"SPY_1D_{EXT_TAG}.parquet").is_file()
    assert {n: md5(tmp_path / n) for n in before} == before          # standard 1D / 1H files: byte-identical
    assert f"SPY_1D_{EXT_TAG}" in online._manifest and "SPY_1D" not in online._manifest
    n_calls = len(online.calls)
    online.get_daily_history("SPY", "2017-01-01", "2026-10-30")       # inside the covered range: no new request
    assert len(online.calls) == n_calls
    np.testing.assert_allclose(got.loc[std.index, "close"], std["close"])

    # offline afterwards: the extended cache answers; nothing is fetched or rewritten
    offline = FakeAlpaca(None, None, tmp_path, offline=True, history=full)
    again = offline.get_daily_history("SPY", "2016-06-01", "2026-10-30")
    assert again.equals(got) and offline.calls == []
    # the standard loader path is unaffected by the tag
    assert offline.get_bars("SPY", "1D", "2020-01-01", "2026-10-30").equals(std)


def test_offline_without_extended_cache_falls_back_to_standard_cache(tmp_path):
    std = bars("2020-07-28", 1500, seed=4)
    std.to_parquet(tmp_path / "XLK_1D.parquet")
    before = md5(tmp_path / "XLK_1D.parquet")
    loader = AlpacaLoader(None, None, tmp_path, offline=True)
    got = loader.get_daily_history("XLK", "2007-01-01", "2026-10-30")
    assert got.equals(std.loc[:"2026-10-30"]) and md5(tmp_path / "XLK_1D.parquet") == before
    assert sorted(p.name for p in tmp_path.glob("*.parquet")) == ["XLK_1D.parquet"]      # nothing new written
    uni = loader.get_daily_universe(["XLK", "QQQ"], "2007-01-01", "2026-10-30")
    assert list(uni) == ["XLK"]                                                          # uncached optional ETF: skipped


def test_pre_2016_history_from_csv_is_rebased_onto_alpaca(tmp_path):
    """2007-2026: Alpaca from 2016, an unadjusted vendor CSV before it, joined continuously."""
    truth = bars("2007-01-03", 5100, seed=5)
    vendor = truth.loc[:"2016-03-01", ["open", "high", "low", "close", "volume"]] * [2.0, 2.0, 2.0, 2.0, 0.5]  # pre-split basis
    (tmp_path / "ext_daily").mkdir()
    vendor.rename(columns=str.title).rename_axis("Date").to_csv(tmp_path / "ext_daily" / "SPY.csv")
    loader = FakeAlpaca("k", "s", tmp_path, history=truth)
    got = loader.get_daily_history("SPY", "2007-01-03", "2026-07-01")
    assert got.index.min() == pd.Timestamp("2007-01-03") and got.index.is_monotonic_increasing and got.index.is_unique
    np.testing.assert_allclose(got["close"], truth.loc[got.index, "close"], rtol=1e-12)   # 2x basis removed
    np.testing.assert_allclose(got.loc[:"2015-12-31", "volume"], truth.loc[:"2015-12-31", "volume"], rtol=1e-12)
    assert all(c[2] >= pd.Timestamp("2016-01-01").date() for c in loader.calls)           # Alpaca never asked for pre-2016
    assert not (tmp_path / f"SPY_1D_{PRE_TAG}.parquet").exists()                          # CSV used, no vendor cache


def test_splice_and_normalise():
    new = bars("2016-01-04", 300, seed=6)
    old = bars("2014-01-02", 540, seed=6, scale=1.0)
    old = old.reindex(pd.bdate_range("2014-01-02", "2016-01-20")).dropna()
    old.loc[:, ["open", "high", "low", "close", "vwap"]] = new["close"].iloc[0] * 4.0      # flat, on a 4x basis
    out = splice_daily(old, new)
    assert out.loc[new.index].equals(new)                                                  # the newer rows always win
    head = out.loc[out.index < new.index.min()]
    ratio = float((new.loc[old.index.intersection(new.index)[:10], "close"] / (new["close"].iloc[0] * 4.0)).median())
    np.testing.assert_allclose(head["close"], new["close"].iloc[0] * 4.0 * ratio)
    assert splice_daily(old.iloc[:0], new).equals(new) and splice_daily(old, new.iloc[:0]).equals(old)
    raw = pd.DataFrame({"Date": ["2010-01-05", "2010-01-04", "2010-01-04", "bad"], "Open": [10, 20, 20, 1], "High": [12, 22, 22, 1],
                        "Low": [9, 19, 19, 1], "Close": [11, 20, 20, 1], "Adj Close": [5.5, 10, 10, 1], "Volume": [100, 200, 200, 1]})
    n = normalize_daily_ohlcv(raw)
    assert list(n.index) == [pd.Timestamp("2010-01-04"), pd.Timestamp("2010-01-05")] and list(n.columns) == BAR_COLUMNS
    assert n["close"].tolist() == [10.0, 5.5] and n["high"].tolist() == [11.0, 6.0]       # scaled by Adj Close / Close
    fmp = pd.DataFrame({"date": ["2010-01-04"], "adjOpen": [1.0], "adjHigh": [2.0], "adjLow": [0.5], "adjClose": [1.5],
                        "open": [9], "high": [9], "low": [9], "close": [9], "volume": [7]})
    assert normalize_daily_ohlcv(fmp)[["open", "high", "low", "close"]].iloc[0].tolist() == [1.0, 2.0, 0.5, 1.5]
    assert normalize_daily_ohlcv(pd.DataFrame()).empty


def test_sleeve1_warmup_top_up_never_writes_the_standard_caches(tmp_path, monkeypatch):
    """main.load_market_data for a 1H run: standard files read over the original window only; older sessions
    arrive through the EXT namespace and are spliced in front without changing a single standard row."""
    import main
    full = bars("2016-01-04", 2800, seed=8)
    std = full.loc["2020-07-28":"2026-10-30"]
    std.to_parquet(tmp_path / "SPY_1D.parquet")
    h = pd.DataFrame({c: [1.0] for c in BAR_COLUMNS}, index=pd.DatetimeIndex(["2020-07-28 13:30"], tz="UTC"))
    h.to_parquet(tmp_path / "SPY_1H.parquet")
    loader = FakeAlpaca("k", "s", tmp_path, history=full)
    for key, cov in (("SPY_1D", "2020-07-28T04:00:00+00:00"), ("SPY_1H", "2020-07-28T04:00:00+00:00")):
        loader._manifest[key] = {"feed": "sip", "adjustment": "all", "covered_start": cov,
                                 "covered_end": "2026-10-31T04:00:00+00:00", "rows": 1}
    before = {n: md5(tmp_path / n) for n in ("SPY_1D.parquet", "SPY_1H.parquet")}
    monkeypatch.setattr(config, "sector_etf_for", lambda s: "SPY")
    b1h, b1d = main.load_market_data(loader, ["SPY"], "2020-07-28", "2026-10-30", False, daily_start="2018-10-27")
    assert {n: md5(tmp_path / n) for n in before} == before
    assert all(c[1] == "1D" and c[2] >= pd.Timestamp("2018-10-27").date() for c in loader.calls)
    d = b1d["SPY"]
    assert d.index.min() <= pd.Timestamp("2018-10-30") and d.loc[std.index].equals(std)   # standard rows untouched
    offline = FakeAlpaca(None, None, tmp_path / "empty", offline=True, history=full)
    (tmp_path / "empty").mkdir(exist_ok=True)
    std.to_parquet(tmp_path / "empty" / "SPY_1D.parquet")
    h.to_parquet(tmp_path / "empty" / "SPY_1H.parquet")
    _, off = main.load_market_data(offline, ["SPY"], "2020-07-28", "2026-10-30", False, daily_start="2018-10-27")
    assert off["SPY"].equals(std) and offline.calls == []                                   # offline: a no-op
