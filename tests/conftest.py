"""Shared fixtures (v2): deterministic synthetic bars (no cache, no network) + optional read-only access to the real cache."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("LLM_API_KEY", "offline-cache-only")   # config.validate() wants a key; no test calls the API

import config  # noqa: E402

TZ_ET = "America/New_York"


def make_daily(n=900, seed=0, start="2018-01-02", crash_at=420, crash_len=45, crash_depth=0.75, vol=0.018):
    """Daily OHLCV with one deep crash and a recovery, so drawdown / stabilisation triggers actually fire."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    r = rng.normal(0.0005, vol, n)
    r[crash_at:crash_at + crash_len] -= crash_depth / crash_len
    r[crash_at + crash_len:crash_at + crash_len + 150] += 0.004
    close = 100.0 * np.exp(np.cumsum(r))
    prev = np.concatenate([[100.0], close[:-1]])
    open_ = prev * np.exp(rng.normal(0.0, 0.005, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, n)))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": rng.integers(2_000_000, 6_000_000, n).astype(float)}, index=idx)
    df.index.name = "date"
    return df


def make_vix(index, seed=1, spikes=((430, 68.0), (700, 44.0))):
    """Daily VIX frame in the cache's layout with panic spikes (peak highs given) that decay over ~30 sessions."""
    rng = np.random.default_rng(seed)
    n = len(index)
    close = 17.0 + np.abs(rng.normal(0.0, 2.5, n))
    for at, peak in spikes:
        k = np.arange(0, min(40, n - at))
        close[at:at + len(k)] = np.maximum(close[at:at + len(k)], peak * 0.9 * np.exp(-k / 9.0)
                                           * (1.0 + rng.normal(0.0, 0.04, len(k))))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.06, n)))
    vix = pd.DataFrame({"vix_open": close, "vix_high": high, "vix_low": close * 0.95, "vix_close": close,
                        "vix_level": close}, index=index)
    mu, sd = vix["vix_close"].rolling(20, min_periods=10).mean(), vix["vix_close"].rolling(20, min_periods=10).std()
    vix["vix_zscore_20d"] = ((vix["vix_close"] - mu) / sd.replace(0.0, np.nan)).fillna(0.0)
    vix.index.name = "date"
    return vix


def make_hourly(daily, seed=2):
    """Seven RTH bars per session (09:30 ... 15:30 ET, UTC index) consistent with the daily open / close."""
    rng = np.random.default_rng(seed)
    rows, stamps = [], []
    for day, d in daily.iterrows():
        pts = np.linspace(d["open"], d["close"], 8) * np.exp(np.concatenate([[0.0], rng.normal(0, 0.003, 6), [0.0]]))
        for s in range(7):
            o, c = pts[s], pts[s + 1]
            wig = abs(rng.normal(0, 0.002))
            rows.append((o, max(o, c) * (1 + wig), min(o, c) * (1 - wig), c, d["volume"] / 7.0))
            stamps.append((pd.Timestamp(day) + pd.Timedelta(minutes=570 + 60 * s)).tz_localize(TZ_ET).tz_convert("UTC"))
    out = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex(stamps))
    out.index.name = "timestamp"
    return out


@pytest.fixture(scope="session")
def daily():
    return make_daily()


@pytest.fixture(scope="session")
def sector_daily():
    return make_daily(seed=11, crash_depth=0.35, vol=0.010)


@pytest.fixture(scope="session")
def vix(daily):
    return make_vix(daily.index)


@pytest.fixture(scope="session")
def hourly(daily):
    return make_hourly(daily)


@pytest.fixture(scope="session")
def sector_hourly(sector_daily):
    return make_hourly(sector_daily, seed=12)


def cache_available(*names) -> bool:
    """v2: a cache file counts if version_2/data/cache or the shared (read-only) v1 cache holds it."""
    return all(config.read_cache_path(n).is_file() for n in names)


def load_cached(symbol, timeframe):
    from data.alpaca_loader import AlpacaLoader
    loader = AlpacaLoader(None, None, cache_dir=config.DATA_CACHE_DIR, offline=True,
                          read_dirs=config.READ_ONLY_CACHE_DIRS)
    return loader.get_bars(symbol, timeframe, "2000-01-01", config.END_DATE)
