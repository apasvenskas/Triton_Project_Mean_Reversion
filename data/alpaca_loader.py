"""
Project Trident - Alpaca SIP historical loader with local Parquet caching.

Timeframes
----------
"1D"  native Alpaca daily bars. Index = session date (tz-naive).
"1H"  RTH-anchored hourly bars built from 30-minute SIP bars:
      09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30 (last bar 30 min; 13:00 close on half days).
      Alpaca's native 1H bars are clock-aligned, so the 09:00 bar mixes 30 min of pre-market into the
      open. Aggregating from 30-minute bars keeps every bar strictly inside regular trading hours.
      Index = bar START time in UTC; a bar's close is known at start + its duration.

Caching
-------
data/cache/{SYMBOL}_{TF}.parquet plus data/cache/_manifest.json recording the feed, adjustment and
the requested date range already covered. Requests inside the covered range never touch the API.
Requests that extend it fetch only the missing head/tail. When the tail overlap disagrees with the
cache (a split/dividend re-adjusted history), the symbol is refetched in full.

Extended daily history (Sleeve 2 crisis tests)
----------------------------------------------
AlpacaLoader.get_daily_history() serves multi-year 1D bars from its OWN cache namespace,
data/cache/{SYMBOL}_1D_EXT.parquet, so a 2007-2026 or 2016-2026 run never rewrites the {SYMBOL}_1H /
{SYMBOL}_1D files the tactical sleeve was built on. Alpaca SIP starts in 2016; anything older comes from
a fallback, in this order:
    1. a user CSV   data/cache/ext_daily/{SYMBOL}.csv   (Date, Open, High, Low, Close, Volume[, Adj Close])
    2. Financial Modeling Prep EOD history (needs FMP_API_KEY), cached as {SYMBOL}_1D_PRE.parquet
The older segment is ratio back-adjusted onto the Alpaca price basis at the overlap. Offline, with no
extended cache, the standard {SYMBOL}_1D cache is read (read-only) so the run still works on what exists.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TZ_ET = "America/New_York"
BAR_COLUMNS = ["open", "high", "low", "close", "volume", "trade_count", "vwap"]
SUPPORTED_TIMEFRAMES = ("1H", "1D")
RTH_OPEN_MIN = 9 * 60 + 30
RTH_CLOSE_MIN = 16 * 60
EARLY_CLOSE_MIN = 13 * 60
OVERLAP_DAYS = 10
OVERLAP_TOLERANCE = 1e-3
EXT_TAG = "EXT"                 # cache namespace of the extended daily history
PRE_TAG = "PRE"                 # cache namespace of the pre-Alpaca fallback segment
ALPACA_DAILY_HISTORY_START = "2016-01-01"
FMP_EOD_ENDPOINTS = (           # tried in order; the legacy v3 route only works on older FMP subscriptions
    ("https://financialmodelingprep.com/stable/historical-price-eod/dividend-adjusted", True),
    ("https://financialmodelingprep.com/stable/historical-price-eod/full", True),
    ("https://financialmodelingprep.com/api/v3/historical-price-full/{symbol}", False),
)


# --------------------------------------------------------------------------------------
# Session calendar helpers
# --------------------------------------------------------------------------------------
def _thanksgiving(year: int) -> date:
    first = date(year, 11, 1)
    return first + timedelta(days=(3 - first.weekday()) % 7 + 21)


def nyse_early_close_dates(years: Iterable[int]) -> set:
    """NYSE 13:00 ET closes: day after Thanksgiving; July 3 and Dec 24 when they fall Mon-Thu."""
    out = set()
    for y in years:
        out.add(_thanksgiving(y) + timedelta(days=1))
        for m, d in ((7, 3), (12, 24)):
            dt = date(y, m, d)
            if dt.weekday() <= 3:
                out.add(dt)
    return out


def filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Keep intraday bars whose START lies inside regular trading hours (early closes honoured)."""
    if df.empty:
        return df
    et = df.index.tz_convert(TZ_ET)
    minutes = np.asarray(et.hour * 60 + et.minute)
    days = et.normalize().tz_localize(None)
    early = nyse_early_close_dates(range(days.min().year, days.max().year + 1))
    early_idx = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in early))
    close_min = np.where(days.isin(early_idx), EARLY_CLOSE_MIN, RTH_CLOSE_MIN)
    keep = (minutes >= RTH_OPEN_MIN) & (minutes < close_min)
    return df.loc[keep]


def aggregate_rth_hourly(df_intraday: pd.DataFrame) -> pd.DataFrame:
    """30-minute (or finer) bars -> RTH-anchored hourly bars labelled by start time (UTC)."""
    df = filter_rth(df_intraday.sort_index())
    if df.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    et = df.index.tz_convert(TZ_ET)
    session = et.normalize()
    slot = (np.asarray(et.hour * 60 + et.minute) - RTH_OPEN_MIN) // 60
    work = df.copy()
    if "vwap" not in work:
        work["vwap"] = work["close"]
    if "trade_count" not in work:
        work["trade_count"] = np.nan
    work["_pv"] = work["vwap"] * work["volume"]
    work["_session"] = session
    work["_slot"] = slot
    g = work.groupby(["_session", "_slot"], sort=True)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
        "trade_count": g["trade_count"].sum(min_count=1), "_pv": g["_pv"].sum(),
    })
    out["vwap"] = np.where(out["volume"] > 0, out["_pv"] / out["volume"].replace(0, np.nan), out["close"])
    sess_lvl = out.index.get_level_values(0)
    slot_lvl = out.index.get_level_values(1).to_numpy()
    start_et = sess_lvl + pd.to_timedelta(RTH_OPEN_MIN + slot_lvl * 60, unit="m")
    out.index = pd.DatetimeIndex(start_et).tz_convert("UTC")
    out.index.name = "timestamp"
    return out[BAR_COLUMNS]


def daily_from_intraday(df_intraday: pd.DataFrame) -> pd.DataFrame:
    """Session bars from RTH intraday bars (used when native daily bars are unavailable)."""
    df = filter_rth(df_intraday.sort_index())
    if df.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    work = df.copy()
    if "vwap" not in work:
        work["vwap"] = work["close"]
    if "trade_count" not in work:
        work["trade_count"] = np.nan
    work["_pv"] = work["vwap"] * work["volume"]
    work["_d"] = df.index.tz_convert(TZ_ET).normalize().tz_localize(None)
    g = work.groupby("_d", sort=True)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
        "trade_count": g["trade_count"].sum(min_count=1), "_pv": g["_pv"].sum(),
    })
    out["vwap"] = np.where(out["volume"] > 0, out["_pv"] / out["volume"].replace(0, np.nan), out["close"])
    out.index.name = "date"
    return out[BAR_COLUMNS]


def _to_utc_index(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(idx))
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")


def normalize_daily_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Vendor / CSV daily rows -> BAR_COLUMNS indexed by session date, on a dividend-adjusted basis when the
    source allows it (adjOpen..adjClose columns, or OHLC scaled by Adj Close / Close)."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "").replace("_", "") for c in df.columns]
    if "date" not in df.columns:
        raise ValueError("daily history needs a Date column")
    idx = pd.DatetimeIndex(pd.to_datetime(df["date"], errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_convert(TZ_ET).tz_localize(None)
    num = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in df.columns if c != "date"}
    if all(f"adj{c}" in num for c in ("open", "high", "low", "close")):
        o, h, l, c = (num[f"adj{k}"] for k in ("open", "high", "low", "close"))
    else:
        o, h, l, c = (num[k] for k in ("open", "high", "low", "close"))
        if "adjclose" in num:
            k = np.where(c > 0, num["adjclose"] / np.where(c > 0, c, 1.0), 1.0)
            o, h, l, c = o * k, h * k, l * k, c * k
    out = pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                        "volume": num.get("volume", np.full(len(df), np.nan)), "trade_count": np.nan, "vwap": c},
                       index=idx.normalize())
    out.index.name = "date"
    out = out[out.index.notna()].dropna(subset=["open", "high", "low", "close"])
    return out[~out.index.duplicated(keep="last")].sort_index()[BAR_COLUMNS]


def splice_daily(older: pd.DataFrame, newer: pd.DataFrame) -> pd.DataFrame:
    """Prepend `older` to `newer` after scaling it onto `newer`'s price basis.

    ratio = median(newer.close / older.close) over their first (up to 10) common sessions, so the join is
    continuous whatever split / dividend basis the older source used; volume is scaled inversely to keep
    dollar volume. Rows of `newer` always win where both exist.
    """
    if newer is None or newer.empty:
        return older
    if older is None or older.empty:
        return newer
    common = older.index.intersection(newer.index)[:OVERLAP_DAYS]
    ratio = 1.0
    if len(common):
        r = (newer.loc[common, "close"].astype(float) / older.loc[common, "close"].astype(float)).median()
        if np.isfinite(r) and r > 0:
            ratio = float(r)
    else:
        logger.warning("daily splice: no overlapping session between the two segments - joined without re-basing")
    head = older.loc[older.index < newer.index.min()].copy()
    if head.empty:
        return newer
    for c in ("open", "high", "low", "close", "vwap"):
        if c in head:
            head[c] = head[c].astype(float) * ratio
    if "volume" in head:
        head["volume"] = head["volume"].astype(float) / ratio
    out = pd.concat([head, newer]).sort_index()
    return out[~out.index.duplicated(keep="last")]


def fetch_fmp_daily(symbol: str, start, end, fmp_key: str) -> pd.DataFrame:
    """Daily OHLCV from Financial Modeling Prep (dividend-adjusted when the plan serves it)."""
    import requests

    params = {"from": pd.Timestamp(start).strftime("%Y-%m-%d"), "to": pd.Timestamp(end).strftime("%Y-%m-%d"),
              "apikey": fmp_key}
    for url, symbol_as_param in FMP_EOD_ENDPOINTS:
        try:
            r = requests.get(url.format(symbol=symbol), params={**params, **({"symbol": symbol} if symbol_as_param else {})},
                             timeout=20)
            if r.status_code != 200:
                continue
            payload = r.json()
            rows = payload.get("historical", []) if isinstance(payload, dict) else payload
            df = normalize_daily_ohlcv(pd.DataFrame(rows)) if rows else pd.DataFrame(columns=BAR_COLUMNS)
            if not df.empty:
                return df
        except Exception as e:
            logger.warning("[%s] FMP daily history failed on %s: %s", symbol, url.split("/")[-1], e)
    return pd.DataFrame(columns=BAR_COLUMNS)


def _session_bounds(start, end) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Date-like start/end -> [start 00:00 ET, (end + 1 day) 00:00 ET) in UTC."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    s = (s.tz_convert(TZ_ET) if s.tz is not None else s.tz_localize(TZ_ET)).normalize()
    e = (e.tz_convert(TZ_ET) if e.tz is not None else e.tz_localize(TZ_ET)).normalize() + pd.Timedelta(days=1)
    return s.tz_convert("UTC"), e.tz_convert("UTC")


# --------------------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------------------
class AlpacaLoader:
    def __init__(self, api_key: Optional[str], secret_key: Optional[str], cache_dir: Path,
                 feed: str = "sip", adjustment: str = "all", offline: bool = False,
                 intraday_minutes: int = 30, max_retries: int = 4, chunk_days: int = 180,
                 fmp_key: Optional[str] = None, alpaca_daily_start: str = ALPACA_DAILY_HISTORY_START,
                 read_dirs: Optional[Iterable] = None) -> None:
        # v2: `cache_dir` is the only directory ever written; `read_dirs` (e.g. the shared v1 cache) are read-only
        # fallbacks for files the writable dir does not hold. Nothing is ever written into a read dir.
        self.read_dirs = [Path(d) for d in (read_dirs or []) if Path(d).resolve() != Path(cache_dir).resolve()]
        self.fmp_key = fmp_key                                       # pre-2016 daily fallback (extended history only)
        self.alpaca_daily_start = pd.Timestamp(alpaca_daily_start)
        self.api_key = api_key
        self.secret_key = secret_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.feed = feed.lower()
        self.adjustment = adjustment.lower()
        self.offline = offline
        self.intraday_minutes = intraday_minutes
        self.max_retries = max_retries
        self.chunk_days = chunk_days
        self._client = None
        self._manifest_path = self.cache_dir / "_manifest.json"
        self._own_manifest = self._read_manifest()
        self._manifest = {}
        for d in reversed(self.read_dirs):          # read-only manifests first; the writable dir's entries win
            mp = d / "_manifest.json"
            if mp.is_file():
                try:
                    self._manifest.update(json.loads(mp.read_text()))
                except Exception as e:
                    logger.warning("read-only cache manifest %s unreadable (%s); ignoring it", mp, e)
        self._manifest.update(self._own_manifest)

    # ---------------- manifest ----------------
    def _read_manifest(self) -> dict:
        if self._manifest_path.is_file():
            try:
                return json.loads(self._manifest_path.read_text())
            except Exception as e:  # corrupt manifest -> rebuild lazily
                logger.warning("cache manifest unreadable (%s); ignoring it", e)
        return {}

    def _write_manifest(self) -> None:
        tmp = self._manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._own_manifest, indent=1, sort_keys=True))
        tmp.replace(self._manifest_path)

    # ---------------- client ----------------
    @property
    def client(self):
        if self._client is None:
            if not self.api_key or not self.secret_key:
                raise RuntimeError("ALPACA_API_KEY / ALPACA_SECRET_KEY not set (checked project and parent .env)")
            from alpaca.data.historical import StockHistoricalDataClient
            self._client = StockHistoricalDataClient(self.api_key, self.secret_key)
        return self._client

    def _request(self, symbol: str, timeframe: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        tf = TimeFrame.Day if timeframe == "1D" else TimeFrame(self.intraday_minutes, TimeFrameUnit.Minute)
        req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf, start=start.to_pydatetime(),
                               end=end.to_pydatetime(), feed=DataFeed(self.feed),
                               adjustment=Adjustment(self.adjustment))
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            try:
                res = self.client.get_stock_bars(req).df
                break
            except Exception as e:
                if attempt == self.max_retries:
                    raise
                logger.warning("[%s %s] request failed (%s); retry %d/%d in %.0fs",
                               symbol, timeframe, e, attempt, self.max_retries - 1, delay)
                time.sleep(delay)
                delay *= 2
        if res is None or res.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)
        if isinstance(res.index, pd.MultiIndex):
            lvl = res.index.get_level_values(0)
            res = res[lvl == symbol].droplevel(0)
        res.index = _to_utc_index(res.index)
        return res[[c for c in BAR_COLUMNS if c in res.columns]].sort_index()

    def _fetch_range(self, symbol: str, timeframe: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        if self.offline:
            raise RuntimeError("offline mode: refusing to call the Alpaca API")
        if timeframe == "1D":
            raw = self._request(symbol, "1D", start, end)
            return self._normalize_daily(raw)
        pieces = []
        cur = start
        while cur < end:
            nxt = min(cur + pd.Timedelta(days=self.chunk_days), end)
            pieces.append(self._request(symbol, "1H", cur, nxt))
            cur = nxt
        raw = pd.concat([p for p in pieces if not p.empty]) if any(not p.empty for p in pieces) else pd.DataFrame(columns=BAR_COLUMNS)
        if raw.empty:
            return raw
        raw = raw[~raw.index.duplicated(keep="last")].sort_index()
        return aggregate_rth_hourly(raw)

    @staticmethod
    def _normalize_daily(raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)
        out = raw.copy()
        out.index = _to_utc_index(out.index).tz_convert(TZ_ET).normalize().tz_localize(None)
        out.index.name = "date"
        return out[~out.index.duplicated(keep="last")].sort_index()

    # ---------------- cache I/O ----------------
    def _cache_path(self, symbol: str, timeframe: str, cache_tag: Optional[str] = None) -> Path:
        """The WRITABLE cache file (version_2/data/cache in v2)."""
        return self.cache_dir / f"{symbol.upper()}_{timeframe}{'_' + cache_tag if cache_tag else ''}.parquet"

    def _read_path(self, symbol: str, timeframe: str, cache_tag: Optional[str] = None) -> Path:
        """Where the cached file is READ from: the writable dir if it holds it, else the first read-only dir that does
        (falls back to the writable path, which then simply does not exist)."""
        own = self._cache_path(symbol, timeframe, cache_tag)
        if own.is_file():
            return own
        for d in self.read_dirs:
            p = d / own.name
            if p.is_file():
                return p
        return own

    @staticmethod
    def _read_parquet(path: Path, timeframe: str) -> pd.DataFrame:
        df = pd.read_parquet(path)
        if timeframe == "1D":
            idx = pd.DatetimeIndex(pd.to_datetime(df.index))
            if idx.tz is not None:
                idx = idx.tz_convert(TZ_ET).tz_localize(None)
            df.index = idx.normalize()
            df.index.name = "date"
        else:
            df.index = _to_utc_index(df.index)
            df.index.name = "timestamp"
        return df.sort_index()

    def _slice(self, df: pd.DataFrame, timeframe: str, s_utc: pd.Timestamp, e_utc: pd.Timestamp) -> pd.DataFrame:
        if df.empty:
            return df
        if timeframe == "1D":
            s = s_utc.tz_convert(TZ_ET).tz_localize(None)
            e = e_utc.tz_convert(TZ_ET).tz_localize(None)
            return df.loc[(df.index >= s) & (df.index < e)]
        return df.loc[(df.index >= s_utc) & (df.index < e_utc)]

    def _save(self, key: str, path: Path, df: pd.DataFrame, cov_s: pd.Timestamp, cov_e: pd.Timestamp) -> None:
        df.to_parquet(path)
        self._manifest[key] = {
            "feed": self.feed, "adjustment": self.adjustment,
            "covered_start": cov_s.isoformat(), "covered_end": cov_e.isoformat(),
            "rows": int(len(df)), "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._own_manifest[key] = self._manifest[key]
        self._write_manifest()

    # ---------------- public API ----------------
    def get_bars(self, symbol: str, timeframe: str, start, end, refresh: bool = False,
                 cache_tag: Optional[str] = None) -> pd.DataFrame:
        """cache_tag selects a separate cache namespace ({SYMBOL}_{TF}_{TAG}.parquet + its own manifest entry);
        None is the standard cache every existing run uses."""
        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"timeframe must be one of {SUPPORTED_TIMEFRAMES}")
        symbol = symbol.upper()
        key = f"{symbol}_{timeframe}" + (f"_{cache_tag}" if cache_tag else "")
        path = self._cache_path(symbol, timeframe, cache_tag)        # writes go here only
        rpath = self._read_path(symbol, timeframe, cache_tag)        # reads may come from a read-only dir
        s_utc, e_utc = _session_bounds(start, end)
        now = pd.Timestamp.now(tz="UTC")
        e_req = min(e_utc, now.floor("min") - pd.Timedelta(minutes=16))  # SIP: last 15 min not queryable
        entry = self._manifest.get(key)

        if rpath.is_file() and not refresh:
            cached = self._read_parquet(rpath, timeframe)
            if self.offline:
                return self._slice(cached, timeframe, s_utc, e_utc)
            if entry and entry.get("feed") == self.feed and entry.get("adjustment") == self.adjustment:
                cov_s = pd.Timestamp(entry["covered_start"])
                cov_e = pd.Timestamp(entry["covered_end"])
                need_head = s_utc < cov_s
                need_tail = e_req > cov_e
                if not need_head and not need_tail:
                    return self._slice(cached, timeframe, s_utc, e_utc)
                merged = cached
                if need_tail:
                    tail_start = cov_e - pd.Timedelta(days=OVERLAP_DAYS)
                    tail = self._fetch_range(symbol, timeframe, tail_start, e_req)
                    if not self._overlap_consistent(cached, tail):
                        logger.info("[%s] history re-adjusted since last fetch -> full refetch", key)
                        return self._full_fetch(symbol, timeframe, key, path, min(s_utc, cov_s), e_req, s_utc, e_utc)
                    merged = pd.concat([merged, tail])
                if need_head:
                    head = self._fetch_range(symbol, timeframe, s_utc, cov_s)
                    merged = pd.concat([head, merged])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                self._save(key, path, merged, min(s_utc, cov_s), max(e_req, cov_e))
                return self._slice(merged, timeframe, s_utc, e_utc)
            logger.info("[%s] cache has different feed/adjustment or no manifest entry -> refetch", key)
        elif self.offline:
            logger.warning("[%s] offline and not cached -> skipped", key)
            return pd.DataFrame(columns=BAR_COLUMNS)
        return self._full_fetch(symbol, timeframe, key, path, s_utc, e_req, s_utc, e_utc)

    def _full_fetch(self, symbol, timeframe, key, path, f_start, f_end, s_utc, e_utc) -> pd.DataFrame:
        logger.info("[%s] fetching %s SIP bars %s -> %s", key, self.adjustment, f_start.date(), f_end.date())
        df = self._fetch_range(symbol, timeframe, f_start, f_end)
        if df.empty:
            logger.warning("[%s] Alpaca returned no bars", key)
            return df
        self._save(key, path, df, f_start, f_end)
        return self._slice(df, timeframe, s_utc, e_utc)

    @staticmethod
    def _overlap_consistent(cached: pd.DataFrame, tail: pd.DataFrame) -> bool:
        common = cached.index.intersection(tail.index)
        if len(common) == 0:
            return True
        a = cached.loc[common, "close"].astype(float)
        b = tail.loc[common, "close"].astype(float)
        rel = ((a - b).abs() / b.abs().replace(0, np.nan)).max()
        return bool(not np.isfinite(rel) or rel <= OVERLAP_TOLERANCE)

    def get_universe(self, symbols: Iterable[str], timeframe: str, start, end,
                     refresh: bool = False) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        symbols = list(dict.fromkeys(s.upper() for s in symbols))
        for i, sym in enumerate(symbols, 1):
            try:
                df = self.get_bars(sym, timeframe, start, end, refresh=refresh)
            except Exception as e:
                logger.error("[%d/%d] %s %s failed: %s", i, len(symbols), sym, timeframe, e)
                continue
            if df is not None and not df.empty:
                out[sym] = df
            else:
                logger.warning("[%d/%d] %s %s: no data", i, len(symbols), sym, timeframe)
        logger.info("loaded %d/%d symbols at %s", len(out), len(symbols), timeframe)
        return out

    # ---------------- extended daily history (own cache namespace) ----------------
    def _older_daily(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp, refresh: bool) -> pd.DataFrame:
        """Daily bars from before Alpaca's history: user CSV, then the cached / fetched FMP segment."""
        csv = self.cache_dir / "ext_daily" / f"{symbol}.csv"
        for d in self.read_dirs:
            if not csv.is_file() and (d / "ext_daily" / f"{symbol}.csv").is_file():
                csv = d / "ext_daily" / f"{symbol}.csv"
        if csv.is_file():
            try:
                df = normalize_daily_ohlcv(pd.read_csv(csv))
                logger.info("[%s] pre-%s dailies from %s (%d rows)", symbol, self.alpaca_daily_start.year, csv.name, len(df))
                return df.loc[(df.index >= start) & (df.index <= end)]
            except Exception as e:
                logger.warning("[%s] could not read %s: %s", symbol, csv, e)
        path = self._cache_path(symbol, "1D", PRE_TAG)
        rpath = self._read_path(symbol, "1D", PRE_TAG)
        key = f"{symbol}_1D_{PRE_TAG}"
        entry = self._manifest.get(key)
        if rpath.is_file() and not refresh:
            cached = self._read_parquet(rpath, "1D")
            covered = entry is not None and pd.Timestamp(entry["covered_start"]).tz_localize(None) <= start
            if self.offline or covered or not self.fmp_key:
                return cached.loc[(cached.index >= start) & (cached.index <= end)]
        if self.offline or not self.fmp_key:
            return pd.DataFrame(columns=BAR_COLUMNS)
        df = fetch_fmp_daily(symbol, start, end, self.fmp_key)
        if df.empty:
            logger.warning("[%s] no pre-%s daily history from the fallback source", symbol, self.alpaca_daily_start.year)
            return df
        self._save(key, path, df, pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))
        self._manifest[key]["source"] = "fmp"
        self._write_manifest()
        return df

    def get_daily_history(self, symbol: str, start, end, refresh: bool = False) -> pd.DataFrame:
        """Extended 1D bars [start, end] for crisis tests. Never reads or writes {SYMBOL}_1H; writes only
        {SYMBOL}_1D_EXT (Alpaca, 2016+) and {SYMBOL}_1D_PRE (fallback). See the module docstring."""
        symbol = symbol.upper()
        start_ts, end_ts = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        a_start = max(start_ts, self.alpaca_daily_start)
        df = pd.DataFrame(columns=BAR_COLUMNS)
        ext_cached = self._read_path(symbol, "1D", EXT_TAG).is_file()
        if a_start <= end_ts and (ext_cached or not self.offline):
            try:
                df = self.get_bars(symbol, "1D", a_start, end_ts, refresh=refresh, cache_tag=EXT_TAG)
            except Exception as e:
                logger.warning("[%s] extended daily history unavailable from Alpaca (%s)", symbol, e)
        std = self._read_path(symbol, "1D")
        if std.is_file():       # standard cache, read-only: fills in when Alpaca is unreachable (offline, no keys)
            cached = self._read_parquet(std, "1D")
            cached = cached.loc[(cached.index >= start_ts) & (cached.index <= end_ts)]
            if df.empty:
                df = cached
            elif not cached.empty and cached.index.min() < df.index.min():
                df = splice_daily(cached, df)
        first = df.index.min() if not df.empty else None
        if first is None or start_ts < first - pd.Timedelta(days=7):
            older = self._older_daily(symbol, start_ts, (first if first is not None else end_ts)
                                      + pd.Timedelta(days=2 * OVERLAP_DAYS), refresh)
            if older is not None and not older.empty:
                df = splice_daily(older, df)
        if df.empty:
            return df
        return df.loc[(df.index >= start_ts) & (df.index <= end_ts)]

    def get_daily_universe(self, symbols: Iterable[str], start, end, refresh: bool = False,
                           warn_short: bool = True) -> Dict[str, pd.DataFrame]:
        """get_daily_history for a list of symbols; symbols without any history are skipped.
        warn_short=False silences the "history starts later than requested" warning (warm-up top-ups)."""
        out: Dict[str, pd.DataFrame] = {}
        symbols = list(dict.fromkeys(s.upper() for s in symbols))
        short = []
        for sym in symbols:
            try:
                df = self.get_daily_history(sym, start, end, refresh=refresh)
            except Exception as e:
                logger.error("%s extended 1D failed: %s", sym, e)
                continue
            if df is None or df.empty:
                logger.info("%s: no daily history available - skipped", sym)
                continue
            out[sym] = df
            if df.index.min() > pd.Timestamp(start).normalize() + pd.Timedelta(days=7):
                short.append(f"{sym} from {df.index.min().date()}")
        logger.info("loaded %d/%d symbols at 1D (extended history)", len(out), len(symbols))
        if short and warn_short:
            logger.warning("1D history starts later than the requested %s for %d symbols (%s%s). Offline runs only "
                           "see what is cached; run online once (Alpaca serves 2016+, older needs FMP_API_KEY or "
                           "data/cache/ext_daily/<SYMBOL>.csv).", pd.Timestamp(start).date(), len(short),
                           ", ".join(short[:4]), ", ..." if len(short) > 4 else "")
        return out


CBOE_VIX_CSV_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
FRED_VIX_URL = "https://api.stlouisfed.org/fred/series/observations"
FMP_VIX_URL = "https://financialmodelingprep.com/api/v3/historical-price-full/%5EVIX"


def load_vix_daily(cache_path: Path, fred_key: Optional[str] = None,
                   fmp_key: Optional[str] = None, refresh: bool = False,
                   read_fallback: Optional[Path] = None) -> pd.DataFrame:
    """Load daily VIX close and 20-day rolling Z-score from cache or fetch from CBOE / FRED / FMP.
    v2: `cache_path` is the writable file; `read_fallback` (the shared v1 file) is read when it does not exist."""
    import io
    import requests

    cache_path = Path(cache_path)
    src = cache_path if (cache_path.is_file() or read_fallback is None) else Path(read_fallback)
    if src.is_file() and not refresh:
        try:
            df = pd.read_parquet(src)
            idx = pd.DatetimeIndex(pd.to_datetime(df.index))
            if idx.tz is not None:
                idx = idx.tz_convert(TZ_ET).tz_localize(None)
            df.index = idx.normalize()
            df.index.name = "date"
            logger.info("loaded %d daily VIX records from %s", len(df), src)
            return df.sort_index()
        except Exception as e:
            logger.warning("failed to read VIX cache (%s); refetching", e)

    vix_df: Optional[pd.DataFrame] = None

    # 1. Primary source: CBOE official VIX daily history CSV
    try:
        r = requests.get(CBOE_VIX_CSV_URL, timeout=15)
        if r.status_code == 200 and "CLOSE" in r.text:
            raw = pd.read_csv(io.StringIO(r.text))
            raw.columns = [c.strip().lower() for c in raw.columns]
            raw["date"] = pd.to_datetime(raw["date"], format="%m/%d/%Y", errors="coerce").dt.normalize()
            raw = raw.dropna(subset=["date", "close"]).set_index("date").sort_index()
            raw = raw[~raw.index.duplicated(keep="last")]
            vix_df = pd.DataFrame({
                "vix_open": pd.to_numeric(raw.get("open", raw["close"]), errors="coerce"),
                "vix_high": pd.to_numeric(raw.get("high", raw["close"]), errors="coerce"),
                "vix_low": pd.to_numeric(raw.get("low", raw["close"]), errors="coerce"),
                "vix_close": pd.to_numeric(raw["close"], errors="coerce"),
            }, index=raw.index)
    except Exception as e:
        logger.warning("CBOE VIX fetch failed: %s", e)

    # 2. Fallback: FRED VIXCLS
    if (vix_df is None or vix_df.empty) and fred_key:
        try:
            params = {"series_id": "VIXCLS", "api_key": fred_key, "file_type": "json", "observation_start": "2019-01-01"}
            r = requests.get(FRED_VIX_URL, params=params, timeout=15)
            if r.status_code == 200:
                obs = r.json().get("observations", [])
                rows = []
                for o in obs:
                    val = pd.to_numeric(o.get("value"), errors="coerce")
                    if pd.notna(val):
                        rows.append({"date": pd.Timestamp(o["date"]).normalize(), "vix_close": float(val)})
                if rows:
                    vix_df = pd.DataFrame(rows).set_index("date").sort_index()
                    vix_df["vix_open"] = vix_df["vix_close"]
                    vix_df["vix_high"] = vix_df["vix_close"]
                    vix_df["vix_low"] = vix_df["vix_close"]
        except Exception as e:
            logger.warning("FRED VIXCLS fetch failed: %s", e)

    # 3. Fallback: FMP ^VIX
    if (vix_df is None or vix_df.empty) and fmp_key:
        try:
            r = requests.get(FMP_VIX_URL, params={"from": "2019-01-01", "apikey": fmp_key}, timeout=15)
            if r.status_code == 200:
                hist = r.json().get("historical", [])
                if hist:
                    raw = pd.DataFrame(hist)
                    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
                    raw = raw.set_index("date").sort_index()
                    vix_df = pd.DataFrame({
                        "vix_open": pd.to_numeric(raw.get("open", raw["close"]), errors="coerce"),
                        "vix_high": pd.to_numeric(raw.get("high", raw["close"]), errors="coerce"),
                        "vix_low": pd.to_numeric(raw.get("low", raw["close"]), errors="coerce"),
                        "vix_close": pd.to_numeric(raw["close"], errors="coerce"),
                    }, index=raw.index)
        except Exception as e:
            logger.warning("FMP VIX fetch failed: %s", e)

    if vix_df is None or vix_df.empty:
        logger.warning("could not fetch VIX history from any source; returning empty frame")
        return pd.DataFrame(columns=["vix_open", "vix_high", "vix_low", "vix_close", "vix_level", "vix_zscore_20d"])

    vix_df = vix_df.dropna(subset=["vix_close"]).sort_index()
    vix_df["vix_level"] = vix_df["vix_close"]
    mu_20 = vix_df["vix_close"].rolling(20, min_periods=10).mean()
    sd_20 = vix_df["vix_close"].rolling(20, min_periods=10).std().replace(0.0, np.nan)
    vix_df["vix_zscore_20d"] = ((vix_df["vix_close"] - mu_20) / sd_20).fillna(0.0)
    vix_df.index.name = "date"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    vix_df.to_parquet(tmp)
    tmp.replace(cache_path)
    logger.info("saved %d daily VIX records to %s", len(vix_df), cache_path)
    return vix_df


# --------------------------------------------------------------------------------------
# External / point-in-time universe files
# --------------------------------------------------------------------------------------
UNIVERSE_FILE_COLUMNS = ("symbol", "sector_etf", "start_date", "end_date")


def load_universe_file(path) -> pd.DataFrame:
    """Read a universe CSV: one row per membership window.

    Columns (case-insensitive): symbol (required); sector_etf (optional, the ETF the scanner detrends against and
    the sector bucket of the portfolio caps); start_date / end_date (optional, inclusive; blank = open-ended).
    A symbol may have several rows (left and re-joined an index). Windows let a historical constituent list be
    replayed point-in-time, so a backtest only trades a name while it was actually a member (no survivorship).
    """
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "symbol" not in df.columns:
        raise ValueError(f"{path}: universe file needs a 'symbol' column (got {list(df.columns)})")
    for c in UNIVERSE_FILE_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df[df["symbol"].ne("") & df["symbol"].ne("NAN")].copy()
    df["sector_etf"] = df["sector_etf"].where(df["sector_etf"].notna(), None)
    df["sector_etf"] = df["sector_etf"].map(lambda v: str(v).strip().upper() if v else None)
    for c in ("start_date", "end_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    bad = df["start_date"].notna() & df["end_date"].notna() & (df["start_date"] > df["end_date"])
    if bad.any():
        raise ValueError(f"{path}: start_date after end_date for {df.loc[bad, 'symbol'].tolist()[:5]}")
    return df[list(UNIVERSE_FILE_COLUMNS)].reset_index(drop=True)


def universe_is_point_in_time(universe: pd.DataFrame) -> bool:
    return bool(universe["start_date"].notna().any() or universe["end_date"].notna().any())


def universe_member_mask(symbols, sessions, universe: pd.DataFrame) -> np.ndarray:
    """True where `sessions[i]` falls inside one of `symbols[i]`'s membership windows (inclusive)."""
    sym = pd.Series(symbols).astype(str).str.upper().to_numpy()
    sess = pd.to_datetime(pd.Series(sessions)).dt.normalize().to_numpy()
    out = np.zeros(len(sym), dtype=bool)
    lo_default, hi_default = np.datetime64("1900-01-01"), np.datetime64("2262-01-01")
    for s_, g in universe.groupby("symbol"):
        idx = np.flatnonzero(sym == s_)
        if idx.size == 0:
            continue
        for row in g.itertuples(index=False):
            lo = np.datetime64(row.start_date) if pd.notna(row.start_date) else lo_default
            hi = np.datetime64(row.end_date) if pd.notna(row.end_date) else hi_default
            out[idx] |= (sess[idx] >= lo) & (sess[idx] <= hi)
    return out
