"""
Project Trident - optional point-in-time solvency snapshot (Financial Modeling Prep).

Used only by the long-term NLP shield (prompt "v2_longterm") as one extra line of prompt context for
single stocks. Everything is optional: without FMP_API_KEY, offline without a cache, or for an ETF,
snapshot() returns None and the prompt says "not available".

Point-in-time rule: a quarter is visible only if it was FILED strictly before the as-of timestamp
(acceptedDate, else filingDate + 1 day, else fiscal period end + 75 days as a conservative stand-in).
The fiscal period end alone is never used - the report comes out weeks later.

Cache: data/cache/fmp_fundamentals.parquet, one row per (symbol, fiscal period end).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FMP_STATEMENT_BASES = ("https://financialmodelingprep.com/stable/{stmt}",          # current API: ?symbol=
                       "https://financialmodelingprep.com/api/v3/{stmt}/{symbol}")  # legacy subscriptions
STATEMENTS = ("balance-sheet-statement", "income-statement", "cash-flow-statement")
FIELDS = ["cashAndShortTermInvestments", "cashAndCashEquivalents", "totalCurrentAssets", "totalCurrentLiabilities",
          "shortTermDebt", "totalDebt", "totalStockholdersEquity", "revenue", "operatingIncome", "ebitda",
          "interestExpense", "netIncome", "freeCashFlow"]
FLOW_FIELDS = ["revenue", "operatingIncome", "ebitda", "interestExpense", "netIncome", "freeCashFlow"]
COLUMNS = ["symbol", "period_end", "known_at"] + FIELDS
REPORT_LAG_DAYS = 75        # stand-in publication lag when the vendor row carries no filing date


def known_at(row: Dict) -> pd.Timestamp:
    """UTC timestamp from which a statement row may be used."""
    acc = row.get("acceptedDate")
    if acc:
        ts = pd.to_datetime(acc, errors="coerce", utc=True)     # SEC acceptance times (taken as UTC: early by a
        if pd.notna(ts):                                         # few hours at most, still after the fiscal period)
            return ts
    filed = row.get("filingDate") or row.get("fillingDate")     # the legacy API spells it "fillingDate"
    if filed:
        ts = pd.to_datetime(filed, errors="coerce", utc=True)
        if pd.notna(ts):
            return ts + pd.Timedelta(days=1)
    return pd.to_datetime(row.get("date"), utc=True) + pd.Timedelta(days=REPORT_LAG_DAYS)


def merge_statements(symbol: str, statements: Dict[str, List[Dict]]) -> pd.DataFrame:
    """Vendor rows of the three quarterly statements -> one row per fiscal period end."""
    by_period: Dict[pd.Timestamp, Dict] = {}
    for rows in statements.values():
        for r in rows or []:
            end = pd.to_datetime(r.get("date"), errors="coerce")
            if pd.isna(end):
                continue
            rec = by_period.setdefault(end.normalize(), {"symbol": symbol, "period_end": end.normalize(),
                                                         "known_at": known_at(r)})
            rec["known_at"] = max(rec["known_at"], known_at(r))      # usable once every statement is out
            for f in FIELDS:
                if f in r and r[f] is not None:
                    rec[f] = pd.to_numeric(r[f], errors="coerce")
    if not by_period:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(list(by_period.values()))
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[COLUMNS].sort_values("period_end").reset_index(drop=True)


class FundamentalsLoader:
    def __init__(self, fmp_key: Optional[str], cache_path: Path, offline: bool = False, quarters: int = 80,
                 read_fallback: Optional[Path] = None) -> None:
        self.read_fallback = Path(read_fallback) if read_fallback else None   # v2: read-only shared copy
        self.fmp_key = fmp_key
        self.cache_path = Path(cache_path)
        self.offline = offline
        self.quarters = quarters
        self._cache = self._load()
        self._tried: set = set()

    def _load(self) -> pd.DataFrame:
        src = self.cache_path
        if not src.is_file() and self.read_fallback is not None and self.read_fallback.is_file():
            src = self.read_fallback
        if src.is_file():
            try:
                df = pd.read_parquet(src)
                df["known_at"] = pd.to_datetime(df["known_at"], utc=True)
                df["period_end"] = pd.to_datetime(df["period_end"])
                return df
            except Exception as e:
                logger.warning("failed to read fundamentals cache (%s); starting fresh", e)
        return pd.DataFrame(columns=COLUMNS)

    def _save(self) -> None:
        if self._cache.empty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        self._cache.to_parquet(tmp, index=False)
        tmp.replace(self.cache_path)

    def _fetch(self, symbol: str) -> pd.DataFrame:
        import requests

        statements: Dict[str, List[Dict]] = {}
        for stmt in STATEMENTS:
            for base in FMP_STATEMENT_BASES:
                params = {"period": "quarter", "limit": self.quarters, "apikey": self.fmp_key}
                if "{symbol}" not in base:
                    params["symbol"] = symbol
                try:
                    r = requests.get(base.format(stmt=stmt, symbol=symbol), params=params, timeout=20)
                    if r.status_code == 200 and isinstance(r.json(), list) and r.json():
                        statements[stmt] = r.json()
                        break
                except Exception as e:
                    logger.debug("[%s] FMP %s failed: %s", symbol, stmt, e)
        return merge_statements(symbol, statements)

    def history(self, symbol: str) -> pd.DataFrame:
        """All cached quarters of one symbol (fetched once per run when a key is available)."""
        symbol = symbol.upper()
        have = self._cache[self._cache["symbol"] == symbol]
        if have.empty and self.fmp_key and not self.offline and symbol not in self._tried:
            self._tried.add(symbol)
            got = self._fetch(symbol)
            if not got.empty:
                self._cache = got if self._cache.empty else pd.concat([self._cache, got], ignore_index=True)
                self._save()
                have = got
        return have

    def snapshot(self, symbol: str, asof) -> Optional[Dict[str, float]]:
        """Solvency ratios from the last quarter filed strictly before `asof`, flows as trailing four quarters."""
        hist = self.history(symbol)
        if hist.empty:
            return None
        asof = pd.Timestamp(asof)
        asof = asof.tz_localize("UTC") if asof.tzinfo is None else asof.tz_convert("UTC")
        seen = hist[hist["known_at"] < asof].sort_values("period_end")
        if seen.empty:
            return None
        last = seen.iloc[-1]
        ttm = seen.tail(4)[FLOW_FIELDS].apply(pd.to_numeric, errors="coerce")
        flows = ttm.sum(min_count=4)          # NaN unless four filed quarters are available

        def val(x) -> float:
            return float(x) if x is not None and np.isfinite(x) else float("nan")

        def ratio(a, b) -> float:
            a, b = val(a), val(b)
            return a / b if np.isfinite(a) and np.isfinite(b) and b != 0 else float("nan")

        cash = last.get("cashAndShortTermInvestments")
        if cash is None or not np.isfinite(cash):
            cash = last.get("cashAndCashEquivalents")
        net_debt = val(last.get("totalDebt")) - val(cash)
        return {
            "period_end": last["period_end"], "known_at": last["known_at"],
            "net_debt_to_ebitda": ratio(net_debt, flows["ebitda"]) if val(flows["ebitda"]) > 0 else float("nan"),
            "ebitda_positive": float(val(flows["ebitda"]) > 0) if np.isfinite(val(flows["ebitda"])) else float("nan"),
            "interest_coverage": ratio(flows["operatingIncome"], abs(val(flows["interestExpense"]))),
            "current_ratio": ratio(last.get("totalCurrentAssets"), last.get("totalCurrentLiabilities")),
            "cash_to_short_term_debt": ratio(cash, last.get("shortTermDebt")),
            "fcf_margin": ratio(flows["freeCashFlow"], flows["revenue"]),
            "net_cash": float(net_debt < 0) if np.isfinite(net_debt) else float("nan"),
            "negative_equity": float(val(last.get("totalStockholdersEquity")) < 0)
            if np.isfinite(val(last.get("totalStockholdersEquity"))) else float("nan"),
        }

    @staticmethod
    def describe(snap: Optional[Dict[str, float]]) -> str:
        """One anonymised line of ratios (no absolute amounts, dates or names) for the prompt."""
        if not snap:
            return "not available"
        parts = []

        def add(label, key, fmt):
            v = snap.get(key, float("nan"))
            if v is not None and np.isfinite(v):
                parts.append(f"{label} {fmt.format(v)}")
        if snap.get("net_cash") == 1.0:
            parts.append("net cash position")
        else:
            add("net debt / EBITDA", "net_debt_to_ebitda", "{:.1f}x")
        if snap.get("ebitda_positive") == 0.0:
            parts.append("trailing EBITDA negative")
        add("interest coverage", "interest_coverage", "{:.1f}x")
        add("current ratio", "current_ratio", "{:.2f}")
        add("cash / short-term debt", "cash_to_short_term_debt", "{:.1f}x")
        add("free-cash-flow margin", "fcf_margin", "{:.0%}")
        if snap.get("negative_equity") == 1.0:
            parts.append("shareholders' equity negative")
        return "; ".join(parts) if parts else "not available"
