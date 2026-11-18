"""
research/wide_universe_fetch.py - Recommendation #4, Step 1: build the survivorship-aware wide universe.

Run from the project root (online, with ALPACA_* and FMP_API_KEY in .env or ../.env):

    python research/wide_universe_fetch.py

Writes
------
    data/cache_wide/{SYMBOL}_1D.parquet + _manifest.json   isolated 1D SIP bars, 2018-10-01 -> 2026-10-30
    data/cache_wide/_fmp/*.json                            cached FMP constituent / delisting / profile payloads
    data/cache_wide/_fetch_state.json                      per-symbol fetch status (makes the run resumable)
    data/universe/wide_pit.csv          symbol,sector_etf,start_date,end_date  (main.py --universe-file)
                                        core 85 open-ended (byte-identical to the B1/B2 benchmarks), ex-85 point-in-time
    data/universe/wide_pit_strict.csv   same names, PIT windows applied to the core 85 too (survivorship sensitivity)
    data/universe/wide_pit_meta.csv     per-symbol audit trail: windows, selection score, bar source, coverage
    outputs/research/wide_universe/fetch_audit.json
    outputs/research/wide_universe/fetch.log

Isolation
---------
* data/cache/ is never written. The core 85, SPY and the 12 sector ETFs ({SYM}_1D.parquet + manifest entries) and
  vix_daily.parquet are COPIED into data/cache_wide/, so the 85 trade on byte-identical bars to B1/B2. A SHA-256 of
  every file under data/cache/ is taken before and after the run and recorded in the audit.
* New bars go only through AlpacaLoader(cache_dir=data/cache_wide, offline=False).
* Credentials are read through config.py and never printed; a logging filter redacts them from every log line.

Point-in-time pool
------------------
1. FMP current S&P 500 constituents + historical constituent changes -> membership windows over 2018-10-01 ->
   2026-10-30. A removed name (acquired, delisted, dropped) keeps its window up to the day before removal. Ticker
   renames (same-day remove/add with a rename reason or the same company name) are merged into one window.
   Fallbacks, recorded as `pit_source` in the audit: legacy v3 routes; FMP current list + a curated list of known
   removed large caps; a curated static list (flagged as survivorship-biased).
2. Sector: FMP GICS sector (constituent list, else company profile) -> one of the 12 config.SECTOR_ETFS
   (semiconductors -> SMH). The core 85 keep their config.UNIVERSE bucket.
3. Bars: Alpaca SIP 1D (adjustment="all"), else FMP EOD for delisted names Alpaca no longer serves
   (bar_source="fmp" in the meta file so the lab can exclude them), else counted as missing.

Selection rule (causal; fixed before any signal is scanned)
-----------------------------------------------------------
For each ex-85 name: selection_date = later of 2019-01-02 and its first membership start, pushed out until
--min-history sessions of bars exist. Score = median close*volume over the --sel-window (63) sessions before
selection_date. Eligible if score >= $50M and the last close before selection_date >= $10 (the _CONFLUENCE_COMMON
floors). Rank by score / SPY's dollar volume over the same sessions (removes market-wide volume drift). Take the
top --min-per-sector names in each of the 12 buckets, then fill by rank up to --max-new (default 215 -> 300 total).
Share-class duplicates (GOOG, FOX, NWS, ...) are excluded. Traded candidates still pass the scanner's own
point-in-time $50M / $10 floors at signal time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402  (loads .env from the project root, then the parent folder)
from data.alpaca_loader import (AlpacaLoader, fetch_fmp_daily, load_universe_file,  # noqa: E402
                                universe_is_point_in_time)

log = logging.getLogger("wide_fetch")

BASE_CACHE = Path(config.DATA_CACHE_DIR)            # read-only
UNIVERSE_DIR = ROOT / "data" / "universe"
OUT_DIR = ROOT / "outputs" / "research" / "wide_universe"
FMP_BASE = "https://financialmodelingprep.com"
TZ_ET = "America/New_York"

CORE: Dict[str, str] = dict(config.UNIVERSE)        # the 85 benchmark names -> sector ETF (unchanged)
SECTORS: List[str] = list(config.SECTOR_ETFS)       # the 12 sector buckets
REFERENCE: List[str] = [config.MARKET_BENCHMARK] + SECTORS
SECONDARY_SHARE_CLASSES = {"GOOG", "FOX", "NWS", "BRK.A", "BF.A", "LEN.B", "HEI.A", "UHAL.B", "MOG.B", "CWEN.A"}

SECTOR_NAME_TO_ETF = {
    "information technology": "XLK", "technology": "XLK",
    "communication services": "XLC", "communication": "XLC", "telecommunication services": "XLC",
    "consumer discretionary": "XLY", "consumer cyclical": "XLY",
    "consumer staples": "XLP", "consumer defensive": "XLP",
    "energy": "XLE",
    "financials": "XLF", "financial services": "XLF", "financial": "XLF",
    "health care": "XLV", "healthcare": "XLV",
    "industrials": "XLI",
    "materials": "XLB", "basic materials": "XLB",
    "real estate": "XLRE",
    "utilities": "XLU",
}

# Used ONLY when FMP constituent data is unavailable. Current (2025-era) liquid US large/mid caps: survivorship-
# biased by construction, so the audit flags it. The core 85 are removed from these lists at run time.
CURATED_CURRENT: Dict[str, List[str]] = {
    "XLK": ("PANW CRWD FTNT ANET SNPS CDNS ADSK WDAY PLTR DELL HPQ HPE APH MSI ROP IT CTSH FICO TEL GLW KEYS NTAP "
            "STX WDC SMCI JBL TYL PTC GDDY ZBRA FFIV AKAM EPAM GEN TRMB CDW DDOG APP ZS NET SNOW TEAM MDB HUBS").split(),
    "SMH": "ADI MRVL MCHP NXPI ON MPWR SWKS QRVO TER FSLR ENPH ENTG MKSI COHR LSCC AMKR ONTO RMBS SLAB CRUS".split(),
    "XLC": "CHTR TMUS EA TTWO WBD OMC FOXA NWSA LYV MTCH PINS SNAP RBLX ROKU TKO SIRI".split(),
    "XLY": ("TJX ORLY AZO CMG MAR HLT ABNB GM F ROST YUM DHI LEN PHM NVR EBAY ULTA DRI LVS WYNN MGM RCL CCL NCLH "
            "EXPE BBY TSCO DECK LULU POOL GPC KMX DPZ HAS RL TPR LKQ APTV DASH CVNA RIVN").split(),
    "XLF": ("SCHW CB PGR MMC AON ICE CME SPGI MCO PNC USB TFC COF AIG MET PRU AFL ALL TRV BK STT NTRS FITB MTB HBAN "
            "RF KEY CFG SYF AMP TROW BEN IVZ NDAQ MSCI FIS FI PYPL GPN KKR BX APO ARES HIG BRO AJG WRB CINF L RJF "
            "COIN HOOD").split(),
    "XLV": ("DHR BMY GILD VRTX REGN MDT SYK BSX ELV CI CVS HCA ZTS BDX EW IDXX IQV A HUM CNC MOH DXCM RMD BIIB MRNA "
            "ALGN BAX STE ZBH HOLX LH DGX WAT MTD COO PODD TECH CRL INCY VTRS CAH MCK COR GEHC HSIC").split(),
    "XLE": "MPC PSX VLO WMB KMI OKE HAL BKR DVN FANG CTRA APA EQT TRGP TPL LNG AR RRC".split(),
    "XLI": ("ADP ETN ITW EMR PH GD NOC LHX TDG CSX NSC FDX WM RSG CTAS PCAR CMI ROK AME FAST ODFL URI GWW JCI CARR "
            "OTIS TT IR XYL DOV SWK SNA PWR HWM AXON VRSK PAYX CPRT UBER DAL UAL LUV AAL TXT HII J LDOS MMM GEV WAB "
            "EFX BR").split(),
    "XLP": ("MDLZ MO CL KMB GIS KHC HSY KDP STZ SYY KR TGT DG DLTR EL CHD CLX MKC CAG SJM HRL TSN ADM BG MNST KVUE "
            "TAP BF.B CPB LW").split(),
    "XLU": "AEP D EXC SRE XEL PCG PEG ED WEC EIX ETR DTE AEE PPL FE CNP CMS ES AES NRG VST CEG ATO NI LNT EVRG PNW".split(),
    "XLB": "APD SHW ECL NUE DOW DD CTVA IP PPG VMC MLM ALB MOS CF STLD LYB IFF EMN CE PKG AVY BALL AMCR CLF AA".split(),
    "XLRE": ("O SPG PSA WELL CCI DLR VICI EXR AVB EQR CBRE CSGP IRM SBAC WY ARE INVH MAA ESS UDR KIM REG HST CPT BXP "
             "VTR FRT").split(),
}
# Known S&P 500 names acquired / failed / delisted inside the test window (fallback only). Window end = last bar.
CURATED_REMOVED: Dict[str, str] = {
    "ATVI": "XLC", "TWTR": "XLC", "DISCA": "XLC", "XLNX": "SMH", "MXIM": "SMH", "CTXS": "XLK", "FLIR": "XLK",
    "RHT": "XLK", "TSS": "XLK", "ANSS": "XLK", "JNPR": "XLK", "CERN": "XLV", "ALXN": "XLV", "VAR": "XLV",
    "ABMD": "XLV", "CTLT": "XLV", "CELG": "XLV", "WCG": "XLV", "AGN": "XLV", "NLSN": "XLI", "KSU": "XLI",
    "DRE": "XLRE", "PBCT": "XLF", "SIVB": "XLF", "FRC": "XLF", "DFS": "XLF", "ETFC": "XLF", "PXD": "XLE",
    "MRO": "XLE", "HES": "XLE", "APC": "XLE", "CXO": "XLE", "NBL": "XLE", "WBA": "XLP", "TIF": "XLY",
}

Window = Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]   # (start, end) inclusive; None = open-ended


# --------------------------------------------------------------------------------------
# Logging with secret redaction
# --------------------------------------------------------------------------------------
class _Redact(logging.Filter):
    def __init__(self, secrets: List[Optional[str]]) -> None:
        super().__init__()
        self.secrets = [s for s in secrets if s and len(s) >= 6]

    def scrub(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "***")
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if record.exc_info:
            msg += "\n" + "".join(traceback.format_exception(*record.exc_info))
            record.exc_info, record.exc_text = None, None
        record.msg, record.args = self.scrub(msg), None
        return True


_REDACTOR: Optional[_Redact] = None


def redact(text: str) -> str:
    return _REDACTOR.scrub(text) if _REDACTOR else text


def setup_logging(log_path: Path, secrets: List[Optional[str]]) -> None:
    global _REDACTOR
    _REDACTOR = _Redact(secrets)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="a", encoding="utf-8")):
        h.setFormatter(fmt)
        h.addFilter(_REDACTOR)
        root.addHandler(h)
    for noisy in ("urllib3", "alpaca", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def to_alpaca(sym) -> str:
    s = str(sym or "").strip().upper().replace("-", ".").replace("/", ".")
    return "" if s in ("", "NAN", "NONE") else s


def to_fmp(sym: str) -> str:
    return sym.replace(".", "-")


def parse_date(v) -> Optional[pd.Timestamp]:
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return None
    ts = pd.to_datetime(v, errors="coerce")
    if pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    return (ts.tz_convert(None) if ts.tz is not None else ts).normalize()


def fmt_date(ts: Optional[pd.Timestamp]) -> str:
    return "" if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


def map_sector(sector: Optional[str], industry: Optional[str] = None) -> Optional[str]:
    blob = f"{industry or ''} {sector or ''}".lower()
    if "semiconductor" in blob:
        return "SMH"
    return SECTOR_NAME_TO_ETF.get(str(sector or "").strip().lower())


def _norm_company(name) -> str:
    stop = {"inc", "corp", "corporation", "co", "company", "ltd", "plc", "the", "holdings", "holding", "group",
            "class", "a", "b", "c", "cl", "new", "nv", "sa", "lp", "llc", "incorporated"}
    toks = [t for t in re.sub(r"[^a-z0-9 ]", " ", str(name or "").lower()).split() if t not in stop]
    return " ".join(toks[:2])


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(d: Path) -> Dict[str, str]:
    return {str(p.relative_to(d)).replace("\\", "/"): sha256_file(p) for p in sorted(d.rglob("*")) if p.is_file()}


def tree_digest(h: Dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(h.items())).encode()).hexdigest()


def write_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, (set, tuple)):
            return sorted(o)
        return str(o)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")
    tmp.replace(path)


def read_daily(path: Path) -> pd.DataFrame:
    return AlpacaLoader._read_parquet(path, "1D")


# --------------------------------------------------------------------------------------
# FMP client: cached, retrying, never logs URLs or keys
# --------------------------------------------------------------------------------------
class FMPClient:
    def __init__(self, key: Optional[str], cache_dir: Path, refresh: bool = False, sleep: float = 0.25,
                 timeout: float = 25.0) -> None:
        self.key, self.cache_dir, self.refresh, self.sleep, self.timeout = key, cache_dir, refresh, sleep, timeout
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.status: Dict[str, str] = {}

    def _get(self, path: str, params: Optional[dict] = None):
        if not self.key:
            return None, "no_key"
        import requests
        q = {**(params or {}), "apikey": self.key}
        status, delay = "not_tried", 2.0
        for _ in range(4):
            try:
                r = requests.get(FMP_BASE + path, params=q, timeout=self.timeout)
            except Exception as e:                       # message may embed the URL -> keep only the type
                status = f"error:{type(e).__name__}"
                time.sleep(delay)
                delay *= 2
                continue
            finally:
                time.sleep(self.sleep)
            if r.status_code == 429 or r.status_code >= 500:
                status = f"http_{r.status_code}"
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code != 200:
                return None, f"http_{r.status_code}"
            try:
                data = r.json()
            except ValueError:
                return None, "bad_json"
            if isinstance(data, dict) and any(str(k).lower().startswith("error") for k in data):
                return None, "plan_restricted"
            return data, ("ok" if data else "empty")
        return None, status

    def cached(self, name: str, routes: List[Tuple[str, dict]]):
        path = self.cache_dir / f"{name}.json"
        if path.is_file() and not self.refresh:
            self.status[name] = "cached"
            return json.loads(path.read_text(encoding="utf-8")), "cached"
        last = "not_tried"
        for p, params in routes:
            data, st = self._get(p, params)
            self.status[f"{name} {p}"] = st
            if data:
                write_json(path, data)
                self.status[name] = st
                return data, st
            last = st
        self.status[name] = last
        return None, last

    def delisted(self, since: pd.Timestamp, max_pages: int) -> Dict[str, str]:
        """symbol (Alpaca form) -> delistedDate, paging until entries predate `since`."""
        path = self.cache_dir / "delisted.json"
        if path.is_file() and not self.refresh:
            self.status["delisted"] = "cached"
            return json.loads(path.read_text(encoding="utf-8"))
        out: Dict[str, str] = {}
        st, first = "not_tried", None
        for page in range(max_pages):
            data, st = None, "not_tried"
            for p, params in (("/stable/delisted-companies", {"page": page, "limit": 100}),
                              ("/api/v3/delisted-companies", {"page": page})):
                data, st = self._get(p, params)
                if data:
                    break
            first = first or st
            if not isinstance(data, list) or not data:
                break
            dates = []
            for r in data:
                d = parse_date(r.get("delistedDate"))
                s = to_alpaca(r.get("symbol"))
                if s and d is not None:
                    dates.append(d)
                    if d >= since:
                        out.setdefault(s, fmt_date(d))
            if dates and max(dates) < since:
                break
        self.status["delisted"] = f"{first} ({len(out)} symbols since {fmt_date(since)})" if out else (first or st)
        if out:
            write_json(path, out)
        return out

    def profiles(self, symbols: List[str]) -> Dict[str, dict]:
        path = self.cache_dir / "profiles.json"
        prof = json.loads(path.read_text(encoding="utf-8")) if path.is_file() and not self.refresh else {}
        todo = [s for s in symbols if (prof.get(s) or {}).get("status") not in ("ok", "empty")]
        n_ok = 0
        for i, s in enumerate(todo, 1):
            data, st, seen = None, "not_tried", []
            for p, params in (("/stable/profile", {"symbol": to_fmp(s)}), (f"/api/v3/profile/{to_fmp(s)}", {})):
                data, st = self._get(p, params)
                seen.append(st)
                if data:
                    break
            if not data and "empty" in seen:
                st = "empty"
            rec = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else {})
            prof[s] = {"sector": rec.get("sector"), "industry": rec.get("industry"), "status": st,
                       "companyName": rec.get("companyName")}
            n_ok += bool(rec)
            if i % 25 == 0 or i == len(todo):
                write_json(path, prof)
                log.info("FMP profiles %d/%d (%d found)", i, len(todo), n_ok)
            if st in ("no_key", "http_401", "http_402", "http_403", "plan_restricted") and n_ok == 0 and i >= 3:
                log.warning("FMP profile endpoint unavailable (%s) - remaining sectors fall back to the curated map", st)
                break
        self.status["profiles"] = f"{n_ok}/{len(todo)} fetched" if todo else "cached"
        return prof


# --------------------------------------------------------------------------------------
# Point-in-time membership
# --------------------------------------------------------------------------------------
def build_windows(current: Dict[str, dict], changes: List[dict], lo: pd.Timestamp):
    """Replay S&P 500 changes after `lo` against today's list -> {symbol: [(start, end)]} (None = open)."""
    renames: Dict[str, Tuple[str, pd.Timestamp]] = {}
    parsed = []
    for rec in changes:
        d = parse_date(rec.get("date")) or parse_date(rec.get("dateAdded"))
        if d is None or d <= lo:
            continue
        add, rem = to_alpaca(rec.get("symbol")), to_alpaca(rec.get("removedTicker"))
        reason = str(rec.get("reason") or "").lower()
        is_rename = bool(add and rem and add != rem and (
            any(k in reason for k in ("symbol change", "ticker change", "name change", "renam"))
            or (_norm_company(rec.get("addedSecurity")) and
                _norm_company(rec.get("addedSecurity")) == _norm_company(rec.get("removedSecurity")))))
        if is_rename:
            renames[rem] = (add, d)
        parsed.append((d, add, rem, is_rename))

    def canon(sym: str, d: pd.Timestamp) -> str:      # old ticker -> its later name, for events before the rename
        seen = set()
        while sym in renames and d < renames[sym][1] and sym not in seen:
            seen.add(sym)
            sym = renames[sym][0]
        return sym

    events: Dict[str, List[Tuple[pd.Timestamp, int]]] = {}
    for d, add, rem, is_rename in parsed:
        if is_rename:
            continue
        if add:
            events.setdefault(canon(add, d), []).append((d, +1))
        if rem:
            events.setdefault(canon(rem, d), []).append((d, -1))

    anomalies = Counter()
    windows: Dict[str, List[Window]] = {}
    rename_suspect = set()
    for s in set(events) | set(current):
        ev = sorted(events.get(s, []), key=lambda x: (x[0], x[1]))   # same day: removal before addition
        member = (ev[0][1] == -1) if ev else (s in current)
        start: Optional[pd.Timestamp] = lo if member else None
        win: List[Window] = []
        for d, k in ev:
            if k == +1:
                if member:
                    anomalies["add_while_member"] += 1
                    continue
                member, start = True, d
            else:
                if not member:
                    anomalies["remove_while_not_member"] += 1
                    continue
                win.append((start, d - pd.Timedelta(days=1)))
                member, start = False, None
        if member:
            win.append((start, None))
            if s not in current:                  # open at the end yet not in today's list: unrecorded rename
                anomalies["open_window_not_current"] += 1
                rename_suspect.add(s)
        elif s in current:
            anomalies["current_without_open_window"] += 1
            fa = parse_date(current[s].get("dateFirstAdded"))
            win.append((fa if fa is not None and fa > lo else lo, None))
        windows[s] = win
    return windows, dict(anomalies), {k: [v[0], fmt_date(v[1])] for k, v in renames.items()}, rename_suspect


def clip_windows(wins: List[Window], test_start: pd.Timestamp, hi: pd.Timestamp) -> List[Window]:
    out = []
    for a, b in wins:
        if b is not None and b < test_start:
            continue
        if a is not None and a > hi:
            continue
        out.append((None if a is None or a <= test_start else a, None if b is None or b >= hi else b))
    return out


def build_pool(fmp: FMPClient, lo: pd.Timestamp, test_start: pd.Timestamp, hi: pd.Timestamp, args) -> dict:
    current_raw, _ = fmp.cached("sp500_current", [("/stable/sp500-constituent", {}),
                                                  ("/api/v3/sp500_constituent", {})])
    changes_raw, _ = fmp.cached("sp500_changes", [("/stable/historical-sp500-constituent", {}),
                                                  ("/api/v3/historical/sp500_constituent", {})])
    delisted = fmp.delisted(lo, args.delisted_pages)

    current: Dict[str, dict] = {}
    for r in current_raw if isinstance(current_raw, list) else []:
        s = to_alpaca(r.get("symbol"))
        if s:
            current[s] = r

    windows: Dict[str, List[Window]] = {}
    origin: Dict[str, str] = {}
    end_from_last_bar: set = set()
    anomalies: dict = {}
    renames: dict = {}
    rename_suspect: set = set()
    if current and isinstance(changes_raw, list) and changes_raw:
        pit_source = "fmp_historical_constituents"
        windows, anomalies, renames, rename_suspect = build_windows(current, changes_raw, lo)
        origin = {s: ("fmp_current" if s in current else "fmp_removed") for s in windows}
    elif current:
        pit_source = "fmp_current_only+curated_removed (FMP removal history unavailable: partial survivorship)"
        for s, r in current.items():
            fa = parse_date(r.get("dateFirstAdded"))
            windows[s] = [(fa if fa is not None and fa > lo else None, None)]
            origin[s] = "fmp_current"
        for s in CURATED_REMOVED:
            if s not in windows:
                windows[s], origin[s] = [(None, None)], "curated_removed"
                end_from_last_bar.add(s)
    else:
        pit_source = "curated_static_fallback (FMP constituents unavailable: SURVIVORSHIP-BIASED)"
        for etf, names in CURATED_CURRENT.items():
            for s in names:
                windows.setdefault(s, [(None, None)])
                origin.setdefault(s, "curated_current")
        for s in CURATED_REMOVED:
            windows.setdefault(s, [(None, None)])
            origin.setdefault(s, "curated_removed")
            end_from_last_bar.add(s)
    for s in CORE:                                   # the 85 are always in the book (open-ended in wide_pit.csv)
        windows.setdefault(s, [(None, None)])
        origin.setdefault(s, "core85_not_in_sp500_data")

    clipped = {s: clip_windows(w, test_start, hi) for s, w in windows.items()}
    clipped = {s: w for s, w in clipped.items() if w or s in CORE}

    curated_sector = {s: etf for etf, names in CURATED_CURRENT.items() for s in names}
    curated_sector.update(CURATED_REMOVED)
    sector: Dict[str, Optional[str]] = {}
    need_profile = []
    for s in clipped:
        if s in CORE:
            sector[s] = CORE[s]
        elif s in current:
            sector[s] = map_sector(current[s].get("sector"), current[s].get("subSector"))
        elif origin.get(s, "").startswith("curated"):
            sector[s] = curated_sector.get(s)
        else:
            sector[s] = None
        if sector[s] is None and s not in rename_suspect and s not in REFERENCE:
            need_profile.append(s)
    if need_profile and fmp.key:
        log.info("FMP profiles needed for %d names without a sector (mostly removed constituents)", len(need_profile))
        prof = fmp.profiles(sorted(need_profile))
        for s in need_profile:
            p = prof.get(s) or {}
            sector[s] = map_sector(p.get("sector"), p.get("industry"))
    for s in clipped:
        if sector.get(s) is None and s in curated_sector:
            sector[s] = curated_sector[s]

    return dict(windows=clipped, sector=sector, origin=origin, delisted=delisted, pit_source=pit_source,
                anomalies=anomalies, renames=renames, rename_suspect=sorted(rename_suspect),
                end_from_last_bar=end_from_last_bar, n_current=len(current),
                n_changes=len(changes_raw) if isinstance(changes_raw, list) else 0)


# --------------------------------------------------------------------------------------
# Cache: copy reference + core read-only, fetch the rest into data/cache_wide
# --------------------------------------------------------------------------------------
def copy_from_base(symbols: List[str], cache_wide: Path) -> dict:
    base_manifest = json.loads((BASE_CACHE / "_manifest.json").read_text())
    mpath = cache_wide / "_manifest.json"
    wide_manifest = json.loads(mpath.read_text()) if mpath.is_file() else {}
    copied, identical, missing = [], [], []
    for s in symbols:
        src, dst = BASE_CACHE / f"{s}_1D.parquet", cache_wide / f"{s}_1D.parquet"
        if not src.is_file():
            missing.append(s)
            continue
        if dst.is_file() and sha256_file(dst) == sha256_file(src):
            identical.append(s)
        else:
            shutil.copyfile(src, dst)                # reads data/cache, writes data/cache_wide only
            copied.append(s)
        if f"{s}_1D" in base_manifest:
            wide_manifest[f"{s}_1D"] = {**base_manifest[f"{s}_1D"], "copied_from": "data/cache"}
    vix_src, vix_dst = Path(config.VIX_CACHE_FILE), cache_wide / Path(config.VIX_CACHE_FILE).name
    vix_ok = vix_src.is_file()
    if vix_ok and (not vix_dst.is_file() or sha256_file(vix_dst) != sha256_file(vix_src)):
        shutil.copyfile(vix_src, vix_dst)
    write_json(mpath, wide_manifest)
    return dict(copied=len(copied), already_identical=len(identical), missing=missing, vix_copied=vix_ok)


def fetch_all(loader: AlpacaLoader, symbols: List[str], cache_wide: Path, args) -> Tuple[Dict[str, pd.DataFrame], dict]:
    state_path = cache_wide / "_fetch_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    bars: Dict[str, pd.DataFrame] = {}
    counts = Counter()
    s_utc = pd.Timestamp(args.bars_start).tz_localize(TZ_ET).tz_convert("UTC")
    e_utc = (pd.Timestamp(args.end).tz_localize(TZ_ET) + pd.Timedelta(days=1)).tz_convert("UTC")
    n = len(symbols)
    for i, s in enumerate(symbols, 1):
        path = cache_wide / f"{s}_1D.parquet"
        st = state.get(s, {})
        if path.is_file():
            bars[s] = read_daily(path)
            counts["cached_" + st.get("source", "alpaca")] += 1
            continue
        if st.get("status") == "no_bars" and not args.retry_missing:
            counts["no_bars_previous_run"] += 1
            continue
        df, err = None, None
        for attempt in range(args.outer_retries + 1):
            try:
                df = loader.get_bars(s, "1D", args.bars_start, args.end)
                err = None
                break
            except Exception as e:
                err = redact(f"{type(e).__name__}: {str(e)[:200]}")
                log.warning("[%d/%d] %s Alpaca attempt %d failed: %s", i, n, s, attempt + 1, err)
                if attempt < args.outer_retries:
                    time.sleep(args.outer_backoff * (attempt + 1))
        time.sleep(args.sleep)
        source = "alpaca"
        if (df is None or df.empty) and config.FMP_API_KEY and not args.no_fmp_bar_fallback:
            try:
                f = fetch_fmp_daily(to_fmp(s), args.bars_start, args.end, config.FMP_API_KEY)
            except Exception as e:
                f = None
                log.warning("[%s] FMP EOD fallback failed: %s", s, redact(type(e).__name__))
            if f is not None and not f.empty:
                key = f"{s}_1D"
                loader._save(key, path, f, s_utc, e_utc)
                loader._manifest[key]["source"] = "fmp_eod"
                loader._write_manifest()
                df, source = f, "fmp"
        if df is None or df.empty:
            status = "failed" if err else "no_bars"
            state[s] = {"status": status, "error": err}
            counts[status] += 1
            log.info("[%d/%d] %s: %s", i, n, s, status)
        else:
            state[s] = {"status": "ok", "source": source, "rows": int(len(df)),
                        "first": fmt_date(df.index.min()), "last": fmt_date(df.index.max())}
            bars[s] = df
            counts["fetched_" + source] += 1
            log.info("[%d/%d] %s: %d bars %s -> %s (%s)", i, n, s, len(df), fmt_date(df.index.min()),
                     fmt_date(df.index.max()), source)
        write_json(state_path, state)
    return bars, dict(counts)


# --------------------------------------------------------------------------------------
# Selection + coverage statistics
# --------------------------------------------------------------------------------------
def member_mask(cal: pd.DatetimeIndex, wins: List[Window], lo: pd.Timestamp, hi: pd.Timestamp) -> np.ndarray:
    m = np.zeros(len(cal), dtype=bool)
    for a, b in wins:
        m |= (cal >= (a or lo)) & (cal <= (b or hi))
    return m & (cal >= lo) & (cal <= hi)


def coverage(df: Optional[pd.DataFrame], cal: pd.DatetimeIndex, wins: List[Window], lo, hi) -> Tuple[int, int]:
    exp = cal[member_mask(cal, wins, lo, hi)]
    if df is None or df.empty:
        return len(exp), 0
    return len(exp), int(exp.isin(df.index).sum())


def liq_pass_rate(df: Optional[pd.DataFrame], cal, wins, lo, hi, min_dv: float, min_px: float,
                  window: int) -> Optional[float]:
    if df is None or df.empty:
        return None
    dvm = (df["close"] * df["volume"]).rolling(window, min_periods=max(3, window // 2)).median()
    ok = (dvm >= min_dv) & (df["close"] >= min_px)
    sess = cal[member_mask(cal, wins, lo, hi)]
    sess = sess[sess.isin(df.index)]
    return float(ok.astype(float).reindex(sess).fillna(0.0).mean()) if len(sess) else None


def duplicate_series(bars: Dict[str, pd.DataFrame], symbols: List[str], cal: pd.DatetimeIndex, origin: Dict[str, str],
                     thr: float = 0.995, min_overlap: int = 60) -> Dict[str, str]:
    """Names whose daily log returns are (near) identical to another's over >= min_overlap sessions: renames Alpaca
    serves under both tickers (e.g. an old and a new symbol) or share classes. Returns {dropped: kept}; a core name
    is always kept, then a current constituent, then the longer history."""
    syms = [s for s in symbols if bars.get(s) is not None and not bars[s].empty]
    if len(syms) < 2:
        return {}
    px = pd.DataFrame({s: bars[s]["close"].astype(float).reindex(cal) for s in syms})
    r = np.log(px.where(px > 0)).diff()
    c = r.corr(min_periods=min_overlap).to_numpy(copy=True)
    np.fill_diagonal(c, np.nan)
    ii, jj = np.where(np.triu(np.nan_to_num(c, nan=0.0) > thr, 1))
    nobs = r.notna().sum()

    def rank(s):
        return (s in CORE, origin.get(s, "") in ("fmp_current", "curated_current"), int(nobs[s]))
    dup: Dict[str, str] = {}
    for i, j in sorted(zip(ii, jj), key=lambda t: -c[t[0], t[1]]):
        a, b = syms[i], syms[j]
        keep, drop = (a, b) if rank(a) >= rank(b) else (b, a)
        if drop in CORE or drop in dup or keep in dup:
            continue
        dup[drop] = keep
    return dup


def select(pool: dict, bars: Dict[str, pd.DataFrame], spy: pd.DataFrame, test_start, hi, args):
    recs: Dict[str, dict] = {}
    spy_dv = spy["close"] * spy["volume"]
    for s, wins in sorted(pool["windows"].items()):
        if s in CORE or s in REFERENCE:
            continue
        rec = {"symbol": s, "sector_etf": pool["sector"].get(s), "eligible": False, "reason": ""}
        recs[s] = rec
        df = bars.get(s)
        if s in SECONDARY_SHARE_CLASSES:
            rec["reason"] = "duplicate_share_class"
            continue
        if s in pool.get("duplicates", {}):
            rec["reason"], rec["duplicate_of"] = "duplicate_series", pool["duplicates"][s]
            continue
        if s in pool["rename_suspect"]:
            rec["reason"] = "likely_unrecorded_rename"
            continue
        if rec["sector_etf"] not in SECTORS:
            rec["reason"] = "no_sector"
            continue
        if df is None or df.empty:
            rec["reason"] = "no_bars"
            continue
        first_start = min((a or test_start) for a, _ in wins)
        sel = max(test_start, first_start)
        if len(df.index) <= args.min_history:
            rec["reason"] = "insufficient_history"
            continue
        sel = max(sel, df.index[args.min_history])
        live = [(a, b) for a, b in wins if b is None or b >= sel]
        if not live or sel > hi:
            rec["reason"] = "window_closed_before_selection"
            continue
        pre = df.loc[df.index < sel].iloc[-args.sel_window:]
        dv = float((pre["close"] * pre["volume"]).median())
        px = float(pre["close"].iloc[-1])
        common = pre.index.intersection(spy_dv.index)      # same sessions for the stock and SPY
        sdv = float(spy_dv.loc[common].median() if len(common) >= args.min_history
                    else spy_dv.loc[spy_dv.index < sel].iloc[-args.sel_window:].median())
        rec.update(selection_date=sel, sel_dollar_vol=dv, sel_close=px, sel_sessions=int(len(pre)),
                   sel_rel_score=dv / sdv if sdv > 0 else np.nan, live_windows=live)
        if dv < args.min_dollar_volume:
            rec["reason"] = "low_dollar_volume_at_selection"
        elif px < args.min_price:
            rec["reason"] = "low_price_at_selection"
        else:
            rec["eligible"] = True
    eligible = sorted((r for r in recs.values() if r["eligible"]), key=lambda r: -r["sel_rel_score"])
    chosen: List[str] = []
    for etf in SECTORS:
        chosen += [r["symbol"] for r in eligible if r["sector_etf"] == etf][:args.min_per_sector]
    for r in eligible:
        if len(chosen) >= args.max_new:
            break
        if r["symbol"] not in chosen:
            chosen.append(r["symbol"])
    for r in recs.values():
        r["selected"] = r["symbol"] in chosen
        if r["eligible"] and not r["selected"]:
            r["reason"] = "eligible_not_ranked_in"
    return set(chosen), recs


def csv_rows(sym: str, sector: str, wins: List[Window], sel: Optional[pd.Timestamp], test_start) -> List[dict]:
    rows = []
    for j, (a, b) in enumerate(sorted(wins, key=lambda w: w[0] or pd.Timestamp.min)):
        if j == 0 and sel is not None and sel > test_start:
            a = max(a or sel, sel)
        rows.append({"symbol": sym, "sector_etf": sector, "start_date": fmt_date(a), "end_date": fmt_date(b)})
    return rows


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache-dir", default="data/cache_wide")
    p.add_argument("--bars-start", default="2018-10-01")
    p.add_argument("--test-start", default="2019-01-02")
    p.add_argument("--end", default="2026-10-30")
    p.add_argument("--max-new", type=int, default=215, help="ex-85 names to add (85 + 215 = 300 total)")
    p.add_argument("--min-new", type=int, default=115, help="warn below this many ex-85 names (85 + 115 = 200)")
    p.add_argument("--min-per-sector", type=int, default=6)
    p.add_argument("--min-dollar-volume", type=float, default=50e6)
    p.add_argument("--min-price", type=float, default=10.0)
    p.add_argument("--sel-window", type=int, default=63)
    p.add_argument("--min-history", type=int, default=20)
    p.add_argument("--liq-window", type=int, default=20, help="rolling median window of the audit's liquidity pass rate")
    p.add_argument("--sleep", type=float, default=0.35, help="pause between Alpaca symbols (~170 req/min)")
    p.add_argument("--fmp-sleep", type=float, default=0.25)
    p.add_argument("--outer-retries", type=int, default=2)
    p.add_argument("--outer-backoff", type=float, default=20.0)
    p.add_argument("--delisted-pages", type=int, default=100)
    p.add_argument("--no-fmp-bar-fallback", action="store_true", help="never use FMP EOD bars for names Alpaca lacks")
    p.add_argument("--retry-missing", action="store_true", help="retry symbols a previous run found without bars")
    p.add_argument("--refresh-fmp", action="store_true", help="ignore the cached FMP payloads in <cache-dir>/_fmp")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cache_wide = Path(args.cache_dir)
    cache_wide = (cache_wide if cache_wide.is_absolute() else ROOT / cache_wide).resolve()
    if cache_wide == BASE_CACHE.resolve() or BASE_CACHE.resolve() in cache_wide.parents:
        print("refusing to run: --cache-dir must be outside data/cache/")
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_logging(OUT_DIR / "fetch.log", [config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, config.FMP_API_KEY])
    t0 = time.time()
    lo, test_start, hi = (pd.Timestamp(args.bars_start), pd.Timestamp(args.test_start), pd.Timestamp(args.end))

    creds = {"ALPACA_API_KEY": bool(config.ALPACA_API_KEY), "ALPACA_SECRET_KEY": bool(config.ALPACA_SECRET_KEY),
             "FMP_API_KEY": bool(config.FMP_API_KEY)}
    log.info("credentials available: %s | .env files loaded: %d", creds, len(config.ENV_FILES_LOADED))
    if not (creds["ALPACA_API_KEY"] and creds["ALPACA_SECRET_KEY"]):
        log.error("Alpaca keys not found (project .env or ../.env) - cannot fetch new tickers. Stopping.")
        return 2
    try:
        import alpaca.data  # noqa: F401
    except ImportError:
        log.error("alpaca-py is not installed (pip install alpaca-py). Stopping.")
        return 2
    for d in (UNIVERSE_DIR, cache_wide):
        d.mkdir(parents=True, exist_ok=True)
    if not creds["FMP_API_KEY"]:
        log.warning("FMP_API_KEY missing: point-in-time history falls back to the curated lists (flagged in the audit)")

    log.info("hashing data/cache (read-only baseline) ...")
    base_before = hash_tree(BASE_CACHE)

    # 1. reference series + the core 85, copied byte-for-byte from data/cache
    copy_info = copy_from_base(REFERENCE + sorted(CORE), cache_wide)
    log.info("copied from data/cache: %s", copy_info)
    if copy_info["missing"]:
        log.warning("missing in data/cache: %s", copy_info["missing"])

    # 2. point-in-time candidate pool
    fmp = FMPClient(config.FMP_API_KEY, cache_wide / "_fmp", refresh=args.refresh_fmp, sleep=args.fmp_sleep)
    pool = build_pool(fmp, lo, test_start, hi, args)
    log.info("pool: %d symbols (pit_source=%s); FMP status: %s", len(pool["windows"]), pool["pit_source"], fmp.status)

    # 3. fetch the ex-85 candidates into data/cache_wide
    loader = AlpacaLoader(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, cache_dir=cache_wide,
                          feed=config.DATA_FEED, adjustment=config.DATA_ADJUSTMENT, offline=False,
                          intraday_minutes=config.INTRADAY_FETCH_MINUTES, max_retries=3)
    skip = set(CORE) | set(REFERENCE) | SECONDARY_SHARE_CLASSES | set(pool["rename_suspect"])
    to_fetch = sorted(s for s in pool["windows"] if s not in skip)    # sector-less names too: honest bar counts
    log.info("fetching 1D bars %s -> %s for %d ex-85 candidates into %s", args.bars_start, args.end, len(to_fetch),
             cache_wide)
    try:
        bars, fetch_counts = fetch_all(loader, to_fetch, cache_wide, args)
    except KeyboardInterrupt:
        log.warning("interrupted - progress is saved; re-run the same command to resume")
        return 130
    for s in REFERENCE + sorted(CORE):
        p = cache_wide / f"{s}_1D.parquet"
        if p.is_file():
            bars[s] = read_daily(p)
    spy = bars.get(config.MARKET_BENCHMARK)
    if spy is None or spy.empty:
        log.error("SPY 1D bars missing from data/cache - cannot build the session calendar")
        return 2
    cal = spy.index[(spy.index >= test_start) & (spy.index <= hi)]

    # 4. curated removed names: membership ends at the last available bar
    for s in pool["end_from_last_bar"]:
        df = bars.get(s)
        if df is not None and not df.empty and df.index.max() < hi - pd.Timedelta(days=7):
            pool["windows"][s] = [(None, df.index.max())]

    # 5. duplicate price series (unflagged renames / share classes), then causal selection
    pool["duplicates"] = duplicate_series(bars, sorted(CORE) + to_fetch, cal, pool["origin"])
    if pool["duplicates"]:
        log.warning("duplicate price series excluded (dropped -> kept): %s", pool["duplicates"])
    chosen, recs = select(pool, bars, spy, test_start, hi, args)
    n_new = len(chosen)
    log.info("selected %d ex-85 names (%d eligible of %d candidates)", n_new,
             sum(r["eligible"] for r in recs.values()), len(recs))

    # 6. outputs
    main_rows, strict_rows, meta_rows = [], [], []
    for s in sorted(CORE):
        main_rows.append({"symbol": s, "sector_etf": CORE[s], "start_date": "", "end_date": ""})
        strict_rows += csv_rows(s, CORE[s], pool["windows"].get(s) or [(None, None)], None, test_start)
    for s in sorted(chosen):
        r = recs[s]
        rows = csv_rows(s, r["sector_etf"], r["live_windows"], r["selection_date"], test_start)
        main_rows += rows
        strict_rows += rows
    cols = ["symbol", "sector_etf", "start_date", "end_date"]
    main_csv, strict_csv = UNIVERSE_DIR / "wide_pit.csv", UNIVERSE_DIR / "wide_pit_strict.csv"
    pd.DataFrame(main_rows, columns=cols).to_csv(main_csv, index=False)
    pd.DataFrame(strict_rows, columns=cols).to_csv(strict_csv, index=False)

    state = json.loads((cache_wide / "_fetch_state.json").read_text()) if (cache_wide / "_fetch_state.json").is_file() else {}
    removed_syms = ({s for s, w in pool["windows"].items() if any(b is not None for _, b in w)}
                    | set(pool["end_from_last_bar"]))
    for s in sorted(set(pool["windows"]) | set(CORE)):
        if s in REFERENCE:
            continue
        wins = pool["windows"].get(s) or [(None, None)]
        df = bars.get(s)
        group = "core85" if s in CORE else "ex85"
        static_wins = [(None, None)] if group == "core85" else (recs.get(s, {}).get("live_windows") or wins)
        exp, cov = coverage(df, cal, static_wins, test_start, hi)
        r = recs.get(s, {})
        meta_rows.append({
            "symbol": s, "group": group, "sector_etf": CORE.get(s) or pool["sector"].get(s) or "",
            "selected": group == "core85" or s in chosen, "eligible": r.get("eligible", group == "core85"),
            "reason": r.get("reason", ""), "duplicate_of": r.get("duplicate_of", ""), "origin": pool["origin"].get(s, ""),
            "pit_windows": ";".join(f"{fmt_date(a) or '...'}:{fmt_date(b) or '...'}" for a, b in wins),
            "removed_in_window": s in removed_syms, "fmp_delisted_date": pool["delisted"].get(s, ""),
            "bar_source": ("data/cache (copy)" if group == "core85" else
                           state.get(s, {}).get("source", "") if df is not None else state.get(s, {}).get("status", "")),
            "first_bar": fmt_date(df.index.min()) if df is not None and not df.empty else "",
            "last_bar": fmt_date(df.index.max()) if df is not None and not df.empty else "",
            "selection_date": fmt_date(r.get("selection_date")), "sel_dollar_vol": r.get("sel_dollar_vol"),
            "sel_close": r.get("sel_close"), "sel_rel_score": r.get("sel_rel_score"),
            "member_sessions": exp, "covered_sessions": cov, "coverage": (cov / exp) if exp else np.nan,
            "liq_pass_rate": liq_pass_rate(df, cal, static_wins, test_start, hi, args.min_dollar_volume,
                                           args.min_price, args.liq_window),
        })
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(UNIVERSE_DIR / "wide_pit_meta.csv", index=False)

    # 7. validation + audit
    u = load_universe_file(main_csv)
    us = load_universe_file(strict_csv)
    sel = meta[meta["selected"]]
    ex = sel[sel["group"] == "ex85"]
    pool_ex = meta[meta["group"] == "ex85"]
    rem = pool_ex[pool_ex["removed_in_window"]]
    rem_exp, rem_cov = int(rem["member_sessions"].sum()), int(rem["covered_sessions"].sum())
    pool_exp = int(pool_ex["member_sessions"].sum())
    periods = {"2019-2023": ("2019-01-02", "2023-12-29"), "2024-2026": ("2024-01-02", args.end),
               "2019-2026": (args.test_start, args.end)}
    period_cov = {}
    for name, (a, b) in periods.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        e_tot = c_tot = n_act = 0
        for s in sel["symbol"]:
            wins = [(None, None)] if s in CORE else recs[s]["live_windows"]
            e, c = coverage(bars.get(s), cal, wins, a, b)
            e_tot, c_tot, n_act = e_tot + e, c_tot + c, n_act + (c > 0)
        period_cov[name] = {"symbols_with_bars": n_act, "member_sessions": e_tot, "covered_sessions": c_tot,
                            "coverage": round(c_tot / e_tot, 4) if e_tot else None}
    by_year = {}
    for y in range(test_start.year, hi.year + 1):
        a, b = max(test_start, pd.Timestamp(f"{y}-01-01")), min(hi, pd.Timestamp(f"{y}-12-31"))
        n_core = n_ex = 0
        for s in sel["symbol"]:
            wins = [(None, None)] if s in CORE else recs[s]["live_windows"]
            _, c = coverage(bars.get(s), cal, wins, a, b)
            if c:
                n_core, n_ex = n_core + (s in CORE), n_ex + (s not in CORE)
        by_year[str(y)] = {"core85_active": n_core, "ex85_active": n_ex}
    funnel = Counter(r["reason"] or ("selected" if r.get("selected") else "eligible") for r in recs.values())
    ref_present = {s: (cache_wide / f"{s}_1D.parquet").is_file() for s in REFERENCE}
    base_after = hash_tree(BASE_CACHE)
    unchanged = base_before == base_after
    total = len(set(u["symbol"]))
    warnings = []
    if not unchanged:
        warnings.append("data/cache CHANGED during the run - investigate before using any output")
    if n_new < args.min_new:
        warnings.append(f"only {n_new} ex-85 names selected (< {args.min_new}); universe below the 200-name target")
    if "SURVIVORSHIP" in pool["pit_source"] or "partial" in pool["pit_source"]:
        warnings.append("point-in-time history incomplete: " + pool["pit_source"])
    if len(rem) and rem_cov < rem_exp:
        warnings.append(f"{int((rem['covered_sessions'] == 0).sum())} removed names have no bars: remaining upward "
                        f"survivorship bias on longs ({rem_exp - rem_cov} of {pool_exp} ex-85 pool member-sessions "
                        f"missing = {100 * (rem_exp - rem_cov) / max(pool_exp, 1):.1f}%)")

    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "research/wide_universe_fetch.py",
        "runtime_sec": round(time.time() - t0, 1),
        "params": {k: v for k, v in vars(args).items()},
        "selection_rule": ("causal: selection_date = max(test_start, first membership start, min_history-th bar); "
                           "eligible if median close*volume over sel_window sessions before selection_date >= "
                           "min_dollar_volume and last close >= min_price; rank by that dollar volume / SPY's over "
                           "the same sessions; top min_per_sector per sector ETF, then by rank up to max_new"),
        "credentials_available": creds,
        "fmp_endpoint_status": fmp.status,
        "pit_source": pool["pit_source"],
        "pit_reconstruction": {"fmp_current_constituents": pool["n_current"], "fmp_change_records": pool["n_changes"],
                               "anomalies": pool["anomalies"], "renames_merged": len(pool["renames"]),
                               "likely_unrecorded_renames_excluded": pool["rename_suspect"],
                               "duplicate_price_series_excluded": pool["duplicates"]},
        "cache_copy_from_data_cache": copy_info,
        "fetch": fetch_counts,
        "universe": {
            "total_symbols": total, "core85": int((sel["group"] == "core85").sum()), "ex85": int(len(ex)),
            "rows_wide_pit_csv": int(len(u)), "rows_wide_pit_strict_csv": int(len(us)),
            "point_in_time": universe_is_point_in_time(u),
            "sector_counts_total": dict(Counter(sel["sector_etf"])),
            "sector_counts_ex85": dict(Counter(ex["sector_etf"])),
            "all_12_sectors_present": set(SECTORS) <= set(u["sector_etf"].dropna()),
            "target_200_300_met": 200 <= total <= 300,
            "ex85_115_215_met": 115 <= len(ex) <= 215,
            "core85_baseline_first_bar": fmt_date(min(bars[s].index.min() for s in CORE if s in bars)),
            "ex85_bars_requested_from": args.bars_start,
        },
        "candidate_funnel_ex85": dict(funnel),
        "survivorship": {
            "ex85_pool_symbols": int(len(pool_ex)),
            "removed_from_index_in_window": int(len(rem)),
            "removed_with_bars": int((rem["covered_sessions"] > 0).sum()),
            "removed_missing_bars": sorted(rem.loc[rem["covered_sessions"] == 0, "symbol"]),
            "removed_bars_from_fmp": int((rem["bar_source"] == "fmp").sum()),
            "removed_excluded_no_sector": int((rem["reason"] == "no_sector").sum()),
            "removed_still_trading_after_removal": int((pd.to_datetime(rem["last_bar"], errors="coerce")
                                                        >= hi - pd.Timedelta(days=7)).sum()),
            "removed_in_fmp_delisted_list": int((rem["fmp_delisted_date"] != "").sum()),
            "removed_member_sessions_expected": rem_exp, "removed_member_sessions_covered": rem_cov,
            "pct_removed_member_sessions_covered": round(rem_cov / rem_exp, 4) if rem_exp else None,
            "selected_ex85_removed_in_window": int(ex["removed_in_window"].sum()),
            "selected_ex85_fmp_bars": int((ex["bar_source"] == "fmp").sum()),
        },
        "coverage_selected": {
            "full_history_ge_98pct": int((sel["coverage"] >= 0.98).sum()),
            "partial_history": int(((sel["coverage"] < 0.98) & (sel["covered_sessions"] > 0)).sum()),
            "no_bars": int((sel["covered_sessions"] == 0).sum()),
            "by_period": period_cov, "active_by_year": by_year,
        },
        "liquidity_pass_rate_member_sessions": {
            "rule": f"rolling {args.liq_window}d median close*volume >= {args.min_dollar_volume:.0f} and close >= "
                    f"{args.min_price}",
            "core85_median": float(sel.loc[sel["group"] == "core85", "liq_pass_rate"].median()),
            "ex85_median": float(ex["liq_pass_rate"].median()) if len(ex) else None,
            "ex85_min": float(ex["liq_pass_rate"].min()) if len(ex) else None,
        },
        "reference_series": {"present_in_cache_wide": ref_present, "all_present": all(ref_present.values()),
                             "vix_daily_parquet": (cache_wide / Path(config.VIX_CACHE_FILE).name).is_file()},
        "baseline_cache_integrity": {"path": "data/cache", "files": len(base_before),
                                     "sha256_before": tree_digest(base_before), "sha256_after": tree_digest(base_after),
                                     "unchanged": unchanged},
        "warnings": warnings,
        "outputs": {"universe": str(main_csv.relative_to(ROOT)), "universe_strict": str(strict_csv.relative_to(ROOT)),
                    "meta": "data/universe/wide_pit_meta.csv", "cache_dir": str(cache_wide.relative_to(ROOT)),
                    "audit": "outputs/research/wide_universe/fetch_audit.json"},
    }
    write_json(OUT_DIR / "fetch_audit.json", audit)

    log.info("=" * 78)
    log.info("universe: %d symbols = %d core85 + %d ex-85 | sectors ex-85: %s", total, audit["universe"]["core85"],
             len(ex), dict(sorted(Counter(ex["sector_etf"]).items())))
    log.info("pit_source: %s", pool["pit_source"])
    log.info("removed-from-index names: %d (%d with bars, %d missing) | fetch: %s", len(rem),
             audit["survivorship"]["removed_with_bars"], len(audit["survivorship"]["removed_missing_bars"]), fetch_counts)
    log.info("reference SPY + 12 ETFs present: %s | VIX: %s | data/cache unchanged: %s",
             audit["reference_series"]["all_present"], audit["reference_series"]["vix_daily_parquet"], unchanged)
    for w in warnings:
        log.warning(w)
    log.info("wrote %s, %s, data/universe/wide_pit_meta.csv, outputs/research/wide_universe/fetch_audit.json",
             main_csv.relative_to(ROOT), strict_csv.relative_to(ROOT))
    return 0 if unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
