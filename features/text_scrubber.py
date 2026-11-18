"""
Project Trident - Deterministic Entity and Date Scrubber for Phase 2 NLP.

Removes ticker symbols, company names, executive names, product lines,
exact price targets, quarters, and explicit dates before sending news text
to the LLM. This prevents pre-training memorization and look-ahead leakage.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

# Comprehensive alias map for all 85 universe stocks + benchmark ETFs
COMPANY_ALIASES: Dict[str, List[str]] = {
    # XLK
    "AAPL": ["Apple Inc", "Apple", "iPhone", "iPad", "MacBook", "iMac", "Apple Watch", "AirPods", "Tim Cook", "Cupertino"],
    "MSFT": ["Microsoft Corp", "Microsoft", "Windows", "Azure", "Xbox", "Office 365", "Satya Nadella", "Redmond"],
    "ORCL": ["Oracle Corp", "Oracle", "Larry Ellison", "Safra Catz", "Cerner"],
    "CRM": ["Salesforce Inc", "Salesforce.com", "Salesforce", "Marc Benioff", "Slack", "Agentforce", "Tableau"],
    "ADBE": ["Adobe Inc", "Adobe Systems", "Adobe", "Photoshop", "Firefly", "Shantanu Narayen"],
    "NOW": ["ServiceNow Inc", "ServiceNow", "Bill McDermott"],
    "INTU": ["Intuit Inc", "Intuit", "TurboTax", "QuickBooks", "Credit Karma"],
    "CSCO": ["Cisco Systems", "Cisco", "Chuck Robbins", "Splunk"],
    "IBM": ["International Business Machines", "IBM", "Arvind Krishna", "Red Hat"],
    "ACN": ["Accenture plc", "Accenture", "Julie Sweet"],

    # SMH
    "NVDA": ["Nvidia Corp", "NVIDIA", "Nvidia", "GeForce", "RTX", "CUDA", "Jensen Huang", "Blackwell", "Hopper", "H100", "A100"],
    "AMD": ["Advanced Micro Devices", "AMD", "Radeon", "Ryzen", "EPYC", "Instinct", "Lisa Su"],
    "AVGO": ["Broadcom Inc", "Broadcom", "Hock Tan", "VMware"],
    "QCOM": ["Qualcomm Inc", "Qualcomm", "Snapdragon", "Cristiano Amon"],
    "TXN": ["Texas Instruments", "TI"],
    "MU": ["Micron Technology", "Micron", "Sanjay Mehrotra"],
    "AMAT": ["Applied Materials Inc", "Applied Materials"],
    "LRCX": ["Lam Research Corp", "Lam Research"],
    "KLAC": ["KLA Corp", "KLA-Tencor", "KLA"],
    "INTC": ["Intel Corp", "Intel", "Pat Gelsinger", "x86", "Core Ultra"],

    # XLC
    "GOOGL": ["Alphabet Inc", "Alphabet", "Google LLC", "Google", "Sundar Pichai", "YouTube", "Android", "Waymo", "DeepMind"],
    "META": ["Meta Platforms", "Meta", "Facebook", "Instagram", "WhatsApp", "Mark Zuckerberg", "Reality Labs", "Oculus", "Llama"],
    "NFLX": ["Netflix Inc", "Netflix", "Ted Sarandos", "Greg Peters"],
    "DIS": ["Walt Disney Co", "Walt Disney", "Disney", "Bob Iger", "Disney+", "Pixar", "Marvel", "ESPN"],
    "CMCSA": ["Comcast Corp", "Comcast", "NBCUniversal", "Peacock", "Xfinity"],
    "T": ["AT&T Inc", "AT&T", "John Stankey"],
    "VZ": ["Verizon Communications", "Verizon", "Hans Vestberg"],

    # XLY
    "AMZN": ["Amazon.com Inc", "Amazon.com", "Amazon", "Andy Jassy", "AWS", "Amazon Web Services", "Prime Video"],
    "TSLA": ["Tesla Inc", "Tesla Motors", "Tesla", "Elon Musk", "Cybertruck", "Model S", "Model 3", "Model X", "Model Y", "Megapack", "Supercharger", "FSD"],
    "HD": ["Home Depot Inc", "Home Depot", "The Home Depot"],
    "MCD": ["McDonald's Corp", "McDonald's", "McDonalds", "Chris Kempczinski"],
    "NKE": ["Nike Inc", "Nike", "Jordan Brand", "Converse", "John Donahoe", "Elliott Hill"],
    "SBUX": ["Starbucks Corp", "Starbucks", "Brian Niccol", "Laxman Narasimhan"],
    "LOW": ["Lowe's Companies", "Lowe's", "Lowes"],
    "BKNG": ["Booking Holdings", "Booking.com", "Priceline", "Kayak", "Agoda"],

    # XLF
    "JPM": ["JPMorgan Chase", "JPMorgan", "JP Morgan", "Jamie Dimon", "Chase Bank"],
    "BAC": ["Bank of America Corp", "Bank of America", "BofA", "Brian Moynihan", "Merrill Lynch"],
    "WFC": ["Wells Fargo & Co", "Wells Fargo", "Charlie Scharf"],
    "GS": ["Goldman Sachs Group", "Goldman Sachs", "David Solomon"],
    "MS": ["Morgan Stanley", "James Gorman", "Ted Pick"],
    "C": ["Citigroup Inc", "Citigroup", "Citi", "Jane Fraser"],
    "V": ["Visa Inc", "Visa", "Ryan McInerney"],
    "MA": ["Mastercard Inc", "Mastercard", "Michael Miebach"],
    "AXP": ["American Express Co", "American Express", "Amex", "Stephen Squeri"],
    "BLK": ["BlackRock Inc", "BlackRock", "Larry Fink", "iShares"],

    # XLV
    "UNH": ["UnitedHealth Group", "UnitedHealth", "UnitedHealthcare", "Optum", "Andrew Witty"],
    "LLY": ["Eli Lilly and Co", "Eli Lilly", "Lilly", "Mounjaro", "Zepbound", "David Ricks"],
    "JNJ": ["Johnson & Johnson", "J&J", "Joaquin Duato"],
    "PFE": ["Pfizer Inc", "Pfizer", "Albert Bourla", "Comirnaty", "Paxlovid"],
    "MRK": ["Merck & Co", "Merck", "Keytruda", "Robert Davis"],
    "ABBV": ["AbbVie Inc", "AbbVie", "Humira", "Skyrizi", "Rinvoq"],
    "TMO": ["Thermo Fisher Scientific", "Thermo Fisher", "Marc Casper"],
    "ABT": ["Abbott Laboratories", "Abbott Labs", "Abbott", "Robert Ford"],
    "AMGN": ["Amgen Inc", "Amgen", "Bob Bradway"],
    "ISRG": ["Intuitive Surgical Inc", "Intuitive Surgical", "da Vinci"],

    # XLE
    "XOM": ["Exxon Mobil Corp", "ExxonMobil", "Exxon Mobil", "Exxon", "Mobil", "Darren Woods", "Pioneer Natural"],
    "CVX": ["Chevron Corp", "Chevron", "Mike Wirth", "Hess"],
    "COP": ["ConocoPhillips", "Ryan Lance"],
    "SLB": ["Schlumberger Ltd", "Schlumberger", "SLB", "Olivier Le Peuch"],
    "EOG": ["EOG Resources", "Ezra Yacob"],
    "OXY": ["Occidental Petroleum", "Oxy", "Vicki Hollub", "CrownRock"],

    # XLI
    "CAT": ["Caterpillar Inc", "Caterpillar", "Jim Umpleby"],
    "DE": ["Deere & Co", "John Deere", "Deere", "John May"],
    "GE": ["General Electric Co", "General Electric", "GE Aerospace", "GE Vernova", "Larry Culp"],
    "HON": ["Honeywell International", "Honeywell", "Vimal Kapur"],
    "UNP": ["Union Pacific Corp", "Union Pacific", "Jim Vena"],
    "BA": ["Boeing Co", "Boeing", "Dave Calhoun", "Kelly Ortberg", "737 MAX", "787 Dreamliner"],
    "RTX": ["RTX Corp", "Raytheon Technologies", "Raytheon", "Pratt & Whitney", "Collins Aerospace"],
    "LMT": ["Lockheed Martin Corp", "Lockheed Martin", "Lockheed", "Jim Taiclet", "F-35"],
    "UPS": ["United Parcel Service", "UPS", "Carol Tome"],

    # XLP
    "PG": ["Procter & Gamble Co", "Procter & Gamble", "P&G", "Jon Moeller"],
    "KO": ["Coca-Cola Co", "Coca-Cola", "Coke", "James Quincey"],
    "PEP": ["PepsiCo Inc", "PepsiCo", "Pepsi", "Frito-Lay", "Ramon Laguarta"],
    "WMT": ["Walmart Inc", "Walmart", "Doug McMillon", "Sam's Club"],
    "COST": ["Costco Wholesale Corp", "Costco Wholesale", "Costco", "Ron Vachris"],
    "PM": ["Philip Morris International", "Philip Morris", "IQOS", "Jacek Olczak"],

    # XLU
    "NEE": ["NextEra Energy Inc", "NextEra Energy", "NextEra", "Florida Power & Light", "FPL"],
    "DUK": ["Duke Energy Corp", "Duke Energy", "Lynn Good"],
    "SO": ["Southern Co", "Southern Company", "Chris Womack", "Vogtle"],

    # XLB
    "LIN": ["Linde plc", "Linde", "Sanjiv Lamba"],
    "FCX": ["Freeport-McMoRan Inc", "Freeport-McMoRan", "Freeport", "Richard Adkerson", "Kathleen Quirk"],
    "NEM": ["Newmont Corp", "Newmont", "Tom Palmer"],

    # XLRE
    "PLD": ["Prologis Inc", "Prologis", "Hamid Moghadam"],
    "AMT": ["American Tower Corp", "American Tower", "Steven Vondran"],
    "EQIX": ["Equinix Inc", "Equinix", "Adaire Fox-Martin"],

    # ETFs / Benchmarks
    "SPY": ["SPDR S&P 500 ETF Trust", "SPDR S&P 500", "S&P 500 ETF", "S&P 500", "SPY"],
    "QQQ": ["Invesco QQQ Trust", "Invesco QQQ", "Nasdaq 100 ETF", "Nasdaq-100", "Nasdaq 100", "QQQ"],
    "XLK": ["Technology Select Sector SPDR", "XLK"],
    "SMH": ["VanEck Semiconductor ETF", "SMH"],
    "XLC": ["Communication Services Select Sector SPDR", "XLC"],
    "XLY": ["Consumer Discretionary Select Sector SPDR", "XLY"],
    "XLF": ["Financial Select Sector SPDR", "XLF"],
    "XLV": ["Health Care Select Sector SPDR", "XLV"],
    "XLE": ["Energy Select Sector SPDR", "XLE"],
    "XLI": ["Industrial Select Sector SPDR", "XLI"],
    "XLP": ["Consumer Staples Select Sector SPDR", "XLP"],
    "XLU": ["Utilities Select Sector SPDR", "XLU"],
    "XLB": ["Materials Select Sector SPDR", "XLB"],
    "XLRE": ["Real Estate Select Sector SPDR", "XLRE"],
}

# Regex components
_MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"

_DATE_PATTERNS: List[re.Pattern] = [
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}}\b", re.I),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+of\s+{_MONTHS},?\s+(?:19|20)\d{{2}}\b", re.I),
    re.compile(r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/(?:19|20)?\d{2}\b"),
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b", re.I),
    re.compile(rf"\b{_MONTHS}\.?\s+(?:19|20)\d{{2}}\b", re.I),
    re.compile(r"\b(?:201[89]|202[0-9])\b"), # 4-digit years 2018-2029
]

_PERIOD_PATTERNS: List[re.Pattern] = [
    re.compile(r"\b(?:Q[1-4]|[1-4]Q|FY|H[12])\s?'?(?:19|20)?\d{2}\b", re.I),
    re.compile(r"\b(?:Q[1-4]|first|second|third|fourth)\s+quarter\b", re.I),
    re.compile(r"\b(?:Q[1-4]|H[12])\b", re.I),
    re.compile(r"\bfiscal\s+(?:year\s+)?(?:19|20)?\d{2}\b", re.I),
]

_PRICE_PATTERNS: List[re.Pattern] = [
    re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:trillion|billion|million|thousand|bn|mn|tn|[BMKT]))?\b", re.I),
    re.compile(r"\b\d[\d,]*(?:\.\d+)?\s?(?:cents|dollars)\b", re.I),
]

_TICKER_GENERIC_PATTERN = re.compile(r"\$[A-Z]{1,5}\b")


def scrub_text(text: str, target_symbol: str) -> str:
    """Deterministically scrub company names, aliases, dates, prices and tickers from text.
    
    1. Replaces the target symbol and all its known aliases with [TARGET_COMPANY].
    2. Replaces other known company names and stock symbols with [OTHER_COMPANY] / [OTHER_TICKER].
    3. Replaces exact prices and dollar amounts with [PRICE].
    4. Replaces quarter / period descriptions with [PERIOD].
    5. Replaces calendar dates and year stamps with [DATE].
    """
    if not text or not isinstance(text, str):
        return ""

    out = text

    # Step 1: Replace target company aliases and ticker
    target_sym = target_symbol.upper()
    target_names = [target_sym]
    if target_sym in COMPANY_ALIASES:
        target_names.extend(COMPANY_ALIASES[target_sym])

    # Sort aliases by length descending so multi-word names match first
    for name in sorted(set(target_names), key=len, reverse=True):
        pattern = re.compile(rf"(?<![\w$]){re.escape(name)}(?:'s)?(?!\w)", re.I)
        out = pattern.sub("[TARGET_COMPANY]", out)

    # Step 2: Replace other known company names and tickers
    for other_sym, other_aliases in COMPANY_ALIASES.items():
        if other_sym == target_sym:
            continue
        all_other = [other_sym] + other_aliases
        for name in sorted(all_other, key=len, reverse=True):
            pattern = re.compile(rf"(?<![\w$]){re.escape(name)}(?:'s)?(?!\w)", re.I)
            out = pattern.sub("[OTHER_COMPANY]", out)

    # Any remaining $TICKER
    out = _TICKER_GENERIC_PATTERN.sub("[OTHER_TICKER]", out)

    # Step 3: Prices and dollar amounts
    for pat in _PRICE_PATTERNS:
        out = pat.sub("[PRICE]", out)

    # Step 4: Quarters and fiscal periods
    for pat in _PERIOD_PATTERNS:
        out = pat.sub("[PERIOD]", out)

    # Step 5: Calendar dates and years
    for pat in _DATE_PATTERNS:
        out = pat.sub("[DATE]", out)

    # Clean up excess whitespace
    out = re.sub(r"\s+", " ", out).strip()
    return out
