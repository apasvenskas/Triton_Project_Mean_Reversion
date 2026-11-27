"""One-off, additive wiring of v4_final: idle_yield_frac in BookSimParams, V4 profiles in config, v4 routing in main.
Run from v4_final/. Every replacement asserts its anchor occurs exactly once."""
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "v4_final", ROOT


def patch(rel, pairs):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, (rel, n, old[:80])
        s = s.replace(old, new)
    p.write_text(s, encoding="utf-8", newline="\n")
    print("patched", rel)


# ---------------- backtest/portfolio_sim.py ----------------
patch("backtest/portfolio_sim.py", [
    ("""    borrow_bps: float = 100.0                 # annual borrow fee on open short notional (stocks and ETFs)
    use_size_mult: bool = True
    compounding: bool = True

    def __post_init__(self) -> None:
        if self.idle not in ("none", "tbill"):
            raise ValueError("BookSimParams.idle must be 'none' or 'tbill'")""",
     """    borrow_bps: float = 100.0                 # annual borrow fee on open short notional (stocks and ETFs)
    use_size_mult: bool = True
    compounding: bool = True
    idle_yield_frac: float = 1.0              # v4: share of the T-bill rate paid on free cash (0.8 = 80% broker sweep)

    def __post_init__(self) -> None:
        if self.idle not in ("none", "tbill"):
            raise ValueError("BookSimParams.idle must be 'none' or 'tbill'")
        if not 0.0 <= self.idle_yield_frac <= 1.0:
            raise ValueError("BookSimParams.idle_yield_frac must be in [0, 1]")"""),
    ("""            if free > 0 and p.idle == "tbill":
                accr = free * rate * days / 365.0
            elif free < 0:
                accr = free * (rate + p.margin_spread) * days / 365.0
            else:
                accr = 0.0
            cash += accr
            interest += accr
            if rate_b > 0:""",
     """            if free > 0 and p.idle == "tbill":
                accr = free * rate * p.idle_yield_frac * days / 365.0
            elif free < 0:
                accr = free * (rate + p.margin_spread) * days / 365.0
            else:
                accr = 0.0
            cash += accr
            interest += accr
            if rate_b > 0:"""),
])

# ---------------- config.py ----------------
patch("config.py", [
    ("""V3B_PROMOTED = False              # updated ONLY if research/v3b_regime_lab.py passes G0, G1 and G2
V3B_DEFAULT_BOOK = "trident_v3b_regime" if V3B_PROMOTED else "trident_v2_lo"
""",
     """V3B_PROMOTED = False              # updated ONLY if research/v3b_regime_lab.py passes G0, G1 and G2
V3B_DEFAULT_BOOK = "trident_v3b_regime" if V3B_PROMOTED else "trident_v2_lo"

# --------------------------------------------------------------------------------------
# Version 4 (v4_final): L1 + R2 audit books (research/v4_audit_lab.py). The specs are the FROZEN a-priori L1 / R2 /
# V1_tsgate_eq50 definitions - v4 tuned nothing on 2019-2026. The status flags below are written ONLY from
# outputs/research/v4/verdict.json (gates G1-G5 locked in outputs/research/v4_preregistration.json).
# --------------------------------------------------------------------------------------
_V4_R2_REGIME = {"trend_sma": 50, "slope_lookback": 10, "chop_period": 14, "chop_threshold": 55.0, "breadth_sma": 50,
                 "bull_breadth_min": 0.50, "bear_breadth_max": 0.45, "vix_sma": 10, "vix_bear_min": 18.0, "min_persist": 1}
V4_BOOK_PROFILES: Dict[str, dict] = {
    "trident_v4_l1_r2": {"long": {"portfolio": "L1"},
                         "sleeves": [{"kind": "regime_overlay", "mode": "equity_short", "active_regimes": ["BEAR_ACTIVE"],
                                      "use_sub_regime": True, "weight": 0.50, "max_frac_equity": 0.50, "band": 0.01,
                                      "regime": dict(_V4_R2_REGIME)}],
                         "sim": {}},
    "trident_v4_l1_v1": {"long": {"portfolio": "L1"},
                         "v3b": {"signal": {"family": "ts_gate", "curve_min": 0.0, "soft_width": 0.0, "trend_sma": 50,
                                            "slope_lookback": 10, "require_trend": True, "impulse": "sma10"},
                                 "use_vix3m": True,
                                 "overlay": {"mode": "equity_short", "weight": 0.50, "max_frac_equity": 0.50,
                                             "band": 0.01},
                                 "throttle": None},
                         "sim": {}},
    "trident_v4_l1_lo": {"long": {"portfolio": "L1"}, "sleeves": [], "sim": {}},
}
# main.py --friction presets for book profiles (round-trip bps, borrow bps / yr, idle cash mode)
V4_FRICTION_PRESETS: Dict[str, dict] = {"base": {"rt_bps": 10.0, "borrow_bps": 100.0, "idle": "tbill"},
                                        "realistic": {"rt_bps": 20.0, "borrow_bps": 200.0, "idle": "none"},
                                        "adverse": {"rt_bps": 30.0, "borrow_bps": 300.0, "idle": "none"}}
V4_STATUS = "PENDING_AUDIT"       # LIVE_ELIGIBLE | PAPER_TRADE_AND_PIT_VALIDATION_REQUIRED | PAPER_ONLY | NOT_ELIGIBLE
V4_CANDIDATE: Optional[str] = None            # book the verdict refers to (a research label, not a live default)
V4_LIVE_ELIGIBLE = False                      # True ONLY if the v4 verdict passes every gate G1-G5
V4_LIVE_DEFAULT_BOOK: Optional[str] = None    # never set unless V4_LIVE_ELIGIBLE
V4_ACTIVE_PROFILE: Optional[str] = V4_LIVE_DEFAULT_BOOK   # no live-trading default: v4 profiles run as research / paper
"""),
])

# ---------------- main.py ----------------
patch("main.py", [
    ("""                   + sorted(config.V3B_BOOK_PROFILES),
                   default=config.ACTIVE_PROFILE,""",
     """                   + sorted(config.V3B_BOOK_PROFILES) + sorted(config.V4_BOOK_PROFILES),
                   default=config.ACTIVE_PROFILE,"""),
    ("""    p.add_argument("--cost-stress", action="store_true", help="add the 10 / 20 / 30 bps round-trip slippage stress")""",
     """    p.add_argument("--cost-stress", action="store_true", help="add the 10 / 20 / 30 bps round-trip slippage stress")
    p.add_argument("--friction", choices=sorted(config.V4_FRICTION_PRESETS), default=None,
                   help="book profiles: base | realistic | adverse preset (round-trip bps, borrow bps, idle cash)")"""),
    ("""    is_v3b = args.profile in config.V3B_BOOK_PROFILES
    is_v3 = args.profile in config.V3_BOOK_PROFILES
    spec = (config.V3B_BOOK_PROFILES[args.profile] if is_v3b else
            config.V3_BOOK_PROFILES[args.profile] if is_v3 else config.V2_BOOK_PROFILES[args.profile])""",
     """    is_v4 = args.profile in config.V4_BOOK_PROFILES
    is_v3b = args.profile in config.V3B_BOOK_PROFILES
    is_v3 = args.profile in config.V3_BOOK_PROFILES
    spec = (config.V4_BOOK_PROFILES[args.profile] if is_v4 else
            config.V3B_BOOK_PROFILES[args.profile] if is_v3b else
            config.V3_BOOK_PROFILES[args.profile] if is_v3 else config.V2_BOOK_PROFILES[args.profile])"""),
    ("""    need_macro = is_v3 or is_v3b or any(sl.get("kind") == "stat_regime_overlay" for sl in spec.get("sleeves", []))""",
     """    need_macro = (is_v3 or is_v3b or "v3b" in spec
                  or any(sl.get("kind") == "stat_regime_overlay" for sl in spec.get("sleeves", [])))"""),
    ("""    rt = None if args.cost_bps is None else 2.0 * args.cost_bps
    if is_v3b:
        promoted_flag = config.V3B_PROMOTED""",
     """    rt = None if args.cost_bps is None else 2.0 * args.cost_bps
    if args.friction is not None:
        fp = config.V4_FRICTION_PRESETS[args.friction]
        rt = rt if rt is not None else float(fp["rt_bps"])
        over.setdefault("borrow_bps", float(fp["borrow_bps"]))
        over.setdefault("idle", fp["idle"])
    if is_v4:
        promoted_flag = config.V4_LIVE_ELIGIBLE
        ver_label, def_book = "v4", config.V4_LIVE_DEFAULT_BOOK
    elif is_v3b:
        promoted_flag = config.V3B_PROMOTED"""),
    ("""    print(f" PROJECT TRIDENT {ver_label} | book '{args.profile}' | {json.dumps(spec)}")""",
     """    print(f" PROJECT TRIDENT {ver_label} | book '{args.profile}' | {json.dumps(spec)}")
    if is_v4 and not config.V4_LIVE_ELIGIBLE:
        print(f" RESEARCH / PAPER ONLY - NOT LIVE ELIGIBLE (V4_STATUS={config.V4_STATUS}). This run never places orders.")"""),
    ("""    if (args.profile in config.V2_BOOK_PROFILES or args.profile in config.V3_BOOK_PROFILES
            or args.profile in config.V3B_BOOK_PROFILES):
        return run_v2_book(args)""",
     """    if (args.profile in config.V2_BOOK_PROFILES or args.profile in config.V3_BOOK_PROFILES
            or args.profile in config.V3B_BOOK_PROFILES or args.profile in config.V4_BOOK_PROFILES):
        return run_v2_book(args)"""),
])
print("ok")
