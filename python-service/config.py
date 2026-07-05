"""
config.py — Central configuration for the multi-asset Polymarket 5-minute
scalper (ChainVector edition).

Every asset declares:
  • Polymarket 5-minute series slug (<sym>-updown-5m)
  • The futures/spot symbol used for the live price oracle (Hyperliquid perp coin)
  • Per-asset volatility reference used to scale distance / volatility scoring

External data:
  • Polymarket   — trading execution (orders, orderbooks, positions, settlement).
  • ChainVector  — the SOLE signals provider (https://chainvector.com/docs):
    taker order-flow (CVD), cross-venue futures momentum, probability engine,
    one-call signals snapshot (whale pressure, book imbalance, cascade risk,
    funding squeeze), risk index, liquidation heatmap, prediction-market quote
    stability + model edge, realized vol and regime classification.
  • Hyperliquid public feed — live mark/oracle PRICE reference only (matches
    the sub-second cadence the tracker needs; polled ~1/s, which no metered
    API should be asked to do). It contributes no derived signals.

Credentials (Polymarket wallet private key + funder address, ChainVector API
key) are loaded from a `.env.local` file next to this project (never
committed — see `.env.example` for the template).
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# ── Credential / env loading ─────────────────────────────────────────────────
_THIS_DIR = Path(__file__).resolve().parent          # .../Polymarket_5m_scalper_CV/python-service
_PROJECT_DIR = _THIS_DIR.parent                       # .../Polymarket_5m_scalper_CV


def _candidate_env_paths() -> list[Path]:
    """Ordered list of .env.local locations to try (first existing wins per-key)."""
    return [
        _PROJECT_DIR / ".env.local",                  # project-local (preferred)
        _THIS_DIR / ".env.local",
    ]


# Tracks which .env.local file defined each variable (kept for reporting).
_ENV_SOURCES: dict[str, Path] = {}


def _load_env() -> Optional[Path]:
    """Load every .env.local found (in priority order) into os.environ without
    clobbering values already set. Returns the highest-priority path found."""
    first: Optional[Path] = None
    for p in _candidate_env_paths():
        try:
            if not p.exists():
                continue
        except OSError:
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            if k not in _ENV_SOURCES:
                _ENV_SOURCES[k] = p
            os.environ.setdefault(k, v.strip())
        if first is None:
            first = p
    return first


ENV_PATH: Optional[Path] = _load_env()


# ── ChainVector (sole external signals provider) ─────────────────────────────
CHAINVECTOR_API_KEY = os.environ.get("CHAINVECTOR_API_KEY", "")
CHAINVECTOR_BASE = "https://chainvector.com/api/v1"
CHAINVECTOR_ENABLED = True

# Taker order-flow confirmation (/orderflow/cvd).
# How many trailing 1-minute CVD buckets to aggregate into the buy fraction.
# 2 buckets on a 5m contract: flow older than ~2 minutes is stale context for
# a window that only lives 5.
CV_FLOW_LOOKBACK_MIN = 2
CV_FLOW_CACHE_TTL_S = 10.0      # halve the 15m TTL — 3x more windows per hour

# One-call bot decision snapshot (/signals/snapshot). Bundles cross-venue
# momentum, order-book imbalance, whale pressure, liquidation cascade risk,
# the OI-weighted funding composite and the squeeze gauge — all sampled at the
# same instant. One request per asset per scan cycle instead of six.
CV_SNAPSHOT_CACHE_TTL_S = 5.0

# Cross-venue futures momentum scorecard (inside /signals/snapshot; falls back
# to GET /momentum when the snapshot block is unavailable).
CV_MOMENTUM_CACHE_TTL_S = 5.0
# EV weight: momentum agreement folded into the confirmation blend (see
# W_CV_MOMENTUM below). Veto: block entries when the cross-venue momentum is
# STRONGLY against our direction (signed aggregate_score <= -threshold).
CV_MOM_VETO_ENABLED = True
CV_MOM_VETO_SCORE = 60.0        # −100..+100 scale; 60 = decisively against us

# Probability engine (/probability): terminal P(price > target at horizon end)
# from a six-estimator convex ensemble (Gaussian CDF, 5-state Markov, BS digital
# Φ(d₂), GBM Monte Carlo, Student-t Monte Carlo, empirical bootstrap) on
# tick-derived 1m bars. Checked for EVERY candidate with target = the contract's
# strike and close_ts = its exact close time (the engine computes the precise
# TTE — no bucket rounding). Used two ways:
#   • EV weight — P(our side) joins the confirmation blend (W_CV_PROB below).
#   • Veto — block the entry when the ensemble is strongly AGAINST our side:
#     p_side <= implied_prob − CV_PROB_VETO_MARGIN (e.g. paying 96c while the
#     ensemble sees <= 81% is a hard no). Fails open when unavailable.
CV_PROB_ENABLED = True
CV_PROB_CACHE_TTL_S = 5.0       # strikes/close_ts are fixed per contract; refresh
                                # ~12x/min — a 5m window reprices fast
CV_PROB_VETO_ENABLED = True
CV_PROB_VETO_MARGIN = 0.15      # veto if ensemble p(side) <= implied − this

# Touch probability (/probability kind=touch): P(price TOUCHES the strike
# before the window closes) — a direct flip-risk read for a deep-ITM binary.
# RECORDED by default (logged per entry decision); --touch-veto arms it as a
# gate: veto when P(touch) >= CV_TOUCH_VETO_PROB.
CV_TOUCH_RECORD = True
CV_TOUCH_VETO_ENABLED = False
CV_TOUCH_VETO_PROB = 0.60

# Whale pressure (from /signals/snapshot; dedicated endpoint /whale-pressure).
# pressure_score 0..100 with direction buying/selling. EV weight when it
# agrees with our side (W_CV_WHALE below); recorded otherwise.
# Order-book imbalance (from /signals/snapshot): cross-venue depth-20
# imbalance in [-1, +1], + = bid-heavy. Small EV weight (W_CV_BOOK below).

# ChainVector Risk Index (/risk-index): one 0-100 market-stress number per
# asset (cascade 25% + squeeze 20% + vol stress 20% + funding extremity 15% +
# whale aggression 10% + book fragility 10%). Global entry circuit breaker:
# no NEW entries while the asset's index >= CV_RISK_VETO_SCORE (labels: 65+
# high, 80+ extreme). Positions already held are managed/exited normally.
CV_RISK_VETO_ENABLED = True
CV_RISK_VETO_SCORE = 75.0
CV_RISK_CACHE_TTL_S = 30.0

# Liquidation cascade risk (inside /signals/snapshot; dedicated endpoint
# /liquidations/cascade-risk). Veto entries when a cascade is likely AND its
# side would move price AGAINST us: cascade_side="longs" (long liqs → price
# down) vetoes UP entries; "shorts" (short liqs → price up) vetoes DOWN.
CV_CASCADE_VETO_ENABLED = True
CV_CASCADE_VETO_SCORE = 70.0

# Funding-squeeze gauge (inside /signals/snapshot). A crowded side being
# squeezed produces forced flow in squeeze_direction. RECORDED by default;
# --squeeze-veto arms it: veto when aggregate_score >= CV_SQUEEZE_VETO_SCORE
# and squeeze_direction is against our side. (The `squeeze` strategy instead
# REQUIRES alignment — see STRATEGY below.)
CV_SQUEEZE_VETO_ENABLED = False
CV_SQUEEZE_VETO_SCORE = 70.0

# Polymarket prediction bid-price stability (/predictions/stability).
# stability_score 0..100 (100 = tight, frozen quote — the crowd agrees);
# momentum_score −100..+100 is the signed YES-mid repricing speed. We veto
# entries whose quote is churning (unstable) or actively repricing AGAINST our
# side — the API-side complement of the local bid-history gate. ChainVector
# samples the venue book every ~10s, so it has history even before this
# process has watched the market.
CV_STAB_GATE_ENABLED = True
CV_STAB_WINDOW = "30s"          # 30s | 1m | 5m — the 30s window matches a 5m
                                # contract's repricing cadence (1m spans 20% of
                                # the whole window)
CV_STAB_MIN_SCORE = 35.0        # veto if stability_score < this
CV_STAB_MOM_VETO = 50.0         # veto if signed momentum <= -this (repricing against us)
CV_STAB_CACHE_TTL_S = 5.0

# Model-vs-market edge (/predictions/edge, venue=polymarket). RECORDED signal
# (logged per entry decision) in the scalp/regime/squeeze strategies; the
# `edge` strategy uses it as an entry REQUIREMENT (see CV_EDGE_* below).
CV_EDGE_CACHE_TTL_S = 10.0

# Liquidation heatmap (/liquidations/heatmap) — feeds the strike-relative
# flip-probability composite used by the per-symbol flip-prob veto.
CV_HEATMAP_CACHE_TTL_S = 60.0

# Recorded context signals (logged to logs/cv_signals_<date>.jsonl at entry
# decisions; never gate): realized-vol battery + expected move (/volatility),
# regime classifier (/regime), cascade risk, funding, squeeze, risk index,
# touch probability and model edge.
CV_RECORD_SIGNALS = True
CV_VOL_CACHE_TTL_S = 30.0
CV_REGIME_CACHE_TTL_S = 30.0
CV_CASCADE_CACHE_TTL_S = 15.0


# ── Strategy selection (--strategy) ──────────────────────────────────────────
# Four ChainVector-driven playbooks share the scan/score/execute machinery:
#   "scalp"   — (default) deep-ITM 95-99c momentum scalp in the final minutes.
#               All CV EV weights + vetoes active.
#   "regime"  — regime-adaptive scalp (/regime classifier as a gate):
#               • cascading → no new entries at all;
#               • trending AGAINST our side (confidence >= REGIME_MIN_CONF)
#                 → veto;
#               • trending WITH our side (confidence >= REGIME_TREND_CONF)
#                 → allow earlier entries (TTE up to REGIME_TREND_MAX_TTE);
#               • choppy → demand extra cushion (distance floor bump).
#   "edge"    — model-vs-market value entries: widen the price band down to
#               EDGE_PRICE_BAND_LO, allow TTE up to EDGE_MAX_TTE_MINUTES, and
#               require BOTH (a) the probability ensemble to beat the implied
#               prob by CV_EDGE_MIN_MARGIN and (b) /predictions/edge
#               (full-precision, venue=polymarket) buy_edge >= CV_EDGE_MIN_BUY
#               net of the spread.
#   "squeeze" — forced-flow alignment: only enter when the funding-squeeze
#               gauge (>= SQUEEZE_MIN_SCORE with squeeze_direction agreeing)
#               or the cascade composite (>= SQUEEZE_CASCADE_MIN with
#               cascade_side fueling our direction) says leveraged positioning
#               is primed to move price TOWARD our side.
STRATEGY = "scalp"

# regime strategy knobs (5m window: base scalp band is the final 1.5 minutes;
# a confident trending-with regime unlocks entries up to 2.5 minutes out)
REGIME_MIN_CONF = 0.50          # trending-against veto needs this confidence
REGIME_TREND_CONF = 0.60        # trending-with early entries need this
REGIME_TREND_MAX_TTE = 2.5      # minutes; early-entry TTE cap when trending with us
REGIME_BASE_TTE_MINUTES = 1.5   # normal scalp window; entries earlier than this
                                # need a trending-with regime (set at startup)
REGIME_CHOPPY_DIST_BUMP = 0.15  # added to the distance-score floor when choppy

# edge strategy knobs (up to 4 minutes out = 80% of the 5m window, mirroring
# the 15m program's 12-of-15 ratio)
EDGE_PRICE_BAND_LO = 55         # widen the entry band down to this ask (cents)
EDGE_MAX_TTE_MINUTES = 4.0      # allow entries this early in the window
CV_EDGE_MIN_MARGIN = 0.04       # ensemble p(side) must be >= implied + this
CV_EDGE_MIN_BUY = 0.02          # /predictions/edge buy_edge (net of spread) floor
EDGE_CONFIDENCE_THRESHOLD = 35.0  # confidence floor for edge entries

# squeeze strategy knobs
SQUEEZE_MIN_SCORE = 55.0        # funding-squeeze aggregate needed for alignment
SQUEEZE_CASCADE_MIN = 55.0      # or cascade composite fueling our side


# ── Polymarket (execution venue) ─────────────────────────────────────────────
POLYMARKET_HOST       = os.environ.get("POLYMARKET_HOST", "https://clob.polymarket.com")
POLYMARKET_GAMMA_HOST = os.environ.get("POLYMARKET_GAMMA_HOST", "https://gamma-api.polymarket.com")
POLYMARKET_DATA_HOST  = os.environ.get("POLYMARKET_DATA_HOST", "https://data-api.polymarket.com")
POLYMARKET_SITE_HOST  = os.environ.get("POLYMARKET_SITE_HOST", "https://polymarket.com")

POLYMARKET_PRIVATE_KEY   = os.environ.get("POLYMARKET_PRIVATE_KEY", "")
POLYMARKET_PROXY_ADDRESS = os.environ.get("POLYMARKET_PROXY_ADDRESS", "")
# Signature type 3 (POLY_1271 deposit wallet) is what current website-created
# accounts use; 0 = raw EOA, 1/2 = legacy Magic/browser proxy accounts.
_sig_default = "3" if POLYMARKET_PROXY_ADDRESS else "0"
POLYMARKET_SIGNATURE_TYPE = int(os.environ.get("POLYMARKET_SIGNATURE_TYPE") or _sig_default)
POLYMARKET_API_KEY        = os.environ.get("POLYMARKET_API_KEY", "")
POLYMARKET_API_SECRET     = os.environ.get("POLYMARKET_API_SECRET", "")
POLYMARKET_API_PASSPHRASE = os.environ.get("POLYMARKET_API_PASSPHRASE", "")


# ── Asset registry ───────────────────────────────────────────────────────────
@dataclass(frozen=True)
class AssetConfig:
    """Everything needed to scan + price one asset's Polymarket 5-minute market."""
    symbol: str               # short label, e.g. "ETH"
    series_slug: str          # Polymarket series slug, e.g. "eth-updown-5m"
    futures_coin: str         # Hyperliquid perp coin name, e.g. "ETH"
    # Reference 5-minute realized move (fractional, e.g. 0.0020 = 0.20%). Used
    # to scale distance-from-strike into "sigmas" and to normalize the volatility
    # penalty. Scaled from the calibrated 15m references by sqrt(5/15) ≈ 0.577
    # (Brownian scaling); recalibrate from realized 5m data over time.
    ref_vol_5m: float
    # Optional per-asset override of the minimum distance-from-strike gate
    # (distance survival score, 0-1). None → use the global MIN_DISTANCE_SCORE.
    min_distance_score: Optional[float] = None
    # Per-asset raw oracle-distance floor (fraction) for the oracle-dist gate;
    # overrides the global MIN_ORACLE_DISTANCE_PCT. Set higher for fast-reversal
    # assets that flip even from a survival-score-"safe" cushion.
    min_oracle_dist_pct: Optional[float] = None
    # Human-readable market slug (for logging / URL reconstruction only).
    slug: str = ""


# 5-minute volatility references (fractional move over a full 5m window),
# scaled from the calibrated 15m values by sqrt(1/3). Recalibrate from
# realized data. Polymarket runs "<sym>-updown-5m" series for exactly these
# seven assets (verified live against the Gamma API — ADA/LINK/LTC/AVAX/SUI/
# PEPE/SHIB/TRX/DOT/NEAR have no 5m up/down series). The daemon re-verifies
# each series at startup so newly listed/delisted series are visible in logs.
ASSETS: dict[str, AssetConfig] = {
    "ETH":  AssetConfig("ETH",  "eth-updown-5m",  "ETH",  ref_vol_5m=0.0020, min_oracle_dist_pct=0.0017, slug="eth-updown-5m"),
    "SOL":  AssetConfig("SOL",  "sol-updown-5m",  "SOL",  ref_vol_5m=0.0029, min_oracle_dist_pct=0.0006, slug="sol-updown-5m"),
    "XRP":  AssetConfig("XRP",  "xrp-updown-5m",  "XRP",  ref_vol_5m=0.0032, min_oracle_dist_pct=0.0006, slug="xrp-updown-5m"),
    # HYPE is prone to fast last-minute drops; require more cushion from strike
    # (higher distance survival score) than the global floor before entering.
    "HYPE": AssetConfig("HYPE", "hype-updown-5m", "HYPE", ref_vol_5m=0.0040,
                        min_distance_score=0.60, min_oracle_dist_pct=0.0012,
                        slug="hype-updown-5m"),
    "DOGE": AssetConfig("DOGE", "doge-updown-5m", "DOGE", ref_vol_5m=0.0038, slug="doge-updown-5m"),
    "BNB":  AssetConfig("BNB",  "bnb-updown-5m",  "BNB",  ref_vol_5m=0.0023, min_oracle_dist_pct=0.0017, slug="bnb-updown-5m"),
    # BTC: lowest-beta of the set, so a smaller ref vol and a tighter raw
    # oracle-distance floor than the alts. The --skip-occupied guard keeps it
    # from co-holding a window a dedicated BTC bot already entered.
    "BTC":  AssetConfig("BTC",  "btc-updown-5m",  "BTC",  ref_vol_5m=0.0017,
                        min_oracle_dist_pct=0.0014, slug="btc-updown-5m"),
}

# Scan order (also the deterministic tie-break order for equal scores).
# Historically net-negative symbols (ETH, BNB, BTC) come LAST in scan order
# (order is the ranking tie-break) with tight contract caps; the bid-stability
# gates + dollar stop provide the reversal protection.
SCAN_ORDER = ["DOGE", "HYPE", "XRP", "SOL", "ETH", "BNB", "BTC"]

# Per-symbol contract caps (regime-tunable via CLI). Bounds bid-collapse tail
# losses on thin-book symbols. {} = no caps.
SYMBOL_CONTRACT_CAPS = {"BNB": 60, "ETH": 80}

# Per-symbol cushion/sigma entry gate (regime-tunable via CLI). Skip entries
# where abs(distance_pct) < K*sigma_remaining. {} = no gating.
SYMBOL_CUSHION_SIGMA_MIN = {}

# Per-symbol flip_prob (reversal probability from the ChainVector liquidation
# heatmap composite) entry veto. {} = off.
SYMBOL_FLIP_PROB_VETO = {}

# Real-UTC hours during which NEW entries are vetoed (positions already held
# are still managed/exited normally). Empty set = no blocking. Hours
# {23,3,7,11,12} historically concentrated ~90% of the scalper's net loss
# (mostly large STOP_LOSS/DOLLAR_STOP reversals). Override via
# --block-utc-hours "23,3,7,11,12" or clear via --no-block-utc-hours.
BLOCKED_UTC_HOURS = {23, 3, 7, 11, 12}


# ── Strategy constants ───────────────────────────────────────────────────────
# Contract eligibility
MIN_TTE_MINUTES = 0.0          # exclusive lower bound (TTE must be > 0)
# Inclusive upper bound on time-to-expiration. Raising this lets the scanner
# consider contracts EARLIER in the window (more candidates, earlier entries).
# Trade-off: more time left ⇒ larger expected remaining move ⇒ the distance
# survival probability is (correctly) lower, so the model demands more cushion
# from strike, and a position carries slightly more reversal risk.
# 1.5 of 5 minutes = the final 30% of the window (the 15m program used 4/15).
MAX_TTE_MINUTES = 1.5

# High-probability price band (cents). A side qualifies if its ASK is in band.
PRICE_BAND_LO = 95
PRICE_BAND_HI = 99
# Max price we will ENTER at. 99c entries risk 99c to make 1c (need >99% just to
# break even), so 98-99c is exit-only by default (see the HP momentum path).
ENTRY_PRICE_MAX = 97

# Liquidity floor: minimum top-of-book size (contracts) on the side we'd buy.
MIN_TOP_OF_BOOK_SIZE = 1
MIN_TOTAL_DEPTH = 1

# ── BID-STABILITY entry gate (local bid history) ─────────────────────────────
# Only enter when the Polymarket bid on OUR side has been stable or slowly
# rising over the last few scans. Blocks the classic reversal entry: model
# still likes the contract but the bid is actively stepping DOWN (market
# pricing in the flip before the oracle shows it). Requires a short observation
# window before the first entry in a market (~2-3 scans), which also acts as a
# natural "confirm before chase" delay. Complemented by the ChainVector
# /predictions/stability gate (CV_STAB_* above), which sees the venue-side
# quote history even before this process has watched the market.
BID_STAB_ENABLED = True
BID_STAB_LOOKBACK_S = 25.0      # history window (45s on 15m; a 5m contract
                                # reprices ~3x faster)
BID_STAB_MIN_SAMPLES = 3        # need >= this many bid samples in window
BID_STAB_MIN_SPAN_S = 6.0       # samples must span at least this long
BID_STAB_MAX_DROP_FROM_PEAK = 1 # veto if bid is >1c below its window peak
BID_STAB_MAX_RISE = 4           # veto if bid rose >4c in window (spike chase)

# ── HIGH-PRICE (98-99c) MOMENTUM ENTRIES ─────────────────────────────────────
# Above ENTRY_PRICE_MAX the payoff is brutally asymmetric (risk 98 to make 2),
# so 98-99c is exit-only by DEFAULT. But the specific pattern "bid just ROSE
# into the level (e.g. 97c -> 98c) close to TTE and is holding at its peak,
# with clean signals" is the book confirming the move. This gate admits ONLY
# that pattern, on top of the normal bid-stability gate:
HP_ENTRY_ENABLED = True
HP_ENTRY_MAX = 99          # absolute ceiling for high-price entries
HP_MIN_NET_RISE = 1        # bid must have RISEN >= this many cents in lookback
HP_MAX_DROP_FROM_PEAK = 0  # and be sitting AT its window peak (no fade off top)
HP_MIN_EDGE = 0.005        # model prob must beat implied by >= 0.5pt (vs
                           # MIN_EDGE 0.0 for the standard <=97c path); at 99c
                           # this demands p >= 0.995
HP_MAX_TTE_MINUTES = 1.0   # last minute only — less runway for a reversal
HP_SIZE_FRACTION = 0.5     # halve Kelly size on 98-99c entries (tail asymmetry)

# Probability model.
#
# Three formulations are available (set PROBABILITY_MODEL):
#   "market_anchored" — (default, recommended for the 95-99c band) anchors the
#                    win probability on the MARKET-IMPLIED probability (the price),
#                    then tilts it up/down in log-odds space by the full signal
#                    blend (distance/survival + momentum + futures + orderbook +
#                    time-decay + ChainVector flow/momentum/probability/whale/
#                    book), minus the volatility penalty. The market price is
#                    treated as the base rate; our edge is whether the signals
#                    add positive confirmation on top of it.
#   "anchored"      — anchors on the from-scratch distance survival probability
#                    instead of the market price. More skeptical of the market.
#   "weighted_sum"  — the literal additive spec blend (kept for reference).
PROBABILITY_MODEL = "market_anchored"

# Additive blend weights (used by "weighted_sum"; also weight the confirmation
# blend in the anchored models). Distance is the anchor in anchored mode.
W_DISTANCE = 0.40
W_MOMENTUM = 0.20
W_FUTURES = 0.20
W_ORDERBOOK = 0.10
W_TIME_DECAY = 0.10
# ChainVector aggregated taker order-flow confirmation (/orderflow/cvd).
# Weighted into the anchored confirmation blend. Raise to make derivatives
# flow matter more.
W_FLOW = 0.30
# ChainVector cross-venue futures momentum scorecard (/momentum via snapshot),
# mapped to [0,1] (0.5 = neutral). EV weight when it agrees; the
# strong-disagreement veto lives in CV_MOM_VETO_* above.
W_CV_MOMENTUM = 0.25
# ChainVector probability-engine ensemble (/probability) — P(our side wins) at
# the contract's exact close time. The strongest single confirmation (it IS a
# terminal probability, the quantity we're pricing), so it carries the largest
# weight in the blend. The strong-disagreement veto lives in CV_PROB_VETO_*.
W_CV_PROB = 0.35
# ChainVector whale pressure (from /signals/snapshot): large-trade aggression
# 0..100 signed by direction (buying/selling). Mapped to [0,1] agreement.
W_CV_WHALE = 0.15
# ChainVector cross-venue order-book imbalance (from /signals/snapshot):
# depth-20 imbalance in [-1,+1], + = bid-heavy. Mapped to [0,1] agreement.
W_CV_BOOK = 0.10

# Anchored-model tuning.
# How strongly a fully-positive (1.0) vs fully-negative (0.0) confirmation blend
# tilts the log-odds. Higher = momentum / futures / flow matter more relative
# to raw distance (more aggressive entries when signals align).
CONFIRMATION_SENSITIVITY = 4.5
# How strongly the volatility penalty pulls down the log-odds.
VOL_LOGIT_PENALTY = 4.0

# ── Drift-aware entry survival ───────────────────────────────────────────────
# Project recent futures velocity over the remaining window and shift the
# effective distance-from-strike by it before the survival score + oracle gate.
# Blocks 'ITM but momentum carrying price back to the strike' entries.
DRIFT_ENTRY_ENABLED = False
DRIFT_ENTRY_CAP_SEC = 60.0
DRIFT_ENTRY_DAMP    = 0.6

# ── Markov momentum second-opinion ───────────────────────────────────────────
# Per-asset empirical 1-min Markov transition model (ChainVector /candles),
# forward-propagated over the remaining minutes to estimate P(stay on our side).
# Blended into the confirmation tilt (W_MARKOV) and optionally used as a veto.
MARKOV_ENABLED      = False
MARKOV_VETO_ENABLED = False
MARKOV_MIN_P_STAY   = 0.55
W_MARKOV            = 0.30
MARKOV_INTERVAL     = "1m"
MARKOV_LOOKBACK_MIN = 240
MARKOV_REFRESH_S    = 120.0

# Probability clamp
PROB_MIN = 0.01
PROB_MAX = 0.999

# Confidence blend weights (output scaled to 0-100).
C_PROBABILITY = 0.50
C_EV = 0.30
C_DISTANCE = 0.20

# ── Entry gates ──────────────────────────────────────────────────────────────
# probability must beat implied by at least this margin (edge floor). Note EV in
# cents == 100 * edge, so this is also the de-facto EV floor. Keep >= 0 so we
# never knowingly enter a -EV position (the strategy's core constraint).
MIN_EDGE = 0.0
# minimum standard expected value (net cents per contract) to enter.
MIN_EV_CENTS = 0.0
# minimum unified confidence (0-100) to enter.
CONFIDENCE_THRESHOLD = 45.0
# minimum futures alignment score (0-1). Set low so neutral futures don't block;
# strongly-opposing futures still pull probability (and thus edge) down.
MIN_FUTURES_ALIGNMENT = 0.20
# minimum distance score (0-1) — the contract must be meaningfully ITM.
MIN_DISTANCE_SCORE = 0.40

# ── Oracle-distance entry gate (raw distance from strike, NOT survival score) ──
# Default OFF (enable with --oracle-dist-gate). The survival score
# Phi(dist/sigma) saturates to ~1 near expiry, so a contract sitting 0.005% off
# the strike still passes the 0.40/0.60 floors — that "on the strike" state is
# the dominant loser pattern. When enabled we additionally require the SIGNED
# oracle distance on the ITM side to be >= this fraction (0.0003 = 0.03%). A
# non-positive distance (oracle already OTM while the book still shows 95-98c —
# a stale-book divergence trap) is therefore also rejected.
ORACLE_DIST_GATE_ENABLED = False
MIN_ORACLE_DISTANCE_PCT = 0.0003     # fraction; set via --min-oracle-dist-pct (in %)

# ── Position sizing ──────────────────────────────────────────────────────────
KELLY_MULTIPLIER = 0.25         # quarter-Kelly
MAX_POSITION_FRACTION = 0.05    # 5% of account equity (hard cap)
MIN_POSITION_FRACTION = 0.0025  # 0.25% of account equity (hard floor)
# Exchange trading fee rate (used in net-payout / Kelly edge calc). Polymarket
# 5m crypto markets charge taker fees of a similar magnitude to the tuned
# engine's original venue, so the conservative cost model carries over.
MAKER_FEE_RATE = 0.0175

# ── Risk management (cents of contract market value) ─────────────────────────
# NOTE: exits have at most ~1.5 minutes of runway on a 5m contract — the
# monitor loop runs every second, which is plenty, but resting TPs have less
# time to fill passively than on the 15m program.
STOP_LOSS_CENTS = 30            # exit if market value falls below 30c
TAKE_PROFIT_CENTS = 99          # exit when value reaches 99c
MAX_LOSS_PER_TRADE = 0.0        # hard per-position USD stop (0=off; CLI: --max-loss-per-trade)

# Oracle stop-guard. Suppress the mark-based DOLLAR_STOP / STOP_LOSS while the
# futures oracle still shows the position comfortably ITM (signed dist on our
# side AND drift-aware P(end OTM) <= max). Prevents cutting winners on transient
# bid panic; a genuine reversal pushes the oracle toward the strike, p_otm rises
# above the threshold, and both stops immediately re-enable.
ORACLE_STOP_GUARD_ENABLED  = True
ORACLE_STOP_GUARD_MAX_POTM = 0.35
TAKE_PROFIT_ENABLED = True      # master switch for take-profit
# Resting take-profit: instead of polling the bid and selling via IOC, rest a
# good-till-canceled limit SELL at the TP price right after entry. Fills passively
# (maker) at the full TP price without crossing the spread; canceled-with-
# confirmation before any stop-loss / settlement sell to avoid double-selling.
RESTING_TP_ENABLED = False      # toggled on by --resting-tp-enabled
RESTING_TP_PRICE = TAKE_PROFIT_CENTS   # price (cents) to rest the sell at

# ── Futures-cross fast-exit (leading reversal signal) ─────────────────────────
# Optional (default OFF; enable with --futures-cross-exit). While holding we
# recompute the signed distance-from-strike from the live oracle each monitor
# tick; if the oracle crosses to the WRONG side of the strike (against our
# position) by at least CROSS_EXIT_BUFFER_PCT for CROSS_EXIT_CONFIRM_POLLS
# consecutive polls, we cancel the resting TP and flatten immediately.
FUTURES_CROSS_EXIT_ENABLED = False
CROSS_EXIT_BUFFER_PCT = 0.0002       # fraction past the strike before exiting (0.02%)
CROSS_EXIT_CONFIRM_POLLS = 2         # consecutive crossed polls required (anti-noise)

# ── Predictive cross-exit (drift-aware; exits BEFORE the cross) ───────────────
# Optional (default OFF; enable with --predict-cross-exit). Estimates the
# probability the contract ENDS OTM at expiry from: signed distance-from-strike,
# the recent futures velocity projected over the remaining time (drift), and
# the remaining volatility. Exit when that probability >= CROSS_EXIT_PROB for
# CROSS_EXIT_CONFIRM_POLLS consecutive polls — while the bid is still high.
PREDICT_CROSS_EXIT_ENABLED = False
CROSS_EXIT_PROB = 0.45               # exit when predicted P(end OTM) >= this

# ── In-position logging (oracle / bid / predicted-cross per tick) ─────────────
# Appends one row per monitor tick while holding to logs/inpos_<date>.csv.
# On by default (cheap; only writes during the <=1.5-min hold). Disable with
# --no-inpos-log.
INPOS_LOG_ENABLED = True

# In-position SHADOW flip-composite snapshot (log-only). Captures the composite
# track in the final minutes so a late reversal is not invisible.
INPOS_SHADOW_ENABLED = True
INPOS_SHADOW_MINS = 1.5     # only snapshot inside the final N minutes
INPOS_SHADOW_EVERY_S = 5.0  # throttle: at most one snapshot per N seconds

# One position at a time across the entire system.
MAX_CONCURRENT_POSITIONS = 1

# ── Cross-bot coordination ────────────────────────────────────────────────────
# If the scalper shares a Polymarket account with other bots trading the SAME
# series, two bots co-holding one market tangles exits and PnL accounting.
# When enabled, before entering the scalper checks the account for an existing
# position on that exact ticker and stands down if one is found. Disable with
# --no-skip-occupied. Fails OPEN (enters) if the positions read errors out.
SKIP_OCCUPIED_MARKETS = True

# ── Patient top-up (complete under-filled winners as depth reappears) ─────────
# Default OFF (enable with --topup-enabled). Winning sides often only PARTIALLY
# fill at entry (thin book on the favored side — adverse selection), while
# losers fill fully. A still-under-filled position is topped up on later monitor
# ticks toward its original target size, but ONLY after a FULL fresh re-score of
# the held contract still passes every entry gate and the ask is within the edge
# cap. Throttled, attempt-capped, and disabled in the final stretch.
TOPUP_ENABLED = False
TOPUP_INTERVAL_S = 3.0          # min seconds between top-up attempts
TOPUP_MAX_ATTEMPTS = 6          # cap attempts per position
TOPUP_MIN_SECONDS_LEFT = 20.0   # stop topping up inside the final N seconds

# ── Loop timing ──────────────────────────────────────────────────────────────
SCAN_INTERVAL_S = 1.0           # how often to refresh during monitoring
IDLE_SCAN_INTERVAL_S = 2.0      # scan cadence when flat and hunting
PRICE_POLL_INTERVAL_S = 1.0     # futures price tracker poll cadence

# ── Session safety ───────────────────────────────────────────────────────────
MAX_DAILY_LOSS = 50.0           # USD hard stop for the day
MAX_DAILY_TRADES = 100

# ── Paths ────────────────────────────────────────────────────────────────────
# All runtime artifacts (logs/ + trades.db) live under the package directory by
# default and are created at runtime by the running user — no root needed.
# Set SCALPER_DATA_DIR to relocate them explicitly. If the preferred location
# isn't writable (e.g. the image was built as root and the container runs as a
# non-root user, so /app is root-owned), we fall back automatically to the
# user's home dir, then the system temp dir, so the daemon always starts.
def _is_writable_dir(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".wtest_{os.getpid()}"
        probe.touch()
        probe.unlink()
        return True
    except OSError:
        return False


def _pick_data_dir() -> Path:
    candidates: list[Path] = []
    explicit = os.environ.get("SCALPER_DATA_DIR")
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.append(_THIS_DIR)
    try:
        candidates.append(Path.home() / ".polymarket_scalper")
    except (RuntimeError, OSError):
        pass
    candidates.append(Path(tempfile.gettempdir()) / "polymarket_scalper")
    for cand in candidates:
        if _is_writable_dir(cand):
            if cand != candidates[0]:
                print(f"[config] WARNING: {candidates[0]} is not writable; "
                      f"using data dir {cand} (set SCALPER_DATA_DIR to override)",
                      file=sys.stderr)
            return cand
    # Nothing writable — keep the first choice; file writes will fail open and
    # the daemon logs to console only.
    print(f"[config] WARNING: no writable data dir found (tried "
          f"{', '.join(str(c) for c in candidates)}); file logging and the "
          f"trade DB will be unavailable", file=sys.stderr)
    return candidates[0]


_DATA_DIR = _pick_data_dir()
LOG_DIR = _DATA_DIR / "logs"
DB_PATH = _DATA_DIR / "trades.db"
LOG_FILE = LOG_DIR / "trading.log"


def credentials_ready() -> tuple[bool, str]:
    """Return (ok, message) describing whether trading credentials are usable."""
    if not POLYMARKET_PRIVATE_KEY:
        return False, ("POLYMARKET_PRIVATE_KEY is not set (.env.local not found "
                       "or empty).")
    funder = POLYMARKET_PROXY_ADDRESS or "EOA (signer wallet)"
    return True, (f"Credentials OK (funder: {funder}, "
                  f"sig_type: {POLYMARKET_SIGNATURE_TYPE}).")
