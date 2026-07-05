"""
daemon.py — Autonomous multi-asset Polymarket 5-minute crypto scalper
(ChainVector edition).

Continuously scans EVERY live Polymarket 5-minute Up/Down crypto market
(series re-verified against the Gamma API at startup), finds deep-ITM
contracts (95-99c by default) inside the entry window, scores each with the
probability/EV/confidence engine, and trades AT MOST ONE position at a time —
the single highest-ranked opportunity across all assets.

All ChainVector checks run at a <=5-minute horizon: the probability/touch
calls pass the contract's exact close_ts (so the engine prices the true
remaining TTE), volatility expected-move uses the remaining minutes, and the
stability gate reads the 30s window.

ChainVector (https://chainvector.com) is the sole external signals provider:
  • /orderflow/cvd            — taker order-flow confirmation (EV weight)
  • /signals/snapshot         — one-call decision snapshot: cross-venue futures
                                momentum (EV weight + strong-disagreement veto),
                                whale pressure (EV weight), book imbalance
                                (EV weight), cascade risk (against-side veto),
                                funding + squeeze gauge (recorded / squeeze
                                strategy / optional veto)
  • /probability              — six-estimator terminal ensemble per contract
                                (EV weight + veto) and P(touch strike) flip risk
                                (recorded / optional veto)
  • /risk-index               — 0-100 market-stress circuit breaker
  • /predictions/stability    — Polymarket bid-price stability gate
  • /predictions/edge         — model-vs-market edge (edge-strategy gate;
                                recorded signal otherwise)
  • /liquidations/heatmap     — strike-relative flip-probability veto
  • /volatility /regime       — regime-strategy gate + recorded context signals

Four strategies share this machinery (select with --strategy):
  scalp   (default) deep-ITM 95-99c momentum scalp in the final minutes
  regime  regime-adaptive scalp (/regime gates + early trend entries)
  edge    model-vs-market value entries (wider band, needs CV edge)
  squeeze forced-flow alignment (funding squeeze / cascade fuel required)

While in a position it monitors every second for:
  • Take-profit: market value reaches 99c → sell immediately.
  • Stop-loss:   market value falls below 30c → sell immediately.
  • Settlement:  otherwise hold through the 5-minute window close.

Every decision is logged to logs/trading.log and persisted to trades.db.

Usage:
  python daemon.py --dry-run                # simulate, no real orders (default)
  python daemon.py --live --bankroll 1000 --take-profit-enabled --resting-tp-enabled
  python daemon.py --live --strategy regime ...
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone

import config
import database
import polymarket_client as kc
import metrics
import scanner
import signal_engine as se
import sizing
from chainvector import ChainVectorClient
from futures import FuturesClient, PriceTracker
import markov_scalper as mk
import liq_heatmap  # ChainVector liquidation-heatmap features


# ── Logging ──────────────────────────────────────────────────────────────────
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def _make_logger() -> logging.Logger:
    logger = logging.getLogger("scalper")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S UTC")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    # File logging is best-effort: in a container whose filesystem is
    # root-owned / read-only, fall back to console-only rather than crashing
    # (config already tries to pick a writable data dir; this is the last net).
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError as e:
        logger.warning(f"file logging disabled ({e}); logging to console only")
    return logger


log = _make_logger()


# ── Session ──────────────────────────────────────────────────────────────────
class Session:
    def __init__(self, bankroll: float | None):
        self.manual_bankroll = bankroll
        self.bankroll = bankroll or 0.0
        self.daily_pnl = 0.0
        self.day = datetime.now(timezone.utc).date()
        self.trades_today = 0
        self.position = None      # active open trade dict, or None
        self.take_profit_enabled = config.TAKE_PROFIT_ENABLED
        self.resting_tp_enabled = config.RESTING_TP_ENABLED

    def new_day_check(self):
        today = datetime.now(timezone.utc).date()
        if today != self.day:
            log.info(f"[SESSION] New UTC day. Resetting daily counters "
                     f"(prev day PnL ${self.daily_pnl:+.2f}, {self.trades_today} trades).")
            self.day = today
            self.daily_pnl = 0.0
            self.trades_today = 0

    def limit_hit(self) -> str | None:
        if self.daily_pnl <= -config.MAX_DAILY_LOSS:
            return f"daily loss limit (${self.daily_pnl:+.2f})"
        if self.trades_today >= config.MAX_DAILY_TRADES:
            return f"daily trade cap ({self.trades_today})"
        return None


async def refresh_bankroll(session: Session) -> float:
    if session.manual_bankroll:
        session.bankroll = session.manual_bankroll
        return session.bankroll
    live = await kc.get_live_bankroll()
    if live:
        session.bankroll = live
    return session.bankroll or 0.0


# ── Position lifecycle ───────────────────────────────────────────────────────
def _market_value_cents(ob: dict, side: str) -> int | None:
    """Current best bid for the side we hold (what we could sell at)."""
    if not ob:
        return None
    return ob.get("yes_top_bid_px") if side == "YES" else ob.get("no_top_bid_px")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ── PREDICT-CROSS-EXIT HARDENING ─────────────────────────────────────────────
# The original model killed deep-ITM winners (a noisy 30s velocity extrapolated
# LINEARLY over the full time-to-expiry, no cushion floor). Guards:
#   1. CUSHION FLOOR  — comfortably-ITM positions never fire.
#   2. DRIFT CAP/DAMP — extrapolate the 30s move at most 2 min, keep 60%.
PCROSS_CUSHION_FLOOR = 0.0015    # signed cushion (fraction) >= 0.15% => p_otm 0
PCROSS_DRIFT_CAP_SEC = 120.0
PCROSS_DRIFT_DAMP    = 0.6


def _reversal_metrics(pos: dict, futures_client, tracker) -> dict | None:
    """Live reversal estimate for a held position from the futures oracle.

    Returns dict(oracle, dist_pct, mean_dist_pct, tte_min, vel_30s, sigma_rem,
    p_otm) where p_otm is the DRIFT-AWARE probability the contract ends OTM:
        p_otm = Phi( -(dist + projected_drift) / sigma_remaining )
    projected_drift is the recent 30s futures velocity extrapolated over the
    remaining time (positive index move grows an UP contract's distance, shrinks
    a DOWN contract's). Returns None when inputs are unavailable (fail-safe:
    callers then take no action and just hold)."""
    coin = pos.get("futures_coin")
    strike = pos.get("strike") or 0.0
    if not coin or strike <= 0 or futures_client is None:
        return None
    q = futures_client.quote(coin, with_book=False)
    if q is None or q.index <= 0:
        return None
    idx = q.index
    dist = (idx - strike) / idx if pos["direction"] == "UP" else (strike - idx) / idx

    # Time to expiration from the traded window's close (no API call needed).
    tte_min = None
    try:
        close = datetime.strptime(pos["window_id"], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        tte_min = max(0.0, (close - datetime.now(timezone.utc)).total_seconds() / 60.0)
    except Exception:
        tte_min = None
    tte_sec = (tte_min or 0.0) * 60.0

    # Recent futures velocity (fractional return over 30s) → projected drift.
    # HARDENED: cap the extrapolation horizon (was full tte, up to a ~8x
    # multiplier at 4 min) and damp it so a transient tick can't manufacture a
    # cross on a position that's comfortably ITM.
    vel_30s = tracker.trend(coin, 30) if tracker is not None else None
    horizon = min(tte_sec, PCROSS_DRIFT_CAP_SEC)
    drift = ((vel_30s / 30.0) * horizon * PCROSS_DRIFT_DAMP) if (vel_30s is not None and tte_sec > 0) else 0.0
    mean_dist = dist + drift if pos["direction"] == "UP" else dist - drift

    rv = tracker.realized_vol(coin, window_s=60.0) if tracker is not None else None
    sigma_rem = rv * math.sqrt(max(1.0, tte_sec)) if rv else 0.0
    # HARDENED: deep-ITM cushion floor — comfortably-ITM positions never fire.
    if dist >= PCROSS_CUSHION_FLOOR:
        p_otm = 0.0
    elif sigma_rem > 0:
        p_otm = _norm_cdf(-mean_dist / sigma_rem)
    else:
        p_otm = 1.0 if mean_dist <= 0 else 0.0

    return {"oracle": idx, "dist_pct": dist, "mean_dist_pct": mean_dist,
            "tte_min": tte_min, "vel_30s": vel_30s, "sigma_rem": sigma_rem,
            "p_otm": p_otm}


_INPOS_LOG_HEADER = ["ts", "symbol", "ticker", "side", "direction", "strike",
                     "oracle", "dist_pct", "mean_dist_pct", "pm_bid",
                     "tte_min", "vel_30s", "sigma_rem", "p_otm", "remaining",
                     "tp_filled"]


def _inpos_log(pos: dict, m: dict, mv: int | None) -> None:
    """Append one in-position telemetry row to logs/inpos_<date>.csv."""
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        path = config.LOG_DIR / f"inpos_{day}.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(_INPOS_LOG_HEADER)
            def _r(v, n=6):
                return round(v, n) if isinstance(v, (int, float)) else ""
            w.writerow([
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
                pos.get("symbol"), pos.get("ticker"), pos.get("side"),
                pos.get("direction"), _r(pos.get("strike")), _r(m.get("oracle")),
                _r(m.get("dist_pct")), _r(m.get("mean_dist_pct")),
                mv if mv is not None else "", _r(m.get("tte_min"), 3),
                _r(m.get("vel_30s")), _r(m.get("sigma_rem")), _r(m.get("p_otm"), 4),
                pos.get("remaining"), pos.get("resting_tp_filled", 0),
            ])
    except Exception:
        pass  # logging must never disrupt trading


def _inpos_shadow_log(session, pos: dict, m: dict, mv) -> None:
    """SHADOW: append an in-position flip-composite snapshot in the final
    INPOS_SHADOW_MINS so a late reversal is not invisible. Throttled, log-only,
    fail-open; never affects trading."""
    try:
        if not getattr(config, "INPOS_SHADOW_ENABLED", False):
            return
        tte = m.get("tte_min")
        if tte is None or tte > getattr(config, "INPOS_SHADOW_MINS", 3.0):
            return
        now = datetime.now(timezone.utc)
        every = getattr(config, "INPOS_SHADOW_EVERY_S", 10.0)
        last = pos.get("_inpos_shadow_ts")
        if last is not None and (now.timestamp() - last) < every:
            return
        pos["_inpos_shadow_ts"] = now.timestamp()
        liq_skew = None
        cv_client = getattr(session, "cv_client", None)
        try:
            if cv_client is not None and getattr(cv_client, "enabled", False):
                coin = pos.get("futures_coin")
                data = cv_client.heatmap(coin) if coin else None
                if data:
                    _side = "YES" if pos.get("direction") == "UP" else "NO"
                    sm = liq_heatmap.strike_metrics(data, float(pos.get("strike") or 0.0), side=_side)
                    if sm:
                        liq_skew = sm.get("liq_skew_strike")
        except Exception:
            pass
        vel = m.get("vel_30s")
        mins = float(tte or 0.0)
        sig_rem = float(m.get("sigma_rem") or 0.0)
        sigma_ppm = (sig_rem * 100.0 / (mins ** 0.5)) if (sig_rem > 0 and mins > 0) else 0.06
        raw = {"liq_skew": liq_skew, "book_skew": None, "oi_mom": None,
               "cb_mom": (vel * 200.0 if vel is not None else None),
               "perp": None, "sigma_pct_min": sigma_ppm}
        cgc = liq_heatmap.cg_composite(pos.get("side"), float(pos.get("strike") or 0.0),
                                       float(m.get("oracle") or 0.0), mins, raw)
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = config.LOG_DIR / f"liq_heatmap_shadow_{now.strftime('%Y%m%d')}.jsonl"
        rec = {"ts": now.isoformat(), "event": "INPOS",
               "symbol": pos.get("symbol"), "ticker": pos.get("ticker"),
               "side": pos.get("side"), "direction": pos.get("direction"),
               "entry_price": pos.get("entry_price"), "pm_bid": mv,
               "window_id": pos.get("window_id"),
               "oracle": m.get("oracle"), "dist_pct": m.get("dist_pct"),
               "tte_min": tte, "vel_30s": vel, "p_otm": m.get("p_otm"),
               "remaining": pos.get("remaining"),
               "liq_skew_strike": liq_skew, "cg_composite": cgc}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def _scalp_composite(cand, sm):
    """Short-horizon reversal/maturation composite for the scalper. Uses the
    candidate's native fast signals (oracle micro-trends + its own
    sigma_remaining) plus the strike-relative heatmap. Feeds the flip-prob
    veto; also logged."""
    try:
        det = getattr(cand, "detail", {}) or {}
        mom = det.get("momentum") or {}
        fut = det.get("futures") or {}
        t30 = mom.get("trend_30s")
        t60 = mom.get("trend_60s")
        cb = t60 if t60 is not None else t30
        cb_mom = cb * 100.0 if cb is not None else None       # %/min, + = up
        perp = t30 * 10000.0 if t30 is not None else None     # bp over 30s
        mins = float(cand.minutes_left or 0.0)
        sig_rem = float(getattr(cand, "sigma_remaining", 0.0) or 0.0)
        sigma_ppm = (sig_rem * 100.0 / (mins ** 0.5)) if (sig_rem > 0 and mins > 0) else 0.06
        raw = {"liq_skew": sm.get("liq_skew_strike"), "book_skew": None,
               "oi_mom": None, "cb_mom": cb_mom, "perp": perp,
               "sigma_pct_min": sigma_ppm}
        cgc = liq_heatmap.cg_composite(cand.side, float(cand.strike),
                                       float(cand.current_price), mins, raw)
        feat = {
            "momentum_score": getattr(cand, "momentum_score", None),
            "futures_score": getattr(cand, "futures_alignment_score", None),
            "orderbook_score": getattr(cand, "orderbook_score", None),
            "flow_score": getattr(cand, "flow_score", None),
            "cv_momentum_signed": getattr(cand, "cv_momentum_signed", None),
            "distance_pct": getattr(cand, "distance_pct", None),
            "distance_score": getattr(cand, "distance_score", None),
            "sigma_remaining": sig_rem,
            "trend_15s": mom.get("trend_15s"), "trend_30s": t30,
            "trend_60s": t60, "trend_120s": mom.get("trend_120s"),
            "basis": fut.get("basis"), "micro_30s": fut.get("micro_30s"),
            "probability": getattr(cand, "probability", None),
            "confidence": getattr(cand, "confidence", None),
            "ev_cents": getattr(cand, "ev_cents", None),
            "taker_bf": det.get("flow_buy_fraction"),
        }
        return cgc, feat
    except Exception as e:
        return {"ok": False, "err": repr(e)}, {}


def _xrp_entry_veto(cand):
    """LIVE XRP-scoped entry gates. Returns a veto-reason string, or None to allow.
    Backtested on shadow data: removes both observed XRP losers with 0 winners cut."""
    if not getattr(config, "XRP_GATES_ENABLED", True):
        return None
    if (getattr(cand, "symbol", "") or "").upper() != "XRP":
        return None
    px = getattr(cand, "price_cents", None)
    if px is not None and px < getattr(config, "XRP_MIN_PRICE", 85):
        return f"xrp_price_floor px={px}c<{getattr(config, 'XRP_MIN_PRICE', 85)}c"
    try:
        det = getattr(cand, "detail", {}) or {}
        mom = det.get("momentum") or {}
        t60 = mom.get("trend_60s")
        t30 = mom.get("trend_30s")
        cb = t60 if t60 is not None else t30
        if cb is not None:
            cb_mom = cb * 100.0
            signed = cb_mom if (cand.direction == "UP") else -cb_mom
            thr = getattr(config, "XRP_CB_VETO", 0.20)
            if signed <= -thr:
                return f"xrp_confluence cb_signed={signed:.3f}<=-{thr}"
    except Exception:
        pass
    return None


def _flip_prob_veto(cand, cv_client):
    """LIVE per-symbol flip_prob entry gate. Returns a veto-reason string or
    None. Blocks entries whose composite reversal probability (flip_prob) is
    >= the per-symbol threshold. The composite blends the ChainVector
    liquidation-heatmap skew around the strike with the oracle micro-trends.
    Fails OPEN whenever ChainVector / the signal is unavailable."""
    thrs = getattr(config, "SYMBOL_FLIP_PROB_VETO", None) or {}
    thr = thrs.get((getattr(cand, "symbol", "") or "").upper())
    if not thr:
        return None
    try:
        if cv_client is None or not getattr(cv_client, "enabled", False):
            return None
        coin = (config.ASSETS[cand.symbol].futures_coin
                if cand.symbol in config.ASSETS else None)
        strike = float(getattr(cand, "strike", 0) or 0)
        if not coin or strike <= 0:
            return None
        data = cv_client.heatmap(coin)
        if not data:
            return None
        sm = liq_heatmap.strike_metrics(data, strike, side=cand.side)
        if not sm:
            return None
        cgc, _ = _scalp_composite(cand, sm)
        fp = cgc.get("flip_prob") if (isinstance(cgc, dict) and cgc.get("ok")) else None
        if fp is not None and fp >= thr:
            return f"flip_prob {fp:.3f}>={thr:.2f}"
    except Exception:
        return None
    return None


def _cv_stability_veto(cand, cv_client):
    """ChainVector prediction bid-price stability gate (/predictions/stability).

    The venue-side complement of the local bid-history gate: ChainVector
    samples the Polymarket YES top-of-book every ~10s, so it has quote history
    even before this process has watched the market. Veto when either:
      • stability_score < CV_STAB_MIN_SCORE — the quote is churning / spread is
        wide (the crowd does NOT agree on the price), or
      • signed momentum <= -CV_STAB_MOM_VETO — the market is actively repricing
        AGAINST our side (momentum_score is on the YES mid; sign flips for NO).
    Returns a veto-reason string or None. Fails OPEN when unavailable."""
    if not getattr(config, "CV_STAB_GATE_ENABLED", False):
        return None
    if cv_client is None or not getattr(cv_client, "enabled", False):
        return None
    try:
        _ids = [(cand.detail or {}).get("condition_id"), cand.ticker]
        data = cv_client.stability_any(_ids)
        if not isinstance(data, dict):
            return None
        win = data.get(getattr(config, "CV_STAB_WINDOW", "1m"))
        if not isinstance(win, dict):
            # fall back to any available window (prefer shortest)
            win = next((data[k] for k in ("30s", "1m", "5m")
                        if isinstance(data.get(k), dict)), None)
        if not isinstance(win, dict):
            return None
        stab = win.get("stability_score")
        mom = win.get("momentum_score")
        cand.detail["cv_stability"] = {"stability_score": stab,
                                       "momentum_score": mom,
                                       "avg_spread": win.get("avg_spread"),
                                       "consistency": win.get("consistency")}
        min_stab = getattr(config, "CV_STAB_MIN_SCORE", 35.0)
        if stab is not None and float(stab) < min_stab:
            return f"quote unstable (stability {float(stab):.0f} < {min_stab:.0f})"
        if mom is not None:
            signed = float(mom) if cand.side == "YES" else -float(mom)
            thr = getattr(config, "CV_STAB_MOM_VETO", 50.0)
            if signed <= -thr:
                return (f"quote repricing against us "
                        f"(momentum {signed:+.0f} <= -{thr:.0f})")
    except Exception:
        return None
    return None


# ── Strategy layer (--strategy scalp|regime|edge|squeeze) ────────────────────
def _risk_index_veto(cand, cv_client) -> str | None:
    """Market-stress circuit breaker (all strategies): veto NEW entries when
    the ChainVector composite risk index (/risk-index, 0-100 across
    liquidations, funding, OI, volatility, cascade risk) is at or above
    CV_RISK_VETO_SCORE. Cached inside the client (60s TTL) so this costs at
    most one call per minute. Fails OPEN when unavailable."""
    if not getattr(config, "CV_RISK_VETO_ENABLED", True):
        return None
    if cv_client is None or not getattr(cv_client, "enabled", False):
        return None
    try:
        coin = (config.ASSETS[cand.symbol].futures_coin
                if cand.symbol in config.ASSETS else cand.symbol)
        ri = cv_client.risk_index(coin)
        if not isinstance(ri, dict):
            return None
        idx = ri.get("index")
        cand.detail["cv_risk_index"] = {"index": idx, "label": ri.get("label")}
        thr = float(getattr(config, "CV_RISK_VETO_SCORE", 75.0))
        if idx is not None and float(idx) >= thr:
            return (f"market stress (risk index {float(idx):.0f} >= "
                    f"{thr:.0f}, {ri.get('label')})")
    except Exception:
        return None
    return None


def _regime_gate(cand, cv_client) -> str | None:
    """--strategy regime: adapt entries to the ChainVector market-regime
    classifier (/regime — trending/ranging/choppy/cascading + direction +
    confidence). Rules:
      • cascading            → veto every entry (forced flows gap through strikes)
      • trending AGAINST us  → veto when confidence >= REGIME_MIN_CONF
      • choppy               → require extra strike cushion
                               (distance_score >= MIN_DISTANCE_SCORE + bump)
      • early entries (TTE beyond the scalp window) are allowed ONLY when the
        regime is trending WITH us at confidence >= REGIME_TREND_CONF
    Fails CLOSED for early entries and OPEN inside the normal scalp window."""
    if getattr(config, "STRATEGY", "scalp") != "regime":
        return None
    base_tte = float(getattr(config, "REGIME_BASE_TTE_MINUTES", 4.0))
    early = (cand.minutes_left or 0.0) > base_tte
    if cv_client is None or not getattr(cv_client, "enabled", False):
        return "regime strategy needs ChainVector" if early else None
    coin = (config.ASSETS[cand.symbol].futures_coin
            if cand.symbol in config.ASSETS else cand.symbol)
    try:
        rg = cv_client.regime(coin)
    except Exception:
        rg = None
    if not isinstance(rg, dict):
        return "regime unavailable (early entry needs trend)" if early else None
    label = str(rg.get("regime") or "").lower()
    direction = str(rg.get("direction") or "").lower()
    try:
        conf = float(rg.get("confidence") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    cand.detail["cv_regime"] = {"regime": label, "direction": direction,
                                "confidence": conf}
    with_us = ((cand.direction == "UP" and direction == "up")
               or (cand.direction == "DOWN" and direction == "down"))
    if "cascad" in label:
        return f"regime cascading (conf {conf:.2f})"
    min_conf = float(getattr(config, "REGIME_MIN_CONF", 0.6))
    if "trend" in label and not with_us and direction in ("up", "down") \
            and conf >= min_conf:
        return f"trending against us ({direction}, conf {conf:.2f})"
    if "chop" in label:
        bump = float(getattr(config, "REGIME_CHOPPY_DIST_BUMP", 0.15))
        need = float(getattr(config, "MIN_DISTANCE_SCORE", 0.0)) + bump
        if (cand.distance_score or 0.0) < need:
            return (f"choppy regime needs more cushion "
                    f"(dist {cand.distance_score:.2f} < {need:.2f})")
    if early:
        trend_conf = float(getattr(config, "REGIME_TREND_CONF", 0.65))
        if not ("trend" in label and with_us and conf >= trend_conf):
            return (f"early entry ({cand.minutes_left:.1f}m left) needs "
                    f"trending-with regime (got {label}/{direction} "
                    f"conf {conf:.2f})")
    return None


def _edge_gate(cand, cv_client) -> str | None:
    """--strategy edge: model-vs-market value entries. Requires BOTH
      • the probability-engine ensemble to exceed the implied probability by
        CV_EDGE_MIN_MARGIN (the model says the contract is underpriced), and
      • /predictions/edge to show buy_edge >= CV_EDGE_MIN_BUY on our side
        (ChainVector's own model, at full precision vs the venue quote).
    Fails CLOSED — without ChainVector data there is no measurable edge, and
    this strategy's wider price band is unsafe on local signals alone."""
    if getattr(config, "STRATEGY", "scalp") != "edge":
        return None
    if cv_client is None or not getattr(cv_client, "enabled", False):
        return "edge strategy needs ChainVector"
    margin = float(getattr(config, "CV_EDGE_MIN_MARGIN", 0.03))
    if cand.cv_prob_side is None:
        return "edge strategy: probability ensemble unavailable"
    if cand.cv_prob_side < cand.implied_prob + margin:
        return (f"no model edge (ensemble {cand.cv_prob_side:.3f} < implied "
                f"{cand.implied_prob:.3f} + {margin:.2f})")
    try:
        e = cv_client.edge_any([(cand.detail or {}).get("condition_id"),
                                cand.ticker])
    except Exception:
        e = None
    if not isinstance(e, dict):
        return "edge strategy: /predictions/edge unavailable"
    cand.detail["cv_edge"] = {k: e.get(k) for k in
                              ("model_prob", "market_prob", "buy_edge",
                               "sell_edge", "recommendation")}
    # buy_edge/sell_edge are quoted on the YES contract: buying NO at its ask
    # is economically selling YES at the bid, so NO entries use sell_edge.
    key = "buy_edge" if cand.side == "YES" else "sell_edge"
    try:
        side_edge = float(e.get(key))
    except (TypeError, ValueError):
        return "edge strategy: edge fields missing"
    min_edge = float(getattr(config, "CV_EDGE_MIN_BUY", 0.02))
    if side_edge < min_edge:
        return f"insufficient CV edge ({key} {side_edge:+.3f} < {min_edge:.2f})"
    return None


def _squeeze_gate(cand) -> str | None:
    """--strategy squeeze: only enter when forced flows are actively pushing
    the price toward our side — a funding-squeeze setup in our direction
    (squeeze gauge >= SQUEEZE_MIN_SCORE) OR cascade fuel stacked against the
    opposite side (shorts fuel for UP, longs fuel for DOWN, risk_score >=
    SQUEEZE_CASCADE_MIN). Both signals come from the /signals/snapshot call
    already made during scoring, so this gate is free. Fails CLOSED."""
    if getattr(config, "STRATEGY", "scalp") != "squeeze":
        return None
    sq_min = float(getattr(config, "SQUEEZE_MIN_SCORE", 60.0))
    sq_dir = str(getattr(cand, "cv_squeeze_dir", "") or "").lower()
    sq_ok = (getattr(cand, "cv_squeeze_score", None) is not None
             and float(cand.cv_squeeze_score) >= sq_min
             and ((cand.direction == "UP" and sq_dir in ("up", "long", "longs"))
                  or (cand.direction == "DOWN" and sq_dir in ("down", "short", "shorts"))))
    ca_min = float(getattr(config, "SQUEEZE_CASCADE_MIN", 55.0))
    ca_side = str(getattr(cand, "cv_cascade_side", "") or "").lower()
    ca_ok = (getattr(cand, "cv_cascade_score", None) is not None
             and float(cand.cv_cascade_score) >= ca_min
             and ((cand.direction == "UP" and "short" in ca_side)
                  or (cand.direction == "DOWN" and "long" in ca_side)))
    if sq_ok or ca_ok:
        return None
    return (f"no forced-flow alignment (squeeze "
            f"{getattr(cand, 'cv_squeeze_score', None)}/{sq_dir or '-'}, "
            f"cascade {getattr(cand, 'cv_cascade_score', None)}/"
            f"{ca_side or '-'})")


# ── Recorded ChainVector signals (never gate; logged for calibration) ────────
_CV_RECORD_TASKS: set = set()


def _cv_record_signals(cv_client, event: str, symbol: str, ticker: str,
                       coin: str, side: str, minutes_left, extra: dict,
                       market_ids: list | None = None) -> None:
    """Fetch the recorded ChainVector context signals for an entry decision and
    append them to logs/cv_signals_<date>.jsonl: model-vs-market edge, realized
    vol + expected move over the exact TTE, regime label, cascade risk,
    risk index and quote stability.
    Runs on a worker thread (see _spawn_cv_record); never affects trading."""
    try:
        if not getattr(config, "CV_RECORD_SIGNALS", False):
            return
        if cv_client is None or not getattr(cv_client, "enabled", False):
            return
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "event": event,
               "symbol": symbol, "ticker": ticker, "side": side,
               "minutes_left": minutes_left, **(extra or {})}
        ids = [i for i in (market_ids or [ticker]) if i]
        try:
            rec["edge"] = cv_client.edge_any(ids)
        except Exception:
            rec["edge"] = None
        try:
            rec["volatility"] = cv_client.volatility(coin, horizon_min=minutes_left)
        except Exception:
            rec["volatility"] = None
        try:
            rg = cv_client.regime(coin)
            rec["regime"] = ({k: rg.get(k) for k in
                              ("regime", "direction", "confidence")}
                             if isinstance(rg, dict) else None)
        except Exception:
            rec["regime"] = None
        try:
            cr = cv_client.cascade_risk(coin)
            rec["cascade_risk"] = ({k: cr.get(k) for k in
                                    ("risk_score", "cascade_side", "oi_change_1h_pct")}
                                   if isinstance(cr, dict) else None)
        except Exception:
            rec["cascade_risk"] = None
        try:
            ri = cv_client.risk_index(coin)
            rec["risk_index"] = ({k: ri.get(k) for k in ("index", "label")}
                                 if isinstance(ri, dict) else None)
        except Exception:
            rec["risk_index"] = None
        try:
            rec["stability"] = cv_client.stability_any(ids)
        except Exception:
            rec["stability"] = None
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        path = config.LOG_DIR / f"cv_signals_{day}.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass  # recording must never disrupt trading


def _spawn_cv_record(cv_client, event: str, cand, extra: dict | None = None) -> None:
    """Fire-and-forget the recorded-signals fetch on a thread so the (metered,
    slower) context endpoints never block the trading loop."""
    try:
        coin = (config.ASSETS[cand.symbol].futures_coin
                if cand.symbol in config.ASSETS else cand.symbol)
        extra = dict(extra or {})
        # Signals already fetched during scoring (snapshot / probability /
        # touch) are persisted alongside the context fetch at no extra cost.
        _det = cand.detail or {}
        _cvp = _det.get("cv_prob")
        if _cvp is not None:
            extra["probability"] = _cvp
        if getattr(cand, "cv_prob_side", None) is not None:
            extra["probability_side"] = round(cand.cv_prob_side, 4)
        for _k in ("cv_whale", "cv_book", "cv_cascade", "cv_squeeze",
                   "cv_touch", "cv_edge", "cv_regime", "cv_risk_index"):
            if _det.get(_k) is not None:
                extra[_k] = _det[_k]
        if getattr(cand, "cv_touch_prob", None) is not None:
            extra["touch_prob"] = round(cand.cv_touch_prob, 4)
        _ids = [_det.get("condition_id"), cand.ticker]
        task = asyncio.get_running_loop().create_task(asyncio.to_thread(
            _cv_record_signals, cv_client, event, cand.symbol, cand.ticker,
            coin, cand.side, getattr(cand, "minutes_left", None), extra,
            _ids))
        _CV_RECORD_TASKS.add(task)
        task.add_done_callback(_CV_RECORD_TASKS.discard)
    except Exception:
        pass


def _cushion_sigma_veto(cand):
    """LIVE per-symbol cushion/sigma entry gate. Returns a veto-reason string
    or None. Blocks knife-edge 'deep ITM' entries where the oracle sits within K
    sigmas of the strike (abs(distance_pct) < K*sigma_remaining)."""
    mins = getattr(config, "SYMBOL_CUSHION_SIGMA_MIN", None) or {}
    kmin = mins.get((getattr(cand, "symbol", "") or "").upper())
    if not kmin:
        return None
    dp = getattr(cand, "distance_pct", None)
    sig = getattr(cand, "sigma_remaining", None)
    if dp is None or not sig or sig <= 0:
        return None  # fail-open when the signal is unavailable
    ratio = abs(dp) / sig
    if ratio < kmin:
        return f"cushion_sigma {ratio:.2f}<{kmin:.2f} (dist={dp:.5f} sig={sig:.5f})"
    return None


def _liq_hm_log(pos: dict, cv_client, event: str, mv: int | None = None, cand=None) -> None:
    """SHADOW: append nearest-cluster-vs-strike heatmap features for a position
    to logs/liq_heatmap_shadow_<date>.jsonl. Never affects trading."""
    try:
        if cv_client is None or not getattr(cv_client, "enabled", False):
            return
        coin = pos.get("futures_coin")
        strike = pos.get("strike") or 0.0
        if not coin or strike <= 0:
            return
        data = cv_client.heatmap(coin)
        if not data:
            return
        side = "YES" if pos.get("direction") == "UP" else "NO"
        sm = liq_heatmap.strike_metrics(data, float(strike), side=side)
        if not sm:
            return
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        path = config.LOG_DIR / f"liq_heatmap_shadow_{day}.jsonl"
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "event": event,
               "symbol": pos.get("symbol"), "ticker": pos.get("ticker"),
               "coin": coin, "side": pos.get("side"),
               "direction": pos.get("direction"),
               "entry_price": pos.get("entry_price"),
               "contracts": pos.get("contracts"), "pm_bid": mv,
               "window_id": pos.get("window_id"), **sm}
        if cand is not None:
            rec["cg_composite"], rec["scalp_feat"] = _scalp_composite(cand, sm)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def _symbol_cap(symbol: str) -> int:
    """Per-symbol contract cap (regime-tunable via --sol/--xrp-contract-cap).
    Bounds bid-collapse tail losses on thin-book symbols. 0 = no cap."""
    caps = getattr(config, "SYMBOL_CONTRACT_CAPS", None) or {}
    return int(caps.get((symbol or "").upper(), 0))


# ── BID-STABILITY entry gate (local bid history) ─────────────────────────────
# (ticker, side) -> list[(monotonic_ts, bid_cents)]. Fed once per scan cycle
# from each candidate's side bid; entries require a stable-or-slowly-rising
# bid over the recent window. Blocks 'model still likes it but the market is
# actively bidding it DOWN' reversal entries. Complemented by the ChainVector
# /predictions/stability gate (_cv_stability_veto).
_BID_HIST: dict = {}


def _bid_hist_update(candidates) -> None:
    now = time.monotonic()
    horizon = getattr(config, "BID_STAB_LOOKBACK_S", 45.0) * 3
    for c in candidates:
        bid = (getattr(c, "detail", None) or {}).get("side_bid_cents")
        if bid is None:
            continue
        key = (c.ticker, c.side)
        h = _BID_HIST.setdefault(key, [])
        h.append((now, int(bid)))
        # keep memory bounded
        while h and now - h[0][0] > horizon:
            h.pop(0)
    # drop dead markets
    for key in [k for k, h in _BID_HIST.items()
                if h and now - h[-1][0] > horizon]:
        _BID_HIST.pop(key, None)


def _bid_stability_veto(cand) -> str | None:
    """Return a veto-reason string or None. Requires, within the lookback
    window: enough samples spanning enough time, net bid change >= 0, price
    not fallen off its window peak, and no spike-chase (net rise too large)."""
    if not getattr(config, "BID_STAB_ENABLED", False):
        return None
    look = getattr(config, "BID_STAB_LOOKBACK_S", 45.0)
    now = time.monotonic()
    h = [(t, b) for t, b in _BID_HIST.get((cand.ticker, cand.side), [])
         if now - t <= look]
    n_min = int(getattr(config, "BID_STAB_MIN_SAMPLES", 3))
    if len(h) < n_min:
        return f"bid history warming up ({len(h)}/{n_min} samples)"
    span = h[-1][0] - h[0][0]
    if span < getattr(config, "BID_STAB_MIN_SPAN_S", 8.0):
        return f"bid history span {span:.0f}s too short"
    first, last = h[0][1], h[-1][1]
    peak = max(b for _, b in h)
    net = last - first
    if net < 0:
        return f"bid FALLING ({first}c -> {last}c over {span:.0f}s)"
    if peak - last > getattr(config, "BID_STAB_MAX_DROP_FROM_PEAK", 1):
        return f"bid off peak ({peak}c peak -> {last}c now)"
    if net > getattr(config, "BID_STAB_MAX_RISE", 4):
        return f"bid spiking (+{net}c in {span:.0f}s — chase risk)"
    return None


def _high_price_veto(cand) -> str | None:
    """Gate for 98-99c entries (above ENTRY_PRICE_MAX).

    These only trade the 'bid just rose INTO the level and is holding at its
    peak, late in the window, with extra model edge' pattern — the book
    confirming the move — never a flat/fading top. Returns a veto reason or
    None. Candidates at/under ENTRY_PRICE_MAX are unaffected. Runs AFTER
    _bid_stability_veto, so basic sample-count/span/net>=0 checks already
    passed."""
    if cand.price_cents <= config.ENTRY_PRICE_MAX:
        return None
    if not getattr(config, "HP_ENTRY_ENABLED", False):
        return "high-price entries disabled"
    if cand.price_cents > getattr(config, "HP_ENTRY_MAX", 99):
        return f"price {cand.price_cents}c > HP cap"
    if cand.minutes_left > getattr(config, "HP_MAX_TTE_MINUTES", 3.0):
        return (f"{cand.minutes_left:.1f}min left > "
                f"{getattr(config, 'HP_MAX_TTE_MINUTES', 3.0):.1f}min HP window")
    hp_edge = getattr(config, "HP_MIN_EDGE", 0.005)
    if not (cand.probability > cand.implied_prob + hp_edge):
        return (f"edge {cand.probability - cand.implied_prob:+.3f} < "
                f"{hp_edge} HP floor")
    look = getattr(config, "BID_STAB_LOOKBACK_S", 45.0)
    now = time.monotonic()
    h = [(t, b) for t, b in _BID_HIST.get((cand.ticker, cand.side), [])
         if now - t <= look]
    if not h:
        return "no bid history"
    first, last = h[0][1], h[-1][1]
    peak = max(b for _, b in h)
    if last - first < getattr(config, "HP_MIN_NET_RISE", 1):
        return (f"bid did not rise into level ({first}c -> {last}c; "
                f"need +{getattr(config, 'HP_MIN_NET_RISE', 1)}c)")
    if peak - last > getattr(config, "HP_MAX_DROP_FROM_PEAK", 0):
        return f"bid off peak ({peak}c peak -> {last}c now)"
    return None


async def enter_position(session: Session, cand: se.Candidate, size: sizing.SizeResult,
                         window_id: str, dry_run: bool) -> bool:
    """Place the entry order (or simulate) and register the open position.

    Orders at the LIVE ask (capped at ENTRY_PRICE_MAX) so the IOC actually crosses
    the spread and fills — the candidate's price comes from a /markets snapshot
    that is often stale vs the live book. Returns False (so the caller can try the
    next candidate) if there is no fillable ask at/under the cap."""
    # Cross-bot coordination: never enter a market the account already holds a
    # position in (another bot got there first). The scalper is flat while
    # scanning, so any position on this ticker is external. Read-only check; runs
    # in dry-run too so the simulation respects live occupancy. Fails open.
    if config.SKIP_OCCUPIED_MARKETS:
        held = await kc.get_position_count(cand.ticker)
        if held:
            log.info(f"[SKIP-OCCUPIED] {cand.symbol} {cand.ticker}: account already "
                     f"holds {held}c here (another bot?) — standing down.")
            return False

    # High-price (98-99c) momentum entries use the HP cap and a Kelly haircut —
    # the daemon's HP gate already validated the bid pattern.
    _hp = bool((getattr(cand, "detail", None) or {}).get("hp_entry"))
    _entry_cap = (int(getattr(config, "HP_ENTRY_MAX", 99)) if _hp
                  else config.ENTRY_PRICE_MAX)
    if _hp:
        _f = getattr(config, "HP_SIZE_FRACTION", 0.5)
        _pre = size.contracts
        size.contracts = max(1, int(size.contracts * _f))
        if size.contracts != _pre:
            log.info(f"[HP-SIZE] {cand.symbol}: {_pre}c -> {size.contracts}c "
                     f"({_f:.0%} Kelly at {cand.price_cents}c)")

    if dry_run:
        _cap = _symbol_cap(cand.symbol)
        if _cap and size.contracts > _cap:
            log.info(f"[SIZE-CAP] {cand.symbol} dry: {size.contracts}c -> {_cap}c")
            size.contracts = _cap
        fill_limit = min(cand.price_cents, _entry_cap)
        filled = size.contracts
        avg = fill_limit
    else:
        ob = await kc.fetch_orderbook(cand.ticker)
        live_ask = (ob.get("yes_top_ask_px") if cand.side == "YES"
                    else ob.get("no_top_ask_px")) if ob else None
        if live_ask is None:
            log.info(f"[ENTER-SKIP] {cand.symbol} {cand.side} {cand.ticker}: no live ask.")
            return False
        # Highest price that still preserves a positive edge: price < prob - MIN_EDGE.
        # Use this (capped at the entry cap) as the IOC limit so a single order
        # SWEEPS every book level from the best ask up to it — filling whatever the
        # book offers, but never paying a price that erases the edge.
        _min_edge = (getattr(config, "HP_MIN_EDGE", 0.005) if _hp
                     else config.MIN_EDGE)
        edge_max_price = int((cand.probability - _min_edge) * 100 - 1e-9)
        fill_limit = min(_entry_cap, edge_max_price)
        if live_ask > fill_limit:
            reason = ("entry cap" if edge_max_price >= _entry_cap
                      else "no edge")
            log.info(f"[ENTER-SKIP] {cand.symbol} {cand.side} live ask {live_ask}c "
                     f"> {fill_limit}c ({reason}).")
            return False
        # Size against the worst-case (limit) fill price — conservative.
        size = sizing.size_position(cand.probability, fill_limit, session.bankroll)
        if size.contracts < 1:
            return False
        if _hp:
            size.contracts = max(1, int(size.contracts *
                                        getattr(config, "HP_SIZE_FRACTION", 0.5)))
        _cap = _symbol_cap(cand.symbol)
        if _cap and size.contracts > _cap:
            log.info(f"[SIZE-CAP] {cand.symbol}: {size.contracts}c -> {_cap}c (regime cap)")
            size.contracts = _cap
        log.info(f"[ENTER] {cand.symbol} {cand.ticker} {cand.side} ({cand.direction}) "
                 f"sweep<= {fill_limit}c (ask {live_ask}c) x{size.contracts} | "
                 f"p={cand.probability:.3f} conf={cand.confidence:.1f} "
                 f"EV={cand.ev_cents:+.2f}c kelly={size.kelly_full:.3f} "
                 f"frac={size.position_fraction*100:.2f}%")
        res = await kc.buy(cand.ticker, cand.side, fill_limit, size.contracts)
        filled = res["filled"]
        avg = res["avg_price_cents"]
        if filled <= 0:
            log.info(f"[ENTER-SKIP] {cand.symbol} {cand.side} @ {fill_limit}c — "
                     f"no fill (book moved).")
            return False
        log.info(f"[ENTER] Filled {filled}/{size.contracts} @ avg {avg}c "
                 f"(edge {cand.probability - avg/100:+.3f})")

    trade_id = database.record_open(cand, sizing.SizeResult(
        contracts=filled, kelly_full=size.kelly_full,
        kelly_fraction=size.kelly_fraction, position_fraction=size.position_fraction,
        stake_usd=filled * size.cost_per_contract_usd,
        cost_per_contract_usd=size.cost_per_contract_usd, edge=size.edge),
        window_id, dry_run, entry_price_cents=avg)

    session.position = {
        "trade_id": trade_id, "symbol": cand.symbol, "ticker": cand.ticker,
        "side": cand.side, "direction": cand.direction, "entry_price": avg,
        "contracts": filled,          # original filled count (for the record)
        "remaining": filled,          # contracts still held
        "realized_pnl": 0.0,          # booked from resting-TP partial fills
        "resting_tp_id": None, "resting_tp_price": None, "resting_tp_filled": 0,
        "window_id": window_id, "dry_run": dry_run,
        "cost_per_contract_usd": size.cost_per_contract_usd,
        # For the futures-cross fast-exit: strike + the oracle coin to watch.
        "strike": cand.strike,
        "futures_coin": (config.ASSETS[cand.symbol].futures_coin
                         if cand.symbol in config.ASSETS else None),
        "_cross_polls": 0,
        # Patient top-up: original intended size + throttle/attempt bookkeeping.
        "target_contracts": int(size.contracts),
        "_last_topup_ts": 0.0,
        "_topup_attempts": 0,
    }
    session.trades_today += 1
    database.record_poll(cand, selected=True, entered=True, window_id=window_id)

    # Rest a take-profit limit sell immediately (live only).
    if session.resting_tp_enabled and not dry_run:
        await _place_resting_tp(session.position)
    # SHADOW: liquidation-heatmap nearest-cluster-vs-strike at entry decision.
    _liq_hm_log(session.position, getattr(session, "cv_client", None), "ENTER", avg, cand=cand)
    # RECORDED: ChainVector context signals (edge/vol/regime/cascade/stability).
    _spawn_cv_record(getattr(session, "cv_client", None), "ENTER", cand,
                     extra={"entry_price": avg, "contracts": filled})
    return True


async def _place_resting_tp(pos: dict) -> bool:
    """Place / re-place a GTC limit sell at the TP price for the remaining qty."""
    entry = int(pos["entry_price"])
    tp_price = int(config.RESTING_TP_PRICE)
    qty = int(pos.get("remaining") or 0)
    if qty <= 0 or tp_price <= entry or tp_price > 99:
        return False
    oid = await kc.place_resting_sell(pos["ticker"], pos["side"], tp_price, qty)
    if oid:
        pos["resting_tp_id"] = oid
        pos["resting_tp_price"] = tp_price
        log.info(f"  [RESTING-TP] {pos['symbol']} {pos['ticker']}: resting sell "
                 f"{qty}c {pos['side']} @ {tp_price}c (entry {entry}c) id={oid[:8]}")
        return True
    log.warning(f"  [RESTING-TP] {pos['ticker']}: placement failed (will retry).")
    return False


async def _reconcile_tp_fill(session: Session, pos: dict, new_filled: int) -> None:
    """Book PnL on a newly-filled portion of the resting TP and reduce the
    remaining position (so settlement/SL don't double-count)."""
    if new_filled <= 0:
        return
    entry = int(pos["entry_price"])
    tp_price = int(pos.get("resting_tp_price") or entry)
    realized = new_filled * (tp_price - entry) / 100.0
    pos["realized_pnl"] = pos.get("realized_pnl", 0.0) + realized
    pos["resting_tp_filled"] = pos.get("resting_tp_filled", 0) + new_filled
    pos["remaining"] = max(0, int(pos.get("remaining") or 0) - new_filled)
    session.daily_pnl += realized
    log.info(f"  [RESTING-TP] FILL {new_filled}c @ {tp_price}c realized "
             f"${realized:+.2f}; {pos['remaining']}c remaining "
             f"| dayPnL=${session.daily_pnl:+.2f}")


async def settle_or_exit(session: Session, futures_client, dry_run: bool,
                         tracker=None) -> None:
    """Monitor the open position: reconcile resting-TP fills, then check
    settlement / take-profit / stop-loss and close as needed."""
    pos = session.position
    if not pos:
        return

    ticker = pos["ticker"]
    side = pos["side"]
    entry = pos["entry_price"]

    # 0) Reconcile any fills on the resting TP (live only) before other logic.
    if pos.get("resting_tp_id") and not dry_run:
        st = await kc.order_status(pos["resting_tp_id"])
        if st is not None:
            new_fill = max(0, kc.order_fill_count(st) - pos.get("resting_tp_filled", 0))
            if new_fill > 0:
                await _reconcile_tp_fill(session, pos, new_fill)
            terminal = ((st.get("status") or "").lower() == "executed"
                        or kc.order_remaining_count(st) == 0)
            if pos["remaining"] <= 0 or (terminal and new_fill > 0 and pos["remaining"] <= 0):
                pos["resting_tp_id"] = None
                _finalize(session, pos, int(pos.get("resting_tp_price") or entry),
                          "TAKE_PROFIT", leg_pnl=0.0)
                return

    # 1) Settlement check (authoritative) — close out whatever remains.
    settled = await kc.check_settlement(ticker)
    if settled is not None:
        await _cancel_resting_tp(session, pos, dry_run)   # reconcile + cancel first
        if pos["remaining"] <= 0:
            _finalize(session, pos, int(pos.get("resting_tp_price") or entry),
                      "TAKE_PROFIT", leg_pnl=0.0)
            return
        won = (settled == side)
        leg_pnl = (pos["remaining"] * (100 - entry) / 100.0 if won
                   else -pos["remaining"] * entry / 100.0)
        _finalize(session, pos, 100 if won else 0, "SETTLEMENT", leg_pnl=leg_pnl)
        return

    # 2) Live market value for TP / SL.
    ob = await kc.fetch_orderbook(ticker)
    mv = _market_value_cents(ob, side)
    if mv is None:
        return  # can't evaluate this tick; hold

    # 2.2) Oracle stop-guard. The dollar-stop and cents stop-loss are mark-based
    # and fire on transient bid panic even when the futures oracle still shows
    # the position comfortably ITM. Compute the drift-aware oracle view once and
    # suppress those two stops while we're very likely to win (signed dist > 0
    # AND P(end OTM) <= max). A genuine reversal pushes the oracle toward/over
    # the strike, p_otm rises, and the stops re-enable.
    _gm = None
    _stop_guard_active = False
    if getattr(config, "ORACLE_STOP_GUARD_ENABLED", False) and futures_client is not None:
        try:
            _gm = _reversal_metrics(pos, futures_client, tracker)
        except Exception:
            _gm = None
        if _gm is not None and _gm.get("dist_pct") is not None:
            if (_gm["dist_pct"] > 0
                    and _gm["p_otm"] <= getattr(config, "ORACLE_STOP_GUARD_MAX_POTM", 0.35)):
                _stop_guard_active = True

    # 2.45) Hard per-trade DOLLAR stop. Independent of the cents stop-loss:
    # caps the USD loss on big positions that reverse. Loss is the unrealized
    # mark on the still-held contracts: (entry - mv)*remaining/100. Dollar-sized
    # so normal fills get wide cents room and only oversized positions are capped.
    _mlpt = getattr(config, "MAX_LOSS_PER_TRADE", 0.0)
    if _mlpt > 0 and pos["remaining"] > 0 and mv < entry:
        _dloss = (entry - mv) * pos["remaining"] / 100.0
        if _dloss >= _mlpt and _stop_guard_active:
            pos["_dstop_held"] = pos.get("_dstop_held", 0) + 1
            if pos["_dstop_held"] == 1 or pos["_dstop_held"] % 6 == 0:
                log.info(
                    f"  [DOLLAR-STOP HELD] {pos['symbol']} {ticker} {side}: loss "
                    f"${_dloss:.0f}>=${_mlpt:.0f} cap BUT oracle still ITM "
                    f"(dist {_gm['dist_pct']*100:+.3f}%, p_otm={_gm['p_otm']:.2f}) — holding.")
        elif _dloss >= _mlpt:
            log.warning(
                f"  [DOLLAR-STOP] {pos['symbol']} {ticker} {side}: unrealized "
                f"loss ${_dloss:.0f} (entry {entry}c -> bid {mv}c x "
                f"{pos['remaining']}) >= ${_mlpt:.0f} cap — flattening.")
            await _cancel_resting_tp(session, pos, dry_run)
            if pos["remaining"] <= 0:
                _finalize(session, pos, int(pos.get("resting_tp_price") or entry),
                          "TAKE_PROFIT", leg_pnl=0.0)
                return
            await _flatten(session, pos, mv, "DOLLAR_STOP", dry_run)
            return

    # 2.4) Late-window BID stop — independent of the oracle metrics. When the
    # sellable bid collapses to <= LATE_BID_STOP_CENTS inside the final
    # LATE_BID_STOP_MINS for LATE_BID_STOP_CONFIRM consecutive polls, flatten the
    # still-open contracts instead of riding a confirmed reversal to settlement.
    # Self-protecting: TP'd winners have no open contracts; live winners rarely
    # print a sub-threshold bid.
    if getattr(config, "LATE_BID_STOP_ENABLED", False) and pos["remaining"] > 0:
        _lbs_tte = None
        try:
            _lbs_close = datetime.strptime(pos["window_id"], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
            _lbs_tte = max(0.0, (_lbs_close - datetime.now(timezone.utc)).total_seconds() / 60.0)
        except Exception:
            _lbs_tte = None
        if (_lbs_tte is not None and _lbs_tte <= config.LATE_BID_STOP_MINS
                and mv <= config.LATE_BID_STOP_CENTS):
            pos["_lbs_polls"] = pos.get("_lbs_polls", 0) + 1
            if pos["_lbs_polls"] >= config.LATE_BID_STOP_CONFIRM:
                log.warning(
                    f"  [BID-STOP] {pos['symbol']} {ticker} {side}: bid {mv}c <= "
                    f"{config.LATE_BID_STOP_CENTS}c in final {config.LATE_BID_STOP_MINS:.1f}m "
                    f"(tte={_lbs_tte:.2f}m, {pos['_lbs_polls']} polls) — "
                    f"flatten {pos['remaining']}c.")
                await _cancel_resting_tp(session, pos, dry_run)
                if pos["remaining"] <= 0:
                    _finalize(session, pos, int(pos.get("resting_tp_price") or entry),
                              "TAKE_PROFIT", leg_pnl=0.0)
                    return
                await _flatten(session, pos, mv, "LATE_BID_STOP", dry_run)
                return
        elif pos.get("_lbs_polls"):
            pos["_lbs_polls"] = 0

    # 2.5) Oracle-based reversal handling. The oracle leads the lagging venue
    # bid, so we (a) log per-tick telemetry for calibration and run two optional,
    # independently-toggled fast-exits:
    #   • geometric cross-exit  — oracle has already crossed the strike (late but
    #     certain); exits at the buffer for N confirm polls.
    #   • predictive cross-exit — drift-aware P(end OTM) from distance + futures
    #     velocity + remaining vol crosses CROSS_EXIT_PROB (exits BEFORE the
    #     cross, while the bid is still high). This is the one that beats the
    #     book pricing the move in first.
    need_metrics = (config.INPOS_LOG_ENABLED or config.FUTURES_CROSS_EXIT_ENABLED
                    or config.PREDICT_CROSS_EXIT_ENABLED)
    if need_metrics and futures_client is not None:
        m = _reversal_metrics(pos, futures_client, tracker)
        if m is not None:
            if config.INPOS_LOG_ENABLED:
                _inpos_log(pos, m, mv)
                _inpos_shadow_log(session, pos, m, mv)

            # Predictive exit (drift-aware) — checked first; it fires earlier.
            if config.PREDICT_CROSS_EXIT_ENABLED and m["p_otm"] >= config.CROSS_EXIT_PROB:
                pos["_pcross_polls"] = pos.get("_pcross_polls", 0) + 1
                if pos["_pcross_polls"] >= config.CROSS_EXIT_CONFIRM_POLLS:
                    log.warning(
                        f"  [PREDICT-CROSS] {pos['symbol']} {ticker} {side}: "
                        f"P(end OTM)={m['p_otm']:.2f} >= {config.CROSS_EXIT_PROB:.2f} "
                        f"(dist {m['dist_pct'] * 100:+.3f}% drift→{m['mean_dist_pct'] * 100:+.3f}% "
                        f"vel30s={(m['vel_30s'] or 0) * 100:+.3f}% tte={m['tte_min']}m, "
                        f"{pos['_pcross_polls']} polls) — pre-emptive exit at bid {mv}c.")
                    await _cancel_resting_tp(session, pos, dry_run)
                    if pos["remaining"] <= 0:
                        _finalize(session, pos, int(pos.get("resting_tp_price") or entry),
                                  "TAKE_PROFIT", leg_pnl=0.0)
                        return
                    await _flatten(session, pos, mv, "PREDICT_CROSS", dry_run)
                    return
            elif pos.get("_pcross_polls"):
                pos["_pcross_polls"] = 0

            # Geometric cross-exit — oracle already on the wrong side of strike.
            if config.FUTURES_CROSS_EXIT_ENABLED:
                if m["dist_pct"] <= -config.CROSS_EXIT_BUFFER_PCT:
                    pos["_cross_polls"] = pos.get("_cross_polls", 0) + 1
                    if pos["_cross_polls"] >= config.CROSS_EXIT_CONFIRM_POLLS:
                        log.warning(
                            f"  [FUTURES-CROSS] {pos['symbol']} {ticker} {side}: oracle "
                            f"{m['oracle']:.6g} crossed strike {pos['strike']:.6g} "
                            f"(dist {m['dist_pct'] * 100:+.3f}% <= "
                            f"-{config.CROSS_EXIT_BUFFER_PCT * 100:.3f}%, "
                            f"{pos['_cross_polls']} polls) — fast-exit at mid {mv}c.")
                        await _cancel_resting_tp(session, pos, dry_run)
                        if pos["remaining"] <= 0:
                            _finalize(session, pos, int(pos.get("resting_tp_price") or entry),
                                      "TAKE_PROFIT", leg_pnl=0.0)
                            return
                        await _flatten(session, pos, mv, "FUTURES_CROSS", dry_run)
                        return
                elif pos.get("_cross_polls"):
                    pos["_cross_polls"] = 0   # back on the ITM side — reset

    # 3) Take-profit.
    if session.take_profit_enabled:
        if session.resting_tp_enabled and not dry_run:
            # The resting order handles fills; just (re)place it if it went missing.
            if pos.get("resting_tp_id") is None and pos["remaining"] > 0:
                await _place_resting_tp(pos)
        elif mv >= config.TAKE_PROFIT_CENTS:
            await _flatten(session, pos, mv, "TAKE_PROFIT", dry_run)
            return
        # Dry-run resting-TP simulation: a resting sell at TP would fill here.
        if (session.resting_tp_enabled and dry_run
                and mv >= int(config.RESTING_TP_PRICE)):
            pos["resting_tp_price"] = int(config.RESTING_TP_PRICE)
            await _reconcile_tp_fill(session, pos, pos["remaining"])
            _finalize(session, pos, int(config.RESTING_TP_PRICE),
                      "TAKE_PROFIT", leg_pnl=0.0)
            return

    # 4) Stop-loss — cancel the resting TP (confirmed) before selling.
    if mv < config.STOP_LOSS_CENTS and _stop_guard_active:
        pos["_sl_held"] = pos.get("_sl_held", 0) + 1
        if pos["_sl_held"] == 1 or pos["_sl_held"] % 6 == 0:
            log.info(
                f"  [STOP-LOSS HELD] {pos['symbol']} {ticker} {side}: bid {mv}c<"
                f"{config.STOP_LOSS_CENTS}c BUT oracle still ITM "
                f"(dist {_gm['dist_pct']*100:+.3f}%, p_otm={_gm['p_otm']:.2f}) — holding.")
    elif mv < config.STOP_LOSS_CENTS:
        await _cancel_resting_tp(session, pos, dry_run)
        if pos["remaining"] <= 0:
            _finalize(session, pos, int(pos.get("resting_tp_price") or entry),
                      "TAKE_PROFIT", leg_pnl=0.0)
            return
        await _flatten(session, pos, mv, "STOP_LOSS", dry_run)
        return


async def _cancel_resting_tp(session: Session, pos: dict, dry_run: bool) -> None:
    """Reconcile any pending fills, then cancel-with-confirmation the resting TP
    so a subsequent market sell / settlement can't double-count. No-op if none."""
    oid = pos.get("resting_tp_id")
    if not oid or dry_run:
        pos["resting_tp_id"] = None
        return
    # Book any fills that happened before we cancel.
    st = await kc.order_status(oid)
    if st is not None:
        new_fill = max(0, kc.order_fill_count(st) - pos.get("resting_tp_filled", 0))
        if new_fill > 0:
            await _reconcile_tp_fill(session, pos, new_fill)
    if not await kc.cancel_order_confirmed(oid):
        log.error(f"  [RESTING-TP] {pos['ticker']}: could not confirm cancel — "
                  f"holding to avoid double-sell.")
        return
    # Reconcile one more time in case a fill landed during cancellation.
    st = await kc.order_status(oid)
    if st is not None:
        new_fill = max(0, kc.order_fill_count(st) - pos.get("resting_tp_filled", 0))
        if new_fill > 0:
            await _reconcile_tp_fill(session, pos, new_fill)
    pos["resting_tp_id"] = None


async def _flatten(session: Session, pos: dict, mv: int, reason: str, dry_run: bool) -> None:
    """Sell to close the REMAINING position at the current market value."""
    side = pos["side"]
    entry = pos["entry_price"]
    qty = int(pos.get("remaining") or 0)

    if dry_run:
        exit_px = mv
    else:
        actual = await kc.get_position_count(pos["ticker"])
        qty = min(qty, actual) if actual is not None else qty
        if qty <= 0:
            log.warning(f"[EXIT] {reason}: no position to sell on {pos['ticker']}.")
            _finalize(session, pos, mv, reason, leg_pnl=0.0)
            return
        sell_limit = max(1, mv - 2)  # cross down a bit to ensure fill
        res = await kc.sell(pos["ticker"], side, sell_limit, qty)
        exit_px = res["avg_price_cents"] if res["filled"] else mv
        log.info(f"[EXIT] {reason}: sold {res['filled']}/{qty} @ {exit_px}c")

    leg_pnl = qty * (exit_px - entry) / 100.0
    _finalize(session, pos, exit_px, reason, leg_pnl=leg_pnl)


def _finalize(session: Session, pos: dict, exit_px: int, reason: str,
              leg_pnl: float) -> None:
    """Write the final trade row. Total PnL = realized (from TP partial fills) +
    the closing leg. daily_pnl already includes realized; add only leg_pnl here."""
    session.daily_pnl += leg_pnl
    total = pos.get("realized_pnl", 0.0) + leg_pnl
    won = total > 0
    database.record_close(pos["trade_id"], exit_px, reason, won, total)
    tag = "WON" if won else "LOST"
    tp_note = (f" (TP filled {pos.get('resting_tp_filled', 0)}/{pos['contracts']})"
               if pos.get("resting_tp_filled") else "")
    log.info(f"[CLOSE] {pos['symbol']} {pos['ticker']} {reason} {tag} "
             f"entry={pos['entry_price']}c exit={exit_px}c PnL=${total:+.2f}{tp_note} "
             f"| dayPnL=${session.daily_pnl:+.2f}")
    session.position = None


async def recover_positions(session: Session) -> None:
    """On startup, re-adopt any OPEN trade rows so we resume monitoring them."""
    rows = database.open_trades()
    for r in rows:
        session.position = {
            "trade_id": r["id"], "symbol": r["symbol"], "ticker": r["ticker"],
            "side": r["side"], "direction": r["direction"],
            "entry_price": r["entry_price"], "contracts": r["contracts"],
            "remaining": r["contracts"], "realized_pnl": 0.0,
            "resting_tp_id": None, "resting_tp_price": None, "resting_tp_filled": 0,
            "window_id": r["window_id"], "dry_run": bool(r["dry_run"]),
            "cost_per_contract_usd": (r["entry_price"] or 0) / 100.0,
            "strike": r["strike"],
            "futures_coin": (config.ASSETS[r["symbol"]].futures_coin
                             if r["symbol"] in config.ASSETS else None),
            "_cross_polls": 0,
            # Recovered positions are treated as fully filled (no top-up owed).
            "target_contracts": int(r["contracts"]),
            "_last_topup_ts": 0.0,
            "_topup_attempts": 0,
        }
        log.info(f"[RECOVER] Resuming open position {r['symbol']} {r['ticker']} "
                 f"{r['side']} x{r['contracts']} @ {r['entry_price']}c")
        # Re-place the resting TP for the recovered position.
        if session.resting_tp_enabled and not session.position["dry_run"]:
            await _place_resting_tp(session.position)
        break  # only one position at a time


async def _rescore_held(pos: dict, futures_client, tracker, cv_client):
    """Re-score the currently-held contract with the live model (same path as a
    fresh entry). Returns a Candidate or None."""
    asset = config.ASSETS.get(pos.get("symbol"))
    if asset is None:
        return None
    try:
        markets = await kc.fetch_active_markets(asset.series_slug)
    except Exception:
        return None
    m = next((x for x in markets if x.get("ticker") == pos["ticker"]), None)
    if m is None:
        return None
    tte = kc.time_to_expiration_minutes(m)
    if tte is None or tte <= config.MIN_TTE_MINUTES:
        return None
    side = pos["side"]
    ask = m.get("yes_ask") if side == "YES" else m.get("no_ask")
    if not isinstance(ask, int):
        return None
    ob = await kc.fetch_orderbook(pos["ticker"])
    if not ob:
        return None
    quote = futures_client.quote(asset.futures_coin) if futures_client else None
    flow = None
    cv_mom = None
    if cv_client is not None:
        try:
            flow = await asyncio.to_thread(cv_client.buy_fraction, asset.futures_coin)
        except Exception:
            flow = None
        try:
            cv_mom = await asyncio.to_thread(cv_client.momentum, asset.futures_coin)
        except Exception:
            cv_mom = None
    return se.score_candidate(asset, m, side, ask, ob, quote, tracker, tte,
                              flow_buy_fraction=flow, cv_momentum=cv_mom)


async def _maybe_topup(session: Session, futures_client, tracker, cv_client,
                       dry_run: bool) -> None:
    """If the held position is still under its original target size, try to add
    the shortfall — but only when a FULL fresh re-score still passes every entry
    gate and the ask is within the edge cap. Completes under-filled winners as
    book depth reappears, without ever adding to a setup the model has soured on."""
    if not config.TOPUP_ENABLED:
        return
    pos = session.position
    if not pos:
        return
    target = int(pos.get("target_contracts") or 0)
    held = int(pos.get("contracts") or 0)
    shortfall = target - held
    if shortfall <= 0:
        return
    now = time.time()
    if now - pos.get("_last_topup_ts", 0.0) < config.TOPUP_INTERVAL_S:
        return
    if pos.get("_topup_attempts", 0) >= config.TOPUP_MAX_ATTEMPTS:
        return
    # Don't chase size into expiry.
    try:
        close = datetime.strptime(pos["window_id"], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        secs_left = (close - datetime.now(timezone.utc)).total_seconds()
        if secs_left < config.TOPUP_MIN_SECONDS_LEFT:
            return
    except Exception:
        pass
    pos["_last_topup_ts"] = now
    pos["_topup_attempts"] = pos.get("_topup_attempts", 0) + 1

    cand = await _rescore_held(pos, futures_client, tracker, cv_client)
    if cand is None:
        return
    ok, reasons = se.passes_entry_gates(cand)
    if not ok:
        log.info(f"[TOPUP-SKIP] {pos['symbol']} {pos['ticker']}: signals no longer "
                 f"support adding ({'; '.join(reasons)})")
        return

    size = sizing.size_position(cand.probability, cand.price_cents, session.bankroll)
    add = min(shortfall, size.contracts)
    if add < 1:
        return

    ob = await kc.fetch_orderbook(pos["ticker"])
    live_ask = (ob.get("yes_top_ask_px") if pos["side"] == "YES"
                else ob.get("no_top_ask_px")) if ob else None
    if live_ask is None:
        return
    edge_max_price = int((cand.probability - config.MIN_EDGE) * 100 - 1e-9)
    fill_limit = min(config.ENTRY_PRICE_MAX, edge_max_price)
    if live_ask > fill_limit:
        return

    if dry_run:
        filled, avg = add, fill_limit
    else:
        res = await kc.buy(pos["ticker"], pos["side"], fill_limit, add)
        filled, avg = res["filled"], res["avg_price_cents"]
    if filled <= 0:
        return

    old_rem = int(pos.get("remaining") or 0)
    old_entry = int(pos["entry_price"])
    new_rem = old_rem + filled
    pos["entry_price"] = round((old_rem * old_entry + filled * avg) / new_rem) if new_rem else old_entry
    pos["remaining"] = new_rem
    pos["contracts"] = int(pos.get("contracts", 0)) + filled
    log.info(f"[TOPUP] {pos['symbol']} {pos['ticker']} +{filled}c @ {avg}c "
             f"(now {pos['contracts']}/{target}, blended entry {pos['entry_price']}c, "
             f"p={cand.probability:.3f} EV={cand.ev_cents:+.2f}c)")

    # Persist the new full size + blended entry so trades.db reflects the whole
    # position (final PnL was already correct; this fixes the size accounting).
    new_stake = pos["contracts"] * (pos.get("cost_per_contract_usd") or 0) or None
    database.record_topup(pos["trade_id"], pos["contracts"], pos["entry_price"], new_stake)

    # Re-place the resting TP to cover the new remaining size.
    if session.resting_tp_enabled and not dry_run:
        await _cancel_resting_tp(session, pos, dry_run)
        await _place_resting_tp(pos)


# ── Main loop ────────────────────────────────────────────────────────────────
async def main_loop(dry_run: bool, bankroll: float | None,
                    take_profit_enabled: bool | None = None,
                    resting_tp_enabled: bool | None = None) -> None:
    ok, msg = config.credentials_ready()
    log.info(msg)
    if not ok and not dry_run:
        log.error("Cannot trade live without credentials. Exiting.")
        return

    database.init_db()
    session = Session(bankroll)
    if take_profit_enabled is not None:
        session.take_profit_enabled = take_profit_enabled
    if resting_tp_enabled is not None:
        session.resting_tp_enabled = resting_tp_enabled

    coins = [config.ASSETS[s].futures_coin for s in config.SCAN_ORDER if s in config.ASSETS]
    tracker = PriceTracker(coins, poll_interval_s=config.PRICE_POLL_INTERVAL_S)
    tracker.start()
    futures_client = FuturesClient()
    cv_client = ChainVectorClient()
    session.cv_client = cv_client  # heatmap / stability / recorded-signal access
    if getattr(config, "MARKOV_ENABLED", False) or getattr(config, "MARKOV_VETO_ENABLED", False):
        mk.start(coins, cv_client=cv_client, interval=config.MARKOV_INTERVAL,
                 lookback_min=config.MARKOV_LOOKBACK_MIN, refresh_s=config.MARKOV_REFRESH_S)

    if not session.take_profit_enabled:
        tp_mode = "OFF"
    elif session.resting_tp_enabled:
        tp_mode = f"RESTING limit @ {config.RESTING_TP_PRICE}c"
    else:
        tp_mode = f"polled IOC @ {config.TAKE_PROFIT_CENTS}c"
    log.info(f"Multi-asset scalper starting | mode={'DRY-RUN' if dry_run else 'LIVE'} "
             f"| assets={config.SCAN_ORDER} "
             f"| ChainVector={'ON' if cv_client.enabled else 'OFF (set CHAINVECTOR_API_KEY)'} "
             f"| TakeProfit={tp_mode} | StopLoss<{config.STOP_LOSS_CENTS}c")
    # Verify the registered 5m series against the Gamma API and surface any
    # newly-listed series the registry doesn't cover yet.
    try:
        live, unknown = await kc.discover_series(
            {a.series_slug for a in config.ASSETS.values()})
        missing = sorted({a.series_slug for a in config.ASSETS.values()}
                         - set(live))
        log.info(f"[DISCOVERY] live 5m series: {', '.join(live) or 'none'}")
        if missing:
            log.warning(f"[DISCOVERY] registered series with no live market "
                        f"this window: {', '.join(missing)}")
        if unknown:
            log.warning(f"[DISCOVERY] NEW 5m series not in the registry "
                        f"(add to config.ASSETS to trade): "
                        f"{', '.join(unknown)}")
    except Exception as e:
        log.warning(f"[DISCOVERY] series probe failed: {e}")

    log.info("Warming up price tracker (collecting momentum history)...")
    await asyncio.sleep(8)  # let the tracker accumulate a few samples

    if ok:
        await recover_positions(session)
    await refresh_bankroll(session)
    if not session.manual_bankroll and session.bankroll <= 0:
        log.warning("Live balance unavailable at startup ($0). Will retry each "
                    "cycle; pass --bankroll to size against a fixed figure.")
    log.info(f"Equity: ${session.bankroll:.2f}")

    last_report_hour = -1
    last_block_log_hour = -1
    if getattr(config, "BLOCKED_UTC_HOURS", None):
        log.info("[HOUR-BLOCK] entries vetoed in real-UTC hours: "
                 + ",".join(str(h) for h in sorted(config.BLOCKED_UTC_HOURS)))

    try:
        while True:
            session.new_day_check()

            # Hourly performance report.
            hr = datetime.now(timezone.utc).hour
            if hr != last_report_hour:
                last_report_hour = hr
                try:
                    log.info("\n" + metrics.daily_summary(today_only=True))
                except Exception:
                    pass

            # If holding a position, monitor it tightly until it resolves.
            if session.position is not None:
                await settle_or_exit(session, futures_client,
                                     session.position["dry_run"], tracker=tracker)
                # Still holding after exit checks? Try to complete an under-fill.
                if session.position is not None:
                    await _maybe_topup(session, futures_client, tracker, cv_client,
                                       session.position["dry_run"])
                await asyncio.sleep(config.SCAN_INTERVAL_S)
                continue

            # Flat. Check session safety limits.
            stop = session.limit_hit()
            if stop:
                log.warning(f"[SESSION] Paused — {stop}. Sleeping 5 min.")
                await asyncio.sleep(300)
                continue

            # Flat + real-UTC hour blocked? Skip NEW entries this hour. Held
            # positions are exited above, so this only gates fresh entries.
            _cur_utc_hr = datetime.now(timezone.utc).hour
            if _cur_utc_hr in getattr(config, "BLOCKED_UTC_HOURS", set()):
                if _cur_utc_hr != last_block_log_hour:
                    last_block_log_hour = _cur_utc_hr
                    log.info(f"[HOUR-BLOCK] UTC hour {_cur_utc_hr:02d} is blocked "
                             f"— no new entries until next hour.")
                await asyncio.sleep(60)
                continue

            if not tracker.is_healthy():
                log.warning("[FEED] Price tracker stale — waiting for futures data.")
                await asyncio.sleep(2)
                continue

            await refresh_bankroll(session)
            window_id = kc.next_window_close().strftime("%Y%m%d%H%M")

            # Scan all assets.
            result = await scanner.scan_all(futures_client, tracker, cv_client)

            if not result.candidates:
                await asyncio.sleep(config.IDLE_SCAN_INTERVAL_S)
                continue

            # Feed the bid-stability history every scan cycle (must happen even
            # on cycles we don't enter, so the gate has context by the time a
            # candidate qualifies).
            _bid_hist_update(result.candidates)

            # Log the top few candidates for visibility.
            top = result.candidates[:5]
            def _cvsig(c):
                parts = []
                bf = c.detail.get("flow_buy_fraction")
                if bf is not None:
                    parts.append(f"flow={bf:.2f}")
                if c.cv_momentum_signed is not None:
                    parts.append(f"cvm={c.cv_momentum_signed:+.0f}")
                if c.cv_prob_side is not None:
                    parts.append(f"cvP={c.cv_prob_side:.2f}")
                return (" " + " ".join(parts)) if parts else ""
            summary = " | ".join(
                f"{c.symbol}:{c.side}@{c.price_cents}c p={c.probability:.2f} "
                f"surv={c.distance_score:.2f} conf={c.confidence:.0f} "
                f"EV={c.ev_cents:+.1f}{_cvsig(c)}" for c in top)
            log.info(f"[SCAN] {len(result.candidates)} candidate(s): {summary}")

            # Walk the ranked candidates and enter the FIRST that passes gates,
            # sizes >0, and actually fills. This stops a cap-blocked 99c contract
            # (which ranks #1 on confidence) from starving the fillable 95-98c
            # ones behind it.
            entered = False
            for cand in result.candidates:
                ok_gate, _ = se.passes_entry_gates(cand)
                if not ok_gate:
                    continue
                _xv = _xrp_entry_veto(cand)
                if _xv:
                    log.info(f"[XRP-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_xv}")
                    continue
                _cvv = _cushion_sigma_veto(cand)
                if _cvv:
                    log.info(f"[CUSHION-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_cvv}")
                    continue
                _fv = _flip_prob_veto(cand, cv_client)
                if _fv:
                    log.info(f"[FLIP-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_fv}")
                    continue
                _bv = _bid_stability_veto(cand)
                if _bv:
                    log.info(f"[BID-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_bv}")
                    continue
                _sv = _cv_stability_veto(cand, cv_client)
                if _sv:
                    log.info(f"[CV-STAB-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_sv}")
                    continue
                _rv = _risk_index_veto(cand, cv_client)
                if _rv:
                    log.info(f"[RISK-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_rv}")
                    continue
                _rg = _regime_gate(cand, cv_client)
                if _rg:
                    log.info(f"[REGIME-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_rg}")
                    continue
                _eg = _edge_gate(cand, cv_client)
                if _eg:
                    log.info(f"[EDGE-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_eg}")
                    continue
                _sq = _squeeze_gate(cand)
                if _sq:
                    log.info(f"[SQUEEZE-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_sq}")
                    continue
                _hv = _high_price_veto(cand)
                if _hv:
                    log.info(f"[HP-GATE] skip {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c: {_hv}")
                    continue
                if cand.price_cents > config.ENTRY_PRICE_MAX:
                    cand.detail["hp_entry"] = True
                    log.info(f"[HP-GATE] PASS {cand.symbol} {cand.side} "
                             f"{cand.ticker} @ {cand.price_cents}c — bid rose "
                             f"into level at peak, {cand.minutes_left:.1f}min "
                             f"left, p={cand.probability:.3f}")
                size = sizing.size_position(cand.probability, cand.price_cents,
                                            session.bankroll)
                if size.contracts < 1:
                    continue
                if await enter_position(session, cand, size, window_id, dry_run):
                    database.record_poll(cand, selected=True, entered=True,
                                         window_id=window_id)
                    entered = True
                    break

            if not entered:
                b = result.best
                _, br = se.passes_entry_gates(b)
                database.record_poll(b, selected=True, entered=False,
                                     window_id=window_id, reasons=br)
                _flow = ("None" if b.flow_score is None else f"{b.flow_score:.2f}")
                _cvm = ("None" if b.cv_momentum_signed is None
                        else f"{b.cv_momentum_signed:+.0f}")
                log.info(f"[SKIP] No entry. Best {b.symbol} {b.side}@{b.price_cents}c "
                         f"[surv={b.distance_score:.2f} mom={b.momentum_score:.2f} "
                         f"fut={b.futures_alignment_score:.2f} "
                         f"flow={_flow} cvm={_cvm} "
                         f"-> p={b.probability:.3f} vs implied {b.implied_prob:.2f}]"
                         f"{(' fails: ' + '; '.join(br)) if br else ''}")
                await asyncio.sleep(config.IDLE_SCAN_INTERVAL_S)
                continue

            await asyncio.sleep(config.SCAN_INTERVAL_S)

    except (KeyboardInterrupt, asyncio.CancelledError):
        log.info("Shutting down (interrupt).")
    finally:
        tracker.stop()
        mk.stop()
        futures_client.close()
        cv_client.close()
        log.info("\n" + metrics.daily_summary(today_only=False))


def parse_args():
    ap = argparse.ArgumentParser(description="Multi-asset Polymarket 5m crypto scalper "
                                             "(ChainVector edition)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="simulate, no real orders (default)")
    mode.add_argument("--live", action="store_true", help="place real Polymarket orders")
    ap.add_argument("--strategy", type=str, default="scalp",
                    choices=["scalp", "regime", "edge", "squeeze"],
                    help="trading strategy: scalp (default; deep-ITM 95-99c "
                         "final-minutes momentum scalp), regime (ChainVector "
                         "/regime-gated scalp with early trend entries), edge "
                         "(model-vs-market value entries — wider band, requires "
                         "probability-ensemble AND /predictions/edge margin), "
                         "squeeze (only enter with funding-squeeze / cascade "
                         "fuel pushing toward our side)")
    ap.add_argument("--bankroll", type=float, default=None,
                    help="override account equity (USD); else uses live balance")
    ap.add_argument("--take-profit-enabled", dest="take_profit", action="store_true",
                    default=None, help="enable take-profit (default: on)")
    ap.add_argument("--no-take-profit", dest="take_profit", action="store_false",
                    help="disable take-profit (hold to settlement / stop-loss)")
    ap.add_argument("--resting-tp-enabled", dest="resting_tp", action="store_true",
                    default=None,
                    help="rest a GTC limit sell at the TP price instead of "
                         "polling (default: on)")
    ap.add_argument("--no-resting-tp", dest="resting_tp", action="store_false",
                    help="disable the resting TP (poll the bid and IOC instead)")
    # ── Entry gates / risk ───────────────────────────────────────────────────
    ap.add_argument("--oracle-dist-gate", dest="oracle_dist_gate",
                    action="store_true", default=False,
                    help="require raw oracle distance-from-strike >= "
                         "--min-oracle-dist-pct at entry (default: off)")
    ap.add_argument("--no-oracle-dist-gate", dest="oracle_dist_gate",
                    action="store_false",
                    help="disable the raw oracle-distance entry gate")
    ap.add_argument("--min-oracle-dist-pct", type=float, default=0.03,
                    help="min signed oracle distance from strike, in PERCENT "
                         "(default 0.03%%); only used with --oracle-dist-gate")
    ap.add_argument("--futures-cross-exit", action="store_true",
                    help="fast-exit a held position when the live oracle crosses "
                         "the strike against it (leading reversal signal)")
    ap.add_argument("--cross-exit-buffer-pct", type=float, default=0.02,
                    help="how far past the strike (PERCENT) the oracle must move "
                         "before the cross-exit fires (default 0.02%%)")
    ap.add_argument("--cross-exit-confirm-polls", type=int, default=2,
                    help="consecutive crossed polls required before exiting "
                         "(default 2; anti-noise; shared by both cross-exits)")
    ap.add_argument("--predict-cross-exit", action="store_true",
                    help="drift-aware pre-emptive exit: bail when predicted "
                         "P(end OTM) >= --cross-exit-prob (exits before the cross)")
    ap.add_argument("--cross-exit-prob", type=float, default=0.45,
                    help="predicted P(end OTM) threshold for --predict-cross-exit "
                         "(default 0.45)")
    ap.add_argument("--no-inpos-log", dest="inpos_log", action="store_false",
                    default=True,
                    help="disable per-tick in-position oracle/bid CSV logging "
                         "(default: enabled)")
    ap.add_argument("--no-skip-occupied", dest="skip_occupied", action="store_false",
                    default=True,
                    help="allow entering a market another bot already holds a "
                         "position in (default: stand down to avoid double-bidding)")
    ap.add_argument("--topup-enabled", dest="topup_enabled", action="store_true",
                    default=False,
                    help="complete under-filled positions toward target size on "
                         "later ticks while a fresh re-score still passes gates "
                         "(default: off)")
    ap.add_argument("--no-topup", dest="topup_enabled", action="store_false",
                    help="disable patient top-up")
    ap.add_argument("--topup-interval-s", type=float, default=3.0,
                    help="min seconds between top-up attempts (default 3)")
    ap.add_argument("--topup-max-attempts", type=int, default=6,
                    help="max top-up attempts per position (default 6)")
    ap.add_argument("--topup-min-seconds-left", type=float, default=20.0,
                    help="stop topping up inside the final N seconds (default 20)")
    ap.add_argument("--no-xrp-gates", dest="xrp_gates", action="store_false",
                    default=True,
                    help="disable LIVE XRP-scoped entry gates (default: on)")
    ap.add_argument("--xrp-cb-veto", type=float, default=0.20,
                    help="XRP: veto entry when spot micro-momentum opposing our "
                         "side (signed cb_mom) <= -this value (default 0.20)")
    ap.add_argument("--xrp-min-price", type=int, default=85,
                    help="XRP: veto entries priced below this many cents "
                         "(default 85; blocks cheap near-strike speculation)")
    ap.add_argument("--sol-contract-cap", type=int, default=125,
                    help="max contracts per SOL position (regime-tunable; caps "
                         "bid-collapse tail losses on this thin-book symbol). "
                         "0 = no cap. Default 125.")
    ap.add_argument("--xrp-contract-cap", type=int, default=125,
                    help="max contracts per XRP position (regime-tunable). "
                         "0 = no cap. Default 125.")
    ap.add_argument("--cushion-sigma-min", nargs="*", metavar="SYM=K", default=None,
                    help="per-symbol cushion/sigma entry gate: skip entries where "
                         "abs(distance_pct) < K*sigma_remaining (oracle within K "
                         "sigmas of strike). e.g. --cushion-sigma-min ETH=1.0 XRP=0.9. "
                         "Omit flag => ETH=1.0 default. Pass values to "
                         "override; SYM=0 disables that symbol.")
    ap.add_argument("--flip-prob-veto", nargs="*", metavar="SYM=THR", default=None,
                    help="per-symbol flip_prob (reversal prob from the ChainVector "
                         "liquidation heatmap) entry veto: skip entries with "
                         "flip_prob >= THR. e.g. --flip-prob-veto SOL=0.20 BNB=0.20 "
                         "XRP=0.20 (also the omit-flag default — the gap-prone "
                         "symbols). Pass values to override; SYM=0 disables.")
    # ── ChainVector gates ────────────────────────────────────────────────────
    ap.add_argument("--no-cv-stab-gate", dest="cv_stab_gate", action="store_false",
                    default=True,
                    help="disable the ChainVector prediction bid-price stability "
                         "gate (/predictions/stability; default: on)")
    ap.add_argument("--cv-stab-min-score", type=float, default=None,
                    help=f"min stability_score (0-100) to allow entry "
                         f"(default {config.CV_STAB_MIN_SCORE:.0f})")
    ap.add_argument("--cv-stab-mom-veto", type=float, default=None,
                    help=f"veto when the quote's signed repricing momentum is <= "
                         f"-this (0-100 scale; default {config.CV_STAB_MOM_VETO:.0f})")
    ap.add_argument("--cv-stab-window", type=str, default=None,
                    choices=["30s", "1m", "5m"],
                    help=f"stability window used for the gate "
                         f"(default {config.CV_STAB_WINDOW})")
    ap.add_argument("--no-cv-prob", dest="cv_prob", action="store_false",
                    default=True,
                    help="disable the ChainVector probability engine "
                         "(/probability six-estimator ensemble, checked per "
                         "candidate with target=strike and the exact close_ts; "
                         "default: on — EV weight + strong-disagreement veto)")
    ap.add_argument("--cv-prob-weight", type=float, default=None,
                    help=f"blend weight for P(our side) from the probability "
                         f"engine (default {config.W_CV_PROB:g})")
    ap.add_argument("--no-cv-prob-veto", dest="cv_prob_veto",
                    action="store_false", default=True,
                    help="disable the probability-engine veto (default: on; "
                         "the EV weight stays)")
    ap.add_argument("--cv-prob-veto-margin", type=float, default=None,
                    help=f"veto when ensemble P(our side) <= implied − MARGIN "
                         f"(default {config.CV_PROB_VETO_MARGIN:.2f})")
    ap.add_argument("--no-cv-mom-veto", dest="cv_mom_veto", action="store_false",
                    default=True,
                    help="disable the ChainVector futures-momentum strong-"
                         "disagreement veto (default: on; the EV weight stays)")
    ap.add_argument("--cv-mom-veto-score", type=float, default=None,
                    help=f"veto when the cross-venue momentum scorecard is <= "
                         f"-this against our side (0-100 scale; default "
                         f"{config.CV_MOM_VETO_SCORE:.0f})")
    ap.add_argument("--no-cv-risk-veto", dest="cv_risk_veto",
                    action="store_false", default=True,
                    help="disable the ChainVector risk-index circuit breaker "
                         "(/risk-index; default: on — no NEW entries while the "
                         "0-100 market-stress composite is elevated)")
    ap.add_argument("--cv-risk-veto-score", type=float, default=None,
                    help=f"risk-index level that blocks new entries "
                         f"(default {config.CV_RISK_VETO_SCORE:.0f}; "
                         f"65+ = high, 80+ = extreme)")
    ap.add_argument("--no-cv-cascade-veto", dest="cv_cascade_veto",
                    action="store_false", default=True,
                    help="disable the liquidation-cascade against-side veto "
                         "(from /signals/snapshot; default: on)")
    ap.add_argument("--cv-cascade-veto-score", type=float, default=None,
                    help=f"cascade risk_score needed to veto when its side is "
                         f"against us (default {config.CV_CASCADE_VETO_SCORE:.0f})")
    ap.add_argument("--squeeze-veto", dest="cv_squeeze_veto",
                    action="store_true", default=False,
                    help="arm the funding-squeeze against-side veto (recorded "
                         "only by default; the squeeze STRATEGY instead requires "
                         "alignment)")
    ap.add_argument("--cv-squeeze-veto-score", type=float, default=None,
                    help=f"squeeze aggregate_score needed to veto "
                         f"(default {config.CV_SQUEEZE_VETO_SCORE:.0f})")
    ap.add_argument("--touch-veto", dest="cv_touch_veto",
                    action="store_true", default=False,
                    help="arm P(touch strike before close) as an entry veto "
                         "(recorded only by default)")
    ap.add_argument("--cv-touch-veto-prob", type=float, default=None,
                    help=f"P(touch) at or above this vetoes the entry "
                         f"(default {config.CV_TOUCH_VETO_PROB:.2f}; only with "
                         f"--touch-veto)")
    ap.add_argument("--cv-whale-weight", type=float, default=None,
                    help=f"blend weight for whale pressure when it agrees with "
                         f"our side (default {config.W_CV_WHALE:g})")
    ap.add_argument("--cv-book-weight", type=float, default=None,
                    help=f"blend weight for cross-venue order-book imbalance "
                         f"(default {config.W_CV_BOOK:g})")
    ap.add_argument("--no-cv-record", dest="cv_record", action="store_false",
                    default=True,
                    help="disable recording ChainVector context signals "
                         "(edge/vol/regime/cascade) to logs/cv_signals_*.jsonl")
    # ── Stops / session ──────────────────────────────────────────────────────
    ap.add_argument("--late-bid-stop", action="store_true",
                    help="flatten still-open contracts if the sellable bid "
                         "collapses to <= --late-bid-stop-cents inside the final "
                         "--late-bid-stop-mins (confirmed N polls)")
    ap.add_argument("--late-bid-stop-cents", type=int, default=50,
                    help="bid threshold (cents) for --late-bid-stop (default 50)")
    ap.add_argument("--late-bid-stop-mins", type=float, default=1.0,
                    help="arm --late-bid-stop only inside the final N minutes "
                         "(default 1.0 — a 5m contract's final fifth)")
    ap.add_argument("--late-bid-stop-confirm", type=int, default=2,
                    help="consecutive sub-threshold polls before --late-bid-stop "
                         "fires (default 2; anti-glitch)")
    ap.add_argument("--max-loss-per-trade", type=float, default=0.0,
                    help="hard per-position dollar stop: flatten the held "
                         "contracts when unrealized loss (entry-bid)*qty >= "
                         "this USD value. 0 disables (default).")
    ap.add_argument("--max-daily-loss", type=float, default=None,
                    help="override the daily realized-loss hard stop in USD "
                         "(resets at 00:00 UTC; default from config)")
    ap.add_argument("--max-daily-trades", type=int, default=None,
                    help="override the daily trade-count cap (default from config)")
    ap.add_argument("--block-utc-hours", type=str, default=None,
                    help="comma-separated REAL-UTC hours to veto NEW entries in "
                         "(e.g. '23,3,7,11,12' — also the default); held positions "
                         "still exit normally. Overrides config.BLOCKED_UTC_HOURS.")
    ap.add_argument("--no-block-utc-hours", dest="block_utc_hours",
                    action="store_const", const="",
                    help="disable UTC-hour entry blocking entirely")
    return ap.parse_args()


def _apply_flags(args) -> list[str]:
    """Mutate config from the CLI flags. Returns human-readable notes."""
    notes = []
    # ── Strategy selection ───────────────────────────────────────────────────
    config.STRATEGY = str(getattr(args, "strategy", "scalp") or "scalp").lower()
    if config.STRATEGY == "regime":
        config.REGIME_BASE_TTE_MINUTES = float(config.MAX_TTE_MINUTES)
        config.MAX_TTE_MINUTES = max(config.MAX_TTE_MINUTES,
                                     config.REGIME_TREND_MAX_TTE)
        notes.append(f"Strategy=REGIME (base TTE "
                     f"{config.REGIME_BASE_TTE_MINUTES:.1f}m, trending-with "
                     f"early entries to {config.MAX_TTE_MINUTES:.1f}m, "
                     f"conf>={config.REGIME_TREND_CONF:.2f})")
    elif config.STRATEGY == "edge":
        config.PRICE_BAND_LO = min(config.PRICE_BAND_LO,
                                   int(config.EDGE_PRICE_BAND_LO))
        config.MAX_TTE_MINUTES = max(config.MAX_TTE_MINUTES,
                                     config.EDGE_MAX_TTE_MINUTES)
        config.CONFIDENCE_THRESHOLD = min(config.CONFIDENCE_THRESHOLD,
                                          config.EDGE_CONFIDENCE_THRESHOLD)
        notes.append(f"Strategy=EDGE (band {config.PRICE_BAND_LO}-"
                     f"{config.PRICE_BAND_HI}c, TTE<="
                     f"{config.MAX_TTE_MINUTES:.0f}m, needs ensemble>=implied+"
                     f"{config.CV_EDGE_MIN_MARGIN:.2f} AND CV edge>="
                     f"{config.CV_EDGE_MIN_BUY:.2f})")
    elif config.STRATEGY == "squeeze":
        notes.append(f"Strategy=SQUEEZE (needs squeeze>="
                     f"{config.SQUEEZE_MIN_SCORE:.0f} aligned OR cascade>="
                     f"{config.SQUEEZE_CASCADE_MIN:.0f} fueling our side)")
    else:
        config.STRATEGY = "scalp"
        notes.append("Strategy=SCALP")
    config.ORACLE_DIST_GATE_ENABLED = bool(args.oracle_dist_gate)
    if config.ORACLE_DIST_GATE_ENABLED:
        config.MIN_ORACLE_DISTANCE_PCT = args.min_oracle_dist_pct / 100.0
        notes.append(f"OracleDistGate=ON (>= {args.min_oracle_dist_pct:.3f}%)")
    else:
        notes.append("OracleDistGate=OFF")
    if args.futures_cross_exit:
        config.FUTURES_CROSS_EXIT_ENABLED = True
        config.CROSS_EXIT_BUFFER_PCT = args.cross_exit_buffer_pct / 100.0
        config.CROSS_EXIT_CONFIRM_POLLS = max(1, args.cross_exit_confirm_polls)
        notes.append(f"FuturesCrossExit=ON (buffer {args.cross_exit_buffer_pct:.3f}%, "
                     f"{config.CROSS_EXIT_CONFIRM_POLLS} polls)")
    if args.predict_cross_exit:
        config.PREDICT_CROSS_EXIT_ENABLED = True
        config.CROSS_EXIT_PROB = args.cross_exit_prob
        config.CROSS_EXIT_CONFIRM_POLLS = max(1, args.cross_exit_confirm_polls)
        notes.append(f"PredictCrossExit=ON (P(OTM)>={config.CROSS_EXIT_PROB:.2f}, "
                     f"{config.CROSS_EXIT_CONFIRM_POLLS} polls)")
    config.INPOS_LOG_ENABLED = bool(args.inpos_log)
    notes.append(f"InPosLog={'ON' if config.INPOS_LOG_ENABLED else 'OFF'}")
    config.SKIP_OCCUPIED_MARKETS = bool(args.skip_occupied)
    notes.append(f"SkipOccupied={'ON' if config.SKIP_OCCUPIED_MARKETS else 'OFF'}")
    config.TOPUP_ENABLED = bool(args.topup_enabled)
    if config.TOPUP_ENABLED:
        config.TOPUP_INTERVAL_S = args.topup_interval_s
        config.TOPUP_MAX_ATTEMPTS = args.topup_max_attempts
        config.TOPUP_MIN_SECONDS_LEFT = args.topup_min_seconds_left
        notes.append(f"PatientTopup=ON (every {config.TOPUP_INTERVAL_S:.0f}s, "
                     f"max {config.TOPUP_MAX_ATTEMPTS}, stop <{config.TOPUP_MIN_SECONDS_LEFT:.0f}s left)")
    else:
        notes.append("PatientTopup=OFF")
    config.XRP_GATES_ENABLED = bool(getattr(args, "xrp_gates", True))
    config.XRP_CB_VETO = float(getattr(args, "xrp_cb_veto", 0.20))
    config.XRP_MIN_PRICE = int(getattr(args, "xrp_min_price", 85))
    # Structural caps; SOL/XRP layered from CLI below.
    config.SYMBOL_CONTRACT_CAPS = {"BNB": 60, "ETH": 80, "HYPE": 60, "BTC": 60}
    if int(getattr(args, "sol_contract_cap", 0)) > 0:
        config.SYMBOL_CONTRACT_CAPS["SOL"] = int(args.sol_contract_cap)
    if int(getattr(args, "xrp_contract_cap", 0)) > 0:
        config.SYMBOL_CONTRACT_CAPS["XRP"] = int(args.xrp_contract_cap)
    if config.SYMBOL_CONTRACT_CAPS:
        notes.append("SymCaps=" + ",".join(f"{k}:{v}" for k, v in config.SYMBOL_CONTRACT_CAPS.items()))
    _csm = getattr(args, "cushion_sigma_min", None)
    if _csm is None:
        config.SYMBOL_CUSHION_SIGMA_MIN = {"ETH": 1.0}
    else:
        config.SYMBOL_CUSHION_SIGMA_MIN = {}
        for _pair in _csm:
            if "=" in _pair:
                _s, _v = _pair.split("=", 1)
                try:
                    _vv = float(_v)
                except ValueError:
                    continue
                if _vv > 0:
                    config.SYMBOL_CUSHION_SIGMA_MIN[_s.strip().upper()] = _vv
    if config.SYMBOL_CUSHION_SIGMA_MIN:
        notes.append("CushSigma=" + ",".join(f"{k}:{v}" for k, v in config.SYMBOL_CUSHION_SIGMA_MIN.items()))
    _fpv = getattr(args, "flip_prob_veto", None)
    if _fpv is None:
        config.SYMBOL_FLIP_PROB_VETO = {"SOL": 0.20, "BNB": 0.20, "XRP": 0.20}
    else:
        config.SYMBOL_FLIP_PROB_VETO = {}
        for _pair in _fpv:
            if "=" in _pair:
                _s, _v = _pair.split("=", 1)
                try:
                    _vv = float(_v)
                except ValueError:
                    continue
                if _vv > 0:
                    config.SYMBOL_FLIP_PROB_VETO[_s.strip().upper()] = _vv
    if config.SYMBOL_FLIP_PROB_VETO:
        notes.append("FlipVeto=" + ",".join(f"{k}:{v}" for k, v in config.SYMBOL_FLIP_PROB_VETO.items()))
    if config.XRP_GATES_ENABLED:
        notes.append(f"XRPGates=ON (cb<=-{config.XRP_CB_VETO}, px>={config.XRP_MIN_PRICE}c)")
    else:
        notes.append("XRPGates=OFF")
    # ── ChainVector gates ────────────────────────────────────────────────────
    config.CV_STAB_GATE_ENABLED = bool(getattr(args, "cv_stab_gate", True))
    if getattr(args, "cv_stab_min_score", None) is not None:
        config.CV_STAB_MIN_SCORE = float(args.cv_stab_min_score)
    if getattr(args, "cv_stab_mom_veto", None) is not None:
        config.CV_STAB_MOM_VETO = float(args.cv_stab_mom_veto)
    if getattr(args, "cv_stab_window", None):
        config.CV_STAB_WINDOW = args.cv_stab_window
    if config.CV_STAB_GATE_ENABLED:
        notes.append(f"CVStabilityGate=ON ({config.CV_STAB_WINDOW}: "
                     f"stab>={config.CV_STAB_MIN_SCORE:.0f}, "
                     f"mom>-{config.CV_STAB_MOM_VETO:.0f})")
    else:
        notes.append("CVStabilityGate=OFF")
    config.CV_PROB_ENABLED = bool(getattr(args, "cv_prob", True))
    if getattr(args, "cv_prob_weight", None) is not None:
        config.W_CV_PROB = float(args.cv_prob_weight)
    config.CV_PROB_VETO_ENABLED = (config.CV_PROB_ENABLED
                                   and bool(getattr(args, "cv_prob_veto", True)))
    if getattr(args, "cv_prob_veto_margin", None) is not None:
        config.CV_PROB_VETO_MARGIN = float(args.cv_prob_veto_margin)
    if config.CV_PROB_ENABLED:
        notes.append(
            f"CVProbEngine=weight({config.W_CV_PROB:g})"
            + (f"+veto(<=implied-{config.CV_PROB_VETO_MARGIN:.2f})"
               if config.CV_PROB_VETO_ENABLED else " veto=OFF"))
    else:
        notes.append("CVProbEngine=OFF")
    config.CV_MOM_VETO_ENABLED = bool(getattr(args, "cv_mom_veto", True))
    if getattr(args, "cv_mom_veto_score", None) is not None:
        config.CV_MOM_VETO_SCORE = float(args.cv_mom_veto_score)
    if config.CV_MOM_VETO_ENABLED:
        notes.append(f"CVMomentum=EVweight({config.W_CV_MOMENTUM})+"
                     f"veto(<=-{config.CV_MOM_VETO_SCORE:.0f})")
    else:
        notes.append(f"CVMomentum=EVweight({config.W_CV_MOMENTUM}) veto=OFF")
    config.CV_RISK_VETO_ENABLED = bool(getattr(args, "cv_risk_veto", True))
    if getattr(args, "cv_risk_veto_score", None) is not None:
        config.CV_RISK_VETO_SCORE = float(args.cv_risk_veto_score)
    if config.CV_RISK_VETO_ENABLED:
        notes.append(f"CVRiskIndex=veto(>={config.CV_RISK_VETO_SCORE:.0f})")
    else:
        notes.append("CVRiskIndex=OFF")
    config.CV_CASCADE_VETO_ENABLED = bool(getattr(args, "cv_cascade_veto", True))
    if getattr(args, "cv_cascade_veto_score", None) is not None:
        config.CV_CASCADE_VETO_SCORE = float(args.cv_cascade_veto_score)
    if config.CV_CASCADE_VETO_ENABLED:
        notes.append(f"CVCascade=veto(against>="
                     f"{config.CV_CASCADE_VETO_SCORE:.0f})")
    config.CV_SQUEEZE_VETO_ENABLED = bool(getattr(args, "cv_squeeze_veto", False))
    if getattr(args, "cv_squeeze_veto_score", None) is not None:
        config.CV_SQUEEZE_VETO_SCORE = float(args.cv_squeeze_veto_score)
    if config.CV_SQUEEZE_VETO_ENABLED:
        notes.append(f"CVSqueeze=veto(against>="
                     f"{config.CV_SQUEEZE_VETO_SCORE:.0f})")
    config.CV_TOUCH_VETO_ENABLED = bool(getattr(args, "cv_touch_veto", False))
    if getattr(args, "cv_touch_veto_prob", None) is not None:
        config.CV_TOUCH_VETO_PROB = float(args.cv_touch_veto_prob)
    if config.CV_TOUCH_VETO_ENABLED:
        notes.append(f"CVTouch=veto(P(touch)>="
                     f"{config.CV_TOUCH_VETO_PROB:.2f})")
    if getattr(args, "cv_whale_weight", None) is not None:
        config.W_CV_WHALE = float(args.cv_whale_weight)
    if getattr(args, "cv_book_weight", None) is not None:
        config.W_CV_BOOK = float(args.cv_book_weight)
    config.CV_RECORD_SIGNALS = bool(getattr(args, "cv_record", True))
    notes.append(f"CVRecord={'ON' if config.CV_RECORD_SIGNALS else 'OFF'}")
    # ── Stops / session ──────────────────────────────────────────────────────
    if getattr(args, "late_bid_stop", False):
        config.LATE_BID_STOP_ENABLED = True
        config.LATE_BID_STOP_CENTS = int(args.late_bid_stop_cents)
        config.LATE_BID_STOP_MINS = float(args.late_bid_stop_mins)
        config.LATE_BID_STOP_CONFIRM = max(1, int(args.late_bid_stop_confirm))
        notes.append(f"LateBidStop=ON (<= {config.LATE_BID_STOP_CENTS}c in final "
                     f"{config.LATE_BID_STOP_MINS:.1f}m, {config.LATE_BID_STOP_CONFIRM} polls)")
    else:
        config.LATE_BID_STOP_ENABLED = False
    config.MAX_LOSS_PER_TRADE = float(getattr(args, "max_loss_per_trade", 0.0) or 0.0)
    if config.MAX_LOSS_PER_TRADE > 0:
        notes.append(f"MaxLossPerTrade=${config.MAX_LOSS_PER_TRADE:.0f}")
    if getattr(args, "max_daily_loss", None) is not None:
        config.MAX_DAILY_LOSS = float(args.max_daily_loss)
        notes.append(f"MaxDailyLoss=${config.MAX_DAILY_LOSS:.0f}")
    if getattr(args, "max_daily_trades", None) is not None:
        config.MAX_DAILY_TRADES = int(args.max_daily_trades)
        notes.append(f"MaxDailyTrades={config.MAX_DAILY_TRADES}")
    _buh = getattr(args, "block_utc_hours", None)
    if _buh is not None:
        config.BLOCKED_UTC_HOURS = {
            int(h) for h in _buh.replace(" ", "").split(",")
            if h.strip().lstrip("-").isdigit() and 0 <= int(h) <= 23
        }
    if config.BLOCKED_UTC_HOURS:
        notes.append("BlockUTCHours=" + ",".join(
            str(h) for h in sorted(config.BLOCKED_UTC_HOURS)))
    else:
        notes.append("BlockUTCHours=OFF")
    if getattr(config, "BID_STAB_ENABLED", False):
        notes.append(
            f"BidStabilityGate=ON (>= {config.BID_STAB_MIN_SAMPLES} samples/"
            f"{config.BID_STAB_MIN_SPAN_S:.0f}s, net>=0, "
            f"<= {config.BID_STAB_MAX_DROP_FROM_PEAK}c off peak, "
            f"rise <= {config.BID_STAB_MAX_RISE}c)")
    if getattr(config, "HP_ENTRY_ENABLED", False):
        notes.append(
            f"HighPriceEntries=ON (98-{config.HP_ENTRY_MAX}c when bid rose "
            f">= {config.HP_MIN_NET_RISE}c into level at peak, "
            f"<= {config.HP_MAX_TTE_MINUTES:.0f}min left, "
            f"edge >= {config.HP_MIN_EDGE}, {config.HP_SIZE_FRACTION:.0%} Kelly)")
    notes.append(f"EntryCap={config.ENTRY_PRICE_MAX}c | Scan={','.join(config.SCAN_ORDER)}")
    return notes


if __name__ == "__main__":
    args = parse_args()
    dry = not args.live   # default to dry-run unless --live is explicit
    _notes = _apply_flags(args)
    if _notes:
        log.info(f"[CONFIG] {' | '.join(_notes)}")
    asyncio.run(main_loop(dry_run=dry, bankroll=args.bankroll,
                          take_profit_enabled=args.take_profit,
                          resting_tp_enabled=args.resting_tp))
