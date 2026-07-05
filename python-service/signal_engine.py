"""
signal_engine.py — Probability / EV / confidence model for the scalper.

Asset-agnostic scorer: given a Polymarket 5-minute contract, its orderbook, a
futures quote, and a price tracker, it produces a fully-scored Candidate for one
tradeable side (the deep-ITM 95-99c leg by default; the `edge` strategy widens
the band).

External confirmations come from ChainVector (the sole signals provider):
  • flow (taker CVD buy fraction)     — directional order-flow confirmation.
  • momentum (cross-venue scorecard)  — vol-normalized −100..+100 momentum,
    folded in as an EV weight when it agrees; the strong-disagreement veto
    lives in passes_entry_gates (CV_MOM_VETO_*).
  • probability (six-estimator ensemble) — terminal P(price > strike) at the
    contract's EXACT close time (target=strike, close_ts=close_time). P(our
    side) is the heaviest confirmation weight (W_CV_PROB); the ensemble-
    strongly-against veto lives in passes_entry_gates (CV_PROB_VETO_*).
  • whale pressure (snapshot block)   — large-trade aggression signed by
    direction; EV weight when aligned (W_CV_WHALE).
  • book imbalance (snapshot block)   — cross-venue depth-20 imbalance; small
    EV weight (W_CV_BOOK).
  • cascade risk / squeeze (snapshot) — carried on the Candidate; the
    cascade-against-side veto (CV_CASCADE_VETO_*) and the optional squeeze
    veto (CV_SQUEEZE_VETO_*) live in passes_entry_gates. The `squeeze`
    strategy's REQUIRED-alignment gate lives in the daemon.
  • touch probability (kind=touch)    — P(strike tagged before close);
    recorded, optional veto (CV_TOUCH_VETO_*).

All component scores are in [0, 1]. The probability is the weighted blend
specified by the strategy, minus a volatility penalty, clamped to [0.01, 0.999].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import config
import markov_scalper as mk


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _logit(p: float) -> float:
    p = _clamp(p, 1e-6, 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class Candidate:
    """A fully-scored, tradeable side of one Polymarket 5-minute contract."""
    symbol: str
    ticker: str
    side: str                       # "YES" (UP) or "NO" (DOWN)
    direction: str                  # "UP" or "DOWN"
    price_cents: int                # ask we'd pay
    implied_prob: float             # price/100
    strike: float
    current_price: float            # futures index price
    minutes_left: float

    # component scores (0-1)
    distance_pct: float = 0.0
    distance_score: float = 0.0
    momentum_score: float = 0.5
    futures_alignment_score: float = 0.5
    orderbook_score: float = 0.5
    time_decay_score: float = 0.0
    flow_score: Optional[float] = None          # ChainVector taker-flow confirmation
    cv_momentum_score: Optional[float] = None   # ChainVector momentum, mapped to [0,1]
    cv_momentum_signed: Optional[float] = None  # signed −100..+100, + = agrees with us
    cv_prob_above: Optional[float] = None       # ensemble P(price > strike) at close
    cv_prob_side: Optional[float] = None        # ensemble P(our side wins)
    cv_whale_score: Optional[float] = None      # whale pressure agreement, [0,1]
    cv_whale_signed: Optional[float] = None     # signed −100..+100, + = agrees with us
    cv_book_score: Optional[float] = None       # CV depth-20 imbalance agreement, [0,1]
    cv_cascade_score: Optional[float] = None    # liquidation cascade risk, 0-100
    cv_cascade_side: Optional[str] = None       # "longs" | "shorts"
    cv_squeeze_score: Optional[float] = None    # funding-squeeze gauge, 0-100
    cv_squeeze_dir: Optional[str] = None        # "up" | "down"
    cv_touch_prob: Optional[float] = None       # P(price touches strike pre-close)
    volatility_penalty: float = 0.0

    # outputs
    probability: float = 0.0
    edge: float = 0.0               # probability - implied
    min_distance_score: float = 0.0 # effective per-asset distance gate
    min_oracle_dist_pct: float = 0.0 # effective per-asset raw oracle-distance floor
    ev_cents: float = 0.0           # standard net EV per contract (cents)
    ev_ratio: float = 0.0           # spec ratio: p*(100-px) / ((1-p)*px)
    ev_score: float = 0.0           # normalized EV in [0,1]
    confidence: float = 0.0         # 0-100

    sigma_remaining: float = 0.0
    eff_distance_pct: float = 0.0   # drift-adjusted signed distance (fraction)
    drift_pct: float = 0.0          # projected futures drift over TTE (fraction)
    markov_p_stay: Optional[float] = None
    detail: dict = field(default_factory=dict)


# ── Component scorers ────────────────────────────────────────────────────────
def distance_components(direction: str, current_price: float, strike: float,
                        sigma_remaining: float,
                        _override_distance: Optional[float] = None) -> tuple[float, float]:
    """Return (distance_pct, distance_score).

    distance_pct is signed positive when the contract is currently ITM:
      UP:   (current - strike) / current
      DOWN: (strike - current) / current
    distance_score is the probability the price stays on the ITM side through
    expiry under a zero-drift Gaussian move of std `sigma_remaining`:
      P(stay) = Phi(distance_pct / sigma_remaining).
    """
    if current_price <= 0:
        return 0.0, 0.0
    if direction == "UP":
        distance_pct = (current_price - strike) / current_price
    else:
        distance_pct = (strike - current_price) / current_price

    if _override_distance is not None:
        distance_pct = _override_distance

    if sigma_remaining <= 0:
        # No volatility estimate → already-ITM contracts are near-certain.
        score = 1.0 if distance_pct > 0 else 0.0
        return distance_pct, score

    z = distance_pct / sigma_remaining
    return distance_pct, _clamp(_norm_cdf(z), 0.0, 1.0)


def momentum_score(tracker, coin: str, direction: str) -> tuple[float, dict]:
    """Agreement of 10s/20s/45s/90s trends with the contract direction.

    Each horizon votes for the direction if its return points the right way.
    Votes are weighted toward shorter horizons (more relevant near expiry) and
    scaled by the magnitude of agreement. Horizons are compressed from the 15m
    program's 15/30/60/120s ladder — 90s is already 30% of a 5m window.
    Returns (score in [0,1], detail)."""
    horizons = [(10, 0.35), (20, 0.30), (45, 0.20), (90, 0.15)]
    sign = 1.0 if direction == "UP" else -1.0
    total_w = 0.0
    acc = 0.0
    detail = {}
    for secs, w in horizons:
        tr = tracker.trend(coin, secs)
        if tr is None:
            continue
        detail[f"trend_{secs}s"] = round(tr, 6)
        aligned = sign * tr  # >0 means trend agrees with direction
        # Map alignment to [0,1] with a soft scale: +/-0.10% saturates.
        vote = _clamp(0.5 + aligned / 0.0020, 0.0, 1.0)
        acc += w * vote
        total_w += w
    if total_w == 0:
        return 0.5, detail  # neutral when no data
    return acc / total_w, detail


def futures_alignment_score(quote, tracker, coin: str, direction: str,
                            current_price: float) -> tuple[float, dict]:
    """Confirm the contract direction with the futures market:
      UP   wants mark >= index and a positive microtrend.
      DOWN wants mark <= index and a negative microtrend.
    Combines the mark-vs-index basis with a short futures microtrend."""
    detail = {}
    if quote is None:
        return 0.5, detail
    sign = 1.0 if direction == "UP" else -1.0

    # Basis: (mark - index) / index, signed by direction.
    basis = 0.0
    if quote.index > 0:
        basis = (quote.mark - quote.index) / quote.index
    detail["basis"] = round(basis, 6)
    basis_vote = _clamp(0.5 + sign * basis / 0.0010, 0.0, 1.0)

    # Microtrend on futures mid over 30s.
    micro = tracker.trend(coin, 30)
    if micro is None:
        micro_vote = 0.5
    else:
        detail["micro_30s"] = round(micro, 6)
        micro_vote = _clamp(0.5 + sign * micro / 0.0015, 0.0, 1.0)

    score = 0.5 * basis_vote + 0.5 * micro_vote
    return _clamp(score, 0.0, 1.0), detail


def orderbook_score(ob: dict, side: str) -> tuple[float, dict]:
    """Score liquidity quality for the side we'd buy: tight spread, supportive
    depth imbalance, and adequate depth all raise the score."""
    detail = {}
    if not ob:
        return 0.4, detail

    if side == "YES":
        spread = ob.get("yes_spread")
        depth = ob.get("total_yes_depth", 0)
        imbalance = ob.get("imbalance_yes", 0.5)  # higher favors YES
    else:
        spread = ob.get("no_spread")
        depth = ob.get("total_no_depth", 0)
        imbalance = 1.0 - ob.get("imbalance_yes", 0.5)

    # Spread: 1c spread → ~1.0, 5c+ → low.
    if spread is None:
        spread_score = 0.4
    else:
        spread_score = _clamp(1.0 - (spread - 1) / 6.0, 0.0, 1.0)
    # Depth: 100+ contracts → saturates.
    depth_score = _clamp(depth / 100.0, 0.0, 1.0)
    # Imbalance favoring our side.
    imbalance_score = _clamp(imbalance, 0.0, 1.0)

    detail.update({"spread": spread, "depth": depth, "imbalance": round(imbalance, 3)})
    score = 0.45 * spread_score + 0.30 * depth_score + 0.25 * imbalance_score
    return _clamp(score, 0.0, 1.0), detail


def time_decay_score(minutes_left: float) -> float:
    """Less time remaining = higher confidence an ITM contract resolves in place.
    Linear over the [0, MAX_TTE] window: 0 min → 1.0, MAX_TTE → ~0."""
    frac = 1.0 - (minutes_left / config.MAX_TTE_MINUTES)
    return _clamp(frac, 0.0, 1.0)


def volatility_penalty(tracker, coin: str, sigma_remaining: float,
                       ref_vol_5m: float) -> tuple[float, dict]:
    """Higher expected remaining movement → larger penalty (subtracted from the
    blended probability). Blends realized microstructure vol against the asset's
    5m reference vol. Output in [0, ~0.25]."""
    detail = {}
    rv = tracker.realized_vol(coin, window_s=60.0)
    detail["realized_vol_60s"] = round(rv, 6) if rv is not None else None
    # Expected remaining move as a fraction of the asset's reference move.
    ratio = (sigma_remaining / ref_vol_5m) if ref_vol_5m > 0 else 0.0
    # Microstructure boost: if realized vol is elevated vs a per-sample baseline.
    micro_boost = 0.0
    if rv is not None:
        micro_boost = _clamp((rv - 0.0003) / 0.0010, 0.0, 1.0)
    raw = 0.20 * _clamp(ratio, 0.0, 1.0) + 0.05 * micro_boost
    detail["sigma_remaining"] = round(sigma_remaining, 6)
    return _clamp(raw, 0.0, 0.30), detail


# ── EV / confidence ──────────────────────────────────────────────────────────
def expected_value(probability: float, price_cents: int) -> tuple[float, float, float]:
    """Return (ev_cents, ev_ratio, ev_score).

    ev_cents : standard net EV per contract = p*(100-px) - (1-p)*px  (real PnL).
    ev_ratio : spec ratio p*(100-px) / ((1-p)*px) — expected gain / expected loss.
    ev_score : ev_ratio mapped to [0,1] via ratio/(1+ratio).
    """
    p = probability
    px = price_cents
    gain = p * (100 - px)
    loss = (1 - p) * px
    ev_cents = gain - loss
    if loss <= 1e-9:
        ev_ratio = 999.0
    else:
        ev_ratio = gain / loss
    ev_score = ev_ratio / (1.0 + ev_ratio)
    return ev_cents, ev_ratio, ev_score


def confidence_score(probability: float, ev_score: float, distance_score: float) -> float:
    blended = (config.C_PROBABILITY * probability
               + config.C_EV * ev_score
               + config.C_DISTANCE * distance_score)
    return _clamp(blended * 100.0, 0.0, 100.0)


# ── Top-level scorer ─────────────────────────────────────────────────────────
def score_candidate(asset: "config.AssetConfig", market: dict, side: str,
                    price_cents: int, ob: dict, quote, tracker,
                    minutes_left: float,
                    flow_buy_fraction: Optional[float] = None,
                    cv_momentum: Optional[dict] = None,
                    cv_prob: Optional[dict] = None,
                    cv_whale: Optional[dict] = None,
                    cv_book: Optional[dict] = None,
                    cv_cascade: Optional[dict] = None,
                    cv_squeeze: Optional[dict] = None,
                    cv_touch: Optional[float] = None) -> Optional[Candidate]:
    """Produce a fully-scored Candidate for one side of one contract, or None.

    flow_buy_fraction: ChainVector aggregated taker BUY fraction for the asset
    in [0,1] (None if unavailable). Converted to a directional confirmation.
    cv_momentum: ChainVector momentum snapshot dict (aggregate_score,
    breadth_up, score_dispersion) or None. Folded into the confirmation blend
    as an EV weight; the strong-disagreement veto is applied in
    passes_entry_gates.
    cv_prob: ChainVector /probability ensemble for THIS contract (target=strike,
    close_ts=exact close time): {ensemble, gaussian, markov, bs_d2, mc_gbm,
    mc_student_t, bootstrap, sigma_horizon} or None. P(our side) is folded
    into the confirmation blend (W_CV_PROB); the ensemble-strongly-against
    veto is applied in passes_entry_gates.
    cv_whale: whale-pressure block of /signals/snapshot ({pressure_score,
    direction, net_1m_usd}) or None. EV weight (W_CV_WHALE) when aligned.
    cv_book: book block of /signals/snapshot ({imbalance_d20,
    microprice_tilt_bps}) or None. Small EV weight (W_CV_BOOK).
    cv_cascade: cascade block ({risk_score, cascade_side}) — carried for the
    cascade-against-side veto in passes_entry_gates.
    cv_squeeze: squeeze block ({aggregate_score, crowded_side,
    squeeze_direction}) — carried for the optional squeeze veto and the
    `squeeze` strategy's alignment gate.
    cv_touch: P(price touches the strike before close) from /probability
    kind=touch — recorded; optional veto (CV_TOUCH_VETO_*).
    """
    strike = float(market.get("floor_strike") or market.get("cap_strike") or 0)
    if strike <= 0:
        return None

    # Current price reference = futures index (oracle) if available, else mid.
    if quote is not None and quote.index > 0:
        current_price = quote.index
    else:
        current_price = tracker.latest(asset.futures_coin) or 0.0
    if current_price <= 0:
        return None

    direction = "UP" if side == "YES" else "DOWN"

    # Remaining-move std (fractional) scaled from the asset's 5m reference vol
    # by sqrt(time fraction of a full 5m window).
    time_frac = max(0.0, minutes_left / 5.0)
    sigma_remaining = asset.ref_vol_5m * math.sqrt(time_frac)
    # Blend in live realized vol if available (annualize-free, per-window proxy).
    rv = tracker.realized_vol(asset.futures_coin, window_s=60.0)
    if rv is not None and minutes_left > 0:
        # Scale per-sample vol up to the remaining horizon (~1 sample/sec).
        live_sigma = rv * math.sqrt(max(1.0, minutes_left * 60.0))
        sigma_remaining = max(sigma_remaining, 0.5 * sigma_remaining + 0.5 * live_sigma)

    distance_pct, dist_score = distance_components(direction, current_price, strike, sigma_remaining)

    # Drift-aware entry survival. Project recent futures velocity over the
    # remaining window and shift the effective distance by it, so an 'ITM but
    # momentum carrying it back to the strike' entry is penalized (and can be
    # gated). Mirrors the exit-side _reversal_metrics drift term.
    drift_frac = 0.0
    eff_distance_pct = distance_pct
    if getattr(config, "DRIFT_ENTRY_ENABLED", False):
        _vel30 = tracker.trend(asset.futures_coin, 30)
        if _vel30 is not None and minutes_left > 0:
            _hz = min(minutes_left * 60.0, getattr(config, "DRIFT_ENTRY_CAP_SEC", 120.0))
            _d = (_vel30 / 30.0) * _hz * getattr(config, "DRIFT_ENTRY_DAMP", 0.6)
            drift_frac = _d if direction == "UP" else -_d
        eff_distance_pct = distance_pct + drift_frac
        _, dist_score = distance_components(direction, current_price, strike,
                                            sigma_remaining,
                                            _override_distance=eff_distance_pct)
    mom_score, mom_detail = momentum_score(tracker, asset.futures_coin, direction)
    fut_score, fut_detail = futures_alignment_score(quote, tracker, asset.futures_coin,
                                                     direction, current_price)
    ob_score, ob_detail = orderbook_score(ob, side)
    td_score = time_decay_score(minutes_left)
    vol_pen, vol_detail = volatility_penalty(tracker, asset.futures_coin,
                                             sigma_remaining, asset.ref_vol_5m)

    # Literal additive blend (spec formula) — kept for reference / logging.
    weighted_sum_prob = _clamp(
        (config.W_DISTANCE * dist_score
         + config.W_MOMENTUM * mom_score
         + config.W_FUTURES * fut_score
         + config.W_ORDERBOOK * ob_score
         + config.W_TIME_DECAY * td_score) - vol_pen,
        config.PROB_MIN, config.PROB_MAX)

    implied = price_cents / 100.0

    # ChainVector flow directional confirmation (None → excluded from the blend).
    flow_score = None
    if flow_buy_fraction is not None:
        flow_score = (flow_buy_fraction if direction == "UP"
                      else (1.0 - flow_buy_fraction))

    # ChainVector futures momentum scorecard: signed agreement (−100..+100)
    # mapped to a [0,1] confirmation for the blend (0.5 = neutral).
    cv_mom_signed = None
    cv_mom_score = None
    if cv_momentum is not None and cv_momentum.get("aggregate_score") is not None:
        agg = float(cv_momentum["aggregate_score"])
        cv_mom_signed = agg if direction == "UP" else -agg
        cv_mom_score = _clamp(0.5 + cv_mom_signed / 200.0, 0.0, 1.0)

    # ChainVector probability engine: terminal P(above strike) at the exact
    # close time, folded to P(our side). Already a probability in [0,1], so it
    # joins the blend directly (like the Markov p_stay).
    cv_prob_above = None
    cv_prob_side = None
    if cv_prob is not None and cv_prob.get("ensemble") is not None:
        cv_prob_above = _clamp(float(cv_prob["ensemble"]), 0.0, 1.0)
        cv_prob_side = cv_prob_above if direction == "UP" else (1.0 - cv_prob_above)

    # ChainVector whale pressure: large-trade aggression (0..100 + direction)
    # signed by our contract direction, mapped to a [0,1] confirmation.
    cv_whale_signed = None
    cv_whale_score = None
    if cv_whale is not None and cv_whale.get("pressure_score") is not None:
        _d = (cv_whale.get("direction") or "").lower()
        if _d in ("buying", "selling"):
            try:
                _score = float(cv_whale["pressure_score"])
                _toward_up = _score if _d == "buying" else -_score
                cv_whale_signed = _toward_up if direction == "UP" else -_toward_up
                cv_whale_score = _clamp(0.5 + cv_whale_signed / 200.0, 0.0, 1.0)
            except (TypeError, ValueError):
                pass

    # ChainVector cross-venue book imbalance: depth-20 imbalance [−1,+1]
    # (+ = bid-heavy) signed by direction, mapped to [0,1].
    cv_book_score = None
    if cv_book is not None and cv_book.get("imbalance_d20") is not None:
        try:
            _imb = float(cv_book["imbalance_d20"])
            _signed = _imb if direction == "UP" else -_imb
            cv_book_score = _clamp(0.5 + _signed / 2.0, 0.0, 1.0)
        except (TypeError, ValueError):
            pass

    # Cascade / squeeze context (vetoes + squeeze-strategy gate; not blended —
    # they describe conditional tail flow, not a calibrated direction signal).
    cv_cascade_score = cv_cascade_side = None
    if cv_cascade is not None and cv_cascade.get("risk_score") is not None:
        try:
            cv_cascade_score = float(cv_cascade["risk_score"])
            cv_cascade_side = cv_cascade.get("cascade_side")
        except (TypeError, ValueError):
            pass
    cv_squeeze_score = cv_squeeze_dir = None
    if cv_squeeze is not None and cv_squeeze.get("aggregate_score") is not None:
        try:
            cv_squeeze_score = float(cv_squeeze["aggregate_score"])
            cv_squeeze_dir = cv_squeeze.get("squeeze_direction")
        except (TypeError, ValueError):
            pass

    # Markov momentum second-opinion (cached per-asset model).
    markov_p_stay = None
    if getattr(config, "MARKOV_ENABLED", False):
        _model = mk.model_for(asset.futures_coin)
        if _model is not None:
            _rr = tracker.trend(asset.futures_coin, 30)
            _up_dist_pct = (current_price - strike) / current_price * 100.0
            _p_up = mk.p_yes_up(_model, (_rr or 0.0) * 100.0, _up_dist_pct, minutes_left)
            if _p_up is not None:
                markov_p_stay = _p_up if direction == "UP" else (1.0 - _p_up)

    # Confirmation blend EXCLUDING distance (momentum/futures/orderbook/time/
    # flow/cv-momentum).
    conf_w = (config.W_MOMENTUM + config.W_FUTURES
              + config.W_ORDERBOOK + config.W_TIME_DECAY)
    conf_acc = (config.W_MOMENTUM * mom_score
                + config.W_FUTURES * fut_score
                + config.W_ORDERBOOK * ob_score
                + config.W_TIME_DECAY * td_score)
    if flow_score is not None:
        conf_acc += config.W_FLOW * flow_score
        conf_w += config.W_FLOW
    if cv_mom_score is not None and getattr(config, "W_CV_MOMENTUM", 0.0) > 0:
        conf_acc += config.W_CV_MOMENTUM * cv_mom_score
        conf_w += config.W_CV_MOMENTUM
    if cv_prob_side is not None and getattr(config, "W_CV_PROB", 0.0) > 0:
        conf_acc += config.W_CV_PROB * cv_prob_side
        conf_w += config.W_CV_PROB
    if cv_whale_score is not None and getattr(config, "W_CV_WHALE", 0.0) > 0:
        conf_acc += config.W_CV_WHALE * cv_whale_score
        conf_w += config.W_CV_WHALE
    if cv_book_score is not None and getattr(config, "W_CV_BOOK", 0.0) > 0:
        conf_acc += config.W_CV_BOOK * cv_book_score
        conf_w += config.W_CV_BOOK
    if markov_p_stay is not None and getattr(config, "W_MARKOV", 0.0) > 0:
        conf_acc += config.W_MARKOV * markov_p_stay
        conf_w += config.W_MARKOV
    conf_score = (conf_acc / conf_w) if conf_w > 0 else 0.5

    # Full blend INCLUDING distance/survival — used as the tilt for the
    # market-anchored model (distance is a confirming signal there, not the anchor).
    full_w = conf_w + config.W_DISTANCE
    full_score = ((conf_acc + config.W_DISTANCE * dist_score) / full_w
                  if full_w > 0 else 0.5)

    if config.PROBABILITY_MODEL == "weighted_sum":
        probability = weighted_sum_prob
    elif config.PROBABILITY_MODEL == "anchored":
        # Anchor on the from-scratch distance survival probability, tilt by the
        # confirmation blend, pull down by volatility.
        logit_p = _logit(dist_score)
        logit_p += config.CONFIRMATION_SENSITIVITY * (conf_score - 0.5)
        logit_p -= config.VOL_LOGIT_PENALTY * vol_pen
        probability = _clamp(_sigmoid(logit_p), config.PROB_MIN, config.PROB_MAX)
    else:
        # market_anchored (default): anchor on the market-implied probability,
        # tilt by the full signal blend (incl. distance/survival), pull down by
        # volatility. Net-positive signals push probability above the price.
        logit_p = _logit(implied)
        logit_p += config.CONFIRMATION_SENSITIVITY * (full_score - 0.5)
        logit_p -= config.VOL_LOGIT_PENALTY * vol_pen
        probability = _clamp(_sigmoid(logit_p), config.PROB_MIN, config.PROB_MAX)

    edge = probability - implied
    ev_cents, ev_ratio, ev_score = expected_value(probability, price_cents)
    confidence = confidence_score(probability, ev_score, dist_score)
    eff_min_distance = (asset.min_distance_score
                        if asset.min_distance_score is not None
                        else config.MIN_DISTANCE_SCORE)
    eff_min_oracle = (asset.min_oracle_dist_pct
                      if asset.min_oracle_dist_pct is not None
                      else config.MIN_ORACLE_DISTANCE_PCT)

    return Candidate(
        symbol=asset.symbol, ticker=market.get("ticker", ""), side=side,
        direction=direction, price_cents=price_cents, implied_prob=implied,
        strike=strike, current_price=current_price, minutes_left=minutes_left,
        distance_pct=distance_pct, distance_score=dist_score,
        momentum_score=mom_score, futures_alignment_score=fut_score,
        orderbook_score=ob_score, time_decay_score=td_score,
        flow_score=flow_score, cv_momentum_score=cv_mom_score,
        cv_momentum_signed=cv_mom_signed,
        cv_prob_above=cv_prob_above, cv_prob_side=cv_prob_side,
        cv_whale_score=cv_whale_score, cv_whale_signed=cv_whale_signed,
        cv_book_score=cv_book_score,
        cv_cascade_score=cv_cascade_score, cv_cascade_side=cv_cascade_side,
        cv_squeeze_score=cv_squeeze_score, cv_squeeze_dir=cv_squeeze_dir,
        cv_touch_prob=cv_touch,
        min_distance_score=eff_min_distance,
        min_oracle_dist_pct=eff_min_oracle,
        volatility_penalty=vol_pen, probability=probability, edge=edge,
        ev_cents=ev_cents, ev_ratio=ev_ratio, ev_score=ev_score,
        confidence=confidence, sigma_remaining=sigma_remaining,
        eff_distance_pct=eff_distance_pct, drift_pct=drift_frac,
        markov_p_stay=markov_p_stay,
        detail={"momentum": mom_detail, "futures": fut_detail,
                "eff_distance_pct": round(eff_distance_pct, 6),
                "drift_pct": round(drift_frac, 6),
                "markov_p_stay": (round(markov_p_stay, 4) if markov_p_stay is not None else None),
                "orderbook": ob_detail, "volatility": vol_detail,
                "model": config.PROBABILITY_MODEL,
                "weighted_sum_prob": round(weighted_sum_prob, 4),
                "conf_score": round(conf_score, 4),
                "survival_prob": round(dist_score, 4),
                "flow_buy_fraction": (round(flow_buy_fraction, 4)
                                      if flow_buy_fraction is not None else None),
                "cv_momentum": ({k: cv_momentum.get(k) for k in
                                 ("aggregate_score", "breadth_up",
                                  "score_dispersion", "sigma_1m_bps")}
                                if cv_momentum is not None else None),
                "cv_prob": ({k: cv_prob.get(k) for k in
                             ("ensemble", "gaussian", "markov", "bs_d2",
                              "mc_gbm", "mc_student_t", "bootstrap",
                              "sigma_horizon")}
                            if cv_prob is not None else None),
                "cv_whale": ({"pressure_score": cv_whale.get("pressure_score"),
                              "direction": cv_whale.get("direction"),
                              "net_1m_usd": cv_whale.get("net_1m_usd")}
                             if cv_whale is not None else None),
                "cv_book": ({"imbalance_d20": cv_book.get("imbalance_d20"),
                             "microprice_tilt_bps": cv_book.get("microprice_tilt_bps")}
                            if cv_book is not None else None),
                "cv_cascade": ({"risk_score": cv_cascade_score,
                                "cascade_side": cv_cascade_side}
                               if cv_cascade_score is not None else None),
                "cv_squeeze": ({"aggregate_score": cv_squeeze_score,
                                "squeeze_direction": cv_squeeze_dir,
                                "crowded_side": (cv_squeeze or {}).get("crowded_side")}
                               if cv_squeeze_score is not None else None),
                "cv_touch_prob": (round(cv_touch, 4)
                                  if cv_touch is not None else None)},
    )


def passes_entry_gates(c: Candidate) -> tuple[bool, list[str]]:
    """Apply the strategy's entry requirements. Returns (ok, reasons_failed)."""
    reasons = []
    # 98-99c may pass the PRICE gate when the high-price momentum path is
    # enabled — the daemon then applies the (much stricter) HP gate (bid rose
    # into level + at peak + late TTE + extra edge) before entering.
    _cap = config.ENTRY_PRICE_MAX
    if getattr(config, "HP_ENTRY_ENABLED", False):
        _cap = max(_cap, int(getattr(config, "HP_ENTRY_MAX", 0)))
    if c.price_cents > _cap:
        reasons.append(f"price {c.price_cents}c > entry cap {_cap}c (exit-only)")
    if not (c.probability > c.implied_prob + config.MIN_EDGE):
        reasons.append(f"edge {c.edge:+.3f} <= min {config.MIN_EDGE}")
    if not (c.ev_cents > config.MIN_EV_CENTS):
        reasons.append(f"ev {c.ev_cents:+.2f}c <= min {config.MIN_EV_CENTS}")
    if not (c.confidence >= config.CONFIDENCE_THRESHOLD):
        reasons.append(f"confidence {c.confidence:.1f} < {config.CONFIDENCE_THRESHOLD}")
    if not (c.futures_alignment_score >= config.MIN_FUTURES_ALIGNMENT):
        reasons.append(f"futures {c.futures_alignment_score:.2f} < {config.MIN_FUTURES_ALIGNMENT}")
    min_dist = c.min_distance_score or config.MIN_DISTANCE_SCORE
    if not (c.distance_score >= min_dist):
        reasons.append(f"distance {c.distance_score:.2f} < {min_dist:.2f}")
    # Raw oracle-distance floor. Rejects "sitting on the strike" and
    # oracle-already-OTM contracts the survival score lets through.
    if config.ORACLE_DIST_GATE_ENABLED:
        floor = c.min_oracle_dist_pct or config.MIN_ORACLE_DISTANCE_PCT
        _gate_dist = (c.eff_distance_pct if getattr(config, "DRIFT_ENTRY_ENABLED", False)
                      else c.distance_pct)
        if not (_gate_dist >= floor):
            reasons.append(
                f"oracle dist {_gate_dist * 100:+.3f}% < min {floor * 100:.3f}%"
                + (" (drift-adj)" if getattr(config, "DRIFT_ENTRY_ENABLED", False) else ""))
    # ChainVector momentum veto: block entries when the cross-venue futures
    # momentum scorecard is STRONGLY against our direction. Fails open (no
    # reason) when the signal is unavailable.
    if (getattr(config, "CV_MOM_VETO_ENABLED", False)
            and c.cv_momentum_signed is not None
            and c.cv_momentum_signed <= -getattr(config, "CV_MOM_VETO_SCORE", 60.0)):
        reasons.append(
            f"cv momentum {c.cv_momentum_signed:+.0f} <= "
            f"-{getattr(config, 'CV_MOM_VETO_SCORE', 60.0):.0f} (strongly against)")
    # ChainVector probability-engine veto: block entries when the six-estimator
    # terminal ensemble (target=strike, exact close_ts) is STRONGLY against our
    # side relative to the price we'd pay — e.g. paying 96c (implied 0.96) while
    # the ensemble sees P(our side) <= 0.81. Fails open when unavailable.
    if (getattr(config, "CV_PROB_VETO_ENABLED", False)
            and c.cv_prob_side is not None):
        _margin = getattr(config, "CV_PROB_VETO_MARGIN", 0.15)
        if c.cv_prob_side <= c.implied_prob - _margin:
            reasons.append(
                f"cv prob-engine {c.cv_prob_side:.3f} <= implied "
                f"{c.implied_prob:.2f} - {_margin:.2f} (ensemble against)")
    # ChainVector cascade veto: a likely liquidation cascade whose side would
    # move price AGAINST us (long liqs → price down vetoes UP; short liqs →
    # price up vetoes DOWN). Fails open when the snapshot block is unavailable.
    if (getattr(config, "CV_CASCADE_VETO_ENABLED", False)
            and c.cv_cascade_score is not None
            and c.cv_cascade_score >= getattr(config, "CV_CASCADE_VETO_SCORE", 70.0)):
        _side = (c.cv_cascade_side or "").lower()
        _against = ((_side == "longs" and c.direction == "UP")
                    or (_side == "shorts" and c.direction == "DOWN"))
        if _against:
            reasons.append(
                f"cv cascade {c.cv_cascade_score:.0f} ({_side}) would move "
                f"price against {c.direction}")
    # ChainVector squeeze veto (opt-in via --squeeze-veto): a crowded side
    # being squeezed produces forced flow in squeeze_direction; block entries
    # facing that flow.
    if (getattr(config, "CV_SQUEEZE_VETO_ENABLED", False)
            and c.cv_squeeze_score is not None
            and c.cv_squeeze_score >= getattr(config, "CV_SQUEEZE_VETO_SCORE", 70.0)):
        _dir = (c.cv_squeeze_dir or "").lower()
        if _dir in ("up", "down") and _dir != c.direction.lower():
            reasons.append(
                f"cv squeeze {c.cv_squeeze_score:.0f} pointing {_dir} "
                f"(against {c.direction})")
    # ChainVector touch-probability veto (opt-in via --touch-veto): the
    # probability engine's P(price TOUCHES the strike before close) — a direct
    # flip-risk read for a deep-ITM binary. Recorded regardless.
    if (getattr(config, "CV_TOUCH_VETO_ENABLED", False)
            and c.cv_touch_prob is not None
            and c.cv_touch_prob >= getattr(config, "CV_TOUCH_VETO_PROB", 0.60)):
        reasons.append(
            f"cv touch prob {c.cv_touch_prob:.2f} >= "
            f"{getattr(config, 'CV_TOUCH_VETO_PROB', 0.60):.2f} (strike tag likely)")
    # Markov momentum veto: reject when the transition model says the contract
    # is more likely than not to leave our side before expiry.
    if (getattr(config, "MARKOV_VETO_ENABLED", False)
            and c.markov_p_stay is not None
            and c.markov_p_stay < getattr(config, "MARKOV_MIN_P_STAY", 0.55)):
        reasons.append(
            f"markov p_stay {c.markov_p_stay:.2f} < min {config.MARKOV_MIN_P_STAY:.2f}")
    return (len(reasons) == 0), reasons
