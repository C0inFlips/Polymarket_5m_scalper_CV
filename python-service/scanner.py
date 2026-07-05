"""
scanner.py — Multi-asset market scanner + candidate ranking.

Every cycle this:
  1. Pulls active contracts for every asset in SCAN_ORDER.
  2. Keeps contracts with 0 < TTE <= the strategy's window, open trading, a
     usable orderbook, and adequate liquidity.
  3. Restricts to the strategy's price band: a side qualifies only if its ask
     is in PRICE_BAND_LO..PRICE_BAND_HI (95-99c for the scalp playbooks; the
     `edge` strategy widens the floor to EDGE_PRICE_BAND_LO).
  4. Scores each qualifying side with the signal engine (probability/EV/
     confidence), feeding in the ChainVector confirmations: taker-flow, the
     one-call /signals/snapshot blocks (futures momentum, whale pressure,
     book imbalance, cascade risk, funding squeeze) plus the per-contract
     probability-engine ensemble (strike + exact close_ts) and the touch
     probability (flip-risk read).
  5. Ranks descending by (confidence, probability, distance) and returns the
     best candidate plus the full scored list for logging.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional

import config
import polymarket_client as kc
import signal_engine as se


@dataclass
class ScanResult:
    best: Optional[se.Candidate]
    candidates: list           # all scored candidates (any band side)
    rejects: list              # (symbol, ticker, reason) tuples for visibility


def _qualifying_sides(market: dict) -> list[tuple[str, int]]:
    """Return [(side, ask_cents)] whose ask is inside the entry band."""
    out = []
    yes_ask = market.get("yes_ask")
    no_ask = market.get("no_ask")
    if isinstance(yes_ask, int) and config.PRICE_BAND_LO <= yes_ask <= config.PRICE_BAND_HI:
        out.append(("YES", yes_ask))
    if isinstance(no_ask, int) and config.PRICE_BAND_LO <= no_ask <= config.PRICE_BAND_HI:
        out.append(("NO", no_ask))
    return out


def _liquidity_ok(ob: dict, side: str) -> bool:
    if not ob:
        return False
    if side == "YES":
        top = ob.get("yes_top_ask_size") or 0
        depth = ob.get("total_yes_depth") or 0
    else:
        top = ob.get("no_top_ask_size") or 0
        depth = ob.get("total_no_depth") or 0
    return top >= config.MIN_TOP_OF_BOOK_SIZE and depth >= config.MIN_TOTAL_DEPTH


async def _scan_asset(asset: "config.AssetConfig", futures_client, tracker,
                      cv_client, rejects: list) -> list[se.Candidate]:
    candidates: list[se.Candidate] = []
    try:
        markets = await kc.fetch_active_markets(asset.series_slug)
    except Exception as e:
        rejects.append((asset.symbol, "-", f"fetch failed: {e!r}"))
        return candidates

    if not markets:
        rejects.append((asset.symbol, "-", "no active markets"))
        return candidates

    # Find the nearest contract within the TTE window.
    timed = []
    for m in markets:
        tte = kc.time_to_expiration_minutes(m)
        if tte is None:
            continue
        timed.append((tte, m))
    timed.sort(key=lambda x: x[0])

    # Only pay for the ChainVector calls if this asset actually has an
    # in-window contract to score (avoids burning rate limit on idle assets).
    has_window = any(config.MIN_TTE_MINUTES < tte <= config.MAX_TTE_MINUTES
                     and _qualifying_sides(m) for tte, m in timed)
    quote = futures_client.quote(asset.futures_coin)
    flow_buy_fraction = None
    cv_momentum = None
    cv_whale = None
    cv_book = None
    cv_cascade = None
    cv_squeeze = None
    if has_window and cv_client is not None:
        try:
            flow_buy_fraction = await asyncio.to_thread(cv_client.buy_fraction,
                                                        asset.futures_coin)
        except Exception:
            flow_buy_fraction = None
        # One /signals/snapshot call feeds five confirmations at once
        # (momentum, whale pressure, book imbalance, cascade risk, squeeze) —
        # the accessors below all read the same cached snapshot.
        try:
            cv_momentum = await asyncio.to_thread(cv_client.momentum,
                                                  asset.futures_coin)
        except Exception:
            cv_momentum = None
        try:
            cv_whale = await asyncio.to_thread(cv_client.whale_pressure,
                                               asset.futures_coin)
        except Exception:
            cv_whale = None
        try:
            cv_book = await asyncio.to_thread(cv_client.book_imbalance,
                                              asset.futures_coin)
        except Exception:
            cv_book = None
        try:
            cv_cascade = await asyncio.to_thread(cv_client.cascade_risk,
                                                 asset.futures_coin)
        except Exception:
            cv_cascade = None
        try:
            cv_squeeze = await asyncio.to_thread(cv_client.squeeze,
                                                 asset.futures_coin)
        except Exception:
            cv_squeeze = None

    for tte, m in timed:
        ticker = m.get("ticker", "")
        if not (config.MIN_TTE_MINUTES < tte <= config.MAX_TTE_MINUTES):
            continue  # outside the strategy's TTE window
        sides = _qualifying_sides(m)
        if not sides:
            rejects.append((asset.symbol, ticker,
                            f"no {config.PRICE_BAND_LO}-{config.PRICE_BAND_HI} "
                            f"side (tte={tte:.1f}m)"))
            continue
        ob = await kc.fetch_orderbook(ticker)
        if not ob:
            rejects.append((asset.symbol, ticker, "no orderbook"))
            continue
        # ChainVector probability engine for THIS contract: terminal P(above)
        # with target = the strike and close_ts = the exact close time (the
        # engine computes the precise TTE — no bucket rounding). One call per
        # contract; both sides share it (NO side uses the complement). The
        # touch probability (P(strike tagged before close)) rides the same
        # strike/close_ts key.
        cv_prob = None
        cv_touch = None
        _strike = float(m.get("floor_strike") or m.get("cap_strike") or 0)
        _close = kc.close_dt_of(m)
        _close_ms = int(_close.timestamp() * 1000) if _close else None
        if (cv_client is not None and getattr(config, "CV_PROB_ENABLED", False)
                and _strike > 0):
            try:
                cv_prob = await asyncio.to_thread(
                    cv_client.probability, asset.futures_coin, _strike,
                    _close_ms, tte)
            except Exception:
                cv_prob = None
            if (getattr(config, "CV_TOUCH_RECORD", False)
                    or getattr(config, "CV_TOUCH_VETO_ENABLED", False)):
                try:
                    cv_touch = await asyncio.to_thread(
                        cv_client.touch_probability, asset.futures_coin,
                        _strike, _close_ms, tte)
                except Exception:
                    cv_touch = None
        for side, ask in sides:
            if not _liquidity_ok(ob, side):
                rejects.append((asset.symbol, ticker, f"thin {side} liquidity"))
                continue
            cand = se.score_candidate(asset, m, side, ask, ob, quote, tracker, tte,
                                      flow_buy_fraction=flow_buy_fraction,
                                      cv_momentum=cv_momentum,
                                      cv_prob=cv_prob,
                                      cv_whale=cv_whale,
                                      cv_book=cv_book,
                                      cv_cascade=cv_cascade,
                                      cv_squeeze=cv_squeeze,
                                      cv_touch=cv_touch)
            if cand is None:
                rejects.append((asset.symbol, ticker, f"score failed ({side})"))
                continue
            # Carry our side's BID for the local bid-stability entry gate
            # (polymarket_client builds integer-cent yes_bid/no_bid directly).
            _bid = m.get("yes_bid" if side == "YES" else "no_bid")
            if isinstance(_bid, (int, float)):
                cand.detail["side_bid_cents"] = int(_bid)
            # Carry the venue identifiers the ChainVector /predictions
            # endpoints may key this market by (stability / edge gates).
            if m.get("condition_id"):
                cand.detail["condition_id"] = m.get("condition_id")
            candidates.append(cand)
    return candidates


async def scan_all(futures_client, tracker, cv_client=None) -> ScanResult:
    rejects: list = []
    tasks = [
        _scan_asset(config.ASSETS[sym], futures_client, tracker, cv_client, rejects)
        for sym in config.SCAN_ORDER if sym in config.ASSETS
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_candidates: list[se.Candidate] = []
    for r in results:
        if isinstance(r, Exception):
            continue
        all_candidates.extend(r)

    # Rank: confidence desc, probability desc, distance_pct desc, scan order.
    order_index = {s: i for i, s in enumerate(config.SCAN_ORDER)}
    all_candidates.sort(
        key=lambda c: (-c.confidence, -c.probability, -c.distance_pct,
                       order_index.get(c.symbol, 99)))

    best = all_candidates[0] if all_candidates else None
    return ScanResult(best=best, candidates=all_candidates, rejects=rejects)
