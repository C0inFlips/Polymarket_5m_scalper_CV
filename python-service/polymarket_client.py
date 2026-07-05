"""
polymarket_client.py — Async Polymarket client for the multi-asset 5m scalper.

Exposes the function surface the daemon/scanner were written against (market
discovery, orderbook summaries, balance/positions, settlement, IOC + resting
orders) and speaks Polymarket underneath:

  • Market discovery .... Gamma API (https://gamma-api.polymarket.com)
                          One "<Asset> Up or Down" market per 5-minute UTC
                          window; slug format <sym>-updown-5m-<window_start>.
  • Strike discovery .... Polymarket crypto-price endpoint (the "price to
                          beat" = first Chainlink tick at/after window open).
  • Order execution ..... CLOB (https://clob.polymarket.com) via the official
                          py-clob-client-v2 (EIP-712 signed orders).
                          IOC ⇒ FAK, resting TP ⇒ GTC.
  • Positions/balance ... CLOB balance-allowance + Data API positions
                          (https://data-api.polymarket.com).

Mapping conventions (identical to the 15m scalper this was forked from):
  YES == "Up" outcome token          NO == "Down" outcome token
  All prices stay integer CENTS of the leg being traded, exactly as the
  prediction engine expects: side="YES" trades the Up token at
  price_cents/100; side="NO" trades the Down token at price_cents/100.
  "floor_strike" == the window's opening (price-to-beat) reference price,
  so the engine's distance-from-strike math is unchanged (Up wins when the
  close is at/above the open).

Environment variables (loaded by config.py from .env.local):
  POLYMARKET_PRIVATE_KEY      wallet private key that signs CLOB orders
  POLYMARKET_PROXY_ADDRESS    funder (deposit wallet) that holds the funds
  POLYMARKET_SIGNATURE_TYPE   0=EOA, 1/2=legacy proxies, 3=deposit wallet
  POLYMARKET_API_KEY/SECRET/PASSPHRASE  optional pre-derived L2 creds
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from typing import Optional

import httpx

import config

log = logging.getLogger("scalper")

WINDOW_S = 300          # 5 minutes
CHAIN_ID = 137          # Polygon mainnet

# Polymarket's crypto-price endpoint variant for the 5-minute series.
_PRICE_VARIANT = "five"

_SLUG_RE = re.compile(r"^([a-z0-9]+-updown-5m)-(\d+)$")


# ── Time / slug helpers (5-minute UTC boundaries) ────────────────────────────
def next_window_close() -> datetime:
    """UTC time of the next 5-minute boundary (window close)."""
    nxt = (int(time.time()) // WINDOW_S + 1) * WINDOW_S
    return datetime.fromtimestamp(nxt, tz=timezone.utc)


def slug_for(series: str, start_ts: int) -> str:
    """Build a Polymarket slug like btc-updown-5m-1783284900 for the window
    that OPENS at `start_ts` (unix, aligned to 300s)."""
    return f"{series}-{int(start_ts)}"


def parse_slug(slug: str) -> tuple[Optional[str], Optional[int]]:
    m = _SLUG_RE.match(slug or "")
    return (m.group(1), int(m.group(2))) if m else (None, None)


def _symbol_of_series(series: str) -> str:
    """crypto-price API symbol for a series slug: btc-updown-5m -> BTC."""
    return (series or "").split("-", 1)[0].upper()


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Small HTTP helper ─────────────────────────────────────────────────────────
async def _http_get_json(url: str, params: dict | None = None,
                         timeout: float = 15.0):
    async with httpx.AsyncClient(timeout=timeout) as c:
        r = await c.get(url, params=params or {},
                        headers={"User-Agent": "crypto15scalper/1.0"})
        r.raise_for_status()
        return r.json()


# ── Cents helpers ────────────────────────────────────────────────────────────
def _to_cents(v) -> Optional[int]:
    if v is None:
        return None
    try:
        c = int(round(float(v) * 100))
        return c if 0 < c < 100 else None
    except (TypeError, ValueError):
        return None


def _to_int(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def normalize_market(m: dict) -> dict:
    """Kept for interface compatibility — our market dicts are already built
    with integer-cent fields, so this is a no-op passthrough."""
    return m


def is_active(m: dict) -> bool:
    return m.get("status") == "active"


# ── Auth / CLOB client bootstrap ─────────────────────────────────────────────
_clob_client = None
_clob_lock = threading.Lock()
_funder_address: Optional[str] = None


def _get_clob_client():
    """Build (once) and return the authenticated ClobClient. L1 auth from the
    wallet private key; L2 API creds from env or derived on the fly."""
    global _clob_client
    if _clob_client is not None:
        return _clob_client
    with _clob_lock:
        if _clob_client is not None:
            return _clob_client
        if not config.POLYMARKET_PRIVATE_KEY:
            raise RuntimeError(
                "POLYMARKET_PRIVATE_KEY not set — cannot sign Polymarket "
                "orders. Add it to .env.local.")
        from py_clob_client_v2 import ClobClient
        from py_clob_client_v2.clob_types import ApiCreds

        kwargs: dict = {
            "key": config.POLYMARKET_PRIVATE_KEY,
            "chain_id": CHAIN_ID,
        }
        if config.POLYMARKET_PROXY_ADDRESS:
            kwargs["funder"] = config.POLYMARKET_PROXY_ADDRESS
            kwargs["signature_type"] = config.POLYMARKET_SIGNATURE_TYPE
        elif config.POLYMARKET_SIGNATURE_TYPE:
            kwargs["signature_type"] = config.POLYMARKET_SIGNATURE_TYPE

        client = ClobClient(config.POLYMARKET_HOST, **kwargs)
        if (config.POLYMARKET_API_KEY and config.POLYMARKET_API_SECRET
                and config.POLYMARKET_API_PASSPHRASE):
            creds = ApiCreds(
                api_key=config.POLYMARKET_API_KEY,
                api_secret=config.POLYMARKET_API_SECRET,
                api_passphrase=config.POLYMARKET_API_PASSPHRASE,
            )
        else:
            creds = client.create_or_derive_api_key()
        client.set_api_creds(creds)
        _clob_client = client
        log.info("Polymarket CLOB client ready (addr=%s, funder=%s, sig_type=%d)",
                 client.get_address(),
                 config.POLYMARKET_PROXY_ADDRESS or "EOA",
                 config.POLYMARKET_SIGNATURE_TYPE)
        return _clob_client


def get_wallet_address() -> Optional[str]:
    """Address that holds funds/positions (deposit wallet if configured)."""
    global _funder_address
    if _funder_address:
        return _funder_address
    if config.POLYMARKET_PROXY_ADDRESS:
        _funder_address = config.POLYMARKET_PROXY_ADDRESS
        return _funder_address
    try:
        _funder_address = _get_clob_client().get_address()
    except Exception:
        _funder_address = None
    return _funder_address


# ── Gamma metadata (token ids, condition id — static, cached forever) ────────
_META_CACHE: dict = {}


async def _fetch_meta(slug: str) -> Optional[dict]:
    meta = _META_CACHE.get(slug)
    if meta is not None:
        return meta
    try:
        rows = await _http_get_json(f"{config.POLYMARKET_GAMMA_HOST}/markets",
                                    {"slug": slug})
    except Exception as e:
        log.debug(f"gamma meta fetch failed for {slug}: {e}")
        return None
    if not rows:
        return None
    m = rows[0]
    try:
        outcomes = json.loads(m.get("outcomes") or "[]")
        token_ids = json.loads(m.get("clobTokenIds") or "[]")
    except (ValueError, TypeError):
        return None
    tok_up = tok_down = None
    for o, t in zip(outcomes, token_ids):
        if str(o).strip().lower() == "up":
            tok_up = t
        elif str(o).strip().lower() == "down":
            tok_down = t
    if not tok_up or not tok_down:
        return None
    meta = {
        "slug":         slug,
        "condition_id": m.get("conditionId"),
        "token_id_yes": tok_up,       # "Up"   == YES
        "token_id_no":  tok_down,     # "Down" == NO
        "neg_risk":     bool(m.get("negRisk")),
        "tick_size":    float(m.get("orderPriceMinTickSize") or 0.01),
        "min_size":     float(m.get("orderMinSize") or 5),
        "end_date":     m.get("endDate"),
        "title":        m.get("question"),
    }
    _META_CACHE[slug] = meta
    if len(_META_CACHE) > 256:
        for k in list(_META_CACHE)[:-256]:
            _META_CACHE.pop(k, None)
    return meta


async def _fetch_gamma_state(slug: str) -> Optional[dict]:
    """Dynamic gamma state (closed flag, acceptingOrders, outcome prices)."""
    try:
        rows = await _http_get_json(f"{config.POLYMARKET_GAMMA_HOST}/markets",
                                    {"slug": slug})
    except Exception:
        return None
    return rows[0] if rows else None


# ── Strike ("price to beat") discovery ───────────────────────────────────────
_STRIKE_CACHE: dict = {}


async def get_strike(series: str, start_ts: int) -> Optional[float]:
    """Opening reference price for the window — first Chainlink tick at/after
    the window start, from Polymarket's own crypto-price endpoint (the number
    the UI shows as 'Price to beat')."""
    slug = slug_for(series, start_ts)
    if slug in _STRIKE_CACHE:
        return _STRIKE_CACHE[slug]
    try:
        data = await _http_get_json(
            f"{config.POLYMARKET_SITE_HOST}/api/crypto/crypto-price",
            {"symbol": _symbol_of_series(series),
             "eventStartTime": _iso(start_ts), "variant": _PRICE_VARIANT},
            timeout=8.0)
        open_px = data.get("openPrice")
        if open_px:
            px = float(open_px)
            if px > 0:
                _STRIKE_CACHE[slug] = px
                if len(_STRIKE_CACHE) > 256:
                    for k in list(_STRIKE_CACHE)[:-256]:
                        _STRIKE_CACHE.pop(k, None)
                return px
    except Exception as e:
        log.debug(f"strike fetch failed for {slug}: {e}")
    return None


# ── Raw CLOB books ───────────────────────────────────────────────────────────
async def _fetch_book(token_id: str) -> Optional[dict]:
    try:
        return await _http_get_json(f"{config.POLYMARKET_HOST}/book",
                                    {"token_id": token_id}, timeout=8.0)
    except Exception:
        return None


def _best_levels(book: Optional[dict]):
    """(best_bid_cents, best_ask_cents) from a raw CLOB book."""
    if not book:
        return None, None

    def _best(levels, pick_max):
        px = None
        for lvl in levels or []:
            try:
                p = float(lvl.get("price"))
                s = float(lvl.get("size") or 0)
            except (TypeError, ValueError):
                continue
            if s <= 0:
                continue
            if px is None or (p > px if pick_max else p < px):
                px = p
        return px

    return (_to_cents(_best(book.get("bids"), True)),
            _to_cents(_best(book.get("asks"), False)))


# ── Market discovery ─────────────────────────────────────────────────────────
_MARKET_CACHE: dict = {}
_MARKET_CACHE_TTL_S = 2.0

# Only pay for books/strike/gamma-state once a window is close enough to the
# engine's TTE band to matter (saves ~2/3 of idle HTTP traffic).
_QUOTE_TTE_MINUTES = None  # resolved lazily from config.MAX_TTE_MINUTES


def _quote_window_minutes() -> float:
    global _QUOTE_TTE_MINUTES
    if _QUOTE_TTE_MINUTES is None:
        _QUOTE_TTE_MINUTES = float(getattr(config, "MAX_TTE_MINUTES", 1.5)) + 1.0
    return _QUOTE_TTE_MINUTES


async def build_market_dict(series: str, start_ts: int) -> Optional[dict]:
    """Assemble a market dict in the schema the engine expects: integer-cent
    quote fields, floor_strike, close_time, status, result."""
    slug = slug_for(series, start_ts)
    now = time.time()
    cached = _MARKET_CACHE.get(slug)
    if cached and now - cached[0] < _MARKET_CACHE_TTL_S:
        return cached[1]

    meta = await _fetch_meta(slug)
    if not meta:
        return None
    close_ts = start_ts + WINDOW_S
    tte_min = (close_ts - now) / 60.0
    expired = tte_min <= 0
    need_quotes = (not expired) and tte_min <= _quote_window_minutes()

    yes_bid = yes_ask = no_bid = no_ask = None
    strike = _STRIKE_CACHE.get(slug)
    gm = None
    if need_quotes or expired:
        book_task = asyncio.gather(_fetch_book(meta["token_id_yes"]),
                                   _fetch_book(meta["token_id_no"])) \
            if need_quotes else None
        strike_task = (asyncio.create_task(get_strike(series, start_ts))
                       if strike is None else None)
        gamma_task = asyncio.create_task(_fetch_gamma_state(slug))
        if book_task is not None:
            up_book, down_book = await book_task
            yes_bid, yes_ask = _best_levels(up_book)
            no_bid, no_ask = _best_levels(down_book)
            # Complete one side from the other via binary symmetry.
            if yes_ask is None and no_bid is not None:
                yes_ask = 100 - no_bid
            if no_ask is None and yes_bid is not None:
                no_ask = 100 - yes_bid
            if yes_bid is None and no_ask is not None:
                yes_bid = 100 - no_ask
            if no_bid is None and yes_ask is not None:
                no_bid = 100 - yes_ask
        if strike_task is not None:
            strike = await strike_task
        gm = await gamma_task

    closed = bool(gm.get("closed")) if gm else False
    accepting = bool(gm.get("acceptingOrders")) if gm else True
    status = "active" if (not closed and not expired and accepting) else "closed"

    result = ""
    if expired or closed:
        r = await get_result(slug)
        if r:
            result = r
            status = "settled"

    market = {
        "ticker":        slug,
        "event_ticker":  slug,
        "series_ticker": series,
        "title":         meta.get("title"),
        "status":        status,
        "result":        result,
        "close_time":    _iso(close_ts),
        "open_time":     _iso(start_ts),
        "floor_strike":  strike,
        "yes_bid":       yes_bid, "yes_ask": yes_ask,
        "no_bid":        no_bid,  "no_ask":  no_ask,
        # Polymarket-specific extras (harmless to the engine)
        "condition_id":  meta["condition_id"],
        "token_id_yes":  meta["token_id_yes"],
        "token_id_no":   meta["token_id_no"],
        "neg_risk":      meta["neg_risk"],
        "tick_size":     meta["tick_size"],
        "min_size":      meta["min_size"],
    }
    _MARKET_CACHE[slug] = (now, market)
    if len(_MARKET_CACHE) > 64:
        for k in list(_MARKET_CACHE)[:-64]:
            _MARKET_CACHE.pop(k, None)
    return market


async def fetch_active_markets(series: str) -> list[dict]:
    """Return the currently-active contracts for a 5-minute series: the
    in-progress window plus the upcoming one. Quote fields are only populated
    once the window is inside the engine's TTE band (books cost HTTP calls).
    Caller is responsible for TTE / price-band filtering, as before."""
    now = int(time.time())
    cur = now // WINDOW_S * WINDOW_S
    out: list[dict] = []
    for start in (cur, cur + WINDOW_S):
        try:
            m = await build_market_dict(series, start)
        except Exception:
            continue
        if m and is_active(m):
            out.append(m)
    return out


# Symbols probed at startup for live "<sym>-updown-5m" series. Superset of the
# config registry so newly-listed 5m series show up in the logs.
_DISCOVERY_SYMBOLS = ("btc", "eth", "sol", "xrp", "doge", "hype", "bnb",
                      "ada", "link", "ltc", "avax", "sui", "pepe", "shib",
                      "trx", "dot", "near", "zec")


async def discover_series(known: set[str]) -> tuple[list[str], list[str]]:
    """Probe the Gamma API for every live 5-minute Up/Down series (one query
    per candidate symbol against the current window's slug). Returns
    (live_known, new_unknown): registered series confirmed live, and live
    series the registry doesn't know about yet."""
    start = int(time.time()) // WINDOW_S * WINDOW_S
    live_known: list[str] = []
    new_unknown: list[str] = []

    async def _check(sym: str) -> None:
        series = f"{sym}-updown-5m"
        try:
            rows = await _http_get_json(
                f"{config.POLYMARKET_GAMMA_HOST}/markets",
                {"slug": slug_for(series, start)}, timeout=10.0)
        except Exception:
            return
        if rows:
            (live_known if series in known else new_unknown).append(series)

    await asyncio.gather(*(_check(s) for s in _DISCOVERY_SYMBOLS))
    return sorted(live_known), sorted(new_unknown)


async def fetch_market(ticker: str) -> Optional[dict]:
    series, start_ts = parse_slug(ticker)
    if series is None:
        return None
    try:
        return await build_market_dict(series, start_ts)
    except Exception:
        return None


def time_to_expiration_minutes(m: dict) -> Optional[float]:
    """Minutes until the contract's close_time. None if unknown."""
    close = m.get("close_time")
    if not close:
        return None
    try:
        close_dt = datetime.fromisoformat(close.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    return (close_dt - datetime.now(timezone.utc)).total_seconds() / 60.0


def close_dt_of(m: dict) -> Optional[datetime]:
    close = m.get("close_time")
    if not close:
        return None
    try:
        return datetime.fromisoformat(close.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


# ── Orderbook summary (engine schema preserved verbatim) ─────────────────────
def summarize_orderbook(raw: dict) -> dict:
    ob = raw.get("orderbook_fp") or raw.get("orderbook") or {}
    yes_book = ob.get("yes_dollars") or ob.get("yes") or []
    no_book = ob.get("no_dollars") or ob.get("no") or []

    yes_pairs = [(_to_cents(p), _to_int(c)) for p, c in yes_book]
    yes_pairs = [(p, c) for p, c in yes_pairs if c > 0 and p and 0 < p < 100]
    no_pairs = [(_to_cents(p), _to_int(c)) for p, c in no_book]
    no_pairs = [(p, c) for p, c in no_pairs if c > 0 and p and 0 < p < 100]

    yes_pairs.sort(key=lambda x: -x[0])
    no_pairs.sort(key=lambda x: -x[0])

    yes_top_bid_px = yes_pairs[0][0] if yes_pairs else None
    yes_top_bid_size = yes_pairs[0][1] if yes_pairs else 0
    no_top_bid_px = no_pairs[0][0] if no_pairs else None
    no_top_bid_size = no_pairs[0][1] if no_pairs else 0

    yes_top_ask_px = (100 - no_top_bid_px) if no_top_bid_px is not None else None
    yes_top_ask_size = no_top_bid_size
    no_top_ask_px = (100 - yes_top_bid_px) if yes_top_bid_px is not None else None
    no_top_ask_size = yes_top_bid_size

    yes_spread = ((yes_top_ask_px - yes_top_bid_px)
                  if (yes_top_ask_px is not None and yes_top_bid_px is not None) else None)
    no_spread = ((no_top_ask_px - no_top_bid_px)
                 if (no_top_ask_px is not None and no_top_bid_px is not None) else None)

    yes_top5_size = sum(c for _p, c in yes_pairs[:5])
    no_top5_size = sum(c for _p, c in no_pairs[:5])
    total_top5 = yes_top5_size + no_top5_size
    imbalance_yes = (yes_top5_size / total_top5) if total_top5 > 0 else 0.5

    return {
        "yes_top_bid_px": yes_top_bid_px, "yes_top_bid_size": yes_top_bid_size,
        "yes_top_ask_px": yes_top_ask_px, "yes_top_ask_size": yes_top_ask_size,
        "no_top_bid_px": no_top_bid_px, "no_top_bid_size": no_top_bid_size,
        "no_top_ask_px": no_top_ask_px, "no_top_ask_size": no_top_ask_size,
        "yes_spread": yes_spread, "no_spread": no_spread,
        "yes_top5_size": yes_top5_size, "no_top5_size": no_top5_size,
        "imbalance_yes": round(imbalance_yes, 3),
        "total_yes_depth": sum(c for _p, c in yes_pairs),
        "total_no_depth": sum(c for _p, c in no_pairs),
        "n_yes_levels": len(yes_pairs), "n_no_levels": len(no_pairs),
    }


async def fetch_orderbook(ticker: str) -> Optional[dict]:
    """Summarized orderbook for a market. Bids of the Up token map to the YES
    book, bids of the Down token to the NO book (asks derived via binary
    symmetry, matching how the engine was tuned)."""
    meta = await _fetch_meta(ticker)
    if not meta:
        return None
    up_book, down_book = await asyncio.gather(
        _fetch_book(meta["token_id_yes"]), _fetch_book(meta["token_id_no"]))
    if up_book is None and down_book is None:
        return None

    def _bids(book):
        rows = []
        for lvl in (book or {}).get("bids") or []:
            try:
                rows.append([f"{float(lvl['price']):.4f}",
                             f"{float(lvl.get('size') or 0):.2f}"])
            except (TypeError, ValueError, KeyError):
                continue
        return rows

    raw = {"orderbook_fp": {"yes_dollars": _bids(up_book),
                            "no_dollars": _bids(down_book)}}
    try:
        return summarize_orderbook(raw)
    except Exception:
        return None


# ── Settlement ───────────────────────────────────────────────────────────────
_RESULT_CACHE: dict = {}


async def get_result(slug: str) -> Optional[str]:
    """'yes' (Up won), 'no' (Down won), or None if not resolved yet."""
    if slug in _RESULT_CACHE:
        return _RESULT_CACHE[slug]
    series, start_ts = parse_slug(slug)
    if series is None:
        return None
    if time.time() < start_ts + WINDOW_S:
        return None   # window still open — never resolved early
    result: Optional[str] = None
    # 1) crypto-price completed report (fast; the source Polymarket resolves on)
    try:
        data = await _http_get_json(
            f"{config.POLYMARKET_SITE_HOST}/api/crypto/crypto-price",
            {"symbol": _symbol_of_series(series),
             "eventStartTime": _iso(start_ts), "variant": _PRICE_VARIANT},
            timeout=8.0)
        if data.get("completed") and data.get("openPrice") and \
                data.get("closePrice") is not None:
            result = ("yes" if float(data["closePrice"]) >= float(data["openPrice"])
                      else "no")
    except Exception:
        pass
    # 2) gamma authoritative resolution
    if result is None:
        gm = await _fetch_gamma_state(slug)
        if gm and gm.get("closed"):
            try:
                prices = json.loads(gm.get("outcomePrices") or "[]")
                outcomes = json.loads(gm.get("outcomes") or "[]")
                for o, p in zip(outcomes, prices):
                    if float(p) >= 0.99:
                        result = "yes" if str(o).strip().lower() == "up" else "no"
                        break
            except (ValueError, TypeError):
                pass
    if result is not None:
        _RESULT_CACHE[slug] = result
        if len(_RESULT_CACHE) > 256:
            for k in list(_RESULT_CACHE)[:-256]:
                _RESULT_CACHE.pop(k, None)
    return result


async def check_settlement(ticker: str) -> Optional[str]:
    """Return 'YES', 'NO', or None if not settled yet."""
    try:
        r = await get_result(ticker)
    except Exception:
        return None
    if r in ("yes", "no"):
        return r.upper()
    return None


# ── Account / positions ──────────────────────────────────────────────────────
# Local net-position tracker (Up minus Down tokens per slug). The Data API is
# indexer-backed and can lag our fills by seconds; the local tracker is updated
# synchronously on every fill so exit sizing never sees a stale zero.
_NET_POSITION: dict = {}


async def get_live_bankroll(retries: int = 2) -> Optional[float]:
    """Total account equity in USD (CLOB cash + open position value)."""
    last_err = None
    for attempt in range(retries + 1):
        try:
            def _bal_sync():
                from py_clob_client_v2.clob_types import (BalanceAllowanceParams,
                                                          AssetType)
                return _get_clob_client().get_balance_allowance(
                    BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
            res = await asyncio.to_thread(_bal_sync)
            usdc_micro = float((res or {}).get("balance") or 0)
            cash = usdc_micro / 1e6
            pf = 0.0
            addr = get_wallet_address()
            if addr:
                try:
                    rows = await _http_get_json(
                        f"{config.POLYMARKET_DATA_HOST}/positions",
                        {"user": addr, "sizeThreshold": 0.1}, timeout=10.0)
                    for p in rows or []:
                        try:
                            pf += float(p.get("currentValue") or 0)
                        except (TypeError, ValueError):
                            continue
                except Exception:
                    pass
            total = cash + pf
            return total if total > 0 else None
        except Exception as e:
            last_err = e
            if attempt < retries:
                await asyncio.sleep(1.0)
    if last_err is not None:
        log.warning(f"balance fetch failed: {last_err!r}")
    return None


async def _data_api_net(slug: str) -> Optional[int]:
    """Net Up-minus-Down tokens for one market per the Data API (None on
    failure)."""
    addr = get_wallet_address()
    if not addr:
        return None
    meta = await _fetch_meta(slug)
    if not meta:
        return None
    try:
        rows = await _http_get_json(
            f"{config.POLYMARKET_DATA_HOST}/positions",
            {"user": addr, "market": meta["condition_id"],
             "sizeThreshold": 0.1, "limit": 20}, timeout=10.0)
    except Exception:
        return None
    up = down = 0.0
    for p in rows or []:
        outcome = str(p.get("outcome") or "").strip().lower()
        try:
            size = float(p.get("size") or 0)
        except (TypeError, ValueError):
            continue
        if outcome == "up":
            up += size
        elif outcome == "down":
            down += size
    return round(up - down)


async def get_position_count(ticker: str) -> Optional[int]:
    """Absolute contracts held on a market (None on failure). Combines the
    Data API view (sees other bots on the same account) with the local fill
    tracker (immune to indexer lag on our own trades)."""
    data_net = await _data_api_net(ticker)
    local = _NET_POSITION.get(ticker)
    vals = [abs(v) for v in (data_net, local) if v is not None]
    if not vals:
        return None if data_net is None and local is None else 0
    return int(max(vals))


def _track_fill(slug: str, outcome: str, side: str, filled: float) -> None:
    """Update the local net tracker after a confirmed fill."""
    if filled <= 0:
        return
    delta = round(filled)
    if (outcome == "up" and side == "BUY") or (outcome == "down" and side == "SELL"):
        _NET_POSITION[slug] = _NET_POSITION.get(slug, 0) + delta
    else:
        _NET_POSITION[slug] = _NET_POSITION.get(slug, 0) - delta


# ── Orders ───────────────────────────────────────────────────────────────────
# Order registry: order_id -> {"slug","outcome","side","size","price_token",
#                              "last_seen_matched"}
_ORDER_REGISTRY: dict = {}

_TICKS = ("0.1", "0.01", "0.005", "0.0025", "0.001", "0.0001")


def _round_to_tick(price: float, tick: float) -> float:
    steps = max(1, round(price / tick))
    return min(1.0 - tick, max(tick, round(steps * tick, 4)))


def _submit_sync(meta: dict, token_id: str, side: str, price: float,
                 size: float, tif: str):
    """Create + post one CLOB order (runs in a worker thread)."""
    from py_clob_client_v2.clob_types import (OrderArgsV2, OrderType,
                                              PartialCreateOrderOptions)
    from py_clob_client_v2.order_builder.constants import BUY, SELL
    client = _get_clob_client()
    tick = meta.get("tick_size") or 0.01
    tick_str = next((t for t in _TICKS if abs(float(t) - tick) < 1e-9), None)
    args = OrderArgsV2(
        token_id=token_id,
        price=_round_to_tick(price, tick),
        size=float(size),
        side=BUY if side == "BUY" else SELL,
    )
    options = (PartialCreateOrderOptions(tick_size=tick_str,
                                         neg_risk=bool(meta.get("neg_risk")))
               if tick_str else None)
    signed = client.create_order(args, options)
    otype = (OrderType.FAK if (tif or "").lower() in
             ("immediate_or_cancel", "ioc", "fak") else OrderType.GTC)
    return client.post_order(signed, otype)


def _parse_fill(res: dict, side: str, price: float) -> tuple[float, float]:
    """(tokens_filled, avg_token_price) from a post_order response."""
    making = float(res.get("makingAmount") or 0)
    taking = float(res.get("takingAmount") or 0)
    if side == "BUY":
        filled = taking                      # tokens received
        avg = (making / taking) if taking > 0 else price
    else:
        filled = making                      # tokens sold
        avg = (taking / making) if making > 0 else price
    return filled, avg


async def place_ioc_order(ticker: str, side: str, price_cents: int, count: int,
                          action: str = "buy") -> dict:
    """Place an immediate-or-cancel (FAK) order.

    side   : "YES" (Up token) or "NO" (Down token) — the leg we are trading
    action : "buy" or "sell"
    price_cents is the price of THAT leg, exactly as before.
    Returns {filled, avg_price_cents, order_ids, raw[]}.
    """
    meta = await _fetch_meta(ticker)
    if not meta:
        raise RuntimeError(f"cannot resolve Polymarket market for {ticker}")
    outcome = "up" if side == "YES" else "down"
    token_id = meta["token_id_yes"] if side == "YES" else meta["token_id_no"]
    clob_side = "BUY" if action == "buy" else "SELL"
    price = price_cents / 100.0

    # The CLOB rejects orders below the market's minimum size. Skip cleanly on
    # entries (caller treats 0 filled as "no fill"); exits still attempt the
    # order so oversized-minimum edge cases surface in the logs.
    min_sz = float(meta.get("min_size") or 0)
    if action == "buy" and count < min_sz:
        log.info(f"[MIN-SIZE] {ticker} {side}: {count} < market min "
                 f"{min_sz:.0f} — skipping entry")
        return {"filled": 0, "avg_price_cents": price_cents,
                "order_ids": [], "raw": []}

    res = await asyncio.to_thread(_submit_sync, meta, token_id, clob_side,
                                  price, count, "fak")
    if not isinstance(res, dict):
        raise RuntimeError(f"Polymarket order failed: bad response {res!r}")
    if res.get("errorMsg") and not res.get("orderID"):
        raise RuntimeError(f"Polymarket order rejected: {res['errorMsg']}")

    filled, avg_tok = _parse_fill(res, clob_side, price)
    _track_fill(ticker, outcome, clob_side, filled)
    oid = res.get("orderID") or res.get("orderId")
    if oid:
        _ORDER_REGISTRY[oid] = {
            "slug": ticker, "outcome": outcome, "side": clob_side,
            "size": float(count), "price_token": price,
            "last_seen_matched": filled,
        }
        if len(_ORDER_REGISTRY) > 512:
            for k in list(_ORDER_REGISTRY)[:-512]:
                _ORDER_REGISTRY.pop(k, None)
    return {
        "filled": int(round(filled)),
        "avg_price_cents": round(avg_tok * 100) if filled > 0 else price_cents,
        "order_ids": [oid] if oid else [],
        "raw": [res],
    }


async def buy(ticker: str, side: str, price_cents: int, count: int,
              max_chunks: int = 6, chunk_size: int = 50) -> dict:
    """Chunked IOC buy. Walks up to `max_chunks` FAK orders at the same limit
    until `count` is filled or depth is exhausted. Returns aggregate fill."""
    filled = 0
    sum_px = 0.0
    order_ids: list = []
    for _ in range(max_chunks):
        remaining = count - filled
        if remaining <= 0:
            break
        this = min(chunk_size, remaining)
        try:
            res = await place_ioc_order(ticker, side, price_cents, this,
                                        action="buy")
        except Exception as e:
            log.warning(f"buy chunk failed ({ticker} {side}): {e}")
            break
        cf = res["filled"]
        order_ids.extend(res["order_ids"])
        if cf <= 0:
            break
        filled += cf
        sum_px += cf * res["avg_price_cents"]
    avg = round(sum_px / filled) if filled else price_cents
    return {"filled": filled, "avg_price_cents": avg, "order_ids": order_ids}


async def sell(ticker: str, side: str, price_cents: int, count: int,
               max_chunks: int = 6, chunk_size: int = 50) -> dict:
    """Chunked IOC sell to flatten a position (used for SL / TP exits)."""
    filled = 0
    sum_px = 0.0
    order_ids: list = []
    for _ in range(max_chunks):
        remaining = count - filled
        if remaining <= 0:
            break
        this = min(chunk_size, remaining)
        try:
            res = await place_ioc_order(ticker, side, price_cents, this,
                                        action="sell")
        except Exception as e:
            log.warning(f"sell chunk failed ({ticker} {side}): {e}")
            break
        cf = res["filled"]
        order_ids.extend(res["order_ids"])
        if cf <= 0:
            break
        filled += cf
        sum_px += cf * res["avg_price_cents"]
    avg = round(sum_px / filled) if filled else price_cents
    return {"filled": filled, "avg_price_cents": avg, "order_ids": order_ids}


async def place_resting_sell(ticker: str, side: str, price_cents: int,
                             count: int) -> Optional[str]:
    """Place a good-till-canceled limit SELL to close `count` of a `side`
    position at `price_cents`. Returns the order_id, or None on failure."""
    if count <= 0 or not (1 <= price_cents <= 99):
        return None
    meta = await _fetch_meta(ticker)
    if not meta:
        return None
    outcome = "up" if side == "YES" else "down"
    token_id = meta["token_id_yes"] if side == "YES" else meta["token_id_no"]
    price = price_cents / 100.0
    try:
        res = await asyncio.to_thread(_submit_sync, meta, token_id, "SELL",
                                      price, count, "gtc")
    except Exception as e:
        log.warning(f"resting sell failed ({ticker} {side}): {e}")
        return None
    if not isinstance(res, dict):
        return None
    oid = res.get("orderID") or res.get("orderId")
    if not oid:
        return None
    # Book any immediate (taker) fill so the local tracker stays honest.
    filled, _avg = _parse_fill(res, "SELL", price)
    _track_fill(ticker, outcome, "SELL", filled)
    _ORDER_REGISTRY[oid] = {
        "slug": ticker, "outcome": outcome, "side": "SELL",
        "size": float(count), "price_token": price,
        "last_seen_matched": filled,
    }
    return oid


# Order status enum: only these are no-longer-resting.
_ORDER_STATUS_DONE = ("canceled", "executed")


def order_fill_count(order: dict) -> int:
    """Contracts filled on an order. Canonical field is fill_count_fp (string)."""
    if not order:
        return 0
    for k in ("fill_count_fp", "fill_count", "filled_count"):
        v = order.get(k)
        if v is not None:
            try:
                return int(round(float(v)))
            except (TypeError, ValueError):
                continue
    return 0


def order_remaining_count(order: dict) -> Optional[int]:
    if not order:
        return None
    v = order.get("remaining_count_fp")
    if v is None:
        return None
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return None


def _map_order_status(raw_status: str) -> str:
    s = (raw_status or "").upper()
    if s in ("LIVE", "DELAYED", "UNMATCHED"):
        return "resting"
    if s in ("CANCELED", "CANCELLED"):
        return "canceled"
    return "executed"   # MATCHED / FILLED / anything terminal


async def order_status(order_id: str) -> Optional[dict]:
    """Fetch one order's current state in the legacy shape. None on error."""
    def _get_sync():
        return _get_clob_client().get_order(order_id)
    try:
        o = await asyncio.to_thread(_get_sync)
    except Exception:
        return None
    if not o:
        return None
    reg = _ORDER_REGISTRY.get(order_id) or {}
    try:
        matched = float(o.get("size_matched") or 0)
        original = float(o.get("original_size") or reg.get("size") or 0)
    except (TypeError, ValueError):
        matched, original = 0.0, 0.0

    # Track newly-observed fills on registered orders (e.g. the resting TP)
    # so the local net tracker never double-sells.
    prev = reg.get("last_seen_matched", 0.0) or 0.0
    if matched > prev and reg:
        _track_fill(reg["slug"], reg["outcome"], reg["side"], matched - prev)
        reg["last_seen_matched"] = matched

    return {
        "order_id":           order_id,
        "status":             _map_order_status(o.get("status")),
        "fill_count_fp":      f"{matched:.2f}",
        "remaining_count_fp": f"{max(0.0, original - matched):.2f}",
        "ticker":             reg.get("slug"),
    }


async def _cancel_order(order_id: str) -> dict:
    """Cancel one order. Returns {'_not_found': True} when the order is
    already gone (filled/cancelled) so callers treat it as success."""
    def _cancel_sync():
        from py_clob_client_v2.clob_types import OrderPayload
        return _get_clob_client().cancel_order(OrderPayload(orderID=order_id))
    try:
        res = await asyncio.to_thread(_cancel_sync)
    except Exception as e:
        msg = str(e).lower()
        if "not found" in msg or "404" in msg or "does not exist" in msg:
            return {"_not_found": True}
        raise
    if isinstance(res, dict):
        not_canceled = res.get("not_canceled") or {}
        if order_id in (not_canceled or {}):
            reason = str(not_canceled.get(order_id, "")).lower()
            if "match" in reason or "not found" in reason or "cancel" in reason:
                return {"_not_found": True}
    return res if isinstance(res, dict) else {}


async def cancel_order_confirmed(order_id: str) -> bool:
    """Cancel an order and CONFIRM it's no longer resting (not-found, terminal
    status, or remaining==0). Used before a market sell so a still-live resting
    order can't double-sell. Returns True only on positive evidence."""
    for _ in range(3):
        confirmed = False
        try:
            res = await _cancel_order(order_id)
            if isinstance(res, dict) and res.get("_not_found"):
                confirmed = True
        except Exception:
            pass
        try:
            st = await order_status(order_id)
            if st is not None:
                if ((st.get("status") or "").lower() in _ORDER_STATUS_DONE
                        or order_remaining_count(st) == 0):
                    confirmed = True
        except Exception:
            pass
        if confirmed:
            return True
        await asyncio.sleep(0.5)
    return False
