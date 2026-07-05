"""
futures.py — Live futures PRICE ORACLE for the scalper (execution-critical).

This module is the live price reference only — every derived market signal
(order flow, momentum scorecards, heatmaps, prediction-market stability, vol,
regime) comes from ChainVector (see chainvector.py). The oracle stays on
Hyperliquid's free public `info` endpoint because:
  • it exposes mark price, oracle (index) price, funding, mid and an L2 book
    for every tracked asset in one consistent schema with no auth, and
  • the tracker polls ~1/s for sub-minute momentum/realized-vol microstructure,
    a cadence no metered signals API should be asked to sustain.
The provider is abstracted so a different price source can be slotted in.

Two things are provided:
  • FuturesClient — point reads of mark/index/funding/best-bid-ask per coin.
  • PriceTracker  — background thread polling all mids ~1/s, keeping a rolling
    buffer per coin so 15s/30s/60s/120s momentum can be computed at decision time.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import httpx


HL_INFO_URL = "https://api.hyperliquid.xyz/info"


@dataclass
class FuturesQuote:
    coin: str
    mark: float          # perp mark price
    index: float         # oracle / index price (settlement-style reference)
    mid: float           # mid price
    best_bid: float
    best_ask: float
    funding: float       # current funding rate (per hour, fractional)
    ts: float


# ── Background price tracker (for momentum) ──────────────────────────────────
class PriceTracker:
    """Polls Hyperliquid `allMids` on a background thread and keeps a rolling
    (timestamp, price) buffer per coin. Thread-safe reads via `trend()`."""

    def __init__(self, coins: list[str], poll_interval_s: float = 1.0,
                 buffer_seconds: float = 180.0):
        self.coins = list(coins)
        self.poll_interval_s = poll_interval_s
        self.buffer_seconds = buffer_seconds
        self._buffers: dict[str, deque] = {c: deque(maxlen=4000) for c in self.coins}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_poll_ok = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="price-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        with httpx.Client(timeout=10) as client:
            while not self._stop.is_set():
                try:
                    r = client.post(HL_INFO_URL, json={"type": "allMids"})
                    r.raise_for_status()
                    mids = r.json()
                    now = time.time()
                    with self._lock:
                        for c in self.coins:
                            v = mids.get(c)
                            if v is None:
                                continue
                            try:
                                px = float(v)
                            except (TypeError, ValueError):
                                continue
                            buf = self._buffers[c]
                            buf.append((now, px))
                            # Drop entries older than buffer window
                            cutoff = now - self.buffer_seconds
                            while buf and buf[0][0] < cutoff:
                                buf.popleft()
                    self._last_poll_ok = now
                except Exception:
                    pass
                self._stop.wait(self.poll_interval_s)

    def is_healthy(self, max_staleness_s: float = 15.0) -> bool:
        return (time.time() - self._last_poll_ok) <= max_staleness_s

    def latest(self, coin: str) -> Optional[float]:
        with self._lock:
            buf = self._buffers.get(coin)
            return buf[-1][1] if buf else None

    def price_at_lookback(self, coin: str, seconds_ago: float) -> Optional[float]:
        """Most recent price at or before `seconds_ago`."""
        target = time.time() - seconds_ago
        with self._lock:
            buf = self._buffers.get(coin)
            if not buf:
                return None
            best = None
            for ts, px in buf:
                if ts <= target:
                    best = px
                else:
                    break
            if best is None:
                best = buf[0][1]
            return best

    def trend(self, coin: str, seconds_ago: float) -> Optional[float]:
        """Fractional return over the last `seconds_ago` (e.g. 0.0008 = +0.08%)."""
        latest = self.latest(coin)
        past = self.price_at_lookback(coin, seconds_ago)
        if latest is None or past is None or past == 0:
            return None
        return (latest - past) / past

    def realized_vol(self, coin: str, window_s: float = 120.0) -> Optional[float]:
        """Std-dev of per-sample log returns over `window_s` (fractional). Used
        as a microstructure volatility estimate for the volatility penalty."""
        import math
        cutoff = time.time() - window_s
        with self._lock:
            buf = self._buffers.get(coin)
            if not buf or len(buf) < 3:
                return None
            pts = [(ts, px) for ts, px in buf if ts >= cutoff and px > 0]
        if len(pts) < 3:
            return None
        rets = []
        for i in range(1, len(pts)):
            p0, p1 = pts[i - 1][1], pts[i][1]
            if p0 > 0 and p1 > 0:
                rets.append(math.log(p1 / p0))
        if len(rets) < 2:
            return None
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        return math.sqrt(var)


# ── Point-read client ────────────────────────────────────────────────────────
class FuturesClient:
    """Fetches per-coin mark/index/funding/best-bid-ask from Hyperliquid.

    Asset contexts are cached for a few seconds (they update every block); the
    L2 book is fetched on demand for best bid/ask."""

    def __init__(self, cache_ttl_s: float = 3.0):
        self.cache_ttl_s = cache_ttl_s
        self._ctx_cache: dict = {"ts": 0.0, "by_coin": {}}
        self._client = httpx.Client(timeout=10)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def _refresh_ctxs(self, force: bool = False) -> dict:
        now = time.time()
        if not force and (now - self._ctx_cache["ts"] < self.cache_ttl_s) and self._ctx_cache["by_coin"]:
            return self._ctx_cache["by_coin"]
        r = self._client.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs"})
        r.raise_for_status()
        meta, ctxs = r.json()
        universe = meta["universe"]
        by_coin: dict[str, dict] = {}
        for i, u in enumerate(universe):
            if i < len(ctxs):
                by_coin[u["name"]] = ctxs[i]
        self._ctx_cache = {"ts": now, "by_coin": by_coin}
        return by_coin

    def best_bid_ask(self, coin: str) -> tuple[Optional[float], Optional[float]]:
        try:
            r = self._client.post(HL_INFO_URL, json={"type": "l2Book", "coin": coin})
            r.raise_for_status()
            levels = r.json().get("levels") or []
            if len(levels) < 2:
                return None, None
            bid = float(levels[0][0]["px"]) if levels[0] else None
            ask = float(levels[1][0]["px"]) if levels[1] else None
            return bid, ask
        except Exception:
            return None, None

    def quote(self, coin: str, with_book: bool = True) -> Optional[FuturesQuote]:
        try:
            ctx = self._refresh_ctxs().get(coin)
            if not ctx:
                return None
            mark = float(ctx.get("markPx") or 0)
            index = float(ctx.get("oraclePx") or 0)
            mid = float(ctx.get("midPx") or mark or index)
            funding = float(ctx.get("funding") or 0)
            if with_book:
                bid, ask = self.best_bid_ask(coin)
            else:
                bid = ask = None
            if bid is None:
                bid = mid
            if ask is None:
                ask = mid
            return FuturesQuote(coin=coin, mark=mark, index=index, mid=mid,
                                best_bid=bid, best_ask=ask, funding=funding,
                                ts=time.time())
        except Exception:
            return None
