"""
chainvector.py — ChainVector market-intelligence client (sole signals provider).

Consolidates EVERY external signal used by the scalper behind one API
(https://chainvector.com/docs):

  • buy_fraction(coin)        — /orderflow/cvd: aggregated taker BUY fraction
                                over the trailing 1-minute buckets
                                (0.5 = balanced, >0.5 = net buying).
  • snapshot(coin)            — /signals/snapshot: one-call bot decision
                                snapshot — cross-venue momentum scorecard,
                                order-book imbalance, whale pressure,
                                liquidation cascade risk, OI-weighted funding
                                and the squeeze gauge, sampled at the same
                                instant. One request per asset per scan cycle
                                instead of six.
  • momentum(coin)            — momentum block of the snapshot (falls back to
                                GET /momentum when the block is unavailable):
                                −100..+100 aggregate, breadth, dispersion.
                                EV confirmation weight + strong-disagreement veto.
  • whale_pressure(coin)      — whale block of the snapshot: pressure_score
                                0..100 + direction. EV weight when aligned.
  • book_imbalance(coin)      — book block of the snapshot: depth-20 imbalance
                                in [-1,+1] + microprice tilt. Small EV weight.
  • cascade_risk(coin)        — cascade block of the snapshot (falls back to
                                /liquidations/cascade-risk): 0-100 + side.
                                Veto when a cascade would move price against us.
  • squeeze(coin)             — squeeze block of the snapshot: crowded side +
                                squeeze direction. Recorded / optional veto /
                                REQUIRED alignment in the `squeeze` strategy.
  • probability(coin, target, — /probability: P(price > target at horizon end)
        close_ts_ms)            from a six-estimator ensemble (Gaussian CDF,
                                5-state Markov, BS digital Φ(d₂), GBM MC,
                                Student-t MC, empirical bootstrap). Called per
                                candidate with target=strike and close_ts=the
                                contract's exact close time (no bucket
                                rounding) — on a 5-minute contract every call
                                is therefore a <=5m horizon. Weighted into the
                                probability blend (W_CV_PROB) and a veto when
                                the ensemble is strongly against our side
                                (CV_PROB_VETO_*).
  • touch_probability(...)    — /probability kind=touch: P(price touches the
                                strike before close) — a direct flip-risk read
                                for a deep-ITM binary. Recorded; optional veto.
  • risk_index(symbol)        — /risk-index: one 0-100 market-stress number
                                (cascade+squeeze+vol+funding+whales+book).
                                Global entry circuit breaker.
  • heatmap(coin)             — /liquidations/heatmap: estimated resting
                                liquidation clusters. Feeds the strike-relative
                                flip-probability composite (liq_heatmap.py).
  • stability(market_id)      — /predictions/stability (venue=polymarket):
                                YES-quote stability (0..100) + repricing
                                momentum (−100..+100) over 30s/1m/5m windows.
                                Used as a bid-price-stability entry gate.
  • edge(market_id)           — /predictions/edge (venue=polymarket, one
                                market at full MC precision): model_prob vs
                                the live quote (buy_edge/sell_edge net of the
                                spread). Entry REQUIREMENT in the `edge`
                                strategy; recorded signal otherwise.
  • volatility(coin, horizon) — /volatility: realized-vol battery + expected
                                move over the exact remaining TTE. Recorded.
  • regime(coin)              — /regime: market regime classifier (trending /
                                choppy / quiet / squeeze_setup / cascading +
                                confidence). Gate in the `regime` strategy;
                                recorded otherwise.
  • candles(...)              — /candles: 1m OHLCV (Markov second-opinion).

All methods are fail-open: any error / missing coverage returns None and the
caller treats the signal as unavailable (neutral). Results are cached per
symbol with per-endpoint TTLs so the 1-2s scan loop respects plan rate limits,
and a soft circuit-breaker backs off for 60s after repeated API errors.

Polymarket market ids: ChainVector's /predictions endpoints key markets by the
venue's own market id. For robustness `stability_any` / `edge_any` accept every
identifier we know for a contract (condition_id, slug) and remember which style
the API resolved, so subsequent calls go straight to the winning form.

Auth: set CHAINVECTOR_API_KEY in .env.local (key looks like cv_live_...).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

import httpx

import config


class ChainVectorClient:
    def __init__(self):
        self.api_key = config.CHAINVECTOR_API_KEY
        self.enabled = bool(config.CHAINVECTOR_ENABLED and self.api_key)
        self._lock = threading.Lock()
        # endpoint-name -> {cache_key: (fetched_at, value)}
        self._caches: dict[str, dict] = {}
        self._client = httpx.Client(
            timeout=12,
            headers=({"Authorization": f"Bearer {self.api_key}"}
                     if self.api_key else {}),
        )
        # Soft circuit-breaker: if the API errors repeatedly, back off.
        self._cooldown_until = 0.0
        # Which candidate market-id style resolved on /predictions/* last time
        # (index into the id list passed to *_any). None until first success.
        self._pred_id_style: Optional[int] = None

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    # ── Plumbing ──────────────────────────────────────────────────────────────
    def _get(self, path: str, params: dict) -> Optional[Any]:
        """One authenticated GET. Returns the envelope's `data` or None."""
        if not self.enabled or time.time() < self._cooldown_until:
            return None
        try:
            r = self._client.get(f"{config.CHAINVECTOR_BASE}{path}", params=params)
            if r.status_code == 429:
                retry = float(r.headers.get("Retry-After", 30))
                self._cooldown_until = time.time() + max(5.0, retry)
                return None
            if r.status_code in (400, 403, 404):
                return None  # bad param / plan / no coverage — fail open, no cooldown
            r.raise_for_status()
            payload = r.json()
        except Exception:
            self._cooldown_until = time.time() + 60.0
            return None
        if not payload.get("success"):
            return None
        return payload.get("data")

    def _cached(self, name: str, key, ttl_s: float, fetch) -> Optional[Any]:
        """Per-endpoint cache. `fetch` is a zero-arg callable hitting the API."""
        if not self.enabled:
            return None
        now = time.time()
        with self._lock:
            cache = self._caches.setdefault(name, {})
            hit = cache.get(key)
            if hit and (now - hit[0] < ttl_s):
                return hit[1]
        value = fetch()
        with self._lock:
            self._caches.setdefault(name, {})[key] = (now, value)
        return value

    # ── Derivatives order-flow confirmation (taker CVD) ──────────────────────
    def buy_fraction(self, coin: str) -> Optional[float]:
        """Fraction of recent cross-exchange taker volume that was BUYS, in
        [0,1]. Aggregates the trailing CV_FLOW_LOOKBACK_MIN one-minute CVD
        buckets. None when disabled/unavailable (caller treats as neutral)."""
        return self._cached("flow", coin, config.CV_FLOW_CACHE_TTL_S,
                            lambda: self._fetch_buy_fraction(coin))

    def _fetch_buy_fraction(self, coin: str) -> Optional[float]:
        rows = self._get("/orderflow/cvd", {
            "symbol": coin, "interval": "1m",
        })
        if not rows:
            return None
        buy = sell = 0.0
        # Rows are newest-first; take the trailing N buckets.
        for row in rows[:config.CV_FLOW_LOOKBACK_MIN]:
            try:
                buy += float(row.get("buy_usd") or 0)
                sell += float(row.get("sell_usd") or 0)
            except (TypeError, ValueError):
                continue
        total = buy + sell
        if total <= 0:
            return None
        return buy / total

    # ── One-call decision snapshot (momentum/book/whale/cascade/funding/squeeze)
    def snapshot(self, coin: str) -> Optional[dict]:
        """Raw /signals/snapshot data for `coin`. Components degrade
        independently (a temporarily unavailable block is None). Cached
        CV_SNAPSHOT_CACHE_TTL_S so one scan cycle costs at most one call
        per asset."""
        return self._cached("snapshot", coin, config.CV_SNAPSHOT_CACHE_TTL_S,
                            lambda: self._get("/signals/snapshot",
                                              {"symbol": coin}))

    # ── Futures momentum scorecard ────────────────────────────────────────────
    def momentum(self, coin: str) -> Optional[dict]:
        """Cross-venue momentum snapshot: {aggregate_score, breadth_up,
        score_dispersion, sigma_1m_bps}. aggregate_score is −100 (falling
        hard) .. +100 (rising hard), vol-normalized. Served from the
        /signals/snapshot momentum block when available (no extra API call);
        falls back to GET /momentum. None if unavailable."""
        snap = self.snapshot(coin)
        if isinstance(snap, dict):
            mom = snap.get("momentum")
            parsed = self._parse_momentum(mom, snap.get("sigma_1m_bps"))
            if parsed is not None:
                return parsed
        return self._cached("momentum", coin, config.CV_MOMENTUM_CACHE_TTL_S,
                            lambda: self._fetch_momentum(coin))

    def _fetch_momentum(self, coin: str) -> Optional[dict]:
        data = self._get("/momentum", {"symbol": coin, "type": "perp"})
        if not isinstance(data, dict):
            return None
        return self._parse_momentum(data, data.get("sigma_1m_bps"))

    @staticmethod
    def _parse_momentum(data, sigma_1m_bps=None) -> Optional[dict]:
        if not isinstance(data, dict) or data.get("aggregate_score") is None:
            return None
        try:
            return {
                "aggregate_score": float(data.get("aggregate_score")),
                "breadth_up": (float(data["breadth_up"])
                               if data.get("breadth_up") is not None else None),
                "score_dispersion": (float(data["score_dispersion"])
                                     if data.get("score_dispersion") is not None else None),
                "sigma_1m_bps": (float(sigma_1m_bps)
                                 if sigma_1m_bps is not None else None),
            }
        except (TypeError, ValueError, KeyError):
            return None

    # ── Whale pressure / book imbalance / cascade / squeeze (snapshot blocks) ─
    def whale_pressure(self, coin: str) -> Optional[dict]:
        """Whale block of the snapshot: {pressure_score (0..100), direction
        ('buying'|'selling'), net_1m_usd}. None if unavailable."""
        snap = self.snapshot(coin)
        wp = snap.get("whale_pressure") if isinstance(snap, dict) else None
        if not isinstance(wp, dict) or wp.get("pressure_score") is None:
            return None
        try:
            net_1m = None
            windows = wp.get("windows") or {}
            if isinstance(windows.get("1m"), dict):
                net_1m = windows["1m"].get("net_usd")
            return {"pressure_score": float(wp["pressure_score"]),
                    "direction": wp.get("direction"),
                    "net_1m_usd": net_1m}
        except (TypeError, ValueError):
            return None

    def book_imbalance(self, coin: str) -> Optional[dict]:
        """Book block of the snapshot: {imbalance_d20 (−1..+1),
        microprice_tilt_bps}. + = bid-heavy across venues."""
        snap = self.snapshot(coin)
        book = snap.get("book") if isinstance(snap, dict) else None
        if not isinstance(book, dict):
            return None
        imb = book.get("imbalance") or {}
        d20 = imb.get("d20") if isinstance(imb, dict) else None
        if d20 is None:
            return None
        try:
            return {"imbalance_d20": float(d20),
                    "microprice_tilt_bps": book.get("microprice_tilt_bps")}
        except (TypeError, ValueError):
            return None

    def cascade_risk(self, coin: str) -> Optional[dict]:
        """Liquidation cascade-risk composite (0-100 + side). Served from the
        snapshot when available; falls back to /liquidations/cascade-risk."""
        snap = self.snapshot(coin)
        cr = snap.get("cascade_risk") if isinstance(snap, dict) else None
        if isinstance(cr, dict) and cr.get("risk_score") is not None:
            return cr
        return self._cached("cascade", coin, config.CV_CASCADE_CACHE_TTL_S,
                            lambda: self._get("/liquidations/cascade-risk",
                                              {"symbol": coin}))

    def squeeze(self, coin: str) -> Optional[dict]:
        """Funding-squeeze gauge from the snapshot: {aggregate_score,
        crowded_side, squeeze_direction}. None if unavailable."""
        snap = self.snapshot(coin)
        sq = snap.get("squeeze") if isinstance(snap, dict) else None
        if not isinstance(sq, dict) or sq.get("aggregate_score") is None:
            return None
        return sq

    def funding(self, coin: str) -> Optional[dict]:
        """OI-weighted funding composite from the snapshot (recorded signal)."""
        snap = self.snapshot(coin)
        f = snap.get("funding") if isinstance(snap, dict) else None
        return f if isinstance(f, dict) else None

    # ── Risk index (global stress circuit breaker) ────────────────────────────
    def risk_index(self, coin: str) -> Optional[dict]:
        """ChainVector Risk Index for one asset: {index (0-100), label,
        components}. <25 calm · 25-45 normal · 45-65 elevated · 65-80 high ·
        80+ extreme. Cached CV_RISK_CACHE_TTL_S."""
        return self._cached("risk", coin, config.CV_RISK_CACHE_TTL_S,
                            lambda: self._fetch_risk_index(coin))

    def _fetch_risk_index(self, coin: str) -> Optional[dict]:
        data = self._get("/risk-index", {"symbol": coin})
        if not isinstance(data, dict):
            return None
        assets = data.get("assets") or []
        for a in assets:
            if isinstance(a, dict) and (a.get("symbol") or "").upper() == coin.upper():
                return a
        return assets[0] if assets and isinstance(assets[0], dict) else None

    # ── Probability engine (terminal P(above) ensemble) ──────────────────────
    _PROB_ESTIMATORS = ("gaussian", "markov", "bs_d2", "mc_gbm",
                        "mc_student_t", "bootstrap")

    def probability(self, coin: str, target: float,
                    close_ts_ms: Optional[int] = None,
                    horizon_min: Optional[float] = None) -> Optional[dict]:
        """Terminal probability P(price > target at horizon end) from the
        six-estimator ensemble. Pass close_ts_ms (Unix ms of the contract's
        close_time) for an exact TTE — the engine computes the precise horizon,
        no bucket rounding; horizon_min is the fallback. Returns
        {ensemble, gaussian, markov, bs_d2, mc_gbm, mc_student_t, bootstrap,
        sigma_horizon, spot} or None. Cache key is (coin, target, close_ts) —
        stable per contract — refreshed every CV_PROB_CACHE_TTL_S."""
        key = (coin, round(float(target), 8), int(close_ts_ms or 0))
        return self._cached(
            "probability", key, config.CV_PROB_CACHE_TTL_S,
            lambda: self._fetch_probability(coin, target, close_ts_ms, horizon_min))

    def _fetch_probability(self, coin: str, target: float,
                           close_ts_ms: Optional[int],
                           horizon_min: Optional[float]) -> Optional[dict]:
        params: dict = {"symbol": f"{coin}-USDT", "target": float(target),
                        "kind": "terminal"}
        if close_ts_ms:
            params["close_ts"] = int(close_ts_ms)
        elif horizon_min is not None and horizon_min > 0:
            params["horizon"] = f"{max(0.5, horizon_min):g}m"
        data = self._get("/probability", params)
        if not isinstance(data, dict) or data.get("ensemble") is None:
            return None
        try:
            out = {"ensemble": float(data["ensemble"])}
        except (TypeError, ValueError):
            return None
        for k in self._PROB_ESTIMATORS:
            try:
                out[k] = float(data[k]) if data.get(k) is not None else None
            except (TypeError, ValueError):
                out[k] = None
        inputs = data.get("inputs") or {}
        out["sigma_horizon"] = inputs.get("sigma_horizon")
        return out

    def touch_probability(self, coin: str, target: float,
                          close_ts_ms: Optional[int] = None,
                          horizon_min: Optional[float] = None) -> Optional[float]:
        """P(price TOUCHES `target` before the horizon end) — reflection-
        principle closed form + empirical high/low scan. For a deep-ITM binary
        this is the direct 'could the strike get tagged?' flip-risk number.
        Cached like probability()."""
        key = (coin, round(float(target), 8), int(close_ts_ms or 0))
        return self._cached(
            "touch", key, config.CV_PROB_CACHE_TTL_S,
            lambda: self._fetch_touch(coin, target, close_ts_ms, horizon_min))

    def _fetch_touch(self, coin: str, target: float,
                     close_ts_ms: Optional[int],
                     horizon_min: Optional[float]) -> Optional[float]:
        params: dict = {"symbol": f"{coin}-USDT", "target": float(target),
                        "kind": "touch"}
        if close_ts_ms:
            params["close_ts"] = int(close_ts_ms)
        elif horizon_min is not None and horizon_min > 0:
            params["horizon"] = f"{max(0.5, horizon_min):g}m"
        data = self._get("/probability", params)
        if not isinstance(data, dict) or data.get("ensemble") is None:
            return None
        try:
            return float(data["ensemble"])
        except (TypeError, ValueError):
            return None

    @staticmethod
    def prob_side(prob: Optional[dict], direction: str) -> Optional[float]:
        """P(our side wins) from a probability() result: the ensemble P(above)
        for UP contracts, its complement for DOWN. None if unavailable."""
        if not prob or prob.get("ensemble") is None:
            return None
        p = float(prob["ensemble"])
        return p if direction == "UP" else (1.0 - p)

    # ── Liquidation heatmap (feeds the flip-probability composite) ───────────
    def heatmap(self, coin: str) -> Optional[dict]:
        """Raw /liquidations/heatmap data (spot + bins of long/short resting
        liquidation USD). Slow-moving; cached CV_HEATMAP_CACHE_TTL_S."""
        return self._cached(
            "heatmap", coin, config.CV_HEATMAP_CACHE_TTL_S,
            lambda: self._get("/liquidations/heatmap",
                              {"symbol": coin, "window": "4h"}))

    # ── Polymarket prediction-market signals ─────────────────────────────────
    def stability(self, market_id: str) -> Optional[dict]:
        """Quote stability & momentum for one Polymarket market. Returns the
        raw per-window dict, e.g. {"30s": {...}, "1m": {...}, "5m": {...}}
        where each window has stability_score (0..100, 100 = frozen tight
        quote), momentum_score (−100..+100 signed YES-mid repricing speed),
        churn, consistency, avg_spread. None if the market has no live quotes."""
        return self._cached(
            "stability", market_id, config.CV_STAB_CACHE_TTL_S,
            lambda: self._get("/predictions/stability",
                              {"venue": "polymarket", "market_id": market_id}))

    def stability_any(self, market_ids: list) -> Optional[dict]:
        """stability() across every identifier we know for the contract
        (condition_id, slug, ...). Remembers which style resolved so later
        calls try the winning form first."""
        return self._try_ids(self.stability, market_ids)

    def edge(self, market_id: str) -> Optional[dict]:
        """Model-vs-market edge for one Polymarket market at full MC precision:
        {model_prob, market_prob, yes_bid, yes_ask, edge, buy_edge, sell_edge,
        minutes_to_close}. Entry requirement in the `edge` strategy; recorded
        signal otherwise. None if unavailable."""
        return self._cached("edge", market_id, config.CV_EDGE_CACHE_TTL_S,
                            lambda: self._fetch_edge(market_id))

    def edge_any(self, market_ids: list) -> Optional[dict]:
        """edge() across every identifier we know for the contract."""
        return self._try_ids(self.edge, market_ids)

    def _try_ids(self, fn, market_ids: list) -> Optional[dict]:
        ids = [str(m) for m in (market_ids or []) if m]
        if not ids:
            return None
        order = list(range(len(ids)))
        if self._pred_id_style is not None and self._pred_id_style < len(ids):
            order.insert(0, order.pop(self._pred_id_style))
        for idx in order:
            out = fn(ids[idx])
            if out is not None:
                self._pred_id_style = idx
                return out
        return None

    def _fetch_edge(self, market_id: str) -> Optional[dict]:
        data = self._get("/predictions/edge",
                         {"venue": "polymarket", "market_id": market_id})
        if isinstance(data, list):
            data = data[0] if data else None
        return data if isinstance(data, dict) else None

    def prediction_markets(self, series: str) -> Optional[list]:
        """Market metadata for a Polymarket series (discovery / research)."""
        return self._cached(
            "pred_markets", series, 60.0,
            lambda: self._get("/predictions/markets",
                              {"venue": "polymarket", "series": series}))

    def prediction_quotes(self, market_id: str, limit: int = 50) -> Optional[list]:
        """Recent YES top-of-book history for one Polymarket market."""
        return self._cached(
            "pred_quotes", (market_id, limit), 10.0,
            lambda: self._get("/predictions/quotes",
                              {"venue": "polymarket", "market_id": market_id,
                               "limit": limit}))

    def prediction_trades(self, series: str, limit: int = 100) -> Optional[list]:
        """Recent taker tape across a Polymarket series (order-flow research)."""
        return self._cached(
            "pred_trades", (series, limit), 15.0,
            lambda: self._get("/predictions/trades",
                              {"venue": "polymarket", "series": series,
                               "limit": limit}))

    def prediction_results(self, series: str, limit: int = 200) -> Optional[list]:
        """Settled outcomes for a series — calibration ground truth."""
        return self._cached(
            "pred_results", (series, limit), 300.0,
            lambda: self._get("/predictions/results",
                              {"venue": "polymarket", "series": series,
                               "limit": limit}))

    # ── Recorded context signals ──────────────────────────────────────────────
    def volatility(self, coin: str, horizon_min: Optional[float] = None) -> Optional[dict]:
        """Realized-vol battery + expected move over `horizon_min` minutes
        (rounded to 0.5m for cache friendliness). Recorded signal."""
        hz = None
        if horizon_min is not None and horizon_min > 0:
            # Round to 0.5m for cache friendliness; a 5m contract's remaining
            # TTE keeps this at 5m or (almost always) well below.
            hz = f"{max(0.5, round(horizon_min * 2) / 2.0):g}m"
        params = {"symbol": f"{coin}-USDT", "window": "2h", "percentile": "true"}
        if hz:
            params["horizon"] = hz
        return self._cached("volatility", (coin, hz), config.CV_VOL_CACHE_TTL_S,
                            lambda: self._get("/volatility", params))

    def regime(self, coin: str) -> Optional[dict]:
        """Market regime classifier read (trending/choppy/quiet/squeeze_setup/
        cascading + direction + confidence). Gate in the `regime` strategy;
        recorded signal otherwise."""
        return self._cached("regime", coin, config.CV_REGIME_CACHE_TTL_S,
                            lambda: self._get("/regime", {"symbol": coin}))

    def candles(self, coin: str, interval: str = "1m",
                lookback_min: int = 240) -> Optional[list]:
        """1m OHLCV closes (oldest-first floats) for the Markov second-opinion.
        Uses the binance spot feed as the bar source."""
        rows = self._get("/candles", {
            "exchange": "binance", "symbol": f"{coin}-USDT",
            "interval": interval, "limit": min(lookback_min, 10000),
        })
        if not rows:
            return None
        closes = []
        for row in rows:
            try:
                closes.append(float(row["close"]))
            except (KeyError, TypeError, ValueError):
                continue
        closes.reverse()  # API returns newest-first
        return closes or None

    # ── Score helpers ─────────────────────────────────────────────────────────
    @staticmethod
    def direction_score(buy_fraction: Optional[float], direction: str) -> Optional[float]:
        """Convert a raw taker buy fraction into a directional confirmation in
        [0,1]: UP wants buying, DOWN wants selling."""
        if buy_fraction is None:
            return None
        return buy_fraction if direction == "UP" else (1.0 - buy_fraction)

    @staticmethod
    def momentum_signed(mom: Optional[dict], direction: str) -> Optional[float]:
        """Signed momentum agreement in [−100, +100]: positive = the
        cross-venue futures momentum agrees with our contract direction."""
        if not mom or mom.get("aggregate_score") is None:
            return None
        s = float(mom["aggregate_score"])
        return s if direction == "UP" else -s

    @staticmethod
    def momentum_score(mom: Optional[dict], direction: str) -> Optional[float]:
        """Directional momentum confirmation mapped to [0,1] for the
        probability blend: 0.5 = neutral, 1.0 = strongly agreeing."""
        signed = ChainVectorClient.momentum_signed(mom, direction)
        if signed is None:
            return None
        return max(0.0, min(1.0, 0.5 + signed / 200.0))

    @staticmethod
    def whale_signed(wp: Optional[dict], direction: str) -> Optional[float]:
        """Signed whale-pressure agreement in [−100, +100]: positive = large
        takers are aggressing toward our contract direction."""
        if not wp or wp.get("pressure_score") is None:
            return None
        try:
            score = float(wp["pressure_score"])
        except (TypeError, ValueError):
            return None
        d = (wp.get("direction") or "").lower()
        if d not in ("buying", "selling"):
            return None
        toward_up = score if d == "buying" else -score
        return toward_up if direction == "UP" else -toward_up

    @staticmethod
    def whale_score(wp: Optional[dict], direction: str) -> Optional[float]:
        """Whale-pressure agreement mapped to [0,1] (0.5 = neutral)."""
        signed = ChainVectorClient.whale_signed(wp, direction)
        if signed is None:
            return None
        return max(0.0, min(1.0, 0.5 + signed / 200.0))

    @staticmethod
    def book_score(book: Optional[dict], direction: str) -> Optional[float]:
        """Cross-venue depth-20 imbalance agreement mapped to [0,1]
        (0.5 = neutral). Imbalance is [−1,+1], + = bid-heavy (UP-supportive)."""
        if not book or book.get("imbalance_d20") is None:
            return None
        try:
            imb = float(book["imbalance_d20"])
        except (TypeError, ValueError):
            return None
        signed = imb if direction == "UP" else -imb
        return max(0.0, min(1.0, 0.5 + signed / 2.0))
