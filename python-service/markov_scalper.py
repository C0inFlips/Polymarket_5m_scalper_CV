"""
markov_scalper.py — momentum-aware Markov second-opinion for the scalper.

Builds a per-asset empirical Markov transition matrix from recent 1-minute
candles (ChainVector GET /api/v1/candles), then forward-propagates the current
momentum state over the contract's remaining minutes to estimate P(underlying
ends on the UP side of the strike). Asset-agnostic via z-score state binning:
states are standardized by each asset's own 1-min return distribution, so one
model structure fits BTC and HYPE alike.

A background thread refreshes the matrices every REFRESH_S seconds (network I/O
is kept OUT of the hot scoring path). score_candidate reads the cached model and
supplies the live current-state return.

This module is import-safe and inert until `start(coins, cv_client=...)` is
called. Disabled by default (config.MARKOV_ENABLED / MARKOV_VETO_ENABLED).
"""
from __future__ import annotations

import math
import threading
from typing import Optional

NUM_STATES = 9
# Standardized (z-score) bin edges -> 9 states, symmetric around 0.
Z_BOUNDS = [-2.0, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 2.0]
# Representative z per state (used only as a fallback for empty bins).
Z_MID = [-2.75, -1.625, -1.0, -0.5, 0.0, 0.5, 1.0, 1.625, 2.75]


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _state_of_z(z: float) -> int:
    for i, b in enumerate(Z_BOUNDS):
        if z < b:
            return i
    return NUM_STATES - 1


def build_model(closes: list) -> Optional[dict]:
    """Build an empirical transition model from 1-min closes (oldest first).
    Returns dict(P, sr, sv, mu, sd, n) with sr/sv/mu/sd in PERCENT, or None."""
    if not closes or len(closes) < 30:
        return None
    rets = []
    for i in range(1, len(closes)):
        p0, p1 = closes[i - 1], closes[i]
        if p0 > 0 and p1 > 0:
            rets.append((p1 - p0) / p0 * 100.0)   # percent
    if len(rets) < 30:
        return None
    mu = sum(rets) / len(rets)
    var = sum((r - mu) ** 2 for r in rets) / max(1, len(rets) - 1)
    sd = math.sqrt(var) if var > 0 else 0.0
    if sd <= 0:
        return None

    states = [_state_of_z((r - mu) / sd) for r in rets]
    buckets = [[] for _ in range(NUM_STATES)]
    for r, s in zip(rets, states):
        buckets[s].append(r)
    sr = [0.0] * NUM_STATES
    sv = [0.0] * NUM_STATES
    for i in range(NUM_STATES):
        b = buckets[i]
        if b:
            m = sum(b) / len(b)
            sr[i] = m
            if len(b) > 1:
                v = sum((x - m) ** 2 for x in b) / (len(b) - 1)
                sv[i] = math.sqrt(max(0.0, v))
            else:
                sv[i] = sd
        else:
            sr[i] = mu + sd * Z_MID[i]
            sv[i] = sd

    counts = [[0.0] * NUM_STATES for _ in range(NUM_STATES)]
    for i in range(len(states) - 1):
        counts[states[i]][states[i + 1]] += 1.0
    P = []
    for row in counts:
        tot = sum(row)
        P.append([v / tot for v in row] if tot > 0 else [1.0 / NUM_STATES] * NUM_STATES)
    return {"P": P, "sr": sr, "sv": sv, "mu": mu, "sd": sd, "n": len(rets)}


def p_yes_up(model: dict, current_ret_pct: float, up_dist_pct: float,
             minutes_left: float) -> Optional[float]:
    """P(underlying ends on the UP side of the strike) from the momentum model.

    current_ret_pct : most recent ~1-min return (percent) -> current state.
    up_dist_pct     : signed (current - strike)/current * 100 (percent; + = above).
    minutes_left    : remaining minutes (each step = 1-min candle).
    """
    if not model:
        return None
    P, sr, sv = model["P"], model["sr"], model["sv"]
    mu, sd = model["mu"], model["sd"]
    cs = _state_of_z((current_ret_pct - mu) / sd) if sd > 0 else NUM_STATES // 2
    T = max(1, int(round(minutes_left)))
    dist = [0.0] * NUM_STATES
    dist[cs] = 1.0
    exp_drift = 0.0
    var_sum = 0.0
    for _ in range(T):
        step_mean = sum(dist[i] * sr[i] for i in range(NUM_STATES))
        step_e2 = sum(dist[i] * (sv[i] ** 2 + sr[i] ** 2) for i in range(NUM_STATES))
        exp_drift += step_mean
        var_sum += max(0.0, step_e2 - step_mean ** 2)
        nxt = [0.0] * NUM_STATES
        for i in range(NUM_STATES):
            pi = dist[i]
            if pi == 0.0:
                continue
            row = P[i]
            for j in range(NUM_STATES):
                nxt[j] += pi * row[j]
        dist = nxt
    sigma = math.sqrt(max(var_sum, 1e-6))
    required = -up_dist_pct
    z = (exp_drift - required) / sigma
    return norm_cdf(z)


# ── Background refresher ──────────────────────────────────────────────────────
class MarkovTracker:
    def __init__(self, coins, cv_client, interval="1m", lookback_min=480,
                 refresh_s=180.0):
        self.coins = list(coins)
        self.cv_client = cv_client
        self.interval = interval
        self.lookback_min = int(lookback_min)
        self.refresh_s = float(refresh_s)
        self._models: dict = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._last_ok = 0.0

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="markov-tracker", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _fetch_closes(self, coin) -> Optional[list]:
        if self.cv_client is None:
            return None
        return self.cv_client.candles(coin, interval=self.interval,
                                      lookback_min=self.lookback_min)

    def _run(self):
        import time
        while not self._stop.is_set():
            for coin in self.coins:
                if self._stop.is_set():
                    break
                try:
                    closes = self._fetch_closes(coin)
                    model = build_model(closes) if closes else None
                    if model is not None:
                        with self._lock:
                            self._models[coin] = model
                        self._last_ok = time.time()
                except Exception:
                    pass
                self._stop.wait(0.3)
            self._stop.wait(self.refresh_s)

    def model(self, coin):
        with self._lock:
            return self._models.get(coin)

    def is_ready(self) -> bool:
        with self._lock:
            return len(self._models) > 0


# ── Module singleton ──────────────────────────────────────────────────────────
_TRACKER: Optional[MarkovTracker] = None


def start(coins, cv_client=None, interval="1m", lookback_min=480, refresh_s=180.0):
    global _TRACKER
    if _TRACKER is None:
        _TRACKER = MarkovTracker(coins, cv_client, interval, lookback_min, refresh_s)
        _TRACKER.start()
    return _TRACKER


def stop():
    if _TRACKER is not None:
        _TRACKER.stop()


def model_for(coin):
    return _TRACKER.model(coin) if _TRACKER is not None else None
