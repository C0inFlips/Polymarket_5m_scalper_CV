"""
sizing.py — Quarter-Kelly position sizing with hard equity caps.

Mirrors the ETH framework's Kelly logic (trade_daemon.py), simplified to the
strategy spec:

  b      = (100 - price) / price
  q      = 1 - probability
  kelly  = (probability * b - q) / b          (full Kelly, fraction of bankroll)
  kelly  = max(0, kelly)
  frac   = 0.25 * kelly                        (quarter-Kelly)
  frac   = clamp(frac, 0.25% , 5%)             (only if kelly > 0)

The dollar stake is frac * equity; contracts = stake / cost_per_contract, where
cost includes the exchange trading fee. Returns 0 contracts when there is no edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import config


@dataclass
class SizeResult:
    contracts: int
    kelly_full: float
    kelly_fraction: float          # post quarter-Kelly, pre-clamp
    position_fraction: float       # final fraction of equity actually risked
    stake_usd: float
    cost_per_contract_usd: float
    edge: float


def _fee_cents(price_cents: int) -> float:
    """Exchange trading fee in cents per contract (≈ rate * p * (1-p) * 100)."""
    p = price_cents / 100.0
    return config.MAKER_FEE_RATE * p * (1 - p) * 100.0


def size_position(probability: float, price_cents: int, equity_usd: float) -> SizeResult:
    p = max(0.0, min(1.0, probability))
    price = max(1, min(99, int(price_cents)))

    b = (100 - price) / price
    q = 1.0 - p
    kelly_full = (p * b - q) / b if b > 0 else 0.0
    kelly_full = max(0.0, kelly_full)

    kelly_fraction = config.KELLY_MULTIPLIER * kelly_full
    edge = p - price / 100.0

    if kelly_full <= 0 or edge <= 0 or equity_usd <= 0:
        return SizeResult(0, kelly_full, kelly_fraction, 0.0, 0.0,
                          (price + _fee_cents(price)) / 100.0, edge)

    position_fraction = max(config.MIN_POSITION_FRACTION,
                            min(config.MAX_POSITION_FRACTION, kelly_fraction))

    cost_per_contract_usd = (price + _fee_cents(price)) / 100.0
    stake_usd = position_fraction * equity_usd
    contracts = int(stake_usd / cost_per_contract_usd) if cost_per_contract_usd > 0 else 0

    # Ensure at least 1 contract if the floor stake covers one contract.
    if contracts < 1:
        floor_stake = config.MIN_POSITION_FRACTION * equity_usd
        if floor_stake >= cost_per_contract_usd:
            contracts = 1
            position_fraction = cost_per_contract_usd / equity_usd

    return SizeResult(
        contracts=contracts,
        kelly_full=kelly_full,
        kelly_fraction=kelly_fraction,
        position_fraction=position_fraction,
        stake_usd=contracts * cost_per_contract_usd,
        cost_per_contract_usd=cost_per_contract_usd,
        edge=edge,
    )
