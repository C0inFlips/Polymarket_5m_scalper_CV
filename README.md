# Polymarket 5-Minute Crypto Scalper (ChainVector edition)

A multi-asset scalper for the Polymarket 5-minute Up/Down crypto markets
(**BTC, ETH, SOL, XRP, HYPE, DOGE, BNB** — every asset Polymarket currently
runs a `<sym>-updown-5m` series for; the daemon re-verifies the list against
the Gamma API at startup and logs any newly listed 5m series). It continuously
scans every active 5m contract, evaluates each side every cycle, and takes
**at most one position per settlement period** — the single
highest-probability, highest-edge opportunity.

Every ChainVector check runs at a **≤ 5-minute horizon**: probability and
touch calls pass each contract's exact `close_ts` (the engine prices the true
remaining TTE — often under 90 seconds), expected-move uses the remaining
minutes, and the quote-stability gate reads the 30-second window.

The default strategy targets small, high-probability profits by buying
deep-in-the-money contracts priced **95-99¢** where the estimated probability
of resolution exceeds the implied probability by the largest margin. Three
further ChainVector-driven strategies share the same machinery (see
[Strategies](#strategies)).

**[ChainVector](https://chainvector.com) is the sole external signals
provider.** Polymarket handles execution; a free public futures feed provides
the ~1/s live price oracle; every derived market signal comes from the
ChainVector API.

## Data sources

| Source | Role |
|--------|------|
| **Polymarket** (CLOB + Gamma APIs, EIP-712 signed) | Execution: YES/NO bid/ask, orderbooks, balance, positions, settlement, IOC + resting orders |
| **ChainVector** (`/api/v1`, Bearer key) | All signals — see table below |
| **Hyperliquid public feed** | Live mark/oracle **price reference only** (polled ~1/s for sub-minute momentum/realized-vol). |

### ChainVector signals used

| Endpoint | Use in this program |
|----------|---------------------|
| `/orderflow/cvd` | Cross-exchange taker buy/sell flow → directional confirmation weighted into the probability blend (`W_FLOW`) |
| `/signals/snapshot` | **One-call decision snapshot** per asset — supplies the next five signals with a single metered request |
| ↳ momentum scorecard | **Futures momentum** (−100..+100, vol-normalized, cross-venue). EV weight when it agrees (`W_CV_MOMENTUM`); **veto** when strongly against (signed score ≤ −60 by default) |
| ↳ whale pressure | Large-trader aggression score + direction. EV weight when it agrees (`W_CV_WHALE`) |
| ↳ book imbalance | Cross-venue depth-20 bid/ask imbalance. Small EV weight (`W_CV_BOOK`) |
| ↳ cascade risk | Liquidation-cascade composite + side. **Veto** when a likely cascade would move price against us (score ≥ 70 by default) |
| ↳ funding squeeze | Crowded-side squeeze gauge + direction. Recorded by default; `--squeeze-veto` arms it; the `squeeze` strategy **requires** alignment |
| `/probability` | **Probability engine**: terminal P(price > strike) from a six-estimator ensemble (Gaussian CDF, 5-state Markov, BS digital Φ(d₂), GBM MC, Student-t MC, empirical bootstrap). Checked for **every candidate** with `target` = the strike and `close_ts` = the contract's exact close time (precise TTE, no bucket rounding). P(our side) carries the heaviest confirmation weight (`W_CV_PROB`) and **vetoes** the entry when the ensemble is strongly against the price paid (p_side ≤ implied − 0.15 by default) |
| `/probability?kind=touch` | P(price **touches** the strike before close) — the direct flip-risk read for a deep-ITM binary. Recorded per entry; `--touch-veto` arms it as a gate |
| `/risk-index` | 0-100 composite market stress (cascade/squeeze/vol/funding/whale/book). **Circuit breaker**: no new entries while ≥ 75 (default) |
| `/predictions/stability` | **Polymarket bid-price stability gate**: veto entries whose quote is churning (stability < 35) or actively repricing against our side (signed momentum ≤ −50). Complements the local bid-history gate with venue-side ~10s quote sampling |
| `/predictions/edge` | Model-vs-market edge (probability ensemble vs live quote, full precision). Entry **requirement** in the `edge` strategy; recorded signal otherwise |
| `/liquidations/heatmap` | Estimated resting liquidation clusters around the strike → flip-probability composite feeding the per-symbol `--flip-prob-veto` |
| `/volatility` | Realized-vol battery + expected move over the exact remaining TTE — **recorded** |
| `/regime` | Market regime classifier (trending/ranging/choppy/cascading + direction + confidence). Gate in the `regime` strategy; **recorded** otherwise |
| `/candles` | 1m OHLCV for the optional Markov second-opinion (off by default) |
| `/predictions/markets` `/quotes` `/trades` `/results` | Discovery / calibration helpers (smoke test + research) |

Recorded signals are appended to `logs/cv_signals_<date>.jsonl` at each entry
decision so they can be calibrated offline and promoted to live gates later.
Every ChainVector call **fails open** (missing/erroring signals are treated as
neutral, never blocking execution — except where a strategy explicitly requires
the signal), is cached per symbol to respect plan rate limits, and backs off
automatically on 429s.

## Strategies

Select with `--strategy` (default `scalp`):

| Strategy | Idea | What changes |
|----------|------|--------------|
| `scalp` | Deep-ITM 95-99¢ momentum scalp in the final minutes | Baseline behavior; all CV EV weights + vetoes active |
| `regime` | Only scalp when the `/regime` classifier agrees | Cascading → no entries; trending against (conf ≥ 0.50) → veto; choppy → extra strike-cushion required; trending **with** us (conf ≥ 0.60) → entries allowed earlier (TTE up to 2.5m instead of 1.5m) |
| `edge` | Model-vs-market value entries | Price band widens to 55-99¢ and TTE up to 4m (80% of the window), but every entry must have BOTH the probability ensemble ≥ implied + 0.04 AND `/predictions/edge` buy-edge ≥ 0.02 on our side (fails closed without ChainVector) |
| `squeeze` | Trade only with forced flows behind us | Entry requires a funding-squeeze setup in our direction (gauge ≥ 55) OR cascade fuel stacked against the opposite side (composite ≥ 55) |

## How it works each cycle

1. **Scan** all seven 5-minute Up/Down series (the current window plus the
   next one per asset).
2. **Find** contracts inside the strategy's TTE window (skips closed trading,
   missing orderbooks, thin liquidity).
3. **Restrict** to the strategy's price band (a YES or NO side qualifies if its
   ask is in band).
4. **Compute probability** — market-anchored model: start from the
   price-implied probability, tilt in log-odds space by the signal blend
   (distance survival, local momentum, futures alignment, orderbook, time
   decay, ChainVector flow, momentum, whale pressure, book imbalance and the
   probability-engine ensemble for the exact strike and close time), minus a
   volatility penalty.
5. **Compute EV and confidence**, rank all candidates.
6. **Gate** the ranked list: entry gates (edge/EV/confidence/futures/distance,
   ChainVector momentum veto, probability-engine veto, cascade veto, optional
   squeeze/touch vetoes) → per-symbol vetoes (XRP confluence, cushion/sigma,
   flip-prob) → local bid-stability gate → **ChainVector quote-stability
   gate** → risk-index circuit breaker → strategy gate (regime/edge/squeeze) →
   high-price (98-99¢) pattern gate.
7. **Size** with quarter-Kelly, capped at 5% / floored at 0.25% of equity, then
   per-symbol contract caps.
8. **Enter one position only** (IOC sweep at/under the edge-preserving limit),
   optionally resting a GTC take-profit sell at 99¢.
9. **Monitor** every second: resting-TP fills, settlement, optional dollar
   stop, stop-loss (<30¢) with an oracle stop-guard that ignores transient bid
   panic while the futures oracle is still comfortably ITM, and optional
   patient top-up of under-filled winners.

## Files

| File | Role |
|------|------|
| `config.py` | Asset registry, strategy constants, credential loading |
| `chainvector.py` | ChainVector API client (all external signals) |
| `polymarket_client.py` | Polymarket CLOB/Gamma: discovery, orderbook, balance, positions, IOC + resting orders |
| `futures.py` | Live price oracle + background tracker for sub-minute momentum |
| `signal_engine.py` | Signal blend → probability, EV, confidence |
| `scanner.py` | Multi-asset scan, filter, score, rank |
| `daemon.py` | Main loop: scan → gate → size → enter → monitor SL/TP/settle |
| `liq_heatmap.py` | Heatmap strike-relative features + flip-prob composite |
| `markov_scalper.py` | Optional Markov transition-model second opinion |
| `sizing.py` | Quarter-Kelly position sizing with hard equity caps |
| `database.py` | `trades.db` SQLite persistence (trades + per-cycle polls) |
| `metrics.py` | Win rate, EV, Sharpe, profit factor, drawdown, daily report |
| `smoke_test.py` | Read-only end-to-end check of every dependency |

## Setup

```bash
cd python-service
pip install -r requirements.txt
```

Credentials — copy the template and fill in your own keys (the file is
gitignored; **never commit it**):

```bash
cp ../.env.example ../.env.local
# set POLYMARKET_PRIVATE_KEY (dedicated Polygon trading wallet)
# set POLYMARKET_PROXY_ADDRESS (your Polymarket funder address)
# set CHAINVECTOR_API_KEY (cv_live_..., from https://chainvector.com)
```

Verify everything with the read-only smoke test:

```bash
python smoke_test.py
```

## Run

```bash
# Dry-run (default) — full pipeline, simulated fills, no real orders
python daemon.py --dry-run

# Live trading — canonical configuration
python daemon.py --live --bankroll 1000 --take-profit-enabled --resting-tp-enabled

# Strategy variants
python daemon.py --live --strategy regime  --bankroll 1000 --take-profit-enabled --resting-tp-enabled
python daemon.py --live --strategy edge    --bankroll 1000 --take-profit-enabled --resting-tp-enabled
python daemon.py --live --strategy squeeze --bankroll 1000 --take-profit-enabled --resting-tp-enabled
```

Useful toggles: `--no-cv-prob`, `--cv-prob-weight`, `--no-cv-prob-veto`,
`--cv-prob-veto-margin`, `--no-cv-stab-gate`, `--cv-stab-min-score`,
`--cv-stab-mom-veto`, `--no-cv-mom-veto`, `--cv-mom-veto-score`,
`--no-cv-risk-veto`, `--cv-risk-veto-score`, `--no-cv-cascade-veto`,
`--squeeze-veto`, `--touch-veto`, `--cv-whale-weight`, `--cv-book-weight`,
`--no-cv-record`, `--topup-enabled`, `--oracle-dist-gate`, `--late-bid-stop`,
`--max-loss-per-trade`, `--block-utc-hours`. See `python daemon.py --help`
for the full list.

Performance report any time:

```bash
python metrics.py            # all-time
python metrics.py --today    # today (UTC)
```

## Outputs

- `logs/trading.log` — human-readable decision/trade/exit log.
- `trades.db` — SQLite: `trades` (one row per position, updated on exit) and
  `polls` (scored candidates per cycle).
- `logs/inpos_<date>.csv` — per-tick in-position telemetry (oracle, bid, p_otm).
- `logs/cv_signals_<date>.jsonl` — recorded ChainVector context per entry
  (edge, expected move, regime, cascade risk, risk index, squeeze, touch
  probability, stability).
- `logs/liq_heatmap_shadow_<date>.jsonl` — strike-relative heatmap features.

## Tuning

All thresholds live in `config.py`: price band, TTE window, signal weights
(`W_FLOW`, `W_CV_MOMENTUM`, `W_CV_PROB`, `W_CV_WHALE`, `W_CV_BOOK`, ...), entry
gates, ChainVector gate thresholds (`CV_PROB_VETO_*`, `CV_STAB_*`,
`CV_MOM_VETO_*`, `CV_RISK_VETO_*`, `CV_CASCADE_VETO_*`), strategy knobs
(`REGIME_*`, `EDGE_*`/`CV_EDGE_*`, `SQUEEZE_*`), Kelly multiplier and caps,
stop-loss / take-profit levels, and per-asset `ref_vol_5m` volatility
references. The 5m volatility references were scaled from the calibrated 15m
values by sqrt(1/3) (Brownian scaling) — conservative starting points;
recalibrate from realized 5m data.

> **Risk note:** This places real money orders in `--live` mode. Start in
> `--dry-run`, verify the scan/score behavior and that the futures index tracks
> Polymarket's settlement reference for each asset, then size up slowly.
> Nothing in this repository is investment advice.
