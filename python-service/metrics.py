"""
metrics.py — Performance analytics + daily summary report.

Reads closed trades from trades.db and computes:
  win rate, average EV (expected at entry), realized EV (actual PnL/contract),
  Sharpe ratio (per-trade), profit factor, average hold time, max drawdown,
  expectancy.

Run directly for a report:
  python metrics.py              # all-time
  python metrics.py --today      # today (UTC) only
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timezone

import database


def _parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def compute_metrics(trades: list[dict]) -> dict:
    n = len(trades)
    if n == 0:
        return {"n_trades": 0}

    pnls = [float(t.get("pnl_usd") or 0.0) for t in trades]
    wins = [t for t in trades if t.get("won")]
    losses = [t for t in trades if not t.get("won")]

    total_pnl = sum(pnls)
    win_rate = len(wins) / n

    avg_ev_cents = sum(float(t.get("ev_cents") or 0) for t in trades) / n
    # Realized EV per contract (cents): pnl / contracts * 100.
    realized_ev = []
    for t in trades:
        c = int(t.get("contracts") or 0)
        if c > 0:
            realized_ev.append(float(t.get("pnl_usd") or 0) / c * 100.0)
    realized_ev_cents = (sum(realized_ev) / len(realized_ev)) if realized_ev else 0.0

    # Per-trade Sharpe (mean / std of PnL, no annualization).
    mean_pnl = total_pnl / n
    if n > 1:
        var = sum((p - mean_pnl) ** 2 for p in pnls) / (n - 1)
        std = math.sqrt(var)
        sharpe = (mean_pnl / std) if std > 1e-9 else 0.0
    else:
        sharpe = 0.0

    gross_win = sum(p for p in pnls if p > 0)
    gross_loss = -sum(p for p in pnls if p < 0)
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (
        float("inf") if gross_win > 0 else 0.0)

    # Average hold time (minutes).
    holds = []
    for t in trades:
        o = _parse_ts(t.get("ts_open"))
        c = _parse_ts(t.get("ts_close"))
        if o and c:
            holds.append((c - o).total_seconds() / 60.0)
    avg_hold = (sum(holds) / len(holds)) if holds else 0.0

    # Max drawdown over the cumulative equity curve.
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for p in pnls:
        cum += p
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    # Expectancy = win_rate*avg_win - loss_rate*avg_loss (in $).
    avg_win = (gross_win / len(wins)) if wins else 0.0
    avg_loss = (gross_loss / len(losses)) if losses else 0.0
    expectancy = win_rate * avg_win - (1 - win_rate) * avg_loss

    return {
        "n_trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "total_pnl_usd": total_pnl,
        "avg_ev_cents": avg_ev_cents,
        "realized_ev_cents": realized_ev_cents,
        "sharpe": sharpe,
        "profit_factor": profit_factor,
        "avg_hold_min": avg_hold,
        "max_drawdown_usd": max_dd,
        "expectancy_usd": expectancy,
        "avg_win_usd": avg_win,
        "avg_loss_usd": avg_loss,
    }


def daily_summary(today_only: bool = False) -> str:
    since = None
    if today_only:
        now = datetime.now(timezone.utc)
        since = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    trades = database.closed_trades(since)
    m = compute_metrics(trades)

    if m["n_trades"] == 0:
        scope = "today" if today_only else "all-time"
        return f"No closed trades ({scope})."

    pf = m["profit_factor"]
    pf_s = "inf" if pf == float("inf") else f"{pf:.2f}"
    lines = [
        "=" * 56,
        f" PERFORMANCE SUMMARY {'(today, UTC)' if today_only else '(all-time)'}",
        "=" * 56,
        f"  Trades:            {m['n_trades']}  ({m['wins']}W / {m['losses']}L)",
        f"  Win rate:          {m['win_rate']*100:.1f}%",
        f"  Total PnL:         ${m['total_pnl_usd']:+.2f}",
        f"  Expectancy/trade:  ${m['expectancy_usd']:+.2f}",
        f"  Avg EV (entry):    {m['avg_ev_cents']:+.2f}c / contract",
        f"  Realized EV:       {m['realized_ev_cents']:+.2f}c / contract",
        f"  Profit factor:     {pf_s}",
        f"  Sharpe (per-trade):{m['sharpe']:+.2f}",
        f"  Avg hold:          {m['avg_hold_min']:.1f} min",
        f"  Max drawdown:      ${m['max_drawdown_usd']:.2f}",
        f"  Avg win / loss:    ${m['avg_win_usd']:+.2f} / ${-m['avg_loss_usd']:+.2f}",
        "=" * 56,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--today", action="store_true", help="restrict to today (UTC)")
    args = ap.parse_args()
    database.init_db()
    print(daily_summary(today_only=args.today))
