"""
database.py — SQLite persistence (trades.db) for the multi-asset scalper.

The ETH framework persisted to JSONL; per the strategy spec this system uses a
SQLite trades.db. One row per trade captures the full decision context (entry,
scores, sizing) and is updated on exit with the realized PnL.

Schema (table `trades`):
  id, ts_open, ts_close, symbol, ticker, side, direction,
  entry_price, exit_price, contracts,
  probability, implied_prob, confidence, ev_cents, ev_ratio,
  distance_score, momentum_score, futures_score, orderbook_score,
  time_decay_score, volatility_penalty,
  kelly_full, kelly_fraction, position_fraction, stake_usd,
  exit_reason, won, pnl_usd, dry_run, status

A `poll` table optionally records every scored candidate for later analysis.
"""

from __future__ import annotations

import functools
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import config


_LOCK = threading.Lock()
_SCHEMA_READY = False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    global _SCHEMA_READY
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    if not _SCHEMA_READY:
        _create_tables(conn)
        conn.commit()
        _SCHEMA_READY = True
    return conn


def _resilient(fn):
    """Auto-recreate the schema and retry once if the DB file was lost/emptied
    mid-run (so a deleted trades.db can never crash the daemon)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _SCHEMA_READY
        try:
            return fn(*args, **kwargs)
        except sqlite3.OperationalError as e:
            if "no such table" in str(e).lower():
                _SCHEMA_READY = False
                init_db()
                return fn(*args, **kwargs)
            raise
    return wrapper


def init_db() -> None:
    global _SCHEMA_READY
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, _connect() as conn:
        _create_tables(conn)
        conn.commit()
        _SCHEMA_READY = True


def _create_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_open            TEXT,
                ts_close           TEXT,
                window_id          TEXT,
                symbol             TEXT,
                ticker             TEXT,
                side               TEXT,
                direction          TEXT,
                strike             REAL,
                current_price      REAL,
                entry_price        INTEGER,
                exit_price         INTEGER,
                contracts          INTEGER,
                probability        REAL,
                implied_prob       REAL,
                edge               REAL,
                confidence         REAL,
                ev_cents           REAL,
                ev_ratio           REAL,
                ev_score           REAL,
                distance_pct       REAL,
                distance_score     REAL,
                momentum_score     REAL,
                futures_score      REAL,
                orderbook_score    REAL,
                time_decay_score   REAL,
                volatility_penalty REAL,
                kelly_full         REAL,
                kelly_fraction     REAL,
                position_fraction  REAL,
                stake_usd          REAL,
                minutes_left       REAL,
                exit_reason        TEXT,
                won                INTEGER,
                pnl_usd            REAL,
                dry_run            INTEGER,
                status             TEXT,
                detail_json        TEXT
            )
        """)
    conn.execute("""
            CREATE TABLE IF NOT EXISTS polls (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                ts            TEXT,
                window_id     TEXT,
                symbol        TEXT,
                ticker        TEXT,
                side          TEXT,
                price         INTEGER,
                probability   REAL,
                implied_prob  REAL,
                confidence    REAL,
                ev_cents      REAL,
                selected      INTEGER,
                entered       INTEGER,
                reasons       TEXT
            )
        """)


@_resilient
def record_open(candidate, size, window_id: str, dry_run: bool,
                entry_price_cents: Optional[int] = None) -> int:
    """Insert a new open trade row, return its id. entry_price_cents overrides the
    stored entry with the ACTUAL average fill (the candidate's price is the ask)."""
    entry_px = entry_price_cents if entry_price_cents is not None else candidate.price_cents
    with _LOCK, _connect() as conn:
        cur = conn.execute("""
            INSERT INTO trades (
                ts_open, window_id, symbol, ticker, side, direction, strike,
                current_price, entry_price, contracts, probability, implied_prob,
                edge, confidence, ev_cents, ev_ratio, ev_score, distance_pct,
                distance_score, momentum_score, futures_score, orderbook_score,
                time_decay_score, volatility_penalty, kelly_full, kelly_fraction,
                position_fraction, stake_usd, minutes_left, dry_run, status,
                detail_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            _now_iso(), window_id, candidate.symbol, candidate.ticker,
            candidate.side, candidate.direction, candidate.strike,
            candidate.current_price, entry_px, size.contracts,
            candidate.probability, candidate.implied_prob, candidate.edge,
            candidate.confidence, candidate.ev_cents, candidate.ev_ratio,
            candidate.ev_score, candidate.distance_pct, candidate.distance_score,
            candidate.momentum_score, candidate.futures_alignment_score,
            candidate.orderbook_score, candidate.time_decay_score,
            candidate.volatility_penalty, size.kelly_full, size.kelly_fraction,
            size.position_fraction, size.stake_usd, candidate.minutes_left,
            1 if dry_run else 0, "OPEN", json.dumps(candidate.detail),
        ))
        conn.commit()
        return int(cur.lastrowid)


@_resilient
def record_close(trade_id: int, exit_price: int, exit_reason: str,
                 won: bool, pnl_usd: float) -> None:
    with _LOCK, _connect() as conn:
        conn.execute("""
            UPDATE trades
               SET ts_close=?, exit_price=?, exit_reason=?, won=?, pnl_usd=?, status=?
             WHERE id=?
        """, (_now_iso(), exit_price, exit_reason, 1 if won else 0, pnl_usd,
              "CLOSED", trade_id))
        conn.commit()


@_resilient
def record_topup(trade_id: int, new_contracts: int, new_entry_price: int,
                 new_stake_usd: Optional[float] = None) -> None:
    """Update an OPEN trade's size + blended entry after a patient top-up so the
    row reflects the FULL position (accurate per-trade size/PnL accounting)."""
    with _LOCK, _connect() as conn:
        if new_stake_usd is not None:
            conn.execute(
                "UPDATE trades SET contracts=?, entry_price=?, stake_usd=? WHERE id=?",
                (new_contracts, new_entry_price, new_stake_usd, trade_id))
        else:
            conn.execute(
                "UPDATE trades SET contracts=?, entry_price=? WHERE id=?",
                (new_contracts, new_entry_price, trade_id))
        conn.commit()


@_resilient
def record_poll(candidate, selected: bool, entered: bool, window_id: str,
                reasons: Optional[list] = None) -> None:
    with _LOCK, _connect() as conn:
        conn.execute("""
            INSERT INTO polls (ts, window_id, symbol, ticker, side, price,
                probability, implied_prob, confidence, ev_cents, selected,
                entered, reasons)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (_now_iso(), window_id, candidate.symbol, candidate.ticker,
              candidate.side, candidate.price_cents, candidate.probability,
              candidate.implied_prob, candidate.confidence, candidate.ev_cents,
              1 if selected else 0, 1 if entered else 0,
              json.dumps(reasons or [])))
        conn.commit()


@_resilient
def open_trades() -> list[dict]:
    with _LOCK, _connect() as conn:
        rows = conn.execute("SELECT * FROM trades WHERE status='OPEN'").fetchall()
        return [dict(r) for r in rows]


@_resilient
def closed_trades(since_iso: Optional[str] = None) -> list[dict]:
    with _LOCK, _connect() as conn:
        if since_iso:
            rows = conn.execute(
                "SELECT * FROM trades WHERE status='CLOSED' AND ts_close>=? ORDER BY ts_close",
                (since_iso,)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM trades WHERE status='CLOSED' ORDER BY ts_close").fetchall()
        return [dict(r) for r in rows]
