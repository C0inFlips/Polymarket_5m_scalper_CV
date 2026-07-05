"""Smoke test: credentials, signal math, sizing, futures feed, ChainVector
signals, Polymarket read path. Read-only — places no orders."""
import asyncio
import time

import config
import polymarket_client as kc
import signal_engine as se
import sizing
from chainvector import ChainVectorClient
from futures import FuturesClient, PriceTracker


def main():
    print("== Credentials ==")
    ok, msg = config.credentials_ready()
    print(ok, msg)
    print("ChainVector key set:", bool(config.CHAINVECTOR_API_KEY))

    print("\n== Sizing / EV math (p=0.985, price=97c, equity=$500) ==")
    ev_cents, ev_ratio, ev_score = se.expected_value(0.985, 97)
    print(f"EV={ev_cents:+.3f}c ratio={ev_ratio:.2f} score={ev_score:.3f}")
    s = sizing.size_position(0.985, 97, 500)
    print(f"kelly_full={s.kelly_full:.4f} frac={s.position_fraction*100:.3f}% "
          f"contracts={s.contracts} stake=${s.stake_usd:.2f}")

    print("\n== Futures price oracle (Hyperliquid) ==")
    coins = [config.ASSETS[sym].futures_coin for sym in config.SCAN_ORDER]
    fc = FuturesClient()
    for c in coins:
        q = fc.quote(c)
        if q:
            print(f"  {c:5s} mark={q.mark:<12} index={q.index:<12} "
                  f"bid={q.best_bid} ask={q.best_ask} funding={q.funding}")
        else:
            print(f"  {c:5s} NO QUOTE")

    print("\n== ChainVector signals ==")
    cv = ChainVectorClient()
    if not cv.enabled:
        print("  DISABLED (set CHAINVECTOR_API_KEY in .env.local)")
    else:
        for c in coins[:3]:
            bf = cv.buy_fraction(c)
            mom = cv.momentum(c)
            print(f"  {c:5s} flow_buy_fraction={bf} "
                  f"momentum={mom.get('aggregate_score') if mom else None} "
                  f"breadth={mom.get('breadth_up') if mom else None}")
        c0 = coins[0]
        wh = cv.whale_pressure(c0)
        bi = cv.book_imbalance(c0)
        cr = cv.cascade_risk(c0)
        sq = cv.squeeze(c0)
        ri = cv.risk_index(c0)
        print(f"  {c0} whale={wh.get('pressure_score') if wh else None}"
              f"/{wh.get('direction') if wh else '-'} "
              f"book={bi.get('imbalance') if bi else None} "
              f"cascade={cr.get('risk_score') if cr else None}"
              f"/{cr.get('cascade_side') if cr else '-'} "
              f"squeeze={sq.get('aggregate_score') if sq else None}"
              f"/{sq.get('squeeze_direction') if sq else '-'} "
              f"risk_index={ri.get('index') if ri else None}"
              f" ({ri.get('label') if ri else '-'})")
        hm = cv.heatmap(c0)
        print(f"  {c0} heatmap bins: {len(hm.get('bins', [])) if hm else None}")
        vol = cv.volatility(c0, horizon_min=1.5)
        if vol:
            em = vol.get("expected_move") or {}
            print(f"  {c0} expected 1.5m move: {em.get('sigma_pct')}% "
                  f"(1σ band {em.get('band_1sigma')})")
        rg = cv.regime(c0)
        if rg:
            print(f"  {c0} regime: {rg.get('regime')} "
                  f"({rg.get('direction')}, conf {rg.get('confidence')})")
        q0 = fc.quote(c0)
        if q0 and q0.index > 0:
            tgt = round(q0.index * 0.999, 6)   # a strike ~0.1% below spot
            pr = cv.probability(c0, tgt, horizon_min=1.5)
            if pr:
                print(f"  {c0} P(> {tgt} in 1.5m): ensemble={pr.get('ensemble')} "
                      f"(gauss={pr.get('gaussian')} markov={pr.get('markov')} "
                      f"bootstrap={pr.get('bootstrap')})")
                print(f"  P(UP side)={cv.prob_side(pr, 'UP')} "
                      f"P(DOWN side)={cv.prob_side(pr, 'DOWN')}")
            else:
                print(f"  {c0} probability engine: unavailable")
            touch = cv.touch_probability(c0, tgt, horizon_min=1.5)
            print(f"  {c0} P(touch {tgt} within 1.5m): {touch}")
        slug = config.ASSETS[config.SCAN_ORDER[0]].series_slug
        mkts = cv.prediction_markets(slug)
        print(f"  {slug} markets listed on ChainVector: "
              f"{len(mkts) if mkts else 0}")
        if mkts:
            mid = mkts[0].get("market_id")
            print(f"  stability({mid}): {cv.stability(mid)}")
            print(f"  edge({mid}): {cv.edge(mid)}")
    cv.close()

    print("\n== Price tracker (collecting 5s of momentum) ==")
    tr = PriceTracker(coins, poll_interval_s=1.0)
    tr.start()
    time.sleep(5)
    print("healthy:", tr.is_healthy())
    for c in coins[:3]:
        print(f"  {c}: latest={tr.latest(c)} trend15s={tr.trend(c,15)} "
              f"rv={tr.realized_vol(c)}")
    tr.stop()
    fc.close()

    if ok:
        print("\n== Polymarket read path (active ETH markets) ==")
        async def _q():
            ms = await kc.fetch_active_markets("eth-updown-5m")
            print(f"  {len(ms)} active eth-updown-5m markets")
            for m in ms[:4]:
                tte = kc.time_to_expiration_minutes(m)
                print(f"   {m.get('ticker')} strike={m.get('floor_strike')} "
                      f"yes_ask={m.get('yes_ask')} no_ask={m.get('no_ask')} "
                      f"tte={tte:.1f}m" if tte is not None else
                      f"   {m.get('ticker')} (no tte)")
            bal = await kc.get_live_bankroll()
            print(f"  live bankroll: {bal}")
        asyncio.run(_q())
    print("\nSMOKE_DONE")


if __name__ == "__main__":
    main()
