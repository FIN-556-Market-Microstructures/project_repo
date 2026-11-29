#!/usr/bin/env python3
"""Would my posted limit orders have filled? Queue-position fill simulator.

Replays the real order-by-order messages at each order's price level. Our
order joins the BACK of the queue; orders ahead of it trade or cancel; it
fills when it reaches the front and a trade hits the level, or when the market
trades through its price. Assumes small orders that don't change anyone
else's behaviour (no market impact). Rules: references/fill-simulator.md.

Input:
  messages   order-by-order messages for the day (references/data-format.md)
  orders     .csv/.parquet, one row per posted order:
               side        B or S
               price       limit price in dollars
               size        shares
               arrival_ns  time the order REACHES THE EXCHANGE (decision time + latency), int ns UTC
               cancel_ns   (optional) time a cancel reaches the exchange; blank = good for the day
  book       (optional) book table, for markouts: the mid X ms after each fill
             compared with the fill price (negative = adverse selection)

    python scripts/simulate_fills.py --messages messages.parquet --orders orders.csv \
        --book book.parquet --out fills.csv
    # pessimistic variant: fill only when the price trades through (never by queue position)
    python scripts/simulate_fills.py ... --no-queue-fills
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib  # noqa: E402

MARKOUTS_MS = (10, 100, 1000, 5000)


def main(argv=None) -> int:
    _lib.utf8_stdout()
    _lib.setup()
    import pandas as pd
    from backtest.queue import ASK, BID, NEVER, LevelStats, Levels, level_events, simulate_order, to_ticks

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--messages", required=True)
    ap.add_argument("--orders", required=True)
    ap.add_argument("--book", help="book table for markouts (optional)")
    ap.add_argument("--out", help="per-order results (.csv or .parquet)")
    ap.add_argument("--no-queue-fills", action="store_true",
                    help="pessimistic: only trade-throughs fill (never reaching the front of the queue)")
    args = ap.parse_args(argv)

    msgs = _lib.load(args.messages)
    orders = _lib.read_any(args.orders)
    need = {"side", "price", "size", "arrival_ns"}
    if need - set(orders.columns):
        print(f"error: orders need columns {sorted(need)}; missing {sorted(need - set(orders.columns))}",
              file=sys.stderr)
        return 2
    bad = ~orders["side"].astype(str).str.upper().isin(["B", "S"])
    if bad.any():
        print(f"error: side must be B or S ({int(bad.sum())} rows aren't)", file=sys.stderr)
        return 2

    stats = LevelStats()
    lv = Levels.from_events(level_events(msgs, stats))
    if stats.unknown_order:
        print(f"warning: {stats.unknown_order:,} executions/cancels refer to orders never added: the messages "
              "probably start after the open of the feed; queue sizes near the start may be too small.")
    t0, t1 = int(msgs["ts_ns"].iloc[0]), int(msgs["ts_ns"].iloc[-1])

    rows = []
    for o in orders.itertuples(index=False):
        side = BID if str(o.side).upper() == "B" else ASK
        price = int(to_ticks([o.price])[0])
        arr = int(o.arrival_ns)
        cancel = getattr(o, "cancel_ns", None)
        cancel = NEVER if cancel is None or pd.isna(cancel) else int(cancel)
        if not t0 <= arr <= t1:
            print(f"warning: an order arrives at {arr}, outside the messages ({t0}..{t1})")
        r = simulate_order(lv, side, price, int(o.size), arr, cancel, queue_fills=not args.no_queue_fills)
        first = r.fills[0][0] if r.fills else None
        avg_t = (sum(t * q for t, q in r.fills) / r.filled) if r.filled else None
        rows.append({"side": "B" if side == BID else "S", "price": o.price, "size": int(o.size),
                     "arrival_ns": arr, "cancel_ns": None if cancel == NEVER else cancel,
                     "ahead_at_entry": r.ahead_at_entry, "filled": r.filled,
                     "first_fill_ns": first, "last_fill_ns": r.fills[-1][0] if r.fills else None,
                     "avg_fill_ns": avg_t, "wait_ms": (first - arr) / 1e6 if first is not None else None,
                     "through_fill": r.through_fill, "priority_violations": r.priority_violations,
                     "n_fills": len(r.fills)})
    res = pd.DataFrame(rows)

    if args.book and len(res):
        from backtest.taker import Book
        book = Book.from_frame(_lib.load(args.book))
        done = res["filled"] > 0
        if done.any():
            t = res.loc[done, "avg_fill_ns"].to_numpy(np.int64)
            sign = np.where(res.loc[done, "side"] == "B", 1.0, -1.0)
            px = res.loc[done, "price"].to_numpy(float)
            res.loc[done, "edge_at_fill"] = sign * (book.mid(book.index_at(t - 1)) - px)
            for h in MARKOUTS_MS:
                mid = book.mid(book.index_at(t + h * 1_000_000))
                res.loc[done, f"markout_{h}ms"] = sign * (mid - px)

    if args.out:
        _lib.write_any(res, args.out)
    summarise(res, args, pd)
    return 0


def summarise(res, args, pd):
    n = len(res)
    print(f"# Fill simulation: {n:,} orders{' (pessimistic: trade-throughs only)' if args.no_queue_fills else ''}\n")
    if n == 0:
        return
    full = (res["filled"] >= res["size"]).mean()
    part = ((res["filled"] > 0) & (res["filled"] < res["size"])).mean()
    shares = res["filled"].sum()
    print(f"- filled in full: {full:.1%}; partly: {part:.1%}; not at all: {1 - full - part:.1%}")
    print(f"- shares filled: {shares:,} of {res['size'].sum():,}")
    print(f"- shares ahead of us on arrival: median {res['ahead_at_entry'].median():,.0f}")
    w = res["wait_ms"].dropna()
    if len(w):
        print(f"- wait to first fill: median {w.median():,.1f} ms (90th percentile {w.quantile(0.9):,.1f} ms)")
    if (res["filled"] > 0).any():
        print(f"- fills by trade-through (price moved through us): "
              f"{res.loc[res.filled > 0, 'through_fill'].mean():.0%} of filled orders")
    if res["priority_violations"].sum():
        print(f"- out-of-turn executions seen: {res['priority_violations'].sum():,} (counted as no fill)")
    mk = [c for c in res if c.startswith("markout_")]
    if mk:
        print("\n**Edge and markouts** per share, share-weighted: mid minus our price in the direction of our "
              "trade, just before the fill (edge) and after it (markouts). Negative = we were picked off.\n")
        f = res[res.filled > 0]
        for c in ["edge_at_fill"] + mk:
            v = np.average(f[c], weights=f["filled"])
            print(f"- {c.replace('markout_', 'after ').replace('_', ' ')}: {v * 100:+.3f} cents/share")
        print("\nThe edge is the half spread a maker hopes to earn; the markouts show how much of it the next "
              "moves take back. Add the rebate (and subtract fees) to get the profit per share.")


if __name__ == "__main__":
    sys.exit(main())
