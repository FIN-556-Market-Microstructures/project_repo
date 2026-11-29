#!/usr/bin/env python3
"""Generate posted orders for simulate_fills.py: join the best bid and/or ask on a schedule.

A baseline "naive market maker": every --every-ms, decide on the book you could
see at that moment (exchange time + --feed-us, the delay before you see it),
and send a limit order at the best bid and/or ask that reaches the exchange
--order-us later. Each order is cancelled after --lifetime-ms (the cancel also
takes --order-us to arrive). Use it as the no-signal benchmark, or pass
--signal to post only on one side.

    python scripts/make_orders.py --book book.parquet --out orders.csv --every-ms 500
    # with a forecast: post the bid only when pred > 0, the ask only when pred < 0
    python scripts/make_orders.py --book book.parquet --out orders.csv \
        --signal preds.parquet --signal-col pred
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib  # noqa: E402


def main(argv=None) -> int:
    _lib.utf8_stdout()
    _lib.setup()
    import pandas as pd
    from backtest.taker import Book

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--book", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every-ms", type=float, default=500)
    ap.add_argument("--side", choices=["both", "B", "S"], default="both")
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--lifetime-ms", type=float, default=2000)
    ap.add_argument("--feed-us", type=float, default=20, help="delay before we see a book change (us)")
    ap.add_argument("--order-us", type=float, default=85, help="delay for our order/cancel to reach the exchange (us)")
    ap.add_argument("--signal", help="table with ts_ns and a forecast column (optional)")
    ap.add_argument("--signal-col", default="pred")
    args = ap.parse_args(argv)

    book = Book.from_frame(_lib.load(args.book))
    step = int(args.every_ms * 1e6)
    t = np.arange(book.ts[0] + step, book.ts[-1], step, dtype=np.int64)
    seen = book.index_at(t - int(args.feed_us * 1e3))        # the book we could have seen at t
    ok = seen >= 0
    t, seen = t[ok], seen[ok]
    arrive = t + int(args.order_us * 1e3)
    cancel = arrive + int(args.lifetime_ms * 1e6)
    want_b = np.full(len(t), args.side in ("both", "B"))
    want_s = np.full(len(t), args.side in ("both", "S"))
    if args.signal:
        sig = _lib.read_any(args.signal).sort_values("ts_ns")
        j = np.searchsorted(sig["ts_ns"].to_numpy(np.int64), t, side="right") - 1
        val = np.where(j >= 0, sig[args.signal_col].to_numpy(float)[np.maximum(j, 0)], 0.0)
        want_b &= val > 0
        want_s &= val < 0
    rows = []
    for k in range(len(t)):
        for side, want, px in (("B", want_b[k], book.bid_px[seen[k], 0]), ("S", want_s[k], book.ask_px[seen[k], 0])):
            if want and np.isfinite(px):
                rows.append({"side": side, "price": round(float(px), 4), "size": args.size,
                             "decision_ns": int(t[k]), "arrival_ns": int(arrive[k]), "cancel_ns": int(cancel[k])})
    out = pd.DataFrame(rows)
    _lib.write_any(out, args.out)
    print(f"wrote {args.out}: {len(out):,} orders ({(out.side == 'B').sum() if len(out) else 0:,} bids, "
          f"{(out.side == 'S').sum() if len(out) else 0:,} asks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
