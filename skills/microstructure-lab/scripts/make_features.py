#!/usr/bin/env python3
"""Order flow features and forward labels for one trading day.

Input: a book table (from rebuild_book.py or your own) and optionally trades.
Output: one row per observation with
    - OFI (Cont, Kukanov & Stoikov 2014) at 5 levels, summed over 10 ms, 100 ms, 1 s, 5 s
    - queue imbalance, depth imbalance, spread, signed trade volume, activity, volatility
    - labels: ret_<h>ms = mid(t + h) - mid(t) in dollars; next_dir (+1/-1) and
      next_dt_ms (direction of and time to the next mid change)
Every feature uses data at or before t only; labels look forward.

    python scripts/make_features.py --book book.parquet --trades trades.parquet \
        --out features.parquet --sample 100ms
    # trades can be derived from a messages file:
    python scripts/make_features.py --book book.parquet --trades-from-messages messages.parquet ...
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib  # noqa: E402


def main(argv=None) -> int:
    _lib.utf8_stdout()
    _lib.setup()
    from ofi.features import build_features, feature_columns

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--book", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--trades", help="trades table (ts_ns, price, size, aggressor_side)")
    g.add_argument("--trades-from-messages", help="derive trades from this messages table")
    ap.add_argument("--out", required=True, help="output .parquet or .csv")
    ap.add_argument("--sample", default="100ms",
                    help='"event" (every book change) or a clock step: 10ms, 100ms, 1s (default 100ms)')
    ap.add_argument("--horizons", nargs="+", type=int, default=[10, 50, 100, 500, 1000, 5000],
                    help="label horizons in ms")
    ap.add_argument("--all-hours", action="store_true",
                    help="keep rows outside 09:30-16:00 New York time (default: regular hours only)")
    ap.add_argument("--keep-every", type=int, default=1,
                    help="keep every n-th row after labelling (labels still use every event)")
    args = ap.parse_args(argv)

    book = _lib.load(args.book)
    trades = None
    if args.trades:
        trades = _lib.load(args.trades)
    elif args.trades_from_messages:
        trades = _lib.load(args.trades_from_messages, table="trades")
    f = build_features(book, trades, sample=args.sample, horizons_ms=args.horizons,
                       regular_hours=not args.all_hours)
    if args.keep_every > 1:
        f = f.iloc[::args.keep_every].reset_index(drop=True)
    if f.empty:
        print("error: no rows. Is the data inside 09:30-16:00 New York time? Try --all-hours.",
              file=sys.stderr)
        return 2
    _lib.write_any(f, args.out)
    feats = feature_columns(f)
    labels = [c for c in f if c.startswith("ret_")]
    print(f"wrote {args.out}: {len(f):,} rows, {len(feats)} features, labels {labels + ['next_dir']}")
    if trades is None:
        print("note: no trades given, so signed_vol_* and n_trades_* are all zero")
    for c in labels:
        s = f[c].dropna()
        print(f"  {c}: {len(s):,} rows, {(s == 0).mean():.0%} exactly zero, std {s.std():.5f} $")
    return 0


if __name__ == "__main__":
    sys.exit(main())
