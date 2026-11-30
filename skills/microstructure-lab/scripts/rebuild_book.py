#!/usr/bin/env python3
"""Rebuild the top 5 levels of the order book from order-by-order messages.

Input: a messages table (references/data-format.md), e.g. parsed Nasdaq ITCH.
Output: one book row every time the top 5 levels change, plus a quality
summary (crossed/locked books, unknown orders) to check the data.

    python scripts/rebuild_book.py messages.parquet --out book.parquet
    python scripts/rebuild_book.py assets/synthetic/messages.parquet --out /tmp/book.parquet
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib  # noqa: E402


def main(argv=None) -> int:
    _lib.utf8_stdout()
    _lib.setup()
    import pandas as pd
    from ofi.book import BookStats, rebuild
    from streamer import stream

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("messages", nargs="+", help="messages file(s) or folder (.parquet or .csv)")
    ap.add_argument("--out", required=True, help="output book table (.parquet or .csv)")
    ap.add_argument("--symbol", help="comma-separated tickers to keep")
    args = ap.parse_args(argv)

    syms = [s.strip() for s in args.symbol.split(",")] if args.symbol else None
    stats = BookStats()
    parts = list(rebuild(stream(args.messages, batch_size=500_000, symbol=syms), stats))
    if not parts:
        print("error: no book rows (no ADD messages?)", file=sys.stderr)
        return 2
    book = pd.concat(parts, ignore_index=True)
    _lib.write_any(book, args.out)
    print(f"wrote {args.out}: {len(book):,} book rows\n")
    print(stats.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
