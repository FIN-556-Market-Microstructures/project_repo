T1: Order book reconstruction (messages → book)

## Goal

Rebuild the full limit order book from the `messages` table, event by event, and output the top 5 levels per side (the `book` table in `docs/schema.md`). Every feature and model depends on this.

## Why event by event

OFI is a flow: the sum of each event's contribution. At the NVDA open there are ~50 events per millisecond (E1). Comparing 1 ms snapshots would hide orders added and cancelled within the same millisecond. So we maintain the book continuously and emit a snapshot **every time the top 5 levels change**. Clock-time samples can still be taken later (T3) without losing information.

## Steps

1. `src/ofi/book.py` with a `Book` class:
   - live orders: `order_id → (side, price, remaining size)`
   - price levels per side: `price → total size`, with fast access to the best 5
   - `apply(message)` for each `msg_type`, as in the effect table in `docs/schema.md`:
     - `ADD`, `ADD_MPID`: add
     - `EXECUTE`, `EXECUTE_PRICE`, `CANCEL`: reduce by `size` (remove at 0)
     - `DELETE`: remove
     - `REPLACE`: remove `orig_order_id`, add `order_id` (same side, new price/size)
     - `TRADE`, `CROSS_TRADE`, admin: no change
2. `rebuild(messages_batches) -> book batches`: stream in, emit one `book` row each time the top 5 change, with the message's `ts_ns` (and `capture_ts_ns` if present).
3. **Unknown orders.** Executes, cancels and deletes for orders added before the data starts can't be applied. Count them, skip them, and report the count. They should be ~0 when parsing from the session open (T2).
4. **Sanity checks**, counted and reported: crossed book (best bid ≥ best ask), negative sizes, unknown order ids.
5. CLI: `python -m ofi.book data/silver/nvda_20250203_messages.parquet --out data/silver/nvda_20250203_book.parquet`
6. Log speed (messages/s) for the compiled-package decision later.

## Tests

- **Golden test:** rebuild from `data/synthetic/nvda_messages.parquet` and match `data/synthetic/nvda_book.parquet` exactly at every snapshot time. The synthetic book is sampled every 1 ms after each event, so compare at those `ts_ns`.
- Hand-written cases: partial execute, replace to a new price, delete of the last order at a level, a level beyond 5 moving into view.
- Unknown-order handling is counted, not crashed on.

## Done when

- [ ] Golden test passes on synthetic data
- [ ] Hand-written edge cases pass
- [ ] Runs on one real 10-minute file (the E1 file) with crossed-book and unknown-order counts reported
- [ ] Speed measured and noted in the PR
