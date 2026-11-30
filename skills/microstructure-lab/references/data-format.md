# Data format

All scripts read three tables, as `.parquet` or `.csv`, sorted by `ts_ns`. Rows
with the same `ts_ns` keep the exchange's original order.

## Units

| What | Unit |
|---|---|
| Time | **integer nanoseconds since the Unix epoch, UTC** (`int64`). `ts_ns` is the exchange timestamp. Never store it as a float: float64 can't hold nanosecond timestamps exactly |
| Prices | dollars (`float64`), e.g. `130.02`. The scripts convert to integer 1/10,000 $ internally so comparisons are exact |
| Sizes | shares (integer) |
| Side | `B` buy, `S` sell |

Regular hours are taken as 09:30–16:00 **New York time** (daylight saving is
handled). Features and labels are only produced for those hours unless you
pass `--all-hours`.

## messages (order by order, input to `rebuild_book.py` and `simulate_fills.py`)

| Column | Meaning |
|---|---|
| `ts_ns` | exchange timestamp |
| `symbol` | ticker |
| `msg_type` | see below |
| `order_id` | exchange order reference; for `REPLACE`, the **new** id |
| `side` | `B`/`S` of the resting order |
| `price` | dollars |
| `size` | shares added, executed or cancelled (blank for `DELETE`) |
| `orig_order_id` | for `REPLACE`: the order being replaced |
| `capture_ts_ns` | optional: when **you** received the message. Needed for realistic latency |

| `msg_type` | Effect on the book |
|---|---|
| `ADD`, `ADD_MPID` | new resting order |
| `EXECUTE` | `size` shares of the resting order traded at its price |
| `EXECUTE_PRICE` | the same, at the different `price` given |
| `CANCEL` | `size` shares removed (partial cancel) |
| `DELETE` | order removed entirely |
| `REPLACE` | `orig_order_id` removed; new order `order_id` at `price`, `size`, same side; **loses time priority** |
| `TRADE` | execution against a hidden order: no change to the visible book |
| `CROSS_TRADE`, `BROKEN_TRADE`, `SYSTEM_EVENT`, `TRADING_ACTION` | no book change |

The data must start before the first order you care about was added (ideally
at the feed's start of day, 04:00 for Nasdaq), or executions and cancels of
unknown orders appear. `rebuild_book.py` counts them as "unknown orders":
anything above ~0% means the queue sizes are too small.

## book (output of `rebuild_book.py`, input to `make_features.py`)

`ts_ns`, `symbol`, `bid_px_1..5`, `bid_sz_1..5`, `ask_px_1..5`, `ask_sz_1..5`:
one row each time the top 5 levels change, best level first. Missing levels
are blank.

If you only have a snapshot book (e.g. top of book every 100 ms) you can still
use `make_features.py`, but OFI between snapshots is lost, and
`simulate_fills.py` can't run: queue position needs order-level messages.

## trades (optional input to `make_features.py`)

`ts_ns`, `symbol`, `price`, `size`, `aggressor_side` (`B` = a buyer hit the
ask, `S` = a seller hit the bid, blank if unknown). From messages, an executed
resting **sell** means the aggressor was a **buyer**.
`make_features.py --trades-from-messages messages.parquet` derives it.
Hidden-order `TRADE`s get a blank aggressor side: Nasdaq reports them all as
`B`, so the reported side carries no information.

## Mapping other sources

Write a small converter to the messages table, then check it by rebuilding the
book. Crossed books, unknown orders or negative sizes mean the mapping is wrong.

- **Nasdaq TotalView-ITCH 5.0:** A/F → `ADD`/`ADD_MPID`, E → `EXECUTE`,
  C → `EXECUTE_PRICE`, X → `CANCEL`, D → `DELETE`, U → `REPLACE`,
  P → `TRADE`, Q → `CROSS_TRADE`, B → `BROKEN_TRADE`. Prices are 1/10,000 $.
  The ITCH timestamp is nanoseconds since midnight New York time: add the
  date's midnight in UTC nanoseconds.
- **LOBSTER** (message file): type 1 → `ADD`, 2 → `CANCEL`, 3 → `DELETE`,
  4 → `EXECUTE`, 5 → `TRADE` (hidden), 6 → `CROSS_TRADE`, 7 → halt (no book
  change). Direction 1 = buy order (`B`), −1 = sell (`S`). The price is in
  1/10,000 $. The time is seconds after midnight (New York) with decimals:
  convert to integer ns carefully, as the decimals carry nanoseconds. LOBSTER
  has no replaces: a modification is a cancel or delete plus an add.
- **Other market-by-order feeds** (e.g. vendors' MBO schemas): map add / cancel
  (check whether the size is the amount removed or the amount left) / modify
  (treat a price change or size increase as `REPLACE`, which loses priority;
  check the venue's rules for size decreases) / fill. Then run the book check.
- **Futures and other venues:** the queue rules in
  [fill-simulator.md](fill-simulator.md) assume price-time priority (first
  come, first served). Some markets use pro-rata matching, where these fills
  are wrong.
