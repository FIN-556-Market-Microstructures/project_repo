---
name: microstructure-lab
description: Tools and checklists for honest research on order book (limit order book, tick, Level 2/3, ITCH, market-by-order) data. Use when the user wants to rebuild an order book from messages, compute order flow imbalance (OFI) or queue imbalance features, evaluate a short-horizon (milliseconds to seconds) price forecast, check whether a signal can pay the spread, simulate whether posted limit orders would have filled (queue position, adverse selection, markouts), or review a high-frequency / market-making backtest for look-ahead, latency, cost and fill-assumption errors.
---

# Microstructure lab

Tested tools from a study of order flow imbalance and short-term price
prediction on NVDA (Nasdaq ITCH, 61 days), plus the lessons it taught. The
central lesson: **short-horizon price moves are predictable, but that rarely
makes them tradable.** Help the user find out which is true for their idea,
with numbers.

## Setup

Python 3.9+ with `numpy`, `pandas`, `pyarrow` (`pip install -r requirements.txt`
in this folder). `scipy` is optional. Run scripts from this folder:
`python scripts/<name>.py --help`. They find the library code in `lib/` by
themselves.

## Tools

| Script | Does |
|---|---|
| `scripts/rebuild_book.py` | Order-by-order messages → top-5 book after every change, plus data quality counts (crossed books, unknown orders) |
| `scripts/make_features.py` | Book (+ trades) → features and labels: OFI at 5 levels × 4 windows, queue/depth imbalance, spread, signed volume, activity, volatility; labels `ret_<h>ms` and `next_dir`. Clock (`--sample 100ms`) or event (`--sample event`) sampling |
| `scripts/evaluate_forecast.py` | Out-of-sample forecast → markdown report: R² vs training mean, hit rate, Diebold-Mariano (Newey-West), per-day wins, whole-day bootstrap, by time of day, "can it pay the half spread?". `--kind prob` for P(up) forecasts: log loss skill, AUC, calibration |
| `scripts/make_orders.py` | A schedule of posted orders at the best bid/ask with feed and order latency, optionally steered by a forecast: the input for the simulator |
| `scripts/simulate_fills.py` | Queue-position fill simulator for posted limit orders: fills, wait, share filled by trade-through, edge at fill and markouts (adverse selection) |

Data format and how to convert ITCH, LOBSTER or other feeds:
[references/data-format.md](references/data-format.md).

## Workflows

### Explore a dataset or a signal

1. Convert to the messages table if needed, then `rebuild_book.py`. Check the
   quality summary: unknown orders and crossed books should be ~0. If not, fix
   the conversion before anything else.
2. `make_features.py` per day (one file per day). Split **by whole days in time
   order**: train, then validation, then test.
3. Fit the user's model on train, choose settings on validation, predict test.
4. `evaluate_forecast.py` on the test rows, with `--train-mean` (or
   `--base-rate`) from the training rows and `--spread-col spread`.
5. Interpret using [references/evaluation.md](references/evaluation.md), and
   compare magnitudes with [references/case-study-nvda.md](references/case-study-nvda.md).

### Can this signal make money?

- **Taking liquidity:** read the half-spread check in `evaluate_forecast.py`.
  If the realised move in the forecast's direction is below half the spread
  even for the most confident forecasts, crossing the spread loses before
  fees. Say so plainly.
- **Making liquidity:** `make_orders.py` (no signal = benchmark; `--signal` to
  steer it), then `simulate_fills.py --book` for each. Compare **per share**
  and at equal volume, and include a random control that skips the same share
  of orders. See [references/fill-simulator.md](references/fill-simulator.md).

### Review someone's backtest

Read the code and go through every item in
[references/backtest-pitfalls.md](references/backtest-pitfalls.md): timing and
latency, in-sample choices, spread and fees, queue position and adverse
selection, equal-volume comparison, benchmarks, significance by day. Report
each item as OK / problem / unknown with the evidence, estimate the size of
each bias, and rerun the parts you can (e.g. their orders through
`simulate_fills.py`). Lead with the verdict: does it still make money?

## Quick start on the bundled synthetic data

`assets/synthetic/` holds 10 seconds of **generated** NVDA-like messages,
book and trades (not real data), for trying the tools:

```bash
python scripts/rebuild_book.py assets/synthetic/messages.parquet --out out/book.parquet
python scripts/make_features.py --book out/book.parquet --trades assets/synthetic/trades.parquet \
    --out out/features.parquet --sample 10ms
python scripts/make_orders.py --book out/book.parquet --out out/orders.csv --every-ms 200
python scripts/simulate_fills.py --messages assets/synthetic/messages.parquet \
    --orders out/orders.csv --book out/book.parquet
```

The synthetic generator executes orders at random rather than first-come,
first-served, so the simulator reports many priority violations on it. Real
Nasdaq data shows ~4%.

## Ground rules

- Never claim a strategy is profitable without costs, latency and (for
  posted orders) queue position in the test.
- Per-day results over pooled p-values; one test set, used once.
- Market data is usually licensed: don't upload it anywhere or paste raw rows
  into reports; aggregate results are fine.
- When the answer is "predictable but not tradable", say it clearly and show
  the numbers that make it so. That is a useful result.
