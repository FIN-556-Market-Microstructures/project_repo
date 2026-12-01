T3: Features and labels

## Goal

Turn `book` + `trades` into a features table: one row per observation, with OFI and related predictors known at time t, and future mid-price changes as labels. This is the input to every model.

## Sampling (decide and document)

- **Default: event time.** One row per top-of-book change.
- **Option: clock time** (e.g. every 10 ms or 100 ms), for a smaller dataset and fixed horizons.
- Both must work from the same code: `build_features(book, trades, sample="event" | "10ms")`.

## Features (all computed only from data at or before t)

| Feature | Definition |
|---|---|
| `ofi_l1_<w>` | level-1 OFI summed over a lookback window w ∈ {10 ms, 100 ms, 1 s, 5 s} (Cont, Kukanov & Stoikov 2014) |
| `ofi_l<k>_<w>` | same at levels 2–5, or integrated multi-level OFI |
| `queue_imb` | (bid_sz_1 − ask_sz_1) / (bid_sz_1 + ask_sz_1) |
| `depth_imb_5` | same over the top 5 levels |
| `spread` | ask_px_1 − bid_px_1 (in ticks) |
| `trade_sign_<w>` | signed trade volume over window w (from `aggressor_side`; unknown counts as 0) |
| `n_events_<w>` | number of book events in window w (activity) |
| `vol_<w>` | realised volatility of mid changes over window w |
| `tod` | time of day (minutes since 09:30 ET) |

Add each feature name to `FEATURE_COLS` in `src/ofi/schema.py`.

## Labels

- `ret_<h>ms` = mid(t + h) − mid(t), in dollars, for h ∈ `HORIZONS_MS` (10, 50, 100, 500, 1000, 5000). The future mid is the last book state at or before t + h (as-of lookup).
- Also store `mid`, `spread` at t: the backtest and the cost analysis need them.
- Drop rows where t + h falls after 16:00 ET.

## Rules

- **No look-ahead:** features use rows at or before t only. Write a test that shifts future data and checks the features don't change.
- Restrict to regular hours: 09:30–16:00 ET. Optionally drop the first and last 5 minutes (auction effects), as a flag.
- Keep `ts_ns` and `capture_ts_ns` in the output.

## Steps

1. `src/ofi/features.py`: `build_features(...)`, plus a CLI writing `data/gold/features_nvda_<YYYYMMDD>.parquet`.
2. Tests on synthetic data:
   - OFI matches `ofi_l1` from the generator's raw snapshot CSV at each step
   - hand-checked windows
   - the no-look-ahead test
3. Run on all study days (T2). Report rows per day and memory/time.
4. Update `src/ofi/schema.py` and the features section of the guide.

## Done when

- [ ] Features + labels built for synthetic data, tests pass (including no look-ahead)
- [ ] Gold feature files exist for every study day
- [ ] Feature list documented in `src/ofi/schema.py` and the guide
