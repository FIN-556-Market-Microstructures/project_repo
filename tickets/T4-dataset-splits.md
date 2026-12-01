T4: Dataset assembly, splits and the extended evaluation harness

## Goal

One function that loads the gold feature files and returns leak-free train / validation / test sets, plus an evaluation harness that every model uses unchanged.

## Steps

1. `src/ofi/dataset.py`:
   - `load_days(days, features, horizon, sample_every=None)` loads the gold files through `streamer.stream()`, with optional subsampling (event-time data can be tens of millions of rows per day)
   - **walk-forward splits by whole day:** e.g. train on days 1–10, validate on 11–13, test on 14–17; then roll forward. Never random.
   - **embargo:** drop the last `max horizon` (5 s) of each training day's rows whose labels reach past the split boundary
   - scaling (for the linear model) fit on **train only**
2. Freeze the test days now and write them down. Nobody tunes on them (T6 uses validation only).
3. Extend `src/ofi/evaluation.py`:
   - metrics per horizon and **per day** (mean and spread across days)
   - existing metrics: out-of-sample R², hit rate on non-zero moves, correlation, zero share
   - new: hit rate on moves **larger than half the spread** (what matters for trading later)
4. Tests: no day appears in two splits; embargo removes the right rows; scaler never sees validation/test data.

## Done when

- [ ] `load_days` + splits work on synthetic and real data
- [ ] Test days frozen and recorded in the issue and on the experiments page
- [ ] Per-day metrics in `evaluate()`; existing baseline still runs
