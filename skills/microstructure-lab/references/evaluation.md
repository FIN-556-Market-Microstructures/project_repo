# Evaluating short-horizon forecasts

Rules for testing whether a forecast of the next few milliseconds to seconds
is real. Each comes from a mistake that is easy to make with tick data.

## 1. Split by whole days, in time order

- Train on the earliest days, choose settings (tuning, thresholds, which model)
  on the next days, and test **once** on the last days. Never shuffle rows:
  rows a few ms apart share most of their information, so a shuffled test set
  is mostly copies of the training set.
- If you looked at the test results and then changed anything, that test set
  is now a validation set. Say so.
- Fit scalers, tercile cut points, clipping limits and the benchmark mean on
  the **training** rows only.

## 2. Use the right benchmark

- **R² against the training mean** (out-of-sample R²), not against the test
  mean. With labels mostly zero, the difference matters.
- Most mid changes over 10–100 ms are exactly zero (90%+ for a large-tick
  stock). R² stays small even for a useful signal: 1–2% at 10 ms is a strong
  result for a single stock. Don't compare it with daily-return R²s.
- **Hit rate only on rows where the mid moved**, otherwise a forecast of
  "no move" looks perfect or terrible depending on the convention.
- For probabilities: log loss and its skill against the training base rate
  (share of up moves), AUC, and calibration (do 70% forecasts go up 70% of
  the time?). Accuracy alone hides overconfidence.

## 3. Test significance the way the data is dependent

- Labels over overlapping horizons are autocorrelated: a 1 s label sampled
  every 100 ms overlaps 9 neighbours. Plain t-tests overstate significance.
- **Diebold-Mariano** on the per-row loss difference with a **Newey-West**
  variance. Lags should be at least horizon / sampling step; more is safer.
- **Per-day test:** one loss difference per day, t-test across days, and
  count the days each model wins. This is robust to any dependence within a
  day. "Better on 20 of 21 days" is easier to believe than any p-value.
- **Whole-day bootstrap** for intervals on R² and on the difference between
  models: resample days with replacement.
- When comparing many models, horizons or settings, expect some to look
  significant by chance. Pre-register the main comparison.

`scripts/evaluate_forecast.py` does all of the above.

## 4. Break it down

- By time of day (first 30 minutes, midday, last 30 minutes), spread (1 tick
  vs wider), volatility and activity (terciles with cut points from the
  training days), and by day. A signal that only works at the open, or on one
  unusual day, isn't the same signal.
- By sampling: clock time (every 100 ms) vs event time (at book changes). The
  same features predict far better measured right after book events. Neither
  is wrong, but they answer different questions, and a strategy acts at the
  times it actually decides.

## 5. Check the size before calling it tradable

- A forecast in dollars must be compared with costs: crossing the spread costs
  half the spread on entry and on exit, plus fees. If the realised move in the
  forecast's direction, even for the most confident 0.1% of forecasts, is
  below half the spread, a strategy that crosses the spread loses money before
  fees. `evaluate_forecast.py --spread-col spread` prints this check.
- Predictable is not tradable: posting quotes instead avoids paying the spread
  but meets adverse selection. Simulate it with `simulate_fills.py`
  ([backtest-pitfalls.md](backtest-pitfalls.md)).

## No-look-ahead checklist for features

- Every feature at time t uses data with timestamp ≤ t (trailing windows
  `(t − w, t]`). Labels look forward from t and are never used as features.
- Clock-sampled rows use the **last book state at or before** the grid time,
  not the next one.
- Labels that run past the close (or the end of the data) are blank, not
  zero.
- Rolling statistics (z-scores, volatility normalisation) use past values
  only, or training-day values.
- If you trade on it: the decision time is when you **received** the data
  (`capture_ts_ns`) plus reaction time, not the exchange timestamp.
