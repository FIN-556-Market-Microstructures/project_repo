T7: Model evaluation and robustness

## Goal

Show whether the results are real and stable: is the GBM's edge over the linear model statistically significant, and does it hold across days, times of day and market conditions?

## Steps

1. **Significance:**
   - Diebold-Mariano test of linear vs GBM squared errors per horizon, with HAC standard errors
   - day-level block bootstrap confidence intervals for the out-of-sample R²
2. **Stability:** metrics per test day. Does the edge hold on most days, or come from one or two?
3. **Regimes:** results split by
   - time of day (open / midday / close)
   - spread (1 tick vs wider)
   - volatility (terciles of `vol_1s`)
   - activity (terciles of `n_events_1s`)
4. **Sensitivity:**
   - event-time vs clock-time sampling
   - OFI window lengths
   - dropping the first and last 5 minutes
5. **Economic sense check (not a backtest):** what share of predictions call a move larger than half the spread, and how accurate are those? This tells the backtest whether there's anything to trade.
6. Write up **experiment E6** on the site, plus a short summary for the final report.

## Done when

- [ ] DM tests and bootstrap intervals per horizon
- [ ] Per-day and per-regime result tables
- [ ] Sensitivity results
- [ ] E6 on the site with a plain-language summary of what holds up
