T5: Linear OFI baseline on real NVDA data

## Goal

Answer the first research question with the simplest model: does OFI predict NVDA mid-price changes out of sample, and at which horizons? This is the benchmark the GBM must beat.

## Steps

1. **Replicate Cont, Kukanov & Stoikov (2014) as a sanity check:** regress mid-price change on OFI over fixed intervals (e.g. 1 s, 10 s). The contemporaneous R² should be high (they report roughly 65% on average). If it isn't, something upstream is wrong.
2. **Predictive regressions** per horizon (10 ms … 5 s), using the existing `fit_linear` (OLS, Newey-West standard errors):
   - OFI only (level 1)
   - OFI multi-level + queue imbalance
   - all T3 features (Ridge or Lasso if the features are highly correlated; regularisation strength chosen on validation days)
3. Score with `evaluate()` on validation, then **once** on test days.
4. Plots: R² and hit rate vs horizon; OFI coefficient and t-stat vs horizon.
5. Write up **experiment E4** on the site.

## Done when

- [ ] Contemporaneous replication done and roughly matches the paper (or the gap is explained)
- [ ] Predictive results table per horizon × feature set, validation and test
- [ ] E4 on the site with the table and plots
