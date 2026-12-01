T6: Gradient-boosted model: training and tuning

## Goal

Train LightGBM models that predict mid-price changes from the T3 features, tuned only on validation days, and compare them fairly with the linear baseline.

## Steps

1. Add `lightgbm` to `requirements.txt`. Create `src/ofi/models/gbm.py`:
   - `fit_gbm(train, valid, features, target, params)` with early stopping on the validation set
   - one model per horizon (start with 100 ms and 1 s, then all)
   - wraps the model so `evaluate()` scores it unchanged (`.predict(X)`)
2. **Targets:** regression on `ret_<h>ms` (main). Optionally a 3-class model (down / flat / up), since most short-horizon labels are exactly 0.
3. **Tuning:** a small search (learning rate, number of leaves, min data in leaf, feature fraction) using walk-forward validation folds from T4. Record every trial. **Never look at test days.**
4. **Train the final models** on train + validation days with the chosen settings; save them to `models/gbm_<h>ms.txt` with a JSON of settings, features and training days (git-ignored, or attached to a release).
5. Feature importance (gain and SHAP) per horizon.
6. Score on test days with `evaluate()`, side by side with T5.
7. Write up **experiment E5** on the site.

## Done when

- [ ] Tuning log and chosen settings recorded
- [ ] Final models trained and saved, each with its settings file
- [ ] Test-day results per horizon next to the linear baseline
- [ ] Feature importance plots; E5 on the site
