T8: Signal export for the backtest

## Goal

Hand the final backtest everything it needs in one documented file, so it can start without touching model code.

## Steps

1. `src/ofi/signals.py`: run the saved models (T5 linear, T6 GBM) on the test days and write `data/signals/nvda_<YYYYMMDD>_signals.parquet` with one row per observation:

| Column | Meaning |
|---|---|
| `ts_ns` | exchange time of the observation |
| `capture_ts_ns` | when we would have seen it: the earliest a trader could act |
| `symbol` | ticker |
| `bid_px_1`, `bid_sz_1`, `ask_px_1`, `ask_sz_1` | best quotes at t (for fills and costs) |
| `mid`, `spread` | at t |
| `pred_<model>_<h>ms` | predicted mid change in dollars, per model and horizon |
| `p_up_<model>` | (T7b, event-time file) probability that the next mid change is up |
| `ret_<h>ms` | realised change (for checking only; the backtest must not trade on it) |

2. Add a "Signals" table to `docs/schema.md` and a `models.json` recording each model's version, training days and features.
3. Test: no prediction uses data after its `ts_ns`. Re-run on one day and check the output is identical.
4. Note in the issue: final backtesting (fees, slippage, latency, queue position) is the next and last piece, and it starts from these files.

## Done when

- [ ] Signal files for every test day
- [ ] Signals table documented in `docs/schema.md`; `models.json` written
- [ ] Reproducibility and no-look-ahead checks pass
