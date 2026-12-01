# Ticket plan: from raw data to trained, tested models

Paste each `T*.md` file into a new GitHub issue (title = the file's first
line). Work them in order; each ticket's output is the next one's input.
Everything up to and including trained, evaluated models is covered, then
T8 hands the backtest a clean signal file and T9 runs the backtest (E7).

```
T0 merge schema ─► T1 book rebuild ─► T2 real data ─► T3 features + labels ─► T4 datasets + splits
                                                                                   │
      T8 signal export ◄── T7b direction model ◄── T7 evaluation ◄── T6 GBM ◄── T5 linear baseline
            │
            ▼
    T9 backtest (E7a taker, E7b fill simulator, E7c quoting with/without signal)
            │
            ▼
    T10 event-time quoting (E12, uses E10 probabilities)
            │
            ▼
    T11 second stock (whole pipeline, compared with NVDA)
```

| # | Ticket | Depends on | Output | Size |
|---|---|---|---|---|
| T0 | Merge the shared schema (Ticket 2 branch) | — | `docs/schema.md` on `main` | 0.5 day |
| T1 | Order book reconstruction | T0 | `src/ofi/book.py`: messages → book | 2–3 days |
| T2 | Real NVDA data pipeline (study days) | T1 | `data/silver/`: messages, trades, book per day + quality report (E3) | 2–3 days |
| T3 | Features and labels | T1 (T2 for real data) | `src/ofi/features.py`, `data/gold/features_*.parquet` | 3 days |
| T4 | Dataset assembly, splits, scaling | T3 | `src/ofi/dataset.py`, walk-forward splits, extended `evaluate()` | 1–2 days |
| T5 | Linear baseline on real data | T4 | results table + plots (E4) | 1–2 days |
| T6 | Gradient-boosted model: training and tuning | T4, T5 | trained LightGBM models per horizon (E5) | 3 days |
| T7 | Model evaluation and robustness | T5, T6 | significance tests, regime/time-of-day breakdowns (E6) | 2 days |
| T7b | Event-time direction model: P(next mid move is up) | T7 | probability signal, calibration, E10 | 2 days |
| E10 | Run E10 and export its probabilities (runbook: setup, Box, run, upload) | T7b code (on `main`) | `results/e10`, E10 models, `*_event10_signals.parquet` | ~3 h of runs |
| T8 | Signal export for the backtest | T6, T7, T7b | `data/signals/` + documented contract | 1 day |
| T9 | Backtest: taker strategy, order-level fill simulator, signal-steered quoting (E7) | T8 (E10 optional) | P&L, markouts, S1 − S0 significance (E7) | ~1–2 days of runs |
| T10 | Event-time quoting with the E10 probabilities (E12): train-only E10 models, decisions at book events, random control, zero-latency bound | T9, E10 | S1e vs S0e at equal volume and vs random; fills avoided vs E11's bar; accuracy by time to next move | ~2 days build + runs |
| T11 | The whole study for a second stock (`run_stock.py`, `compare_stocks.py`) | T0–T10 | E3–E12 for another ticker; comparison with NVDA | pipeline built; runs take ~1 day |

Rules that apply to every ticket:
- Read data through `streamer.stream()`, write in the [shared schema](../docs/schema.md).
- Build and test on synthetic data first, then run on real data on the VM.
- Never split randomly: split by whole days, in time order.
- Every result that matters goes on the [Experiments](../docs/experiments.md) page.
- Never commit data except the small files in `data/synthetic/`.

## Status (December 2026)

| Ticket | Status |
|---|---|
| T0–T8 | Done |
| T7b / E10 | Done: run on the course VM (#43), probabilities in the signal files (#50) |
| T9 (E7a–c) | Done; its event-time follow-up moved to T10 |
| E11 (break-even map) | Done (no ticket: built from the E7 results) |
| T10 (E12) | Done: step 0, event-time quoting backtest, run and write-up |
| T11 | Pipeline built and tested; not run |
