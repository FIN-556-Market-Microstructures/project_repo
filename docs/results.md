# Results

What each experiment found. How each one was run (data, commands) is on the
[Experiments](experiments.md) page. The backtest (E7) is complete for the
100 ms signals. The event-time direction model (E10) is done and its
probabilities are in the signal files. The break-even map (E11) shows what
it would take for the strategies to pay, and event-time quoting (E12) tests
the E10 signal where it should help most.

## Key findings so far

| Area | Finding | Experiment |
|---|---|---|
| Data | **61 complete trading days** of Nasdaq NVDA data (3 Feb – 30 Apr 2025): 671M order-book messages, 29.3M trades | [E3](#e3-real-data-quality-study-days) |
| Data quality | Every day clean: 0 orders with missing side, 0 crossed books, 0 missing files or feed gaps | [E3](#e3-real-data-quality-study-days) |
| Latency | Capture time runs a stable **~167 µs** behind exchange time (NY4 ↔ Carteret), every day | [E1](#e1-streamer-on-real-nvda-data), [E3](#e3-real-data-quality-study-days) |
| Trade direction | **~20% of trades** are hidden-order trades whose aggressor side Nasdaq doesn't report | [E3](#e3-real-data-quality-study-days) |
| Regime | **7–10 April 2025** (tariff selloff) has up to 3.6× the usual activity | [E3](#e3-real-data-quality-study-days) |
| Tooling | The C++ parser gives identical output to the Python reference and is **16× faster** | [E8](#e8-c-vs-python-itch-parser) |
| OFI | Order flow imbalance explains same-second price moves strongly (**corr +0.63**), reproducing Cont, Kukanov & Stoikov | [E9](#e9-features-on-real-data-build-and-sanity-check) |
| OFI, all 29 training days | Same-interval R² averages **0.30** (level 1) and **0.44** (all 5 levels) at 1 s, **0.42 / 0.55** at 10 s | [E4](#e4-linear-ofi-baseline-on-real-nvda) |
| Prediction: OFI alone | Highly significant (Newey-West t up to 43) but tiny out of sample: April R² **≤ 0.05%** (one OFI) to **0.5%** (all OFI levels) | [E4](#e4-linear-ofi-baseline-on-real-nvda) |
| Prediction: all features | Linear model on all 38 features: April R² **1.2–1.4%** at 10–100 ms, positive on **every** April day; hit rate **66%** at 10 ms, fading to 52% at 5 s | [E4](#e4-linear-ofi-baseline-on-real-nvda) |
| Tradability (first look) | Predicted moves are ~10× smaller than actual ones and almost never exceed half the spread, so a linear signal alone rarely justifies crossing the spread | [E4](#e4-linear-ofi-baseline-on-real-nvda) |
| Regime | The edge roughly halves during the 7–10 April tariff shock (R² 0.9% vs 2.2% at 100 ms) but stays positive | [E4](#e4-linear-ofi-baseline-on-real-nvda) |
| Nonlinear model | LightGBM beats the linear model at every horizon up to 1 s, on **every** April day up to 500 ms: R² **2.1%** vs 1.2% at 10 ms, 1.8% vs 1.4% at 100 ms; hit rate **68%** at 10 ms. No gain at 5 s | [E5](#e5-gradient-boosted-model-vs-linear) |
| What drives it | **Queue imbalance** at the best quotes carries 34–52% of the model's split gain; OFI features together 20–40%, mostly at the shortest horizons; recent volatility and activity next | [E5](#e5-gradient-boosted-model-vs-linear) |
| Tradability (GBM) | Still almost no predictions above half the spread (≤ 0.02% of rows): the nonlinear model sharpens direction, not size | [E5](#e5-gradient-boosted-model-vs-linear) |
| Significance | GBM's edge over linear is significant at every horizon up to 1 s (Diebold-Mariano t 7–52; day-bootstrap interval for the R² gain excludes zero; better on 20–21 of 21 days). Not at 5 s | [E6](#e6-evaluation-and-robustness) |
| Where it works | Predictability is highest at a **1-tick spread** and in calm, quiet markets; weakest in the first 30 minutes and when the spread is wide. GBM beats linear in **every** regime up to 1 s | [E6](#e6-evaluation-and-robustness) |
| OFI windows | Only the **10 ms** OFI window adds anything beyond the other features; longer windows add nothing | [E6](#e6-evaluation-and-robustness) |
| Sampling | Sampling at book events instead of every 100 ms gives much higher R² at 10 ms (5.8% vs 1.1%, linear), but a model must be trained on the sampling it is used on | [E6](#e6-evaluation-and-robustness) |
| Tradability (sense check) | Even the 0.1% most confident predictions are followed by moves averaging **under half the spread** (0.2–0.7× at 10 ms–1 s): crossing the spread on this signal loses money before fees | [E6](#e6-evaluation-and-robustness) |
| Backtest: crossing the spread | **Every** setting loses on **every** April day (0 of 630 model-days positive): the trades capture 0.1–0.5¢ per share of real move, but crossing in and out costs 1.6–3.0¢ plus 0.6¢ of fees. Even perfect foresight loses at 10 ms unless it trades only the largest moves | [E7a](#e7a-crossing-the-spread) |
| Fill simulator | Matches the rebuilt book exactly (63,918 of 63,918 queue sizes, 0 impossible fills, 32 days) | [E7b](#e7b-fill-simulator) |
| Posting without a signal | A quote at the best price fills 82% of the time within 10 s, but the price then moves against it: it earns +0.35¢ of half spread and ends **−0.42¢** per share a second later, on every one of 32 days. With a $0.0020 rebate that's still **−0.21¢**: plain quoting loses; the signal has to avoid enough bad fills | [E7b](#e7b-fill-simulator) |
| Quoting, no signal | Quoting the best bid and ask all day loses **−$15,400 per April day** (−0.29¢ per share on 5.2M shares; every day negative): the $0.0020 rebate covers less than half of the adverse selection. Still negative with the best-tier rebate, zero latency or any setting tested | [E7c](#e7c-quoting-with-vs-without-the-signal) |
| Quoting with the signal | Withdrawing the side the forecast says will be picked off cuts the loss by $5,400–7,300 a day (every day, t ≈ 5), but **only by trading 40–50% less**: per share it loses the same, and its fills are no better. At equal volume the signal adds nothing | [E7c](#e7c-quoting-with-vs-without-the-signal) |
| Direction at book events | The direction of the next mid change is predictable at every book event: April accuracy **61.6%** from queue imbalance alone, **63.8%** with LightGBM on all 38 features (base rate 50.3%). Every model beats the base rate on 21 of 21 days, and each step up is significant on 21 of 21 days | [E10](#e10-direction-of-the-next-price-move-event-time) |
| Calibration | LightGBM's probabilities can be taken at face value: in every 5-point bucket the share that went up is within 1.6 points of the forecast | [E10](#e10-direction-of-the-next-price-move-event-time) |
| What drives direction | Queue imbalance carries **41%** of LightGBM's split gain, OFI at level 1 over the last 10 ms another 16% | [E10](#e10-direction-of-the-next-price-move-event-time) |
| Timing caveat | The confident forecasts are about moves that are about to happen anyway: the top 1% are 94.9% right, but the median time to that move is 0.0 ms. When the next move is more than 100 ms away, accuracy falls to 51–55%. Latency decides how much of this a strategy can use | [E10](#e10-direction-of-the-next-price-move-event-time) |
| Break-even: taking | No fee or spread makes crossing pay: every model setting would lose even with **free trading** (break-even fee −0.7 to −1.4¢ per side). The linear model would need to call **91%** of moves right instead of 55%; trading the next mid change alone can't pay at any accuracy | [E11](#e11-break-even-map) |
| Break-even: quoting | Quoting needs a rebate of **~0.5¢ per share** to break even, signal or not (we tested up to 0.32¢). Queue fills break even at ~0.32¢; trade-through fills lose 0.55¢. At 0.32¢ a signal would have to skip **97–99%** of trade-through fills, keeping every other fill | [E11](#e11-break-even-map) |
| Event-time quoting | Re-deciding quotes at book events instead of every 100 ms nearly halves the loss per share (−0.16¢ vs −0.29¢; −$13.0k vs −$15.4k a day); break-even rebate 0.36¢ instead of 0.49¢ | [E12](#e12-event-time-quoting-with-the-e10-probabilities) |
| Signal value at book events | LightGBM pulling on its top 1% adds **+$167/day at equal volume** (t = 4.0, 18 of 21 days; +$194 vs a time-shifted control): significant but ~1% of the loss. It avoids 1% of trade-through fills; 86% of its pulls come < 0.3 ms before the move | [E12](#e12-event-time-quoting-with-the-e10-probabilities) |
| Latency | With no delay at all, plain quoting loses only $7.3k/day and would make **~$2.4k/day at a 0.32¢ rebate**; each 100 µs of order delay costs ~$1–2k/day, ~10× the signal's value | [E12](#e12-event-time-quoting-with-the-e10-probabilities) |

---

## E1: Streamer on real NVDA data

[How it was run](experiments.md#e1-streamer-on-real-nvda-data)

**Parser** (one 10-minute file from the 09:30 open):

| Metric | Value |
|---|---|
| Messages scanned (all symbols) | 45,088,399 |
| NVDA rows kept | 962,724 |
| Wall time | 2 min 41 s (one core, 99% CPU) |
| Peak memory | 8.2 GB (decompresses the whole file first) |
| NVDA events | ADD 430,030 · DELETE 237,581 · REPLACE 222,746 · EXECUTE 48,634 · TRADE 20,288 · CANCEL 2,470 · EXECUTE_PRICE 499 · ADD_MPID 475 · CROSS_TRADE 1 |

**Streamer** (stopped after 5 batches of 100,000 rows):

| Check | Result | Expected |
|---|---|---|
| Time order | OK across 500,000 rows | OK |
| Time span covered | 14:30:00.0003 → 14:34:08.78 UTC (4 min 9 s) | starts at 09:30:00 ET |
| Capture − exchange latency | p1 165.6 µs · median 167.5 µs · p99 209.1 µs | ~166 µs (p1–p99 165–169 µs in the data description) |
| Peak memory | 443 MB | flat across batches |
| Throughput | ~151,000 rows/s | whole file in < 10 s |
| Executes/cancels/deletes with no side | 22,135 of 122,476 (18.1%) | > 0 for a mid-session file |
| Stopping criterion | stopped by `--max-batches 5` | — |

**Interpretation**

- The streamer meets its ticket on real data: time order holds, memory stays
  bounded, and both clocks are read correctly. The median latency matches
  the 166 µs NY4 ↔ Carteret transit in the data description.
- The p99 latency (209 µs) is higher than in the after-hours sample
  (169 µs). This file is the market open, and message bursts queue: one
  100,000-row batch covers only 2 seconds (14:30:47–14:30:49).
- **18% of executes/cancels/deletes had no side**, and executes of those
  orders also had no price. These orders were added before 09:30, and ITCH
  only carries the side and price on the original add. This is why the study
  days are parsed from the 04:00 ET session open (E3), where the share drops
  to 0%.

---

## E2: Evaluation harness on synthetic features

[How it was run](experiments.md#e2-evaluation-harness-on-synthetic-features)

Out-of-sample, OFI only:

| Horizon | R² (OOS) | Hit rate | Corr |
|---|---|---|---|
| 10 ms | 0.0919 | 0.5988 | 0.3032 |
| 50 ms | 0.0041 | 0.5222 | 0.0642 |
| 100 ms | 0.0011 | 0.5108 | 0.0338 |
| 500 ms | 0.0001 | 0.5027 | 0.0097 |
| 1000 ms | 0.0000 | 0.5030 | 0.0070 |
| 5000 ms | −0.0000 | 0.4979 | −0.0011 |

**Interpretation:** the harness recovers the planted decaying signal. Adding
queue imbalance and trade sign barely changes it, because the synthetic
signal is almost all OFI. These numbers say nothing about real markets.

---

## E3: Real data quality (study days)

[How it was run](experiments.md#e3-real-data-quality-study-days)

**Study days: 61 trading days, 3 Feb – 30 Apr 2025**, every one with all 73
files from 04:00 to 16:10 ET. Excluded:

- weekends (no regular trading)
- **17 Feb** (Presidents' Day) and **18 Apr** (Good Friday): market holidays,
  with no capture files
- 72 folders with impossible names (`20250229`–`20250300`) in the archive,
  ignored by the inventory

**Quality, all 61 days:**

| Check | Min | Median | Max | Total |
|---|---|---|---|---|
| NVDA messages per day (04:00–16:10 ET) | 4.88M | 9.59M | 34.51M | **671.0M** |
| … of which in regular hours (09:30–16:00) | 4.53M | 9.15M | 33.35M | 639.5M |
| Executes/cancels/deletes with no side | 0% | 0% | 0% | — |
| Unknown orders in the book rebuild | 0 | 0 | 0 | **0** |
| Crossed / locked book snapshots | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |
| Capture − exchange latency, median | 166.5 µs | 167.0 µs | 168.8 µs | — |
| Capture − exchange latency, p99 | 188.1 µs | 190.7 µs | 193.8 µs | — |
| Trades per day | 215k | 388k | 1.29M | **29.3M** |
| Trades with unknown aggressor (hidden orders) | 14.7% | 19.7% | 24.9% | — |
| Missing files / sequence gaps / lost messages | 0 | 0 | 0 | **0** |

**Busiest days**, all in the April tariff selloff:

| Date | Messages | Trades |
|---|---|---|
| 7 Apr 2025 | 34.5M | 1.29M |
| 9 Apr 2025 | 28.0M | 1.25M |
| 10 Apr 2025 | 24.5M | 0.95M |
| 8 Apr 2025 | 21.8M | 0.98M |

**Storage:** 305 files (5 per day: messages, trades, book, book stats,
quality) = **13.4 GiB** in Box, about 0.22 GiB per day. One day takes about
10 minutes on one job.

**Interpretation**

- Every study day is complete and internally consistent. Starting from
  04:00 ET, with the parser's file-boundary bug fixed (E8), every execute,
  cancel and delete matches a known order, and the rebuilt book is never
  crossed in ~6.5M snapshots per day. These are the data for every model.
- Capture latency is very stable (median 166.5–168.8 µs every day), so the
  NY4 ↔ Carteret transit is a fixed offset. This matters for the backtest
  latency model.
- **About 20% of trades have no known aggressor:** these are hidden-order
  trades, whose side Nasdaq doesn't report. Trade-sign features count them
  as 0, a limitation to state in the report.
- **7–10 April is a different regime:** up to 3.6× the median message count.
  That's useful for robustness tests (T7), and it matters when choosing the
  test period (T4).

---

## E4: Linear OFI baseline on real NVDA

[How it was run](experiments.md#e4-linear-ofi-baseline-on-real-nvda)

Frozen split: fit on 3 Feb – 14 Mar, settings chosen on 17–31 Mar, each chosen
model refit on both (9.36M rows) and scored once on April (4.91M rows, 21
days). Features standardised with training statistics.

**1. Contemporaneous regression** (does OFI explain the price change over the
same interval?), one regression per training day, 29 days:

| Interval | OFI | Mean R² | Median R² | Min R² |
|---|---|---|---|---|
| 1 s | level 1 (`ofi_l1_100ms`) | 0.304 | 0.338 | 0.048 |
| 1 s | all 5 levels (`ofi_ml_100ms`) | **0.438** | 0.500 | 0.120 |
| 10 s | level 1 | 0.417 | 0.438 | 0.087 |
| 10 s | all 5 levels | **0.549** | 0.576 | 0.306 |

**2. Predictive regressions, April test** (chosen setting per feature set and
horizon; R² is out of sample, against the training mean):

| Features | Horizon | R² (pooled) | R² (day mean) | Days R² > 0 | Hit rate | Hit rate, moves > ½ spread |
|---|---|---|---|---|---|---|
| **all** (38 features) | 10 ms | **1.17%** | 1.26% | 21/21 | **66.2%** | 71.7% |
| | 50 ms | **1.42%** | 1.86% | 21/21 | 63.2% | 66.7% |
| | 100 ms | **1.37%** | 1.98% | 21/21 | 61.6% | 64.3% |
| | 500 ms | 0.66% | 1.19% | 21/21 | 57.0% | 57.9% |
| | 1 s | 0.35% | 0.68% | 21/21 | 55.0% | 55.5% |
| | 5 s | 0.06% | 0.13% | 19/21 | 52.0% | 52.1% |
| **ofi_all** (all OFI levels, windows) | 10 ms | 0.49% | 0.55% | 21/21 | 60.8% | 64.3% |
| | 100 ms | 0.30% | 0.46% | 21/21 | 56.8% | 58.2% |
| | 1 s | 0.03% | 0.08% | 18/21 | 52.0% | 52.2% |
| | 5 s | −0.01% | 0.01% | 12/21 | 50.5% | 50.5% |
| **ofi_l1_windows** (level-1 OFI, 4 windows) | 10 ms | 0.24% | 0.24% | 21/21 | 53.9% | 58.2% |
| | 100 ms | 0.07% | 0.13% | 20/21 | 51.2% | 53.6% |
| | 1 s | −0.02% | 0.01% | 12/21 | 50.4% | 50.7% |
| | 5 s | −0.01% | −0.01% | 10/21 | 50.0% | 50.0% |
| **ofi_l1_100ms** (classic, one feature) | 10 ms | 0.04% | 0.07% | 21/21 | 52.5% | 56.6% |
| | 100 ms | 0.04% | 0.08% | 19/21 | 51.2% | 53.5% |
| | 1 s | −0.00% | 0.01% | 15/21 | 50.8% | 51.1% |
| | 5 s | 0.00% | 0.01% | 15/21 | 50.2% | 50.3% |

Hit rate counts only rows where the mid moved. Full table (every horizon,
validation scores, ridge strengths): `results/e4/test.csv`, `valid.csv`.

**Validation (late March) R² of the chosen setting**, for comparison:

| Features | 10 ms | 50 ms | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|---|---|
| ofi_l1_100ms | 0.06% | 0.07% | 0.07% | 0.04% | 0.02% | 0.01% |
| ofi_l1_windows | 0.18% | 0.13% | 0.12% | 0.04% | 0.01% | 0.01% |
| ofi_all | 0.49% | 0.46% | 0.41% | 0.17% | 0.08% | 0.01% |
| all | 1.08% | 1.80% | 2.06% | 1.30% | 0.75% | 0.14% |

**OFI alone is statistically strong:** coefficient on `ofi_l1_100ms`
(standardised) with Newey-West t-stats, training days:

| Horizon | 10 ms | 50 ms | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|---|---|
| Coef ($ per 1 sd of OFI) | 5.6e-5 | 1.3e-4 | 2.1e-4 | 3.6e-4 | 4.2e-4 | 2.6e-4 |
| t (HAC) | 32.0 | 36.7 | **43.1** | 31.6 | 26.3 | 7.3 |

**Tariff shock vs the rest of April** (mean of daily results):

| Model | 7–10 Apr: R² / hit rate | Rest of April: R² / hit rate | Worst day (R²) |
|---|---|---|---|
| all, 10 ms | 1.11% / 62.2% | 1.30% / 70.5% | 0.61% (24 Apr) |
| all, 100 ms | 0.89% / 56.9% | 2.24% / 64.9% | 0.54% (7 Apr) |
| all, 1 s | 0.12% / 51.7% | 0.81% / 56.2% | 0.04% (7 Apr) |
| ofi_all, 100 ms | 0.16% / 53.7% | 0.53% / 59.2% | 0.11% (7 Apr) |

**Interpretation**

- **Contemporaneous OFI is strong, and deeper levels add a lot.** Level-1 OFI
  explains on average 30% of 1-second price changes, rising to 44% with all
  five levels, and 42% / 55% at 10 s. This is the Cont–Kukanov–Stoikov
  relationship across 29 days; the multi-level gain matches later work on
  multi-level and integrated OFI. Our R² is below the ~65% CKS report,
  probably because we fit one regression per whole day rather than per
  half-hour window and don't normalise OFI by depth.
- **Predicting the next move is much harder.** OFI alone is highly
  significant (t-stats 26–43 up to 1 s), but it explains under 0.05% of
  future price changes; all OFI levels together reach 0.5% at 10 ms. The
  signal is strongest at the shortest horizons and gone by 1–5 s.
- **The full feature set does ~3× better than all-OFI and ~30× better than
  one OFI:** 1.2–1.4% out of sample at 10–100 ms, positive on every April
  day, with 62–66% of price moves called in the right direction. The extra
  power comes from non-OFI features (most likely queue and depth imbalance
  and the spread, known short-term predictors); T6's feature importance will
  show which.
- **It holds out of sample and in a new regime.** April scores are close to
  validation (1.4% vs 1.8% at 50 ms), and the model stays positive through the
  tariff shock, although its edge roughly halves on those days.
- **Tradability, first look: not by crossing the spread.** Predicted moves are
  about 10× smaller than actual ones (prediction sd $0.0009 vs $0.0088 at
  100 ms) and almost never exceed half the spread ($0.005): "confident" rows
  are 0–0.16% of the data, and their hit rate is below 50%. A linear model
  alone almost never forecasts a move big enough to pay for crossing a 1-tick
  spread. The direction calls (62–66%) might still help a strategy that
  provides liquidity instead; that question belongs to the backtest (E7).
- **Ridge hardly matters:** with millions of rows, the chosen penalty changes
  validation R² by under 0.1 percentage points.

**Caveats:** linear models only (T6 tests nonlinear ones); significance of
the differences between feature sets is tested in T7; R² is pooled over all
rows, including the many where the price didn't move.

---

## E5: Gradient-boosted model vs. linear

[How it was run](experiments.md#e5-gradient-boosted-model-vs-linear)

Same 38 features, same frozen split and same April rows (4,912,950) as the E4
`all` model, so the comparison is like for like. LightGBM settings chosen on
validation only; each horizon early-stopped on validation, then refit on
train + validation (9.36M rows) and scored once on April. Tuning plus all six
horizons took about 11 minutes on the VM with 32 threads.

**Tuning** (100 ms, every 5th training row, validation R²): all 8 settings
land between 2.45% and 2.50%. Large minimum leaf size (5,000 rows) helps a
little; the number of leaves and the L2 penalty hardly matter. Chosen: 127
leaves, 5,000 rows per leaf, no L2. Models stop early (14–154 rounds at
learning rate 0.05): the signal is simple enough that extra trees only fit
noise.

**April test: LightGBM vs linear (E4, all features)**

| Horizon | GBM R² | Linear R² | GBM R² (day mean) | Days GBM > linear | GBM hit rate | Linear hit rate | GBM hit, moves > ½ spread |
|---|---|---|---|---|---|---|---|
| 10 ms | **2.09%** | 1.17% | 2.15% | **21/21** | **68.1%** | 66.2% | 73.3% |
| 50 ms | **2.05%** | 1.42% | 2.56% | **21/21** | 64.4% | 63.2% | 67.6% |
| 100 ms | **1.82%** | 1.37% | 2.54% | **21/21** | 62.5% | 61.6% | 65.0% |
| 500 ms | 0.77% | 0.66% | 1.38% | 21/21 | 57.3% | 57.0% | 58.2% |
| 1 s | 0.41% | 0.35% | 0.78% | 20/21 | 55.2% | 55.0% | 55.7% |
| 5 s | 0.06% | 0.06% | 0.12% | 8/21 | 52.1% | 52.0% | 52.2% |

GBM R² is positive on every April day at every horizon except 5 s (19/21).
Validation R² (late March) of the same models: 1.90%, 2.51%, 2.62%, 1.48%,
0.84%, 0.09%, so April holds up close to validation, as it did for E4.

**Tariff shock vs the rest of April** (mean of daily R²):

| Horizon | 7–10 Apr: GBM / linear | Rest of April: GBM / linear | GBM hit rate, shock / rest |
|---|---|---|---|
| 10 ms | 2.03% / 1.11% | 2.18% / 1.30% | 64.1% / 72.5% |
| 100 ms | 1.25% / 0.89% | 2.84% / 2.24% | 57.7% / 65.9% |
| 1 s | 0.15% / 0.12% | 0.93% / 0.81% | 51.9% / 56.4% |

**Feature importance** (share of total split gain; SHAP on 200,000 April rows
gives the same ranking at the top):

| Horizon | Top features | All OFI features together |
|---|---|---|
| 10 ms | `queue_imb` 34%, `ofi_l1_10ms` 14%, `vol_5s` 7%, `ofi_ml_10ms` 5%, `n_events_1s` 4% | 40% |
| 100 ms | `queue_imb` 49%, `vol_5s` 6%, `ofi_l1_100ms` 4%, `n_events_1s` 4%, `tod_min` 2% | 27% |
| 1 s | `queue_imb` 46%, `vol_5s` 6%, `tod_min` 5%, `ofi_l1_100ms` 4%, `n_events_1s` 4% | 25% |
| 5 s | `queue_imb` 26%, `tod_min` 17%, `vol_5s` 13%, `signed_vol_5s` 6%, `n_trades_5s` 5% | 20% |

Full tables: `results/e5/test.csv`, `test_by_day.csv`, `importance.csv`,
`tuning.csv`.

**Interpretation**

- **Nonlinearity adds real predictive power at short horizons.** LightGBM
  raises April R² by about 80% at 10 ms (2.1% vs 1.2%) and by 33–44%
  at 50–100 ms, and beats the linear model on every single April day up to
  500 ms. That consistency matters more than the pooled numbers: T7 will
  test it formally (Diebold-Mariano), but 21 wins out of 21 days is already
  hard to get by chance.
- **The gain shrinks with the horizon and is gone at 5 s,** where neither
  model has much to say (R² 0.06%) and GBM wins on only 8 of 21 days.
- **Queue imbalance is the dominant predictor, not OFI.** The imbalance
  between bid and ask size at the best quotes carries a third to a half of
  all split gain. OFI still matters, most at 10 ms (40% of gain, led by the
  10 ms level-1 window), less beyond. This answers E4's open question: the
  jump from "all OFI" to "all features" comes mainly from queue imbalance.
  It fits the microstructure literature: a thin queue on one side is likely
  to be depleted, moving the mid toward it.
- **Volatility and activity shape the signal.** `vol_5s`, `n_events_1s` and
  time of day rank high although they carry no direction themselves: they
  tell the trees how big a move to expect from a given imbalance. That
  interaction is exactly what a linear model can't express, and most likely
  where GBM's gain comes from.
- **Same regime pattern as E4.** The tariff shock days are harder for both
  models, but GBM keeps its lead there (2.0% vs 1.1% at 10 ms).
- **Still not a spread-crossing signal.** At 100 ms GBM's predictions vary
  about a third more than the linear model's but still ~7× less than actual
  moves;
  under 0.02% of rows have a predicted move above half the spread, and those
  few are right only about half the time. The better direction calls (68% at
  10 ms) are what a liquidity-providing strategy could use; that is the
  backtest's (E7) question.

**Caveats:** one tuning horizon (100 ms) for all horizons; a small grid
(tuning made little difference, so a larger one is unlikely to change the
picture); statistical tests of GBM vs linear come in T7.

---

## E6: Evaluation and robustness

[How it was run](experiments.md#e6-evaluation-and-robustness)

The two final models (E4 linear, all 38 features; E5 LightGBM) on the April
test days, 4,912,950 rows. The run took under 5 minutes on the VM.

### Summary for the final report

LightGBM's advantage over the linear model is statistically significant at
every horizon from 10 ms to 1 s, and it holds on almost every test day and in
every market condition we looked at; at 5 s neither model has a usable
signal and they are indistinguishable. Predictability is concentrated in
calm, 1-tick-spread markets and is weakest just after the open. The result
does not hinge on the session edges or on OFI window choices (only the
10 ms OFI window matters beyond the other features). But the forecasts
are small: even the model's most confident 0.1% of calls are followed, on
average, by moves of less than half the spread, so a strategy that crosses
the spread on these signals would lose money before fees. Any profitable use
has to come from providing liquidity (E7).

### 1. Significance

R² with 95% intervals from resampling whole test days (2,000 draws).
Diebold-Mariano t > 0 means LightGBM has smaller squared errors.

| Horizon | Linear R² | GBM R² | GBM − linear | DM t (rows, HAC) | Days GBM better | Day-level p |
|---|---|---|---|---|---|---|
| 10 ms | 1.17% [1.03, 1.38] | **2.09%** [1.93, 2.34] | **+0.92%** [0.83, 1.00] | 51.1 | 21/21 | 0.0007 |
| 50 ms | 1.42% [1.11, 1.92] | **2.05%** [1.69, 2.64] | **+0.63%** [0.56, 0.73] | 51.7 | 21/21 | 0.0001 |
| 100 ms | 1.37% [1.01, 1.98] | **1.82%** [1.40, 2.55] | **+0.45%** [0.38, 0.58] | 47.4 | 21/21 | 1e-5 |
| 500 ms | 0.66% [0.42, 1.10] | **0.77%** [0.51, 1.27] | **+0.12%** [0.09, 0.18] | 16.6 | 21/21 | 8e-8 |
| 1 s | 0.35% [0.20, 0.61] | **0.41%** [0.25, 0.70] | **+0.06%** [0.04, 0.10] | 7.1 | 20/21 | 5e-6 |
| 5 s | 0.06% [0.04, 0.12] | 0.06% [−0.01, 0.12] | −0.01% [−0.06, 0.05] | −0.4 | 8/21 | 0.8 |

The intervals for each model's R² are wide (days differ a lot in how
predictable they are), but the interval for the *difference* is narrow and
excludes zero up to 1 s: on the same day, LightGBM is reliably better.

### 2. Stability across days

| Horizon | Daily R², linear (min / median) | Daily R², GBM (min / median) | GBM − linear (min / median) |
|---|---|---|---|
| 10 ms | 0.61% / 1.25% | 1.61% / 2.13% | +0.59% / +0.91% |
| 100 ms | 0.54% / 2.03% | 0.86% / 2.58% | +0.28% / +0.57% |
| 1 s | 0.04% / 0.74% | 0.05% / 0.92% | −0.04% / +0.07% |
| 5 s | −0.01% / 0.14% | −0.09% / 0.11% | −0.14% / −0.02% |

Up to 500 ms LightGBM beats linear on every single day (smallest daily
gain: +0.59 points at 10 ms, +0.28 at 100 ms, +0.03 at 500 ms): the edge is
not carried by one or two days. Full table:
`results/e6/by_day.csv`.

### 3. Regimes

R² linear / GBM, at 10 ms and 100 ms (all horizons in `results/e6/regimes.csv`):

| Regime | Group | Share of rows | 10 ms | 100 ms | GBM hit rate, 100 ms |
|---|---|---|---|---|---|
| Time of day | first 30 min | 7.7% | 0.85% / 1.50% | 0.72% / 1.02% | 57.0% |
| | midday | 84.6% | 1.24% / 2.20% | 1.48% / 1.97% | 63.3% |
| | last 30 min | 7.7% | 1.30% / 2.30% | 1.82% / 2.23% | 64.2% |
| Spread | 1 tick | 73.0% | 1.69% / **2.64%** | 2.52% / **3.09%** | 67.3% |
| | 2+ ticks | 27.0% | 0.81% / 1.70% | 0.57% / 0.95% | 57.0% |
| Volatility (`vol_1s`) | low | 33.3% | 0.56% / 1.78% | 2.48% / **3.34%** | 71.6% |
| | mid | 29.7% | 1.76% / 2.45% | 2.87% / 3.43% | 66.2% |
| | high | 36.9% | 1.12% / 2.05% | 0.97% / 1.36% | 59.0% |
| Activity (`n_events_1s`) | low | 25.6% | **0.03% / 1.26%** | 1.53% / 2.42% | 69.3% |
| | mid | 30.0% | 1.34% / 1.97% | 2.46% / 2.93% | 66.7% |
| | high | 44.4% | 1.23% / 2.17% | 1.15% / 1.57% | 60.0% |

- **LightGBM beats linear in every group at every horizon up to 1 s.**
- **A 1-tick spread is where the signal lives:** GBM's R² is 1.6× higher
  than with a wider spread at 10 ms and over 3× higher at 100 ms. With a 1-tick spread the queue sizes at the best
  quotes say a lot about which side will be depleted first; with a wider
  spread new orders can arrive inside the spread and change the picture.
- **Volatile, busy markets are the least predictable** beyond 10 ms; from
  500 ms on, the calmest third is the most predictable, and at 100 ms its
  hit rate reaches 72%.
- **The open is hardest:** R² in the first 30 minutes is half to two thirds
  of midday.
- **The clearest nonlinearity:** in quiet markets (low activity) at 10 ms
  the linear model explains almost nothing (0.03%) while LightGBM explains
  1.26%. A linear model can't express "a given imbalance means something
  different when the book is quiet"; trees can.

### 4. Sensitivity

**Session edges:** dropping the first and last 5 minutes changes R² by
under 0.1 percentage points for both models (slightly up), whether or not
the linear model is refit without them. The results don't depend on the
open and close auctions' aftermath.

**OFI windows** (April R², linear model on all non-OFI features plus OFI from
the given window; LightGBM with and without OFI):

| Variant | 10 ms | 50 ms | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|---|---|
| Linear, no OFI (22 features) | 0.90% | 1.31% | 1.31% | 0.65% | 0.36% | 0.08% |
| + OFI 10 ms only | **1.16%** | 1.40% | 1.36% | 0.66% | 0.36% | 0.08% |
| + OFI 100 ms only | 0.93% | 1.34% | 1.33% | 0.65% | 0.36% | 0.08% |
| + OFI 1 s only | 0.90% | 1.31% | 1.31% | 0.64% | 0.35% | 0.08% |
| + OFI 5 s only | 0.90% | 1.31% | 1.31% | 0.65% | 0.35% | 0.06% |
| + all OFI (all 38 features) | 1.17% | 1.42% | 1.37% | 0.66% | 0.35% | 0.06% |
| LightGBM, no OFI | 1.53% | — | 1.58% | — | — | — |
| LightGBM, all features | 2.09% | — | 1.82% | — | — | — |

- Given queue imbalance and the other features, **only the most recent
  10 ms of order flow adds information** to the linear model; 1 s and 5 s
  windows add nothing. OFI's predictive content is very short-lived.
- OFI matters more to LightGBM: removing it costs 0.56 points of R² at
  10 ms (27% of the total) and 0.24 at 100 ms.
- At 5 s the OFI features slightly *hurt* the linear model (noise).

**Event time vs clock time** (linear, all features; fit on 25–28 Mar, tested
on 22–25 Apr; every 10th book event, 1.8M event rows vs 0.94M clock rows):

| Fit on → tested on | 10 ms | 50 ms | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|---|---|
| clock → clock | 1.13% | 1.82% | 2.03% | 1.33% | 0.76% | 0.18% |
| event → event | **5.84%** | **3.96%** | **3.24%** | 0.96% | 0.54% | 0.34% |
| clock → event | 2.65% | 2.77% | 2.59% | 1.14% | 0.61% | 0.04% |
| event → clock | −22.98% | −1.82% | 0.63% | 0.90% | 0.48% | 0.12% |

- **Predictability is concentrated right after book events.** Measured at
  events, R² at 10 ms is about 5× higher than on the 100 ms clock, and even
  the clock-trained model does better on event rows (2.65%) than on clock
  rows. Just after the book changes, a price move is more likely and easier
  to call; at a random clock time, often nothing happens.
- **Train on the sampling you will use.** The event-trained model applied to
  clock rows has a strongly negative R² at 10 ms, although its hit rate is
  still 70%: it expects moves of event-time size and overshoots in quiet
  clock intervals. The direction carries over; the size does not.
- Beyond 500 ms the two samplings give similar results.
- The R² values in different rows are on different test rows, so the
  comparison is about direction, not exact size. This was run on 8 days
  with the linear model only.

### 5. Economic sense check (not a backtest)

How large and how accurate are the most confident predictions? "Realised
move" is the average mid change in the predicted direction, as a multiple of
half the spread (crossing the spread costs at least half the spread each
way).

| Horizon | Model | Most confident | Hit rate | Predicted / ½ spread | Realised move / ½ spread |
|---|---|---|---|---|---|
| 10 ms | GBM | top 10% | 73.7% | 0.15 | 0.15 |
| | GBM | top 0.1% | 74.5% | 0.31 | 0.38 |
| 100 ms | linear | top 0.1% | 67.6% | 0.61 | 0.49 |
| | GBM | top 10% | 68.4% | 0.41 | 0.41 |
| | GBM | top 0.1% | 65.7% | 0.48 | 0.47 |
| 500 ms | GBM | top 1% | 64.3% | 0.76 | 0.75 |
| 1 s | GBM | top 1% | 61.1% | 0.75 | 0.73 |
| | GBM | top 0.1% | 56.4% | 0.75 | 0.56 |

- **None of the top 10% / 1% / 0.1% subsets clears half the spread on
  average** at any horizon up to 1 s; the best is about 0.75× (GBM's top 1%
  at 500 ms – 1 s).
- Predictions above half the spread are almost nonexistent: none at
  10–50 ms, 36 rows (GBM) at 100 ms, at most 0.15% of rows (linear, 1 s),
  with hit rates of 52–76% and realised moves mostly below half the spread.
- **LightGBM's predicted sizes are well calibrated** (predicted ≈ realised
  at 10–500 ms); the linear model's most confident predictions overshoot.
- **The direction is good, the size is small.** Up to 500 ms, 60–75% of
  confident calls are right, but the moves they predict are a fraction of
  a tick. That favours strategies that earn the spread (posting quotes and
  using the signal to choose when and on which side) over ones that pay it.

**Caveats:** one test month; regimes are not independent (wide spreads,
high volatility and the open overlap); the event-time check uses 8 days and
the linear model only; the sense check ignores fees, queue position and
latency, which E7 has to model.

---

## E7: Backtest

[How it was run](experiments.md#e7-trading-costs-and-latency-backtest)

**Step 0 (verified):** the train-only models used for tuning reproduce the
validation R² of E4 and E5 exactly (all 12 columns, e.g. 2.62% for LightGBM
at 100 ms), so the March signal files are genuinely out of sample.

### E7a: crossing the spread

Buy at the ask or sell at the bid when the forecast is in the top q, exit
h ms later by crossing back; 100 shares, one position at a time; fills
against the event-level book at arrival time (signal capture time + 20 µs
reaction + 85 µs order delay), walking the book if needed; $0.0030 per
share each way. Cut-offs and each model's horizon and strength chosen on
March (11 days, train-only models), April (21 days) run once. Run time:
under 2 minutes on the VM.

**Chosen on March, run once on April**

| Model | Setting | Trades / day | Hit rate | Move before costs | Spread paid (in + out) | Fees | **Net / share** | **Net / day** | Days > 0 |
|---|---|---|---|---|---|---|---|---|---|
| Linear | 1 s, top 0.1% | 240 | 55.6% | +0.29¢ | 2.00¢ | 0.60¢ | **−2.31¢** | **−$554** | 0 / 21 |
| LightGBM | 1 s, top 0.1% | 112 | 54.5% | +0.31¢ | 3.00¢ | 0.60¢ | **−3.30¢** | **−$371** | 0 / 21 |

"Move before costs" is the mid-price change in the trade's direction between
entry and exit, after latency. Both settings were chosen because they lose
the least *per day*, which mostly means they trade the least; per share,
every setting loses about the same.

**Every April setting, net per share and the move captured** (cents per share; the full grid,
in `results/e7a/test_grid.csv`):

| Horizon | Top | Linear: move / net | LightGBM: move / net | **Oracle**: move / net | Random: move / net |
|---|---|---|---|---|---|
| 10 ms | 10% | +0.07 / −2.24 | +0.07 / −2.32 | +1.26 / **−1.22** | 0.00 / −2.37 |
| 10 ms | 0.1% | +0.12 / −2.04 | +0.22 / −2.79 | +5.66 / +0.72 | 0.00 / −2.91 |
| 100 ms | 10% | +0.21 / −2.21 | +0.22 / −2.19 | +2.83 / +0.27 | 0.00 / −2.32 |
| 100 ms | 0.1% | +0.28 / −2.18 | +0.39 / −3.18 | +8.59 / +4.58 | 0.00 / −3.28 |
| 500 ms | 1% | +0.31 / −2.29 | +0.41 / −2.53 | +7.04 / +4.11 | 0.00 / −2.52 |
| 1 s | 10% | +0.30 / −2.08 | +0.33 / −2.03 | +4.27 / +1.98 | +0.01 / −2.16 |
| 1 s | 0.1% | +0.29 / −2.31 | +0.31 / −3.30 | +15.46 / +11.75 | +0.13 / −3.02 |

**Latency hardly matters here:** with order delays of 0, 85 and 500 µs the
chosen strategies lose −2.31 / −2.31 / −2.32¢ (linear) and −3.30 / −3.30 /
−3.28¢ (LightGBM) per share. Decisions are made on a 100 ms grid, so a few
hundred microseconds more makes no difference. Without fees they still lose
$410 (linear) and $303 (LightGBM) per day.

**Interpretation**

- **The signal is real but far too small to pay for crossing.** Every model
  trade captures a positive move in the right direction (+0.07¢ at 10 ms up
  to +0.5¢ per share at 500 ms), while random trades at the same moments
  capture nothing. But the round trip costs 1.6–3.0¢ of spread plus 0.6¢ of
  fees: the signal covers about a tenth of the cost. Not one of the 630
  model-days in the grid made money.
- **The spread paid is more than one tick.** A round trip at a 1-tick spread
  costs 1¢; these trades pay 1.6–3.0¢ on average because strong forecasts
  come when the market is volatile and the spread is wide. LightGBM's most
  confident trades sit at a median entry half-spread of 1.5¢ (a 3-tick
  spread), and 57% of them fall in the 7–10 April tariff selloff. The
  model is most confident exactly when crossing is most expensive.
- **Even perfect foresight loses at 10 ms** when it trades the top 10% of
  moves (−1.22¢ per share, every day negative): at that horizon most moves
  are half a tick, smaller than the cost of getting in and out. The oracle
  only becomes profitable for the largest moves or longer horizons. Our
  models capture 2–8% of the oracle's move.
- **Conclusion:** taking liquidity on these signals is not viable at any
  horizon, strength, latency or fee level we tested. This confirms E6's sense
  check with actual fills. Whether the direction information helps a
  strategy that *earns* the spread is the question for E7b/E7c.

**Caveats:** one month; 100 shares (larger orders would pay more); decisions
on the 100 ms grid (event-time decisions might capture more of the very short
moves, but not 10× more); fees at a standard taker rate.

### E7b: fill simulator

Checked on all 32 March and April days: 2,000 random "post and wait" orders
per day (64,000 in total), 100 shares at the best bid or ask, arriving 272 µs
after the book they react to (feed delay + reaction + order delay),
cancelled after 10 s.

**Invariants: all exact**

| Check | Result |
|---|---|
| Queue at entry = displayed size in the rebuilt book | **63,918 of 63,918** match |
| Fills outside the order's lifetime | 0 |
| Orders filled beyond their size | 0 |
| Trade-through fills the book doesn't show | 0 |
| Executions or cancels of unknown orders | 0 (all 32 days) |

**Speed:** preprocessing 26 s per day (median, 8.8M messages; 125 s on
7 April's 34.5M), then ~4,700 simulated orders per second. Fast enough in
plain Python; no C++ needed.

**What posting at the best price looks like** (cents per share; *edge* = half
spread earned against the mid just before the fill; *markout* = mid after the
fill minus our price, in our favour if positive)

| Group | Share of orders | Filled in 10 s | Filled by trade-through | Median time to fill | Edge | Markout 100 ms | 1 s | 5 s |
|---|---|---|---|---|---|---|---|---|
| **All** | 100% | **82%** | 51% | 0.7 s | +0.35 | **−0.42** | −0.41 | −0.43 |
| Queue ahead ≤ 200 shares | 20% | 89% | 61% | 0.4 s | +0.32 | −0.40 | −0.37 | −0.38 |
| 201–500 | 44% | 84% | 52% | 0.7 s | +0.36 | −0.40 | −0.40 | −0.44 |
| 501–1,000 | 26% | 78% | 44% | 1.1 s | +0.38 | −0.40 | −0.40 | −0.40 |
| 1,000–2,000 | 7% | 75% | 45% | 1.1 s | +0.37 | −0.50 | −0.48 | −0.52 |
| 2,000–5,000 | 2% | 78% | 47% | 1.3 s | +0.37 | −0.65 | −0.79 | −0.83 |
| > 5,000 | 1% | 68% | 47% | 1.5 s | +0.34 | −0.88 | −1.08 | −1.24 |

| Fill type | Fills | Edge | Markout 1 s |
|---|---|---|---|
| Our turn in the queue came | 25,888 | +0.57 | −0.28 |
| The price moved through us | 27,320 | +0.15 | −0.53 |

**Interpretation**

- **The simulator agrees with the data everywhere we can check it.** Every
  queue size at entry matches the independently rebuilt book, and every
  trade-through fill is visible in it. Its results can be trusted as far as
  its assumptions go (back of the queue, no market impact).
- **Posting earns the spread and then gives more back.** A passive fill
  earns about a third of a cent against the mid, but within 100 ms the price
  has moved against it by more: **−0.42¢ per share** net of the spread, on
  every one of the 32 days. That's adverse selection: the orders that hit our
  quote tend to be informed, or the market is about to move through us.
- **Half the fills are the bad kind.** 51% of fills come from the price
  moving through our quote: those earn little (+0.15¢) and lose −0.53¢. Fills
  that come from patiently reaching the front of the queue do better
  (−0.28¢) but still lose.
- **Bigger queues mean worse fills.** Behind a long queue we only get filled
  when the whole queue is swept away, which happens when the price is about
  to move: markouts fall from −0.4¢ to −1.2¢.
- **Almost all of the damage happens within 100 ms**, and it doesn't revert
  over 5 s: the move is information, not noise. Our models predict exactly
  this horizon.
- **What this means for E7c:** plain quoting (S0) should lose about 0.4¢ per
  share before rebates and ~0.2¢ after a $0.0020 rebate. To make quoting
  profitable the signal has to avoid enough of the bad fills (the ones
  followed by the price moving through us) to recover at least that.

**Limitations:** 4% of orders saw an execution of an order that joined
after them while earlier orders were still ahead (Nasdaq order types that
don't follow simple time priority); the simulator then conservatively doesn't
fill us. Hidden-order executions are ignored. Our orders never change what
others do.

### E7c: quoting with vs without the signal

Every 100 ms, for each side, keep a 100-share order at the current best
price (left alone while the price is unchanged, so it keeps its place in the
queue; cancelled and re-posted when the price moves; re-posted after a
fill); inventory limit ±500 shares; quoting stops at 15:59 and any position
is closed by crossing the spread. Fills from the E7b simulator, $0.0020
rebate per filled share, $0.0030 fee on the closing trade, 20 µs reaction +
85 µs order delay. **S1** withdraws the offer when the forecast is in the top
w of |forecast| and positive, the bid when negative. Each model's setting
chosen on March (11 days), April (21 days) run once.

**April: no signal vs each model's setting chosen on March** (per day)

| Strategy | Net P&L | Days > 0 | Shares traded | Net / share | Edge | Markout 1 s | Filled by trade-through | Rebates |
|---|---|---|---|---|---|---|---|---|
| **S0** (no signal) | **−$15,368** | 0 / 21 | 5.24M | −0.29¢ | +0.24¢ | −0.46¢ | 62% | +$10,482 |
| S1 linear, 10 ms, top 50% | −$9,975 | 0 / 21 | 3.25M | −0.31¢ | +0.24¢ | −0.48¢ | 63% | +$6,504 |
| S1 LightGBM, 100 ms, top 50% | −$8,094 | 0 / 21 | 2.77M | −0.29¢ | +0.23¢ | −0.48¢ | 64% | +$5,537 |

**The signal's value, two ways** (April, per day; t-test across the 21 days)

| Strategy | S1 − S0 as run | Days better | Volume vs S0 | **S1 − S0 at equal volume** | t | Days better |
|---|---|---|---|---|---|---|
| S1 linear, 10 ms, top 50% | +$5,392 [+3,686, +7,307] | 21 / 21 | 60% | **−$285** | −1.1 | 6 / 21 |
| S1 LightGBM, 100 ms, top 50% | +$7,273 [+4,698, +10,101] | 21 / 21 | 53% | **+$57** | +0.2 | 7 / 21 |

"At equal volume" compares S1 with S0's own loss per share applied to S1's
smaller volume: what S0 would have lost trading that much less. Across all
16 S1 settings the equal-volume difference ranges from −$562 to +$214 a day,
none significantly positive (best t = 1.3), and markouts never improve (−0.44
to −0.46¢ for S1 vs −0.44¢ for S0, day average).

**Sensitivity** (April, net per day)

| Strategy | Base | Order delay 0 µs | 500 µs | Pessimistic fills (trade-through only) | No rebate | Best-tier rebate ($0.0032) |
|---|---|---|---|---|---|---|
| S0 | −$15,368 | −$15,357 | −$15,421 | −$19,309 | −$25,849 | −$9,079 |
| S1 linear | −$9,975 | −$10,021 | −$10,044 | −$12,513 | −$16,479 | −$6,073 |
| S1 LightGBM | −$8,094 | −$8,108 | −$8,194 | −$10,207 | −$13,631 | −$4,772 |

The tariff week dominates the losses (S0: −$36,900 a day on 7–10 April vs
−$10,300 on the other days; March: −$7,700 a day).

**Interpretation**

- **Plain quoting loses money.** Posting at the best price all day trades
  5.2M shares a day and loses 0.29¢ on each: the half spread earned
  (+0.24¢) and the rebate (+0.20¢) don't cover the adverse move after the
  fill (−0.46¢ within a second, as in E7b). It loses on every April day,
  with any latency, and even at the best rebate tier.
- **The signal reduces the loss only by reducing trading.** The as-run
  comparison looks decisive (+$5–7k a day, every day, t ≈ 5), but S1's loss
  per share and its markouts are the same as S0's or slightly worse. At
  equal volume the signal is worth nothing. **The headline S1 − S0 number
  should not be read as the value of the signal.**
- **Why the forecasts don't help here,** although they get the direction
  right 60–70% of the time:
    - *Timing:* decisions sit on the 100 ms grid, but the adverse moves that
      hurt a quote happen within milliseconds of a book event (E6: R² at
      book events is 5× higher than on the clock). By the time the 100 ms
      forecast is acted on, the damaging fills have mostly happened.
    - *Queue cost:* withdrawing and re-posting a side sends the new order to
      the back of the queue, so more of its fills come from the price moving
      through it (62% → 64%), the worst kind of fill.
    - *Size:* the forecasts are mostly about moves within the spread (E6);
      they help pick a direction, not avoid the large moves that drive
      adverse selection.
- **Conclusion for the project:** on this data, neither taking liquidity
  (E7a) nor posting it (E7c) on the 100 ms OFI signals makes money after
  realistic costs. The signals are real and significant (E4–E6) but not
  exploitable at this decision frequency. The natural next test is the
  event-time direction probability (E10) driving event-time quoting
  decisions, which addresses the timing problem directly.

**Caveats:**

- 72,000 fills a day (about 2% of NVDA's volume) under a no-impact
  assumption is generous to the strategy; real losses would likely be
  larger.
- The equal-volume comparison assumes the fills S1 skips would have lost
  the average amount. A strategy that withdraws at random at the same rate
  would make that exact.
- Inventory can briefly overshoot the ±500 limit by one order while the
  strategy hasn't yet seen a fill (maximum 599 shares).
- One month, one stock, one fee schedule.

---

## E8: C++ vs Python ITCH parser

[How it was run](experiments.md#e8-c-vs-python-itch-parser)

| | Python | C++ |
|---|---|---|
| Wall time, one 10-minute file | 2 min 41 s | **10.0 s** (16× faster) |
| Messages scanned | 45,088,399 | 45,088,399 |
| NVDA rows written | 962,724 | 962,724 |
| Output CSV | — | **byte-for-byte identical** |
| Memory | ~8.2 GB (decompresses the whole file first) | small (decompresses in pieces) |
| `make test` golden test (one file) | — | passed |
| Multi-file parity tests (9) | — | passed |

**File-boundary bug, found and fixed along the way.** The first full-day
pilot printed `MoldUDP64 session changed: tracking state reset` between
consecutive files. The Python parser tracked the feed session inside the
per-file reader, so every 10-minute file boundary looked like a new session.
It wiped the order book and symbol map, and executes, cancels and deletes of
earlier orders lost their side and price. The session and expected sequence
number are now carried across files in both parsers, which also lets gaps
*between* files be detected. `tests/test_parser.py` builds two-file captures
that fail on the old Python parser. Single-file results (E1, the T1 book
check) were not affected.

**Trading Action tickers, found and fixed later (29 Nov).** With
`--include-admin` on the same file (tickers NVDA, AAPL, TSLA; `--no-book`),
the two CSVs differed in 7 cells, all in the `ticker` of Trading Action rows.
The file starts after the stock directory, so locate codes are learned from
Add and Trade messages as they arrive. The C++ parser took a Trading Action's
ticker from its locate map and left it blank when the locate wasn't learned
yet; the Python parser takes it from the message, which names its stock. The
C++ parser now does the same, and `tests/test_parser.py` covers it. Order and
trade rows were never affected, and Trading Action rows don't feed the
features, models or backtest.

**Third parser: pcapmbo (29 Nov).** The same file again, with
[pcapmbo](https://github.com/FIN-556-Market-Microstructures/pcapmbo) 0.1.0
(#22) next to both course parsers. Tickers NVDA, AAPL and TSLA, order book on,
on an Apple M4 Pro, so these times are not comparable with the VM table above.

| | Wall time | Peak memory |
|---|---|---|
| Python parser | 53.4 s | 4.55 GB |
| C++ parser | 3.5 s | 77 MB |
| pcapmbo, ITCH decoding | **3.3 s** | **17 MB** |
| pcapmbo, MBO records | 3.4 s | 365 MB |

- All 1,618,385 rows for the three stocks match the Python parser on every
  field, including side and price from the order book on executions, cancels
  and deletes. The C++ CSV is byte-for-byte identical to the Python CSV.
- 0 gaps, 0 duplicate packets, 0 malformed messages.
- The MBO run's memory is the 2.1 million output records (about 115 MB)
  collected in one buffer for the timing; `read_pcap` streams them in batches.
- pcapmbo matches the C++ parser on speed. What it adds is output in
  Databento's MBO format, both exchange and capture timestamps, and gap and
  duplicate reporting. The course pipeline keeps using the C++ parser.

**Interpretation**

- Use the C++ parser for full days: `scripts/build_days.py ... --parser-bin
  ./itch_parser`. A full day parses in about 4 minutes instead of 1–2 hours,
  and all 61 study days in about 3 CPU-hours instead of ~50.
- The Python parser stays as the reference implementation. Any change to
  parsing must keep `make test` passing.
- With parsing this fast, the slowest steps are now conversion to Parquet and
  the book rebuild (Python).

---

## E9: Features on real data: build and sanity check

[How it was run](experiments.md#e9-features-on-real-data-build-and-sanity-check)

**Build:**

| | |
|---|---|
| Days | 61 of 61, no failures |
| Rows per day | 234,000 (6.5 h × 10 per second) |
| Total observations | 14.3M |
| Columns | 40 features + 6 labels (+ time, symbol, quotes at t) |
| Size in Box (`fin556/gold`) | 1.09 GiB, ~18 MB per day |
| Time | ~1 minute per day per job (mostly Box transfer), 6 jobs in parallel |

**Sanity check** (3 Feb 2025):

| Check | Result | Expected |
|---|---|---|
| Mid price | $113.03 – 118.56 | NVDA on 3 Feb 2025 |
| Median spread | 1.0 tick | NVDA usually trades at a 1-cent spread |
| Labels exactly 0 | 10 ms: 90% · 100 ms: 58% · 1 s: 16% · 5 s: 6% | most very short horizons have no price change |
| **Contemporaneous** corr(OFI level 1 over last 1 s, mid change over the same 1 s) | **+0.632** (R² ≈ 0.40) | clearly positive (Cont, Kukanov & Stoikov 2014) |

**Predictive correlations**, OFI at t vs. the future mid change (one day, no
significance test):

| Horizon | corr with `ofi_l1_100ms` | corr with `ofi_ml_1s` (all 5 levels, 1 s) |
|---|---|---|
| 10 ms | +0.015 | −0.004 |
| 100 ms | +0.021 | +0.008 |
| 1 s | +0.014 | +0.005 |
| 5 s | +0.003 | −0.010 |

**Interpretation**

- **The features are built correctly.** Prices, spreads and label
  distributions are plausible, and the strong contemporaneous relationship
  (+0.63) reproduces the Cont–Kukanov–Stoikov result, which confirms the OFI
  construction and its sign on real data.
- **The predictive signal looks weak.** OFI explains price moves as they
  happen, but its correlation with the *next* move is at most about +0.02
  (R² ≈ 0.04%), peaks around 100 ms and fades by 5 s. This is consistent with
  OFI's information being absorbed into the price almost immediately.
- The all-level 1 s OFI is weaker still, and slightly negative at 5 s, a
  possible hint of short-term mean reversion to test in T5 and T6.
- **Implication for the research question:** an edge this small will
  struggle against a 1-tick spread. The models (T5 linear, T6 gradient
  boosting) test this properly across all 61 days, with walk-forward splits
  and significance tests (T7). The GBM may still find signal concentrated in
  particular conditions, such as wide spreads or high activity. If the edge
  doesn't survive costs, that is itself a valid result (README).

**Caveats:** one day only; simple correlations, not out-of-sample model
results; no significance tests. Treat the predictive numbers as a preview.

---

## E10: Direction of the next price move (event time)

[How it was run](experiments.md#e10-direction-of-the-next-price-move-event-time)

At every 10th order book event: the probability that the next change in the
mid is up. Same 38 features and frozen split as E4–E6 (train 3 Feb – 14 Mar,
choose settings 17–31 Mar, refit on both, test once on April).

**Data**

| Split | Days | Rows | Up share | Median time to next move | Next move within 10 ms | 1-tick spread |
|---|---|---|---|---|---|---|
| train | 29 | 17,463,759 | 49.7% | 10.0 ms | 50.0% | 60.7% |
| valid | 11 | 5,393,931 | 50.0% | 40.7 ms | 38.8% | 75.5% |
| test | 21 | 16,340,752 | 49.7% | 10.9 ms | 49.1% | 63.5% |

Chosen on validation: logistic regularisation `alpha` 0.0001; LightGBM
`num_leaves` 127, `min_data_in_leaf` 500, `lambda_l2` 0, 1,241 rounds.

**April test**

| Model | Accuracy | Log loss | Log-loss skill | AUC | Brier | Days accuracy > 50% |
|---|---|---|---|---|---|---|
| Base rate (always the training up share) | 50.26% | 0.6931 | 0.00% | 0.5000 | 0.2500 | 14/21 |
| Queue imbalance only (logistic) | 61.60% | 0.6571 | 5.20% | 0.6542 | 0.2324 | 21/21 |
| Logistic, 38 features | 62.08% | 0.6513 | 6.03% | 0.6651 | 0.2295 | 21/21 |
| **LightGBM, 38 features** | **63.76%** | **0.6323** | **8.78%** | **0.6925** | **0.2214** | **21/21** |

Log-loss skill is the share of the base rate's log loss that the model
removes.

**Significance of each step** (log loss; Diebold-Mariano t > 0 means the
second model is better)

| Step | Log-loss gain [95% CI] | DM t (rows) | Days better (log loss) | Day-level p | Accuracy gain | Days better (accuracy) |
|---|---|---|---|---|---|---|
| base → queue imbalance | 0.03604 [0.03393, 0.03854] | 293.6 | 21/21 | 1e-20 | +11.35 pts | 21/21 |
| queue imbalance → logistic | 0.00579 [0.00456, 0.00705] | 46.7 | 21/21 | 5e-08 | +0.47 pts | 19/21 |
| logistic → LightGBM | 0.01904 [0.01779, 0.02074] | 224.6 | 21/21 | 7e-17 | +1.69 pts | 21/21 |

**Daily accuracy** (21 April days)

| Model | Min | Median | Max |
|---|---|---|---|
| Base rate | 49.2% | 50.2% | 52.0% |
| Queue imbalance only | 60.7% | 61.8% | 62.8% |
| Logistic | 60.9% | 62.2% | 63.3% |
| LightGBM | 62.7% | 64.2% | 65.1% |

**By regime** (accuracy: queue imbalance / logistic / LightGBM; log-loss
skill of LightGBM)

| Regime | Group | Share | QI | Logistic | LightGBM | LightGBM skill |
|---|---|---|---|---|---|---|
| Spread | 1 tick | 63.5% | 62.1% | 62.4% | 63.6% | 8.63% |
| Spread | 2+ ticks | 36.5% | 60.7% | 61.5% | 64.1% | 9.05% |
| Time of day | open | 10.6% | 59.9% | 60.8% | 63.1% | 7.84% |
| Time of day | midday | 80.8% | 61.7% | 62.2% | 63.8% | 8.81% |
| Time of day | close | 8.6% | 62.4% | 62.7% | 64.2% | 9.70% |
| Volatility (1 s) | low | 29.7% | 61.9% | 62.5% | 64.3% | 10.12% |
| Volatility (1 s) | mid | 25.1% | 62.0% | 62.5% | 64.3% | 9.36% |
| Volatility (1 s) | high | 45.2% | 61.2% | 61.6% | 63.1% | 7.58% |
| Activity (events, 1 s) | low | 21.6% | 62.0% | 62.4% | 64.5% | 10.27% |
| Activity (events, 1 s) | mid | 25.2% | 62.0% | 62.4% | 64.2% | 9.26% |
| Activity (events, 1 s) | high | 53.2% | 61.3% | 61.8% | 63.3% | 7.95% |
| Time to next move (hindsight) | ≤ 1 ms | 31.5% | 70.1% | 72.0% | 76.2% | 24.25% |
| Time to next move (hindsight) | 1–10 ms | 17.6% | 61.7% | 62.0% | 63.2% | 7.28% |
| Time to next move (hindsight) | 10–100 ms | 25.0% | 58.1% | 57.8% | 58.4% | 1.82% |
| Time to next move (hindsight) | 0.1–1 s | 22.2% | 55.1% | 54.6% | 54.7% | −1.92% |
| Time to next move (hindsight) | > 1 s | 3.7% | 51.6% | 51.6% | 51.6% | −4.44% |

**Calibration of LightGBM** (forecast bucket → share that went up)

| Bucket | Share of rows | Mean forecast | Went up |
|---|---|---|---|
| 0.00–0.05 | 0.21% | 1.9% | 1.2% |
| 0.05–0.10 | 0.34% | 8.0% | 6.8% |
| 0.10–0.15 | 0.86% | 12.8% | 12.1% |
| 0.15–0.20 | 1.98% | 17.8% | 17.3% |
| 0.20–0.25 | 3.99% | 22.7% | 22.5% |
| 0.25–0.30 | 5.77% | 27.6% | 27.7% |
| 0.30–0.35 | 7.27% | 32.6% | 32.6% |
| 0.35–0.40 | 8.80% | 37.6% | 37.6% |
| 0.40–0.45 | 10.18% | 42.6% | 42.5% |
| 0.45–0.50 | 11.01% | 47.5% | 47.4% |
| 0.50–0.55 | 10.89% | 52.5% | 52.4% |
| 0.55–0.60 | 10.00% | 57.5% | 57.3% |
| 0.60–0.65 | 8.68% | 62.4% | 62.3% |
| 0.65–0.70 | 7.15% | 67.4% | 67.1% |
| 0.70–0.75 | 5.75% | 72.4% | 72.1% |
| 0.75–0.80 | 3.99% | 77.3% | 77.2% |
| 0.80–0.85 | 1.93% | 82.1% | 82.8% |
| 0.85–0.90 | 0.79% | 87.1% | 88.2% |
| 0.90–0.95 | 0.31% | 92.0% | 93.1% |
| 0.95–1.00 | 0.11% | 97.2% | 98.8% |

**Most confident forecasts**

| Model | Subset | Share of rows | Accuracy | Mean confidence | Median time to next move |
|---|---|---|---|---|---|
| Queue imbalance | top 10% | 10.00% | 71.9% | 72.3% | 3.3 ms |
| Queue imbalance | top 1% | 1.00% | 73.6% | 74.0% | 12.5 ms |
| Queue imbalance | p ≥ 70% either side | 11.33% | 71.7% | 72.1% | 3.4 ms |
| Logistic | top 10% | 10.00% | 76.3% | 76.5% | 1.4 ms |
| Logistic | top 1% | 1.00% | 78.9% | 87.4% | 0.2 ms |
| Logistic | p ≥ 80% either side | 1.19% | 78.6% | 86.3% | 0.3 ms |
| LightGBM | top 50% | 50.00% | 71.7% | 71.7% | 5.3 ms |
| LightGBM | top 10% | 10.00% | 83.5% | 82.9% | 0.4 ms |
| LightGBM | top 1% | 1.00% | 94.9% | 93.8% | 0.0 ms |
| LightGBM | p ≥ 70% either side | 26.02% | 77.2% | 77.1% | 1.7 ms |
| LightGBM | p ≥ 80% either side | 6.53% | 85.9% | 85.2% | 0.3 ms |

Queue imbalance alone never reaches 80% confidence.

**LightGBM feature importance** (top 10 by split gain; mean |SHAP| in
log-odds in brackets)

`queue_imb` 41% (0.448), `ofi_l1_10ms` 16% (0.219), `n_events_100ms` 7%
(0.095), `signed_vol_100ms` 5% (0.169), `ofi_ml_10ms` 4% (0.072),
`spread_ticks` 4% (0.049), `n_trades_100ms` 2% (0.022), `tod_min` 1% (0.023),
`ofi_l5_10ms` 1% (0.036), `ofi_l4_10ms` 1% (0.028)

**Interpretation**

- **Direction is predictable at book events, steadily.** Queue imbalance
  alone gets 61.6%, in line with the 60–70% the literature reports for
  large-tick stocks (Gould & Bonart 2016). Over queue imbalance alone, the full
  LightGBM adds 2.2 points of accuracy and 3.6 points of log-loss skill,
  better on every April day.
  The daily range is narrow (62.7–65.1%), including the tariff week.
- **The probabilities are trustworthy.** LightGBM's calibration is within
  about a point in the middle buckets and within 1.6 points at the extremes,
  where it is slightly underconfident. A strategy can use `p_up_gbm` as a
  probability, not just as a ranking.
- **Queue imbalance does most of the work.** One number takes accuracy from
  50% to 61.6%; the other 37 features add 2.2 points between them. Short
  OFI (the last 10 ms) is the next most useful, matching E6's finding that
  only the 10 ms OFI window adds information.
- **Unlike E6, a wide spread doesn't hurt here.** LightGBM is slightly
  better at 2+ ticks (64.1%) than at 1 tick (63.6%), while queue imbalance
  alone is better at 1 tick. A likely reason: with a wider spread the best
  queues say less on their own, and the other features take over.
- **The catch is timing.** Accuracy depends strongly on how soon the next
  move comes: 76.2% when it comes within 1 ms, 58.4% at 10–100 ms, and
  close to a coin flip beyond 100 ms. The most confident forecasts are
  mostly about moves at the same exchange timestamp (median 0.0 ms for the
  top 1%), most likely moves already under way within a burst of messages.
  Our capture runs about 167 µs behind the exchange (E3), and orders take
  more time to reach it, so a strategy can only use the part of this edge
  that is still ahead of it when it acts.
- **Implication for E7:** event-time quoting should act on these
  probabilities only after a realistic delay, and report results by the time
  to the next move. A gain that comes only from moves under 1 ms away would
  not be reachable by a real strategy.

**Caveats:** one stock, one test month; rows are every 10th book event, so
neighbouring rows are not independent (the significance tests use
Newey-West errors and day-level tests for this); hidden orders are not in
the data. The per-day files and models are in Box (`fin556/results/e10`,
`fin556/models`); this page reproduces the run's `summary.md`.

**Run:** course VM, full data (no `--every`), `--threads 32`, 40.8 min;
tests 101 passed / 6 skipped. Probabilities exported to the signal files for
the 21 April days in #50.

## E11: Break-even map

[How it was run](experiments.md#e11-break-even-map)

What would it take for the E7 strategies to make money? Each break-even
level is solved from the per-share costs and gains E7 measured on the April
test days, holding everything else fixed. Costs as in E7: taker fee $0.0030
per share each way, maker rebate $0.0020 (highest tested $0.0032). Full
tables in `results/e11/` (Box `fin556/results/e11`).

### Taking liquidity

**Best model setting per horizon** (coverage = move captured / cost; all 30
model settings in `taker_grid.csv`)

| Horizon | Coverage, all settings | Best setting | Move captured | Cost (spread + fees) | Oracle's move: captured / needed | Break-even fee per side |
|---|---|---|---|---|---|---|
| 10 ms | 3–7% | LightGBM, top 0.1% | +0.22¢ | 3.01¢ | 4% / 53% | −1.09¢ |
| 50 ms | 6–10% | Linear, top 0.1% | +0.22¢ | 2.34¢ | 3% / 30% | −0.76¢ |
| 100 ms | 9–11% | Linear, top 0.1% | +0.28¢ | 2.46¢ | 3% / 29% | −0.79¢ |
| 500 ms | 12–14% | LightGBM, top 0.1% | +0.51¢ | 3.53¢ | 4% / 29% | −1.21¢ |
| 1 s | 8–14% | LightGBM, top 10% | +0.33¢ | 2.36¢ | 8% / 55% | −0.72¢ |

For comparison, the oracle (trading on the actual move) covers 51–115% of
its cost at 10 ms and 186–416% at 1 s.

**Hit rate needed with the same move sizes** (chosen E7a settings, 1 s,
top 0.1%)

| Model | Spread at entry | Trades | Mean move | Cost | Hit rate | Needed |
|---|---|---|---|---|---|---|
| Linear | all | 5,045 | 3.65¢ | 2.60¢ | 55.3% | 91.0% |
| Linear | 1 tick | 1,985 | 2.70¢ | 1.76¢ | 57.5% | 90.7% |
| Linear | 2+ ticks | 3,060 | 4.19¢ | 3.14¢ | 54.0% | 91.1% |
| LightGBM | all | 2,362 | 3.79¢ | 3.60¢ | 54.5% | over 100% |

**Trading on the next mid change alone** (what E10 predicts): one change
moves the mid half a tick (0.5¢), while a round trip costs at least 1.6¢
(1-tick spread plus fees). Even a forecast that is always right would need
a "hit rate" of 210% at a 1-tick spread: impossible.

**Interpretation**

- **No fee level saves it.** The break-even fee per side is negative for
  all 30 model settings (−0.71¢ to −1.35¢): they would lose even if trading
  were free, because the spread alone costs 5–24 times the move captured.
- **No spread saves it.** The widest round-trip spread at which any setting
  would pay is negative (at best −0.09¢): the exchange would have to pay us
  to cross.
- **Accuracy would have to jump, not improve.** With the same move sizes,
  the linear model would need to call 91% of moves right instead of 55%;
  LightGBM's chosen trades can't break even at any accuracy because their
  spreads are so wide. Equivalently, the models capture 2–9% of the oracle's
  move and would need 17–190%.
- **E10's direction forecasts can't be used for taking at all**: the next
  mid change is worth half a tick, a third of the cheapest round trip. They
  can only help a strategy that earns the spread.

### Posting quotes

**Single posted orders (E7b)**: the rebate at which a fill breaks even
(minus its 1 s markout)

| Group | Fills | Edge at fill | Markout 1 s | Break-even rebate |
|---|---|---|---|---|
| **All** | 53,208 | +0.35¢ | −0.43¢ | **0.43¢** |
| Filled when our turn in the queue came | 25,888 | +0.57¢ | −0.31¢ | 0.31¢ |
| Filled because the price moved through us | 27,320 | +0.15¢ | −0.53¢ | 0.53¢ |
| Queue ahead 1–200 shares | 11,566 | +0.32¢ | −0.39¢ | 0.39¢ |
| Queue ahead 201–500 | 23,746 | +0.35¢ | −0.42¢ | 0.42¢ |
| Queue ahead 501–1,000 | 13,178 | +0.38¢ | −0.42¢ | 0.42¢ |
| Queue ahead 1,000–2,000 | 3,257 | +0.36¢ | −0.49¢ | 0.49¢ |
| Queue ahead 2,000–5,000 | 1,022 | +0.37¢ | −0.79¢ | 0.79¢ |
| Queue ahead > 5,000 | 361 | +0.34¢ | −1.09¢ | 1.09¢ |
| Spread 1 tick | 40,631 | +0.34¢ | −0.43¢ | 0.43¢ |
| Spread 2 ticks | 11,198 | +0.37¢ | −0.41¢ | 0.41¢ |
| Spread 3+ ticks | 1,379 | +0.61¢ | −0.62¢ | 0.62¢ |

**Quoting all day (E7c)**: every strategy, with or without the signal,
needs a rebate of **0.49–0.51¢ per share** to break even (S0: 0.49¢; the
chosen S1 strategies 0.51¢ linear, 0.49¢ LightGBM). At the highest rebate
tested (0.32¢) they still lose $4,800–9,100 per day.

**By fill type (E7c)**: fills from our turn in the queue need 0.30–0.32¢,
fills from the price moving through us 0.55–0.58¢; the latter are 62–64% of
the shares filled and earn almost nothing at the fill (+0.01¢).

**Upper bound for a quoting signal**: suppose a signal could skip *every*
fill where the price then moves through our quote, without losing any other
fill (1 s markouts as the measure of trading P&L).

| Strategy | Rebate | Net per share, all fills | Net, queue fills only | Trade-through fills it must skip |
|---|---|---|---|---|
| S0 | 0.20¢ | −0.26¢ | −0.12¢ | not enough even at 100% |
| S0 | 0.32¢ | −0.14¢ | +0.00¢ | 99% |
| S1 linear 10 ms top 50% | 0.32¢ | −0.16¢ | +0.01¢ | 98% |
| S1 LightGBM 100 ms top 50% | 0.32¢ | −0.16¢ | +0.02¢ | 97% |

**Interpretation**

- **Quoting needs about half a cent per share more than the spread pays.**
  The break-even rebate is 0.49–0.51¢ for every quoting strategy, 50% above
  the highest rebate we tested. The signal doesn't change it: S1 trades less
  but each share is no better, as E7c found.
- **The trade-through fills are the problem.** Fills that come from waiting
  our turn in the queue break even at about the highest rebate tested
  (0.31–0.32¢). Fills that come from the price moving through us earn nothing
  at the fill and lose 0.53–0.58¢ after it, and they are most of the volume.
- **Even a perfect filter is barely enough.** At our 0.20¢ rebate, skipping
  every trade-through fill still loses (the queue fills alone are −0.10 to
  −0.12¢). At 0.32¢ a signal would have to avoid 97–99% of them and keep
  every other fill. Avoiding a trade-through means knowing the next move
  before it happens, and E10's confident forecasts are mostly about moves
  less than a millisecond away: an event-time quoting test with realistic
  delays would show how much of that is reachable, but the bar is very high.
- **Longer queues are worse**, not better: behind more than 2,000 shares the
  break-even rebate is 0.8–1.1¢, because we only get filled when the whole
  queue is swept away.

**Caveats:** each break-even level holds everything else fixed (in reality
fewer fills change inventory and the closing trades); 1 s markouts stand in
for trading P&L in the fill-type tables (they match E7c's net within about
0.03¢ per share); one month of one stock; no market impact.

## E12: Event-time quoting with the E10 probabilities

[How it was run](experiments.md#e12-event-time-quoting-with-the-e10-probabilities)

E7c's quoting strategy, re-deciding at every 10th book event instead of every
100 ms, with the E10 probabilities pulling the side about to be picked off.
Settings chosen on March (train-only models) by **equal-volume gain** over
plain quoting; April run once. 100 shares per side, inventory ±500, rebate
$0.0020, closing fee $0.0030, capture time + 20 µs reaction + 85 µs order
delay. Run time 36 min on the VM (6 jobs). Full tables in `results/e12/`
(Box `fin556/results/e12`).

**Chosen on March:** every model's best setting pulls on only its **top 1%**
most confident rows (equal-volume gain on March: LightGBM +$205/day, queue
imbalance +$71, logistic −$30). Wider settings lost at equal volume.

**April: plain quoting (S0) vs the chosen settings**

| Strategy | Net $/day | Shares/day | Net / share | Edge | Markout 1 s | Via trade-through | Break-even rebate |
|---|---|---|---|---|---|---|---|
| S0, decisions every 100 ms (E7c) | −15,368 | 5.24M | −0.29¢ | +0.24¢ | −0.46¢ | 62% | 0.49¢ |
| **S0, decisions at book events** | **−12,956** | 8.26M | **−0.16¢** | +0.28¢ | −0.35¢ | 58% | **0.36¢** |
| S1e LightGBM, top 1% | −12,690 | 8.20M | −0.15¢ | +0.28¢ | −0.35¢ | 58% | 0.35¢ |
| S1e queue imbalance, top 1% | −12,120 | 7.84M | −0.15¢ | +0.29¢ | −0.35¢ | 57% | 0.35¢ |
| S1e logistic, top 1% | −12,844 | 8.22M | −0.16¢ | +0.28¢ | −0.35¢ | 58% | 0.36¢ |

Every strategy loses on every April day. S0 loses −$27.2k/day in the tariff
week and −$9.6k on the other days.

**The signal's value per April day** (equal volume = per-share difference ×
the strategy's shares; shifted control = the same pulls shifted in time by a
random offset, 5 offsets)

| Strategy | Comparison | Mean $/day [95% CI] | t (days) | Days better |
|---|---|---|---|---|
| **LightGBM top 1%** | vs S0, equal volume | **+167 [+87, +246]** | **4.0** | 86% |
| LightGBM top 1% | vs shifted control, equal volume | +194 [+117, +281] | 4.6 | 86% |
| LightGBM top 1% | vs S0, at exchange time (no delay) | +223 [+126, +310] | 4.6 | 86% |
| Queue imbalance top 1% | vs S0, equal volume | +175 [−50, +427] | 1.4 | 57% |
| Queue imbalance top 1% | vs shifted control, equal volume | +248 [+35, +494] | 2.1 | 67% |
| Logistic top 1% | vs S0, equal volume | +38 [−59, +118] | 0.8 | 81% |

**Does the signal tell bad fills from good ones?** (trade-through fills
avoided vs fills from our turn in the queue lost, as shares of S0's)

| Pull rate | LightGBM: avoided / lost | Equal-volume gain | Queue imbalance: avoided / lost | Equal-volume gain |
|---|---|---|---|---|
| top 50% | 53% / 52% | −$186 | 58% / 52% | −$820 |
| top 25% | 30% / 26% | +$198 | 38% / 30% | −$565 |
| top 10% | 10% / 8% | +$336 (t 2.5) | 21% / 13% | −$183 |
| top 1% | 1% / 0% | +$167 (t 4.0) | 7% / 3% | +$175 |

**When are the pulls right?** (chosen LightGBM setting, by time from the
event to the next mid move)

| Time to next move | Share of pulls | Accuracy |
|---|---|---|
| ≤ 0.3 ms | 86% | 99% |
| 0.3–1 ms | 6% | 93% |
| 1–10 ms | 3% | 87% |
| 10–100 ms | 2% | 81% |
| > 100 ms | 4% | 66% |

**Latency** (S0, net $/day; the signal adds about +$0.2k/day at every
setting)

| Setting | Net $/day | Net / share | Break-even rebate | Net at a 0.32¢ rebate |
|---|---|---|---|---|
| At the exchange, no delay (not tradable) | −7,295 | −0.09¢ | **0.29¢** | **+$2,449** |
| Capture time + 20 µs, order delay 0 µs | −11,360 | −0.14¢ | 0.34¢ | −$1,590 |
| Capture time + 20 µs, order delay 85 µs (base) | −12,956 | −0.16¢ | 0.36¢ | −$3,040 |
| Capture time + 20 µs, order delay 500 µs | −16,543 | −0.20¢ | 0.40¢ | −$6,430 |
| Base, fills only on trade-through (pessimistic) | −15,369 | −0.25¢ | 0.45¢ | — |

**Interpretation**

- **Deciding at book events is worth more than the signal.** Plain quoting
  re-decided at every 10th book event loses $2.4k a day less than when it
  decides every 100 ms, and per share it nearly halves the loss (−0.16¢ vs
  −0.29¢): quotes are repriced as soon as the book moves, so fewer stale
  quotes get hit. Its break-even rebate falls from 0.49¢ to 0.36¢.
- **For the first time, the signal has a significant value, but it is tiny.**
  LightGBM pulling on its 1% most confident events adds +$167 a day at equal
  volume (t = 4.0, better on 18 of 21 days) and beats the same pulls shifted
  in time (+$194, t = 4.6), so it is not just trading less. But that is about
  1% of the daily loss, about 0.002¢ per share: it moves the break-even
  rebate from 0.357¢ to 0.355¢. The gain comes from ordinary days (+$209/day)
  and disappears in the tariff week (−$9/day).
- **The signal can't tell bad fills from good ones, except at the extreme.**
  Pulling on half the events avoids 53% of trade-through fills but also loses
  52% of the fills from our turn in the queue, and loses money at equal
  volume. Only the top 1–10% of forecasts discriminate a little (10% avoided
  vs 8% lost at the top 10%). E11's bar was 97–99% avoided while keeping
  every other fill; the best setting avoids 1%.
- **The confident forecasts are about moves that are almost already
  happening.** 86% of LightGBM's pulls come less than 0.3 ms before the next
  mid move (and they are 99% right). Our order or cancel reaches the exchange
  about 0.27 ms after the event, so most of these can't be cancelled in time.
  The value at real latency (+$167) is still most of the value with no delay
  at all (+$223), so the benefit probably comes from *not posting* new or
  repriced quotes into a book that is about to move, rather than from
  cancelling resting ones.
- **Speed is the lever.** The same quoting with no delays loses only $7.3k a
  day, and at the highest rebate we tested (0.32¢) it would make about
  $2.4k a day. Each 100 µs of order delay costs roughly $1–2k a day, about
  ten times what the signal adds. For this stock, a market maker's edge would
  come from latency and rebate tier, not from forecasting the next move with
  these features.

**Caveats:** decisions at every 10th book event, not every event (E10 was
trained on every 10th); 100-share orders with no market impact; back-of-queue
fills (the pessimistic rule is shown); one month; the per-fill file was not
saved (the VM's disk was full; every table was, and the summary was rebuilt
from them with `--resummarize`).
