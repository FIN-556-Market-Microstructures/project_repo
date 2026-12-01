# Experiments

Each experiment lists its question, the data, the commands that run it, and
its status. What each experiment **found** is on the [Results](results.md)
page. Update the status here and the findings there as experiments are
completed. Add new experiments at the end with the next free ID, and add a
row to the index.

| ID | Experiment | Status | Results |
|---|---|---|---|
| E0 | [Data pipeline](#e0-data-pipeline) | :white_check_mark: Data ready: 61 days parsed, rebuilt and featurised; models next | — |
| E1 | [Streamer on real NVDA data](#e1-streamer-on-real-nvda-data) | :white_check_mark: Done | [E1](results.md#e1-streamer-on-real-nvda-data) |
| E2 | [Evaluation harness on synthetic features](#e2-evaluation-harness-on-synthetic-features) | :white_check_mark: Done | [E2](results.md#e2-evaluation-harness-on-synthetic-features) |
| E3 | [Real data quality (study days)](#e3-real-data-quality-study-days) | :white_check_mark: Done | [E3](results.md#e3-real-data-quality-study-days) |
| E4 | [Linear OFI baseline on real NVDA](#e4-linear-ofi-baseline-on-real-nvda) | :white_check_mark: Done | [E4](results.md#e4-linear-ofi-baseline-on-real-nvda) |
| E5 | [Gradient-boosted model vs. linear](#e5-gradient-boosted-model-vs-linear) | :white_check_mark: Done | [E5](results.md#e5-gradient-boosted-model-vs-linear) |
| E6 | [Evaluation and robustness](#e6-evaluation-and-robustness) | :white_check_mark: Done | [E6](results.md#e6-evaluation-and-robustness) |
| E7 | [Trading costs and latency (backtest)](#e7-trading-costs-and-latency-backtest) | :white_check_mark: Done for the 100 ms signals (E7a–c); event-time quoting on the E10 probabilities next | [E7](results.md#e7-backtest) |
| E8 | [C++ vs Python ITCH parser](#e8-c-vs-python-itch-parser) | :white_check_mark: Done | [E8](results.md#e8-c-vs-python-itch-parser) |
| E9 | [Features on real data: build and sanity check](#e9-features-on-real-data-build-and-sanity-check) | :white_check_mark: Done | [E9](results.md#e9-features-on-real-data-build-and-sanity-check) |
| E10 | [Direction of the next price move (event time)](#e10-direction-of-the-next-price-move-event-time) | :white_check_mark: Done (#43); probabilities in the signal files (#50) | [E10](results.md#e10-direction-of-the-next-price-move-event-time) |
| E11 | [Break-even map](#e11-break-even-map) | :white_check_mark: Done | [E11](results.md#e11-break-even-map) |
| E12 | [Event-time quoting with the E10 probabilities](#e12-event-time-quoting-with-the-e10-probabilities) | :white_check_mark: Done | [E12](results.md#e12-event-time-quoting-with-the-e10-probabilities) |

---

## E0: Data pipeline

Preparation steps, not a test. Each row feeds the next.

| Step | Script | Output | Status |
|---|---|---|---|
| Synthetic order book data | `scripts/generate_nvda_synthetic.py` | `data/synthetic/nvda_lob_1ms.csv` | :white_check_mark: Done |
| Parse raw ITCH captures | `parser/itch_parser.cpp` (Python `parser/itch_parser.py` is the reference) | parser CSV (deleted after conversion) | :white_check_mark: Done; C++ validated, 16× faster ([E8](#e8-c-vs-python-itch-parser)) |
| Stream in time order, shared schema | `src/streamer/` | batches in memory | :white_check_mark: Done ([E1](#e1-streamer-on-real-nvda-data)) |
| Shared schema (Ticket 2) | [`docs/schema.md`](schema.md), `src/streamer/schema.py` | — | :white_check_mark: Merged (PR #24) |
| Synthetic data in the shared schema | `python -m streamer.convert` | `data/synthetic/nvda_{messages,book,trades}.parquet` | :white_check_mark: Done |
| Rebuild order book from events | `src/ofi/book.py` (`python -m ofi.book`) | `book` table, one row per top-5 change | :white_check_mark: Done: exact match on synthetic; 0 crossed books on real data |
| Study days: messages, trades, book | `scripts/build_days.py` | Box `fin556/silver` | :white_check_mark: 61 days, 13.4 GiB ([E3](#e3-real-data-quality-study-days)) |
| Features + labels | `src/ofi/features.py`, `scripts/build_features.py` | Box `fin556/gold`, `features_nvda_<date>_100ms.parquet` | :white_check_mark: 61 days at 100 ms, 1.09 GiB ([E9](#e9-features-on-real-data-build-and-sanity-check)) |
| CME Globex (glbx_pcaps) parser | — | shared schema | :white_circle: Not started (needs secdef for SecurityID → symbol) |

---

## E1: Streamer on real NVDA data

- **Question:** Does `stream()` work on real data, not just synthetic data?
  Specifically: does it return rows in time order, in bounded memory, with
  both clocks parsed correctly?
- **Data:** one 10-minute Nasdaq TotalView-ITCH 5.0 capture,
  `xnas_pcaps/20250203/ny4-xnas-tvitch-a-20250203T143000.pcap.zst`
  (1.1 GB compressed). 14:30–14:40 UTC on Mon 3 Feb 2025, i.e. the first
  10 minutes after the 09:30 ET open. NVDA only.
- **Run on:** course VM (125 GB RAM), Python 3.10.
- **Commands:**

```bash
mkdir -p data/raw
ln -s /db_pcaps/xnas_pcaps/20250203/ny4-xnas-tvitch-a-20250203T143000.pcap.zst data/raw/
/usr/bin/time -v python parser/itch_parser.py data/raw --tickers NVDA --outdir data/bronze
python -m streamer data/bronze --symbol NVDA --max-batches 5
```

- **Expected:** time order holds; capture − exchange latency ≈ 166 µs (data
  description); memory stays flat across batches.
- **Results:** [Results → E1](results.md#e1-streamer-on-real-nvda-data)

---

## E2: Evaluation harness on synthetic features

- **Question:** Can the evaluation harness find a signal that we know is
  there? If not, the harness is wrong, not the data.
- **Data:** 400,000 rows from `src/ofi/synthetic.py`. OFI is
  autocorrelated, the signal decays with horizon, and labels sit on a tick
  grid, so most short-horizon labels are exactly zero.
- **Spec:** OLS of `ret_<h>ms` on OFI (plus queue imbalance and trade
  sign), one fit per horizon, Newey-West standard errors (50 lags). The
  split is in time order (morning trains, afternoon tests), never random.
- **Command:** `python -m ofi.baseline --synthetic`
- **Results:** [Results → E2](results.md#e2-evaluation-harness-on-synthetic-features)

---

## E3: Real data quality (study days)

- **Question:** Which days of NVDA data are complete and clean enough to
  study, parsed from the session open so every order is known?
- **Data:** `/db_pcaps/xnas_pcaps` (Nasdaq TotalView-ITCH 5.0, captured at
  NY4), every 10-minute file from 04:00 to 16:10 ET (73 files per day),
  NVDA only.
- **Run on:** course VM. C++ parser (E8), 6 days in parallel. Each day was
  built in RAM (`/dev/shm`) and its silver files were uploaded to UIUC Box
  (`box:fin556/silver`) and verified before being deleted from the VM, because
  the VM's disk has only ~7 GB free.
- **Commands:**

```bash
# 1. which days are complete (04:00-16:10 ET window, DST-aware)
python scripts/inventory_pcaps.py /db_pcaps/xnas_pcaps --csv data/inventory.csv

# 2. build every complete day: link -> parse -> convert -> book -> quality -> upload (resumable)
python scripts/build_days.py /db_pcaps/xnas_pcaps --from 20250203 --to 20250430 --jobs 6 \
    --parser-bin ./itch_parser --data /dev/shm/fin556 --upload box:fin556/silver

# 3. per-day quality table
python scripts/data_quality.py /dev/shm/fin556/silver --markdown --csv quality_all.csv
```

- **Expected:** no missing files or sequence gaps; executes/cancels/deletes
  with no side ≈ 0% (vs 18% when starting at 09:30, E1); unknown orders ≈ 0;
  0 crossed snapshots; capture − exchange latency median ≈ 167 µs.
- **Results:** [Results → E3](results.md#e3-real-data-quality-study-days)

---

## E4: Linear OFI baseline on real NVDA

- **Question:** Does OFI predict NVDA mid-price changes out of sample, and at
  which horizons? First, replicate the contemporaneous Cont–Kukanov–Stoikov
  regression as a sanity check.
- **Data:** the 61 gold days at 100 ms (E9); frozen split (train 3 Feb – 14
  Mar, validate 17–31 Mar, test April). Rows where the 5 s label is blank (the
  last 5 s before 16:00) are dropped, so every horizon uses the same rows.
- **Spec** (`scripts/run_linear.py`, ticket T5):
    1. **Contemporaneous:** per training day, mid change over non-overlapping
       1 s and 10 s intervals regressed on level-1 (and all-level) OFI over the
       same interval.
    2. **Predictive:** one regression per horizon (10 ms – 5 s) for four
       feature sets: `ofi_l1_100ms` (classic), `ofi_l1_windows` (level-1 OFI
       over 4 windows), `ofi_all` (all levels and windows), `all` (every
       feature). OLS with Newey-West t-stats for the two small sets; ridge for
       the two large ones, strength chosen on validation.
    3. Each chosen setting is refit on train + validation and scored **once**
       on April: pooled, per day, and half-spread metrics.
- **Commands:**

```bash
mkdir -p /dev/shm/fin556/gold && rclone copy box:fin556/gold /dev/shm/fin556/gold --transfers 8
python scripts/run_linear.py --gold /dev/shm/fin556/gold --out results/e4 2>&1 | tee e4.log
```

- **Expected:** contemporaneous R² large (corr +0.63 on one day, E9);
  predictive out-of-sample R² tiny (well under 1%), largest around 100 ms and
  fading by 5 s; hit rates slightly above 50%.
- **Results:** [Results → E4](results.md#e4-linear-ofi-baseline-on-real-nvda)

---

## E5: Gradient-boosted model vs. linear

- **Question:** Does a nonlinear model (LightGBM) beat the linear baseline at
  any horizon? Which features drive the predictions?
- **Data:** same as E4: 61 gold days at 100 ms, the same 38 features as the
  E4 `all` set, frozen split (train Feb 3 – Mar 14, validate Mar 17–31, test
  April).
- **Spec** (`scripts/run_gbm.py`, ticket T6):
    1. **Tune** on validation only: 8 settings (leaves 31/127 × min rows per
       leaf 500/5,000 × L2 penalty 0/10) at 100 ms, trained on every 5th
       training row. Every trial logged.
    2. **Per horizon:** train on the training days with the chosen settings,
       early-stopping on validation; refit on train + validation with that
       number of rounds (as E4 refits).
    3. **Score once on April:** pooled, per day, half-spread metrics, next to
       the E4 linear model on the same features.
    4. **Feature importance:** share of split gain and mean |SHAP| on 200,000
       test rows. Models saved to `models/` (not in git).
- **Commands:**

```bash
pip install -r requirements.txt            # adds lightgbm
python scripts/run_gbm.py --gold /dev/shm/fin556/gold --out results/e5 \
    --e4 results/e4/test.csv --threads 32 2>&1 | tee e5.log
```

- **Expected:** if nonlinear effects matter (e.g. OFI mattering more when the
  spread is wide or the queue is thin), GBM beats the linear 1.2–1.4% at short
  horizons; feature importance shows what drives the signal beyond OFI.
- **Results:** [Results → E5](results.md#e5-gradient-boosted-model-vs-linear)

---

## E6: Evaluation and robustness

- **Question:** Is the GBM's edge over the linear model statistically
  significant, and does it hold across days, times of day and market
  conditions? Is there anything big enough to trade?
- **Data:** the two final models from E4 (linear, all 38 features; refit
  here with E4's ridge strength) and E5 (LightGBM, loaded from `models/`),
  scored on the April test days (4.91M rows).
- **Spec** (`scripts/run_robustness.py`, `src/ofi/robustness.py`, ticket T7):
    1. **Significance**, per horizon:
        - Diebold-Mariano test on squared errors, with a Newey-West variance
          over rows (lags = 50 + horizon / 100 ms, as in E4)
        - the same comparison per day, as a t-test across the 21 days
        - 95% confidence intervals for both R² and their difference,
          resampling whole days (2,000 bootstrap draws)
    2. **Stability:** R² of both models on every test day.
    3. **Regimes:**
        - time of day: first 30 min, midday, last 30 min
        - spread: 1 tick vs wider
        - volatility and activity: terciles of `vol_1s` and `n_events_1s`,
          with cut points from the training days
    4. **Sensitivity:**
        - dropping the first and last 5 minutes (both models as fitted, and
          the linear model refit without them)
        - OFI windows: the linear model with no OFI, or with OFI from one
          window only; LightGBM refit without any OFI (10 and 100 ms)
        - event-time vs clock-time sampling: the linear model fit on 4 late
          March days and tested on 4 April days (22–25 Apr), sampled both ways
          (every 10th book event)
    5. **Economic sense check (not a backtest):** for the top 10%, 1% and
       0.1% most confident predictions, and for those above half the spread:
       hit rate, and the average realised move in the predicted direction
       relative to half the spread.
- **Commands:**

```bash
# event-sampled features for the 8 sensitivity days (RAM, a few GB)
python scripts/build_features.py --source box:fin556/silver \
    --dest /dev/shm/fin556/gold_event --sample event --jobs 4 \
    --dates 20250325 20250326 20250327 20250328 20250422 20250423 20250424 20250425
python scripts/run_robustness.py --gold /dev/shm/fin556/gold --out results/e6 \
    --e4 results/e4/test.csv --threads 32 \
    --event-gold /dev/shm/fin556/gold_event \
    --event-fit 20250325,20250326,20250327,20250328 \
    --event-test 20250422,20250423,20250424,20250425 2>&1 | tee e6.log
```

- **Expected:** E5's 21-out-of-21 daily wins suggest the GBM's edge is
  significant up to 500 ms; the edge should be weaker at the open and in the
  tariff regime, and almost no predictions should be big enough to pay the
  spread.
- **Results:** [Results → E6](results.md#e6-evaluation-and-robustness)

---

## E7: Trading costs and latency (backtest)

- **Question:** Does any predictive edge survive the bid-ask spread, fees,
  slippage and execution latency? Three parts (ticket T9):
    - **E7a:** crossing the spread when the forecast is strong, against an
      oracle (trades on the actual move) and a random benchmark
    - **E7b:** an order-level fill simulator that tracks our place in the
      queue, verified on its own
    - **E7c:** quoting both sides with vs without the signal withdrawing
      the side about to be picked off; the signal's value is the difference
- **Rules:** decisions no earlier than `capture_ts_ns` plus a reaction time,
  orders and cancels delayed to the exchange; fees and rebates; 100 shares,
  no market impact, flat every night. **No tuning on April:** every strategy
  setting is chosen on the validation days (17–31 March) with models trained
  on the training days only, then April is run once.
- **Step 0: train-only models and March signals.** The final models (T8)
  were refit on train + validation, so their March predictions are
  in-sample. `export_signals.py --model-set train-only` fits the linear
  models on the training days only, and LightGBM on the training days with
  E5's settings and the number of rounds E5's early stopping chose (so it
  reproduces E5's validation-stage models exactly), saves them in
  `models/train_only/` and exports the 11 validation days. Its `check.csv`
  should match E5's validation R² (`results/e5/valid.csv`, e.g. 2.62% at
  100 ms). The March feature files are rebuilt first to add `capture_ts_ns`,
  as for April in T8:

```bash
python scripts/build_features.py --source box:fin556/silver \
    --dest /dev/shm/fin556/gold_t8 --from 20250317 --to 20250331 --jobs 4
python scripts/export_signals.py --model-set train-only \
    --gold /dev/shm/fin556/gold_t8 --train-gold /dev/shm/fin556/gold \
    --e4 results/e4/test.csv --out /dev/shm/fin556/signals_valid --threads 32 2>&1 | tee step0.log
rclone copy /dev/shm/fin556/signals_valid box:fin556/signals_valid
rclone copy models box:fin556/models
```

- **E7a: crossing the spread** (`scripts/run_taker.py`, `src/backtest/taker.py`).
  For each model (linear, LightGBM), horizon h (10 ms – 1 s) and strength q
  (top 10% / 1% / 0.1% of |prediction|): at each 100 ms row in the top q,
  send a marketable order for 100 shares in the predicted direction, close
  it h ms later by crossing back; one position at a time.
    - **Timing:** decision at `capture_ts_ns` + 20 µs reaction; the order
      reaches the exchange 85 µs later and fills against the **event-level
      book** (silver) in force at that instant, walking deeper levels if the
      best is too small; the exit fills at arrival + h the same way.
      Sensitivity: order delay 0 and 500 µs.
    - **Costs:** $0.0030 per share each way (also reported without fees).
    - **P&L per share, split:** the move the model predicted (from the
      signal time) → the mid move after latency → minus the spread paid in
      and out → minus fees.
    - **Choice:** |prediction| cut-offs from the March signals (train-only
      models); each model's (h, q) chosen on March by mean daily net P&L;
      April run once. Full April grid reported as sensitivity.
    - **Benchmarks:** the **oracle** trades on the actual move (top q of
      |actual move|), the most any forecast could earn; **random** uses the
      LightGBM trade times with random direction, the pure cost of crossing.

```bash
# silver order books for the 11 March + 21 April days (a few GB)
rclone copy box:fin556/silver /dev/shm/fin556/silver_book --transfers 8 \
    --include "nvda_2025031[7-9]_book.parquet" --include "nvda_2025032*_book.parquet" \
    --include "nvda_2025033*_book.parquet" --include "nvda_202504*_book.parquet"
python scripts/run_taker.py --signals-valid /dev/shm/fin556/signals_valid \
    --signals /dev/shm/fin556/signals --book /dev/shm/fin556/silver_book \
    --out results/e7a 2>&1 | tee e7a.log
```

- **E7b: the fill simulator** (`src/backtest/queue.py`, check:
  `scripts/check_simulator.py`). With 100-share orders and no market impact,
  each of our resting orders can be simulated on its own against the real
  messages at its price level:
    - the day's messages are turned once (vectorised) into changes of
      displayed size per price level, each tagged with the order it belongs
      to and when that order joined the queue
    - our order joins the **back** of the queue; executions and cancels of
      orders **ahead** of us move us up (a replace loses priority, so it
      leaves the queue ahead of us); cancels of later orders don't
    - an execution at our price with nothing ahead fills us; the market
      trading **through** our price (a bid executing below our bid, or an ask
      posted at or below it) fills the rest
    - our cancels take effect at their exchange arrival time
    - hidden executions don't move the displayed queue (and their side isn't
      reported), so they're ignored
  - **Verification:** hand-built message streams with known answers (every
    rule above), agreement with the T1 book rebuild at every top-5 level,
    and on real days: 2,000 random "post and wait" orders per day (best bid or
    ask, cancelled after 10 s) checked against the rebuilt book (queue at
    entry, fill times, trade-throughs), with fill rates by queue size and
    markouts at 100 ms / 1 s / 5 s.

```bash
# silver messages for the same 32 days (several GB; check df -h /dev/shm first)
rclone copy box:fin556/silver /dev/shm/fin556/silver_msgs --transfers 8 \
    --include "nvda_2025031[7-9]_messages.parquet" --include "nvda_2025032*_messages.parquet" \
    --include "nvda_2025033*_messages.parquet" --include "nvda_202504*_messages.parquet"
python scripts/check_simulator.py --messages /dev/shm/fin556/silver_msgs \
    --book /dev/shm/fin556/silver_book --out results/e7b 2>&1 | tee e7b.log
```

- **E7c: quoting with vs without the signal** (`src/backtest/quoting.py`,
  `scripts/run_quoting.py`). At every 100 ms row, for each side, keep a
  100-share order at the current best price; an order at the right price is
  left alone (keeps its queue place), otherwise cancelled and re-posted;
  after a fill the side is re-posted at the next row; inventory limit ±500;
  quoting stops at 15:59 and any position is closed by crossing the spread.
    - **S0:** always quote both sides.
    - **S1 (model, horizon, w):** withdraw the offer when the forecast is in
      the top w of |forecast| and positive (price about to rise), the bid
      when it is in the top w and negative. Models linear / LightGBM,
      horizons 10 / 100 ms, w ∈ {50%, 25%, 10%, 1%}; cut-offs from March.
    - Fills from the E7b simulator; $0.0020 rebate per filled share; $0.0030
      fee on the closing trade; decisions at capture time + 20 µs, orders and
      cancels arrive 85 µs later; the strategy knows its fills up to the
      row's time.
    - **Choice and test:** each model's best S1 chosen on March (mean daily
      net); April run once. **The signal's value = S1 − S0 per April day**,
      with a t-test across days, share of days better and a day-bootstrap
      interval; markouts; tariff week vs the rest.
    - **Sensitivity** (S0 and the chosen S1s): order delay 0 / 500 µs; the
      pessimistic rule (fills only when the market trades through our price);
      rebate $0 / $0.0020 / $0.0032.

```bash
python scripts/run_quoting.py --signals-valid /dev/shm/fin556/signals_valid \
    --signals /dev/shm/fin556/signals --messages /dev/shm/fin556/silver_msgs \
    --book /dev/shm/fin556/silver_book --out results/e7c --jobs 6 2>&1 | tee e7c.log
```

- **Results:** [Results → E7](results.md#e7-backtest) (step 0, E7a, E7b, E7c)

---

## E8: C++ vs Python ITCH parser

- **Question:** Can the C++ parser replace the Python one for full trading
  days? Is its output identical on real data, and how much faster is it?
- **Data:** the E1 file,
  `xnas_pcaps/20250203/ny4-xnas-tvitch-a-20250203T143000.pcap.zst`
  (1.1 GB compressed, 10 minutes from the 09:30 open, all symbols scanned,
  NVDA kept). Plus synthetic multi-file captures in `tests/test_parser.py`.
- **Run on:** course VM. The VM has no zstd headers and no sudo, so zstd
  1.5.6 was built in the home folder and linked statically.
- **Commands:**

```bash
# build zstd without sudo, then build and test the parser
cd ~ && curl -L -o zstd-1.5.6.tar.gz https://github.com/facebook/zstd/releases/download/v1.5.6/zstd-1.5.6.tar.gz
tar xzf zstd-1.5.6.tar.gz && make -C zstd-1.5.6/lib -j16 libzstd.a
cd ~/Documents/project_repo && make test ZSTD_DIR=$HOME/zstd-1.5.6

# real file: time both parsers and compare the CSVs byte for byte
mkdir -p /tmp/one && ln -sf /db_pcaps/xnas_pcaps/20250203/ny4-xnas-tvitch-a-20250203T143000.pcap.zst /tmp/one/
time ./itch_parser /tmp/one --tickers NVDA --outdir /tmp/out_cpp
time python parser/itch_parser.py /tmp/one --tickers NVDA --outdir /tmp/out_py
cmp /tmp/out_cpp/itch_orders_all.csv /tmp/out_py/itch_orders_all.csv && echo "REAL FILE: identical"
```

- **Results:** [Results → E8](results.md#e8-c-vs-python-itch-parser)

**Follow-up (29 Nov): pcapmbo as a third parser.** The same file, decoded by
both course parsers and by [pcapmbo](https://github.com/FIN-556-Market-Microstructures/pcapmbo)
0.1.0, the open-source package from #22. Tickers NVDA, AAPL and TSLA, with the
order book on and `--include-admin`. Run on an Apple M4 Pro laptop, with the
file copied locally from Box (not committed anywhere). Each parser runs as its
own process, so wall time and peak memory are measured the same way for all
three. The script also compares every row and field, including the side and
price the course parsers take from their order book.

```bash
pip install "pcapmbo[arrow]"
git clone https://github.com/FIN-556-Market-Microstructures/pcapmbo
python pcapmbo/scripts/compare_with_course_parser.py <folder with 20250203/> \
    --course-parser parser/itch_parser.py --cpp-parser ./itch_parser \
    --symbols NVDA,AAPL,TSLA --max-files 1
```

---

## E9: Features on real data: build and sanity check

- **Question:** Do the T3 features look right on real NVDA data? Specifically:
  are the prices, spreads and labels plausible, and does OFI behave as the
  literature says? And as a first preview (not a test), how much does OFI
  predict *future* price changes?
- **Data:** the 61 study days from E3 (silver in Box) → features at a 100 ms
  clock, regular hours (09:30–16:00 ET). Sanity check on one day, 3 Feb 2025.
- **Commands:**

```bash
# build (VM, in RAM, Box -> Box)
python scripts/build_features.py --source box:fin556/silver --dest box:fin556/gold \
    --from 20250203 --to 20250430 --sample 100ms --jobs 6
```

```python
# sanity check on one day
f = pd.read_parquet("features_nvda_20250203_100ms.parquet")
f["ofi_l1_100ms"].corr(f["ret_100ms"])         # predictive
f["ofi_l1_1s"].corr(f["mid"].diff(10))          # contemporaneous: same 1 s window
```

- **Expected:** NVDA prices and a ~1-tick spread; most 10 ms labels exactly
  0; a clearly positive contemporaneous OFI–price correlation (Cont, Kukanov
  & Stoikov 2014); small predictive correlations.
- **Results:** [Results → E9](results.md#e9-features-on-real-data-build-and-sanity-check)

---

## E10: Direction of the next price move (event time)

- **Question:** At each order book event, can we forecast the probability
  that the **next** mid-price change is up rather than down, and can those
  probabilities be trusted? E4–E6 showed the direction is predictable but
  the size is tiny, and that predictability is concentrated right after book
  events; a strategy that posts quotes needs exactly this probability.
- **Data:** all 61 days, features at every 10th book event (built with
  `--sample event --keep-every 10`), the same 38 features and the same frozen
  split (train Feb 3 – Mar 14, validate Mar 17–31, test April).
- **Label** (`src/ofi/labels.py`): `next_dir` = +1 / −1, the direction of
  the next change in mid after the event, however long it takes;
  `next_dt_ms` = the time until it. Computed from every book event before
  thinning, so it is exact. Rows with no change before 16:00 are dropped.
- **Spec** (`scripts/run_direction.py`, ticket T7b):
    1. Four models, from simplest to richest:
        - base rate: always the training share of up moves (no skill)
        - logistic regression on queue imbalance alone (the classic
          predictor; Gould & Bonart 2016)
        - logistic regression on all 38 features (L2 strength chosen on
          validation)
        - LightGBM classifier on all 38 features (8 settings, chosen on
          validation; early stopping on validation log loss)
    2. Each refit on train + validation and scored once on April:
        - accuracy, log loss, log-loss skill (share of the base rate's log
          loss removed), AUC, Brier score
        - calibration: do forecasts of 70% go up 70% of the time?
        - accuracy of the most confident forecasts
        - per day, and by spread, time of day, volatility, activity and
          (in hindsight) time until the next move
    3. Significance of each step up (base → queue imbalance → logistic →
       LightGBM): Diebold-Mariano on log loss, day-level t-test and day
       bootstrap.
    4. LightGBM feature importance (split gain, SHAP); final models saved to
       `models/` for T8.
- **Commands** (full walk-through, including Box access, on
  [Run on a new machine](new-machine.md)):

```bash
python scripts/build_features.py --source box:fin556/silver \
    --dest /dev/shm/fin556/gold_event10 --sample event --keep-every 10 --jobs 2
python scripts/run_direction.py --gold /dev/shm/fin556/gold_event10 \
    --out results/e10 --threads 32 2>&1 | tee e10.log
```

- **Expected:** queue imbalance alone well above 50% accuracy, highest at a
  1-tick spread (the literature reports roughly 60–70% for large-tick
  stocks); the full models a few points better, mostly from recent OFI and
  activity; good calibration for LightGBM.
- **Run:** on the course VM (#43): full data (no `--every`), `--threads 32`,
  40.8 min, tests 101 passed / 6 skipped. The only change from the commands
  above was the scratch folder (`/dev/shm/<user>` instead of
  `/dev/shm/fin556`). `gold_event10` (61 days) is in Box
  `fin556/gold_event10`, the results in `fin556/results/e10`, the three
  models in `fin556/models`.
- **Export** (#50): the probabilities are in Box `fin556/signals` as
  `nvda_<date>_event10_signals.parquet` for the 21 April days (see
  [Shared schema](schema.md#signals-for-the-backtest)). The export also
  rewrote the 100 ms signal files; their April R² matches E5 on all 12
  columns, and the features matched the evaluated build for all 21 days.
  The run's `check.csv` is now in `fin556/signals` for future exports to
  compare against.

```bash
python scripts/export_signals.py --gold /dev/shm/fin556/gold_t8 \
    --train-gold /dev/shm/fin556/gold --event-gold /dev/shm/fin556/gold_event10 \
    --out /dev/shm/fin556/signals
```

- **Results:** [E10](results.md#e10-direction-of-the-next-price-move-event-time).
  April accuracy 61.6% (queue imbalance alone) to 63.8% (LightGBM), every
  step significant on 21 of 21 days, LightGBM well calibrated. The confident
  forecasts are mostly about moves less than a millisecond away.

---

## E11: Break-even map

- **Question:** E7 showed every strategy loses. By how much, and what would
  have to change for it to break even: lower fees, narrower spreads, a
  higher rebate, a more accurate signal, or a signal that avoids the fills
  that get picked off?
- **Data:** the E7 results only (`results/e7a`, `e7b`, `e7c`: settings grids,
  the chosen strategies' trades and fills, the simulator's 64,000 test
  orders). No market data and no new simulation: each break-even level is
  solved from the per-share costs and gains E7 measured, holding everything
  else fixed.
- **Spec** (`scripts/break_even.py`; costs as in E7: taker fee $0.0030 per
  share each way, rebate $0.0020, highest rebate tested $0.0032):
    1. **Taking liquidity** (E7a grid, 30 model settings plus oracle and
       random): cost per share = round-trip spread paid + fees; coverage =
       move captured / cost; break-even fee per side; widest round-trip
       spread at which it would pay; share of the oracle's move captured vs
       needed.
    2. **Hit rate needed** for the chosen E7a settings with the same move
       sizes and costs, by spread at entry; and the bound for trading the
       next mid change alone (the E10 target).
    3. **Posting quotes:** break-even rebate (= minus the 1 s markout) for
       single posted orders by queue size, fill type, spread and time to fill
       (E7b); for every E7c quoting strategy (from its net and rebates per
       share); and by fill type for the chosen E7c strategies.
    4. **Upper bound for a quoting signal:** if a signal could skip every fill
       where the price then moves through our quote, at no other cost, would
       quoting break even, and what share of those fills must it skip?
- **Commands** (on any machine with the E7 results downloaded; seconds):

```bash
python scripts/break_even.py --results results --out results/e11
```

- **Results:** [E11](results.md#e11-break-even-map). Taking liquidity can't
  break even at any fee, spread or achievable accuracy; quoting would need a
  rebate of about 0.5¢ per share, or a signal that skips nearly every
  trade-through fill at the highest rebate tested.

---

## E12: Event-time quoting with the E10 probabilities

- **Question:** E7c's signal didn't help quoting when it decided every
  100 ms. Acting at book events with the E10 probabilities, after a
  realistic delay, does it avoid enough of the fills that get picked off,
  and does it beat pulling quotes at random? E11 sets the bar: at a 0.32¢
  rebate, a signal would have to skip 97–99% of trade-through fills (ticket
  T10).
- **Step 0: train-only E10 models and March event signals.** As in T9's
  step 0, settings must be chosen on March with models that never saw
  March. `export_signals.py --model-set train-only --event-gold` refits the
  three E10 models on the 29 training days of `gold_event10`:
    - queue imbalance alone, no penalty
    - the 38 features with E10's L2 strength (0.0001)
    - LightGBM with E10's settings and its 1,241 rounds
  It saves them in `models/train_only/` and writes
  `nvda_<date>_event10_signals.parquet` for the 11 validation days next to
  the March clock files. E10's validation stage fit the same models on the
  same rows, so `check_event.csv` must match `results/e10/valid.csv`
  (qi_logit 0.6152 / 0.6566 accuracy / log loss, logit α = 0.0001
  0.6224 / 0.6493, final gbm 0.6421 / 0.6262). The March clock files are
  rewritten unchanged, so `check.csv` must equal the one already in Box.

```bash
rclone copy box:fin556/gold_event10 /dev/shm/fin556/gold_event10 --transfers 8
rclone copy box:fin556/gold /dev/shm/fin556/gold --transfers 8
rclone copy box:fin556/models models --transfers 8
rclone copy box:fin556/results/e10 results/e10
python scripts/build_features.py --source box:fin556/silver \
    --dest /dev/shm/fin556/gold_t8 --from 20250317 --to 20250331 --jobs 2
python scripts/export_signals.py --model-set train-only \
    --gold /dev/shm/fin556/gold_t8 --train-gold /dev/shm/fin556/gold \
    --event-gold /dev/shm/fin556/gold_event10 --e4 results/e4/test.csv \
    --out /dev/shm/fin556/signals_valid --threads 32 2>&1 | tee step0e.log
```

- **Step 0 result** (course VM): reproduced E10's validation stage. LightGBM
  identical to every printed digit (accuracy 0.6421409543, log loss
  0.6262434750); queue imbalance alone and the logistic model the same to
  ~1e-10 (one row of 5,393,931 on the other side of 50% for the logistic,
  from E10 scoring float32 features). The March clock files are unchanged
  (`check.csv` identical). In Box: `signals_valid` (11 March event files,
  `check_event.csv`, `step0e.log`) and `models/train_only/*_dir_event10.*`.
- **Quoting backtest** (`scripts/run_event_quoting.py`, reusing E7c's
  `backtest.quoting` engine and helpers). Decisions at every 10th book event
  (the event10 signal rows), same quoting rules as E7c:
    - **S0:** quote both sides, no signal (re-decided at every event row).
    - **S1e (model, w):** withdraw the offer when `p_up_<model>` is in the top
      w of |p − 0.5| and above 0.5, the bid when below; models gbm, logit,
      qi_logit; w ∈ {50%, 25%, 10%, 1%}; cut-offs from March.
    - **Choice on March by equal-volume gain over S0**, (net per share of S1e
      − net per share of S0) × S1e's shares, not by net P&L, which rewards
      trading less (the E7c lesson).
    - **Shifted control** for each chosen setting: its own pull pattern
      shifted in time by a random offset within the day (5 offsets). Same
      pull rate and run lengths, no link to what happens next; pulling at
      random row by row would instead churn the queue and handicap the
      control.
    - **Exchange-time bound:** S0 and the chosen settings deciding at the
      exchange timestamp with no reaction or order delay. Not tradable; it
      shows what latency costs.
    - Sensitivity for S0 and the chosen settings: order delay 0 / 500 µs,
      pessimistic fills, rebates 0 / 0.20 / 0.32¢ and the break-even rebate.
    - Diagnostics: trade-through fills avoided and queue fills lost (share of
      S0's, against E11's bar), and the accuracy of the pulls by time to the
      next mid move (≤ 0.3 ms is before our order or cancel can arrive).

```bash
# messages and books for the 11 March + 21 April days (as in E7), event signals
for kind in messages book; do
  rclone copy box:fin556/silver /dev/shm/fin556/silver_${kind/messages/msgs} --transfers 8 \
    --include "nvda_2025031[7-9]_${kind}.parquet" --include "nvda_2025032*_${kind}.parquet" \
    --include "nvda_2025033*_${kind}.parquet" --include "nvda_202504*_${kind}.parquet"
done
rclone copy box:fin556/signals /dev/shm/fin556/signals --include "*event10_signals.parquet"
rclone copy box:fin556/signals_valid /dev/shm/fin556/signals_valid --include "*event10_signals.parquet"
# time one March day first, then the full run
python scripts/run_event_quoting.py --signals-valid /dev/shm/fin556/signals_valid \
    --signals /dev/shm/fin556/signals --messages /dev/shm/fin556/silver_msgs \
    --book /dev/shm/fin556/silver_book --out results/e12_profile --days 1 --jobs 1
python scripts/run_event_quoting.py --signals-valid /dev/shm/fin556/signals_valid \
    --signals /dev/shm/fin556/signals --messages /dev/shm/fin556/silver_msgs \
    --book /dev/shm/fin556/silver_book --out results/e12 --jobs 6 2>&1 | tee e12.log
```

- **Run** (course VM, 36 min, 6 jobs): every simulation and table finished, then
  saving the per-fill file failed on the VM's full disk (the disk is shared;
  our files are 1.3 GB of it). `summary.md` was rebuilt from the saved tables
  with `--resummarize`, writing to `/dev/shm`; the script now saves the summary
  first. Results in Box `fin556/results/e12`.
- **Results:** [E12](results.md#e12-event-time-quoting-with-the-e10-probabilities).
  Deciding at book events nearly halves plain quoting's loss per share; the
  LightGBM signal adds a significant but tiny +$167/day at equal volume; with
  no delays the same quoting would profit at a 0.32¢ rebate.
