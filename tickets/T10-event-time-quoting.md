T10: Event-time quoting with the E10 probabilities (experiment E12)

**Status: done.** Step 0 reproduced E10's validation exactly; E12 run on the course VM (36 min) and written up (Results → E12).

## Goal

Find out whether the E10 direction probabilities, used **at book events** instead of every 100 ms, stop a market maker's quotes from being picked off often enough to matter. This finishes what T9 left open: T9 promised to rerun quoting (E7c) with the event-time signal once E10 existed, and report both.

| Part | What | Who |
|---|---|---|
| **A. Step 0** | Train-only E10 models and March event-time signals, so settings can be chosen without touching April | build: dev (or Claude); run: VM |
| **B. E12 build** | Event-time version of the quoting backtest, with a random control and a zero-latency bound | dev (or Claude) |
| **C. E12 run** | Choose settings on March, run April once, report | VM |

## Why (what E7c, E10 and E11 told us)

- **E7c:** quoting both sides loses −$15.4k per April day (−0.29¢ per share). Pulling the side the 100 ms forecast said would be picked off cut the loss only because it traded less: at equal volume the gain was −$285 (linear) and +$57 (LightGBM) per day, neither significant. The likely reason: a decision every 100 ms comes too late, since the damage happens within ~100 ms of a fill.
- **E10:** at book events, the next mid move's direction is predictable (63.8% accuracy for LightGBM, calibrated). But the confident forecasts are mostly about moves **less than a millisecond away**: the top 1% are 94.9% right, with a median time to the move of 0.0 ms.
- **E11 sets the bar.** Fills from waiting our turn in the queue roughly break even at the highest rebate tested (0.32¢); fills where the price moves through our quote lose 0.55¢ and are ~63% of the volume. At a 0.32¢ rebate, a signal would have to skip **97–99% of trade-through fills while keeping every other fill**; at our 0.20¢ rebate, not even that is enough.

So the question is narrow and testable: **acting at book events, after a realistic delay, how many trade-through fills does the signal avoid, at what cost in good fills, and is it better than pulling quotes at random?** A clear "no" is a valid result. It would close the project's main question with evidence.

## Inputs (all in Box)

| Data | Where | Used for |
|---|---|---|
| Event-time signals, April | `fin556/signals/nvda_<date>_event10_signals.parquet` (21 files) | `p_up_qi_logit`, `p_up_logit`, `p_up_gbm` at every 10th book event, with `capture_ts_ns` and the best quotes |
| Event features, all days | `fin556/gold_event10/` (61 files, 4.1 GB) | fitting the train-only E10 models; March event signals |
| 100 ms features, all days | `fin556/gold/` | drift check in step 0 |
| Clock signals and train-only models, March | `fin556/signals_valid/`, `fin556/models/train_only/` | the March clock files the export rewrites, compared with what's there |
| E10 final models | `fin556/models/*_dir_event10.*` | settings (logistic strength, LightGBM parameters and rounds) for the train-only refit |
| Messages and books, 32 days | `fin556/silver/nvda_<date>_{messages,book}.parquet` (11 March + 21 April days) | fill simulation (E7b) and prices |
| E10 validation scores | `fin556/results/e10/valid.csv` | the step 0 check |

## Rules (as T9, plus three for event time)

1. **No tuning on April.** Every setting (model, threshold) is chosen on the 11 validation days (17–31 March) with **train-only** models, then April is run once. Sensitivity results are reported, not used to pick.
2. **Latency.** A decision on an event row is made at its `capture_ts_ns` + 20 µs reaction; orders and cancels reach the exchange 85 µs later; fills are judged at arrival; an order can fill while its cancel is in flight. (Capture runs ~167 µs behind the exchange, so the total from exchange event to our order arriving is ~270 µs.)
3. **Costs.** Rebate $0.0020 per filled posted share; $0.0030 per share to close any position at 15:59 by crossing; sensitivity rebates $0 / $0.0020 / $0.0032.
4. **Same quoting rules as E7c.** 100 shares per side at the best price; an order at the right price keeps its queue place; inventory ±500; stop at 15:59, flatten 1 s later. Only the decision times and the signal change.
5. **(new) Compare at equal volume and against random.** Pulling quotes reduces volume, and in a losing environment trading less always "helps". Every signal strategy is reported (a) per share, (b) scaled to S0's volume, and (c) against a random control that pulls the same share of decisions at random.
6. **(new) Report by time to the next move.** For every pull decision, record the realised `next_dt_ms` (checking only, never for deciding). Show how much of the benefit comes from moves that happened before our order or cancel could reach the exchange (< ~0.3 ms). That part isn't reachable, however good the forecast.
7. **(new) A zero-latency bound, clearly labelled.** Also run the best signal deciding at the exchange timestamp with no delays. This isn't a strategy anyone could run; it shows how much of the edge the delay costs.

---

## Part A: Step 0 (train-only E10 models, March event signals)

**Build** (`src/ofi/signals.py`, `scripts/export_signals.py`):

- `fit_train_only_direction(...)`: refit the three E10 models on the **29 training days only** of `gold_event10`:
    - `qi_logit`: logistic on queue imbalance alone, no penalty
    - `logit`: the 38 features, with the strength E10 chose (read from the final `logit_dir_event10.json`: `alpha`)
    - `gbm`: LightGBM classifier with E10's parameters and its number of rounds (read from the final `gbm_dir_event10.txt`: parameters and `num_trees()`)
    - save as `models/train_only/{qi_logit,logit}_dir_event10.json` and `gbm_dir_event10.txt`, with `trained_on` and `experiment` in their metadata
- `export_signals.py --model-set train-only --event-gold <dir>`: fit those models if missing, then write `nvda_<date>_event10_signals.parquet` for the 11 March days next to the existing March clock files, and a **`check_event.csv`**: accuracy and log loss of each model on March.
- The in-sample guard must still refuse training days for train-only models.
- Tests (synthetic): the train-only direction models never see validation days; the files have the same columns as the April event files; the guard still works.

**Check:** E10's validation-stage LightGBM was fit on all training rows with the same parameters and rounds, and both logistic models are deterministic, so `check_event.csv` must match E10's `valid.csv` to 4 decimals: rows `qi_logit` (accuracy 0.6152, log loss 0.6567), `logit alpha=0.0001` (0.6224, 0.6493) and the final `gbm` row (1,241 rounds: 0.6421, 0.6262), not the "tuning, 1/5 of train" rows. If it doesn't, stop: the March signals wouldn't be what E10 validated.

## Part B: E12 build (event-time quoting)

**Built** as `scripts/run_event_quoting.py` (a new script reusing E7c's engine `backtest.quoting` and the helpers in `run_quoting.py`, so E7c's runner and results stay as they were):

- `--event`: read `nvda_<date>_event10_signals.parquet` instead of the 100 ms files. `run_quoting()` already takes any table of decision rows (`ts_ns`, `capture_ts_ns`, `bid_px_1`, `ask_px_1`) plus pull flags, so it shouldn't need changes beyond speed.
- **Strategies:**
    - **S0e:** quote both sides, deciding at every event row (no signal). Needed because deciding more often changes S0 itself (it re-posts sooner after price moves).
    - **S1e (model, w):** withdraw the **offer** when `p_up_<model>` is in the top w of |p − 0.5| and above 0.5 (price about to rise), the **bid** when in the top w and below 0.5. Models `gbm`, `logit`, `qi_logit`; w ∈ {50%, 25%, 10%, 1%}; cut-offs from March.
    - **Shifted control:** for each chosen setting, its own pull pattern shifted in time by a random offset within the day (5 offsets). Same pull rate and run lengths, no link to what happens next. (Pulling at random row by row would flip quotes on and off constantly and lose queue position, an unfair handicap.)
    - **S1e-0:** the chosen S1e deciding at `ts_ns` with no reaction or order delay. The upper bound from rule 7.
    - **S2e (optional):** S1e plus inventory lean: also withdraw the side that would add to an existing position when the signal agrees with the risk.
- **Per decision diagnostics** (checking only): for each pull, the realised `next_dir` and `next_dt_ms`; then the share of pulls that were right, by time to the next move (≤ 0.3 ms, 0.3–1 ms, 1–10 ms, 10–100 ms, > 100 ms).
- **Fill accounting:** for S0e vs each S1e, the trade-through fills avoided (share of S0e's) and the queue fills lost (share of S0e's), matched by time. This is the number to compare with E11's 97–99%.
- Speed: event rows are ~780k per day (vs 234k at 100 ms). Profile one day first; the `OrderCache` memo should absorb most of the extra simulation. If it's more than ~3× E7c's run time, vectorise the "same price, keep it" path before running the grid.
- Tests (synthetic, as `tests/test_quoting.py`): event mode uses only past signal rows; R pulls at the requested rate; S1e-0 uses `ts_ns`; the equal-volume comparison matches a hand calculation.

## Part C: E12 run and report

**March (choose):** S0 and every S1e on the 11 days with train-only signals; choose each model's best S1e by its **equal-volume gain** over S0 ((net per share of S1e − net per share of S0) × S1e's shares), not by net P&L, which rewards trading less.

**April (once):** S0, every S1e (as a grid), the shifted controls for each chosen setting, and the exchange-time bound for S0 and the chosen settings. Sensitivity for S0e and the chosen S1e: order delay 0 / 500 µs; pessimistic fills (trade-through only); rebates 0 / 0.20 / 0.32¢.

**Report** (`results/e12/summary.md`, then the Results page):

- net per day and per share; volume; edge and markouts at 100 ms / 1 s; trade-through share
- **the signal's value**: S1e − S0e per day (mean, t-test across days, share of days better, day bootstrap), **at equal volume**, and **S1e − R** at the same pull rate
- trade-through fills avoided and queue fills lost, against E11's bar
- accuracy of the pull decisions by time to the next move, and the benefit lost between S1e-0 and S1e (what latency costs)
- **E7c vs E12 side by side:** the same strategy deciding every 100 ms vs at book events
- the break-even rebate of each strategy (E11 method)
- by regime: tariff week vs rest, 1-tick vs wider spread, time of day

**Expected** (stated before running): S1e beats R and the 100 ms S1 per share, mostly from decisions on moves more than ~0.3 ms away; it avoids a minority of trade-through fills, far short of 97–99%; no setting breaks even at 0.20¢. S1e-0 looks much better, showing that the remaining edge needs exchange-level speed.

---

## Instructions: set up and run (Parts A and C, on the course VM)

The **E10 ticket** (`E10-run-direction-experiment.md`) has the full machine setup for a new person: Python environment, rclone, connecting your own Box login. On the course VM with everything already set up:

```bash
cd ~/Documents/project_repo && git checkout main && git pull && source .venv/bin/activate
python -m pytest tests -q              # no failures
rclone lsd box:fin556                  # gold, gold_event10, models, results, signals, signals_valid, silver
df -h /dev/shm                         # needs ~25 GB free for all of the below
```

### A. Step 0 (after the Part A code is merged)

```bash
mkdir -p /dev/shm/fin556
rclone copy box:fin556/gold_event10 /dev/shm/fin556/gold_event10 --transfers 8
rclone copy box:fin556/gold /dev/shm/fin556/gold --transfers 8
rclone copy box:fin556/models models --transfers 8                 # final + train_only models
rclone copy box:fin556/signals_valid /dev/shm/fin556/signals_valid_ref --include "check.csv"
rclone copy box:fin556/results/e10 results/e10

# March 100 ms features with capture time (as in T9 step 0)
python scripts/build_features.py --source box:fin556/silver \
    --dest /dev/shm/fin556/gold_t8 --from 20250317 --to 20250331 --jobs 2

python scripts/export_signals.py --model-set train-only \
    --gold /dev/shm/fin556/gold_t8 --train-gold /dev/shm/fin556/gold \
    --event-gold /dev/shm/fin556/gold_event10 --e4 results/e4/test.csv \
    --out /dev/shm/fin556/signals_valid --threads 32 2>&1 | tee step0e.log
```

**Check:** `check_event.csv` matches `results/e10/valid.csv` (see Part A), and `check.csv` equals `/dev/shm/fin556/signals_valid_ref/check.csv`, so the March clock files are unchanged. Then upload:

```bash
cp step0e.log /dev/shm/fin556/signals_valid/
rclone copy /dev/shm/fin556/signals_valid box:fin556/signals_valid --transfers 8
rclone copy models/train_only box:fin556/models/train_only --include "*_dir_event10.*"
```

### C. E12 (after the Part B code is merged)

```bash
# messages and books for the 11 March + 21 April days (as in E7)
for kind in messages book; do
  rclone copy box:fin556/silver /dev/shm/fin556/silver_${kind/messages/msgs} --transfers 8 \
    --include "nvda_2025031[7-9]_${kind}.parquet" --include "nvda_2025032*_${kind}.parquet" \
    --include "nvda_2025033*_${kind}.parquet" --include "nvda_202504*_${kind}.parquet"
done
rclone copy box:fin556/signals /dev/shm/fin556/signals --transfers 8 --include "*event10_signals.parquet"
rclone copy box:fin556/signals_valid /dev/shm/fin556/signals_valid --transfers 8 --include "*event10_signals.parquet"

tmux new -s e12
python scripts/run_event_quoting.py --signals-valid /dev/shm/fin556/signals_valid \
    --signals /dev/shm/fin556/signals --messages /dev/shm/fin556/silver_msgs \
    --book /dev/shm/fin556/silver_book --out results/e12 --jobs 6 2>&1 | tee e12.log
```

- `--jobs`: days run at once. Each job holds one day's messages and level events (several GB on the busiest April days). Use 6 on the course VM; fewer if memory runs out.
- Time one March day first: the same command with `--out results/e12_profile --days 1 --jobs 1` (it stops after March day 1 and prints the time).

Upload:

```bash
cp e12.log results/e12/
rclone copy results/e12 box:fin556/results/e12
rm -rf /dev/shm/fin556                 # frees the RAM
```

Then post "E12 done, results in Box `fin556/results/e12`" and the contents of `results/e12/summary.md`.

---

## Rules (for whoever runs it, and for Claude if it's helping)

- **Don't change the code** to make something work. If a test or run fails, stop and report the error with `tail -30` of the log; fixes go in a pull request. Changing `--jobs`, `--threads` or folder paths is fine.
- **Never commit or push data, results, models or logs.** They go to Box only.
- **Never print or share `rclone.conf`** or any token. Use your own Box login.
- **Don't delete anything in Box.** The only overwrites are `fin556/signals_valid` (adding the event files and rewriting identical clock files) and only after the step 0 checks pass.
- **April is run once.** If the April results look wrong, investigate and report; don't change settings and rerun April to get a better number.

## Done when

- [ ] Part A code merged with tests; step 0 run; `check_event.csv` matches E10 validation; March event signals and train-only E10 models in Box
- [ ] Part B code merged with tests; one-day profile within ~3× E7c's time
- [ ] E12 run: settings from March, April once; S1e vs S0e (equal volume) and vs R, with per-day significance; fills avoided vs E11's bar; accuracy by time to the next move; S1e-0 bound; sensitivity tables
- [ ] `results/e12` in Box; E12 on the Experiments and Results pages; summary page and key findings updated with a plain answer: **does deciding at book events make the signal worth anything to a market maker?**
