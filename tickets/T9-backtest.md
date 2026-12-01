T9: Backtest (experiment E7: a, b, c)

**Status: done.** E7a, E7b and E7c run and written up (Results → E7). The event-time follow-up promised in E7c is ticket T10 (E12).

## Goal

Find out whether the signals can make money once real trading costs are included: the bid-ask spread, exchange fees and rebates, latency, and the queue in front of a posted order. Three parts:

| Part | Question | Strategy |
|---|---|---|
| **E7a** | Can we profit by **crossing the spread** when the forecast is strong? | Take liquidity: buy at the ask / sell at the bid, exit after h ms |
| **E7b** | (tool) **Would a posted order have been filled, and when?** | Order-level fill simulator, verified on its own |
| **E7c** | Does the signal make **posting quotes** (market making) profitable, or at least less unprofitable? | Quote both sides at the best price, with and without the signal pulling the side about to be picked off |

## Why (what E4–E6 told us)

- The forecasts get the **direction** right (60–75% of moves up to 500 ms, E5/E6) but the predicted **size** is a fraction of a tick: even the 0.1% most confident predictions are followed by moves averaging **under half the spread** (E6 sense check). So E7a is expected to lose; it puts a number on it.
- Direction without size is what a **market maker** can use. A posted quote earns the spread when it fills, but its main cost is **adverse selection**: getting filled just before the price moves through it. If the signal says the price is about to rise, withdrawing the offer avoids exactly those fills. E7c measures whether that saving is big enough.
- The answer may be negative. That is a valid result, as long as the simulation is credible. The credibility comes from E7b.

## Inputs (all in Box; nothing new to build upstream)

| Data | Where | Used for |
|---|---|---|
| Signal files, April | `fin556/signals/nvda_<date>_signals.parquet` (T8) | `pred_linear_<h>ms`, `pred_gbm_<h>ms`, quotes, `capture_ts_ns` |
| Event-time probabilities | `fin556/signals/nvda_<date>_event10_signals.parquet` (after E10) | `p_up_*`: the better signal for E7c, swapped in when available |
| Order-level messages | `fin556/silver/nvda_<date>_messages.parquet` | every add / execute / cancel / delete / replace, with order IDs: queue positions in E7b |
| Book (5 levels, every change) | `fin556/silver/nvda_<date>_book.parquet` | best bid/ask at any instant (latency-correct prices) |
| Tuning signals, March | made in step 0 below | choosing thresholds without touching April |

## Rules that apply to all three parts

1. **No tuning on April.** Every strategy parameter (thresholds, horizons, inventory limit, quote size) is chosen on the **validation days (17–31 March)** using models trained on the **training days only** (3 Feb – 14 Mar). April is run **once** with the chosen settings. Sensitivity results (other latencies, fees) are reported, not used to pick.
2. **Latency.** A decision based on a row can be made no earlier than its `capture_ts_ns` plus our reaction time (default **20 µs**; sensitivity 0, 100 µs, 1 ms). The order reaches the exchange after a further one-way delay (default **~85 µs**, half of the measured ~167 µs capture-to-exchange offset; sensitivity 0–500 µs). Prices and fills are taken at the moment the order *arrives*, not when it was decided. Cancels are delayed the same way: an order can fill while its cancel is in flight.
3. **Costs.** Defaults (Nasdaq-style; check against the current Nasdaq price list and state the source in the write-up):
    - taking liquidity: **$0.0030 per share** fee
    - posting liquidity that gets filled: **$0.0020 per share** rebate (tiers range ~$0.0010–0.0032)
    - sensitivity: no fees; fee with no rebate; best-tier rebate
4. **Small size, no impact.** We trade 100 shares at a time and assume our orders don't change other traders' behaviour. State this as a limitation.
5. **Every day ends flat.** Any position left at 15:59:50 is closed by crossing the spread (paying the fee). No overnight risk.
6. **Report gross and net.** Each strategy shows: mid-to-mid P&L (no costs), after the spread, after fees/rebates, and per-day numbers, so it's clear which cost kills or saves it.

---

## Step 0: tuning signals for March (shared by E7a and E7c)

The final models (T8) were refit on train + validation, so their March predictions are in-sample. For tuning we need models that have never seen March:

- `scripts/export_signals.py --model-set train-only`: refit the linear models on the training days only, and the LightGBM models on the training days with E5's chosen settings and the number of rounds E5 found by early stopping (`results/e5/valid.csv`), save them as `models/train_only/`, and export signal files for the **11 validation days** (`fin556/signals_valid/`). The in-sample guard must allow this (validation days are out of sample for train-only models) and still refuse training days.
- Same for the E10 direction models once E10 exists (`run_direction.py` already has the train-only fit internally; save it).
- Check: the March R² of the train-only LightGBM matches E5's validation table (`results/e5/valid.csv`, e.g. 2.62% at 100 ms).

## E7a: taking liquidity on strong forecasts

**Strategy**, per horizon h ∈ {10, 50, 100, 500, 1000} ms and model ∈ {linear, gbm}:

- At each 100 ms signal row, if `pred_<model>_<h>ms` is in the top *q* of |prediction| (q chosen on March from {10%, 1%, 0.1%}; the cut-off value is fixed from March and reused in April), send a marketable order for 100 shares in the predicted direction.
- It fills at the **best ask (buy) / best bid (sell) at arrival time** (from the event-level book), up to the displayed size; anything larger walks the book (rare at 100 shares).
- Exit after h ms by crossing the spread the other way (also at arrival-time prices).
- One position at a time per (model, horizon); signals during an open position are ignored.

**Benchmarks:**

- **Oracle:** the same rules but trading on the *realised* move (`ret_<h>ms` sign, top q by |ret|). This is the most any forecast could earn under these costs. If even the oracle loses at 10 ms, no model can win by crossing the spread at that horizon.
- **Random:** random direction, same trade times. Measures the pure cost of crossing (≈ −spread − 2 fees per round trip).

**Report** (April, per model × horizon × q chosen on March):

- trades per day; hit rate; average P&L per share: mid-to-mid, after spread, after fees
- total P&L per day (mean, median, share of positive days), Sharpe across days
- the same for oracle and random
- break-even: how big would the average predicted move need to be, in ticks, to pay for crossing?

**Expected:** gross (mid-to-mid) profit positive at 10–100 ms (the direction is right), net strongly negative (the move is a fraction of the ~1-tick round-trip cost plus fees). The oracle tells us how far off we are.

## E7b: order-level fill simulator (the tool)

`src/backtest/simulator.py` (Python first). Replays one day's messages in exchange time and keeps track of **our** resting orders as if they were in the real queue.

**What it must model:**

| Situation | Rule |
|---|---|
| We post a buy at price P (arrives at time t) | We join the **back** of the queue: the shares ahead of us are all displayed shares at P on the bid at time t. Remember **which order IDs** are ahead of us |
| An order ahead of us is executed | Shares ahead decrease by the executed size (price-time priority: executions at P hit the oldest orders first, so they're always ahead of us until the queue in front is gone) |
| An order ahead of us is cancelled or deleted (or reduced) | Shares ahead decrease by that amount. Cancels of orders that arrived **after** us change nothing |
| An order ahead of us is replaced | A replace loses priority: it leaves the queue ahead of us |
| An execution at P happens when nothing is ahead of us | **We fill** (fully or partly, by the size left after the queue ahead), at time of that execution |
| The price trades **through** P (a sell executes below our bid) | We must have filled by then: fill at P, at that time (conservative) |
| Hidden (non-displayed) executions at P (`TRADE` messages) | Displayed orders have priority on Nasdaq, so these don't reduce the queue ahead of us; record how often they occur |
| We cancel | Takes effect at decision + latency; fills before that count |
| The best price moves away from P | Our order just rests; it can still fill later if the price comes back |

**Outputs per fill:** time, side, price, size, queue position at entry, time in queue, and **markouts**: mid at fill + 100 ms, 1 s, 5 s minus fill price (signed so negative = adverse selection).

**Verification (must pass before E7c):**

1. **Hand-built message streams** with known answers: join behind 300 shares, 200 execute, 100 cancel ahead → we're first; next execution fills us. Cancels behind us don't help. A replace ahead moves us up. A trade-through fills us. A cancel in flight loses to an execution that arrives first.
2. **Invariants on a real day:** shares ahead never negative; never filled at a price the market never traded at or through; fill time ≥ arrival time; our queue position at entry equals the displayed size in the rebuilt book (T1) at that instant.
3. **Sanity on real data:** a "post and wait" order joining the best bid at random times: fill rate and average markout are in a plausible range (markout negative on average: that's adverse selection) and fill rate falls as the queue at entry grows.
4. **Speed:** one day of April (10–35M messages) in a reasonable time. If the pure-Python loop is too slow (likely: ~300M messages for April), compile the inner loop with **numba**, or port it to C++ like the ITCH parser, with a parity test proving identical fills on the same day (same idea as E8).

## E7c: quoting with and without the signal

**Strategies** (100 shares per side, inventory limit ±500 shares, chosen on March):

- **S0: plain quoting (no signal).** Keep a bid at the best bid and an offer at the best ask. When one fills, re-post on that side at the new best price. When the best price moves, cancel and re-post (losing queue position). If inventory hits the limit, stop quoting on the side that would add to it.
- **S1: signal-steered quoting.** Same as S0, but when the signal says the price is about to move **up** strongly (top *q* of `pred_gbm_<h>ms`, or later `p_up` ≥ θ), withdraw the **offer** (it's the one about to be picked off) and keep the bid; mirror for down. Horizon h, q / θ chosen on March.
- **S2 (optional): signal plus inventory lean.** S1, but also withdraw the side that would add to an existing position when the signal agrees with the risk.

Signals: start with the clock `pred_gbm_10ms` / `pred_gbm_100ms` (decisions at the 100 ms rows, which loses some of the event-time edge); switch to the event-time `p_up_gbm` (decisions at book events) when E10 is done, and report both.

**Report** (April, S0 vs S1 (vs S2), same days):

- P&L per day: spread captured, rebates, adverse selection (markouts), end-of-day flattening cost, total
- fills per day, fill rate, time in queue, inventory (mean |position|, max)
- **markout curves** at 100 ms / 1 s / 5 s for each strategy: the signal's value shows up as less negative markouts for S1
- **the signal's value = S1 − S0** per day: mean, share of days positive, day-level t-test and day bootstrap (as in E6)
- by regime: tariff week (7–10 April) vs rest, 1-tick vs wider spread, time of day
- sensitivity (reported, not tuned): latency 0 / 100 µs / 1 ms; no fees / no rebate / best tier; queue position (back of queue vs a pessimistic "only fill on trade-through")

**Expected:** S0 loses or roughly breaks even (spread + rebate vs adverse selection); S1 has better markouts and fewer toxic fills; whether S1 is profitable in absolute terms is the open question. The latency sensitivity shows how much speed the edge needs.

---

## Write-up

- **Experiments page, E7:** setup, rules, parameters chosen on March, commands.
- **Results page, E7:** tables above, markout curves, a plain-language answer to "can this signal make money, and how?", and the limitations (no market impact, back-of-queue assumption, fee tier, one stock, one month).
- Key findings table on the Results page and the home status row updated.

## Done when

- [ ] Step 0: train-only models and March signal files; March R² matches E5 validation
- [ ] E7a: taker backtest with oracle and random benchmarks, gross and net, April run once
- [ ] E7b: simulator passes the hand-built tests and real-day invariants; runs April in reasonable time (Python or numba/C++ with a parity test)
- [ ] E7c: S0 vs S1 on April, settings from March, markouts and per-day significance, sensitivity tables
- [ ] E7 on the Experiments and Results pages, with limitations stated
