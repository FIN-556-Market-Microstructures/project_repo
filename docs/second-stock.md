# Another stock

Everything in this project was built for NVDA, but nothing in it is specific
to NVDA. `scripts/run_stock.py` reruns the **whole study for any ticker**,
from the raw Nasdaq captures to the last backtest. It uses the same days, the
same frozen split (train 3 Feb – 14 Mar, choose settings 17–31 Mar, test once
on April 2025), the same settings and the same scripts. Then
`scripts/compare_stocks.py` puts the headline numbers next to NVDA's.

## Why a second stock

One stock in one month is the study's main limitation. A second stock shows
which findings are general and which are NVDA's:

- **A large-tick stock** (low price, very liquid, spread almost always one
  tick, long queues) is where the literature finds queue imbalance most
  predictive. Do the forecasts get better? Does quoting look better or worse?
- **A similar stock** (another liquid, large-cap tech name) is a
  replication: if the numbers are close to NVDA's, the conclusions carry.
- **A less liquid stock** (wider spreads, fewer events) tests the other end.

Check a candidate's 2025 price and typical spread before choosing. Every
script assumes a $0.01 tick, which holds for stocks priced at $1 or more.

## How it runs

Fifteen stages, each one step of the NVDA study:

| Stage | What | Rough time for NVDA (course VM) |
|---|---|---|
| `silver` | captures → messages, trades, book, quality per day (`build_days.py`, C++ parser) | hours (61 days) |
| `e3` | data quality table | seconds |
| `gold` | 100 ms features and labels | ~15–30 min |
| `gold_event10` | features at every 10th book event, with direction labels | ~15–30 min |
| `e4` | linear OFI baseline | minutes |
| `e5` | LightGBM vs linear; final models | ~30–60 min |
| `e6` | robustness (builds 8 event-sampled days first) | 4.7 min, plus the 8 days |
| `e10` | direction of the next mid move | 41 min |
| `signals` | April predictions (final models) | ~10 min |
| `signals_valid` | March predictions (train-only models) | ~10–20 min |
| `e7a` | crossing the spread | 1.8 min |
| `e7b` | fill simulator check | ~20 min |
| `e7c` | quoting, 100 ms decisions | ~30–60 min |
| `e12` | quoting at book events | 36 min |
| `e11` | break-even map | seconds |

Times for E6, E7a, E10 and E12 were recorded; the others are estimates. A busier stock takes longer. Each stage:

1. downloads only the inputs it needs from Box,
2. runs the experiment scripts, logging to `logs/<stage>.log`,
3. uploads its outputs to Box (`box:fin556/<ticker>/…`), then writes a
   **done marker** there (`_done/<stage>`).

So the run can stop at any time and resume with the **same command**:
finished stages are skipped, and a stage that failed is retried. It works in
RAM (`/dev/shm/fin556/<ticker>`), because the course VM's disk is too small.
That folder is emptied on reboot, but everything finished is already in Box.

```
box:fin556/<ticker>/
    silver/  gold/  gold_event10/  signals/  signals_valid/  models/
    results/e3 … e12/   logs/   _done/
```

## Running it

The step-by-step runbook, set up for **INTC** (the chosen second stock: a large-tick stock), is ticket [T11](../tickets/T11-second-stock.md). The commands, in short:

On the course VM, with the repository, the Python environment and rclone set
up (see [Run on a new machine](new-machine.md)):

```bash
cd ~/Documents/project_repo && git pull && source .venv/bin/activate
export PATH="$HOME/bin:$PATH"

# 1. see every stage and command; nothing runs
python scripts/run_stock.py AMD --plan --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser

# 2. one-day trial (silver + quality + features for 3 Feb, into box:fin556/amd_trial):
#    checks the ticker parses and the files look right before the long run
python scripts/run_stock.py AMD --trial --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser

# 3. the full run, inside tmux (hours; resumable)
tmux new -s amd
python scripts/run_stock.py AMD --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser 2>&1 | tee amd.log
```

Useful options:

- `--stages e4 e5`: only these stages.
- `--from-stage e10`: start here.
- `--force`: rerun stages already marked done.
- `--threads`: LightGBM threads (default 32).
- `--jobs`: days in parallel for the backtests (default 6).
- `--build-jobs`: days in parallel for silver and features (default 2; a
  busy day can need ~25 GB of RAM).
- `--keep-work`: keep the RAM folder at the end.

Before the full run, check the free RAM with `free -g` (about 30 GB at the
peak with the defaults) and that rclone reaches Box (`rclone lsd box:fin556`).

## Comparing

```bash
rclone copy box:fin556/amd/results results/amd --exclude "*.parquet"
python scripts/compare_stocks.py --stock NVDA=results --stock AMD=results/amd --out results/comparison.md
```

The table has one row per headline number:

- **Market:** share of book events at a 1-tick spread, time to the next move.
- **Prediction:** R² and hit rate at 10 and 100 ms, days LightGBM beats linear.
- **Direction at book events:** accuracy, log-loss skill.
- **Taking liquidity:** best coverage of costs, best break-even fee.
- **Posting:** edge, markout, share of trade-through fills.
- **Quoting:** at 100 ms and at book events, net, break-even rebate, the
  signal's equal-volume value, and the break-even rebate with no delay.

It reads only the results tables, so it can run on a laptop.

## What carries over unchanged, and what to check

- **Same for every stock:** the split, the features, the model settings
  searched, the backtest rules, fees and latency, the 100-share orders.
- **Check in the trial:** that the ticker appears in the captures (the
  parser keeps only that ticker), and the quality table (no unknown orders,
  no crossed books).
- **Check in the results:**
  - **E6's event-vs-clock days** are fixed (25–28 March vs 22–25 April), as
    for NVDA.
  - **The E10 "1-tick share"** says which regime the stock is in.
  - **Order sizes:** for a low-priced stock, 100 shares is a small dollar
    amount; the results are per share, so they still compare.
- **File names** use the lower-case ticker (`amd_20250203_book.parquet`,
  `features_amd_…`). Every script takes `--prefix` (or `$OFI_PREFIX`); the
  default stays `nvda`, so all NVDA commands work as before.
