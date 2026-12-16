# Order Flow Imbalance and Short-Term Price Prediction

**Project site:** https://fin-556-market-microstructures.github.io/project_repo/ (guide, results, experiments log)  
**Live demo:** https://fin-556-market-microstructures.github.io/project_repo/strategy-demo/ (the market-making strategy in slow motion)

## About the Project

This is a group project for FIN 556 at the University of Illinois Urbana-Champaign.

We study whether changes in buying and selling pressure in the order book can help predict stock price movements over the next few milliseconds to a few seconds, using every Nasdaq message for NVIDIA (NVDA) over 61 trading days (3 Feb – 30 Apr 2025), then repeat the whole study on Tesla (TSLA) to check the findings carry over. The pipeline can be rerun for any other Nasdaq stock (see [Another stock](#another-stock)).

An order book shows outstanding buy and sell orders at different prices. Order flow imbalance measures changes in buying and selling pressure as orders are added, canceled, or executed.

## Research Question

Can order flow imbalance help predict short-term price changes? If so, does the predictive advantage remain after accounting for trading costs and execution constraints, including the bid-ask spread, fees, slippage, and latency?

Our price measure is the mid-price: the average of the best available buy price and sell price.

## What We Found

**Short-term moves are predictable, but not tradable with these signals.** The full story is on one page: the [project summary](https://fin-556-market-microstructures.github.io/project_repo/summary/).

- **Prediction works, modestly and consistently.** LightGBM on 38 order book features explains 2.1% of the mid change 10 ms ahead and calls 68% of moves right; at book events it calls the direction of the next move 64% of the time, every test day. Queue imbalance beats order flow imbalance as a predictor.
- **Crossing the spread loses**, even with free trading: the forecasts are worth about a tenth of the cost.
- **Posting quotes loses to adverse selection.** Our order-level fill simulator (exact on 63,918 of 63,918 checks) shows quotes earn the spread and then give more back within 100 ms.
- **For a market maker, speed beats prediction.** Re-deciding quotes at book events nearly halves the loss per share; with no delays the same quoting would profit at the top rebate tier; the best signal adds a significant but tiny +$167/day.
- **The conclusion holds for a second stock.** Rerun on TSLA (spread almost never one tick), prediction is as good or better (67% direction accuracy), and trading loses by more: TSLA's quoting would need a 1.2¢ rebate even with no delays at all. See [Second stock: TSLA](#second-stock-tsla).

## Where Things Are

| What | Where |
|---|---|
| **Final report** | [FINAL_REPORT.md](FINAL_REPORT.md) (NVDA, AAPL, TSLA) · PDF version in [report/](report/) |
| Results, findings, every table | [Results](docs/results.md) · [Project summary](docs/summary.md) |
| Each experiment's question, settings and exact commands | [Experiments](docs/experiments.md) |
| Data formats | [Shared schema](docs/schema.md) |
| Setting up a new machine (Python, Box via rclone) | [Run on a new machine](docs/new-machine.md) |
| Interactive demo of the fill simulator | [Fill simulator demo](docs/fill-demo.md) |
| The tools as a Claude skill | [Claude skill](docs/skill.md), `skills/microstructure-lab/` |
| How the work was split into tasks | `tickets/` (one file per task, T0–T11) |
| Code | `parser/` ITCH parser (C++ and Python), `src/streamer` data reader, `src/ofi` book, features, models, statistics, `src/backtest` taker, queue simulator, quoting; `scripts/` one script per experiment |

Market data is licensed for the course: it lives in the team's Box folder, never in this repository. Only the small synthetic test files in `data/synthetic/` are committed.

## Another Stock

`scripts/run_stock.py` reruns the whole study (raw captures → E3 … E12) for any Nasdaq ticker, with the same split and settings, working in RAM and saving each finished stage to Box so it can resume. `scripts/compare_stocks.py` then puts the headline numbers side by side. See [Another stock](docs/second-stock.md).

```bash
python scripts/run_stock.py TSLA --plan --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser   # every stage and command, nothing run
```

### Second stock: TSLA

The whole study rerun on Tesla (TSLA), same 61 days, split and settings ([#65](https://github.com/FIN-556-Market-Microstructures/project_repo/issues/65)). TSLA is a liquid large-cap like NVDA but much higher-priced, so its spread is almost never one tick (1.3% of April book events, vs 63.5% for NVDA): it tests the opposite end of the tick-size range.

| Headline (April test) | NVDA | TSLA |
|---|---|---|
| Book events at a 1-tick spread | 63.5% | 1.3% |
| LightGBM R² at 10 ms / 100 ms | 2.09% / 1.82% | 1.66% / 2.84% |
| Days LightGBM beats linear (10 ms) | 21 / 21 | 21 / 21 |
| Next-move direction: queue imbalance alone / LightGBM | 61.6% / 63.8% | 59.0% / 67.3% |
| Crossing the spread: best share of costs covered | 14.4% | 28.4% |
| Posting: fills by trade-through | 51.3% | 75.7% |
| Quoting at book events, no signal: net per share | −0.16¢ | −1.17¢ |
| Rebate needed to break even (book events) | 0.36¢ | 1.37¢ |
| LightGBM signal value in quoting ($/day) | +167 (t 4.0) | +309 (t 0.5) |

- **Prediction generalizes.** LightGBM beats linear on every April day for both stocks, with similar R².
- **Queue imbalance matters less when the spread is wide** (59.0% vs 61.6% alone), but the full model makes up for it: LightGBM calls TSLA's next move 67.3% of the time, with more log-loss skill than NVDA (12.8% vs 8.8%).
- **Trading on it loses, and by more.** TSLA's wider spread makes crossing costlier and posting riskier: three quarters of fills come from the price trading through the quote, quoting would need a 1.4–1.8¢ rebate to break even, and the signal's value in quoting is not significant.
- **Speed doesn't rescue it either.** With no delays at all, NVDA's quoting breaks even at a 0.29¢ rebate, inside the top tier (0.32¢); TSLA's would need 1.17¢. For NVDA speed beats prediction; for TSLA neither is enough.
- **So the main conclusion carries over:** short-term moves are predictable but not tradable with these signals, and more clearly so for a small-tick stock.

Data quality over all 61 days matched NVDA: 0 unknown orders, 0 orders with missing side, 0 crossed books, 0 missing capture files, 0 sequence gaps; median capture latency 167 µs. About 33% of TSLA trades were hidden-order trades (NVDA about 20%). Results are in Box `fin556/tsla/results`; reproduce on the course VM with `python scripts/run_stock.py TSLA --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser` (steps in [T11](tickets/T11-second-stock.md)) and `python scripts/compare_stocks.py --stock NVDA=... --stock TSLA=...`.

## Getting Started

```bash
python3 -m venv .venv                # once, from the repo root (.venv/ is git-ignored)
source .venv/bin/activate            # every new terminal; Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .                     # makes the packages in src/ importable
python -m ofi.baseline --synthetic   # runs the linear baseline on synthetic data
python -m pytest                     # runs the tests
```

## How to Use the Data Streamer

Every part of the project reads market data through `stream()`, which returns batches of rows (pandas DataFrames) in timestamp order. It reads `.parquet` or `.csv` files, a folder of them, or a list. Every batch is one table of the [shared schema](docs/schema.md) (`messages`, `book` or `trades`), with time as `ts_ns` (integer nanoseconds), prices in dollars and sizes in shares. Raw synthetic and parser files are converted as they are loaded.

```python
from streamer import stream
for batch in stream("data/synthetic/nvda_book.parquet", symbol="NVDA", start="2025-02-03 09:30:01", end="2025-02-03 09:30:05", batch_size=10_000):
    print(batch[["ts_ns", "symbol", "bid_px_1", "ask_px_1"]].head())
```

Times without a timezone are read as US/Eastern (market time). `start` is inclusive and `end` is exclusive. Files are read one batch at a time, so even large datasets never load into memory all at once.

To check the streamer on real data (e.g. in the VM) with a stopping criterion, run `python -m streamer data/bronze --symbol NVDA --max-batches 5`. See `--help` for `--max-rows` and `--max-seconds`.

See [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) for the repository layout, pipeline stages, data formats, and the list of remaining tasks.

## Team Workflow

We use GitHub Issues and the project board to assign tasks, track progress, and review work. Code changes are submitted through pull requests for review before being merged.

For AI-assisted work, we will save prompts, outputs, and manual changes so that the process can be reviewed and reproduced.
