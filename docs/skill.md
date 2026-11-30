# Claude skill: microstructure lab

The project's tested tools, packaged so an AI assistant can use them on
**anyone's** order book data, together with the lessons from our results.

A skill is a folder of instructions and scripts that Claude loads when a
task calls for it. This one turns Claude into a careful microstructure
research assistant: it rebuilds books, computes order flow features,
evaluates forecasts the way we did, simulates whether posted orders would
have filled, and reviews backtests against the mistakes that make
high-frequency strategies look profitable when they aren't.

## What it can do

| Ask Claude, e.g. | The skill uses |
|---|---|
| "Rebuild the order book from these ITCH / LOBSTER messages and check the data" | `rebuild_book.py`, the data-format guide |
| "Compute OFI and queue imbalance every 100 ms and label the next move" | `make_features.py` |
| "Is my forecast any good? Is it significant?" | `evaluate_forecast.py`: R² vs the training mean, Diebold-Mariano, per-day wins, day bootstrap, half-spread check |
| "Would my limit orders have filled? Am I being picked off?" | `make_orders.py`, `simulate_fills.py`: queue position, trade-throughs, markouts |
| "Review this market-making backtest" | a 21-point checklist (timing, latency, in-sample choices, costs, queue position, adverse selection, equal-volume comparison, benchmarks), plus reruns with the simulator |

The NVDA results are included as **reference magnitudes** (how big R², hit
rates, spreads and markouts typically are). No market data is included: only
10 seconds of synthetic data for trying the tools.

## Install

Build the package (code from `src/` is copied in, so it works without this
repository):

```bash
python scripts/package_skill.py          # writes dist/microstructure-lab.zip
```

- **Claude Code:** unpack it into your skills folder, either for you
  (`~/.claude/skills/`) or for one project (`.claude/skills/`):
  `python scripts/package_skill.py --install ~/.claude/skills`. Claude picks
  it up when a task matches; ask "what skills do you have?" to check.
- **Claude apps (claude.ai / desktop):** upload `dist/microstructure-lab.zip`
  as a custom skill in the settings (needs code execution turned on).
- **Other assistants:** give them `SKILL.md` as instructions and the folder
  to run the scripts from. Everything is plain Python (numpy, pandas,
  pyarrow) and markdown.

## Try it

From the unpacked folder:

```bash
pip install -r requirements.txt
python scripts/rebuild_book.py assets/synthetic/messages.parquet --out out/book.parquet
python scripts/make_orders.py --book out/book.parquet --out out/orders.csv --every-ms 200
python scripts/simulate_fills.py --messages assets/synthetic/messages.parquet \
    --orders out/orders.csv --book out/book.parquet
```

## Inside

```
microstructure-lab/
  SKILL.md                    when to use it, workflows, ground rules
  scripts/                    rebuild_book, make_features, evaluate_forecast, make_orders, simulate_fills
  references/
    data-format.md            the input tables; mapping ITCH, LOBSTER, other feeds
    evaluation.md             how to test a short-horizon forecast honestly
    backtest-pitfalls.md      the review checklist
    fill-simulator.md         queue rules, validation, limits
    case-study-nvda.md        our results as reference magnitudes
  assets/synthetic/           10 s of generated messages, book, trades
  lib/                        ofi, backtest, streamer (added by package_skill.py)
```

`tests/test_skill.py` runs every script on the synthetic data, checks that
the fill simulator script gives the same fills as the backtest's simulator,
and checks that the package runs outside the repository.
