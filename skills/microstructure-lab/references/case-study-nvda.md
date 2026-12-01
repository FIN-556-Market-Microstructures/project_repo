# Case study: OFI and short-horizon prediction on NVDA (Feb–Apr 2025)

The study this skill's tools were built for. Use these as **reference
magnitudes**: when someone's results on a liquid US large-tick stock are far
better than these, look for one of the pitfalls first.

Source: a UIUC FIN 556 group project on Nasdaq TotalView-ITCH data for NVDA, 61
trading days. Train 3 Feb – 14 Mar, choose settings 17–31 Mar, test once
on April (which includes the 7–10 April tariff selloff). The underlying data is
licensed and not included; only aggregate results are given here.

## Data

- 671M messages, about 6.5M top-5 book changes per day; 0 gaps, 0 crossed books.
- Spread: 1 tick ($0.01) most of the time.
- The capture timestamp runs ~170 µs behind the exchange timestamp.

## Prediction (mid change over the next h ms, 100 ms clock)

| Result | Number |
|---|---|
| OFI explains the **same-interval** move | R² 30% (level 1) / 44% (5 levels) at 1 s |
| Linear model, **next** move | April R² 1.2–1.4% at 10–100 ms; 62–66% of moves called right |
| LightGBM (38 features) | April R² 2.1% at 10 ms; 68% of moves called right |
| Best single feature | **queue imbalance** at the best quotes, not OFI. OFI adds over the last ~10 ms only |
| Robustness | LightGBM beats linear on 20–21 of 21 test days up to 1 s; strongest at a 1-tick spread |
| Event time vs clock | Sampled at book events, R² at 10 ms was ~5.8%, against 1.1% on the 100 ms clock |

## Trading it

| Strategy | Result |
|---|---|
| **Cross the spread** on the strongest forecasts (latency 20 µs reaction + 85 µs order delay, $0.003/share fee) | Lost on all 21 days at every horizon and threshold (0 of 630 model-days positive). The forecasts captured 0.1–0.5¢ per share; the round trip cost 1.6–3.0¢ of spread plus 0.6¢ fees. Strong forecasts come when spreads are wide. Even perfect foresight lost at 10 ms on the top 10% of moves |
| **Post at the best bid/ask** and wait (fill simulator) | 82% filled within 10 s; half the spread earned at the fill (+0.35¢), then −0.42¢ per share 100 ms later: adverse selection, on every one of 32 days. 51% of fills came from the price moving through the quote |
| **Quote both sides** all day (inventory ±500, $0.002 rebate) | −$15.4k per day, −0.29¢ per share on 5.2M shares per day |
| **Quote with the signal** pulling the side about to be picked off (100 ms decisions) | A smaller daily loss, but only because it traded less. At equal volume: −$285/day (linear) and +$57/day (LightGBM), neither significant |
| **Quote, re-deciding at every 10th book event** (no signal) | −$13.0k per day, −0.16¢ per share: deciding at book events nearly halves the loss per share, because quotes are repriced as soon as the book moves |
| **Quote at book events with a direction probability** (pull on the top 1% most confident events) | +$167/day at equal volume (t = 4.0, 18 of 21 days), and better than the same pulls shifted in time: significant, but ~1% of the loss. 86% of the pulls came less than 0.3 ms before the move, too soon for an order or cancel (~0.27 ms after the event) to act on |
| **The same quoting with no delay at all** (deciding at the exchange timestamp: not tradable) | −$7.3k per day; it would make ~$2.4k per day at a 0.32¢ rebate. Each 100 µs of order delay cost ~$1–2k per day |

## What it would take (break-even map)

| Strategy | Break-even | Reality |
|---|---|---|
| Cross the spread | negative fee for every setting: loses even with free trading; would need ~91% of moves called right | 55% |
| Quote, 100 ms decisions | rebate 0.49¢ per share | 0.20¢ used, 0.32¢ highest tested |
| Quote at book events | rebate 0.36¢ (0.29¢ with no delay at all) | as above |
| Quote with a filter for "price moves through us" fills | at a 0.32¢ rebate, skip 97–99% of those fills while keeping every other fill | the best signal skipped 1% |

## Lessons

1. A direction call that is right 2/3 of the time can still be worth a tiny
   fraction of the spread: most moves are one tick or less, and R² of 1–2% is
   typical.
2. Taking liquidity on such signals can't work at these horizons.
3. Making liquidity runs into adverse selection that happens within ~100 ms,
   so a signal must act faster than a 100 ms grid to avoid it.
4. Always compare strategies at equal volume and against random and oracle
   benchmarks.
5. For a market maker, speed and rebate tier matter far more than the
   forecast: reacting at book events and cutting delay moved the result by
   thousands of dollars a day; the best signal moved it by $167.
6. Solve for the break-even level (fee, spread, rebate, accuracy) before
   tuning a strategy: it shows whether the gap is a few percent or a factor
   of ten.
