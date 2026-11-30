# Backtest pitfalls for high-frequency strategies

Go through every item when reviewing a backtest (yours or someone else's). For
each, say whether the backtest handles it, how much it could change the
result, and how to fix it. A profitable short-horizon backtest is guilty until
each item is cleared: almost every such result comes from one of them.

## A. Timing and information

1. **Deciding on data you didn't have yet.** The decision must use data
   received by then: **received time** (`capture_ts_ns`) plus reaction time,
   not the exchange timestamp. Exchange-to-you feed delay is typically
   tens to hundreds of microseconds (NVDA on Nasdaq: ~170 µs).
   *Check:* find where the decision timestamp is set; look for the label
   or any `shift(-1)` / future index used in a feature or a filter.
2. **Order latency ignored.** Orders and cancels reach the exchange later than
   the decision. Fills are judged against the book **at arrival**, and cancels
   only take effect on arrival: anything that fills before then counts.
3. **Clock-grid decisions sold as event-driven** (or the reverse). A strategy
   that re-decides every 100 ms can't react to the book event 3 ms ago.
   Test at the decision frequency you'd actually run.
4. **In-sample predictions.** Models refit on all data (including the backtest
   period) give in-sample signals. Settings (thresholds, horizons, sizes)
   chosen on the test period are also in-sample. Choose them on a validation
   period with models trained before it, then run the test period once.

## B. Costs of taking liquidity

5. **Trading at the mid.** A marketable order pays the spread: half on entry,
   half on exit. A predicted move smaller than half the spread can't pay
   for itself, however accurate the direction.
6. **Assuming the 1-tick spread.** Strong signals come in volatile moments,
   when spreads are wide. Measure the spread actually paid on the trades taken,
   not the average spread. (NVDA: average 1 tick, but the most confident
   trades paid 1.6–3 ticks round trip.)
7. **Ignoring depth.** Orders larger than the displayed size at the best price
   walk the book. Fill against the levels shown at arrival.
8. **Fees, rebates and per-share costs** left out or applied to one side only.
   Taker fees (~$0.003/share) alone can be larger than the edge.

## C. Posting orders (making liquidity)

9. **"Touched means filled."** A limit order at the best bid does not fill
   just because a trade printed at that price: there is a queue ahead of you.
   You join the **back**; you fill only after the shares ahead trade or
   cancel. Use an order-level simulator (`scripts/simulate_fills.py`).
10. **Ignoring adverse selection.** Passive fills are not random: you get
    filled when informed traders hit you or the price is about to move through
    you. Measure **markouts** (mid shortly after the fill vs your price). A
    maker can earn the half spread and still lose: on NVDA, +0.35¢ edge at the
    fill but −0.42¢ per share 100 ms later.
11. **Assuming you keep queue priority** after modifying an order. On most
    venues a price change or size increase sends you to the back.
12. **Fills that came only from a trade-through** counted as queue fills, or the
    other way round. When the price moves through your level you fill, but
    those are the worst fills.
13. **Pro-rata markets.** Queue position logic only applies to price-time
    priority (first come, first served).

## D. Comparing strategies

14. **Comparing totals at different volumes.** A strategy that trades less
    loses less in a losing environment: that's not skill. Compare **per share**,
    or scale to equal volume, and include a **random control** that skips
    the same share of opportunities at random. (NVDA: steering quotes with the
    signal cut the daily loss by a third, but entirely by trading less; at
    equal volume the difference was within noise.)
15. **No benchmarks.** Report an **oracle** (trades on the realised move: the
    best any forecast could do with these rules) and a **random** strategy
    (same trades, random direction). If even the oracle loses, no forecast can
    help; if random does as well, the forecast adds nothing.
16. **Picking the best of many settings.** With dozens of horizons, thresholds
    and models, the best one on the test period is biased upward. Report the
    whole grid, and judge the setting chosen beforehand.
17. **Significance from rows instead of days.** Trades within a day are
    dependent. Count winning days, t-test daily P&L across days, bootstrap
    whole days.

## E. Simulation assumptions to state

18. **Market impact.** Small orders (≈100 shares) are usually assumed not to
    change others' behaviour. Larger orders: say so, and don't trust the
    queue simulation.
19. **Hidden liquidity.** Hidden orders are invisible in most feeds; fills
    against them, and their effect on your queue, are unknown.
20. **Inventory and the close.** Is inventory capped? Is the position closed
    at the end of the day, and at what cost (usually crossing the spread)?
21. **One instrument, one period.** Results for one stock in one month (with
    one unusual week) don't generalise without more tests.

## How to report a review

For each item: **OK / problem / unknown**, with the line of code or the
assumption, and the likely direction and size of the bias. Then give the
corrected estimate if you can compute it (for example, rerun with latency or
with the queue simulator), and say plainly whether the strategy still makes
money.
