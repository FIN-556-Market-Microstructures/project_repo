# The queue fill simulator (`scripts/simulate_fills.py`)

Answers: would **my** posted limit order have filled, when, and how many shares?

## Assumption

Our orders are small enough not to change anyone else's behaviour (no market
impact). Then each order can be simulated on its own, by replaying the real
order-by-order messages at its price level after it arrives.

## Rules

| Event after our order arrives | Effect |
|---|---|
| We arrive | We join the **back** of the queue: all displayed shares at our price are ahead of us. Events at exactly our arrival time count as before us |
| An order **ahead** of us executes | Shares ahead go down (executions hit the oldest orders first) |
| An order **ahead** of us cancels or is deleted | Shares ahead go down |
| An order **ahead** of us is replaced | A replace is a new order: it goes behind us, so shares ahead go down |
| An order that joined **after** us cancels | No change |
| An execution at our price with **nothing ahead** of us | **We fill**, as many shares as that execution took. In the data it hit an order behind us; in reality it would have hit us |
| The price trades **through** ours | **We fill** the rest at our price. For a bid at P: a displayed bid executes below P, or an ask is posted at or below P (that seller would have hit us first). Mirror image for an ask |
| A later order executes while orders are **still ahead** of us | Breaks first-come-first-served (some order types do this). Conservatively, **no fill**; counted as a priority violation |
| Our cancel reaches the exchange | Order removed; fills before that time count |
| Hidden-order executions (`TRADE`) | Ignored: they don't touch the displayed queue, and their side isn't known |

`--no-queue-fills` is the pessimistic variant: we only fill when the price
trades through us, never by reaching the front of the queue.

## Inputs to get right

- `arrival_ns` is when the order **reaches the exchange**: the time you saw
  the data you decided on, plus reaction time, plus order latency. Not the
  exchange time of the book you looked at.
- `cancel_ns` is when the **cancel** reaches the exchange. A strategy that
  "cancels when the signal flips" still fills during the cancel's travel time.
- Prices are compared in exact 1/10,000 $ ticks, so `130.02` matches `130.0200`.
- The messages must start before the orders at your price were added (ideally
  the feed's start of day), or the queue ahead of you is underestimated.

## How it was validated

On 32 real NVDA trading days (64,000 test orders): the queue at entry matched
the displayed size in an independently rebuilt order book for 63,918 of
63,918 orders, with no fills outside an order's life, none beyond its size, and
no trade-through fills the book didn't show. A second, deliberately simple
implementation (an explicit first-in-first-out list per price) gives the same
fills on hand-built scenarios.

## Limits

- No market impact, and we never change others' behaviour.
- Hidden liquidity is unknown.
- Price-time priority only (not pro-rata markets).
- On real Nasdaq data, ~4% of orders see out-of-turn executions (special order
  types). The bundled **synthetic** data executes orders at random rather than
  first-in-first-out, so it shows many priority violations: that is a property
  of the synthetic generator, not of real markets.

## Reading the output

- **Fill rate** and **wait to first fill**: how often and how fast passive
  orders get done at this queue position.
- **Share filled by trade-through**: high (NVDA: ~50%) means many fills
  happen because the price is moving against you.
- **Edge at fill**: mid minus our price just before the fill (≈ half the
  spread for a fill at the best price).
- **Markouts** at 10 ms – 5 s: the same after the fill. Edge minus markout is
  what adverse selection took back. Profit per share ≈ markout + rebate − fees
  (if you exit at the mid later; exiting by crossing costs another half spread).
