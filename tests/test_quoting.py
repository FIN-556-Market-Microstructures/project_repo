"""T9 E7c: quoting strategies on a hand-built market with known fills and P&L."""
import numpy as np
import pandas as pd
import pytest

from backtest.queue import LevelStats, Levels, level_events
from backtest.quoting import OrderCache, QuoteParams, run_quoting
from backtest.taker import BOOK_COLS, Book

DAY = "20250401"
OPEN = pd.Timestamp(f"{DAY} 09:30", tz="America/New_York").value
MS, US = 1_000_000, 1_000


def market(rows):
    """rows: (ms after the open, type, order id, side, price, size); returns (Levels, Book)."""
    from ofi.book import rebuild
    m = pd.DataFrame([{"ts_ns": OPEN + int(r[0] * MS), "msg_type": r[1], "order_id": r[2], "side": r[3],
                       "price": r[4], "size": r[5], "orig_order_id": None} for r in rows])
    for c in ("order_id", "size", "orig_order_id"):
        m[c] = m[c].astype("Int64")
    m["side"] = m["side"].astype("string")
    m["symbol"] = "NVDA"
    lv = Levels.from_events(level_events(m, LevelStats()))
    book = pd.concat(rebuild([m]), ignore_index=True)
    return lv, Book.from_frame(book[BOOK_COLS])


def signals(book: Book, n=9):
    ts = OPEN + np.arange(1, n + 1) * 100 * MS
    i = book.index_at(ts)
    return pd.DataFrame({"ts_ns": ts, "capture_ts_ns": pd.array(ts + 167 * US, dtype="Int64"),
                         "bid_px_1": book.bid_px[i, 0], "ask_px_1": book.ask_px[i, 0]})


ROWS = [(0, "ADD", 1, "B", 100.00, 300), (0, "ADD", 2, "S", 100.01, 300), (0, "ADD", 3, "S", 100.02, 500),
        (150, "ADD", 4, "B", 100.00, 200),        # joins behind our bid
        (151, "EXECUTE", 1, None, None, 300),     # the 300 ahead of us trade
        (152, "EXECUTE", 4, None, None, 100),     # then an order behind us: our bid fills 100 @ 100.00
        (250, "ADD", 5, "S", 100.01, 100),        # joins behind our ask
        (251, "EXECUTE", 2, None, None, 300),
        (252, "EXECUTE", 5, None, None, 100)]     # our ask fills 100 @ 100.01

P = QuoteParams(stop="09:30:01", rebate=0.002, fee=0.003)


def test_plain_quoting_round_trip():
    lv, book = market(ROWS)
    r = run_quoting(signals(book), book, OrderCache(lv, 100), DAY, P)
    f = r.fills
    assert list(f["t"] - OPEN) == [152 * MS, 252 * MS]
    assert list(f["side"]) == [1, -1] and list(f["price"]) == pytest.approx([100.00, 100.01])
    s = r.summary
    assert s["shares"] == 200 and s["end_inventory"] == 0 and s["fees_usd"] == 0
    assert s["trading_usd"] == pytest.approx(1.00)                 # bought at 100.00, sold at 100.01
    assert s["rebates_usd"] == pytest.approx(0.40) and s["net_usd"] == pytest.approx(1.40)
    assert f["edge"].iloc[0] == pytest.approx(0.005)               # mid 100.005 just before the bid fill
    # orders: bid + ask at 100 ms, bid re-posted at 200 ms, ask re-posted at 100.02 at 300 ms
    assert s["orders"] == 4


def test_inventory_limit_stops_the_side_that_adds_to_it():
    lv, book = market(ROWS[:6])                                     # the bid fills; the ask never does
    r = run_quoting(signals(book), book, OrderCache(lv, 100), DAY, P)
    assert r.summary["orders"] == 3                                 # bid, ask, then the bid re-posted at 200 ms
    r = run_quoting(signals(book), book, OrderCache(lv, 100), DAY, QuoteParams(stop="09:30:01", inv_limit=100))
    assert r.summary["orders"] == 2                                 # long 100 = the limit: no new bid
    assert r.summary["max_abs_inventory"] == 100


def test_signal_pulls_the_offer_and_the_position_is_closed_at_the_end():
    lv, book = market(ROWS)
    sig = signals(book)
    r = run_quoting(sig, book, OrderCache(lv, 100), DAY, P, pull_ask=np.ones(len(sig), bool))
    s = r.summary
    assert list(r.fills["side"]) == [1]                             # only the bid ever trades
    assert s["end_inventory"] == 100
    # long 100 bought at 100.00, closed by selling at the bid 100.00 after the stop, paying the fee
    assert s["trading_usd"] == pytest.approx(0.0) and s["fees_usd"] == pytest.approx(0.30)
    assert s["net_usd"] == pytest.approx(0.20 - 0.30)
    assert s["flatten_cost_usd"] == pytest.approx(100 * 0.01 + 0.30)   # mid was 100.01 (bid 100.00, ask 100.02)


def test_pessimistic_fills_only_on_trade_through():
    # in ROWS the market never trades through our quotes: both fills came from reaching the front
    lv, book = market(ROWS)
    r = run_quoting(signals(book), book, OrderCache(lv, 100, queue_fills=False), DAY,
                    QuoteParams(stop="09:30:01", queue_fills=False))
    assert r.summary["shares"] == 0 and r.summary["net_usd"] == 0
    # a sell sweeps through our bid level to 99.99: that fills us even in the pessimistic variant
    rows = ROWS[:3] + [(150, "ADD", 6, "B", 99.99, 500), (151, "EXECUTE", 1, None, None, 300),
                       (152, "EXECUTE", 6, None, None, 100)]
    lv, book = market(rows)
    r = run_quoting(signals(book), book, OrderCache(lv, 100, queue_fills=False), DAY,
                    QuoteParams(stop="09:30:01", queue_fills=False))
    assert r.summary["shares"] == 100 and r.summary["through_share"] == 1.0


# --------------------------------------------------------------------------- runner end to end

def test_run_quoting_end_to_end(tmp_path):
    """The E7c runner on the synthetic 10-second day, copied to two March and two April dates."""
    import subprocess
    import sys
    from pathlib import Path
    from ofi.book import rebuild
    root = Path(__file__).resolve().parents[1]
    m0 = pd.read_parquet(root / "data" / "synthetic" / "nvda_messages.parquet")
    dirs = {k: tmp_path / k for k in ("sv", "st", "msgs", "book", "e7c")}
    for d in list(dirs.values())[:4]:
        d.mkdir()
    rng = np.random.default_rng(0)
    for day, sig_dir in (("20250317", "sv"), ("20250318", "sv"), ("20250401", "st"), ("20250402", "st")):
        # same New York clock time on the new date (February is EST, April EDT)
        shift = (pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
                 - pd.Timestamp("20250203 09:30", tz="America/New_York").value)
        m = m0.assign(ts_ns=m0.ts_ns + shift, capture_ts_ns=m0.capture_ts_ns + shift)
        m.to_parquet(dirs["msgs"] / f"nvda_{day}_messages.parquet", index=False)
        bk = pd.concat(rebuild([m]), ignore_index=True)
        bk.to_parquet(dirs["book"] / f"nvda_{day}_book.parquet", index=False)
        book = Book.from_frame(bk[BOOK_COLS])
        open_ns = pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
        ts = open_ns + np.arange(1, 95) * 100 * MS
        i = book.index_at(ts)
        sig = pd.DataFrame({"ts_ns": ts, "capture_ts_ns": pd.array(ts + 167 * US, dtype="Int64"),
                            "bid_px_1": book.bid_px[i, 0], "ask_px_1": book.ask_px[i, 0]})
        fut = book.mid(book.index_at(ts + 100 * MS)) - book.mid(i)
        for mdl in ("linear", "gbm"):
            sig[f"pred_{mdl}_10ms"] = fut + rng.normal(0, 0.002, len(ts))
        sig.to_parquet(dirs[sig_dir] / f"nvda_{day}_signals.parquet", index=False)
    res = subprocess.run([sys.executable, str(root / "scripts" / "run_quoting.py"),
                          "--signals-valid", str(dirs["sv"]), "--signals", str(dirs["st"]),
                          "--messages", str(dirs["msgs"]), "--book", str(dirs["book"]), "--out", str(dirs["e7c"]),
                          "--horizons", "10", "--withdraw", "0.5", "0.1", "--stop", "09:30:09", "--jobs", "2"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    out = dirs["e7c"]
    for f in ("cutoffs.csv", "valid_grid.csv", "chosen.csv", "test_by_day.csv", "test_grid.csv", "compare.csv",
              "rebates.csv", "summary.md"):
        assert (out / f).exists(), f
    t = pd.read_csv(out / "test_by_day.csv")
    assert set(t.variant) == {"base", "order 0 us", "order 500 us", "pessimistic fills"}
    assert len(t[t.variant == "base"]) == 2 * 5                     # 2 days x (S0 + 4 S1 settings)
    s0 = t[(t.variant == "base") & (t.config == "S0")]
    assert (s0.shares > 0).all() and (s0.end_inventory.abs() <= 600).all()
    assert len(pd.read_csv(out / "compare.csv")) == 4
    assert "signal's value" in (out / "summary.md").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- E12: event-time quoting (T10)

import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_quoting", Path(__file__).resolve().parents[1] / "scripts" /
                                               "run_quoting.py")
rq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rq)


def test_zero_latency_decides_at_the_exchange_time():
    # a bid joins 50 us after the row's exchange time: ahead of us if we act at capture time + delays
    # (arrival = ts + 167 + 20 + 85 us), behind us if we act at ts with no delay
    rows = [(0, "ADD", 1, "B", 100.00, 300), (0, "ADD", 2, "S", 100.01, 300), (0, "ADD", 9, "B", 99.99, 500),
            (100.05, "ADD", 4, "B", 100.00, 100), (151, "EXECUTE", 1, None, None, 300),
            (152, "EXECUTE", 4, None, None, 100)]
    lv, book = market(rows)
    sig = signals(book)
    real = run_quoting(sig, book, OrderCache(lv, 100), DAY, P)
    bound = run_quoting(sig, book, OrderCache(lv, 100), DAY,
                        QuoteParams(stop="09:30:01", exchange_clock=True, reaction_ns=0, order_ns=0))
    assert real.summary["shares"] == 0
    assert bound.summary["shares"] == 100 and list(bound.fills["t"] - OPEN) == [152 * MS]


def synthetic_event_day(day="20250401", every=10, seed=0):
    """The synthetic 10-second day on `day`, with event10-style signal rows (every 10th book row)."""
    from ofi.book import rebuild
    from ofi.labels import next_move
    root = Path(__file__).resolve().parents[1]
    m0 = pd.read_parquet(root / "data" / "synthetic" / "nvda_messages.parquet")
    shift = (pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
             - pd.Timestamp("20250203 09:30", tz="America/New_York").value)
    m = m0.assign(ts_ns=m0.ts_ns + shift, capture_ts_ns=m0.capture_ts_ns + shift)
    bk = pd.concat(rebuild([m]), ignore_index=True)
    book = Book.from_frame(bk[BOOK_COLS])
    open_ns = pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
    ts_all = bk["ts_ns"].to_numpy(np.int64)
    idx = np.flatnonzero(ts_all >= open_ns)[::every]
    ts = ts_all[idx]
    i = book.index_at(ts)
    sig = pd.DataFrame({"ts_ns": ts, "capture_ts_ns": pd.array(ts + 167 * US, dtype="Int64"),
                        "bid_px_1": book.bid_px[i, 0], "ask_px_1": book.ask_px[i, 0]})
    nd, dt = next_move(ts_all, book.mid(np.arange(len(ts_all))), idx)
    sig["next_dir"], sig["next_dt_ms"] = nd, dt
    rng = np.random.default_rng(seed)
    for k, (mdl, noise) in enumerate((("gbm", 0.15), ("logit", 0.25), ("qi_logit", 0.35))):
        z = np.nan_to_num(nd) * 0.25 + rng.normal(0, noise, len(ts))
        sig[f"p_up_{mdl}"] = 1 / (1 + np.exp(-4 * z))
    return m, bk, book, sig


def test_event_pulls_use_only_the_rows_already_seen():
    m, _, book, sig = synthetic_event_day()
    lv = Levels.from_events(level_events(m, LevelStats()))
    params = QuoteParams(stop="09:30:09")
    cut = {"S1e gbm top 50%": float((sig.p_up_gbm - 0.5).abs().median())}
    c = rq.make_event_configs(["gbm"], [0.5])[1]
    pa, pb = rq.pull_flags(sig, c, cut, "20250401")
    assert pa.any() and pb.any() and not (pa & pb).any()
    a = run_quoting(sig, book, OrderCache(lv, 100), "20250401", params, pa, pb)
    k = len(sig) // 2                                   # rewrite every decision from row k on
    pa2, pb2 = pa.copy(), pb.copy()
    pa2[k:], pb2[k:] = ~pa[k:], np.zeros(len(sig) - k, bool)
    b = run_quoting(sig, book, OrderCache(lv, 100), "20250401", params, pa2, pb2)
    t_k = int(sig.capture_ts_ns.iloc[k]) + params.reaction_ns + params.order_ns
    fa, fb = a.fills[a.fills.t < t_k], b.fills[b.fills.t < t_k]
    assert len(fa) > 0
    pd.testing.assert_frame_equal(fa.reset_index(drop=True), fb.reset_index(drop=True))


def test_random_control_pulls_at_the_same_rate_but_elsewhere():
    _, _, _, sig = synthetic_event_day()
    cfg = rq.make_event_configs(["gbm"], [0.25], random_for=[("gbm", 0.25)], seeds=(0, 1))
    s1, r0, r1 = cfg[1], cfg[2], cfg[3]
    assert r0["source"] == s1["name"] == "S1e gbm top 25%" and r0["name"] == "R gbm top 25% #0"
    cut = {s1["name"]: float((sig.p_up_gbm - 0.5).abs().quantile(0.75))}
    pa, pb = rq.pull_flags(sig, s1, cut, "20250401")
    ra, rb = rq.pull_flags(sig, r0, cut, "20250401")
    assert ra.sum() == pa.sum() and rb.sum() == pb.sum()          # the same rate on each side
    assert not np.array_equal(ra, pa)                             # but not at the same rows
    again = rq.pull_flags(sig, r0, cut, "20250401")[0]
    other = rq.pull_flags(sig, r1, cut, "20250401")[0]
    assert np.array_equal(again, ra) and not np.array_equal(other, ra)   # fixed per seed and day
    # independent of the signal: right about as often as the base rate, unlike S1e
    up = sig.next_dir.to_numpy() > 0
    assert (up[pa]).mean() > 0.8 and abs(up[ra].mean() - up.mean()) < 0.15


def test_equal_volume_and_random_comparisons_by_hand():
    rows = []
    for day, (n0, s0), (n1, s1), (nr0, sr0), (nr1, sr1) in (
            ("d1", (-100, 1000), (-30, 500), (-60, 400), (-40, 600)),
            ("d2", (-200, 2000), (-90, 1000), (-80, 900), (-120, 1100))):
        for cfg, n, s in (("S0e", n0, s0), ("S1e gbm top 50%", n1, s1),
                          ("R gbm top 50% #0", nr0, sr0), ("R gbm top 50% #1", nr1, sr1)):
            rows.append({"date": day, "variant": "base", "config": cfg, "net_usd": n, "shares": s})
    t = pd.DataFrame(rows)
    c = rq.compare(t, "S1e gbm top 50%", "S0e")
    # as run: (-30 + 100), (-90 + 200); equal volume: S0e loses 0.10 a share, so -30 + 50 and -90 + 100
    assert c["diff_usd_day"] == pytest.approx((70 + 110) / 2)
    assert c["eqvol_diff_usd_day"] == pytest.approx((20 + 10) / 2)
    assert c["volume_vs_s0"] == pytest.approx(1500 / 3000)
    r = rq.compare_random(t, "S1e gbm top 50%", ["R gbm top 50% #0", "R gbm top 50% #1"])
    # random mean per day: d1 net -50 on 500 shares (-0.10/share), d2 net -100 on 1000 shares (-0.10/share)
    assert r["diff_usd_day"] == pytest.approx(((-30 + 50) + (-90 + 100)) / 2)
    assert r["eqvol_diff_usd_day"] == pytest.approx(((-30 + 50) + (-90 + 100)) / 2)
    assert r["volume_vs_random"] == pytest.approx(1500 / 1500)


def test_pull_accuracy_bins_by_time_to_the_next_move():
    sig = pd.DataFrame({"ts_ns": [1, 2, 3, 4, 5, 6, 99],
                        "next_dir": [1, -1, 1, -1, 1, np.nan, 1],
                        "next_dt_ms": [0.1, 0.2, 0.5, 5.0, 500.0, np.nan, 0.1]})
    pa = np.array([1, 1, 0, 0, 1, 1, 1], bool)                     # offer pulled: right if next move up
    pb = np.array([0, 0, 1, 1, 0, 0, 0], bool)                     # bid pulled: right if down
    out = {r["bin"]: (r["pulls"], r["right"]) for r in rq.pull_accuracy(sig, pa, pb, stop_ns=50)}
    assert out["≤ 0.3 ms"] == (2, 1)                               # the row at 99 is after the stop
    assert out["0.3–1 ms"] == (1, 0) and out["1–10 ms"] == (1, 1)
    assert out["10–100 ms"] == (0, 0) and out["> 100 ms"] == (1, 1) and out["no later move"] == (1, 0)


def test_kept_fills_matches_by_side_price_and_time():
    f0 = pd.DataFrame({"t": [100, 200, 300, 400], "side": [1, 1, -1, -1], "price_ticks": [10, 10, 11, 11],
                       "qty": [100, 100, 100, 50], "through": [True, False, True, False]})
    f1 = pd.DataFrame({"t": [100, 260, 300], "side": [1, 1, 1], "price_ticks": [10, 10, 11],
                       "qty": [100, 100, 100], "through": [True, False, True]})
    k = rq.kept_fills(f0, f1, tol_ns=50)
    # kept: the bid through fill at 100 (same time); not the bid queue fill at 200 (nearest at 260 > 50 ns);
    # not the ask fills (f1 only has a bid at 11)
    assert k == {"s0_through_shares": 200, "s0_queue_shares": 150, "through_kept": 100, "queue_kept": 0}
    assert rq.kept_fills(f0, f1, tol_ns=60)["queue_kept"] == 100
    assert rq.kept_fills(f0, f1.iloc[:0], tol_ns=60)["through_kept"] == 0


def test_run_quoting_event_end_to_end(tmp_path):
    """The E12 runner on the synthetic day, copied to two March and two April dates."""
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    dirs = {k: tmp_path / k for k in ("sv", "st", "msgs", "book", "e12")}
    for d in list(dirs.values())[:4]:
        d.mkdir()
    for k, (day, sig_dir) in enumerate((("20250317", "sv"), ("20250318", "sv"), ("20250401", "st"),
                                        ("20250402", "st"))):
        m, bk, _, sig = synthetic_event_day(day, seed=k)
        m.to_parquet(dirs["msgs"] / f"nvda_{day}_messages.parquet", index=False)
        bk.to_parquet(dirs["book"] / f"nvda_{day}_book.parquet", index=False)
        sig.to_parquet(dirs[sig_dir] / f"nvda_{day}_event10_signals.parquet", index=False)
    res = subprocess.run([sys.executable, str(root / "scripts" / "run_quoting.py"), "--event",
                          "--signals-valid", str(dirs["sv"]), "--signals", str(dirs["st"]),
                          "--messages", str(dirs["msgs"]), "--book", str(dirs["book"]), "--out", str(dirs["e12"]),
                          "--withdraw", "0.5", "0.1", "--seeds", "2", "--stop", "09:30:09", "--jobs", "2"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    out = dirs["e12"]
    for f in ("cutoffs.csv", "valid_grid.csv", "valid_compare.csv", "chosen.csv", "test_by_day.csv",
              "test_grid.csv", "compare.csv", "compare_random.csv", "compare_zero_latency.csv", "rebates.csv",
              "pull_accuracy.csv", "fill_match.csv", "summary.md"):
        assert (out / f).exists(), f
    chosen = pd.read_csv(out / "chosen.csv")
    assert list(chosen.model) == ["gbm", "logit", "qi_logit"]
    t = pd.read_csv(out / "test_by_day.csv")
    assert set(t.variant) == {"base", "order 0 us", "order 500 us", "pessimistic fills", "zero latency"}
    # base: S0e + 3 models x 2 settings + 2 seeds of a random control for each chosen setting, on 2 days
    assert len(t[t.variant == "base"]) == 2 * (1 + 6 + 3 * 2)
    assert len(t[t.variant == "zero latency"]) == 2 * 4
    assert (t[(t.variant == "base") & (t.config == "S0e")].shares > 0).all()
    assert len(pd.read_csv(out / "compare_random.csv")) == 3
    acc = pd.read_csv(out / "pull_accuracy.csv")
    assert acc.groupby("config").share_of_pulls.sum().round(6).eq(1).all()
    fm = pd.read_csv(out / "fill_match.csv").set_index("config").drop("S0e")
    assert fm.through_avoided.between(0, 1).all() and fm.queue_lost.between(0, 1).all()
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "random control" in md and "Zero-latency bound" in md and "fills were avoided" in md
