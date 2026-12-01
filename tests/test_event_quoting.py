"""E12 (ticket T10): quoting at book events with the E10 probabilities."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest.queue import LevelStats, Levels, level_events
from backtest.quoting import OrderCache, QuoteParams, run_quoting
from backtest.taker import BOOK_COLS, Book

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_event_quoting as eq  # noqa: E402

MS, US = 1_000_000, 1_000


def test_pull_masks_follow_the_forecast():
    sig = pd.DataFrame({"p_up_gbm": [0.9, 0.55, 0.5, 0.45, 0.1, np.nan]})
    pa, pb = eq.pull_masks(sig, "gbm", 0.3)
    assert pa.tolist() == [True, False, False, False, False, False]     # up: pull the offer
    assert pb.tolist() == [False, False, False, False, True, False]     # down: pull the bid
    pa, pb = eq.pull_masks(sig, "gbm", 0.05)
    assert pa.tolist() == [True, True, False, False, False, False]
    assert pb.tolist() == [False, False, False, True, True, False]


def test_shifted_control_keeps_rate_and_runs_but_moves_them():
    rng = np.random.default_rng(0)
    pa = np.repeat(rng.random(200) < 0.3, 7)          # runs of 7 rows, like a persistent signal
    pb = np.repeat(rng.random(200) < 0.2, 7) & ~pa
    a, b = eq.shifted(pa, pb, "20250401", 0)
    assert a.sum() == pa.sum() and b.sum() == pb.sum()
    assert not np.array_equal(a, pa)
    assert not (a & b).any()                           # ask and bid shifted together
    a2, _ = eq.shifted(pa, pb, "20250401", 0)
    a3, _ = eq.shifted(pa, pb, "20250401", 1)
    assert np.array_equal(a, a2) and not np.array_equal(a, a3)   # deterministic per (day, k)


def test_equal_volume_and_choice():
    days = ["d1", "d2"]
    s0 = pd.DataFrame({"net_usd": [-300.0, -300.0], "shares": [100_000, 100_000]}, index=days)   # -0.3c/share
    s1 = pd.DataFrame({"net_usd": [-100.0, -150.0], "shares": [50_000, 50_000]}, index=days)     # -0.2c, -0.3c
    ev = eq.equal_volume(s1, s0)
    assert ev.tolist() == pytest.approx([(-0.002 + 0.003) * 50_000, 0.0])
    vday = pd.DataFrame([{"date": d, "variant": "base", "config": c, "net_usd": n, "shares": s}
                         for c, df in (("S0", s0), ("S1e gbm top 50%", s1)) for d, (n, s) in df.iterrows()] +
                        [{"date": d, "variant": "base", "config": "S1e gbm top 10%", "net_usd": -290.0,
                          "shares": 90_000} for d in days])
    configs = [{"name": "S0", "model": None, "w": None}, {"name": "S1e gbm top 50%", "model": "gbm", "w": 0.5},
               {"name": "S1e gbm top 10%", "model": "gbm", "w": 0.1}]
    v, chosen = eq.choose(vday, configs)
    # top 50% has the smaller loss AND the better per-share result: +25 $/day at equal volume;
    # top 10%: (-0.3222c + 0.3c) * 90k = -20 $/day despite a smaller raw loss than S0
    assert chosen.config.tolist() == ["S1e gbm top 50%"]
    assert v.set_index("config").loc["S1e gbm top 10%", "ev_gain_usd_day"] == pytest.approx(-20.0)


def test_pull_accuracy_buckets():
    sig = pd.DataFrame({"next_dir": [1, -1, 1, -1, 1.0], "next_dt_ms": [0.1, 0.5, 5.0, 50.0, np.nan]})
    pa = np.array([True, True, False, False, True])
    pb = np.array([False, False, True, True, False])
    rows = pd.DataFrame(eq.pull_accuracy(sig, "c", "d", pa, pb)).set_index("bucket")
    assert rows.loc["<= 0.3 ms", ["pulls", "right"]].tolist() == [1, 1]
    assert rows.loc["0.3-1 ms", ["pulls", "right"]].tolist() == [1, 0]
    assert rows.loc["1-10 ms", ["pulls", "right"]].tolist() == [1, 0]
    assert rows.loc["10-100 ms", ["pulls", "right"]].tolist() == [1, 1]
    assert rows.loc["no move before close", "pulls"] == 1


def _day(dirs, day, m0, rng, sig_dir, prefix="nvda"):
    from ofi.book import rebuild
    shift = (pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
             - pd.Timestamp("20250203 09:30", tz="America/New_York").value)
    m = m0.assign(ts_ns=m0.ts_ns + shift, capture_ts_ns=m0.capture_ts_ns + shift)
    m.to_parquet(dirs["msgs"] / f"{prefix}_{day}_messages.parquet", index=False)
    bk = pd.concat(rebuild([m]), ignore_index=True)
    bk.to_parquet(dirs["book"] / f"{prefix}_{day}_book.parquet", index=False)
    book = Book.from_frame(bk[BOOK_COLS])
    mid = book.mid(np.arange(len(book.ts)))
    # every 10th book event, with the direction of the next mid change (as E10's labels)
    rows = np.arange(0, len(book.ts), 10)
    nxt_dir, nxt_dt = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    chg = np.flatnonzero(np.diff(mid) != 0) + 1
    j = np.searchsorted(chg, rows, side="right")
    ok = j < len(chg)
    nxt_dir[ok] = np.sign(mid[chg[j[ok]]] - mid[rows[ok]])
    nxt_dt[ok] = (book.ts[chg[j[ok]]] - book.ts[rows[ok]]) / MS
    ts = book.ts[rows]
    sig = pd.DataFrame({"ts_ns": ts, "capture_ts_ns": pd.array(ts + 167 * US, dtype="Int64"),
                        "bid_px_1": book.bid_px[rows, 0], "ask_px_1": book.ask_px[rows, 0]})
    informed = np.where(np.isnan(nxt_dir), 0.5, 0.5 + 0.3 * np.nan_to_num(nxt_dir))
    for mdl in ("gbm", "logit"):
        sig[f"p_up_{mdl}"] = np.clip(informed + rng.normal(0, 0.15, len(ts)), 0.01, 0.99)
    sig["next_dir"], sig["next_dt_ms"] = nxt_dir, nxt_dt
    sig.to_parquet(dirs[sig_dir] / f"{prefix}_{day}_event10_signals.parquet", index=False)
    return sig, book, Levels.from_events(level_events(m, LevelStats()))


def test_exchange_time_decides_at_ts_and_ignores_capture(tmp_path):
    dirs = {k: tmp_path / k for k in ("sv", "msgs", "book")}
    for d in dirs.values():
        d.mkdir()
    m0 = pd.read_parquet(ROOT / "data" / "synthetic" / "nvda_messages.parquet")
    sig, book, lv = _day(dirs, "20250401", m0, np.random.default_rng(0), "sv")
    no_cap = sig.assign(capture_ts_ns=pd.array([pd.NA] * len(sig), dtype="Int64"))
    p = QuoteParams(stop="09:30:09")
    assert run_quoting(no_cap, book, OrderCache(lv, 100), "20250401", p).summary["orders"] == 0
    z = QuoteParams(stop="09:30:09", reaction_ns=0, order_ns=0, exchange_time=True)
    r0 = run_quoting(no_cap, book, OrderCache(lv, 100), "20250401", z)
    assert r0.summary["orders"] > 0
    assert r0.summary == run_quoting(sig, book, OrderCache(lv, 100), "20250401", z).summary   # capture unused


def test_run_event_quoting_end_to_end(tmp_path):
    dirs = {k: tmp_path / k for k in ("sv", "st", "msgs", "book")}
    for d in dirs.values():
        d.mkdir()
    m0 = pd.read_parquet(ROOT / "data" / "synthetic" / "nvda_messages.parquet")
    rng = np.random.default_rng(1)
    for day, sd in (("20250317", "sv"), ("20250318", "sv"), ("20250401", "st"), ("20250402", "st")):
        _day(dirs, day, m0, rng, sd)
    out = tmp_path / "e12"
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_event_quoting.py"),
                          "--signals-valid", str(dirs["sv"]), "--signals", str(dirs["st"]),
                          "--messages", str(dirs["msgs"]), "--book", str(dirs["book"]), "--out", str(out),
                          "--models", "gbm", "logit", "--withdraw", "0.5", "0.1", "--shifts", "2",
                          "--stop", "09:30:09", "--jobs", "2"], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    for f in ("cutoffs.csv", "valid_grid.csv", "chosen.csv", "test_by_day.csv", "test_grid.csv", "compare.csv",
              "fills_avoided.csv", "pull_accuracy.csv", "rebates.csv", "summary.md"):
        assert (out / f).exists(), f

    cut = pd.read_csv(out / "cutoffs.csv").set_index("config")["cutoff"]
    assert cut["S1e gbm top 10%"] > cut["S1e gbm top 50%"] > 0
    chosen = pd.read_csv(out / "chosen.csv")
    assert sorted(chosen.model) == ["gbm", "logit"]

    t = pd.read_csv(out / "test_by_day.csv")
    assert set(t.variant) == {"base", "control", "exchange time", "order 0 us", "order 500 us", "pessimistic fills"}
    assert len(t[t.variant == "base"]) == 2 * 5                      # 2 days x (S0 + 2 models x 2 settings)
    assert len(t[t.variant == "control"]) == 2 * 2 * 2               # 2 days x 2 chosen x 2 shifts
    assert len(t[t.variant == "exchange time"]) == 2 * 3             # S0 + 2 chosen
    assert (t[(t.variant == "base") & (t.config == "S0")].shares > 0).all()

    cmp = pd.read_csv(out / "compare.csv")
    for c in chosen.config:
        got = set(cmp[cmp.config == c].comparison)
        assert {"S1e - S0 (raw)", "S1e - S0 (equal volume)", "S1e - shifted control (equal volume)",
                "at exchange: S1e - S0 (equal volume)"} <= got
    av = pd.read_csv(out / "fills_avoided.csv")
    assert len(av) == 4 and av.volume_vs_s0.between(0, 1.5).all()

    acc = pd.read_csv(out / "pull_accuracy.csv")
    a = acc[acc.bucket != "no move before close"]
    pulls = a.groupby("config")[["pulls", "right"]].sum()
    assert (pulls.right / pulls.pulls > 0.6).all()                    # the planted signal is right
    s = (out / "summary.md").read_text(encoding="utf-8")
    assert "equal volume" in s and "trade-through" in s

    # rebuilding the report from the saved per-day results gives the same tables (after a crash while saving)
    first = {f: (out / f).read_text(encoding="utf-8") for f in ("summary.md", "compare.csv", "fills_avoided.csv",
                                                               "pull_accuracy.csv", "rebates.csv", "test_grid.csv")}
    for f in first:
        (out / f).unlink()
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_event_quoting.py"),
                          "--signals-valid", str(dirs["sv"]), "--signals", str(dirs["st"]),
                          "--messages", "unused", "--book", "unused", "--out", str(out),
                          "--models", "gbm", "logit", "--withdraw", "0.5", "0.1", "--shifts", "2",
                          "--stop", "09:30:09", "--resummarize"], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    import io
    for f, text in first.items():
        if f.endswith(".csv"):        # per-day results went through a CSV: last-digit rounding only
            pd.testing.assert_frame_equal(pd.read_csv(out / f), pd.read_csv(io.StringIO(text)), rtol=1e-9)
        else:
            assert (out / f).read_text(encoding="utf-8") == text, f
