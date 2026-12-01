#!/usr/bin/env python3
"""Experiment E12: quoting at book events with the E10 probabilities (ticket T10).

The E7c quoting strategy (backtest.quoting), deciding at every 10th book event
(the rows of nvda_<date>_event10_signals.parquet) instead of every 100 ms:

    S0                       quote the best bid and ask, 100 shares, no signal
    S1e <model> top <w>      the same, but withdraw the offer when p_up_<model> is in
                             the top w of |p - 0.5| and above 0.5 (price about to rise),
                             the bid when in the top w and below 0.5
    <S1e> shifted <k>        control: the same pull pattern shifted in time by a random
                             offset within the day (same pull rate and run lengths, no
                             link to what happens next); 5 offsets per chosen setting
    <config> at exchange     upper bound: decide at the exchange timestamp, no reaction
                             or order delay (nobody can trade this)

Fills from the E7b queue simulator; $0.0020 rebate; any position left at 15:59
closed by crossing ($0.0030 fee); decisions at capture time + 20 us, orders and
cancels arrive 85 us later.

1. March (11 days, train-only E10 models): S0 and every S1e. Cut-offs from
   March. Each model's setting is chosen by its EQUAL-VOLUME gain over S0,
   (net per share of S1e - net per share of S0) x S1e's shares, averaged over
   days: trading less is not counted as skill (the E7c lesson).
2. April (21 days, final models), once: S0 and every S1e; for the chosen
   settings the shifted controls, the exchange-time bound, order delay 0 /
   500 us and the pessimistic fill rule; rebate levels from the fills.
3. Report: S1e - S0 per day raw and at equal volume, S1e - control, the share
   of trade-through fills avoided and queue fills lost (E11's bar: 97-99% at a
   0.32c rebate), accuracy of the pulls by time to the next mid move, what
   latency costs (exchange-time bound), break-even rebates.

    python scripts/run_event_quoting.py --signals-valid /dev/shm/fin556/signals_valid \\
        --signals /dev/shm/fin556/signals --messages /dev/shm/fin556/silver_msgs \\
        --book /dev/shm/fin556/silver_book --out results/e12 --jobs 6
"""
import argparse
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ofi.schema import file_prefix, set_prefix  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "scripts"))

import run_quoting as rq  # noqa: E402  (E7c helpers: aggregate, compare, MSG_COLS, TARIFF, REBATES)
from backtest.queue import LevelStats, Levels, level_events  # noqa: E402
from backtest.quoting import OrderCache, QuoteParams, run_quoting  # noqa: E402
from backtest.taker import BOOK_COLS, Book  # noqa: E402

MODELS = ("gbm", "logit", "qi_logit")
SHIFTS = 5
DT_BUCKETS = [(0, 0.3, "<= 0.3 ms"), (0.3, 1, "0.3-1 ms"), (1, 10, "1-10 ms"), (10, 100, "10-100 ms"),
              (100, np.inf, "> 100 ms")]
SIG_COLS = ["ts_ns", "capture_ts_ns", "bid_px_1", "ask_px_1", "next_dir", "next_dt_ms"]
log = rq.log


def signal_days(folder):
    return sorted(m.group(1) for p in Path(folder).iterdir()
                  if (m := re.fullmatch(rf"{file_prefix()}_(\d{{8}})_event10_signals\.parquet", p.name)))


def sig_path(folder, day):
    return Path(folder) / f"{file_prefix()}_{day}_event10_signals.parquet"


def s1_name(model, w):
    return f"S1e {model} top {w:.0%}"


def cutoffs(folder, days, models, withdraw):
    """|p - 0.5| above which a side is pulled, per (model, w), from the given days."""
    df = pd.concat([pd.read_parquet(sig_path(folder, d), columns=[f"p_up_{m}" for m in models]) for d in days])
    return {s1_name(m, w): float((df[f"p_up_{m}"] - 0.5).abs().quantile(1 - w)) for m in models for w in withdraw}


def pull_masks(sig, model, cut):
    """(pull_ask, pull_bid): the forecast says up (down) strongly enough."""
    p = sig[f"p_up_{model}"].to_numpy(np.float64)
    ok = np.isfinite(p)
    c = cut - 1e-12                  # a forecast exactly at the cut-off counts, on either side
    return ok & (p - 0.5 >= c), ok & (0.5 - p >= c)


def shifted(pa, pb, day, k):
    """The same pull pattern, shifted by a random offset (10-90% of the day's rows)."""
    n = len(pa)
    if n < 10:
        return pa.copy(), pb.copy()
    off = int(np.random.default_rng([556, int(day), k]).integers(n // 10, n - n // 10))
    return np.roll(pa, off), np.roll(pb, off)


def pull_accuracy(sig, config, day, pa, pb):
    """Share of pulls the next mid move proved right, by time to that move (checking only)."""
    nd = sig["next_dir"].to_numpy(np.float64)
    dt = sig["next_dt_ms"].to_numpy(np.float64)
    rows = []
    for lo, hi, label in DT_BUCKETS:
        b = (dt > lo) & (dt <= hi) if lo > 0 else (dt >= lo) & (dt <= hi)
        rows.append({"date": day, "config": config, "bucket": label,
                     "pulls": int((pa & b).sum() + (pb & b).sum()),
                     "right": int((pa & b & (nd > 0)).sum() + (pb & b & (nd < 0)).sum())})
    rows.append({"date": day, "config": config, "bucket": "no move before close",
                 "pulls": int((pa & np.isnan(dt)).sum() + (pb & np.isnan(dt)).sum()), "right": 0})
    rows.append({"date": day, "config": config, "bucket": "rows", "pulls": len(sig),
                 "right": int((pa | pb).sum())})          # "right" here = rows with a pull
    return rows


def accuracy_from_signals(sig_dir, days, cut, configs):
    """Pull accuracy for every S1e setting from the signal files alone (the
    pulls depend only on p_up and the cut-offs, not on the simulation)."""
    acc = []
    for d in days:
        sig = pd.read_parquet(sig_path(sig_dir, d),
                              columns=["next_dir", "next_dt_ms"] + sorted({f"p_up_{c['model']}" for c in configs
                                                                           if c["model"]}))
        for c in configs:
            if c["model"]:
                pa, pb = pull_masks(sig, c["model"], cut[c["name"]])
                acc += pull_accuracy(sig, c["name"], d, pa, pb)
    return pd.DataFrame(acc)


def day_job(day, sig_dir, msg_dir, book_dir, cut, specs, keep, accuracy):
    """All runs on one day. specs: (variant, params, config, model, w, shift k or None)."""
    t0 = time.time()
    m = pd.read_parquet(Path(msg_dir) / f"{file_prefix()}_{day}_messages.parquet", columns=rq.MSG_COLS)
    lv = Levels.from_events(level_events(m, LevelStats()))
    del m
    book = Book.from_frame(pd.read_parquet(Path(book_dir) / f"{file_prefix()}_{day}_book.parquet", columns=BOOK_COLS))
    sig = pd.read_parquet(sig_path(sig_dir, day))
    caches, rows, fills, acc = {}, [], [], []
    for variant, params, config, model, w, k in specs:
        cache = caches.setdefault((params.queue_fills, params.size), OrderCache(lv, params.size, params.queue_fills))
        if model is None:
            pa = pb = None
        else:
            pa, pb = pull_masks(sig, model, cut[s1_name(model, w)])
            if accuracy and variant == "base" and k is None:
                acc += pull_accuracy(sig, config, day, pa, pb)
            if k is not None:
                pa, pb = shifted(pa, pb, day, k)
        r = run_quoting(sig, book, cache, day, params, pa, pb)
        rows.append({"date": day, "variant": variant, "config": config, **r.summary})
        if variant == "base" and config in keep and len(r.fills):
            fills.append(r.fills.assign(date=day, config=config))
    return rows, fills, acc, time.time() - t0, sum(c.simulated for c in caches.values())


def run_days(days, sig_dir, args, cut, specs, keep, accuracy, tag):
    rows, fills, acc = [], [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(day_job, d, sig_dir, args.messages, args.book, cut, specs, keep, accuracy): d
                for d in days}
        for fut in as_completed(futs):
            r, f, a, secs, nsim = fut.result()
            rows += r
            fills += f
            acc += a
            log(f"{tag} {futs[fut]}: {len(r)} runs, {nsim:,} orders simulated, {secs:.0f}s")
    return pd.DataFrame(rows), fills, pd.DataFrame(acc)


# --------------------------------------------------------------------------- comparisons

def day_stats(d: pd.Series, reps=2000, seed=556) -> dict:
    d = d.dropna()
    if len(d) == 0:
        return {"days": 0}
    rng = np.random.default_rng(seed)
    boot = d.to_numpy()[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    sd = d.std(ddof=1) if len(d) > 1 else np.nan
    return {"days": len(d), "mean_usd_day": d.mean(), "lo": np.quantile(boot, 0.025), "hi": np.quantile(boot, 0.975),
            "t_days": d.mean() / (sd / np.sqrt(len(d))) if sd and sd > 0 else np.nan,
            "share_days_better": float((d > 0).mean()),
            "tariff_usd_day": d[d.index.isin(rq.TARIFF)].mean(), "rest_usd_day": d[~d.index.isin(rq.TARIFF)].mean()}


def per_day(df, variant, config):
    g = df[(df.variant == variant) & (df.config == config)].groupby("date")[["net_usd", "shares"]].sum()
    return g


def equal_volume(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Per day: (net per share of a - net per share of b) x a's shares."""
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.shares_a > 0) & (j.shares_b > 0)]
    return (j.net_usd_a / j.shares_a - j.net_usd_b / j.shares_b) * j.shares_a


def choose(vday, configs):
    """Each model's S1e with the largest mean equal-volume gain over S0 on March."""
    s0 = per_day(vday, "base", "S0")
    rows = []
    for c in configs:
        if c["model"] is None:
            continue
        ev = equal_volume(per_day(vday, "base", c["name"]), s0)
        rows.append({"config": c["name"], "model": c["model"], "w": c["w"], "ev_gain_usd_day": ev.mean(),
                     "net_usd_day": per_day(vday, "base", c["name"]).net_usd.mean()})
    v = pd.DataFrame(rows)
    return v, v.sort_values("ev_gain_usd_day", ascending=False).groupby("model", sort=False).head(1)


def compare_all(tday, s1_names, chosen, shifts=SHIFTS):
    rows = []
    s0 = per_day(tday, "base", "S0")
    for c in s1_names:
        a = per_day(tday, "base", c)
        raw = (a.net_usd - s0.net_usd)
        rows.append({"config": c, "comparison": "S1e - S0 (raw)", **day_stats(raw)})
        rows.append({"config": c, "comparison": "S1e - S0 (equal volume)", **day_stats(equal_volume(a, s0))})
    for c in chosen:
        a = per_day(tday, "base", c)
        ctrl = tday[(tday.variant == "control") & tday.config.str.startswith(c + " shifted")]
        if len(ctrl):
            g = ctrl.groupby("date")[["net_usd", "shares"]].sum() / shifts
            rows.append({"config": c, "comparison": "S1e - shifted control (equal volume)",
                         **day_stats(equal_volume(a, g))})
        x0, s00 = per_day(tday, "exchange time", c), per_day(tday, "exchange time", "S0")
        if len(x0) and len(s00):
            rows.append({"config": c, "comparison": "at exchange: S1e - S0 (equal volume)",
                         **day_stats(equal_volume(x0, s00))})
    return pd.DataFrame(rows)


def fills_avoided(tday, s1_names):
    """Trade-through fills avoided and queue fills lost, as shares of S0's (April totals)."""
    b = tday[tday.variant == "base"].copy()
    b["through_sh"] = b["through_share"].fillna(0) * b["shares"]
    b["queue_sh"] = b["shares"] - b["through_sh"]
    tot = b.groupby("config")[["through_sh", "queue_sh", "shares"]].sum()
    s0 = tot.loc["S0"]
    return pd.DataFrame([{"config": c, "through_fills_avoided": 1 - tot.loc[c, "through_sh"] / s0["through_sh"],
                          "queue_fills_lost": 1 - tot.loc[c, "queue_sh"] / s0["queue_sh"],
                          "volume_vs_s0": tot.loc[c, "shares"] / s0["shares"]} for c in s1_names if c in tot.index])


def accuracy_table(acc):
    if acc.empty:
        return acc
    a = acc[~acc.bucket.isin(["rows"])].groupby(["config", "bucket"], sort=False)[["pulls", "right"]].sum()
    a["share_of_pulls"] = a["pulls"] / a.groupby(level=0)["pulls"].transform("sum")
    a["accuracy"] = np.where(a["pulls"] > 0, a["right"] / a["pulls"].where(a["pulls"] > 0), np.nan)
    r = acc[acc.bucket == "rows"].groupby("config")[["pulls", "right"]].sum()
    out = a.reset_index()
    out = out.merge((r["right"] / r["pulls"]).rename("pull_rate").reset_index(), on="config")
    return out


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E12: quoting at book events with the E10 probabilities (T10).")
    ap.add_argument("--signals-valid", required=True, help="March event10 signal files (train-only models)")
    ap.add_argument("--signals", required=True, help="April event10 signal files (final models)")
    ap.add_argument("--messages", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--out", default="results/e12")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--withdraw", nargs="+", type=float, default=[0.5, 0.25, 0.1, 0.01])
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--inv-limit", type=int, default=500)
    ap.add_argument("--reaction-us", type=float, default=20)
    ap.add_argument("--order-us", type=float, default=85)
    ap.add_argument("--rebate", type=float, default=0.0020)
    ap.add_argument("--fee", type=float, default=0.0030)
    ap.add_argument("--stop", default="15:59:00")
    ap.add_argument("--latency-grid-us", nargs="*", type=float, default=[0, 500])
    ap.add_argument("--shifts", type=int, default=SHIFTS)
    ap.add_argument("--days", type=int, help="(profiling) only the first N March days, then stop")
    ap.add_argument("--resummarize", action="store_true",
                    help="no simulation: rebuild every table and summary.md from --out's test_by_day.csv, "
                         "chosen.csv and cutoffs.csv (e.g. after a crash while saving)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--prefix", help="file name prefix: the lower-case ticker, e.g. amd (default: $OFI_PREFIX or nvda)")
    args = ap.parse_args(argv)
    set_prefix(args.prefix)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    params = QuoteParams(args.size, args.inv_limit, int(args.reaction_us * 1000), int(args.order_us * 1000),
                         args.rebate, args.fee, args.stop)
    vdays, tdays = signal_days(args.signals_valid), signal_days(args.signals)
    if not vdays or not tdays:
        raise SystemExit("no *_event10_signals.parquet files in --signals-valid or --signals")
    if set(vdays) & set(tdays):
        raise SystemExit("validation and test days overlap")
    configs = [{"name": "S0", "model": None, "w": None}] + \
              [{"name": s1_name(m, w), "model": m, "w": w} for m in args.models for w in args.withdraw]
    s1_names = [c["name"] for c in configs if c["model"]]
    if args.resummarize:
        need = [f for f in ("test_by_day.csv", "chosen.csv", "cutoffs.csv") if not (out / f).exists()]
        if need:
            raise SystemExit(f"--resummarize needs {need} in {out}")
        cut = pd.read_csv(out / "cutoffs.csv").set_index("config")["cutoff"].to_dict()
        tday = pd.read_csv(out / "test_by_day.csv", dtype={"date": str})
        chosen = pd.read_csv(out / "chosen.csv")
        log(f"rebuilding the report from {out}: {len(tday):,} runs on {tday.date.nunique()} April days")
        acc = accuracy_from_signals(args.signals, tdays, cut, configs)
        report(out, args, params, vdays, tdays, tday, chosen, s1_names, acc, [])
        log(f"done in {(time.time() - t0) / 60:.1f} min; results in {out}")
        return 0
    cut = cutoffs(args.signals_valid, vdays, args.models, args.withdraw)
    pd.Series(cut, name="cutoff").rename_axis("config").to_csv(out / "cutoffs.csv")
    log(f"{len(vdays)} validation days, {len(tdays)} test days, {len(configs)} strategies; {params}")

    # ---- March: choose by equal-volume gain
    base_specs = [("base", params, c["name"], c["model"], c["w"], None) for c in configs]
    if args.days:
        vdays = vdays[:args.days]
    vday, _, _ = run_days(vdays, args.signals_valid, args, cut, base_specs, set(), False, "valid")
    vday.to_csv(out / "valid_by_day.csv", index=False)
    vgrid = rq.aggregate(vday, ["config"])
    vchoice, chosen = choose(vday, configs)
    vgrid.merge(vchoice[["config", "ev_gain_usd_day"]], on="config", how="left").to_csv(out / "valid_grid.csv",
                                                                                       index=False)
    chosen.to_csv(out / "chosen.csv", index=False)
    log("chosen on March (equal-volume gain): " + "; ".join(
        f"{r.config} ({r.ev_gain_usd_day:+,.0f} $/day)" for r in chosen.itertuples()))
    if args.days:
        log(f"profiling run ({args.days} March days) done in {(time.time() - t0) / 60:.1f} min; stopping")
        return 0

    # ---- April, once
    keep = {"S0", *chosen.config}
    model_of = {c["name"]: (c["model"], c["w"]) for c in configs}
    specs = list(base_specs)
    for c in chosen.config:
        m, w = model_of[c]
        specs += [("control", params, f"{c} shifted {k}", m, w, k) for k in range(args.shifts)]
    zero = replace(params, reaction_ns=0, order_ns=0, exchange_time=True)
    specs += [("exchange time", zero, c, *model_of.get(c, (None, None)), None) for c in sorted(keep)]
    for lat in args.latency_grid_us:
        p = replace(params, order_ns=int(lat * 1000))
        specs += [(f"order {lat:g} us", p, c, *model_of.get(c, (None, None)), None) for c in sorted(keep)]
    specs += [("pessimistic fills", replace(params, queue_fills=False), c, *model_of.get(c, (None, None)), None)
              for c in sorted(keep)]
    tday, fills, acc = run_days(tdays, args.signals, args, cut, specs, keep, True, "test")
    tday.to_csv(out / "test_by_day.csv", index=False)
    report(out, args, params, vdays, tdays, tday, chosen, s1_names, acc, fills)
    log(f"done in {(time.time() - t0) / 60:.1f} min; results in {out}")
    return 0


# --------------------------------------------------------------------------- report

def report(out, args, params, vdays, tdays, tday, chosen, s1_names, acc, fills):
    """Every April table and summary.md from the per-day runs; the large
    fills file last, so a full disk can't lose the summary."""
    keep = {"S0", *chosen.config}
    tgrid = rq.aggregate(tday, ["variant", "config"])
    tgrid.to_csv(out / "test_grid.csv", index=False)
    cmp = compare_all(tday, s1_names, list(chosen.config), args.shifts)
    cmp.to_csv(out / "compare.csv", index=False)
    av = fills_avoided(tday, s1_names)
    av.to_csv(out / "fills_avoided.csv", index=False)
    at = accuracy_table(acc)
    at.to_csv(out / "pull_accuracy.csv", index=False)
    base = tday[tday.variant == "base"]
    reb = []
    for c, g in base[base.config.isin(keep)].groupby("config"):
        sh = g["shares"].sum()
        row = {"config": c, "breakeven_rebate_c": 100 * (args.rebate - g["net_usd"].sum() / sh) if sh else np.nan}
        row.update({f"net_usd_day_rebate_{r:.4f}": (g["net_usd"] + (r - args.rebate) * g["shares"]).mean()
                    for r in rq.REBATES})
        reb.append(row)
    reb = pd.DataFrame(reb)
    reb.to_csv(out / "rebates.csv", index=False)
    md = summary_md(params, vdays, tdays, chosen, tgrid, cmp, av, at, reb)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    if fills:
        try:
            pd.concat(fills, ignore_index=True).to_parquet(out / "fills_chosen.parquet", index=False)
        except OSError as e:
            (out / "fills_chosen.parquet").unlink(missing_ok=True)
            log(f"warning: could not save fills_chosen.parquet ({e}); everything else is saved")


def usd(x):
    return "—" if pd.isna(x) else f"{x:+,.0f}"


def c2(x):
    return "—" if pd.isna(x) else f"{x:+.2f}¢"


def pct(x):
    return "—" if pd.isna(x) else f"{x:.0%}"


def summary_md(params, vdays, tdays, chosen, tgrid, cmp, av, at, reb) -> str:
    L = [f"Decisions at every 10th book event. March {vdays[0]}–{vdays[-1]} ({len(vdays)} days, train-only models) "
         f"to choose, April {tdays[0]}–{tdays[-1]} ({len(tdays)} days, final models) once. {params.size} shares "
         f"per side, inventory ±{params.inv_limit}, rebate ${params.rebate:.4f}, closing fee ${params.fee:.4f}, "
         f"reaction {params.reaction_ns / 1000:.0f} µs + order delay {params.order_ns / 1000:.0f} µs. Settings "
         "chosen on March by equal-volume gain over S0.", "",
         "**April: S0 vs each model's chosen setting**", "",
         "| Strategy | Net $/day | Shares/day | Net / share | Edge | Markout 100 ms | Markout 1 s | "
         "Via trade-through | Break-even rebate |", "|---|---|---|---|---|---|---|---|---|"]
    tb = tgrid[tgrid.variant == "base"].set_index("config")
    rb = reb.set_index("config")
    for c in ["S0", *chosen.config]:
        r = tb.loc[c]
        L.append(f"| {c} | {usd(r.net_usd_day)} | {r.shares_day:,.0f} | {c2(r.net_per_share_c)} | {c2(r.edge_c)} | "
                 f"{c2(r.markout_100ms_c)} | {c2(r.markout_1000ms_c)} | {pct(r.through_share)} | "
                 f"{rb.loc[c, 'breakeven_rebate_c']:.2f}¢ |")
    L += ["", "**The signal's value per April day** (equal volume: per-share difference × S1e's shares)", "",
          "| Strategy | Comparison | Mean $/day [95% CI] | t (days) | Days better |", "|---|---|---|---|---|"]
    for r in cmp[cmp.config.isin(chosen.config)].itertuples():
        L.append(f"| {r.config} | {r.comparison} | {usd(r.mean_usd_day)} [{usd(r.lo)}, {usd(r.hi)}] | "
                 f"{r.t_days:.1f} | {pct(r.share_days_better)} |")
    L += ["", "**Fills: trade-through fills avoided vs queue fills lost** (share of S0's; E11: at a 0.32¢ rebate, "
          "97–99% of trade-through fills would have to be avoided while keeping the rest)", "",
          "| Strategy | Trade-through fills avoided | Queue fills lost | Volume vs S0 |", "|---|---|---|---|"]
    for r in av.itertuples():
        L.append(f"| {r.config} | {pct(r.through_fills_avoided)} | {pct(r.queue_fills_lost)} | {pct(r.volume_vs_s0)} |")
    if not at.empty:
        L += ["", "**Were the pulls right? By time to the next mid move** (chosen settings; moves within ~0.3 ms "
              "happen before our order or cancel can reach the exchange)", "",
              "| Strategy | Time to next move | Share of pulls | Accuracy |", "|---|---|---|---|"]
        for r in at[at.config.isin(chosen.config)].itertuples():
            L.append(f"| {r.config} | {r.bucket} | {pct(r.share_of_pulls)} | {pct(r.accuracy)} |")
    L += ["", "**Sensitivity (April, net $/day)**", "",
          "| Strategy | " + " | ".join(tgrid.variant.unique()) + " |", "|---|" + "---|" * tgrid.variant.nunique()]
    for c in ["S0", *chosen.config]:
        vals = []
        for v in tgrid.variant.unique():
            x = tgrid[(tgrid.variant == v) & (tgrid.config == c)]
            vals.append(usd(x["net_usd_day"].iloc[0]) if len(x) else "—")
        L.append(f"| {c} | " + " | ".join(vals) + " |")
    L += ["", "**Every setting, April** (net $/day, equal-volume gain over S0, trade-through fills avoided)", "",
          "| Strategy | Net $/day | Equal-volume gain $/day | t | Avoided | Lost |", "|---|---|---|---|---|---|"]
    ev = cmp[cmp.comparison == "S1e - S0 (equal volume)"].set_index("config")
    avi = av.set_index("config")
    for c in ev.index:
        L.append(f"| {c} | {usd(tb.loc[c, 'net_usd_day'])} | {usd(ev.loc[c, 'mean_usd_day'])} | "
                 f"{ev.loc[c, 't_days']:.1f} | {pct(avi.loc[c, 'through_fills_avoided'])} | "
                 f"{pct(avi.loc[c, 'queue_fills_lost'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
