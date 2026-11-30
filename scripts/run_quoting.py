#!/usr/bin/env python3
"""Experiments E7c and E12: quoting with vs without the signal (tickets T9, T10).

E7c (default): decisions every 100 ms, on the regression forecasts.

    S0                     quote the best bid and ask, 100 shares, no signal
    S1 <model> <h> top w   the same, but withdraw the offer when the forecast
                           pred_<model>_<h>ms is in the top w of |forecast|
                           and positive (price about to rise), the bid when
                           it is in the top w and negative

E12 (--event): decisions at every row of the event10 signal files (every 10th
book event), on the E10 direction probabilities.

    S0e                    quote both sides, deciding at every event row
    S1e <model> top w      withdraw the offer when p_up_<model> is in the top
                           w of |p - 0.5| and above 0.5, the bid when in the
                           top w and below 0.5 (models qi_logit, logit, gbm)
    R <model> top w #k     random control: the same S1e's pull flags, shifted
                           in time by a random offset (seed k). Same pull rate
                           and the same runs of pulls, but no relation to the
                           signal, so it trades about as much as S1e
    zero latency           a variant of S0e and the chosen S1e that decides at
                           the exchange time ts_ns with no reaction or order
                           delay: a bound, not a strategy anyone could run

E12 also reports, for every pull, whether the next mid move went the way the
pull assumed, by the realised time to that move (next_dt_ms: checking only),
and which of S0e's fills each strategy avoided, matched by side, price and
time.

Fills from the E7b queue simulator; $0.0020 rebate per filled share; any
position left at 15:59 closed by crossing the spread ($0.0030 fee).

1. March (11 days, train-only models' signals): run S0 and every S1 setting
   (E12: and a random control per setting); cut-offs come from March;
   choose each model's best S1 (mean daily net P&L).
2. April (21 days, final models' signals), once: every setting, plus for S0
   and the chosen S1s: order delay 0 / 500 us and the pessimistic fill rule
   (fills only on trade-through); rebate levels are recomputed from the fills.
   E12 adds the random controls for each chosen S1e (5 seeds) and the zero
   latency bound.
3. The signal's value = S1 - S0 per April day: mean, t-test across days,
   share of days positive, day-bootstrap interval; at equal volume; E12 also
   against the random control; markouts; tariff week.

    python scripts/run_quoting.py --signals-valid /dev/shm/fin556/signals_valid \\
        --signals /dev/shm/fin556/signals --messages /dev/shm/fin556/silver_msgs \\
        --book /dev/shm/fin556/silver_book --out results/e7c --jobs 6
    python scripts/run_quoting.py --event --signals-valid ... --out results/e12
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

from backtest.queue import LevelStats, Levels, level_events  # noqa: E402
from backtest.quoting import OrderCache, QuoteParams, run_quoting  # noqa: E402
from backtest.taker import BOOK_COLS, Book  # noqa: E402

MSG_COLS = ["ts_ns", "msg_type", "order_id", "side", "price", "size", "orig_order_id"]
TARIFF = {"20250407", "20250408", "20250409", "20250410"}
REBATES = (0.0, 0.0020, 0.0032)
EVENT_MODELS = ("gbm", "logit", "qi_logit")
DT_BINS_MS = (0.3, 1.0, 10.0, 100.0)          # time to the next mid move, for the pull diagnostics
DT_LABELS = ("≤ 0.3 ms", "0.3–1 ms", "1–10 ms", "10–100 ms", "> 100 ms", "no later move")
ZERO = "zero latency"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sig_file(day, event):
    return f"nvda_{day}_event10_signals.parquet" if event else f"nvda_{day}_signals.parquet"


def signal_days(folder, event=False):
    pat = r"nvda_(\d{8})_event10_signals\.parquet" if event else r"nvda_(\d{8})_signals\.parquet"
    return sorted(m.group(1) for p in Path(folder).iterdir() if (m := re.fullmatch(pat, p.name)))


def config_name(c):
    if c.get("kind") == "R":
        return f"R {c['model']} top {c['w']:.0%} #{c['seed']}"
    if c.get("kind") == "S0e":
        return "S0e"
    if c.get("kind") == "S1e":
        return f"S1e {c['model']} top {c['w']:.0%}"
    return "S0" if c["model"] is None else f"S1 {c['model']} {c['h']}ms top {c['w']:.0%}"


def make_configs(models, horizons, withdraw):
    out = [{"model": None, "h": None, "w": None}]
    out += [{"model": m, "h": h, "w": w} for m in models for h in horizons for w in withdraw]
    for c in out:
        c["name"] = config_name(c)
    return out


def make_event_configs(models, withdraw, random_for=(), seeds=(0,)):
    """S0e, every S1e (model, w), and random controls for the (model, w) pairs in random_for."""
    out = [{"kind": "S0e", "model": None, "w": None, "seed": None}]
    out += [{"kind": "S1e", "model": m, "w": w, "seed": None} for m in models for w in withdraw]
    out += [{"kind": "R", "model": m, "w": w, "seed": k} for m, w in random_for for k in seeds]
    for c in out:
        c["h"] = None
        c["name"] = config_name(c)
        c["source"] = config_name({"kind": "S1e", "model": c["model"], "w": c["w"]}) if c["kind"] == "R" else None
    return out


def cutoffs(folder, days, configs, event=False):
    if event:
        models = sorted({c["model"] for c in configs if c["kind"] == "S1e"})
        df = pd.concat([pd.read_parquet(Path(folder) / sig_file(d, True), columns=[f"p_up_{m}" for m in models])
                        for d in days])
        return {c["name"]: float((df[f"p_up_{c['model']}"] - 0.5).abs().quantile(1 - c["w"]))
                for c in configs if c["kind"] == "S1e"}
    cols = sorted({f"pred_{c['model']}_{c['h']}ms" for c in configs if c["model"]})
    df = pd.concat([pd.read_parquet(Path(folder) / sig_file(d, False), columns=cols) for d in days])
    return {c["name"]: float(df[f"pred_{c['model']}_{c['h']}ms"].abs().quantile(1 - c["w"]))
            for c in configs if c["model"]}


def shift_seed(day, seed):
    return np.random.default_rng([seed, int(day)])


def pull_flags(sig, c, cut, day):
    """(pull_ask, pull_bid) for one strategy on one day; (None, None) = quote both sides."""
    kind = c.get("kind")
    if kind == "S0e" or (kind is None and c["model"] is None):
        return None, None
    if kind is None:                                            # E7c
        p = sig[f"pred_{c['model']}_{c['h']}ms"].to_numpy(np.float64)
        return p >= cut[c["name"]], p <= -cut[c["name"]]
    p = sig[f"p_up_{c['model']}"].to_numpy(np.float64)
    src = c["source"] if kind == "R" else c["name"]
    hit = np.abs(p - 0.5) >= cut[src]                           # NaN -> False
    pa, pb = hit & (p > 0.5), hit & (p < 0.5)
    if kind == "R":
        n = len(p)
        k = int(shift_seed(day, c["seed"]).integers(n // 10, n - n // 10)) if n >= 10 else 0
        pa, pb = np.roll(pa, k), np.roll(pb, k)
    return pa, pb


def pull_accuracy(sig, pa, pb, stop_ns):
    """Per bin of realised time to the next mid move: rows with a pull, and how many were right
    (offer pulled and the next move was up, or bid pulled and it was down). Checking only."""
    before = sig["ts_ns"].to_numpy(np.int64) < stop_ns
    nd = sig["next_dir"].to_numpy(np.float64)
    dt = sig["next_dt_ms"].to_numpy(np.float64)
    b = np.where(np.isfinite(dt), np.searchsorted(DT_BINS_MS, dt, side="left"), len(DT_BINS_MS) + 1)
    out = []
    for k, label in enumerate(DT_LABELS):
        m = before & (b == k)
        pulls = int((pa & m).sum() + (pb & m).sum())
        right = int((pa & m & (nd > 0)).sum() + (pb & m & (nd < 0)).sum())
        out.append({"bin": label, "pulls": pulls, "right": right})
    return out


def fill_types(f):
    """Shares and 1 s markout ($ total) by fill type."""
    out = {}
    for name, m in (("through", f["through"].astype(bool)), ("queue", ~f["through"].astype(bool))):
        g = f[m] if len(f) else f
        out[f"{name}_shares"] = int(g["qty"].sum()) if len(g) else 0
        out[f"{name}_markout_usd"] = float((g["markout_1000ms"] * g["qty"]).sum()) if len(g) else 0.0
    return out


def kept_fills(f0, f1, tol_ns):
    """Shares of S0e's fills (f0), by type, that the strategy (f1) also had: a fill on the same side
    at the same price within +/- tol_ns."""
    out = {"s0_through_shares": 0, "s0_queue_shares": 0, "through_kept": 0, "queue_kept": 0}
    if not len(f0):
        return out
    a = f0[["t", "side", "price_ticks", "qty", "through"]].sort_values("t", kind="stable")
    a = a.assign(t=a["t"].astype(np.int64), side=a["side"].astype(np.int64),
                 price_ticks=a["price_ticks"].astype(np.int64))
    th = a["through"].astype(bool).to_numpy()
    out["s0_through_shares"] = int(a["qty"][th].sum())
    out["s0_queue_shares"] = int(a["qty"][~th].sum())
    if not len(f1):
        return out
    b = f1[["t", "side", "price_ticks"]].sort_values("t", kind="stable")
    b = b.assign(t=b["t"].astype(np.int64), side=b["side"].astype(np.int64),
                 price_ticks=b["price_ticks"].astype(np.int64), hit=1)
    m = pd.merge_asof(a, b, on="t", by=["side", "price_ticks"], direction="nearest", tolerance=int(tol_ns))
    kept = m["hit"].notna().to_numpy()
    q = m["qty"].to_numpy()
    th = m["through"].astype(bool).to_numpy()
    out["through_kept"] = int(q[kept & th].sum())
    out["queue_kept"] = int(q[kept & ~th].sum())
    return out


def day_job(day, sig_dir, msg_dir, book_dir, cut, configs, variants, keep, event=False, tol_ns=100_000_000):
    """All strategies on one day. variants: list of (label, QuoteParams, config names to run)."""
    t0 = time.time()
    m = pd.read_parquet(Path(msg_dir) / f"nvda_{day}_messages.parquet", columns=MSG_COLS)
    lv = Levels.from_events(level_events(m, LevelStats()))
    del m
    book = Book.from_frame(pd.read_parquet(Path(book_dir) / f"nvda_{day}_book.parquet", columns=BOOK_COLS))
    sig = pd.read_parquet(Path(sig_dir) / sig_file(day, event))
    caches = {}
    rows, fills = [], []
    acc, types, match = [], [], []
    base_fills = {}
    for label, params, names in variants:
        cache = caches.setdefault((params.queue_fills, params.size), OrderCache(lv, params.size, params.queue_fills))
        stop_ns = pd.Timestamp(f"{day} {params.stop}", tz="America/New_York").value
        for c in configs:
            if c["name"] not in names:
                continue
            pa, pb = pull_flags(sig, c, cut, day)
            r = run_quoting(sig, book, cache, day, params, pa, pb)
            rows.append({"date": day, "variant": label, "config": c["name"], **r.summary})
            if label == "base" and c["name"] in keep and len(r.fills):
                fills.append(r.fills.assign(date=day, config=c["name"]))
            if event and label == "base":
                types.append({"date": day, "config": c["name"], **fill_types(r.fills)})
                base_fills[c["name"]] = r.fills
                if pa is not None:
                    acc += [{"date": day, "config": c["name"], **a} for a in pull_accuracy(sig, pa, pb, stop_ns)]
    if event and "S0e" in base_fills:
        f0 = base_fills["S0e"]
        match = [{"date": day, "config": k, **kept_fills(f0, f, tol_ns)} for k, f in base_fills.items() if k != "S0e"]
    extra = {"accuracy": acc, "fill_types": types, "match": match}
    return rows, fills, time.time() - t0, sum(cc.simulated for cc in caches.values()), len(sig), extra


def run_days(days, sig_dir, args, cut, configs, variants, keep, tag):
    rows, fills = [], []
    extra = {"accuracy": [], "fill_types": [], "match": []}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(day_job, d, sig_dir, args.messages, args.book, cut, configs, variants, keep,
                            args.event, int(args.match_tol_ms * 1e6)): d for d in days}
        for fut in as_completed(futs):
            r, f, secs, nsim, nrows, ex = fut.result()
            rows += r
            fills += f
            for k in extra:
                extra[k] += ex[k]
            log(f"{tag} {futs[fut]}: {nrows:,} decision rows, {len(r)} runs, {nsim:,} orders simulated, {secs:.0f}s")
    return pd.DataFrame(rows), fills, {k: pd.DataFrame(v) for k, v in extra.items()}


def aggregate(df, keys):
    out = []
    for k, g in df.groupby(keys, sort=False):
        sh = g["shares"].sum()
        w = lambda c: float((g[c] * g["shares"]).sum() / sh) if sh and c in g else np.nan  # noqa: E731
        sd = g["net_usd"].std(ddof=1)
        out.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "days": len(g),
                    "net_usd_day": g["net_usd"].mean(), "net_usd_day_median": g["net_usd"].median(),
                    "share_days_positive": (g["net_usd"] > 0).mean(),
                    "t_days": g["net_usd"].mean() / (sd / np.sqrt(len(g))) if len(g) > 1 and sd > 0 else np.nan,
                    "orders_day": g["orders"].mean(), "shares_day": g["shares"].mean(),
                    "net_per_share_c": 100 * g["net_usd"].sum() / sh if sh else np.nan,
                    "through_share": w("through_share"), "edge_c": w("edge_c"),
                    "markout_100ms_c": w("markout_100ms_c"), "markout_1000ms_c": w("markout_1000ms_c"),
                    "trading_usd_day": g["trading_usd"].mean(), "rebates_usd_day": g["rebates_usd"].mean(),
                    "flatten_cost_usd_day": g["flatten_cost_usd"].mean(),
                    "mean_abs_inventory": g["mean_abs_inventory"].mean(),
                    "max_abs_inventory": g["max_abs_inventory"].max()})
    return pd.DataFrame(out)


def paired(d, reps=2000, seed=556):
    """Mean, day-bootstrap 95% interval, t across days, share of days > 0 for a per-day difference."""
    d = d.dropna()
    if len(d) == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "t": np.nan, "better": np.nan}
    rng = np.random.default_rng(seed)
    boot = d.to_numpy()[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    sd = d.std(ddof=1)
    return {"mean": d.mean(), "lo": np.quantile(boot, 0.025), "hi": np.quantile(boot, 0.975),
            "t": d.mean() / (sd / np.sqrt(len(d))) if len(d) > 1 and sd > 0 else np.nan, "better": (d > 0).mean()}


def compare(test, s1, s0="S0", reps=2000, seed=556):
    """S1 - S0 per day: as run, and at equal volume (S0's own net per share applied to S1's volume)."""
    b = test[(test.variant == "base") & (test.config == s0)].set_index("date")
    x = test[(test.variant == "base") & (test.config == s1)].set_index("date")
    d = (x["net_usd"] - b["net_usd"]).dropna()
    eq = (x["net_usd"] - b["net_usd"] / b["shares"].replace(0, np.nan) * x["shares"]).dropna()
    r, e = paired(d, reps, seed), paired(eq, reps, seed)
    return {"config": s1, "days": len(d), "diff_usd_day": r["mean"], "diff_lo": r["lo"], "diff_hi": r["hi"],
            "t_days": r["t"], "share_days_better": r["better"],
            "volume_vs_s0": (x["shares"].sum() / b["shares"].sum()) if b["shares"].sum() else np.nan,
            "eqvol_diff_usd_day": e["mean"], "eqvol_lo": e["lo"], "eqvol_hi": e["hi"], "eqvol_t_days": e["t"],
            "eqvol_share_days_better": e["better"],
            "diff_tariff_usd_day": d[d.index.isin(TARIFF)].mean(), "diff_rest_usd_day": d[~d.index.isin(TARIFF)].mean()}


def compare_random(test, s1, controls, reps=2000, seed=556):
    """S1e minus its random control (mean over seeds) per day: as run, and per share x S1e's volume."""
    base = test[test.variant == "base"]
    x = base[base.config == s1].set_index("date")
    r = base[base.config.isin(controls)].groupby("date")[["net_usd", "shares"]].mean()
    d = (x["net_usd"] - r["net_usd"]).dropna()
    per = (x["net_usd"] - r["net_usd"] / r["shares"].replace(0, np.nan) * x["shares"]).dropna()
    a, p = paired(d, reps, seed), paired(per, reps, seed)
    return {"config": s1, "controls": len(controls), "volume_vs_random": x["shares"].sum() / r["shares"].sum(),
            "diff_usd_day": a["mean"], "diff_lo": a["lo"], "diff_hi": a["hi"], "t_days": a["t"],
            "share_days_better": a["better"], "eqvol_diff_usd_day": p["mean"], "eqvol_lo": p["lo"],
            "eqvol_hi": p["hi"], "eqvol_t_days": p["t"], "eqvol_share_days_better": p["better"]}


def summarise_match(match, types):
    """Per config: share of S0e's trade-through and queue fills it avoided, and its own fills by type."""
    if not len(match):
        return pd.DataFrame()
    m = match.groupby("config")[["s0_through_shares", "s0_queue_shares", "through_kept", "queue_kept"]].sum()
    out = pd.DataFrame({"through_avoided": 1 - m.through_kept / m.s0_through_shares,
                        "queue_lost": 1 - m.queue_kept / m.s0_queue_shares})
    t = types.groupby("config")[["through_shares", "queue_shares", "through_markout_usd", "queue_markout_usd"]].sum()
    t["through_markout_c"] = 100 * t.through_markout_usd / t.through_shares.replace(0, np.nan)
    t["queue_markout_c"] = 100 * t.queue_markout_usd / t.queue_shares.replace(0, np.nan)
    days = types.groupby("config")["date"].nunique()
    t["through_shares_day"] = t.through_shares / days
    t["queue_shares_day"] = t.queue_shares / days
    cols = ["through_shares_day", "queue_shares_day", "through_markout_c", "queue_markout_c"]
    return t[cols].join(out, how="left").rename_axis("config").reset_index()


def summarise_accuracy(acc):
    if not len(acc):
        return pd.DataFrame()
    g = acc.groupby(["config", "bin"], sort=False)[["pulls", "right"]].sum().reset_index()
    tot = g.groupby("config")["pulls"].transform("sum")
    g["share_of_pulls"] = g.pulls / tot
    g["accuracy"] = g.right / g.pulls.replace(0, np.nan)
    g.loc[g.bin == DT_LABELS[-1], "accuracy"] = np.nan          # no later move: neither right nor wrong
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E7c / E12: quoting with vs without the signal (T9, T10).")
    ap.add_argument("--signals-valid", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--messages", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--event", action="store_true",
                    help="E12: decide at every row of the event10 signal files, on the E10 probabilities")
    ap.add_argument("--out", default=None, help="default results/e7c, or results/e12 with --event")
    ap.add_argument("--models", nargs="+", default=None,
                    help="default linear gbm, or gbm logit qi_logit with --event")
    ap.add_argument("--horizons", nargs="+", type=int, default=[10, 100])
    ap.add_argument("--withdraw", nargs="+", type=float, default=[0.5, 0.25, 0.1, 0.01],
                    help="share of rows (by |forecast|, or |p - 0.5|) on which one side is withdrawn")
    ap.add_argument("--seeds", type=int, default=5, help="E12: random controls per chosen setting in April")
    ap.add_argument("--match-tol-ms", type=float, default=100,
                    help="E12: a fill of S0e counts as kept if the strategy filled on the same side and price "
                         "within this many ms")
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--inv-limit", type=int, default=500)
    ap.add_argument("--reaction-us", type=float, default=20)
    ap.add_argument("--order-us", type=float, default=85)
    ap.add_argument("--rebate", type=float, default=0.0020)
    ap.add_argument("--fee", type=float, default=0.0030)
    ap.add_argument("--stop", default="15:59:00")
    ap.add_argument("--latency-grid-us", nargs="*", type=float, default=[0, 500])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--profile", action="store_true",
                    help="E12: time S0e, one S1e and its random control on the first April day, then stop "
                         "(writes nothing)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.out = args.out or ("results/e12" if args.event else "results/e7c")
    args.models = args.models or (list(EVENT_MODELS) if args.event else ["linear", "gbm"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    params = QuoteParams(args.size, args.inv_limit, int(args.reaction_us * 1000), int(args.order_us * 1000),
                         args.rebate, args.fee, args.stop)
    vdays, tdays = signal_days(args.signals_valid, args.event), signal_days(args.signals, args.event)
    if not vdays or not tdays:
        raise SystemExit(f"no {'event10 ' if args.event else ''}signal files in "
                         f"{args.signals_valid if not vdays else args.signals}")
    if set(vdays) & set(tdays):
        raise SystemExit("validation and test days overlap")
    if args.event:
        return main_event(args, params, vdays, tdays, out, t0)
    configs = make_configs(args.models, args.horizons, args.withdraw)
    names = [c["name"] for c in configs]
    cut = cutoffs(args.signals_valid, vdays, configs)
    pd.Series(cut, name="cutoff").rename_axis("config").to_csv(out / "cutoffs.csv")
    log(f"{len(vdays)} validation days, {len(tdays)} test days, {len(configs)} strategies; {params}")

    # ---- March: choose
    vday, _, _ = run_days(vdays, args.signals_valid, args, cut, configs, [("base", params, set(names))], set(), "valid")
    vday.to_csv(out / "valid_by_day.csv", index=False)
    vgrid = aggregate(vday, ["config"]).merge(pd.DataFrame(configs), left_on="config", right_on="name")
    vgrid.drop(columns="name").to_csv(out / "valid_grid.csv", index=False)
    chosen = (vgrid[vgrid.model.notna()].sort_values("net_usd_day", ascending=False).groupby("model").head(1))
    chosen[["config", "model", "h", "w", "net_usd_day"]].to_csv(out / "chosen.csv", index=False)
    keep = {"S0", *chosen.config}
    log("chosen on March: " + "; ".join(chosen.config))

    # ---- April, once, with sensitivity for S0 and the chosen S1s
    variants = [("base", params, set(names))]
    variants += [(f"order {lat:g} us", replace(params, order_ns=int(lat * 1000)), keep) for lat in args.latency_grid_us]
    variants += [("pessimistic fills", replace(params, queue_fills=False), keep)]
    tday, fills, _ = run_days(tdays, args.signals, args, cut, configs, variants, keep, "test")
    tday.to_csv(out / "test_by_day.csv", index=False)
    tgrid = aggregate(tday, ["variant", "config"])
    tgrid.to_csv(out / "test_grid.csv", index=False)
    cmp = pd.DataFrame([compare(tday, s) for s in names if s != "S0"])
    cmp.to_csv(out / "compare.csv", index=False)
    reb = rebate_table(tday, keep, args.rebate)
    reb.to_csv(out / "rebates.csv", index=False)
    if fills:
        pd.concat(fills, ignore_index=True).to_parquet(out / "fills_chosen.parquet", index=False)
    md = summary_md(params, vdays, tdays, chosen, vgrid, tgrid, cmp, reb, keep)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    log(f"done in {(time.time() - t0) / 60:.1f} min; results in {out}")
    return 0


def rebate_table(tday, keep, rebate):
    base = tday[tday.variant == "base"]
    return pd.DataFrame([{"config": c, "rebate": r,
                          "net_usd_day": (g["net_usd"] + (r - rebate) * g["shares"]).mean()}
                         for c, g in base[base.config.isin(keep)].groupby("config") for r in REBATES])


def main_event(args, params, vdays, tdays, out, t0) -> int:
    bad = sorted(set(args.models) - set(EVENT_MODELS))
    if bad:
        raise SystemExit(f"--event models must be among {', '.join(EVENT_MODELS)}; got {', '.join(bad)}")
    for folder, day in ((args.signals_valid, vdays[0]), (args.signals, tdays[0])):
        cols = set(pd.read_parquet(Path(folder) / sig_file(day, True)).columns)
        need = {"ts_ns", "capture_ts_ns", "bid_px_1", "ask_px_1", "next_dir", "next_dt_ms",
                *(f"p_up_{m}" for m in args.models)}
        if need - cols:
            raise SystemExit(f"{folder}: event signal files lack {', '.join(sorted(need - cols))}")
    pairs = [(m, w) for m in args.models for w in args.withdraw]
    configs = make_event_configs(args.models, args.withdraw, random_for=pairs, seeds=(0,))
    cut = cutoffs(args.signals_valid, vdays, configs, event=True)
    if args.profile:
        return profile_day(args, params, tdays[0], configs, cut)
    pd.Series(cut, name="cutoff_abs_p_minus_half").rename_axis("config").to_csv(out / "cutoffs.csv")
    log(f"E12: {len(vdays)} validation days, {len(tdays)} test days; {params}")

    # ---- March: choose each model's best S1e; random controls (1 seed) for every setting
    names = {c["name"] for c in configs}
    vday, _, vex = run_days(vdays, args.signals_valid, args, cut, configs, [("base", params, names)], set(), "valid")
    vday.to_csv(out / "valid_by_day.csv", index=False)
    vgrid = aggregate(vday, ["config"]).merge(pd.DataFrame(configs), left_on="config", right_on="name")
    vgrid.drop(columns="name").to_csv(out / "valid_grid.csv", index=False)
    vcmp = pd.DataFrame([compare(vday, c["name"], "S0e") for c in configs if c["kind"] != "S0e"])
    vcmp.to_csv(out / "valid_compare.csv", index=False)
    s1 = vgrid[vgrid.kind == "S1e"]
    chosen = s1.sort_values("net_usd_day", ascending=False).groupby("model").head(1)
    chosen = chosen.set_index("model").loc[[m for m in args.models if m in set(chosen.model)]].reset_index()
    chosen[["config", "model", "w", "net_usd_day"]].to_csv(out / "chosen.csv", index=False)
    log("chosen on March: " + "; ".join(chosen.config))

    # ---- April, once
    tconfigs = make_event_configs(args.models, args.withdraw,
                                  random_for=list(zip(chosen.model, chosen.w)), seeds=range(args.seeds))
    controls = {s: [c["name"] for c in tconfigs if c["kind"] == "R" and c["source"] == s] for s in chosen.config}
    keep = {"S0e", *chosen.config}
    variants = [("base", params, {c["name"] for c in tconfigs})]
    variants += [(f"order {lat:g} us", replace(params, order_ns=int(lat * 1000)), keep) for lat in args.latency_grid_us]
    variants += [("pessimistic fills", replace(params, queue_fills=False), keep)]
    variants += [(ZERO, replace(params, exchange_clock=True, reaction_ns=0, order_ns=0), keep)]
    tday, fills, tex = run_days(tdays, args.signals, args, cut, tconfigs, variants, keep, "test")
    tday.to_csv(out / "test_by_day.csv", index=False)
    tgrid = aggregate(tday, ["variant", "config"])
    tgrid.to_csv(out / "test_grid.csv", index=False)
    cmp = pd.DataFrame([compare(tday, c["name"], "S0e") for c in tconfigs if c["kind"] != "S0e"])
    cmp.to_csv(out / "compare.csv", index=False)
    rnd = pd.DataFrame([compare_random(tday, s, cs) for s, cs in controls.items()])
    rnd.to_csv(out / "compare_random.csv", index=False)
    zero = tday[tday.variant == ZERO].assign(variant="base")
    zcmp = pd.DataFrame([compare(zero, s, "S0e") for s in chosen.config])
    zcmp.to_csv(out / "compare_zero_latency.csv", index=False)
    reb = rebate_table(tday, keep, args.rebate)
    reb.to_csv(out / "rebates.csv", index=False)
    acc = summarise_accuracy(tex["accuracy"])
    acc.to_csv(out / "pull_accuracy.csv", index=False)
    tex["accuracy"].to_csv(out / "pull_accuracy_by_day.csv", index=False)
    vacc = summarise_accuracy(vex["accuracy"])
    vacc.to_csv(out / "valid_pull_accuracy.csv", index=False)
    fm = summarise_match(tex["match"], tex["fill_types"])
    fm.to_csv(out / "fill_match.csv", index=False)
    tex["match"].to_csv(out / "fill_match_by_day.csv", index=False)
    if fills:
        pd.concat(fills, ignore_index=True).to_parquet(out / "fills_chosen.parquet", index=False)
    md = summary_md_event(params, args, vdays, tdays, chosen, controls, vgrid, vcmp, tgrid, cmp, rnd, zcmp, reb, acc,
                          fm)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    log(f"done in {(time.time() - t0) / 60:.1f} min; results in {out}")
    return 0


def profile_day(args, params, day, configs, cut) -> int:
    """Time the pieces of one April day, to size the full run (#57: profile one day first)."""
    t = time.time()
    m = pd.read_parquet(Path(args.messages) / f"nvda_{day}_messages.parquet", columns=MSG_COLS)
    lv = Levels.from_events(level_events(m, LevelStats()))
    del m
    book = Book.from_frame(pd.read_parquet(Path(args.book) / f"nvda_{day}_book.parquet", columns=BOOK_COLS))
    sig = pd.read_parquet(Path(args.signals) / sig_file(day, True))
    log(f"profile {day}: loaded {len(sig):,} decision rows in {time.time() - t:.0f}s")
    cache = OrderCache(lv, params.size, params.queue_fills)
    pick = [c for c in configs if c["kind"] == "S0e" or (c["model"] == args.models[0] and c["w"] == 0.5)]
    for c in pick:
        t, n0 = time.time(), cache.simulated
        pa, pb = pull_flags(sig, c, cut, day)
        r = run_quoting(sig, book, cache, day, params, pa, pb)
        log(f"profile {day}: {c['name']}: {time.time() - t:.0f}s, {r.summary['orders']:,} orders, "
            f"{cache.simulated - n0:,} newly simulated, {r.summary['shares']:,} shares, net ${r.summary['net_usd']:,.0f}")
    log("A full run is about (March: 25 runs a day x 11 days) + (April: 44 runs a day x 21 days), spread over --jobs")
    return 0


def usd(x):
    return "—" if pd.isna(x) else f"{x:+,.0f}"


def c2(x):
    return "—" if pd.isna(x) else f"{x:+.2f}¢"


def pct(x):
    return "—" if pd.isna(x) else f"{x:.0%}"


def tval(x):
    return "—" if pd.isna(x) else f"{x:+.1f}"


def summary_md(params, vdays, tdays, chosen, vgrid, tgrid, cmp, reb, keep) -> str:
    L = [f"March {vdays[0]}–{vdays[-1]} ({len(vdays)} days) to choose, April {tdays[0]}–{tdays[-1]} "
         f"({len(tdays)} days) once. {params.size} shares per side, inventory limit ±{params.inv_limit}, "
         f"rebate ${params.rebate:.4f}, closing fee ${params.fee:.4f}, reaction {params.reaction_ns / 1000:.0f} µs "
         f"+ order delay {params.order_ns / 1000:.0f} µs.", "",
         "**April: no signal (S0) vs each model's setting chosen on March**", "",
         "| Strategy | Net $/day | Days > 0 | Shares/day | Net / share | Edge | Markout 100 ms | Markout 1 s | "
         "Via trade-through | Rebates $/day | Closing cost $/day | Mean abs. inventory |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tb = tgrid[tgrid.variant == "base"].set_index("config")
    for c in ["S0", *chosen.config]:
        r = tb.loc[c]
        L.append(f"| {c} | {usd(r.net_usd_day)} | {r.share_days_positive:.0%} | {r.shares_day:,.0f} | "
                 f"{c2(r.net_per_share_c)} | {c2(r.edge_c)} | {c2(r.markout_100ms_c)} | {c2(r.markout_1000ms_c)} | "
                 f"{r.through_share:.0%} | {usd(r.rebates_usd_day)} | {usd(r.flatten_cost_usd_day)} | "
                 f"{r.mean_abs_inventory:,.0f} |")
    L += ["", "**The signal's value: S1 − S0 per April day**", "",
          "| Strategy | Mean $/day [95% CI] | t (days) | Days better | Tariff week | Rest of April |",
          "|---|---|---|---|---|---|"]
    ck = cmp.set_index("config")
    for c in chosen.config:
        r = ck.loc[c]
        L.append(f"| {c} | {usd(r.diff_usd_day)} [{usd(r.diff_lo)}, {usd(r.diff_hi)}] | {r.t_days:.1f} | "
                 f"{r.share_days_better:.0%} | {usd(r.diff_tariff_usd_day)} | {usd(r.diff_rest_usd_day)} |")
    L += ["", "**Every setting, April** (net $/day; S1 − S0 $/day; markout 1 s)", "",
          "| Strategy | March net $/day | April net $/day | S1 − S0 | Markout 1 s | Shares/day |",
          "|---|---|---|---|---|---|"]
    vg = vgrid.set_index("config")
    for c in tb.index:
        L.append(f"| {c} | {usd(vg.loc[c, 'net_usd_day'])} | {usd(tb.loc[c, 'net_usd_day'])} | "
                 f"{usd(ck.loc[c, 'diff_usd_day']) if c in ck.index else '—'} | {c2(tb.loc[c, 'markout_1000ms_c'])} | "
                 f"{tb.loc[c, 'shares_day']:,.0f} |")
    L += sensitivity_lines(tgrid, reb, ["S0", *chosen.config])
    return "\n".join(L) + "\n"


def sensitivity_lines(tgrid, reb, rows):
    variants = list(tgrid.variant.unique())
    L = ["", "**Sensitivity (April, net $/day)**", "",
         "| Strategy | " + " | ".join(variants) + " | " + " | ".join(f"rebate ${r:.4f}" for r in REBATES) + " |",
         "|---|" + "---|" * (len(variants) + len(REBATES))]
    for c in rows:
        vals = [usd(tgrid[(tgrid.variant == v) & (tgrid.config == c)]["net_usd_day"].squeeze())
                if len(tgrid[(tgrid.variant == v) & (tgrid.config == c)]) else "—" for v in variants]
        rr = reb[reb.config == c].set_index("rebate")["net_usd_day"]
        L.append(f"| {c} | " + " | ".join(vals) + " | " + " | ".join(usd(rr.get(r)) for r in REBATES) + " |")
    return L


def summary_md_event(params, args, vdays, tdays, chosen, controls, vgrid, vcmp, tgrid, cmp, rnd, zcmp, reb, acc,
                     fm) -> str:
    tb = tgrid[tgrid.variant == "base"].set_index("config")
    tz = tgrid[tgrid.variant == ZERO].set_index("config")
    ck, rk, zk = cmp.set_index("config"), rnd.set_index("config"), zcmp.set_index("config")
    fk = fm.set_index("config") if len(fm) else pd.DataFrame()
    L = [f"E12. Decisions at every row of the event10 signal files (every 10th book event). March "
         f"{vdays[0]}–{vdays[-1]} ({len(vdays)} days, train-only models) to choose, April {tdays[0]}–{tdays[-1]} "
         f"({len(tdays)} days) once. {params.size} shares per side, inventory limit ±{params.inv_limit}, "
         f"rebate ${params.rebate:.4f}, closing fee ${params.fee:.4f}, reaction {params.reaction_ns / 1000:.0f} µs "
         f"+ order delay {params.order_ns / 1000:.0f} µs. Random controls: the chosen setting's pull flags shifted "
         f"by a random offset ({args.seeds} seeds, results averaged).", "",
         "**April: no signal (S0e), each model's setting chosen on March, its random control**", "",
         "| Strategy | Net $/day | Days > 0 | Shares/day | Net / share | Edge | Markout 1 s | Via trade-through | "
         "Rebates $/day |", "|---|---|---|---|---|---|---|---|---|"]

    def row(name, r):
        return (f"| {name} | {usd(r.net_usd_day)} | {pct(r.share_days_positive)} | {r.shares_day:,.0f} | "
                f"{c2(r.net_per_share_c)} | {c2(r.edge_c)} | {c2(r.markout_1000ms_c)} | {pct(r.through_share)} | "
                f"{usd(r.rebates_usd_day)} |")
    L.append(row("S0e", tb.loc["S0e"]))
    for c in chosen.config:
        L.append(row(c, tb.loc[c]))
        rs = tb.loc[controls[c]]
        L.append(row(f"random control for {c}", rs.mean(numeric_only=True)))

    L += ["", "**The signal's value per April day** (mean [95% day-bootstrap interval], t across days, days better)", "",
          "| Strategy | vs S0e, as run | vs S0e, at equal volume | vs its random control | "
          "vs random, at equal volume | Volume vs S0e |", "|---|---|---|---|---|---|"]

    def cell(m, lo, hi, t, b):
        return f"{usd(m)} [{usd(lo)}, {usd(hi)}], t {tval(t)}, {pct(b)}"
    for c in chosen.config:
        a, r = ck.loc[c], rk.loc[c]
        L.append(f"| {c} | {cell(a.diff_usd_day, a.diff_lo, a.diff_hi, a.t_days, a.share_days_better)} | "
                 f"{cell(a.eqvol_diff_usd_day, a.eqvol_lo, a.eqvol_hi, a.eqvol_t_days, a.eqvol_share_days_better)} | "
                 f"{cell(r.diff_usd_day, r.diff_lo, r.diff_hi, r.t_days, r.share_days_better)} | "
                 f"{cell(r.eqvol_diff_usd_day, r.eqvol_lo, r.eqvol_hi, r.eqvol_t_days, r.eqvol_share_days_better)} | "
                 f"{pct(a.volume_vs_s0)} |")
    L += ["", "\"At equal volume\" applies the comparison strategy's own net per share to this strategy's volume, "
          "as in E7c.", ""]

    if len(fk):
        L += [f"**Which of S0e's fills were avoided** (April; a fill counts as kept if the strategy filled on the "
              f"same side at the same price within ±{args.match_tol_ms:g} ms). E11's bar at a 0.32¢ rebate: avoid "
              f"97–99% of trade-through fills while keeping the queue fills.", "",
              "| Strategy | Trade-through fills avoided | Queue fills lost | Own fills: trade-through / queue "
              "(shares/day) | Markout 1 s: trade-through / queue |", "|---|---|---|---|---|"]
        names = ["S0e"] + [n for c in chosen.config for n in (c, *controls[c])]
        for n in names:
            if n not in fk.index:
                continue
            r = fk.loc[n]
            L.append(f"| {n} | {pct(r.through_avoided)} | {pct(r.queue_lost)} | "
                     f"{r.through_shares_day:,.0f} / {r.queue_shares_day:,.0f} | "
                     f"{c2(r.through_markout_c)} / {c2(r.queue_markout_c)} |")
        L.append("")

    if len(acc):
        L += ["**Pulls by realised time to the next mid move** (April; share of pull decisions in each bin, and "
              "how often the move went the way the pull assumed). Orders and cancels reach the exchange about "
              "0.27 ms after the event, so the first bin isn't reachable.", "",
              "| Strategy | " + " | ".join(DT_LABELS) + " |", "|---|" + "---|" * len(DT_LABELS)]
        rand0 = {c: controls[c][0] for c in chosen.config if controls[c]}
        for n in [n for c in chosen.config for n in (c, rand0.get(c))]:
            if n is None:
                continue
            g = acc[acc.config == n].set_index("bin")
            vals = [f"{pct(g.loc[b, 'share_of_pulls'])} ({pct(g.loc[b, 'accuracy'])} right)" if b in g.index else "—"
                    for b in DT_LABELS]
            L.append(f"| {n} | " + " | ".join(vals) + " |")
        L.append("")

    L += ["**Zero-latency bound** (decides at the exchange time, no reaction or order delay; not a runnable "
          "strategy)", "", "| Strategy | Net $/day | Net / share | vs S0e at zero latency | at equal volume |",
          "|---|---|---|---|---|"]
    if "S0e" in tz.index:
        L.append(f"| S0e | {usd(tz.loc['S0e', 'net_usd_day'])} | {c2(tz.loc['S0e', 'net_per_share_c'])} | — | — |")
    for c in chosen.config:
        if c in tz.index:
            z = zk.loc[c]
            L.append(f"| {c} | {usd(tz.loc[c, 'net_usd_day'])} | {c2(tz.loc[c, 'net_per_share_c'])} | "
                     f"{usd(z.diff_usd_day)} (t {tval(z.t_days)}) | {usd(z.eqvol_diff_usd_day)} "
                     f"(t {tval(z.eqvol_t_days)}) |")

    L += ["", "**Every S1e setting** (net $/day; equal-volume difference vs S0e)", "",
          "| Strategy | March net | March vs S0e, equal volume | April net | April vs S0e, equal volume | "
          "Shares/day |", "|---|---|---|---|---|---|"]
    vg, vc = vgrid.set_index("config"), vcmp.set_index("config")
    for c in [n for n in tb.index if n.startswith("S1e")]:
        L.append(f"| {c} | {usd(vg.loc[c, 'net_usd_day']) if c in vg.index else '—'} | "
                 f"{usd(vc.loc[c, 'eqvol_diff_usd_day']) if c in vc.index else '—'} | "
                 f"{usd(tb.loc[c, 'net_usd_day'])} | {usd(ck.loc[c, 'eqvol_diff_usd_day']) if c in ck.index else '—'} | "
                 f"{tb.loc[c, 'shares_day']:,.0f} |")
    L += sensitivity_lines(tgrid, reb, ["S0e", *chosen.config])
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
