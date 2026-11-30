#!/usr/bin/env python3
"""Score short-horizon price forecasts honestly; prints a markdown report.

Input: one table of OUT-OF-SAMPLE rows with a timestamp, the realised label
and one or two forecast columns (and optionally the spread).

Two kinds of forecast:
  --kind move   forecast of the mid change in dollars (label e.g. ret_100ms):
                R^2 against the TRAINING mean, hit rate on rows where the mid moved,
                Diebold-Mariano with Newey-West variance, per-day results,
                whole-day bootstrap, and "is it bigger than half the spread?"
  --kind prob   forecast of P(next mid change is up) (label next_dir = +1/-1):
                accuracy, log loss, skill vs the training base rate, AUC,
                calibration, Diebold-Mariano on log loss, per-day results

    python scripts/evaluate_forecast.py preds.parquet --label ret_100ms \
        --pred model_a model_b --train-mean 0.0 --spread-col spread
    python scripts/evaluate_forecast.py preds.parquet --kind prob --label next_dir \
        --pred p_up --base-rate 0.5
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib  # noqa: E402


def fmt_pct(x, d=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def table(df, floats=4):
    """DataFrame -> markdown table without extra dependencies."""
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.{floats}f}" if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv=None) -> int:
    _lib.utf8_stdout()
    _lib.setup()
    import pandas as pd
    from ofi import robustness as rb

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("table", help=".parquet or .csv with out-of-sample rows")
    ap.add_argument("--kind", choices=["move", "prob"], default="move")
    ap.add_argument("--label", required=True, help="realised label column (ret_<h>ms or next_dir)")
    ap.add_argument("--pred", nargs="+", required=True, help="one or two forecast columns (a, then b)")
    ap.add_argument("--ts-col", default="ts_ns", help="timestamp column, int ns since epoch UTC")
    ap.add_argument("--train-mean", type=float,
                    help="move: mean label on the TRAINING rows (the no-skill benchmark). Default 0 with a warning")
    ap.add_argument("--base-rate", type=float,
                    help="prob: share of up moves on the TRAINING rows. Default: 0.5 with a warning")
    ap.add_argument("--spread-col", help="move: spread column in dollars, for the half-spread check")
    ap.add_argument("--lags", type=int, default=100, help="Newey-West lags in rows (>= horizon / sampling step)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args(argv)
    if len(args.pred) > 2:
        ap.error("give one or two forecast columns")

    df = _lib.read_any(args.table)
    need = [args.ts_col, args.label] + args.pred + ([args.spread_col] if args.spread_col else [])
    missing = [c for c in need if c not in df]
    if missing:
        print(f"error: missing columns {missing}; have {list(df.columns)}", file=sys.stderr)
        return 2
    df = df.dropna(subset=[args.label] + args.pred).reset_index(drop=True)
    ts = pd.to_datetime(df[args.ts_col].astype("int64"), utc=True).dt.tz_convert("America/New_York")
    dates = ts.dt.strftime("%Y-%m-%d").to_numpy()
    days = sorted(set(dates))
    warn = []
    print(f"# Forecast evaluation: `{args.label}`\n")
    print(f"{len(df):,} rows, {len(days)} day(s) ({days[0]} to {days[-1]}), forecasts: {', '.join(args.pred)}\n")
    if len(days) < 5:
        warn.append(f"only {len(days)} day(s): per-day tests and the day bootstrap need many more (20+).")

    if args.kind == "move":
        report_move(df, dates, args, rb, warn)
    else:
        report_prob(df, dates, args, rb, warn)

    by_tod = rb.time_of_day(df[args.ts_col].to_numpy())
    if len(set(by_tod)) > 1:
        print("\n## By time of day\n")
        if args.kind == "move":
            y = df[args.label].to_numpy(float)
            t = rb.regime_table(y, {p: df[p].to_numpy(float) for p in args.pred},
                                args.train_mean or 0.0, pd.Series(by_tod), "time_of_day")
        else:
            from ofi.classification import scores
            y = (df[args.label].to_numpy(float) > 0).astype(float)
            rows = []
            for g in ("open", "midday", "close"):
                m = by_tod == g
                if m.any():
                    row = {"group": g, "n": int(m.sum())}
                    for p in args.pred:
                        s = scores(y[m], df[p].to_numpy(float)[m], args.base_rate or 0.5)
                        row[f"acc_{p}"], row[f"skill_{p}"] = s["accuracy"], s["log_loss_skill"]
                    rows.append(row)
            t = pd.DataFrame(rows)
        print(table(t.drop(columns=["regime"], errors="ignore")))

    if warn:
        print("\n## Warnings\n")
        for w in warn:
            print(f"- {w}")
    return 0


def report_move(df, dates, args, rb, warn):
    import pandas as pd
    y = df[args.label].to_numpy(float)
    if args.train_mean is None:
        warn.append("no --train-mean: R^2 is measured against 0. Use the mean label on the TRAINING rows; "
                    "never the test mean (that leaks the test set).")
    mean = args.train_mean or 0.0
    preds = {p: df[p].to_numpy(float) for p in args.pred}
    zero = float(np.mean(y == 0))
    print(f"Label: {zero:.0%} of rows are exactly zero (the mid didn't move); std {y.std():.5f} $.\n")
    if zero > 0.5:
        warn.append(f"{zero:.0%} of labels are zero: R^2 will be small even for a useful signal; hit rate "
                    "here only counts rows where the mid moved.")

    print("## Accuracy\n")
    rows = []
    for p, v in preds.items():
        rows.append({"forecast": p, "R2 (vs train mean)": fmt_pct(rb.r2(y, v, mean)),
                     "hit rate (moved rows)": fmt_pct(rb.hit_rate(y, v), 1),
                     "corr": f"{np.corrcoef(y, v)[0, 1]:.4f}" if np.std(v) > 0 else "n/a",
                     "mean abs forecast ($)": f"{np.mean(np.abs(v)):.5f}"})
    print(table(pd.DataFrame(rows)))

    print("\n## Significance\n")
    print("Diebold-Mariano on squared error (Newey-West, "
          f"{args.lags} lags); per-day t-test; days won. Positive d means the second is better.\n")
    rows = []
    bench = np.full(len(y), mean)
    pairs = [("train mean", bench, p, preds[p]) for p in preds]
    if len(preds) == 2:
        a, b = args.pred
        pairs.append((a, preds[a], b, preds[b]))
    for na, va, nb, vb in pairs:
        d = rb.dm_test(y, va, vb, args.lags)
        bd = rb.dm_by_day(y, va, vb, dates)
        rows.append({"a": na, "b": nb, "DM t": f"{d['dm_t']:.2f}", "DM p": f"{d['dm_p']:.3g}",
                     "day t": f"{bd['day_t']:.2f}", "day p": f"{bd['day_p']:.3g}",
                     "days b better": f"{bd['days_b_better']} / {bd['days']}"})
    print(table(pd.DataFrame(rows)))

    sums = rb.day_sums(y, {"bench": bench, **preds}, mean, dates)
    if len(sums) >= 2:
        print(f"\n## Whole-day bootstrap ({args.bootstrap:,} draws, 95% intervals)\n")
        a = args.pred[0]
        b = args.pred[1] if len(preds) == 2 else None
        out = rb.day_bootstrap(sums, "bench", a, reps=args.bootstrap)
        print(f"- R^2 of {a}: {fmt_pct(out[f'r2_{a}'])} [{fmt_pct(out[f'r2_{a}_lo'])}, {fmt_pct(out[f'r2_{a}_hi'])}]")
        if b:
            out = rb.day_bootstrap(sums, a, b, reps=args.bootstrap)
            print(f"- R^2 of {b}: {fmt_pct(out[f'r2_{b}'])} [{fmt_pct(out[f'r2_{b}_lo'])}, {fmt_pct(out[f'r2_{b}_hi'])}]")
            print(f"- {b} minus {a}: {fmt_pct(out['r2_diff'])} [{fmt_pct(out['r2_diff_lo'])}, "
                  f"{fmt_pct(out['r2_diff_hi'])}]")

        print("\n## Per day\n")
        per = pd.DataFrame({"day": sums.index})
        for p in preds:
            per[p] = (1 - sums[f"sse_{p}"] / sums["sst"]).to_numpy()
        desc = {p: f"median {fmt_pct(per[p].median())}, worst {fmt_pct(per[p].min())}, "
                   f"positive on {int((per[p] > 0).sum())} / {len(per)} days" for p in preds}
        for p, s in desc.items():
            print(f"- {p}: {s}")

    if args.spread_col:
        print("\n## Can it pay the spread? (sense check, not a backtest)\n")
        print("Realised move in the forecast's direction, relative to half the spread. Crossing the spread "
              "costs half the spread to enter and half to exit, plus fees: below 1.0 a taker loses money.\n")
        sp = df[args.spread_col].to_numpy(float)
        for p, v in preds.items():
            t = rb.confidence_table(y, v, sp)
            print(f"**{p}**\n")
            print(table(t, 3))
            print()
            big = t[t.subset == "predicted move > half spread"]
            if len(big) and big.iloc[0]["n"] == 0:
                warn.append(f"{p} never forecasts a move bigger than half the spread: crossing the spread on it "
                            "cannot pay on average.")


def report_prob(df, dates, args, rb, warn):
    import pandas as pd
    from ofi.classification import calibration, log_loss_rows, scores
    y = (df[args.label].to_numpy(float) > 0).astype(float)
    if args.base_rate is None:
        warn.append("no --base-rate: skill is measured against 50%. Use the TRAINING share of up moves.")
    base = args.base_rate if args.base_rate is not None else 0.5
    print(f"Up share in these rows: {y.mean():.1%}; base rate used: {base:.1%}.\n")
    print("## Accuracy\n")
    rows = []
    for p in args.pred:
        s = scores(y, df[p].to_numpy(float), base)
        rows.append({"forecast": p, "accuracy": fmt_pct(s["accuracy"], 1), "log loss": f"{s['log_loss']:.4f}",
                     "skill vs base": fmt_pct(s["log_loss_skill"]), "AUC": f"{s['auc']:.4f}",
                     "Brier": f"{s['brier']:.4f}"})
    print(table(pd.DataFrame(rows)))

    print("\n## Significance (log loss)\n")
    rows = []
    ll0 = log_loss_rows(y, np.full(len(y), base))
    lls = {p: log_loss_rows(y, df[p].to_numpy(float)) for p in args.pred}
    pairs = [("base rate", ll0, p, lls[p]) for p in args.pred]
    if len(args.pred) == 2:
        a, b = args.pred
        pairs.append((a, lls[a], b, lls[b]))
    for na, la, nb, lb in pairs:
        d = rb.dm_loss(la - lb, args.lags)
        bd = rb.dm_loss_by_day(la - lb, dates)
        rows.append({"a": na, "b": nb, "DM t": f"{d['dm_t']:.2f}", "DM p": f"{d['dm_p']:.3g}",
                     "day t": f"{bd['day_t']:.2f}", "days b better": f"{bd['days_b_better']} / {bd['days']}"})
    print(table(pd.DataFrame(rows)))

    for p in args.pred:
        print(f"\n## Calibration: {p}\n")
        print("Do forecasts of 70% go up 70% of the time?\n")
        c = calibration(y, df[p].to_numpy(float), width=0.1)
        print(table(c[c.n > 0], 3))


if __name__ == "__main__":
    sys.exit(main())
