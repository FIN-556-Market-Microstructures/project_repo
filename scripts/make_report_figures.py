#!/usr/bin/env python3
"""Figures for the final report (report/main.tex), from the results tables only.

Reads the aggregate experiment outputs in results/ (no market data) and writes
vector PDFs to report/figures/. Style: one palette, validated for colour-vision
deficiency (blue = model / prediction, orange = cost / benchmark, aqua =
oracle / speed, grey = context), thin marks, hairline grid, direct labels.

    python scripts/make_report_figures.py                 # all figures
    python scripts/make_report_figures.py --results results --out report/figures
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff"
LIGHT = "#d9d8d3"
W = 6.3                    # text width of the report, inches

FEATURE_NAMES = {
    "queue_imb": "Queue imbalance", "ofi_l1_10ms": "OFI, level 1, 10 ms", "n_events_100ms": "Book events, 100 ms",
    "signed_vol_100ms": "Signed volume, 100 ms", "ofi_ml_10ms": "OFI, 5 levels, 10 ms",
    "spread_ticks": "Spread (ticks)", "n_trades_100ms": "Trades, 100 ms", "tod_min": "Time of day",
    "ofi_l5_10ms": "OFI, level 5, 10 ms", "ofi_l4_10ms": "OFI, level 4, 10 ms", "vol_5s": "Volatility, 5 s",
    "vol_1s": "Volatility, 1 s", "depth_imb_5": "Depth imbalance (5 levels)", "ofi_l2_10ms": "OFI, level 2, 10 ms",
    "ofi_l3_10ms": "OFI, level 3, 10 ms", "signed_vol_1s": "Signed volume, 1 s", "n_events_1s": "Book events, 1 s",
}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "axes.edgecolor": LIGHT, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titleweight": "semibold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 150, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04, "pdf.fonttype": 42, "lines.solid_capstyle": "round",
    })


def dot(ax, x, y, color, size=46, zorder=3, hollow=False, **kw):
    """A filled marker with a 2 px surface ring (or a hollow ring)."""
    if hollow:
        return ax.scatter(x, y, s=size, facecolor=SURFACE, edgecolor=color, linewidth=1.8, zorder=zorder, **kw)
    return ax.scatter(x, y, s=size, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=zorder, **kw)


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  {name}")


# --------------------------------------------------------------------------- 1. prediction by horizon

def fig_r2_horizon(res: Path, out: Path):
    e4 = pd.read_csv(res / "e4" / "test.csv")
    e5 = pd.read_csv(res / "e5" / "test.csv")
    lin = e4[e4.features == "all"].set_index("horizon_ms")["r2_oos"] * 100
    gbm = e5.set_index("horizon_ms")["r2_oos"] * 100
    hs = [h for h in gbm.index if h in lin.index]
    fig, ax = plt.subplots(figsize=(W, 2.5))
    y = np.arange(len(hs))[::-1]
    for yi, h in zip(y, hs):
        ax.plot([lin[h], gbm[h]], [yi, yi], color=LIGHT, lw=2.4, zorder=1)
    dot(ax, lin[hs].to_numpy(), y, ORANGE, label="Linear regression (38 features)")
    dot(ax, gbm[hs].to_numpy(), y, BLUE, label="LightGBM (same features)")
    for yi, h in zip(y, hs):
        ax.text(max(lin[h], gbm[h]) + 0.06, yi, f"{gbm[h]:.2f}%", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [f"{h:,} ms" if h < 1000 else f"{h // 1000} s" for h in hs])
    ax.set_xlabel("Out-of-sample R² on April (share of the mid-price change explained)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.set_xlim(left=-0.05, right=max(gbm.max(), lin.max()) + 0.45)
    ax.grid(axis="y", visible=False)
    ax.set_title("Prediction is real but small, and fades within a second")
    ax.legend(loc="lower right", ncol=1, handletextpad=0.3)
    save(fig, out, "r2_by_horizon")


# --------------------------------------------------------------------------- 2. what predicts

def fig_importance(res: Path, out: Path):
    imp = pd.read_csv(res / "e10" / "importance.csv").sort_values("gain_share", ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(W, 2.9))
    y = np.arange(len(imp))[::-1]
    v = imp.gain_share.to_numpy() * 100
    col = [BLUE if f == "queue_imb" else (VIOLET if f.startswith("ofi") else MUTED) for f in imp.feature]
    ax.hlines(y, 0, v, color=col, lw=1.6, zorder=2)
    dot(ax, v, y, col, size=40)
    for yi, vi in zip(y, v):
        ax.text(vi + 0.9, yi, f"{vi:.0f}%" if vi >= 1 else f"{vi:.1f}%", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [FEATURE_NAMES.get(f, f) for f in imp.feature])
    ax.set_xlabel("Share of LightGBM's total split gain (direction model at book events)")
    ax.set_xlim(0, v.max() + 7)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax.set_title("One number does most of the work: queue imbalance")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=6, label=l)
               for c, l in ((BLUE, "Queue imbalance"), (VIOLET, "Order flow imbalance (OFI)"), (MUTED, "Other"))]
    ax.legend(handles=handles, loc="lower right")
    save(fig, out, "importance")


# --------------------------------------------------------------------------- 3. every day

def fig_days(res: Path, out: Path):
    d = pd.read_csv(res / "e6" / "by_day.csv", dtype={"date": str})
    d = d[d.horizon_ms == 10].sort_values("date")
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(W, 2.6))
    tariff = d.date.isin(["20250407", "20250408", "20250409", "20250410"]).to_numpy()
    if tariff.any():
        xs = x[tariff]
        ax.axvspan(xs.min() - 0.5, xs.max() + 0.5, color="#f3f2ef", zorder=0, lw=0)
        ax.text(xs.mean(), d[["r2_linear", "r2_gbm"]].max().max() * 100 * 1.04, "tariff\nselloff",
                ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.vlines(x, d.r2_linear * 100, d.r2_gbm * 100, color=LIGHT, lw=2.4, zorder=1)
    dot(ax, x, d.r2_linear * 100, ORANGE, size=30, label="Linear")
    dot(ax, x, d.r2_gbm * 100, BLUE, size=30, label="LightGBM")
    ax.set_xticks(x, [f"{s[6:]}" for s in d.date])
    ax.set_xlabel("April 2025 (trading days)")
    ax.set_ylabel("R² at 10 ms")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.set_ylim(0, d[["r2_linear", "r2_gbm"]].max().max() * 100 * 1.25)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"LightGBM beats the linear model on {(d.r2_gbm > d.r2_linear).sum()} of {len(d)} test days")
    ax.legend(loc="upper right", ncol=2)
    save(fig, out, "daily_r2")


# --------------------------------------------------------------------------- 4. direction: calibration + timing

def fig_direction(res: Path, out: Path):
    cal = pd.read_csv(res / "e10" / "calibration.csv")
    reg = pd.read_csv(res / "e10" / "regimes.csv")
    g = cal[cal.model == "gbm"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.85), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.62})
    a.plot([0, 1], [0, 1], color=LIGHT, lw=1.2, zorder=1)
    a.plot(g.mean_p, g.up_share, color=BLUE, lw=1.4, zorder=2)
    dot(a, g.mean_p, g.up_share, BLUE, size=22)
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_aspect("equal")
    a.set_xlabel("Forecast probability of an up move")
    a.set_ylabel("Share that went up")
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.text(0.62, 0.3, "perfect\ncalibration", fontsize=7.5, color=MUTED, rotation=0)
    a.set_title("Calibrated probabilities")

    t = reg[reg.regime.str.startswith("time to next move")]
    rank = {"<= 1 ms": 0, "1-10 ms": 1, "10-100 ms": 2, "0.1-1 s": 3, "> 1 s": 4}
    order = sorted(dict.fromkeys(t.group), key=lambda g: rank.get(g, 9))
    yb = np.arange(len(order))[::-1]
    for model, col, lab in (("qi_logit", ORANGE, "Queue imbalance alone"), ("gbm", BLUE, "LightGBM")):
        s = t[t.model == model].set_index("group").reindex(order)["accuracy"].to_numpy() * 100
        dot(b, s, yb, col, size=34, label=lab)
    lo = t[t.model == "qi_logit"].set_index("group").reindex(order)["accuracy"].to_numpy() * 100
    hi = t[t.model == "gbm"].set_index("group").reindex(order)["accuracy"].to_numpy() * 100
    b.hlines(yb, np.minimum(lo, hi), np.maximum(lo, hi), color=LIGHT, lw=2.4, zorder=1)
    b.axvline(50, color=MUTED, lw=0.8, zorder=1)
    b.text(50.6, yb[0] + 0.45, "coin flip", fontsize=7.5, color=MUTED, va="center")
    shares = t[t.model == "gbm"].set_index("group").reindex(order)["share"].to_numpy()
    pretty = {"<= 1 ms": "≤ 1 ms", "1-10 ms": "1–10 ms", "10-100 ms": "10–100 ms", "0.1-1 s": "0.1–1 s"}
    b.set_yticks(yb, [f"{pretty.get(o, o)}\n({s:.0%} of events)" for o, s in zip(order, shares)])
    b.set_xlabel("Accuracy of the direction forecast (April)")
    b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    b.set_xlim(45, 80)
    b.set_ylim(yb[-1] - 0.6, yb[0] + 0.8)
    b.grid(axis="y", visible=False)
    b.set_title("Accuracy by time to the next move")
    b.legend(loc="lower right", handletextpad=0.2)
    save(fig, out, "direction")


# --------------------------------------------------------------------------- 5. crossing the spread

def fig_costs(res: Path, out: Path):
    g = pd.read_csv(res / "e11" / "taker_grid.csv")
    m = g[g.strategy == "model"]
    best = m.loc[m.groupby("horizon_ms")["coverage"].idxmax()].sort_values("horizon_ms")
    orc = g[g.strategy == "oracle"].set_index(["horizon_ms", "top"])["move_c"]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    y = np.arange(len(best))[::-1]
    for yi, r in zip(y, best.itertuples()):
        ax.plot([r.move_c, r.cost_c], [yi, yi], color=LIGHT, lw=2.4, zorder=1)
    dot(ax, best.move_c, y, BLUE, label="Move the forecast captured")
    dot(ax, best.cost_c, y, ORANGE, label="Cost of a round trip (spread + fees)")
    o = [orc.get((r.horizon_ms, r.top), np.nan) for r in best.itertuples()]
    dot(ax, o, y, AQUA, hollow=True, size=38, label="Perfect foresight (oracle), same moments")
    for yi, r, oi in zip(y, best.itertuples(), o):
        ax.text(r.cost_c + 0.25, yi + 0.28, f"covers {r.coverage:.0%}", fontsize=7.2, color=INK2, va="bottom")
    ax.set_yticks(y, [f"{h:,} ms" if h < 1000 else "1 s" for h in best.horizon_ms])
    ax.set_xlabel("Cents per share (best model setting at each horizon)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}¢"))
    ax.set_xlim(-0.3, np.nanmax(o) + 1.5)
    ax.set_ylim(-0.6, len(best) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.set_title("Crossing the spread: the forecast covers about a tenth of the cost")
    ax.legend(loc="lower right", handletextpad=0.2)
    save(fig, out, "taker_costs")


# --------------------------------------------------------------------------- 6. adverse selection

def fig_markouts(res: Path, out: Path):
    o = pd.read_parquet(res / "e7b" / "orders.parquet")
    o = o[o.filled > 0]
    cols = ["edge_at_fill", "markout_100ms", "markout_1000ms", "markout_5000ms"]
    labels = ["at the fill", "100 ms later", "1 s later", "5 s later"]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    series = (("Filled when our turn in the queue came", ~o.through, BLUE),
              ("Filled because the price moved through us", o.through, ORANGE))
    for lab, mask, col in series:
        s = o[mask]
        v = [np.average(s[c], weights=s.filled) * 100 for c in cols]
        ax.plot(x, v, color=col, lw=2, zorder=2, label=f"{lab} ({mask.mean():.0%} of fills)")
        dot(ax, x, v, col, size=34)
        ax.text(x[-1] + 0.08, v[-1], f"{v[-1]:+.2f}¢", va="center", fontsize=7.5, color=INK2)
        ax.text(x[0] - 0.08, v[0], f"{v[0]:+.2f}¢", va="center", ha="right", fontsize=7.5, color=INK2)
    ax.text(1.5, 0.02, "above 0: in our favour", ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylabel("Mid minus our price, ¢ per share")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.1f}¢"))
    ax.grid(axis="x", visible=False)
    ax.set_title("Posting a quote: we earn the spread, then the price moves against us")
    ax.legend(loc="upper right", handletextpad=0.4)
    save(fig, out, "markouts")


# --------------------------------------------------------------------------- 7. where the money goes

def fig_waterfall(res: Path, out: Path):
    g = pd.read_csv(res / "e12" / "test_grid.csv")
    s = g[(g.variant == "base") & (g.config == "S0")].iloc[0]
    rebate = s.rebates_usd_day / s.shares_day * 100
    edge, mk, net = s.edge_c, s.markout_1000ms_c, s.net_per_share_c
    steps = [("Half spread\nearned at the fill", edge), ("Price moves\nagainst us (1 s)", mk - edge),
             ("Exchange\nrebate", rebate), ("Inventory and\nclosing trades", net - (mk + rebate))]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    level, xs = 0.0, np.arange(len(steps) + 1)
    for i, (lab, v) in enumerate(steps):
        col = BLUE if v >= 0 else ORANGE
        ax.bar(i, v, bottom=level, width=0.3, color=col, zorder=2)
        txt = f"{v:+.2f}¢" if abs(v) >= 0.005 else "≈ 0¢"
        top = level + v if v >= 0 else level
        ax.text(i, (level + v + 0.025) if v >= 0 else (level + v - 0.025), txt, ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7.8, color=INK)
        if i < len(steps):
            ax.plot([i + 0.15, i + 0.85], [level + v, level + v], color=MUTED, lw=0.7, zorder=1)
        level += v
    ax.bar(len(steps), net, width=0.3, color=INK2, zorder=2)
    ax.text(len(steps), net - 0.025, f"{net:+.2f}¢", ha="center", va="top", fontsize=7.8, color=INK,
            fontweight="semibold")
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_xticks(xs, [l for l, _ in steps] + ["Net per share"])
    ax.set_ylabel("¢ per share")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.1f}¢"))
    ax.set_ylim(min(-0.45, edge + mk - edge - 0.12), edge + 0.15)
    ax.grid(axis="x", visible=False)
    ax.set_title("Where each share's money goes when quoting both sides")
    save(fig, out, "waterfall")


# --------------------------------------------------------------------------- 8. what it would take

def fig_breakeven(res: Path, out: Path):
    e7c = pd.read_csv(res / "e7c" / "test_grid.csv")
    e12 = pd.read_csv(res / "e12" / "test_grid.csv")
    ch = pd.read_csv(res / "e12" / "chosen.csv")
    gbm = ch.loc[ch.model == "gbm", "config"].iloc[0]

    def be(df, variant, config):
        return 0.20 - df[(df.variant == variant) & (df.config == config)].net_per_share_c.iloc[0]

    rows = [("Quote, deciding every 100 ms", be(e7c, "base", "S0"), ORANGE),
            ("Quote, deciding at book events", be(e12, "base", "S0"), BLUE),
            ("… plus the LightGBM direction signal", be(e12, "base", gbm), BLUE),
            ("… with no delay at all (not tradable)", be(e12, "exchange time", "S0"), AQUA)]
    fig, ax = plt.subplots(figsize=(W, 2.35))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, col) in zip(y, rows):
        ax.hlines(yi, 0, v, color=col, lw=1.6, zorder=2)
        dot(ax, v, yi, col, size=44)
        ax.text(v + 0.012, yi, f"{v:.2f}¢", va="center", fontsize=7.8, color=INK)
    for v, lab, ha, dx in ((0.20, "rebate we used", "right", -0.006), (0.32, "highest rebate tested", "left", 0.006)):
        ax.axvline(v, color=MUTED, lw=0.9, zorder=1)
        ax.text(v + dx, len(rows) - 0.4, lab, ha=ha, fontsize=7.4, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 0.6)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Rebate per filled share needed to break even")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}¢"))
    ax.grid(axis="y", visible=False)
    ax.set_title("Only a zero-latency quoter would clear the top rebate")
    save(fig, out, "breakeven")


# --------------------------------------------------------------------------- 9. speed vs prediction

def fig_levers(res: Path, out: Path):
    e7c = pd.read_csv(res / "e7c" / "test_grid.csv")
    e12 = pd.read_csv(res / "e12" / "test_grid.csv")
    cmp = pd.read_csv(res / "e12" / "compare.csv")
    ch = pd.read_csv(res / "e12" / "chosen.csv")
    gbm = ch.loc[ch.model == "gbm", "config"].iloc[0]
    n = lambda df, v, c: df[(df.variant == v) & (df.config == c)].net_usd_day.iloc[0]   # noqa: E731
    sig = cmp[(cmp.config == gbm) & (cmp.comparison == "S1e - S0 (equal volume)")].iloc[0]
    rows = [("Forecast the next move (LightGBM signal)", sig.mean_usd_day, BLUE, "prediction"),
            ("Order delay 85 µs → 0 µs", n(e12, "order 0 us", "S0") - n(e12, "base", "S0"), AQUA, "speed"),
            ("Decide at book events, not every 100 ms", n(e12, "base", "S0") - n(e7c, "base", "S0"), AQUA, "speed"),
            ("No delay at all (sit at the exchange)", n(e12, "exchange time", "S0") - n(e12, "base", "S0"),
             AQUA, "speed")]
    fig, ax = plt.subplots(figsize=(W, 2.35))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, col, _) in zip(y, rows):
        ax.hlines(yi, 0, v, color=col, lw=1.6, zorder=2)
        dot(ax, v, yi, col, size=44)
        ax.text(v + 90, yi, f"+${v:,.0f}", va="center", fontsize=7.8, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, max(r[1] for r in rows) * 1.22)
    ax.set_xlabel("Improvement in daily P&L of a market maker quoting NVDA ($ per day, April)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=6, label=l)
               for c, l in ((BLUE, "Better prediction"), (AQUA, "More speed"))]
    ax.legend(handles=handles, loc="upper right")
    ax.set_title("Speed beats prediction")
    save(fig, out, "levers")


# E8 benchmark (docs/results.md, "Third parser: pcapmbo"): one 10-minute Nasdaq capture, NVDA + AAPL + TSLA,
# order book on, Apple M4 Pro. Recorded numbers, not market data.
PARSERS = [("Python reference parser", 53.4, 4550, MUTED),
           ("C++ build of the same parser", 3.5, 77, ORANGE),
           ("pcapmbo, ITCH decoding", 3.3, 17, BLUE),
           ("pcapmbo, MBO records", 3.4, 365, BLUE)]


def fig_parsers(res: Path, out: Path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(PARSERS))[::-1]
    for ax, k, unit, title in ((a, 1, "s", "Wall time (seconds, log scale)"),
                               (b, 2, "MB", "Peak memory (MB, log scale)")):
        vals = np.array([p[k] for p in PARSERS], dtype=float)
        cols = [p[3] for p in PARSERS]
        ax.set_xscale("log")
        lo = 1 if unit == "s" else 8
        ax.hlines(y, lo, vals, color=cols, lw=1.6, zorder=2)
        dot(ax, vals, y, cols, size=40)
        for yi, v in zip(y, vals):
            label = f"{v:,.1f} s" if unit == "s" else (f"{v / 1000:.2f} GB" if v >= 1000 else f"{v:,.0f} MB")
            ax.text(v * 1.25, yi, label, va="center", fontsize=7.5, color=INK)
        ax.set_xlim(lo, vals.max() * 6)
        ax.set_xlabel(title)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a.set_yticks(y, [p[0] for p in PARSERS])
    a.set_title("Decoding one 10-minute Nasdaq capture (1.1 GB, 45 million messages)")
    save(fig, out, "parsers")


FIGURES = [fig_r2_horizon, fig_importance, fig_days, fig_direction, fig_costs, fig_markouts, fig_waterfall,
           fig_breakeven, fig_levers, fig_parsers]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "report" / "figures"))
    args = ap.parse_args(argv)
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    print(f"figures -> {out}")
    for f in FIGURES:
        f(res, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
