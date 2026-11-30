"""The Claude skill in skills/microstructure-lab: scripts run end to end on the
bundled synthetic data, agree with the library, and the package is self-contained."""
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "microstructure-lab"
SYN = SKILL / "assets" / "synthetic"


def run(script, *args, cwd=SKILL):
    r = subprocess.run([sys.executable, str(SKILL / "scripts" / script), *map(str, args)],
                       cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("skill")
    run("rebuild_book.py", SYN / "messages.parquet", "--out", d / "book.parquet")
    run("make_features.py", "--book", d / "book.parquet", "--trades", SYN / "trades.parquet",
        "--out", d / "f.parquet", "--sample", "10ms")
    return d


def test_skill_md_frontmatter():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", text)
    assert m, "SKILL.md must start with name/description frontmatter"
    assert m.group(1) == SKILL.name
    assert 50 < len(m.group(2)) <= 1024
    for ref in re.findall(r"\((references/[^)]+)\)", text):
        assert (SKILL / ref).exists(), ref
    for script in re.findall(r"scripts/(\w+\.py)", text):
        assert (SKILL / "scripts" / script).exists(), script


def test_book_matches_bundled(built):
    ours = pd.read_parquet(built / "book.parquet")
    assert len(ours) > 1000
    cols = [f"{s}_{k}_{i}" for s in ("bid", "ask") for k in ("px", "sz") for i in (1, 2)]
    ref = pd.read_parquet(SYN / "book.parquet")
    # the bundled book is a 1 ms snapshot grid; every snapshot must equal our event book at that time
    j = np.searchsorted(ours["ts_ns"].to_numpy(), ref["ts_ns"].to_numpy(), side="right") - 1
    ok = j >= 0
    a = ours[cols].iloc[j[ok]].to_numpy(dtype=float)
    b = ref[cols][ok].to_numpy(dtype=float)
    assert np.allclose(a, b, equal_nan=True)


def test_features_and_labels(built):
    f = pd.read_parquet(built / "f.parquet")
    assert len(f) == 1000                                   # 10 s at 10 ms
    assert {"ofi_l1_10ms", "queue_imb", "ret_100ms", "next_dir"} <= set(f.columns)
    assert f["ret_5000ms"].isna().sum() > 0                 # labels past the end of data are blank


def test_evaluate_reports(built, tmp_path):
    f = pd.read_parquet(built / "f.parquet")
    f["a"] = 0.001 * f["queue_imb"].fillna(0)
    f["b"] = 0.0
    f["p"] = 1 / (1 + np.exp(-2 * f["queue_imb"].fillna(0)))
    f.to_parquet(tmp_path / "p.parquet")
    out = run("evaluate_forecast.py", tmp_path / "p.parquet", "--label", "ret_100ms", "--pred", "a", "b",
              "--spread-col", "spread", "--train-mean", "0", "--lags", "10")
    assert "Diebold-Mariano" in out and "half spread" in out and "only 1 day" in out
    width = None                                            # every table row has its header's column count
    for line in out.splitlines():
        if line.startswith("|"):
            width = width or line.count("|")
            assert line.count("|") == width, line
        else:
            width = None
    out = run("evaluate_forecast.py", tmp_path / "p.parquet", "--kind", "prob", "--label", "next_dir",
              "--pred", "p", "--base-rate", "0.5", "--lags", "10")
    assert "Calibration" in out and "AUC" in out


def test_simulate_fills_matches_library(built, tmp_path):
    sys.path.insert(0, str(ROOT / "src"))
    from backtest.queue import ASK, BID, Levels, level_events, simulate_order, to_ticks

    run("make_orders.py", "--book", built / "book.parquet", "--out", tmp_path / "o.csv", "--every-ms", "250",
        "--lifetime-ms", "1000")
    out = run("simulate_fills.py", "--messages", SYN / "messages.parquet", "--orders", tmp_path / "o.csv",
              "--book", built / "book.parquet", "--out", tmp_path / "fills.csv")
    assert "markouts" in out.lower()
    orders = pd.read_csv(tmp_path / "o.csv")
    res = pd.read_csv(tmp_path / "fills.csv")
    assert len(orders) == len(res) > 50
    assert (orders["arrival_ns"] - orders["decision_ns"] == 85_000).all()
    lv = Levels.from_events(level_events(pd.read_parquet(SYN / "messages.parquet")))
    for o, r in zip(orders.itertuples(), res.itertuples()):
        s = simulate_order(lv, BID if o.side == "B" else ASK, int(to_ticks([o.price])[0]), int(o.size),
                           int(o.arrival_ns), int(o.cancel_ns))
        assert r.filled == s.filled and r.ahead_at_entry == s.ahead_at_entry
    assert (res["filled"] <= res["size"]).all()
    assert res["filled"].sum() > 0


def test_package_is_self_contained(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "package_skill.py"), "--dist", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    z = tmp_path / "microstructure-lab.zip"
    names = zipfile.ZipFile(z).namelist()
    assert "microstructure-lab/SKILL.md" in names
    assert "microstructure-lab/lib/backtest/queue.py" in names
    assert not [n for n in names if n.endswith((".parquet", ".csv")) and "/assets/synthetic/" not in n]
    zipfile.ZipFile(z).extractall(tmp_path / "x")
    # runs outside the repository, with the repo's src/ not importable (-I: isolated mode)
    pkg = tmp_path / "x" / "microstructure-lab"
    r = subprocess.run([sys.executable, "-I", "scripts/rebuild_book.py", "assets/synthetic/messages.parquet",
                        "--out", str(tmp_path / "b.parquet")], cwd=pkg, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert str(pkg / "lib") in subprocess.run(
        [sys.executable, "-I", "-c", "import sys; sys.path.insert(0, 'scripts'); import _lib; _lib.setup(); "
         "import ofi; print(ofi.__file__)"], cwd=pkg, capture_output=True, text=True).stdout
