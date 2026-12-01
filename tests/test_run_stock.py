"""scripts/run_stock.py: the whole study for another ticker (plan, resume, uploads)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_stock as rs  # noqa: E402

FAKE = f'"{sys.executable}" "{ROOT / "tests" / "fake_rclone.py"}"'


def plan(*args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_stock.py"), *args, "--plan"],
                       capture_output=True, text=True)
    return r


def test_plan_covers_every_stage_with_the_ticker():
    r = plan("AMD", "--pcaps", "/pcaps", "--parser-bin", "./itch_parser")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    for name in rs.STAGE_NAMES:
        assert f"== {name}:" in out, name
    assert "nvda" not in out.lower()
    assert "box:fin556/amd/silver" in out and "--tickers AMD" in out
    # every experiment script is told the prefix
    for line in out.splitlines():
        if "scripts" in line and any(s in line for s in ("run_", "export_signals", "check_simulator",
                                                          "build_features")):
            assert "--prefix amd" in line, line
    # the backtests download only the 32 March + April days
    assert out.count("--files-from <32 files: amd_20250317_") >= 4


def test_plan_trial_and_guards():
    r = plan("AMD", "--trial", "--pcaps", "/pcaps")
    assert r.returncode == 0, r.stderr
    assert "stages silver, e3, gold" in r.stdout and "box:fin556/amd_trial" in r.stdout
    assert "--dates 20250203 " in r.stdout + " " and "20250204" not in r.stdout
    r = plan("NVDA")
    assert r.returncode != 0 and "box:fin556 directly" in (r.stdout + r.stderr)
    r = plan("AMD", "--stages", "silver")                       # silver needs the capture folder
    assert r.returncode != 0
    r = plan("AMD", "--from-stage", "e12")
    assert "== e12:" in r.stdout and "== e11:" in r.stdout and "== e7c:" not in r.stdout


def test_stage_fetches_runs_uploads_and_resumes(tmp_path):
    remote, work = tmp_path / "remote", tmp_path / "work"
    (remote / "in").mkdir(parents=True)
    for n in ("amd_20250317_book.parquet", "amd_20250318_book.parquet", "other.parquet"):
        (remote / "in" / n).write_text(n)
    counter = tmp_path / "runs.txt"
    # a tiny stage: copy the fetched names into results/toy/out.txt and count the runs
    code = ("import os,sys; d=sys.argv[1]; o=sys.argv[2]; os.makedirs(os.path.dirname(o), exist_ok=True); "
            "open(o,'w').write(','.join(sorted(os.listdir(d)))); open(sys.argv[3],'a').write('x')")
    stage = rs.Stage("toy", "toy stage",
                     lambda c: [[sys.executable, "-c", code, c.w("in"), c.w("results", "toy", "out.txt"),
                                 str(counter)]],
                     fetch=lambda c: [rs.Fetch("in", "in", files=["amd_20250317_book.parquet",
                                                                  "amd_20250318_book.parquet"])],
                     upload=lambda c: [("results/toy", "results/toy")])
    c = rs.Ctx("AMD", "amd", work, str(remote), None, None, 1, 1, 1)
    run = rs.Runner(c, FAKE, dry=False)

    run.stage(stage, force=False)
    assert (remote / "results" / "toy" / "out.txt").read_text() == \
        "amd_20250317_book.parquet,amd_20250318_book.parquet"          # only the listed files came down
    assert (remote / "_done" / "toy").exists() and (remote / "logs" / "toy.log").exists()
    run.stage(stage, force=False)                                    # marked done: skipped
    assert counter.read_text() == "x"
    run.stage(stage, force=True)                                     # --force: runs again
    assert counter.read_text() == "xx"

    bad = rs.Stage("bad", "fails", lambda c: [[sys.executable, "-c", "import sys; sys.exit(3)"]])
    with pytest.raises(RuntimeError):
        run.stage(bad, force=False)
    assert not (remote / "_done" / "bad").exists()                   # no marker: a rerun will retry it


def test_compare_stocks_table(tmp_path):
    import pandas as pd
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "e5").mkdir(parents=True)
    (b / "e10").mkdir(parents=True)
    pd.DataFrame({"model": ["gbm", "gbm"], "horizon_ms": [10, 100], "r2_oos": [0.021, 0.018],
                  "hit_rate": [0.68, 0.62]}).to_csv(a / "e5" / "test.csv", index=False)
    pd.DataFrame({"model": ["qi_logit", "gbm"], "accuracy": [0.6, 0.65], "log_loss_skill": [0.05, 0.09]}).to_csv(
        b / "e10" / "test.csv", index=False)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_stocks.py"), "--stock", f"A={a}",
                        "--stock", f"B={b}", "--out", str(tmp_path / "cmp.md")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    md = (tmp_path / "cmp.md").read_text(encoding="utf-8")
    rows = {l.split("|")[2].strip(): [c.strip() for c in l.split("|")[3:5]] for l in md.splitlines()[2:]}
    assert rows["LightGBM R² at 10 ms"] == ["2.10%", "—"]
    assert rows["Accuracy, LightGBM"] == ["—", "65.0%"]
    assert all(len(v) == 2 for v in rows.values())
