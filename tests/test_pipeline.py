"""T2 pipeline: inventory -> build_days -> data_quality, on a fake capture folder."""
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import inventory_pcaps  # noqa: E402


def run(cmd, **kw):
    return subprocess.run([sys.executable, *map(str, cmd)], capture_output=True, text=True, **kw)


def touch_day(root: Path, day: str, utc_starts):
    for t in utc_starts:
        folder = root / t.strftime("%Y%m%d")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"ny4-xnas-tvitch-a-{t:%Y%m%dT%H%M%S}.pcap.zst").write_bytes(b"x")


# --------------------------------------------------------------------------- inventory

def test_window_is_dst_aware():
    # 04:00 ET = 09:00 UTC in winter (EST) and 08:00 UTC in summer (EDT)
    winter = inventory_pcaps.window_slots(datetime(2025, 2, 3).date(), inventory_pcaps.parse_hhmm("04:00"),
                                          inventory_pcaps.parse_hhmm("16:10"))
    summer = inventory_pcaps.window_slots(datetime(2025, 7, 1).date(), inventory_pcaps.parse_hhmm("04:00"),
                                          inventory_pcaps.parse_hhmm("16:10"))
    assert (winter[0].hour, summer[0].hour) == (9, 8)
    assert len(winter) == len(summer) == 73          # 04:00 .. 16:00 ET in 10-minute steps


def test_inventory_finds_missing_slots(tmp_path):
    slots = inventory_pcaps.window_slots(datetime(2025, 2, 3).date(), inventory_pcaps.parse_hhmm("04:00"),
                                         inventory_pcaps.parse_hhmm("16:10"))
    touch_day(tmp_path, "20250203", [s for s in slots if s.strftime("%H%M") not in ("1430", "1440")])
    touch_day(tmp_path, "20250204", [s + timedelta(days=1) for s in slots])
    touch_day(tmp_path, "20250208", [s + timedelta(days=5) for s in slots])   # a Saturday
    (tmp_path / "20250230").mkdir()                                     # not a real date
    (tmp_path / "notes").mkdir()                                        # not a date at all

    res = run([SCRIPTS / "inventory_pcaps.py", tmp_path, "--csv", tmp_path / "inv.csv"])
    assert res.returncode == 0, res.stderr
    inv = pd.read_csv(tmp_path / "inv.csv", dtype={"date": str}).set_index("date")
    assert inv.loc["20250203", "missing"] == 2
    assert inv.loc["20250203", "missing_slots_et"] == "09:30 09:40"
    assert bool(inv.loc["20250204", "complete"]) is True
    assert bool(inv.loc["20250208", "complete"]) is False       # weekend
    assert "1 complete weekday(s)" in res.stdout
    assert "skipped 1 folder(s) whose name is not a valid date: 20250230" in res.stdout
    assert "20250230" not in inv.index


# --------------------------------------------------------------------------- build_days + data_quality

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Run the whole pipeline on the tiny test capture (AAPL/MSFT, 2025-02-03 09:30 ET)."""
    work = tmp_path_factory.mktemp("pipe")
    subprocess.run([sys.executable, str(ROOT / "parser" / "make_test_capture.py")], cwd=work,
                   check=True, capture_output=True)
    pcaps = work / "testdata"                         # testdata/20250203/...T143000.pcap.zst
    data = work / "data"
    res = run([SCRIPTS / "build_days.py", pcaps, "--dates", "20250203", "--tickers", "AAPL",
               "--data", data, "--jobs", "1"])
    return res, data


def test_build_day_produces_all_silver_files(built):
    res, data = built
    assert res.returncode == 0, res.stdout + res.stderr
    silver = data / "silver"
    for t in ("messages", "trades", "book"):
        assert (silver / f"aapl_20250203_{t}.parquet").exists()
    msgs = pd.read_parquet(silver / "aapl_20250203_messages.parquet")
    assert set(msgs.symbol) == {"AAPL"}
    book = pd.read_parquet(silver / "aapl_20250203_book.parquet")
    assert book["bid_sz_1"].tolist()[:2] == [500, 300]
    assert "72 slot(s) MISSING" in res.stdout          # only the 09:30 file exists in the window
    assert not (data / "bronze" / "20250203").exists()   # parser CSV deleted after conversion
    assert not list(silver.glob("*.tmp*"))               # no temporary files left behind


def test_quality_json_has_the_checks(built):
    _, data = built
    q = json.loads((data / "silver" / "aapl_20250203_quality.json").read_text())
    assert q["messages"] == 8 and q["messages_regular_hours"] == 8   # admin rows not kept
    assert q["unknown_orders"] == 0 and q["crossed_snapshots"] == 0
    assert q["ref_msgs_missing_side_pct"] == 0
    assert q["latency_us_p50"] == pytest.approx(123_456.8, abs=1)     # test capture: 123.46 ms
    assert q["trades"] == 2 and q["missing_slots"] == 72


def test_rerun_skips_finished_steps(built):
    _, data = built
    pcaps = data.parent / "testdata"
    res = run([SCRIPTS / "build_days.py", pcaps, "--dates", "20250203", "--tickers", "AAPL", "--data", data])
    assert res.returncode == 0
    assert "parsing" not in res.stdout and "converted" not in res.stdout and "book rebuilt" not in res.stdout


def test_quality_summary_table(built):
    _, data = built
    res = run([SCRIPTS / "data_quality.py", data / "silver", "--markdown", "--csv", data / "q.csv"])
    assert res.returncode == 0, res.stderr
    assert "| date | messages |" in res.stdout
    assert "CHECK these day(s): 20250203" in res.stdout   # flagged: 72 missing files


def test_day_without_captures_is_skipped_not_failed(tmp_path):
    (tmp_path / "20250203").mkdir()                     # e.g. a market holiday: empty folder
    res = run([SCRIPTS / "build_days.py", tmp_path, "--dates", "20250203", "--data", tmp_path / "data"])
    assert res.returncode == 0, res.stdout + res.stderr
    assert "market holiday?" in res.stdout
    assert "0 of 1 day(s) built; 1 skipped with no trading data: 20250203." in res.stdout


# --------------------------------------------------------------------------- upload (rclone, e.g. UIUC Box)

def build_with_upload(tmp_path, env_extra=None):
    import os
    subprocess.run([sys.executable, str(ROOT / "parser" / "make_test_capture.py")], cwd=tmp_path,
                   check=True, capture_output=True)
    fake = f'"{sys.executable}" "{ROOT / "tests" / "fake_rclone.py"}"'
    cmd = [SCRIPTS / "build_days.py", tmp_path / "testdata", "--dates", "20250203", "--tickers", "AAPL",
           "--data", tmp_path / "data", "--upload", tmp_path / "remote", "--rclone", fake]
    return run(cmd, env={**os.environ, **(env_extra or {})}), tmp_path / "data" / "silver", tmp_path / "remote"


def test_upload_copies_verifies_and_frees_local_space(tmp_path):
    res, silver, remote = build_with_upload(tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    names = {p.name for p in remote.iterdir()}
    assert {f"aapl_20250203_{t}.parquet" for t in ("messages", "trades", "book")} <= names
    assert "aapl_20250203_quality.json" in names
    # big files gone locally, small JSONs and the marker kept
    assert not list(silver.glob("*.parquet"))
    assert (silver / "aapl_20250203_quality.json").exists()
    assert (silver / "aapl_20250203_uploaded").exists()
    assert "uploaded to" in res.stdout and "verified" in res.stdout

    again = run([SCRIPTS / "build_days.py", tmp_path / "testdata", "--dates", "20250203", "--tickers", "AAPL",
                 "--data", tmp_path / "data", "--upload", remote, "--rclone",
                 f'"{sys.executable}" "{ROOT / "tests" / "fake_rclone.py"}"'])
    assert again.returncode == 0 and "already uploaded" in again.stdout


def test_marker_for_another_remote_does_not_skip(tmp_path):
    """A day uploaded by a trial (to <remote>_trial) must be rebuilt for the full run's remote."""
    res, silver, remote = build_with_upload(tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    full = tmp_path / "remote_full"
    again = run([SCRIPTS / "build_days.py", tmp_path / "testdata", "--dates", "20250203", "--tickers", "AAPL",
                 "--data", tmp_path / "data", "--upload", full, "--rclone",
                 f'"{sys.executable}" "{ROOT / "tests" / "fake_rclone.py"}"'])
    assert again.returncode == 0, again.stdout + again.stderr
    assert "already uploaded" not in again.stdout and "rebuilding" in again.stdout
    names = {p.name for p in full.iterdir()}
    assert {f"aapl_20250203_{t}.parquet" for t in ("messages", "trades", "book")} <= names
    assert (silver / "aapl_20250203_uploaded").read_text().strip() == str(full)


def test_failed_upload_check_keeps_local_files(tmp_path):
    res, silver, _ = build_with_upload(tmp_path, {"FAKE_RCLONE_FAIL": "check"})
    assert res.returncode == 1
    assert "upload check failed, local files kept" in res.stdout
    assert len(list(silver.glob("*.parquet"))) == 3
    assert not (silver / "aapl_20250203_uploaded").exists()
