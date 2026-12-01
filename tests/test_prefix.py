"""Second stock: the file-name prefix (lower-case ticker) reaches every step."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ofi.dataset import day_path, list_days
from ofi.schema import PREFIX_ENV, file_prefix, set_prefix

ROOT = Path(__file__).resolve().parents[1]


def test_prefix_default_env_and_validation(monkeypatch, tmp_path):
    monkeypatch.setenv(PREFIX_ENV, "nvda")                    # registered, so pytest restores it afterwards
    monkeypatch.delenv(PREFIX_ENV)
    assert file_prefix() == "nvda"
    assert set_prefix(None) == "nvda"                         # None keeps the current one
    assert set_prefix("AMD") == "amd" and file_prefix() == "amd"
    with pytest.raises(ValueError):
        set_prefix("brk.b")
    for name in ("features_amd_20250203_100ms.parquet", "features_nvda_20250204_100ms.parquet"):
        (tmp_path / name).touch()
    assert list_days(tmp_path) == ["20250203"]                # follows the current prefix
    assert list_days(tmp_path, prefix="nvda") == ["20250204"]
    assert day_path(tmp_path, "20250203").name == "features_amd_20250203_100ms.parquet"


def test_event_quoting_runs_on_another_ticker(tmp_path, monkeypatch):
    """The whole E12 chain on files named amd_*: works with --prefix amd, finds nothing without it."""
    monkeypatch.setenv(PREFIX_ENV, "nvda")
    monkeypatch.delenv(PREFIX_ENV)
    sys.path.insert(0, str(ROOT / "tests"))
    from test_event_quoting import _day
    dirs = {k: tmp_path / k for k in ("sv", "st", "msgs", "book")}
    for d in dirs.values():
        d.mkdir()
    m0 = pd.read_parquet(ROOT / "data" / "synthetic" / "nvda_messages.parquet")
    rng = np.random.default_rng(2)
    for day, sd in (("20250317", "sv"), ("20250401", "st")):
        _day(dirs, day, m0, rng, sd, prefix="amd")
    base = [sys.executable, str(ROOT / "scripts" / "run_event_quoting.py"), "--signals-valid", str(dirs["sv"]),
            "--signals", str(dirs["st"]), "--messages", str(dirs["msgs"]), "--book", str(dirs["book"]),
            "--models", "gbm", "--withdraw", "0.5", "--shifts", "1", "--stop", "09:30:09", "--jobs", "1"]
    r = subprocess.run(base + ["--out", str(tmp_path / "nvda_out")], capture_output=True, text=True)
    assert r.returncode != 0 and "no *_event10_signals.parquet" in (r.stdout + r.stderr)
    r = subprocess.run(base + ["--out", str(tmp_path / "amd_out"), "--prefix", "amd"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    t = pd.read_csv(tmp_path / "amd_out" / "test_by_day.csv")
    assert (t[(t.variant == "base") & (t.config == "S0")].shares > 0).all()
