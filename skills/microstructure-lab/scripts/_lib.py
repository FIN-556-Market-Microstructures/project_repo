"""Shared helpers for the skill's scripts: find the library code and load tables.

The code lives in three packages: `ofi` (book, features, statistics),
`backtest` (fill simulator) and `streamer` (reading data files). They are
found, in order:
    1. already importable (pip install of the project)
    2. ../lib next to this folder (the packaged skill)
    3. ../../../src (running from inside the project repository)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL = HERE.parent
SYNTHETIC = SKILL / "assets" / "synthetic"


def setup() -> None:
    try:
        import backtest.queue  # noqa: F401
        import ofi.features  # noqa: F401
        import streamer  # noqa: F401
        return
    except ImportError:
        pass
    for p in (SKILL / "lib", SKILL.parent.parent / "src"):
        if (p / "ofi").is_dir() and (p / "backtest").is_dir() and (p / "streamer").is_dir():
            sys.path.insert(0, str(p))
            return
    sys.exit("error: can't find the ofi / backtest / streamer packages. Install the skill's "
             "requirements and run from the packaged skill (with its lib/ folder), or from the "
             "project repository.")


def load(path, table=None):
    """Read a .parquet/.csv file or folder in the shared schema into one DataFrame
    (sorted by ts_ns). table="trades" derives trades from a messages file."""
    import pandas as pd
    from streamer import stream
    parts = list(stream(path, batch_size=2_000_000, table=table))
    if not parts:
        raise SystemExit(f"error: no rows in {path}")
    return pd.concat(parts, ignore_index=True)


def read_any(path):
    """Read a plain table (.parquet or .csv) without schema checks."""
    import pandas as pd
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    return pd.read_parquet(p)


def write_any(df, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".csv":
        df.to_csv(p, index=False)
    else:
        df.to_parquet(p, index=False)


def utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
