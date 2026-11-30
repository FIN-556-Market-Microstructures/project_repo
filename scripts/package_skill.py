#!/usr/bin/env python3
"""Package the Claude skill in skills/<name>/ as a self-contained zip.

Copies the skill folder and the library code it uses (src/ofi, src/backtest,
src/streamer, into lib/) to a temporary folder, then zips it as dist/<name>.zip. The zip
holds one top-level folder, <name>/, with SKILL.md inside: the layout Claude
expects when a skill is uploaded or unpacked into a skills directory.

    python scripts/package_skill.py                      # skills/microstructure-lab
    python scripts/package_skill.py --install ~/.claude/skills   # also unpack it there

Only code and the synthetic example data go in: never real market data.
"""
import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("ofi", "backtest", "streamer")
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "lib", "out")
MAX_DATA_BYTES = 2_000_000        # the bundled example data must stay small (synthetic only)


def build(name: str, dist: Path, work: Path) -> Path:
    src = ROOT / "skills" / name
    if not (src / "SKILL.md").exists():
        raise SystemExit(f"error: {src / 'SKILL.md'} not found")
    data = [p for p in src.rglob("*") if p.suffix in (".parquet", ".csv") and p.is_file()]
    bad = [p for p in data if "synthetic" not in p.parts]
    if bad:
        raise SystemExit(f"error: data files outside assets/synthetic: {bad}")
    if sum(p.stat().st_size for p in data) > MAX_DATA_BYTES:
        raise SystemExit("error: bundled data is larger than expected for the synthetic example")
    out = work / name
    shutil.copytree(src, out, ignore=SKIP)
    for pkg in PACKAGES:
        shutil.copytree(ROOT / "src" / pkg, out / "lib" / pkg, ignore=SKIP)
    z = dist / f"{name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                f.write(p, p.relative_to(work).as_posix())
    return z


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="microstructure-lab")
    ap.add_argument("--dist", default=str(ROOT / "dist"))
    ap.add_argument("--install", help="also copy the packaged skill into this skills folder")
    args = ap.parse_args(argv)
    dist = Path(args.dist)
    dist.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        z = build(args.name, dist, Path(work))
        n = len(zipfile.ZipFile(z).namelist())
        print(f"wrote {z} ({z.stat().st_size / 1e3:,.0f} kB, {n} files)")
        if args.install:
            target = Path(args.install).expanduser() / args.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(Path(work) / args.name, target)
            print(f"installed in {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
