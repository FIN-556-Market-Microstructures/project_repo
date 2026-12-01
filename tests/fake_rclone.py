"""Stand-in for rclone in tests, between local folders.

    python fake_rclone.py copy  SRC DST [--include PATTERN ...] [--files-from LIST]
    python fake_rclone.py copyto SRCFILE DSTFILE
    python fake_rclone.py check SRC DST --one-way [--include PATTERN ...]
    python fake_rclone.py lsf   DIR [--include PATTERN ...]   (fails if DIR is missing, like rclone)
    python fake_rclone.py mkdir DIR

FAKE_RCLONE_FAIL=copy|check|lsf makes that command fail (to test error handling).
"""
import fnmatch
import os
import shutil
import sys
from pathlib import Path

cmd, *rest = sys.argv[1:]
VALUED = ("--include", "--files-from", "--transfers")          # options that take a value
patterns = [rest[i + 1] for i, a in enumerate(rest) if a == "--include"] or ["*"]
lists = [rest[i + 1] for i, a in enumerate(rest) if a == "--files-from"]
only = {n.strip() for f in lists for n in Path(f).read_text().splitlines() if n.strip()} if lists else None
paths = [a for i, a in enumerate(rest) if not a.startswith("--") and (i == 0 or rest[i - 1] not in VALUED)]
if os.environ.get("FAKE_RCLONE_FAIL") == cmd:
    print(f"fake rclone: {cmd} failed", file=sys.stderr)
    sys.exit(1)


def matching(folder):
    folder = Path(folder)
    if not folder.is_dir():                    # like real rclone: listing a missing folder fails
        print(f"ERROR : error listing: directory not found: {folder}", file=sys.stderr)
        sys.exit(3)
    return [p for p in sorted(folder.iterdir())
            if p.is_file() and any(fnmatch.fnmatch(p.name, pat) for pat in patterns)
            and (only is None or p.name in only)]


if cmd == "mkdir":
    Path(paths[0]).mkdir(parents=True, exist_ok=True)
elif cmd == "lsf":
    for p in matching(paths[0]):
        print(p.name)
elif cmd == "copy":
    src, dst = paths[:2]
    Path(dst).mkdir(parents=True, exist_ok=True)
    for p in matching(src):
        shutil.copy2(p, Path(dst) / p.name)
elif cmd == "copyto":
    src, dst = paths[:2]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
elif cmd == "check":
    src, dst = paths[:2]
    bad = [p.name for p in matching(src)
           if not (Path(dst) / p.name).exists() or (Path(dst) / p.name).read_bytes() != p.read_bytes()]
    if bad:
        print(f"fake rclone: differences: {bad}", file=sys.stderr)
        sys.exit(1)
else:
    sys.exit(f"fake rclone: unsupported command {cmd}")
