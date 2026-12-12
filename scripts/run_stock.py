#!/usr/bin/env python3
"""The whole study for another stock: raw ITCH captures -> E3 ... E12, one command.

Runs the same experiments as for NVDA, with the same frozen split (train
3 Feb - 14 Mar, choose settings 17 - 31 Mar, test once on April 2025), the same
settings and the same scripts, for any Nasdaq ticker. Each stage:

    1. downloads only the inputs it needs from Box (skipped if already here)
    2. runs the experiment script(s), logging to <work>/logs/<stage>.log
    3. uploads its outputs to Box, then writes a "done" marker there

so the run can stop at any point (or the VM can reboot, which empties
/dev/shm) and resume with the same command: finished stages are skipped.

Layout (nothing goes in git; data never leaves the team Box folder):

    <work>  = /dev/shm/fin556/<ticker>      RAM: the VM's disk is too small
              silver_msgs/ silver_book/ gold/ gold_event10/ gold_event/
              signals/ signals_valid/ models/ results/e3 ... e12/ logs/
    <remote> = box:fin556/<ticker>
              silver/ gold/ gold_event10/ signals/ signals_valid/ models/
              results/e3 ... e12/ _done/<stage>

Stages, in order (--stages to pick, --from-stage to start later):

    silver        build_days.py: captures -> messages, trades, book, quality (61 days)
    e3            data_quality.py: per-day quality table (E3)
    gold          build_features.py: 100 ms features + labels (61 days)
    gold_event10  build_features.py: every 10th book event, with direction labels (61 days)
    e4            run_linear.py: linear OFI baseline
    e5            run_gbm.py: LightGBM vs linear; final models
    e6            build_features.py (8 days, every event) + run_robustness.py
    e10           run_direction.py: direction of the next mid move at book events
    signals       export_signals.py: April predictions (final models), clock + event
    signals_valid export_signals.py --model-set train-only: March predictions
    e7a           run_taker.py: crossing the spread
    e7b           check_simulator.py: fill simulator check
    e7c           run_quoting.py: quoting with vs without the signal (100 ms)
    e12           run_event_quoting.py: quoting at book events
    e11           break_even.py: break-even map

    python scripts/run_stock.py AMD --plan                    # print everything, run nothing
    python scripts/run_stock.py AMD --trial --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser
    python scripts/run_stock.py AMD --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser
    python scripts/run_stock.py AMD --stages e4 e5            # just these
    python scripts/run_stock.py AMD --from-stage e10          # resume from here

--trial builds silver and 100 ms features for ONE day (3 Feb) into a separate
remote folder, to check the ticker parses and the files look right before
spending hours on the full run.
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ofi.dataset import SPLIT, STUDY_DAYS  # noqa: E402
from ofi.schema import PREFIX_ENV  # noqa: E402

PY = sys.executable
E6_FIT = ["20250325", "20250326", "20250327", "20250328"]       # as for NVDA (docs/experiments.md, E6)
E6_TEST = ["20250422", "20250423", "20250424", "20250425"]
BACKTEST_DAYS = list(SPLIT.valid) + list(SPLIT.test)             # 11 March + 21 April days


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- stage definitions

@dataclass
class Fetch:
    """Download remote/<src> to work/<dst>, optionally only some files."""
    src: str
    dst: str
    files: Optional[List[str]] = None          # exact file names (None = the whole folder)
    patterns: Optional[List[str]] = None       # rclone --include patterns


@dataclass
class Stage:
    name: str
    title: str
    commands: Callable[["Ctx"], List[List[str]]]
    fetch: Callable[["Ctx"], List[Fetch]] = lambda c: []
    upload: Callable[["Ctx"], List[Tuple[str, str]]] = lambda c: []    # (work/<src>, remote/<dst>)
    needs_pcaps: bool = False


@dataclass
class Ctx:
    ticker: str
    prefix: str
    work: Path
    remote: str
    pcaps: Optional[str]
    parser_bin: Optional[str]
    threads: int
    jobs: int
    build_jobs: int
    days: Sequence[str] = field(default_factory=lambda: list(STUDY_DAYS))
    trial: bool = False

    def w(self, *parts) -> str:
        return str(self.work.joinpath(*parts))

    def r(self, *parts) -> str:
        return "/".join([self.remote.rstrip("/"), *parts])

    def script(self, name, *args) -> List[str]:
        return [PY, str(ROOT / "scripts" / name), *map(str, args)]


def silver_files(c: Ctx, kind: str, days) -> List[str]:
    return [f"{c.prefix}_{d}_{kind}.parquet" for d in days]


def _silver(c):
    if not c.pcaps:
        raise SystemExit("stage silver needs --pcaps (the capture folder, e.g. /db_pcaps/xnas_pcaps)")
    cmd = c.script("build_days.py", c.pcaps, "--dates", *c.days, "--tickers", c.ticker, "--prefix", c.prefix,
                   "--data", c.w("build"), "--upload", c.r("silver"), "--jobs", c.build_jobs)
    if c.parser_bin:
        cmd += ["--parser-bin", c.parser_bin]
    return [cmd]


def _features(c, dest, *extra, days=None):
    cmd = c.script("build_features.py", "--source", c.r("silver"), "--dest", c.w(dest), "--prefix", c.prefix,
                   "--jobs", c.build_jobs, "--work", c.w("features_work"), *extra)
    days = days if days is not None else (c.days if c.trial else None)
    return cmd + (["--dates", *days] if days else [])


def _results(c, exp):
    return [(f"results/{exp}", f"results/{exp}")]


def _models_and(c, exp):
    return [("models", "models")] + _results(c, exp)


E4_TEST = lambda c: Fetch("results/e4", "results/e4", files=["test.csv"])   # noqa: E731
MODELS = lambda c: Fetch("models", "models")                                 # noqa: E731
BOOKS = lambda c: Fetch("silver", "silver_book", files=silver_files(c, "book", BACKTEST_DAYS))       # noqa: E731
MSGS = lambda c: Fetch("silver", "silver_msgs", files=silver_files(c, "messages", BACKTEST_DAYS))    # noqa: E731
EVENT_SIG = ["*_event10_signals.parquet"]

STAGES: List[Stage] = [
    Stage("silver", "raw captures -> silver messages, trades, book, quality per day (build_days.py)",
          _silver, needs_pcaps=True),
    Stage("e3", "data quality table (data_quality.py)",
          lambda c: [c.script("data_quality.py", c.w("quality"), "--csv", c.w("results", "e3", "quality.csv"))],
          fetch=lambda c: [Fetch("silver", "quality", patterns=["*_quality.json"])],
          upload=lambda c: _results(c, "e3")),
    Stage("gold", "100 ms features and labels (build_features.py)",
          lambda c: [_features(c, "gold")],
          upload=lambda c: [("gold", "gold")]),
    Stage("gold_event10", "features at every 10th book event, with direction labels (build_features.py)",
          lambda c: [_features(c, "gold_event10", "--sample", "event", "--keep-every", 10)],
          upload=lambda c: [("gold_event10", "gold_event10")]),
    Stage("e4", "linear OFI baseline (run_linear.py)",
          lambda c: [c.script("run_linear.py", "--gold", c.w("gold"), "--out", c.w("results", "e4"),
                              "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("gold", "gold")],
          upload=lambda c: _results(c, "e4")),
    Stage("e5", "LightGBM vs linear, final models (run_gbm.py)",
          lambda c: [c.script("run_gbm.py", "--gold", c.w("gold"), "--out", c.w("results", "e5"),
                              "--models", c.w("models"), "--e4", c.w("results", "e4", "test.csv"),
                              "--threads", c.threads, "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("gold", "gold"), E4_TEST(c)],
          upload=lambda c: _models_and(c, "e5")),
    Stage("e6", "robustness: significance, regimes, sensitivity, event vs clock (run_robustness.py)",
          lambda c: [_features(c, "gold_event", "--sample", "event", days=E6_FIT + E6_TEST),
                     c.script("run_robustness.py", "--gold", c.w("gold"), "--out", c.w("results", "e6"),
                              "--e4", c.w("results", "e4", "test.csv"), "--models", c.w("models"),
                              "--threads", c.threads, "--event-gold", c.w("gold_event"),
                              "--event-fit", ",".join(E6_FIT), "--event-test", ",".join(E6_TEST),
                              "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("gold", "gold"), E4_TEST(c), MODELS(c)],
          upload=lambda c: _results(c, "e6")),
    Stage("e10", "direction of the next mid move at book events (run_direction.py)",
          lambda c: [c.script("run_direction.py", "--gold", c.w("gold_event10"), "--out", c.w("results", "e10"),
                              "--models", c.w("models"), "--threads", c.threads, "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("gold_event10", "gold_event10"), MODELS(c)],
          upload=lambda c: _models_and(c, "e10")),
    Stage("signals", "April predictions from the final models, clock and event (export_signals.py)",
          lambda c: [c.script("export_signals.py", "--gold", c.w("gold"), "--event-gold", c.w("gold_event10"),
                              "--models", c.w("models"), "--e4", c.w("results", "e4", "test.csv"),
                              "--out", c.w("signals"), "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("gold", "gold"), Fetch("gold_event10", "gold_event10"), MODELS(c), E4_TEST(c)],
          upload=lambda c: [("signals", "signals"), ("models", "models")]),
    Stage("signals_valid", "March predictions from train-only models (export_signals.py --model-set train-only)",
          lambda c: [c.script("export_signals.py", "--model-set", "train-only", "--gold", c.w("gold"),
                              "--event-gold", c.w("gold_event10"), "--models", c.w("models"),
                              "--e4", c.w("results", "e4", "test.csv"), "--out", c.w("signals_valid"),
                              "--threads", c.threads, "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("gold", "gold"), Fetch("gold_event10", "gold_event10"), MODELS(c), E4_TEST(c)],
          upload=lambda c: [("signals_valid", "signals_valid"), ("models", "models")]),
    Stage("e7a", "crossing the spread (run_taker.py)",
          lambda c: [c.script("run_taker.py", "--signals-valid", c.w("signals_valid"), "--signals", c.w("signals"),
                              "--book", c.w("silver_book"), "--out", c.w("results", "e7a"), "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("signals", "signals"), Fetch("signals_valid", "signals_valid"), BOOKS(c)],
          upload=lambda c: _results(c, "e7a")),
    Stage("e7b", "fill simulator check (check_simulator.py)",
          lambda c: [c.script("check_simulator.py", "--messages", c.w("silver_msgs"), "--book", c.w("silver_book"),
                              "--out", c.w("results", "e7b"), "--prefix", c.prefix)],
          fetch=lambda c: [MSGS(c), BOOKS(c)],
          upload=lambda c: _results(c, "e7b")),
    Stage("e7c", "quoting with vs without the 100 ms signal (run_quoting.py)",
          lambda c: [c.script("run_quoting.py", "--signals-valid", c.w("signals_valid"), "--signals", c.w("signals"),
                              "--messages", c.w("silver_msgs"), "--book", c.w("silver_book"),
                              "--out", c.w("results", "e7c"), "--jobs", c.jobs, "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("signals", "signals"), Fetch("signals_valid", "signals_valid"), MSGS(c), BOOKS(c)],
          upload=lambda c: _results(c, "e7c")),
    Stage("e12", "quoting at book events with the direction probabilities (run_event_quoting.py)",
          lambda c: [c.script("run_event_quoting.py", "--signals-valid", c.w("signals_valid"),
                              "--signals", c.w("signals"), "--messages", c.w("silver_msgs"),
                              "--book", c.w("silver_book"), "--out", c.w("results", "e12"), "--jobs", c.jobs,
                              "--prefix", c.prefix)],
          fetch=lambda c: [Fetch("signals", "signals", patterns=EVENT_SIG),
                           Fetch("signals_valid", "signals_valid", patterns=EVENT_SIG), MSGS(c), BOOKS(c)],
          upload=lambda c: _results(c, "e12")),
    Stage("e11", "break-even map (break_even.py)",
          lambda c: [c.script("break_even.py", "--results", c.w("results"), "--out", c.w("results", "e11"))],
          fetch=lambda c: [Fetch("results/e7a", "results/e7a"), Fetch("results/e7b", "results/e7b"),
                           Fetch("results/e7c", "results/e7c")],
          upload=lambda c: _results(c, "e11")),
]
STAGE_NAMES = [s.name for s in STAGES]
TRIAL_STAGES = ["silver", "e3", "gold"]


# --------------------------------------------------------------------------- running

class Runner:
    def __init__(self, c: Ctx, rclone: str, dry: bool):
        self.c, self.rclone, self.dry = c, shlex.split(rclone), dry

    def rc(self, *args, check=True) -> subprocess.CompletedProcess:
        cmd = self.rclone + list(args)
        if self.dry:
            print("      $ " + " ".join(shlex.quote(a) for a in cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if check and r.returncode != 0:
            raise RuntimeError(f"rclone {' '.join(args[:2])} failed: {r.stderr.strip()[-500:]}")
        return r

    def done(self, stage: str) -> bool:
        if self.dry:
            return False
        r = self.rc("lsf", self.c.r("_done"), "--include", stage, check=False)
        return r.returncode == 0 and stage in r.stdout.split()

    def mark_done(self, stage: str):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / stage
            p.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8")
            self.rc("copyto", str(p), self.c.r("_done", stage))

    def fetch(self, f: Fetch):
        dst = self.c.w(f.dst)
        if not self.dry:
            Path(dst).mkdir(parents=True, exist_ok=True)
        if f.files:
            have = set(os.listdir(dst)) if os.path.isdir(dst) else set()
            need = [n for n in f.files if n not in have]
            if not need:
                return
            if self.dry:
                shown = need if len(need) <= 2 else [need[0], "...", need[-1]]
                print(f"      $ rclone copy {self.c.r(f.src)} {dst} --files-from <{len(need)} files: "
                      f"{' '.join(shown)}>")
                return
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as t:
                t.write("\n".join(need) + "\n")
            try:
                self.rc("copy", self.c.r(f.src), dst, "--transfers", "8", "--files-from", t.name)
            finally:
                os.unlink(t.name)
        else:
            inc = [a for p in (f.patterns or []) for a in ("--include", p)]
            self.rc("copy", self.c.r(f.src), dst, "--transfers", "8", *inc)

    def run_cmd(self, cmd: List[str], logf: Path):
        line = " ".join(shlex.quote(a) for a in cmd)
        if self.dry:
            print("      $ " + line)
            return
        log(f"  $ {line}")
        env = {**os.environ, PREFIX_ENV: self.c.prefix}
        with open(logf, "a", encoding="utf-8") as fh:
            fh.write(f"\n$ {line}\n")
            fh.flush()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                 cwd=str(ROOT), bufsize=1)
            for out_line in p.stdout:
                sys.stdout.write("    " + out_line)
                fh.write(out_line)
            if p.wait() != 0:
                raise RuntimeError(f"command failed (exit {p.returncode}); see {logf}")

    def stage(self, s: Stage, force: bool):
        c = self.c
        print(f"\n== {s.name}: {s.title}")
        if not force and self.done(s.name):
            log(f"  {s.name}: already done (marker in {c.r('_done')}); skipping")
            return
        t0 = time.time()
        logf = c.work / "logs" / f"{s.name}.log"
        if not self.dry:
            logf.parent.mkdir(parents=True, exist_ok=True)
        fetches = s.fetch(c)
        if fetches:
            print("   inputs:" if self.dry else "", end="\n" if self.dry else "")
            for f in fetches:
                self.fetch(f)
        print("   run:" if self.dry else "", end="\n" if self.dry else "")
        for cmd in s.commands(c):
            self.run_cmd(cmd, logf)
        ups = s.upload(c)
        if ups:
            print("   upload:" if self.dry else "", end="\n" if self.dry else "")
            for src, dst in ups:
                self.rc("copy", c.w(src), c.r(dst), "--transfers", "8")
        if logf.exists() and not self.dry:
            self.rc("copy", str(logf.parent), c.r("logs"), "--include", f"{s.name}.log")
        if not self.dry:
            self.mark_done(s.name)
            log(f"  {s.name}: done in {(time.time() - t0) / 60:.1f} min")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("ticker", help="Nasdaq ticker, e.g. AMD")
    ap.add_argument("--plan", action="store_true", help="print every stage's inputs and commands; run nothing")
    ap.add_argument("--trial", action="store_true",
                    help="silver + e3 + 100 ms features for one day (20250203), into <remote>_trial")
    ap.add_argument("--stages", nargs="+", choices=STAGE_NAMES, help="only these stages")
    ap.add_argument("--from-stage", choices=STAGE_NAMES, help="start at this stage")
    ap.add_argument("--force", action="store_true", help="rerun stages even if marked done")
    ap.add_argument("--work", help="local working folder (default /dev/shm/fin556/<ticker>, or <ticker>_trial with --trial; in RAM)")
    ap.add_argument("--remote", help="Box folder for this stock (default box:fin556/<ticker>)")
    ap.add_argument("--pcaps", help="capture folder for stage silver, e.g. /db_pcaps/xnas_pcaps")
    ap.add_argument("--parser-bin", help="C++ ITCH parser binary (much faster than the Python one)")
    ap.add_argument("--threads", type=int, default=32, help="LightGBM threads")
    ap.add_argument("--jobs", type=int, default=6, help="days in parallel for the backtests")
    ap.add_argument("--build-jobs", type=int, default=2, help="days in parallel for silver and features "
                    "(each busy day can need ~25 GB of RAM)")
    ap.add_argument("--rclone", default="rclone")
    ap.add_argument("--keep-work", action="store_true", help="keep the RAM folder at the end")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ticker = args.ticker.upper()
    prefix = ticker.lower()
    if not prefix.isalnum():
        raise SystemExit(f"ticker must be letters and digits, got {args.ticker!r}")
    remote = args.remote or f"box:fin556/{prefix}"
    if prefix == "nvda" and not args.remote:
        raise SystemExit("NVDA's data is in box:fin556 directly (not box:fin556/nvda); pass --remote to rerun it")
    if args.trial:
        remote += "_trial"
    c = Ctx(ticker, prefix, Path(args.work or f"/dev/shm/fin556/{prefix}" + ("_trial" if args.trial else "")), remote, args.pcaps, args.parser_bin,
            args.threads, args.jobs, args.build_jobs, trial=args.trial)
    if args.trial:
        c.days = [STUDY_DAYS[0]]

    names = TRIAL_STAGES if args.trial else STAGE_NAMES
    if args.stages:
        names = [n for n in names if n in args.stages]
    if args.from_stage:
        names = names[names.index(args.from_stage):] if args.from_stage in names else []
    if not names:
        raise SystemExit("no stages selected")

    print(f"{ticker}: {len(c.days)} day(s), stages {', '.join(names)}")
    print(f"  work   {c.work}   (RAM; emptied on reboot; everything finished is in Box)")
    print(f"  remote {c.remote}")
    run = Runner(c, args.rclone, dry=args.plan)
    if not args.plan:
        shutil.which(run.rclone[0]) or sys.exit(f"error: {run.rclone[0]} not found (export PATH=\"$HOME/bin:$PATH\")")
        c.work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for s in STAGES:
        if s.name in names:
            try:
                run.stage(s, args.force)
            except (RuntimeError, SystemExit) as e:
                log(f"error in stage {s.name}: {e}")
                log(f"fix it and rerun the same command: finished stages are skipped")
                return 1
    if args.plan:
        print("\n(plan only: nothing was run)")
        return 0
    log(f"all selected stages done in {(time.time() - t0) / 60:.1f} min; results in {c.r('results')}")
    if not args.keep_work and names[-1] == STAGE_NAMES[-1]:
        shutil.rmtree(c.work, ignore_errors=True)
        log(f"removed {c.work} (use --keep-work to keep it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
